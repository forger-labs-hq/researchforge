"""Judging a result against its parent, and reading what its logs say (bugs B4, B7)."""

from __future__ import annotations

from pathlib import Path

import pytest

from researchforge.domain.baseline import BaselineRun
from researchforge.domain.contract import MetricDirection
from researchforge.domain.experiment import DecisionFlag, DecisionOutcome, ExperimentStatus
from researchforge.execution import log_signals
from researchforge.execution.experiments import ParentReference, _full_decision
from researchforge.execution.metrics import MetricResult

# The real lines from the Spooky benchmark's experiment logs.
SPOOKY_OOM = (
    "!!! synthetic generation FAILED (OutOfMemoryError: CUDA out of memory. Tried to allocate "
    "968.00 MiB.); continuing WITHOUT synthetic rows"
)
SPOOKY_FP16 = (
    "!!! transformer FAILED (ValueError: Attempting to unscale FP16 gradients.); "
    "continuing WITHOUT it"
)


def _metrics(value: float) -> MetricResult:
    return MetricResult.model_validate(
        {"schema_version": 1, "primary_metric": {"name": "log_loss", "value": value}}
    )


def _baseline(value: float) -> BaselineRun:
    # Judging reads only the baseline's metrics.
    return BaselineRun.model_construct(metrics=_metrics(value))


SPOOKY_BASELINE = 0.3601365972812943
PARENT = ParentReference("exp-015", 0.2829258166944179, ())


def judge(
    value: float,
    *,
    parent: ParentReference | None = PARENT,
    hidden: log_signals.LogSignal | None = None,
    gate: bool = True,
) -> tuple[DecisionFlag | None, ExperimentStatus, str]:
    decision, status = _full_decision(
        _metrics(value),
        [],
        _baseline(SPOOKY_BASELINE),
        MetricDirection.MINIMIZE,
        gate,
        parent=parent,
        hidden=hidden,
    )
    return decision.flag, status, decision.reason


class TestFullDecision:
    def test_identical_to_parent_is_no_effect(self) -> None:
        """exp-018/019/020 scored exactly exp-015's 0.2829258166944179."""
        flag, status, reason = judge(0.2829258166944179)
        assert (flag, status) == (DecisionFlag.NO_EFFECT, ExperimentStatus.REJECTED)
        assert "exp-015" in reason

    def test_better_than_baseline_but_worse_than_parent_is_rejected(self) -> None:
        """exp-021 (0.2862) was 'promising' though its parent scored 0.2829."""
        flag, status, reason = judge(0.286202425431946)
        assert (flag, status) == (DecisionFlag.WORSE_THAN_PARENT, ExperimentStatus.REJECTED)
        assert "not its parent exp-015" in reason

    def test_beating_both_is_promising(self) -> None:
        """exp-022 (0.2553) really did improve on its lineage."""
        flag, status, reason = judge(0.255314618931063)
        assert (flag, status) == (None, ExperimentStatus.PROMISING)
        assert "exp-015" in reason

    def test_a_hidden_error_is_rejected_whatever_it_scored(self) -> None:
        signal = log_signals.LogSignal("continued_without", SPOOKY_FP16)
        flag, status, reason = judge(0.25, hidden=signal)
        assert (flag, status) == (DecisionFlag.HIDDEN_ERROR, ExperimentStatus.REJECTED)
        assert "continuing WITHOUT it" in reason

    def test_child_of_the_baseline_identical_to_it_is_no_effect(self) -> None:
        flag, status, _ = judge(SPOOKY_BASELINE, parent=None)
        assert (flag, status) == (DecisionFlag.NO_EFFECT, ExperimentStatus.REJECTED)

    def test_child_of_the_baseline_is_judged_as_before(self) -> None:
        assert judge(0.30, parent=None)[:2] == (None, ExperimentStatus.PROMISING)
        assert judge(0.40, parent=None)[:2] == (None, ExperimentStatus.REJECTED)

    def test_metric_gate_off_still_flags_but_keeps_for_validation(self) -> None:
        decision, status = _full_decision(
            _metrics(0.2862),
            [],
            _baseline(SPOOKY_BASELINE),
            MetricDirection.MINIMIZE,
            False,
            parent=PARENT,
        )
        assert decision.flag is DecisionFlag.WORSE_THAN_PARENT
        assert decision.outcome is DecisionOutcome.INVESTIGATE
        assert status is ExperimentStatus.REJECTED


class TestLogSignals:
    def _log(self, tmp_path: Path, name: str, text: str) -> Path:
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        return path

    @pytest.mark.parametrize("line", [SPOOKY_OOM, SPOOKY_FP16])
    def test_the_spooky_lines_are_hidden_errors(self, tmp_path: Path, line: str) -> None:
        run = self._log(tmp_path, "run.log", f"epoch 1\n{line}\nholdout log_loss 0.28\n")
        parent = self._log(tmp_path, "parent.log", "epoch 1\nholdout log_loss 0.28\n")
        signal = log_signals.hidden_error([run], [parent])
        assert signal is not None and signal.line == line

    def test_an_error_the_parent_printed_too_is_not_hidden(self, tmp_path: Path) -> None:
        noisy = "Traceback (most recent call last):\n  ...\nUserWarning: deprecated\n"
        run = self._log(tmp_path, "run.log", noisy + "score 0.9\n")
        parent = self._log(tmp_path, "parent.log", noisy + "score 0.8\n")
        assert log_signals.hidden_error([run], [parent]) is None

    def test_a_bare_traceback_needs_a_reference_to_count(self, tmp_path: Path) -> None:
        run = self._log(tmp_path, "run.log", "Traceback (most recent call last):\nboom\n")
        assert log_signals.hidden_error([run], []) is None
        assert log_signals.hidden_error([run], [tmp_path / "missing.log"]) is None
        parent = self._log(tmp_path, "parent.log", "clean\n")
        found = log_signals.hidden_error([run], [parent])
        assert found is not None and found.kind == "traceback"

    @pytest.mark.parametrize(
        ("text", "kind"),
        [
            (
                "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB.",
                "out_of_memory",
            ),
            ("RuntimeError: CUDA error: device-side assert triggered", "cuda_error"),
            ("Killed", "killed"),
            ("OSError: [Errno 28] No space left on device", "disk_full"),
            ("requests.exceptions.ConnectionError: Connection reset by peer", "connection"),
        ],
    )
    def test_infrastructure_failures(self, tmp_path: Path, text: str, kind: str) -> None:
        log = self._log(tmp_path, "stderr.log", f"Traceback (most recent call last):\n{text}\n")
        signal = log_signals.infrastructure_failure([log], "Evaluation command exited 1")
        assert signal is not None and signal.kind == kind

    def test_an_ordinary_bug_is_not_infrastructure(self, tmp_path: Path) -> None:
        log = self._log(
            tmp_path, "stderr.log", "Traceback (most recent call last):\nKeyError: 'label'\n"
        )
        assert log_signals.infrastructure_failure([log], "Evaluation command exited 1") is None

    def test_a_kill_shows_in_the_exit_code(self) -> None:
        signal = log_signals.infrastructure_failure([], "Evaluation command exited -9")
        assert signal is not None and signal.kind == "killed"

    def test_only_the_tail_of_a_huge_log_is_read(self, tmp_path: Path) -> None:
        path = tmp_path / "big.log"
        path.write_text("x" * 100 + "\nCUDA out of memory\n", encoding="utf-8")
        assert "CUDA" in log_signals.read_tail(path, limit=30)
        assert len(log_signals.read_tail(path, limit=30)) == 30


class TestScheduling:
    def test_a_slow_benchmark_without_screening_gets_advice(self) -> None:
        from researchforge.execution.baseline import screening_advice

        advice = screening_advice(None, 45 * 60)
        assert advice is not None and "45 min" in advice and "screening_command" in advice
        assert screening_advice("python eval.py --quick", 45 * 60) is None
        assert screening_advice(None, 3 * 60) is None  # Spooky's own baseline took 3 min

    def test_a_probe_plan_keeps_one_variant(self) -> None:
        import yaml

        from researchforge.autorun.engine import limit_plan_variants

        plan = yaml.safe_dump(
            {
                "hypothesis_id": "hyp-004",
                "approach_summary": "Transformers.",
                "experiments": [{"key": "roberta"}, {"key": "deberta"}, {"key": "gpt2"}],
            },
            sort_keys=False,
        )
        kept = yaml.safe_load(limit_plan_variants(plan, 1))
        assert [e["key"] for e in kept["experiments"]] == ["roberta"]
        assert kept["hypothesis_id"] == "hyp-004"
        assert limit_plan_variants("not: [valid", 1) == "not: [valid"
