"""Paired noise: a run against its reference on the same rows (roadmap 3.1-A)."""

from __future__ import annotations

import json
import random
from pathlib import Path

from researchforge.config.settings import ResearchSettings
from researchforge.domain.baseline import BaselineRun
from researchforge.domain.contract import MetricDirection
from researchforge.domain.experiment import DecisionFlag, DecisionOutcome, ExperimentStatus
from researchforge.execution import noise
from researchforge.execution.experiments import (
    ParentReference,
    _full_decision,
    _screening_decision,
)
from researchforge.execution.metrics import MetricResult

ROWS = 2000


def _rows(seed: int = 0) -> list[float]:
    """Per-row log losses with Spooky's spread (sd ≈ 0.69 over rows)."""
    rng = random.Random(seed)
    return [abs(rng.gauss(0.35, 0.69)) for _ in range(ROWS)]


def _run(tmp: Path, name: str, rows: list[float], paired: object = None) -> str:
    d = tmp / name
    d.mkdir()
    value = sum(rows) / len(rows) if rows else 0.0
    result: dict[str, object] = {
        "schema_version": 1,
        "primary_metric": {"name": "log_loss", "value": value},
    }
    if paired is not None:
        result["paired"] = paired
    (d / "results.json").write_text(json.dumps(result))
    if rows:
        (d / noise.ROW_SCORES_FILE).write_text(json.dumps({"scores": rows}))
    return str(d / "results.json")


def _metrics(value: float) -> MetricResult:
    return MetricResult.model_validate(
        {"schema_version": 1, "primary_metric": {"name": "log_loss", "value": value}}
    )


def _mean(rows: list[float]) -> float:
    return sum(rows) / len(rows)


def test_paired_se_is_far_tighter_than_the_unpaired_floor() -> None:
    base = _rows()
    child = [r - 0.003 for r in base]  # the same rows, every one a little better
    unpaired = noise.standard_error(child)
    p = noise.paired(child, base)
    assert unpaired is not None and unpaired > 0.01  # Spooky-sized floor: calls it noise
    assert p is not None and p.se < 1e-9 and not p.within()
    assert noise.paired(child[:-1], base) is None  # different rows: no pairing


def test_a_small_consistent_step_beats_its_parent(tmp_path: Path) -> None:
    base = _rows()
    parent_rows = [r - 0.02 for r in base]
    child_rows = [r - 0.003 + random.Random(i).gauss(0, 0.001) for i, r in enumerate(parent_rows)]
    baseline = BaselineRun.model_construct(
        metrics=_metrics(_mean(base)), results_path=_run(tmp_path, "base", base)
    )
    parent = ParentReference(
        "exp-002", _mean(parent_rows), (), None, _run(tmp_path, "parent", parent_rows)
    )
    decision, status = _full_decision(
        _metrics(_mean(child_rows)),
        [],
        baseline,
        MetricDirection.MINIMIZE,
        parent=parent,
        results_path=_run(tmp_path, "child", child_rows),
    )
    # The unpaired floor (2 × ~0.015) would have called a 0.023 gain over the baseline
    # noise; paired, it is real, and so is the 0.003 step over the parent.
    assert status is ExperimentStatus.PROMISING, decision.reason
    assert "paired standard errors" in decision.reason


def test_a_noisy_step_is_within_noise_of_its_parent(tmp_path: Path) -> None:
    base = _rows()
    parent_rows = [r - 0.05 for r in base]
    rng = random.Random(7)
    child_rows = [r - 0.001 + rng.gauss(0, 0.3) for r in parent_rows]
    baseline = BaselineRun.model_construct(
        metrics=_metrics(_mean(base)), results_path=_run(tmp_path, "base", base)
    )
    parent = ParentReference(
        "exp-002", _mean(parent_rows), (), None, _run(tmp_path, "parent", parent_rows)
    )
    child_value = min(_mean(child_rows), _mean(parent_rows) - 1e-6)  # nominally better
    decision, status = _full_decision(
        _metrics(child_value),
        [],
        baseline,
        MetricDirection.MINIMIZE,
        parent=parent,
        results_path=_run(tmp_path, "child", child_rows),
    )
    assert status is ExperimentStatus.REJECTED
    assert decision.flag is DecisionFlag.WITHIN_NOISE
    assert "within noise of its parent exp-002" in decision.reason


def test_without_per_row_scores_nothing_changes(tmp_path: Path) -> None:
    baseline = BaselineRun.model_construct(metrics=_metrics(0.36))
    parent = ParentReference("exp-002", 0.30, ())
    decision, status = _full_decision(
        _metrics(0.299), [], baseline, MetricDirection.MINIMIZE, parent=parent
    )
    assert status is ExperimentStatus.PROMISING
    assert "paired" not in decision.reason


def test_a_benchmarks_own_paired_block_is_used(tmp_path: Path) -> None:
    block = [{"reference": "exp-002", "n": 3916, "mean_diff": -0.0004, "se": 0.001}]
    results = _run(tmp_path, "child", [], paired=block)
    p = noise.compare(results, None, "exp-002")
    assert p is not None and p.n == 3916 and p.within()
    assert noise.compare(results, None, "exp-009") is None  # another reference


def test_screen_gate_uses_measured_noise_then_the_old_margin(tmp_path: Path) -> None:
    base = _rows()
    screen_base = BaselineRun.model_construct(
        metrics=_metrics(_mean(base)), results_path=_run(tmp_path, "sbase", base)
    )
    worse = [r + 0.01 for r in base]  # 2-3% worse: the old 10% margin let it through
    d = _screening_decision(
        _metrics(_mean(worse)),
        [],
        screen_base,
        MetricDirection.MINIMIZE,
        ResearchSettings(),
        _run(tmp_path, "worse", worse),
    )
    assert d.outcome is DecisionOutcome.REJECT and "paired SE" in d.reason
    same = [r + random.Random(i).gauss(0, 0.05) for i, r in enumerate(base)]
    d = _screening_decision(
        _metrics(_mean(base) + 0.0001),
        [],
        screen_base,
        MetricDirection.MINIMIZE,
        ResearchSettings(),
        _run(tmp_path, "same", same),
    )
    assert d.outcome is DecisionOutcome.KEEP
    bare = BaselineRun.model_construct(metrics=_metrics(0.50))
    d = _screening_decision(
        _metrics(0.56), [], bare, MetricDirection.MINIMIZE, ResearchSettings(), None
    )
    assert d.outcome is DecisionOutcome.REJECT and "no measured screening noise" in d.reason


# ---------------------------------------------------------------------------
# Acceptance (3.1-A): replay Spooky seed1 and seed3's recorded results
# ---------------------------------------------------------------------------

FUNNEL = Path(__file__).parent.parent / "fixtures" / "spooky_funnel_replay.json"


def _replay(seed: dict[str, object]) -> tuple[dict[str, ExperimentStatus], float, float]:
    """Judge every recorded full result with today's rules; return statuses, the full
    hours the screen would have saved, and the full hours spent."""
    exps = [e for e in seed["experiments"] if isinstance(e, dict)]  # type: ignore[attr-defined]
    base_value = float(seed["full_baseline"])  # type: ignore[arg-type]
    baseline = BaselineRun.model_construct(metrics=_metrics(base_value))
    screen_base = (
        BaselineRun.model_construct(metrics=_metrics(float(seed["screening_baseline"])))  # type: ignore[arg-type]
        if seed["screening_baseline"] is not None
        else None
    )
    measured: dict[str, float] = {}
    statuses: dict[str, ExperimentStatus] = {}
    saved = spent = 0.0
    for e in exps:
        if e["full"] is None:
            continue
        spent += e["full_hours"]
        if e["screen"] is not None and screen_base is not None:
            gate = _screening_decision(
                _metrics(e["screen"]),
                [],
                screen_base,
                MetricDirection.MINIMIZE,
                ResearchSettings(),
                None,  # no per-row scores were kept
            )
            if gate.outcome is DecisionOutcome.REJECT:
                saved += e["full_hours"]
                statuses[e["experiment"]] = ExperimentStatus.REJECTED
                continue
        parents = [p for p in e["parents"] if p in measured]
        parent = None
        if parents:
            best = min(parents, key=lambda p: measured[p])
            parent = ParentReference(best, measured[best], ())
        _decision, status = _full_decision(
            _metrics(e["full"]), [], baseline, MetricDirection.MINIMIZE, parent=parent
        )
        statuses[e["experiment"]] = status
        measured[e["experiment"]] = e["full"]
    return statuses, saved, spent


def test_spooky_replay_still_promotes_every_best() -> None:
    data = json.loads(FUNNEL.read_text())
    report = {}
    for name, seed in data["seeds"].items():
        statuses, saved, spent = _replay(seed)
        fulls = {e["experiment"]: e["full"] for e in seed["experiments"] if e["full"] is not None}
        best = min(fulls, key=fulls.__getitem__)
        assert statuses[best] is ExperimentStatus.PROMISING, (name, best)
        report[name] = (best, round(saved, 2), round(spent, 1))
    # Neither seed kept per-row scores, so the screen fell back to the old 10% margin
    # and saved no full-run hours. That is the honest result until scores are kept.
    assert report == {"seed1": ("exp-019", 0.0, 9.6), "seed3": ("exp-036", 0.0, 8.1)}
