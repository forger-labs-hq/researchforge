"""The vault in the loop's decisions (roadmap 1.5b).

A round that beats the best locally but scores clearly worse on the vault isn't kept,
isn't "best" and isn't offered; a gain the vault can't tell apart is kept on its local
score; a contaminated vault decides nothing; a growing local-vs-vault gap pauses.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from researchforge.kaggle import api, control, submission, vault, vault_gate
from researchforge.kaggle.benchmark_runner import BenchmarkRunner
from researchforge.kaggle.experiment_loop import OvernightExperimentLoop

MEASURED = {"status": "measured", "noise": 0.0015, "n": 9000, "metric": "Roc Auc Score"}


def _project(tmp_path: Path, rounds: list[tuple[int, float, bool, float | None]]) -> Path:
    """rounds: (round, local score, kept, vault score or None)."""
    d = tmp_path / ".overnight_comp"
    d.mkdir(parents=True)
    (d / "competition_metadata.json").write_text(json.dumps({"metric_direction": "maximize"}))
    loop = OvernightExperimentLoop.__new__(OvernightExperimentLoop)
    loop.db_path = d / "experiment_log.db"
    loop._init_database()
    outputs: dict[str, Any] = {}
    with closing(sqlite3.connect(loop.db_path)) as c, c:
        for num, metric, kept, v in rounds:
            c.execute(
                "INSERT INTO experiments (round_num, patch_description, patch_code, full_passed, "
                "full_metric, full_improved, started_at, completed_at) VALUES (?,?,'',1,?,?,?,?)",
                (num, f"r{num}", metric, int(kept), "2026-12-25T10:00", "2026-12-25T10:30"),
            )
            if v is not None:
                outputs[str(num)] = {"submission_file": "x", "vault": {**MEASURED, "vault": v}}
    (d / "round_outputs.json").write_text(json.dumps(outputs))
    return d


class TestJudge:
    def test_a_gain_the_vault_contradicts_does_not_hold(self, tmp_path: Path) -> None:
        d = _project(tmp_path, [(1, 0.8380, True, 0.8330)])
        held = vault.judge(d, 0.8390, {**MEASURED, "vault": 0.8300}, maximize=True)
        assert held["vault_held"] is False
        assert "didn't hold" in held["vault_note"] and "R1" in held["vault_note"]

    def test_a_gain_inside_the_vault_noise_is_kept_on_its_local_score(self, tmp_path: Path) -> None:
        d = _project(tmp_path, [(1, 0.8380, True, 0.8330)])
        held = vault.judge(d, 0.8384, {**MEASURED, "vault": 0.8325}, maximize=True)
        assert held["vault_held"] is True and "within vault noise" in held["vault_note"]

    def test_a_gain_that_shows_on_the_vault_holds(self, tmp_path: Path) -> None:
        d = _project(tmp_path, [(1, 0.8380, True, 0.8330)])
        held = vault.judge(d, 0.8420, {**MEASURED, "vault": 0.8370}, maximize=True)
        assert held["vault_held"] is True and "beyond the noise" in held["vault_note"]

    def test_only_a_claimed_new_best_is_checked(self, tmp_path: Path) -> None:
        d = _project(tmp_path, [(1, 0.8380, True, 0.8330)])
        assert vault.judge(d, 0.8370, {**MEASURED, "vault": 0.8200}, maximize=True) == {}

    def test_a_contaminated_or_missing_vault_decides_nothing(self, tmp_path: Path) -> None:
        d = _project(tmp_path, [(1, 0.8380, True, 0.8330)])
        bad = {**MEASURED, "status": "contaminated", "vault": 0.70}
        assert vault.judge(d, 0.8390, bad, maximize=True) == {}
        assert vault.judge(d, 0.8390, None, maximize=True) == {}

    def test_the_first_vault_score_becomes_the_reference(self, tmp_path: Path) -> None:
        d = _project(tmp_path, [(1, 0.8380, True, None)])
        held = vault.judge(d, 0.8390, {**MEASURED, "vault": 0.8300}, maximize=True)
        assert held["vault_held"] is True and "first vault score" in held["vault_note"]

    def test_lower_is_better_metrics_flip_the_direction(self, tmp_path: Path) -> None:
        d = _project(tmp_path, [(1, 0.50, True, 0.52)])
        held = vault.judge(d, 0.49, {**MEASURED, "noise": 0.002, "vault": 0.53}, maximize=False)
        assert held["vault_held"] is False


def test_a_round_whose_gain_did_not_hold_is_not_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d = _project(tmp_path, [(1, 0.8380, True, 0.8330)])
    logs = d / "kernel_outputs" / "nb"
    logs.mkdir(parents=True)
    (logs / "nb.log").write_text(
        "CV Score: 0.8390\n"
        'RF_VAULT {"status": "measured", "vault": 0.8300, "noise": 0.0015, "n": 9000}\n'
    )
    (logs / "submission.csv").write_text("id,y\n1,0.5\n")
    monkeypatch.setattr(api, "fetch_kernel_output", lambda ref, o, **kw: sorted(o.iterdir()))
    runner = BenchmarkRunner.__new__(BenchmarkRunner)
    runner.setup = SimpleNamespace(
        artifacts_dir=d,
        baseline_result=SimpleNamespace(cv_score=0.80),
        contract=None,
        competition_metadata=None,
    )
    res = runner.collect_kernel("me/nb", 1, 10.0)
    assert res.passed and res.metric_value == pytest.approx(0.839)
    assert res.metric_improved is False  # beat the baseline locally, but not on the vault
    assert res.outputs is not None and res.outputs["vault_held"] is False


class TestBestAndOffers:
    def test_a_round_that_did_not_hold_is_never_best_or_offered(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        d = _project(tmp_path, [(1, 0.8380, True, 0.8330), (2, 0.8390, True, 0.8300)])
        outs = json.loads((d / "round_outputs.json").read_text())
        outs["2"]["vault_held"] = False
        (d / "round_outputs.json").write_text(json.dumps(outs))
        best = submission.best_round(d)
        assert best is not None and best[0] == 1
        ctl = control.LoopControl.load(d)
        ctl.submission_policy = "aggressive"  # no submittable-file check in this test
        ctl.save(d)
        assert control.offer_submission(d, 2, "r2", 0.839, "kaggle_gpu") is None
        assert control.offer_submission(d, 1, "r1", 0.838, "kaggle_gpu") is not None


class TestGate:
    @pytest.fixture
    def alerts(self, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        sent: list[str] = []
        monkeypatch.setattr(control, "notify", lambda d, kind, text, **k: sent.append(text) or True)
        return sent

    def test_a_growing_gap_pauses_once(self, tmp_path: Path, alerts: list[str]) -> None:
        # Local keeps climbing; the vault doesn't: the gap goes 0.005, 0.008, 0.012.
        d = _project(
            tmp_path,
            [(1, 0.8380, True, 0.8330), (2, 0.8400, True, 0.8320), (3, 0.8430, True, 0.8310)],
        )
        assert "loop paused" in vault_gate.apply(d)
        ctl = control.LoopControl.load(d)
        assert ctl.paused and ctl.pause_reason.startswith("vault gate")
        assert len(alerts) == 1 and "researchforge kaggle resume comp" in alerts[0]
        control.resume(d)
        assert vault_gate.apply(d) == "" and len(alerts) == 1  # same rounds: no refire

    def test_a_steady_gap_or_noise_never_pauses(self, tmp_path: Path, alerts: list[str]) -> None:
        d = _project(
            tmp_path,
            [(1, 0.8380, True, 0.8330), (2, 0.8400, True, 0.8352), (3, 0.8410, True, 0.8361)],
        )
        assert vault_gate.apply(d) == "" and not control.LoopControl.load(d).paused
        assert alerts == []

    def test_contaminated_rounds_are_left_out(self, tmp_path: Path, alerts: list[str]) -> None:
        d = _project(
            tmp_path,
            [(1, 0.8380, True, 0.8330), (2, 0.8400, True, 0.8320), (3, 0.8430, True, 0.8310)],
        )
        outs = json.loads((d / "round_outputs.json").read_text())
        outs["3"]["vault"]["status"] = "contaminated"
        (d / "round_outputs.json").write_text(json.dumps(outs))
        assert vault_gate.apply(d) == "" and alerts == []
