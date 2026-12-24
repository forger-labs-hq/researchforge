"""1.3 calibration gate, on Enveda's real first own rounds and the live projects' shapes."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from researchforge.kaggle import calibration, control, steering


def _project(tmp_path: Path, pairs: list[tuple[int, float, str, str]]) -> Path:
    d = tmp_path / ".overnight_enveda"
    d.mkdir(exist_ok=True)
    db = d / "experiment_log.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS experiments (round_num INTEGER PRIMARY KEY, "
            "full_passed INTEGER, full_metric REAL)"
        )
        conn.executemany(
            "INSERT OR REPLACE INTO experiments VALUES (?, 1, ?)",
            [(r, local) for r, local, _, _ in pairs],
        )
        conn.commit()
    _submit(d, pairs)
    return d


def _submit(d: Path, pairs: list[tuple[int, float, str, str]]) -> None:
    subs = [
        {
            "date": date,
            "description": f"RF R{r}: own method",
            "status": "complete",
            "publicscore": public,
        }
        for r, _, public, date in pairs
    ]
    (d / "submissions.json").write_text(json.dumps({"submissions": subs}), encoding="utf-8")


@pytest.fixture
def alerts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    sent: list[str] = []
    monkeypatch.setattr(control, "notify", lambda d, kind, text, **k: sent.append(text) or True)
    return sent


# Enveda, 19 Nov 2026: RF's first own submissions (experiment_log.db, submissions.json).
R87 = (87, 0.9364, "0.200", "2026-11-19 09:56:31")
R85 = (85, 0.9338, "0.200", "2026-11-19 09:56:44")
R82 = (82, 0.9324, "0.208", "2026-11-19 09:56:58")
R81 = (81, 0.9309, "0.208", "2026-11-19 09:57:16")


class TestEnveda:
    def test_the_first_own_pair_pauses_the_loop(self, tmp_path: Path, alerts: list[str]) -> None:
        d = _project(tmp_path, [R87])
        did = calibration.apply(d)
        assert "level gap" in did
        ctl = control.LoopControl.load(d)
        assert ctl.paused
        assert ctl.pause_reason.startswith("calibration gate: R87 scored 0.9364 locally and 0.2000")
        top = steering.load(d)[0]
        assert top.text.startswith("Fix the local validation before any more idea rounds")
        assert top.via == "calibration"
        assert len(alerts) == 1 and "researchforge kaggle resume enveda" in alerts[0]

    def test_the_rest_of_the_batch_is_recorded_not_alerted(
        self, tmp_path: Path, alerts: list[str]
    ) -> None:
        d = _project(tmp_path, [R87])
        calibration.apply(d)
        for upto in ([R87, R85], [R87, R85, R82], [R87, R85, R82, R81]):
            d = _project(tmp_path, upto)
            assert calibration.apply(d) == ""
        state = json.loads((d / calibration.STATE_FILE).read_text())
        assert state["rounds"] == [81, 82, 85, 87]
        assert len(alerts) == 1
        assert len(steering.load(d)) == 1

    def test_after_resume_only_new_evidence_fires_again(
        self, tmp_path: Path, alerts: list[str]
    ) -> None:
        d = _project(tmp_path, [R87, R85])
        calibration.apply(d)
        control.resume(d)
        assert calibration.apply(d) == ""  # nothing new since the person resumed
        d = _project(tmp_path, [R87, R85, (75, 0.9305, "0.208", "2026-11-20 02:27")])
        assert "level gap" in calibration.apply(d)
        assert control.LoopControl.load(d).paused
        assert len(alerts) == 2


class TestOtherShapes:
    def test_scores_that_agree_never_fire(self, tmp_path: Path, alerts: list[str]) -> None:
        # S6E12, 22-23 Dec: local CV against public AUC.
        d = _project(
            tmp_path,
            [
                (30, 0.838146, "0.83874", "2026-12-22 12:27"),
                (26, 0.838128, "0.83879", "2026-12-23 13:02"),
                (24, 0.838143, "0.83875", "2026-12-23 13:04"),
                (23, 0.838119, "0.8388", "2026-12-23 13:04"),
            ],
        )
        assert calibration.apply(d) == ""
        assert not control.LoopControl.load(d).paused
        assert alerts == []

    def test_rank_disagreement_fires_once_there_are_three_pairs(
        self, tmp_path: Path, alerts: list[str]
    ) -> None:
        two = [(1, 0.60, "0.58", "2026-12-01"), (2, 0.62, "0.56", "2026-12-02")]
        d = _project(tmp_path, two)
        assert calibration.apply(d) == ""
        d = _project(tmp_path, [*two, (3, 0.64, "0.54", "2026-12-03")])
        did = calibration.apply(d)
        assert "rank" in did and "Spearman -1.00" in did

    def test_a_pause_the_person_set_keeps_its_reason(
        self, tmp_path: Path, alerts: list[str]
    ) -> None:
        d = _project(tmp_path, [R87])
        control.pause(d, "away for the weekend")
        calibration.apply(d)
        assert control.LoopControl.load(d).pause_reason == "away for the weekend"
        assert steering.load(d)[0].via == "calibration"
        assert len(alerts) == 1

    def test_the_monitor_runs_it_with_the_submission_checks(
        self, tmp_path: Path, alerts: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from researchforge.kaggle import cli, fixes, late_rounds, submission

        for mod, name in (
            (late_rounds, "collect"),
            (fixes, "answered"),
            (fixes, "queue_fixes"),
            (submission, "offer_missed"),
            (submission, "withdraw_unsubmittable"),
        ):
            monkeypatch.setattr(mod, name, lambda d: "")
        d = _project(tmp_path, [R87])
        cli._round_followups(d)
        assert control.LoopControl.load(d).paused
