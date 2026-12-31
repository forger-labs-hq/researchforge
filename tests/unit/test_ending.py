"""After the deadline: wait for private scores, one bundle, one replay offer (0.4.81).
Kaggle is never called; made-up data only."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from researchforge.kaggle import close_report, control, ending

SLUG = "made-up-comp"


@pytest.fixture
def alerts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    sent: list[str] = []
    monkeypatch.setattr(control, "notify", lambda d, kind, text, **k: sent.append(text) or True)
    return sent


def _project(tmp_path: Path, *, days_ago: float, private: bool) -> Path:
    art = tmp_path / f".overnight_{SLUG}"
    art.mkdir()
    deadline = (datetime.now(UTC) - timedelta(days=days_ago)).isoformat()
    (art / "competition_metadata.json").write_text(json.dumps({"deadline": deadline}))
    (art / "overnight_setup.json").write_text(json.dumps({"selected_gpu": "kaggle_cpu"}))
    with closing(sqlite3.connect(art / "experiment_log.db")) as conn:
        conn.execute(
            "CREATE TABLE experiments (round_num INTEGER PRIMARY KEY, parent_round_num INTEGER, "
            "source_credit TEXT, patch_description TEXT, full_passed INTEGER, full_metric REAL, "
            "full_duration REAL, patch_code TEXT)"
        )
        conn.executemany(
            "INSERT INTO experiments VALUES (?, ?, ?, ?, 1, ?, ?, ?)",
            [
                (1, None, "", "baseline", 0.80, 600.0, "print(1)"),
                (2, 1, "", "own change", 0.82, 1200.0, "print(2)"),
                (3, 2, "", "own change again", 0.83, 1800.0, "print(3)"),
            ],
        )
        conn.commit()
    subs = [
        {"date": "2026-12-30 10:00:00", "description": f"RF R{n}: x", "publicscore": pub}
        | ({"privatescore": prv} if private else {})
        for n, pub, prv in ((1, 0.80, 0.79), (2, 0.82, 0.81), (3, 0.83, 0.80))
    ]
    (art / "submissions.json").write_text(json.dumps({"submissions": subs}))
    log = [{"at": "2026-12-30T10:00:00", "round": n, "reply": "ok"} for n in (1, 2, 3)]
    (art / "submissions_made.jsonl").write_text("".join(json.dumps(e) + "\n" for e in log))
    return art


def test_after_the_deadline_rf_waits_quietly_and_looks_once_a_day(
    tmp_path: Path, alerts: list[str]
) -> None:
    art = _project(tmp_path, days_ago=1, private=False)
    assert ending.apply(art) == "waiting for private scores"
    assert "aren't out yet" in alerts[0] and "once a day for up to 30 days" in alerts[0]
    assert ending.apply(art) == ""  # said once
    assert ending.waiting(art) and control.watcher_done(art) == ""
    assert control.stopped_by_end(art, "submission_status_sensor") == ""  # today's look
    assert control.stopped_by_end(art, "submission_status_sensor")  # not again today
    later = datetime.now(UTC) + timedelta(hours=25)
    assert ending.private_check_due(art, later)
    assert not ending.private_check_due(art, later)
    assert len(alerts) == 1


def test_no_private_scores_after_the_wait_gives_up_and_offers_once(
    tmp_path: Path, alerts: list[str]
) -> None:
    art = _project(tmp_path, days_ago=31, private=False)
    said = ending.apply(art)
    assert said.startswith("gave up waiting; replay offer ")
    assert len(alerts) == 1 and "no private scores 30 days after the end" in alerts[0]
    assert "No lessons yet" in alerts[0]
    offer = control.open_interactions(art)
    assert len(offer) == 1 and offer[0].answer_key == ending.OFFER_KEY
    # The rounds sent last, newest first; minutes from each round's own run (x1.3).
    rounds = ending._state(art)["offer_rounds"]
    assert [r["round"] for r in rounds] == [3, 2, 1]
    assert [r["minutes"] for r in rounds] == [40, 27, 14] and not any(r["gpu"] for r in rounds)
    assert "lessons" not in offer[0].question and "nothing submitted" in offer[0].question
    assert ending.apply(art) == "" and len(control.open_interactions(art)) == 1
    assert "no private scores after 30 days" in control.watcher_done(art)


def test_private_scores_bring_one_bundle_and_the_offer_outlives_the_end(
    tmp_path: Path, alerts: list[str]
) -> None:
    art = _project(tmp_path, days_ago=2, private=True)
    assert ending.apply(art) == ""  # private scores are out: the report's step takes it
    assert "close report written" in close_report.apply(art)
    assert len(alerts) == 1
    assert "private scores are out" in alerts[0] and "one-time replay offer" in alerts[0]
    offer = control.open_interactions(art)
    assert len(offer) == 1 and "the close report and lessons" in offer[0].question
    # Closing every question after the end leaves this one open.
    assert control.withdraw_offers_after_end(art) == []
    assert control.open_interactions(art)[0].id == offer[0].id


def test_only_the_person_can_say_yes(
    tmp_path: Path, alerts: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    art = _project(tmp_path, days_ago=31, private=False)
    ending.apply(art)
    item = control.open_interactions(art)[0]
    started: list[list[str]] = []
    monkeypatch.setattr(
        ending.subprocess, "Popen", lambda cmd, **k: started.append(cmd) or object()
    )
    monkeypatch.setenv("RESEARCHFORGE_AUTO_RUN", "1")
    with pytest.raises(ValueError, match="only the person can start replays"):
        control.respond(art, item.id, ending.YES)
    assert control.open_interactions(art) and not started
    monkeypatch.delenv("RESEARCHFORGE_AUTO_RUN")
    answered = control.respond(art, item.id, ending.YES)
    assert started and started[0][-3:] == ["replay-offer", SLUG, "--run"]
    assert answered.applied == ["replaying 3 round(s) in the background"]


def test_no_means_nothing_runs(
    tmp_path: Path, alerts: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    art = _project(tmp_path, days_ago=31, private=False)
    ending.apply(art)
    item = control.open_interactions(art)[0]
    monkeypatch.setattr(ending.subprocess, "Popen", lambda *a, **k: pytest.fail("ran"))
    control.respond(art, item.id, ending.NO)


def test_replays_wait_for_a_live_round_then_become_proposed_lessons(
    tmp_path: Path, alerts: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from researchforge.kaggle import monitors, replay
    from researchforge.lessons import proposed

    art = _project(tmp_path, days_ago=31, private=False)
    ending.apply(art)
    live = tmp_path / ".overnight_live-comp"
    live.mkdir()
    (live / "execute_round.lock").write_text("{}")
    monkeypatch.setattr(
        monitors, "plan", lambda: [SimpleNamespace(slug="live-comp", artifacts_dir=str(live))]
    )
    clock = {"t": 0.0}
    waits: list[float] = []

    def sleep(s: float) -> None:
        waits.append(s)
        clock["t"] += s
        if len(waits) == 2:
            (live / "execute_round.lock").unlink()  # the live round finished

    ran: list[int] = []

    def fake_replay(a: Path, slug: str, n: int, **k: Any) -> dict[str, Any]:
        ran.append(n)
        idea = {"idea": f"Target R{n}'s weakest group", "rationale": "short rows score worse"}
        return {"round": n, "status": "vault measured", "idea": idea if n == 3 else None}

    monkeypatch.setattr(replay, "replay", fake_replay)
    results = ending.run_offer(art, sleep=sleep, now=lambda: clock["t"])
    assert waits == [300, 300] and ran == [3, 2, 1] and len(results) == 3
    assert ending._state(art)["replayed"] == [1, 2, 3]
    assert ending.run_offer(art, sleep=sleep) == []  # each round once
    waiting = proposed.pending(art)
    assert [x["claim"] for x in waiting] == [
        "Target R3's weakest group (an idea from the vault, not proven)"
    ]
    assert "1 idea(s) from the vault" in alerts[-1]


def test_kept_and_dropped_lessons_never_come_back(
    tmp_path: Path, alerts: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from researchforge.lessons import ledger, proposed

    monkeypatch.setattr(ledger, "home", lambda: tmp_path / "rfhome")
    (tmp_path / "rfhome").mkdir()
    art = _project(tmp_path, days_ago=2, private=True)
    (art / proposed.LESSONS_FILE).write_text(
        "# Proposed lessons\n"
        + "\n---\n".join(
            f"id: L-NEW-{i}  # placeholder\nclaim: Claim {i}\nkind: validation\n"
            "delivery: prompt\nstatus: proposed\nconfidence: 1\ntags:\n  platform: [kaggle]\n"
            "evidence: []\napplied: []"
            for i in (1, 2, 3)
        )
        + "\n"
    )
    assert [x["n"] for x in proposed.pending(art)] == [1, 2, 3]
    said = proposed.decide(art, keep=[1], drop=[2])
    assert said == ["kept 1 as L-001", "dropped 2"]
    assert ledger.get("L-001")["claim"] == "Claim 1"
    assert ledger.get("L-001")["status"] == "proposed"
    assert [x["claim"] for x in proposed.pending(art)] == ["Claim 3"]
    # A close report rewritten later doesn't resurrect them.
    again = proposed.without_decided(
        art,
        (art / proposed.LESSONS_FILE).read_text() + "---\n"
        "id: L-NEW-9\nclaim: Claim 1\nkind: validation\n",
    )
    assert "Claim 1" not in again
    with pytest.raises(ValueError, match="no pending lesson numbered 2"):
        proposed.decide(art, keep=[2], drop=[])
