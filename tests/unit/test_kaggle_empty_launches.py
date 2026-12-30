"""Kaggle auto-run stops relaunching when nothing has changed (bug B8).

On 1 Dec 2026 two projects relaunched a Claude session every ~5 minutes all day
although each session found nothing worth running: 100 empty launches on Enveda
(about $65) and 135 on Name That LLM (about $47). Each one also pushed
"0 round(s) ran", until ntfy refused the whole machine's messages.
`tests/fixtures/kaggle_empty_launches.json` holds their real launch timelines
from `auto_run.log` and every timestamped change the projects recorded that day
(questions asked or answered, rounds completed), extracted read-only.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median
from typing import Any

import pytest

from researchforge.kaggle import auto_run as ar
from researchforge.kaggle import control

FIXTURE = Path(__file__).parent.parent / "fixtures" / "kaggle_empty_launches.json"
CHECK_EVERY = timedelta(minutes=5)  # the monitor's back-to-back check


def replay(project: dict[str, Any]) -> tuple[int, int]:
    """(launches the new rule allows, launches that really ran nothing) over the day."""
    launches = project["launches"]
    events = [datetime.fromisoformat(e["at"]) for e in project["events"]]
    empty = [launch for launch in launches if launch["rounds"] == 0]
    duration = timedelta(
        seconds=median(
            (datetime.fromisoformat(x["finish"]) - datetime.fromisoformat(x["start"])).seconds
            for x in empty
        )
    )
    t = datetime.fromisoformat(launches[0]["start"])
    end = datetime.fromisoformat(launches[-1]["finish"])
    last_finish: datetime | None = None
    streak = 0
    allowed = 0
    while t <= end:
        if last_finish is not None:
            changed = any(last_finish < e <= t for e in events)
            if t < ar.next_launch_after_empty(last_finish, changed, streak):
                t += CHECK_EVERY
                continue
        # Launch. Every session that day concluded nothing was worth running.
        allowed += 1
        streak += 1
        last_finish = t + duration
        t = last_finish + CHECK_EVERY
    return allowed, len(empty)


@pytest.mark.parametrize("name", ["enveda", "name_that_llm"])
def test_the_real_days_empty_launches_drop_to_a_handful(name: str) -> None:
    project = json.loads(FIXTURE.read_text())["projects"][name]
    allowed, real = replay(project)
    assert real in (100, 135)  # the day as it happened
    assert allowed <= 15, (allowed, real)


def test_the_wait_doubles_while_nothing_changes() -> None:
    done = datetime(2026, 12, 1, 9, 0)
    waits = [
        (ar.next_launch_after_empty(done, False, streak) - done).total_seconds() / 60
        for streak in (1, 2, 3, 4, 5)
    ]
    assert waits == [60, 120, 240, 360, 360]
    assert ar.next_launch_after_empty(done, True, 5) == done + timedelta(minutes=30)


def _project(tmp_path: Path, max_experiments: int = 20, last_round: int = 0) -> Path:
    d = tmp_path / ".overnight_demo"
    d.mkdir()
    (d / "overnight_setup.json").write_text(json.dumps({"max_experiments": max_experiments}))
    with closing(sqlite3.connect(d / "experiment_log.db")) as conn, conn:
        conn.execute("CREATE TABLE experiments (round_num INTEGER, started_at TEXT)")
        for n in range(1, last_round + 1):
            conn.execute("INSERT INTO experiments VALUES (?, '2026-12-01')", (n,))
    return d


def test_budget_left_matches_prepare_round(tmp_path: Path) -> None:
    """prepare-round showed −136 on Enveda: max_experiments 20, round 156 done."""
    assert ar.budget_left(_project(tmp_path, 20, 156)) == (-136, 20)


def test_no_budget_set_means_no_gate(tmp_path: Path) -> None:
    assert ar.budget_left(_project(tmp_path, 0, 5)) is None


class TestAfterAnEmptyLaunch:
    def _finished_empty(self, d: Path, minutes_ago: int, summary: str = "") -> None:
        finished = datetime.now() - timedelta(minutes=minutes_ago)
        record = {
            "status": "finished",
            "rounds_run": 0,
            "finished_at": finished.isoformat(timespec="seconds"),
            "situation": ar.situation(d),
            "summary": summary,
        }
        (d / ar.STATE_FILE).write_text(json.dumps({"last": record, "history": [record]}))

    def test_it_waits_and_says_why(self, tmp_path: Path) -> None:
        d = _project(tmp_path)
        said = "Every top idea waits on Kaggle scores for running rounds."
        self._finished_empty(d, minutes_ago=5, summary=said)

        waiting = ar.empty_launch_wait(d)

        assert waiting is not None
        until, changed, quoted = waiting
        assert not changed and quoted == said
        assert until > datetime.now() + timedelta(minutes=50)

    def test_an_answered_question_shortens_the_wait(self, tmp_path: Path) -> None:
        d = _project(tmp_path)
        self._finished_empty(d, minutes_ago=40)
        assert ar.empty_launch_wait(d) is not None  # nothing changed: an hour

        control.ask(d, "Try the larger model next?", options=["yes", "no"])  # the situation moves

        assert ar.empty_launch_wait(d) is None  # changed, and 30 min have passed

    def test_a_launch_that_ran_rounds_never_waits(self, tmp_path: Path) -> None:
        d = _project(tmp_path)
        record = {"status": "finished", "rounds_run": 2, "finished_at": datetime.now().isoformat()}
        (d / ar.STATE_FILE).write_text(json.dumps({"last": record, "history": [record]}))
        assert ar.empty_launch_wait(d) is None


class TestPushes:
    def test_an_empty_launch_pushes_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent: list[str] = []
        monkeypatch.setattr(control, "notify", lambda _d, _c, msg, **_k: sent.append(msg))
        d = _project(tmp_path)

        ar._finish(d, "demo", {"status": "finished", "rounds_run": 0, "driver": "claude"})
        ar._finish(d, "demo", {"status": "finished", "rounds_run": 2, "driver": "claude"})

        assert sent == ["Auto-run (claude): 2 round(s) ran."]

    def test_the_same_push_is_not_sent_twice_in_a_row(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from researchforge.notifications import service

        sent: list[str] = []
        monkeypatch.setattr(control, "notify_topic", lambda _d: ("a-topic", "test"))
        monkeypatch.setattr(control, "should_notify", lambda _d, _c: True)
        monkeypatch.setattr(service, "send_notification", lambda n: sent.append(n.message) or True)
        d = _project(tmp_path)

        assert control.notify(d, "alert", "Auto-run paused: weekly limit")
        assert not control.notify(d, "alert", "Auto-run paused: weekly limit")
        assert control.notify(d, "alert", "Something else")
        assert control.notify(d, "alert", "Auto-run paused: weekly limit")  # not in a row

        assert len(sent) == 3
