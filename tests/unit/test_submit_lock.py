"""A send is never repeated: the S6E12 R66 incident of 30 Dec 2026 (0.4.75)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from researchforge.kaggle import submission

SLUG = "playground-series-s6e12"
R66 = {"ref": "60720635", "date": "2026-12-30 13:06:34", "description": "RF R66: bank"}


def _art(tmp_path: Path) -> Path:
    d = tmp_path / f".overnight_{SLUG}"
    d.mkdir()
    return d


@pytest.fixture()
def sends(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    sent: list[int] = []

    def fake_submit(art: Path, slug: str, round_num: int, title: str) -> str:
        assert submission.sending_now()  # a restart in this window would wait
        sent.append(round_num)
        return "Successfully submitted"

    monkeypatch.setattr(submission, "_submit", fake_submit)
    monkeypatch.setattr(submission, "_limit_reached", lambda art: "")
    return sent


def test_a_round_kaggle_already_has_is_recorded_not_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sends: list[int]
) -> None:
    art = _art(tmp_path)
    monkeypatch.setattr(submission, "on_kaggle", lambda slug, n: [R66])
    reply = submission.submit_round(art, SLUG, 66, "bank")
    assert sends == [] and "Already on Kaggle as 60720635" in reply
    logged = [json.loads(x) for x in (art / submission.LOG_FILE).read_text().splitlines()]
    assert logged[-1]["round"] == 66 and logged[-1]["kaggle_ref"] == "60720635"
    assert not (art / submission.LOCK_FILE).exists()
    with pytest.raises(ValueError, match="already submitted"):
        submission.submit_round(art, SLUG, 66, "bank")


def test_a_lock_held_by_a_live_process_waits(tmp_path: Path, sends: list[int]) -> None:
    art = _art(tmp_path)
    (art / submission.LOCK_FILE).write_text(f"64 {os.getpid()}")
    with pytest.raises(submission.SubmitWait, match="being sent"):
        submission.submit_round(art, SLUG, 66, "bank")
    assert sends == []


def test_an_interrupted_send_is_not_repeated_when_kaggle_cant_be_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sends: list[int]
) -> None:
    art = _art(tmp_path)
    (art / submission.LOCK_FILE).write_text("66 999999")  # that process is gone
    monkeypatch.setattr(submission, "on_kaggle", lambda slug, n: None)  # list unreadable
    with pytest.raises(submission.SubmitWait, match="won't be sent again"):
        submission.submit_round(art, SLUG, 66, "bank")
    assert sends == []


def test_an_old_lock_goes_stale_and_kaggle_decides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sends: list[int]
) -> None:
    art = _art(tmp_path)
    lock = art / submission.LOCK_FILE
    lock.write_text("66")  # a lock from before 0.4.75: no process id
    with pytest.raises(submission.SubmitWait):
        submission.submit_round(art, SLUG, 67, "x")  # recent: still held
    old = time.time() - submission.LOCK_STALE_SECONDS - 5
    os.utime(lock, (old, old))
    monkeypatch.setattr(submission, "on_kaggle", lambda slug, n: [R66] if n == 66 else [])
    assert "Already on Kaggle" in submission.submit_round(art, SLUG, 66, "bank")
    assert sends == []
    assert submission.submit_round(art, SLUG, 67, "x") == "Successfully submitted"
    assert sends == [67] and not submission.sending_now()


def test_the_dashboard_restart_waits_for_a_send(monkeypatch: pytest.MonkeyPatch) -> None:
    from researchforge.kaggle import dashboard

    checks = iter([True, True, False])
    monkeypatch.setattr(submission, "sending_now", lambda: next(checks))
    monkeypatch.setattr(
        dashboard.time if hasattr(dashboard, "time") else time, "sleep", lambda s: None
    )
    ran: list[list[str]] = []
    monkeypatch.setattr(dashboard.os, "execv", lambda exe, argv: ran.append(argv))
    dashboard._restart_in_place()
    assert ran and next(checks, "done") == "done"
