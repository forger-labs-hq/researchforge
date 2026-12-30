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
    with pytest.raises(submission.SubmitWait, match="earlier send was interrupted"):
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


# ---------------------------------------------------------------------------
# Pacing (0.4.76): a gap between sends, backing off on 429, one daily-limit notice
# ---------------------------------------------------------------------------


def test_backoff_doubles_from_two_minutes_and_resets() -> None:
    from researchforge.kaggle import rate_limit

    assert rate_limit.wait_left() == 0
    assert rate_limit.hit() == 120 and rate_limit.hit() == 240 and rate_limit.hit() == 480
    assert rate_limit.wait_left() > 400
    rate_limit.ok()
    assert rate_limit.wait_left() == 0
    assert rate_limit.is_rate_limit("429 Client Error: Too Many Requests for url")


def test_kernel_listing_waits_out_a_429_without_calling_kaggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess

    from researchforge.kaggle import api, rate_limit

    calls: list[object] = []

    def fake_run(*a: object, **k: object) -> subprocess.CompletedProcess[str]:
        calls.append(a)
        return subprocess.CompletedProcess(a, 1, "", "429 Client Error: Too Many Requests")

    monkeypatch.setattr(api.subprocess, "run", fake_run)
    with pytest.raises(api.KaggleAPIError, match="backing off 2 min"):
        api.list_competition_kernels(SLUG)
    with pytest.raises(api.KaggleAPIError, match="next try after"):
        api.list_competition_kernels(SLUG)
    assert len(calls) == 1  # the second didn't reach Kaggle
    assert rate_limit.wait_left() > 0


def _queue(art: Path, rounds: list[int]) -> None:
    from researchforge.kaggle import submit_queue

    for n in rounds:
        submit_queue.enqueue(art, n, f"R{n}", f"q-{n}", "approved")


def test_the_queue_spaces_sends_and_tells_once_about_the_daily_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sends: list[int]
) -> None:
    from researchforge.kaggle import control, submit_queue

    art = _art(tmp_path)
    monkeypatch.setattr(submit_queue, "MIN_GAP_SECONDS", 120)
    monkeypatch.setattr(submit_queue, "offer_still_yes", lambda a, item: "")
    monkeypatch.setattr(control, "competition_ended", lambda a: None)
    told: list[str] = []
    monkeypatch.setattr(control, "notify", lambda a, kind, text, **k: told.append(text))
    _queue(art, [58, 64])
    (art / submission.LOG_FILE).write_text(
        json.dumps({"at": submission.datetime.now().isoformat(timespec="seconds"), "round": 66})
        + "\n"
    )
    assert submit_queue.process(art) == ""
    head = submit_queue.pending(art)[0]
    assert head.round == 58 and "spacing sends 2 min apart" in head.wait and sends == []

    left = {
        "remaining": 0,
        "max": 5,
        "after_round": 66,
        "at": "2026-12-30T18:36:34",
        "resets_at": "2026-12-31T05:30:00",
    }
    monkeypatch.setattr(submission, "daily_allowance", lambda a: left)
    monkeypatch.setattr(submission, "_limit_reached", lambda a: "the daily limit is used up")
    submit_queue.process(art)
    submit_queue.process(art)
    notices = [t for t in told if "used up" in t]
    assert len(notices) == 1 and "R58, R64 stay queued" in notices[0] and "05:30" in notices[0]


def test_a_queued_approval_makes_the_monitor_check_every_few_minutes(tmp_path: Path) -> None:
    from researchforge.kaggle.cli import _submissions_pending

    art = _art(tmp_path)
    assert not _submissions_pending(art)
    _queue(art, [58])
    assert _submissions_pending(art)  # 5-minute checks, not 15, while one waits


# ---------------------------------------------------------------------------
# The night of 30–31 Dec: no DNS, and R66 marked refused (0.4.78)
# ---------------------------------------------------------------------------

DNS = (
    "HTTPSConnectionPool(host='api.kaggle.com', port=443): Max retries exceeded with url: "
    "/v1/security.OAuthService/IntrospectToken (Caused by NameResolutionError(...))"
)


def test_nothing_is_sent_while_kaggles_list_cant_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sends: list[int]
) -> None:
    art = _art(tmp_path)
    monkeypatch.setattr(submission, "on_kaggle", lambda slug, n: None)
    with pytest.raises(submission.SubmitWait, match="couldn't be read"):
        submission.submit_round(art, SLUG, 58, "x")
    assert sends == [] and not (art / submission.LOCK_FILE).exists()


def test_a_network_failure_waits_and_is_never_a_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from researchforge.kaggle import control, submit_queue

    art = _art(tmp_path)
    monkeypatch.setattr(submission, "_limit_reached", lambda a: "")
    monkeypatch.setattr(submission, "submit_command", lambda a, s, n, m: ["kaggle", "-f", "x"])
    monkeypatch.setattr(submission, "_send", lambda cmd, slug: (1, DNS))
    monkeypatch.setattr(submit_queue, "offer_still_yes", lambda a, item: "")
    monkeypatch.setattr(control, "competition_ended", lambda a: None)
    reopened: list[str] = []
    monkeypatch.setattr(control, "reopen", lambda a, qid, note: reopened.append(qid))
    _queue(art, [58])
    assert submit_queue.process(art) == ""
    head = submit_queue.pending(art)[0]
    assert head.round == 58 and head.state == "queued"
    assert "Kaggle couldn't be reached" in head.wait
    assert reopened == []  # the person's yes still stands


def test_a_refused_round_that_kaggle_has_is_recorded_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from researchforge.kaggle import control, submit_queue

    art = _art(tmp_path)
    monkeypatch.setattr(control, "notify", lambda a, kind, text, **k: None)
    _queue(art, [66])
    items = submit_queue.load(art)
    items[0].state, items[0].detail = "refused", "R66 left no submission file"
    items[0].updated_at = submit_queue._now()
    submit_queue._save(art, items)
    looked: list[int] = []

    def lookup(slug: str, n: int) -> list[dict[str, str]]:
        looked.append(n)
        return [R66] if n == 66 else []

    monkeypatch.setattr(submission, "on_kaggle", lookup)
    assert submit_queue.reconcile(art) == "recorded R66 from Kaggle's list"
    entry = submit_queue.load(art)[0]
    assert entry.state == "sent" and "Already on Kaggle as 60720635" in entry.detail
    assert submit_queue.reconcile(art) == "" and looked == [66]  # looked up once


def test_approvals_closed_by_the_network_are_restored_untouched_ones_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from researchforge.kaggle import control, submit_queue

    art = _art(tmp_path)
    (art / "competition_metadata.json").write_text(json.dumps({"deadline": "2099-01-01"}))
    monkeypatch.setattr(control, "notify", lambda a, kind, text, **k: None)

    def offer(n: int) -> str:
        qid = control.request_interaction(
            art,
            f"Submit R{n}?",
            kind="submission_approval",
            options=["yes", "no"],
            default="no",
            answer_key=f"submit:{n}",
            source="submission offer",
        ).id
        control.respond(art, qid, "yes")
        submit_queue.enqueue(art, n, f"R{n}", qid, "approved")
        return qid

    q58, q64 = offer(58), offer(64)
    items = submit_queue.load(art)
    for item in items:  # what the night of 30 Dec did to them
        item.state, item.detail, item.updated_at = "refused", f"Kaggle refused: {DNS}", _now()
        control.reopen(art, item.qid, f"Not submitted: {item.detail}")
    submit_queue._save(art, items)
    control.respond(art, q64, "no")  # the person said no to R64 since: left alone

    monkeypatch.setattr(submission, "on_kaggle", lambda slug, n: [])
    assert submit_queue.reconcile(art) == "restored R58 to the queue"
    assert [i.round for i in submit_queue.pending(art)] == [58]
    assert submit_queue.offer_still_yes(art, submit_queue.pending(art)[0]) == ""
    states = {i.round: i.state for i in submit_queue.load(art)}
    assert states[64] == "refused"
    asked = {q.id: q.status for q in control.load_interactions(art)}
    assert asked[q58] == "answered"


def _now() -> str:
    from researchforge.kaggle import submit_queue

    return submit_queue._now()
