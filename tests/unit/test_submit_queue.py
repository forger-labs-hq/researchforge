"""9.2: approve now, RF submits when Kaggle can take it; the queue is visible and cancellable."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from researchforge.kaggle import control, submission, submit_queue

# Kaggle's "still scoring" refusal on a one-at-a-time competition (quantum's verifiers run
# about an hour per submission).
BUSY_400 = "400 Client Error: Bad Request for url: https://api.kaggle.com/.../CreateCodeSubmission"


def _project(tmp_path: Path) -> Path:
    d = tmp_path / ".overnight_google-verifiable-quantum-circuit-compilation"
    d.mkdir()
    (d / "competition_metadata.json").write_text(json.dumps({"deadline": "2099-01-01T00:00:00Z"}))
    return d


def _offer(d: Path, num: int) -> str:
    return control.request_interaction(
        d,
        f"Submit R{num} 'archive' (metric 33.8854, measured on kaggle_cpu) to Kaggle?",
        kind="submission_approval",
        options=["yes", "no"],
        default="no",
        answer_key=f"submit:{num}",
        source="submission offer",
    ).id


class FakeKaggle:
    """Kaggle that takes one submission, then refuses while it is scoring."""

    def __init__(self, d: Path) -> None:
        self.d = d
        self.sent: list[str] = []
        self.scoring = False

    def send(self, cmd: list[str], slug: str) -> tuple[int, str]:
        if self.scoring:
            return 1, BUSY_400
        self.sent.append(cmd[cmd.index("-m") + 1] if "-m" in cmd else "?")
        self.scoring = True
        self.snapshot()
        return 0, f"Successfully submitted to {slug}"

    def snapshot(self) -> None:
        status = "SubmissionStatus.PENDING" if self.scoring else "SubmissionStatus.COMPLETE"
        subs = [{"date": "2026-12-24 15:00:00", "description": "RF R22: x", "status": status}]
        (self.d / "submissions.json").write_text(json.dumps({"submissions": subs}))


@pytest.fixture
def kaggle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, FakeKaggle, list[str]]:
    d = _project(tmp_path)
    fake = FakeKaggle(d)
    alerts: list[str] = []
    monkeypatch.setattr(submission, "_send", fake.send)
    monkeypatch.setattr(
        submission, "submit_command", lambda d, slug, num, msg: ["kaggle", "x", "-m", msg]
    )
    monkeypatch.setattr(submission, "daily_allowance", lambda d: None)
    from researchforge.kaggle import cli

    # The re-listing right after a submit asks Kaggle; the fake keeps its own list.
    monkeypatch.setattr(cli, "_submission_check", lambda slug, d: ("ok", ""))
    monkeypatch.setattr(control, "notify", lambda d, kind, text, **k: alerts.append(text) or True)
    return d, fake, alerts


def _said_yes(d: Path, num: int) -> str:
    """An offer the person answered yes (the queue sends only those)."""
    qid = _offer(d, num)
    control.respond(d, qid, "yes")
    return qid


def _approve(d: Path, num: int) -> str:
    return submission.answer(
        d, "google-verifiable-quantum-circuit-compilation", _offer(d, num), "yes"
    )


class TestApproveWhileBusy:
    def test_three_approvals_go_out_in_order_without_waiting(self, kaggle) -> None:  # type: ignore[no-untyped-def]
        d, fake, alerts = kaggle
        assert _approve(d, 22).startswith("R22 submitted to Kaggle")
        second = _approve(d, 21)
        assert second.startswith("R21 is queued") and "still scoring" in second
        third = _approve(d, 20)
        assert "R20 is queued (#2 of 2" in third
        # Every question closed: nothing waits on the person.
        assert not [i for i in control.open_interactions(d) if i.kind == "submission_approval"]

        # The monitor: R22 still scoring, so nothing is sent and the reason is kept.
        assert submit_queue.process(d) == ""
        assert "still scoring" in submit_queue.pending(d)[0].wait

        # R22 has its score: R21 goes, then R20 once R21 is scored.
        fake.scoring = False
        fake.snapshot()
        assert submit_queue.process(d) == "R21 submitted from the queue"
        fake.scoring = False
        fake.snapshot()
        assert submit_queue.process(d) == "R20 submitted from the queue"
        assert [m.split(":")[0] for m in fake.sent] == ["RF R22", "RF R21", "RF R20"]
        assert submit_queue.pending(d) == []
        assert any("Queued R21 submitted" in a for a in alerts)

    def test_a_refusal_waiting_cant_fix_leaves_the_queue_and_says_why(
        self, kaggle, monkeypatch
    ) -> None:  # type: ignore[no-untyped-def]
        d, fake, alerts = kaggle
        submit_queue.enqueue(d, 21, "x", _said_yes(d, 21), "earlier approvals go first")
        monkeypatch.setattr(
            submission,
            "_send",
            lambda cmd, slug: (1, "400 | Kaggle's reason: notebook version 3 wrote no file"),
        )
        assert "R21 refused" in submit_queue.process(d)
        assert submit_queue.pending(d) == []
        assert alerts and "Queued R21 was not submitted" in alerts[-1]
        assert "wrote no file" in alerts[-1]

    def test_daily_limit_waits_without_calling_kaggle(self, kaggle, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        d, fake, _ = kaggle
        submit_queue.enqueue(d, 21, "x", _said_yes(d, 21), "x")
        reset = (datetime.now() + timedelta(hours=3)).isoformat()
        monkeypatch.setattr(
            submission,
            "daily_allowance",
            lambda d: {
                "remaining": 0,
                "max": 5,
                "after_round": 20,
                "at": "2026-12-24T10:00:00",
                "resets_at": reset,
            },
        )
        assert submit_queue.process(d) == ""
        wait = submit_queue.pending(d)[0].wait
        assert "daily submission limit is used up" in wait and "approve it again" not in wait
        assert fake.sent == []


class TestQueue:
    def test_cancel_before_it_is_sent(self, tmp_path: Path) -> None:
        d = _project(tmp_path)
        submit_queue.enqueue(d, 21, "x", "q-1", "x")
        assert submit_queue.cancel(d, 21).state == "cancelled"
        assert submit_queue.pending(d) == []
        with pytest.raises(KeyError):
            submit_queue.cancel(d, 21)

    def test_the_same_round_is_queued_once(self, tmp_path: Path) -> None:
        d = _project(tmp_path)
        submit_queue.enqueue(d, 21, "x", "q-1", "x")
        submit_queue.enqueue(d, 21, "x", "q-1", "x")
        assert len(submit_queue.pending(d)) == 1

    def test_the_end_of_the_competition_cancels_what_is_left(self, kaggle) -> None:  # type: ignore[no-untyped-def]
        d, fake, alerts = kaggle
        submit_queue.enqueue(d, 21, "x", "q-1", "x")
        (d / "competition_metadata.json").write_text(
            json.dumps({"deadline": "2020-01-01T00:00:00Z"})
        )
        assert "the competition ended" in submit_queue.process(d)
        assert fake.sent == [] and "competition ended" in alerts[-1]

    def test_the_dashboard_view(self, tmp_path: Path) -> None:
        d = _project(tmp_path)
        submit_queue.enqueue(d, 21, "x", "q-1", "Kaggle is still scoring R22")
        v = submit_queue.view(d)
        assert v["queued"][0]["round"] == 21 and v["recent"] == []


def test_old_offers_are_declined_in_one_go(tmp_path: Path) -> None:
    d = _project(tmp_path)
    old, new = _offer(d, 10), _offer(d, 11)
    items = control.load_interactions(d)
    for i in items:
        if i.id == old:
            i.created_at = (datetime.now() - timedelta(days=9)).isoformat(timespec="seconds")
    control._save_interactions(d, items)
    assert submission.clear_old_offers(d, 7) == [10]
    assert [i.id for i in control.open_interactions(d)] == [new]


class TestTheGate:
    """27 Dec, S6E12: two approvals in the same second lost R15's queue item and R14's
    recorded yes; the bulk clear then said "no" to R14, and the queue sent it anyway."""

    def test_two_approvals_in_the_same_moment_both_land(self, kaggle, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        import threading
        import time

        d, fake, _ = kaggle
        fake.scoring = True  # Kaggle busy: both approvals go to the queue
        fake.snapshot()
        offers = {n: _offer(d, n) for n in (14, 15)}
        real_load = submit_queue.load

        def slow_load(art: Path) -> list[submit_queue.Item]:
            items = real_load(art)
            time.sleep(0.05)  # the window two dashboard threads raced through
            return items

        monkeypatch.setattr(submit_queue, "load", slow_load)
        slug = "google-verifiable-quantum-circuit-compilation"
        threads = [
            threading.Thread(target=submission.answer, args=(d, slug, offers[n], "yes"))
            for n in (14, 15)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sorted(i.round for i in submit_queue.pending(d)) == [14, 15]
        answers = {i.id: (i.status, i.answer) for i in control.load_interactions(d)}
        assert answers[offers[14]] == answers[offers[15]] == ("answered", "yes")

    def test_a_round_whose_offer_is_no_longer_yes_is_never_sent(self, kaggle) -> None:  # type: ignore[no-untyped-def]
        d, fake, alerts = kaggle
        qid = _offer(d, 14)
        # The lost-yes state: queued, but its offer still open; then cleared to "no".
        submit_queue.enqueue(d, 14, "x", qid, "earlier approvals go first")
        control.respond(d, qid, "no", "cleared with every offer older than 7 days")
        out = submit_queue.process(d)
        assert out.startswith("R14 not sent") and "'no'" in out
        assert fake.sent == []
        assert submit_queue.pending(d) == []
        assert "Approve it again" in alerts[-1]

    def test_an_offer_with_no_yes_recorded_is_not_sent_either(self, kaggle) -> None:  # type: ignore[no-untyped-def]
        d, fake, _ = kaggle
        submit_queue.enqueue(d, 14, "x", _offer(d, 14), "x")
        assert "no yes recorded" in submit_queue.process(d)
        assert fake.sent == []

    def test_a_no_or_a_bulk_clear_takes_the_round_out_at_once(self, tmp_path: Path) -> None:
        d = _project(tmp_path)
        old = _offer(d, 10)
        submit_queue.enqueue(d, 10, "x", old, "x")
        items = control.load_interactions(d)
        for i in items:
            i.created_at = (datetime.now() - timedelta(days=9)).isoformat(timespec="seconds")
        control._save_interactions(d, items)
        assert submission.clear_old_offers(d, 7) == [10]
        assert submit_queue.pending(d) == []
        assert "cleared" in submit_queue.view(d)["recent"][0]["detail"]

    def test_the_lock_is_reentrant_in_one_thread(self, tmp_path: Path) -> None:
        from researchforge.kaggle.workspace import project_lock

        d = _project(tmp_path)
        with project_lock(d), project_lock(d):
            submit_queue.enqueue(d, 3, "x", "q-3", "x")  # takes it a third time
        assert submit_queue.pending(d)[0].round == 3
