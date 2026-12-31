"""The whole S6E12 night of 30–31 Dec 2026, replayed against a made-up Kaggle.

Each fix (0.4.75–0.4.79) has its own test; this one runs them together, in the night's
order, through the real queue, so one fix can't undo another:

1. 18:36 IST: R66 reaches Kaggle, but a restart mid-send leaves it unrecorded, and an
   older version marks it "refused: left no submission file".
2. Overnight the Mac has no DNS: an older version turned the failed sends of R58 and R64
   into refusals; R56, R48 and R41 are still queued.
3. Kaggle's submission list answers 429 for a while.
4. The network is back after midnight UTC: R66 is recorded from Kaggle's list (not sent
   again), R58 and R64 get their approvals back, and all five go out, each once.
5. R66's record is written on the new day but counts on the day Kaggle took it, so all
   five of the new day's slots are free; a sixth approval waits for tomorrow.

Only the send log, queue and listing are used: no competition data, no real Kaggle.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from researchforge.kaggle import control, rate_limit, submission, submit_queue

SLUG = "playground-series-s6e12"
DNS = (
    "HTTPSConnectionPool(host='api.kaggle.com', port=443): Max retries exceeded with url: "
    "/v1/competitions.CompetitionApiService/ListSubmissions (Caused by NameResolutionError)"
)


class Kaggle:
    """Kaggle as the night saw it: a submission list, DNS that comes and goes, 429s."""

    def __init__(self, art: Path) -> None:
        self.art = art
        self.dns = True
        self.send_dns = True  # DNS can also drop between the list check and the send
        self.list_429 = False
        self.rows: list[dict[str, str]] = []
        self.sent: list[int] = []

    def take(self, n: int, when: datetime) -> None:
        self.rows.append(
            {
                "ref": str(60720000 + n),
                "date": when.strftime("%Y-%m-%d %H:%M:%S"),
                "description": f"RF R{n}: round {n}",
            }
        )
        self.snapshot()

    def snapshot(self) -> None:
        listing = [{"date": r["date"], "description": r["description"]} for r in self.rows]
        (self.art / "submissions.json").write_text(
            json.dumps({"max_daily": 5, "submissions": listing})
        )

    def on_kaggle(self, slug: str, n: int) -> list[dict[str, str]] | None:
        if not self.dns:
            return None
        if self.list_429:
            rate_limit.hit()
            return None
        rate_limit.ok()
        return [r for r in self.rows if r["description"].startswith(f"RF R{n}:")]

    def send(self, cmd: list[str], slug: str) -> tuple[int, str]:
        if not (self.dns and self.send_dns):
            return 1, DNS
        n = int(cmd[-1])
        assert n not in self.sent, f"R{n} sent twice"
        self.sent.append(n)
        self.take(n, datetime.now(UTC))
        return 0, f"Successfully submitted to {slug}"


@pytest.fixture
def night(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Kaggle]:
    from researchforge.kaggle import cli

    art = tmp_path / f".overnight_{SLUG}"
    art.mkdir()
    (art / "competition_metadata.json").write_text(json.dumps({"deadline": "2099-01-01"}))
    kaggle = Kaggle(art)
    monkeypatch.setattr(submission, "on_kaggle", kaggle.on_kaggle)
    monkeypatch.setattr(submission, "_send", kaggle.send)
    monkeypatch.setattr(submission, "submit_command", lambda a, s, n, m: ["kaggle", "-r", str(n)])
    monkeypatch.setattr(cli, "_submission_check", lambda slug, a: kaggle.snapshot())
    monkeypatch.setattr(control, "notify", lambda a, kind, text, **k: True)
    return art, kaggle


def _approve(art: Path, n: int) -> str:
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
    submit_queue.enqueue(art, n, f"round {n}", qid, "approved")
    return qid


def _as_an_older_version_left_it(art: Path, n: int, detail: str) -> None:
    items = submit_queue.load(art)
    item = next(i for i in items if i.round == n)
    item.state, item.detail, item.updated_at = "refused", detail, submit_queue._now()
    submit_queue._save(art, items)
    control.reopen(art, item.qid, f"Not submitted: {detail}")


def _drain(art: Path, times: int = 12) -> None:
    for _ in range(times):
        submit_queue.reconcile(art)
        submit_queue.process(art)


def test_the_night_of_30_december(night: tuple[Path, Kaggle]) -> None:
    art, kaggle = night
    yesterday = datetime.now(UTC) - timedelta(days=1)

    # 1. R66 reached Kaggle yesterday; an older version then marked it refused.
    _approve(art, 66)
    kaggle.take(66, yesterday)
    _as_an_older_version_left_it(art, 66, "R66 left no submission file")

    # 2. No DNS: R58 and R64 were turned into refusals by an older version; three wait.
    for n in (58, 64, 56, 48, 41):
        _approve(art, n)
    kaggle.dns = False
    for n in (58, 64):
        _as_an_older_version_left_it(art, n, f"Kaggle refused: {DNS}")
    _drain(art)
    assert kaggle.sent == []
    queued = submit_queue.pending(art)
    assert [i.round for i in queued] == [56, 48, 41]
    # One at a time: the head waits on Kaggle's list; none is refused, every yes stands.
    assert "couldn't be read" in queued[0].wait
    assert all(i.state == "queued" for i in queued)

    # DNS drops between the list check and the send: a wait again, not a refusal.
    kaggle.dns, kaggle.send_dns = True, False
    _drain(art, 2)
    head = submit_queue.pending(art)[0]
    assert kaggle.sent == [] and "Kaggle couldn't be reached" in head.wait
    assert all(i.state == "queued" for i in submit_queue.pending(art))
    kaggle.send_dns = True

    # 3. The network is back but Kaggle's list answers 429: still nothing is sent.
    kaggle.dns, kaggle.list_429 = True, True
    _drain(art, 3)
    assert kaggle.sent == [] and rate_limit.wait_left() > 0

    # 4. All clear: R66 recorded from the list, R58 and R64 restored, five sends, once each.
    kaggle.list_429 = False
    rate_limit.ok()
    _drain(art)
    assert sorted(kaggle.sent) == [41, 48, 56, 58, 64]
    states = {i.round: i.state for i in submit_queue.load(art)}
    assert states == {66: "sent", 58: "sent", 64: "sent", 56: "sent", 48: "sent", 41: "sent"}
    r66 = next(i for i in submit_queue.load(art) if i.round == 66)
    assert "Already on Kaggle as 60720066" in r66.detail
    assert [r["description"][:7] for r in kaggle.rows].count("RF R66:") == 1

    # 5. R66 counts yesterday, so today's five went out; a sixth waits for tomorrow.
    left = submission.daily_allowance(art)
    assert left is not None and left["remaining"] == 0
    _approve(art, 7)
    _drain(art, 3)
    assert 7 not in kaggle.sent
    held = submit_queue.pending(art)
    assert [i.round for i in held] == [7] and "daily submission limit" in held[0].wait
