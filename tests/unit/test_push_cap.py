"""Ordinary pushes are capped per machine per hour; the rest go out as one digest.

ntfy.sh's daily message quota is per IP, so every topic on the machine shares it.
On 30 Nov–1 Dec ResearchForge tried 535 pushes in 24 h and used it up, which also
silenced the 7 am brief and the post pack. `tests/fixtures/push_day.json` holds
that day's real push times and priorities (no message text).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from researchforge.notifications import service
from researchforge.notifications.service import Notification, flush_held_pushes, send_notification

FIXTURE = Path(__file__).parent.parent / "fixtures" / "push_day.json"


class Clock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def advance(self, **kw: float) -> None:
        self.now += timedelta(**kw)


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> tuple[list[Notification], Clock]:
    """What reaches ntfy, and a clock the cap reads."""
    reached: list[Notification] = []
    clock = Clock(datetime(2026, 12, 1, 9, 0))

    class FakeDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> FakeDatetime:  # type: ignore[override]
            return clock.now  # type: ignore[return-value]

    monkeypatch.setattr(service, "datetime", FakeDatetime)
    monkeypatch.setattr(service, "_send_ntfy", lambda n: reached.append(n) or True)
    monkeypatch.setenv("NTFY_TOPIC", "a-topic")
    monkeypatch.delenv("RESEARCHFORGE_PUSHES_PER_HOUR", raising=False)
    return reached, clock


def push(message: str, priority: str = "default", topic: str = "") -> bool:
    return send_notification(
        Notification(
            title=f"ResearchForge: {message}", message=message, priority=priority, topic=topic
        )
    )


def test_three_an_hour_go_then_the_rest_wait(wire: tuple[list[Notification], Clock]) -> None:
    reached, clock = wire
    for i in range(5):
        assert push(f"R{i} scored")  # held still counts as accepted
        clock.advance(minutes=1)

    assert [n.message for n in reached] == ["R0 scored", "R1 scored", "R2 scored"]
    log = [json.loads(line) for line in service._NOTIFICATION_LOG.read_text().splitlines()]
    assert [e.get("held", False) for e in log] == [False, False, False, True, True]


def test_failures_and_questions_never_wait(wire: tuple[list[Notification], Clock]) -> None:
    reached, _ = wire
    for i in range(3):
        push(f"R{i} scored")
    push("R4 failed on Kaggle", priority="high")
    push("Submit R5?", priority="urgent")

    assert [n.message for n in reached][-2:] == ["R4 failed on Kaggle", "Submit R5?"]


def test_what_waited_arrives_as_one_digest_in_the_original_words(
    wire: tuple[list[Notification], Clock],
) -> None:
    reached, clock = wire
    for i in range(6):
        push(f"R{i} scored 0.51{i}")
        clock.advance(minutes=2)

    clock.advance(minutes=60)
    assert flush_held_pushes() == 1

    digest = reached[-1]
    assert len(reached) == 4
    assert digest.title == "ResearchForge: 3 updates"
    assert digest.message.splitlines() == [
        "• 09:06 R3 scored 0.513: R3 scored 0.513",
        "• 09:08 R4 scored 0.514: R4 scored 0.514",
        "• 09:10 R5 scored 0.515: R5 scored 0.515",
    ]
    assert flush_held_pushes() == 0  # nothing left


def test_the_next_push_carries_what_waited(wire: tuple[list[Notification], Clock]) -> None:
    reached, clock = wire
    for i in range(4):
        push(f"R{i} scored")
    clock.advance(minutes=61)

    push("R9 scored")

    assert len(reached) == 4
    assert reached[-1].title == "ResearchForge: 2 updates"
    assert reached[-1].message.endswith("R9 scored")


def test_each_topic_gets_its_own_digest(wire: tuple[list[Notification], Clock]) -> None:
    reached, clock = wire
    for i in range(3):
        push(f"filler {i}")
    push("Enveda R7 scored", topic="enveda")
    push("NTL R3 scored", topic="ntl")
    push("Enveda R8 scored", topic="enveda")
    clock.advance(minutes=61)

    assert flush_held_pushes() == 2

    by_topic = {n.topic: n.message for n in reached[3:]}
    assert set(by_topic) == {"enveda", "ntl"}
    assert "Enveda R7" in by_topic["enveda"] and "Enveda R8" in by_topic["enveda"]
    assert by_topic["ntl"] == "NTL R3 scored"  # a single one goes out as itself


def test_a_refused_digest_keeps_waiting(
    wire: tuple[list[Notification], Clock], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, clock = wire
    for i in range(5):
        push(f"R{i} scored")
    clock.advance(minutes=61)
    monkeypatch.setattr(service, "_send_ntfy", lambda n: False)  # ntfy says 429

    assert flush_held_pushes() == 0

    with service._push_budget() as budget:
        assert len(budget["held"]) == 2


def test_the_cap_can_be_lifted(
    wire: tuple[list[Notification], Clock], monkeypatch: pytest.MonkeyPatch
) -> None:
    reached, _ = wire
    monkeypatch.setenv("RESEARCHFORGE_PUSHES_PER_HOUR", "0")
    for i in range(10):
        push(f"R{i} scored")
    assert len(reached) == 10


def test_no_topic_sends_and_holds_nothing(
    wire: tuple[list[Notification], Clock], monkeypatch: pytest.MonkeyPatch
) -> None:
    reached, _ = wire
    monkeypatch.delenv("NTFY_TOPIC")
    for i in range(5):
        assert not push(f"R{i} scored")
    assert reached == []
    assert not service._budget_path().exists()


def test_the_real_day_fits_the_quota(wire: tuple[list[Notification], Clock]) -> None:
    """Replay 30 Nov 17:00 → 1 Dec 17:00: every push, at its real time and priority.

    Without the cap all 535 tried to reach ntfy. With B8 (no empty-launch pushes)
    and the cap, the monitor's 5-minute digest flush included, the whole day is a
    few dozen messages, and every held update still arrives.
    """
    reached, clock = wire
    pushes = json.loads(FIXTURE.read_text())["pushes"]
    assert len(pushes) == 535
    kept = [p for p in pushes if not p["empty_launch"]]  # B8 stops these at the source
    start = datetime.fromisoformat(pushes[0]["at"])
    clock.now = start
    tick = start
    for p in kept:
        at = datetime.fromisoformat(p["at"])
        while tick + timedelta(minutes=5) <= at:
            tick += timedelta(minutes=5)
            clock.now = tick
            flush_held_pushes()
        clock.now = at
        push("an update", priority=p["priority"])
    for _ in range(13):  # the next hour's checks
        clock.advance(minutes=5)
        flush_held_pushes()

    urgent = sum(p["priority"] in service.URGENT_PRIORITIES for p in kept)
    carried = sum(n.message.count("\n") + 1 if n.title.endswith("updates") else 1 for n in reached)
    assert len(reached) <= 24 * 3 + urgent  # 72 ordinary + 27 urgent at most
    assert len(reached) < 535 / 5
    assert carried == len(kept)  # nothing lost
    with service._push_budget() as budget:
        assert budget["held"] == []
