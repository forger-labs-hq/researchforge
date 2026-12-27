"""Lesson-driven rounds and what they did to a lesson's confidence (roadmap 5.5–5.6).

**Labels (5.6).** A round that acts on a lesson names it in its description ("from
L-001: ..."). Only those rounds count. A round that was merely *shown* a lesson (the
``shown`` table) is kept apart and never moves its confidence.

**Outcome.** The reviewer (4.1) judges the round's step:
- kept: the lesson **held**;
- rejected as a leak, a tampered grader or a lucky seed: **contradicted**;
- rejected as noise, or not reviewable: no evidence either way, recorded as ``unknown``.

**Confidence (5.5)** is computed from those rows, never edited by hand: the number of
projects in its evidence, plus one per held round, minus one per contradicted round.
Two contradictions retire a lesson and the person is told. A proposed lesson with no
new evidence or outcome for ``STALE_DAYS`` fades to ``stale``: still listed, no longer
given to prompts. The person's own ``confirmed`` or ``retired`` in lessons.md is
never overridden, except that two contradictions retire even a confirmed lesson.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from researchforge.lessons import ledger

_FROM = re.compile(r"\bfrom (L-\d{3,})\b", re.IGNORECASE)
STALE_DAYS = 60
CONTRADICTED = ("leak", "tampered grader", "lucky seed")


def acted_on(text: str) -> list[str]:
    """The lessons a round's description says it acts on: "from L-001: ..."."""
    seen: list[str] = []
    for lid in _FROM.findall(text or ""):
        lid = lid.upper()
        if lid not in seen:
            seen.append(lid)
    return seen


def outcome_of(explanation: str | None, kept: bool | None) -> str:
    if kept:
        return "held"
    if explanation in CONTRADICTED:
        return "contradicted"
    return "unknown"


def _date(value: Any) -> datetime | None:
    try:
        d = datetime.fromisoformat(str(value)[:19])
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=UTC)


def recompute(lesson: dict[str, Any], now: datetime | None = None) -> dict[str, Any]:
    """Confidence and status from the evidence and the applied log."""
    now = now or datetime.now(UTC)
    applied = [a for a in lesson.get("applied") or [] if isinstance(a, dict)]
    projects = {
        str(e.get("project"))
        for e in lesson.get("evidence") or []
        if isinstance(e, dict) and e.get("project")
    }
    held = sum(1 for a in applied if a.get("outcome") == "held")
    against = sum(1 for a in applied if a.get("outcome") == "contradicted")
    out = dict(lesson)
    out["confidence"] = max(len(projects), 1) + held - against
    if against >= 2:
        out["status"] = "retired"
    elif lesson["status"] in ("proposed", "stale"):
        dates = [
            d
            for d in (
                [_date(e.get("date")) for e in lesson.get("evidence") or [] if isinstance(e, dict)]
                + [_date(a.get("date")) for a in applied]
            )
            if d is not None
        ]
        fresh = bool(dates) and now - max(dates) <= timedelta(days=STALE_DAYS)
        out["status"] = "proposed" if fresh or not dates else "stale"
    return out


def record_project(art: Path, slug: str) -> list[str]:
    """Read this Kaggle project's rounds for lesson labels; log each outcome once.

    Returns what changed, as lines ("L-001: R12 held").
    """
    import contextlib
    import sqlite3

    from researchforge.kaggle import reviewer

    db = art / "experiment_log.db"
    if not db.is_file():
        return []
    with contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
        rows = conn.execute(
            "select round_num, patch_description from experiments where full_metric is not null"
        ).fetchall()
    labelled = [(int(n), acted_on(str(d or ""))) for n, d in rows]
    labelled = [(n, ids) for n, ids in labelled if ids]
    if not labelled:
        return []
    lessons = {x["id"]: x for x in ledger.all_lessons()}
    changes: list[str] = []
    today = datetime.now(UTC).date().isoformat()
    touched: set[str] = set()
    for n, ids in labelled:
        known = [lid for lid in ids if lid in lessons]
        if not known:
            continue
        try:
            verdict = reviewer.review_round(art, n)
        except Exception:
            verdict = None
        outcome = outcome_of(
            verdict.explanation if verdict else None, verdict.kept if verdict else None
        )
        for lid in known:
            lesson = lessons[lid]
            applied = list(lesson.get("applied") or [])
            if any(a.get("project") == slug and a.get("round") == n for a in applied):
                continue
            applied.append(
                {
                    "project": slug,
                    "round": n,
                    "outcome": outcome,
                    "why": verdict.explanation if verdict else "not reviewable",
                    "date": today,
                }
            )
            lessons[lid] = {**lesson, "applied": applied}
            touched.add(lid)
            changes.append(f"{lid}: R{n} {outcome}")
    for lid in touched:
        before = lessons[lid]["status"]
        after = recompute(lessons[lid])
        ledger.put(after)
        if after["status"] == "retired" and before != "retired":
            changes.append(f"{lid}: retired after two contradicted rounds")
            _notify(lid, after)
    return changes


def refresh_all(now: datetime | None = None) -> list[str]:
    """Recompute every lesson (stale ones fade). Returns what changed."""
    changes = []
    for lesson in ledger.all_lessons():
        after = recompute(lesson, now)
        if after["status"] != lesson["status"] or after["confidence"] != lesson["confidence"]:
            ledger.put(after)
            changes.append(
                f"{lesson['id']}: {lesson['status']} → {after['status']}, "
                f"confidence {lesson['confidence']} → {after['confidence']}"
            )
    return changes


def _notify(lid: str, lesson: dict[str, Any]) -> None:
    try:
        from researchforge.notifications.service import Notification, send_notification

        rounds = ", ".join(
            f"{a.get('project')} R{a.get('round')}"
            for a in lesson.get("applied") or []
            if a.get("outcome") == "contradicted"
        )
        send_notification(
            Notification(
                title=f"ResearchForge: lesson {lid} retired",
                message=f"{lesson['claim'][:160]} was contradicted twice ({rounds}). "
                "Undo it in ~/.researchforge/lessons.md if you disagree.",
            )
        )
    except Exception:
        pass
