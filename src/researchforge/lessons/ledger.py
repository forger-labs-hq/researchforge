"""The lessons ledger (roadmap 5.1).

``~/.researchforge/lessons.db`` is the store. ``~/.researchforge/lessons.md`` is a view
in the seed file's format (``docs_plans/lessons-seed.md``: a ``### L-001: title``
heading, then one fenced YAML block per lesson). The person edits it: a changed claim,
a lesson set to ``status: retired`` (a veto) or ``confirmed``. On the next sync their
edits win, then the view is written again from the store.

Evidence is copied into each lesson, never linked: project folders can disappear.
No keys, personal data, competition data or other people's code go in a lesson.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import sqlite3
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import yaml

from researchforge.config.registry import researchforge_home

DB_FILE = "lessons.db"
MD_FILE = "lessons.md"

KINDS = ("validation", "final_pick", "idea_worked", "idea_failed", "infra")
DELIVERY = ("prompt", "code")
STATUSES = ("proposed", "confirmed", "stale", "retired")
TAG_KEYS = ("platform", "task_type", "metric", "data_shape", "compute")
_ID = re.compile(r"^L-\d{3,}$")
# A heading, any prose before the block (an erratum: kept as the lesson's note), the block.
_BLOCK = re.compile(
    r"^### (L-\d{3,})(?::[ \t]*([^\n]*))?\n((?:(?!### |```)[^\n]*\n)*?)```yaml\n(.*?)^```",
    re.M | re.S,
)
FIELDS = (
    "id",
    "claim",
    "kind",
    "delivery",
    "code_status",
    "status",
    "confidence",
    "tags",
    "evidence",
    "credit",
    "applied",
)

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS lessons (id TEXT PRIMARY KEY, record TEXT NOT NULL, "
    "updated_at TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    # Which lessons each round was shown (5.2), so 5.5 can credit or blame them.
    "CREATE TABLE IF NOT EXISTS shown (project TEXT NOT NULL, round INTEGER NOT NULL, "
    "lesson_id TEXT NOT NULL, at TEXT NOT NULL, PRIMARY KEY (project, round, lesson_id))",
)


class LessonError(ValueError):
    """A lesson doesn't fit the schema; the message says which field."""


def home() -> Path:
    return researchforge_home()


def db_file() -> Path:
    return home() / DB_FILE


def md_file() -> Path:
    return home() / MD_FILE


@contextlib.contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    path = db_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(path)) as conn:
        for statement in _SCHEMA:
            conn.execute(statement)
        yield conn
        conn.commit()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return [str(value)]


def _plain(value: Any) -> Any:
    """YAML reads 2026-12-10 as a date: kept as the text it was written as."""
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def validate(raw: dict[str, Any], title: str = "", note: str = "") -> dict[str, Any]:
    """The lesson in its fixed shape, or LessonError naming what's wrong."""
    raw = _plain(raw)
    lid = str(raw.get("id", ""))
    if not _ID.match(lid):
        raise LessonError(f"id {lid!r} isn't L-NNN")
    claim = str(raw.get("claim") or "").strip()
    if not claim:
        raise LessonError(f"{lid}: no claim")
    checks = (("kind", KINDS), ("delivery", DELIVERY), ("status", STATUSES))
    for key, allowed in checks:
        if raw.get(key) not in allowed:
            raise LessonError(f"{lid}: {key} {raw.get(key)!r} isn't one of {', '.join(allowed)}")
    try:
        confidence = int(raw.get("confidence", 0))
    except (TypeError, ValueError):
        raise LessonError(f"{lid}: confidence isn't a whole number") from None
    tags = raw.get("tags") or {}
    if not isinstance(tags, dict):
        raise LessonError(f"{lid}: tags isn't a mapping")
    evidence = raw.get("evidence") or []
    if not isinstance(evidence, list):
        raise LessonError(f"{lid}: evidence isn't a list")
    applied = raw.get("applied") or []
    if not isinstance(applied, list):
        raise LessonError(f"{lid}: applied isn't a list")
    return {
        "id": lid,
        "title": str(raw.get("title") or title or "").strip(),
        "note": str(raw.get("note") or note or "").strip(),
        "claim": " ".join(claim.split()),
        "kind": raw["kind"],
        "delivery": raw["delivery"],
        "code_status": raw.get("code_status"),
        "status": raw["status"],
        "confidence": confidence,
        "tags": {k: _list(tags.get(k)) or ["any"] for k in TAG_KEYS},
        "evidence": evidence,
        "credit": raw.get("credit"),
        "applied": applied,
    }


def parse_markdown(text: str) -> list[dict[str, Any]]:
    """Every lesson in a seed-format file (the schema's own ``L-NNN`` example is skipped)."""
    out: list[dict[str, Any]] = []
    for heading_id, title, prose, block in _BLOCK.findall(text):
        try:
            raw = yaml.safe_load(block)
        except yaml.YAMLError as exc:
            raise LessonError(f"{heading_id}: the YAML doesn't parse: {exc}") from None
        if not isinstance(raw, dict):
            raise LessonError(f"{heading_id}: the block isn't a mapping")
        if str(raw.get("id")) != heading_id:
            raise LessonError(f"heading {heading_id} holds id {raw.get('id')!r}")
        note = "\n".join(
            line[1:].strip() if line.startswith(">") else line.strip()
            for line in prose.strip().splitlines()
        ).strip()
        out.append(validate(raw, title, note))
    return out


_HEADER = """# ResearchForge lessons

What ResearchForge learned across projects (roadmap group 5). Edit freely: change a
claim, set `status: retired` to veto a lesson, or `status: confirmed` to confirm one.
Your edits win on the next `researchforge lessons sync` (any lessons command syncs
first). Delete nothing: a lesson removed here stays in the ledger; retire it instead.

A lesson seen in one project is `proposed`: it advises and never blocks. It becomes
`confirmed` when a second project agrees or you confirm it. `delivery: code` lessons are
fixed in ResearchForge's code and never given to prompts.
"""


def render_markdown(lessons: list[dict[str, Any]]) -> str:
    parts = [_HEADER]
    for lesson in sorted(lessons, key=lambda x: _sort_id(x["id"])):
        body = {k: lesson[k] for k in FIELDS if k in lesson}
        block = yaml.safe_dump(body, sort_keys=False, allow_unicode=True, width=88)
        title = f": {lesson['title']}" if lesson.get("title") else ""
        note = ""
        if lesson.get("note"):
            note = "\n".join(f"> {line}" if line else ">" for line in lesson["note"].splitlines())
            note += "\n\n"
        parts.append(f"### {lesson['id']}{title}\n\n{note}```yaml\n{block}```\n")
    return "\n".join(parts)


def _sort_id(lid: str) -> int:
    return int(lid.split("-", 1)[1])


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _put(conn: sqlite3.Connection, lesson: dict[str, Any]) -> str:
    """Insert or replace; returns "added", "updated" or "unchanged"."""
    row = conn.execute("select record from lessons where id = ?", (lesson["id"],)).fetchone()
    record = json.dumps(lesson, sort_keys=True)
    if row is not None and row[0] == record:
        return "unchanged"
    conn.execute(
        "insert into lessons (id, record, updated_at) values (?, ?, ?) "
        "on conflict(id) do update set record = excluded.record, updated_at = excluded.updated_at",
        (lesson["id"], record, _now()),
    )
    return "updated" if row is not None else "added"


def put(lesson: dict[str, Any]) -> str:
    """Store one lesson RF changed (an outcome, a confidence), keeping the person's
    pending edits in lessons.md: they are read first, then the view is rewritten."""
    lesson = validate(lesson)
    sync()
    with connect() as conn:
        result = _put(conn, lesson)
    sync()
    return result


def all_lessons() -> list[dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute("select record from lessons").fetchall()
    return sorted((json.loads(r[0]) for r in rows), key=lambda x: _sort_id(x["id"]))


def get(lesson_id: str) -> dict[str, Any] | None:
    return next((x for x in all_lessons() if x["id"] == lesson_id), None)


def sync() -> dict[str, int]:
    """The person's edits in lessons.md win; then the view is written from the store."""
    counts = {"added": 0, "updated": 0, "unchanged": 0}
    md = md_file()
    with connect() as conn:
        row = conn.execute("select value from meta where key = 'md_sha'").fetchone()
        if md.is_file():
            text = md.read_text(encoding="utf-8")
            if row is None or row[0] != _sha(text):
                for lesson in parse_markdown(text):
                    counts[_put(conn, lesson)] += 1
        rows = conn.execute("select record from lessons").fetchall()
        lessons = [json.loads(r[0]) for r in rows]
        view = render_markdown(lessons)
        conn.execute(
            "insert into meta (key, value) values ('md_sha', ?) "
            "on conflict(key) do update set value = excluded.value",
            (_sha(view),),
        )
    if lessons or md.is_file():
        md.write_text(view, encoding="utf-8")
    return counts


def import_file(path: Path) -> dict[str, int]:
    """Bring a seed-format file into the ledger (after syncing the person's edits)."""
    lessons = parse_markdown(path.read_text(encoding="utf-8"))
    if not lessons:
        raise LessonError(f"{path} holds no lessons in the seed format")
    sync()
    counts = {"added": 0, "updated": 0, "unchanged": 0}
    with connect() as conn:
        for lesson in lessons:
            counts[_put(conn, lesson)] += 1
    sync()
    return counts


def record_shown(project: str, round_num: int, lesson_ids: list[str]) -> None:
    """Which lessons a round was shown (5.2)."""
    if not lesson_ids:
        return
    with connect() as conn:
        conn.executemany(
            "insert or ignore into shown (project, round, lesson_id, at) values (?, ?, ?, ?)",
            [(project, round_num, lid, _now()) for lid in lesson_ids],
        )


def shown(project: str, round_num: int | None = None) -> list[tuple[int, str]]:
    with connect() as conn:
        if round_num is None:
            rows = conn.execute(
                "select round, lesson_id from shown where project = ? order by round, lesson_id",
                (project,),
            ).fetchall()
        else:
            rows = conn.execute(
                "select round, lesson_id from shown where project = ? and round = ? "
                "order by lesson_id",
                (project, round_num),
            ).fetchall()
    return [(int(r), str(lid)) for r, lid in rows]
