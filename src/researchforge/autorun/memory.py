"""What the loop has already tried and found fruitless, kept across launches.

Unattended auto-run starts a fresh loop every few rounds, so anything held only
in memory is forgotten at the next launch. On Spooky that meant the same failed
merge was proposed seven launches in a row. These facts live in the project
database's `meta` table instead, next to the graph they describe.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

_FAILED_MERGES = "autorun.failed_merges"
_DRY_RESYNTHESIS = "autorun.dry_resynthesis"


def _read(conn: sqlite3.Connection, key: str) -> Any:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    if row is None:
        return None
    try:
        return json.loads(row[0])
    except (TypeError, ValueError):
        return None  # a damaged entry is forgotten, never fatal


def _write(conn: sqlite3.Connection, key: str, value: Any) -> None:
    with conn:
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
            (key, json.dumps(value, sort_keys=True)),
        )


def failed_merges(conn: sqlite3.Connection) -> set[frozenset[str]]:
    """Pairs whose merge could not be planned; they are not proposed again."""
    stored = _read(conn, _FAILED_MERGES)
    if not isinstance(stored, dict):
        return set()
    return {frozenset(pair.split("+")) for pair in stored if pair.count("+") == 1}


def record_failed_merge(conn: sqlite3.Connection, left: str, right: str, reason: str) -> None:
    stored = _read(conn, _FAILED_MERGES)
    entries: dict[str, str] = stored if isinstance(stored, dict) else {}
    entries["+".join(sorted((left, right)))] = reason[:500]
    _write(conn, _FAILED_MERGES, entries)


def dry_resynthesis(conn: sqlite3.Connection) -> dict[str, int]:
    """Nodes where asking for new ideas returned none, with the pool size then.

    The loop asks again only once the hypothesis pool has changed since.
    """
    stored = _read(conn, _DRY_RESYNTHESIS)
    if not isinstance(stored, dict):
        return {}
    return {str(node): int(size) for node, size in stored.items() if isinstance(size, int)}


def record_dry_resynthesis(conn: sqlite3.Connection, node_id: str, pool_size: int) -> None:
    entries = dry_resynthesis(conn)
    entries[node_id] = pool_size
    _write(conn, _DRY_RESYNTHESIS, entries)
