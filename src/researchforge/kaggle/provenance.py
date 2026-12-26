"""Provenance of every Kaggle round (roadmap 2.1): copied, blended or our own.

Recorded by ResearchForge from the path that made the round, never parsed from the
proposer's free text:

- ``public_rerun``: a public notebook run through ``propose-from-kernel`` unchanged;
- ``public_blend``: a round that attaches other notebooks' outputs (``kernel_sources``)
  to combine them;
- ``own_change``: anything else, a change on its parent.

``lineage`` says whether the round builds on public work: its own kind or credit (a
hand-written patch crediting a public notebook), or any ancestor's (the parent round, or a
round its credit or description names, "on R128").

Rounds from before this existed are tagged once by ``backfill``, with the rules the
benchmarks chat corrected on real logs (``benchmarks/rf_own/collect.py``, 1–2 Dec): a
credit naming a Kaggle notebook, a Kaggler's handle, or public work. Records live in
``round_provenance.json``; a round's record is never rewritten once made at creation.
"""

from __future__ import annotations

import contextlib
import re
import sqlite3
from pathlib import Path
from typing import Any

from researchforge.kaggle.workspace import atomic_write_json, read_json

FILE = "round_provenance.json"
KINDS = ("public_rerun", "public_blend", "own_change")


# ---------------------------------------------------------------------------
# At creation
# ---------------------------------------------------------------------------


def of_proposal(proposal: dict[str, Any]) -> dict[str, Any]:
    """The provenance of a round from its proposal: the path that made it."""
    stamped = proposal.get("provenance")
    if isinstance(stamped, dict) and stamped.get("kind") in KINDS:
        return {"kind": stamped["kind"], "sources": list(stamped.get("sources") or [])}
    # Notebooks ResearchForge pushed itself (rf-*) are earlier rounds, not public work.
    kernels = [
        str(k).strip()
        for k in proposal.get("kernel_sources") or []
        if str(k).strip() and not str(k).strip().rsplit("/", 1)[-1].startswith("rf-")
    ]
    if kernels:
        return {"kind": "public_blend", "sources": kernels}
    return {"kind": "own_change", "sources": []}


def record(artifacts_dir: Path, round_num: int, proposal: dict[str, Any]) -> dict[str, Any]:
    """Record a new round's provenance from its proposal (execute-round calls this)."""
    data = read_json(artifacts_dir / FILE, {}) or {}
    data = data if isinstance(data, dict) else {}
    entry = {**of_proposal(proposal), "by": "creation"}
    data[str(round_num)] = entry
    with contextlib.suppress(OSError):
        atomic_write_json(artifacts_dir / FILE, data)
    return entry


# ---------------------------------------------------------------------------
# Backfill: the corrected text rules, for rounds made before 2.1
# ---------------------------------------------------------------------------

# A Kaggle notebook slug, owner/notebook. Notebooks ResearchForge pushed itself are named
# rf-*, so they aren't someone else's public work; "MS/MS" and "m/z" are not slugs.
_SLUG = re.compile(r"(?<![\w/])([a-z0-9][a-z0-9_-]{2,})/([a-z0-9][a-z0-9_.-]{3,})(?![\w/])")
_NOT_SLUGS = {"ms/ms", "m/z"}
_OUTSIDE = re.compile(r"\bpublic\b|\bnotebooks?\b|\bkernels?\b|\bdatasets?\b|\blb\b|\brecords?\b")
_NOT_HANDLES = {
    "our", "own", "the", "and", "with", "from", "via", "round", "rounds", "project",
    "projects", "standard", "matchms", "claude_observation", "resynthesis", "resynthesize",
}  # fmt: skip
_HANDLE = r"([a-z][a-z0-9_.-]{3,})"
_HANDLE_DIGIT = re.compile(rf"(?:^|\b(?:from|via)\s+){_HANDLE}\b", re.I)
_HANDLE_TITLE = re.compile(rf"(?:^|\b(?:from|via)\s+){_HANDLE}\s+(?:[A-Z][a-z\s]|['\"‘“|])")
_HANDLE_PAREN = re.compile(rf"\({_HANDLE}\)")


def public_notebooks(text: str) -> list[str]:
    out = []
    for m in _SLUG.finditer(text.lower()):
        owner, nb = m.group(1), m.group(2)
        if (
            f"{owner}/{nb}" in _NOT_SLUGS
            or nb.startswith("rf-")
            or owner in ("http", "https")
            or re.fullmatch(r"hyp-\d+", owner)
            or re.fullmatch(r"hyp-\d+", nb)
        ):
            continue
        out.append(f"{owner}/{nb}")
    return out


def _names_kaggler(credit: str) -> bool:
    for part in re.split(r"[;,+]", credit):
        part = part.strip()
        for rx in (_HANDLE_DIGIT, _HANDLE_TITLE, _HANDLE_PAREN):
            for m in rx.finditer(part):
                h = m.group(1)
                if h.lower() in _NOT_HANDLES or re.fullmatch(
                    r"r\d+(-r\d+)?|hyp-\d+|rf-.*", h.lower()
                ):
                    continue
                if rx is not _HANDLE_DIGIT or re.search(r"\d", h):
                    return True
    return False


def is_public_adoption(credit: str | None, description: str) -> bool:
    """A round's own credit names someone else's public Kaggle work (not via parents)."""
    c = (credit or "").lower()
    d = description.lower()
    if c.startswith(("own", "project's own", "projects own")):
        return False
    stripped = re.sub(r"\S*/rf-\S*", "", c)
    if public_notebooks(c) or _OUTSIDE.search(stripped):
        return True
    if _names_kaggler(re.sub(r"\S*/rf-\S*", "", credit or "")):
        return True
    return d.startswith(("adopt public", "public ")) or "public notebook" in d


def backfilled(credit: str | None, description: str) -> dict[str, Any]:
    if is_public_adoption(credit, description):
        return {"kind": "public_rerun", "sources": public_notebooks(credit or ""), "by": "backfill"}
    return {"kind": "own_change", "sources": [], "by": "backfill"}


# ---------------------------------------------------------------------------
# Reading it back
# ---------------------------------------------------------------------------


def _rows(artifacts_dir: Path) -> list[dict[str, Any]]:
    db = artifacts_dir / "experiment_log.db"
    if not db.exists():
        return []
    try:
        with contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            cols = {r[1] for r in conn.execute("pragma table_info(experiments)")}
            credit = "source_credit" if "source_credit" in cols else "NULL"
            parent = "parent_round_num" if "parent_round_num" in cols else "NULL"
            return [
                dict(r)
                for r in conn.execute(
                    f"select round_num, {credit} as credit, {parent} as parent, "  # noqa: S608
                    "patch_description as descr from experiments order by round_num"
                )
            ]
    except sqlite3.Error:
        return []


def _direct(entry: dict[str, Any]) -> bool:
    return entry["kind"] != "own_change" or bool(entry.get("credits_public"))


def table(artifacts_dir: Path) -> dict[int, dict[str, Any]]:
    """Every round's provenance: kind, sources, how it was recorded, and lineage."""
    rows = _rows(artifacts_dir)
    saved = read_json(artifacts_dir / FILE, {}) or {}
    saved = saved if isinstance(saved, dict) else {}
    own: dict[int, dict[str, Any]] = {}
    parents: dict[int, set[int]] = {}
    for r in rows:
        n = int(r["round_num"])
        entry = saved.get(str(n))
        own[n] = (
            dict(entry)
            if isinstance(entry, dict) and entry.get("kind") in KINDS
            else backfilled(r["credit"], r["descr"] or "")
        )
        # A hand-written patch whose credit names public work still builds on it.
        own[n]["credits_public"] = is_public_adoption(r["credit"], r["descr"] or "")
        refs = {
            int(m) for m in re.findall(r"\bR(\d+)\b", f"{r['credit'] or ''} {r['descr'] or ''}")
        }
        if r["parent"] is not None:
            refs.add(int(r["parent"]))
        parents[n] = {x for x in refs if x != n}
    memo: dict[int, bool] = {}

    def public(n: int, seen: frozenset[int] = frozenset()) -> bool:
        if n in memo:
            return memo[n]
        if n in seen or n not in own:
            return False
        v = _direct(own[n]) or any(public(p, seen | {n}) for p in parents.get(n, ()))
        memo[n] = v
        return v

    for n, entry in own.items():
        entry["lineage"] = "public" if public(n) else "own"
    return own


def summary(artifacts_dir: Path) -> dict[str, int]:
    """Rounds, how many credit public work directly, build on it, and are clean own."""
    t = table(artifacts_dir)
    return {
        "rounds": len(t),
        "public_directly": sum(1 for e in t.values() if _direct(e)),
        "public_lineage": sum(1 for e in t.values() if e["lineage"] == "public"),
        "own": sum(1 for e in t.values() if e["lineage"] == "own"),
    }
