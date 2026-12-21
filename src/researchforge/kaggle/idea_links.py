"""Which pool idea a round tried, and whether its failure was the idea's fault.

Prioritisation learns from each source's track record, so both facts must be
right. Before this, a round was linked to its idea only when the first 60
characters of text matched, and a notebook round never matched at all: its
proposal names the notebook by ref (``source_credit``), while the pool entry
keeps that ref in ``kernel_ref``. On Name That LLM 92 of 195 rounds were linked.
And every failed round counted as "failed", including 155 notebooks Kaggle
refused to create (B9) and every round its weekly GPU quota turned away.

A round now links by the pool idea's id when the proposal names one, then by the
notebook ref, then by text; and a failure caused by Kaggle or the machine is
labelled ``infrastructure``, never held against the idea.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from researchforge.execution.log_signals import INFRASTRUCTURE_PATTERNS
from researchforge.kaggle.workspace import read_json
from researchforge.storage.db import db_connection

IMPROVED, NO_IMPROVEMENT, FAILED = "improved", "no_improvement", "failed"
INFRASTRUCTURE, PENDING = "infrastructure", "pending"

# Kaggle's and the round runner's own words for "the idea never got to run".
_KAGGLE_INFRASTRUCTURE = re.compile(
    r"Push failed|Kernel push error|refused the push|weekly GPU quota|"
    r"no longer has the notebook|\(404\)|Too Many Requests|\b429\b|output couldn't be downloaded|"
    r"Colab (?:refused|exit None|is not ready)|could not (?:start|reach) (?:the )?(?:VM|runtime)",
    re.IGNORECASE,
)
_STILL_RUNNING = re.compile(
    r"still running on Kaggle|output couldn't be downloaded; collected again", re.IGNORECASE
)


def idea_id(idea: str) -> str:
    """A short id for a pool idea that a proposal can name it by."""
    key = idea.strip().lower()[:60]
    return "i-" + hashlib.sha1(key.encode()).hexdigest()[:8]


def classify_outcome(improved: bool, error: str | None) -> str:
    """What a round says about its idea: improved, no_improvement, failed, or not yet known.

    ``infrastructure``: Kaggle or the machine stopped it before the idea was
    measured (a refused push, the weekly GPU quota, a notebook Kaggle lost, out of
    memory, a dropped connection). ``pending``: still running on Kaggle; the
    monitor corrects the outcome when it finishes.
    """
    if improved:
        return IMPROVED
    if not error:
        return NO_IMPROVEMENT
    if _STILL_RUNNING.search(error):
        return PENDING
    if _KAGGLE_INFRASTRUCTURE.search(error):
        return INFRASTRUCTURE
    if any(pattern.search(error) for _, pattern in INFRASTRUCTURE_PATTERNS):
        return INFRASTRUCTURE
    return FAILED


def _text_key(text: Any) -> str:
    return str(text or "").strip().lower()[:60]


def find_idea(pool: list[dict[str, Any]], proposal: dict[str, Any]) -> tuple[int, str] | None:
    """The pool entry a proposal tried, and how it was found: id, notebook, or text.

    An untested entry is preferred; a notebook already tried and re-run (a new
    version, say) links to its existing entry.
    """
    wanted_id = str(proposal.get("idea_id") or "").strip()
    credit = str(proposal.get("source_credit") or "").strip().lower()
    keys = {_text_key(proposal.get(k)) for k in ("hypothesis", "source_credit", "title")} - {""}

    def first(match: Any) -> int | None:
        hits = [i for i, h in enumerate(pool) if isinstance(h, dict) and match(h)]
        untested = [i for i in hits if not pool[i].get("tested")]
        chosen = untested or hits
        return chosen[0] if chosen else None

    if wanted_id:
        found = first(lambda h: idea_id(str(h.get("idea") or "")) == wanted_id)
        if found is not None:
            return found, "id"
    if credit:
        found = first(lambda h: str(h.get("kernel_ref") or "").strip().lower() == credit)
        if found is not None:
            return found, "notebook"
    if keys:
        found = first(lambda h: _text_key(h.get("idea")) in keys)
        if found is not None:
            return found, "text"
    return None


_NOTEBOOK_REF = re.compile(r"^[\w.-]+/[\w.-]+$")


def is_notebook_run(proposal: dict[str, Any]) -> bool:
    """Whether a round ran a public notebook as a whole (its credit is a notebook ref).

    Such a round tests the notebook, not one technique the watcher pulled out of
    it (a notebook feeds many pool ideas), so it is a source of its own.
    """
    return bool(_NOTEBOOK_REF.match(str(proposal.get("source_credit") or "").strip()))


def relink_report(artifacts_dir: Path) -> dict[str, Any]:
    """What linking by id/notebook/text and relabelling failures would change. Writes nothing.

    Each round is read from its archived proposal (``proposal_round_<n>.json``) and
    the experiment log; the pool file is read as it is. A round that ran a whole
    public notebook with no pool entry for it is counted under ``notebook_runs``;
    ``no_proposal`` rounds have no archived proposal to read.
    """
    pool = read_json(artifacts_dir / "pending_hypotheses.json", [])
    pool = [h for h in pool if isinstance(h, dict)] if isinstance(pool, list) else []
    linked_now = {h.get("tested_in_round") for h in pool if h.get("tested_in_round")}
    rounds: dict[int, tuple[bool, str | None]] = {}
    db = artifacts_dir / "experiment_log.db"
    if db.is_file():
        with db_connection(f"file:{db}?mode=ro", uri=True) as conn:
            for num, improved, reason in conn.execute(
                "SELECT round_num, full_improved, rejected_reason FROM experiments"
            ):
                rounds[int(num)] = (bool(improved), reason)

    report: dict[str, Any] = {
        "rounds": len(rounds),
        "linked_before": len(linked_now & set(rounds)),
        "linked_after": 0,
        "by": {"already": 0, "id": 0, "notebook": 0, "text": 0},
        "notebook_runs": [],
        "no_proposal": [],
        "unlinked": [],
        "relabelled": {},
    }
    for num in sorted(rounds):
        improved, reason = rounds[num]
        if num in linked_now:
            report["by"]["already"] += 1
            report["linked_after"] += 1
        else:
            proposal = read_json(artifacts_dir / f"proposal_round_{num}.json", None)
            hit = find_idea(pool, proposal) if isinstance(proposal, dict) else None
            if not isinstance(proposal, dict):
                report["no_proposal"].append(num)
            elif hit is None and is_notebook_run(proposal):
                report["notebook_runs"].append(num)
            elif hit is None:
                report["unlinked"].append(num)
            else:
                report["by"][hit[1]] += 1
                report["linked_after"] += 1
        old = IMPROVED if improved else (FAILED if reason else NO_IMPROVEMENT)
        new = classify_outcome(improved, reason)
        if new != old:
            change = f"{old} -> {new}"
            report["relabelled"][change] = report["relabelled"].get(change, 0) + 1
    return report
