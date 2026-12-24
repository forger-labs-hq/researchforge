"""Inputs Kaggle won't accept in a submission, learned from its own refusal.

Some datasets hold only a pointer to data kept elsewhere: Name That LLM's
``jamesliebel/glm53-*-mirror`` datasets are a 98-byte README each, and the notebook
fetches the real files when it runs. Kaggle calls these "non-versioned" and refuses a
code-competition submission from any notebook that attaches one ("Submission not
allowed: Your Notebook uses non-versioned datasets [...]"). Pinning a version doesn't
help: on Name That LLM those datasets were normal until their owner replaced them with
pointers on 30 Nov 2026 (R138 and R149 were accepted that morning; 23 refusals since,
R157 to R178), and the earlier version with the real files was deleted. Kaggle's API has
no field that marks such a dataset beforehand, so RF learns them from the refusal, which
names each one, and then:

- **withdraws the open offers** of every round that attaches one, saying why (approving
  could only be refused again; Name That LLM's R157, R158 and R159 all used them);
- **queues one fix round** to make a version of the refused round without them;
- **refuses before calling Kaggle** when someone approves such a round anyway;
- **tells every later round** not to attach them.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from researchforge.kaggle.workspace import atomic_write_json, read_json

FILE = "blocked_inputs.json"
_NON_VERSIONED = re.compile(r"non-versioned datasets?\s*\[([^\]]+)\]", re.I)
_REF = re.compile(r"/?datasets/([A-Za-z0-9][\w.-]*/[\w.-]+)")


def parse_refusal(reply: str) -> list[str]:
    """The dataset refs a Kaggle refusal names as non-versioned, in its order."""
    text = reply.replace('\\"', '"')
    m = _NON_VERSIONED.search(text)
    if not m:
        return []
    out: list[str] = []
    for ref in _REF.findall(m.group(1)):
        if ref not in out:
            out.append(ref)
    return out


def load(artifacts_dir: Path) -> dict[str, dict[str, Any]]:
    raw = read_json(artifacts_dir / FILE, {}) or {}
    ds = raw.get("datasets") if isinstance(raw, dict) else None
    return {str(k): dict(v) for k, v in (ds or {}).items() if isinstance(v, dict)}


def learn(artifacts_dir: Path, round_num: int, reply: str) -> list[str]:
    """Record the datasets a refusal names. Returns the ones it didn't know yet."""
    refs = parse_refusal(reply)
    if not refs:
        return []
    known = load(artifacts_dir)
    new = [r for r in refs if r not in known]
    for r in new:
        known[r] = {
            "reason": "non-versioned: Kaggle refuses a submission from a notebook that uses it",
            "first_refused_round": round_num,
            "at": datetime.now().isoformat(timespec="seconds"),
        }
    if new:
        atomic_write_json(artifacts_dir / FILE, {"datasets": known})
    return new


def learn_from_past_refusals(artifacts_dir: Path) -> list[str]:
    """Read refusals recorded before this existed (submissions_refused.jsonl)."""
    from researchforge.kaggle.submission import REFUSED_FILE

    path = artifacts_dir / REFUSED_FILE
    if not path.is_file():
        return []
    new: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict) and isinstance(rec.get("round"), int):
            new += learn(artifacts_dir, rec["round"], str(rec.get("reply") or ""))
    return new


def round_datasets(artifacts_dir: Path, round_num: int) -> list[str]:
    """The datasets a round's notebook attaches, from its proposal."""
    prop = read_json(artifacts_dir / f"proposal_round_{round_num}.json", {}) or {}
    ds = prop.get("dataset_sources") if isinstance(prop, dict) else None
    return [str(d) for d in ds or [] if d]


def _base(ref: str) -> str:
    """``owner/slug`` without a pinned version (``owner/slug/3``)."""
    return "/".join(ref.split("/")[:2])


def blocking(artifacts_dir: Path, round_num: int) -> list[str]:
    """The blocked datasets this round attaches, or []."""
    known = load(artifacts_dir)
    return [d for d in round_datasets(artifacts_dir, round_num) if _base(d) in known]


def why(blocked: list[str]) -> str:
    names = ", ".join(blocked[:4]) + (f" and {len(blocked) - 4} more" if len(blocked) > 4 else "")
    return (
        f"it attaches dataset(s) Kaggle won't accept in a submission ({names}): they hold "
        "only a pointer to data kept elsewhere, which Kaggle calls non-versioned"
    )


def rule_for_rounds(artifacts_dir: Path) -> str:
    """The line every later round gets, or "" when nothing is blocked."""
    known = sorted(load(artifacts_dir))
    if not known:
        return ""
    return (
        "Don't attach these datasets: Kaggle refuses a submission from any notebook that "
        f"uses them (non-versioned): {', '.join(known)}. When a public notebook needs one, "
        "find the same files in a normal dataset, or drop what needs them."
    )


def withdraw_and_fix(artifacts_dir: Path) -> list[str]:
    """Withdraw offers for rounds that attach a blocked dataset; queue one fix round.

    Runs with the monitor's submission checks. Returns a line for each thing done.
    """
    from researchforge.kaggle import control, steering
    from researchforge.kaggle.submission import round_of

    lines = [f"learned: {r} is non-versioned" for r in learn_from_past_refusals(artifacts_dir)]
    withdrawn: list[int] = []
    for item in control.open_interactions(artifacts_dir):
        if item.kind != "submission_approval":
            continue
        num = round_of(item.answer_key, item.question)
        if num is None:
            continue
        blocked = blocking(artifacts_dir, num)
        if not blocked:
            continue
        control.dismiss(
            artifacts_dir,
            item.id,
            f"withdrawn: R{num} can't be submitted because {why(blocked)}. A fix round "
            "makes a version without them.",
        )
        withdrawn.append(num)
    if withdrawn:
        lines.append("withdrew " + ", ".join(f"R{n}" for n in withdrawn))

    # One fix round, for the newest refused round, unless one is already queued for it.
    refused = sorted(
        {
            int(v["first_refused_round"])
            for v in load(artifacts_dir).values()
            if isinstance(v.get("first_refused_round"), int)
        }
    )
    queued = {
        r
        for d in steering.load(artifacts_dir)
        if d.fixes and d.fixes.get("inputs") and isinstance(r := d.fixes.get("round"), int)
    }
    for num in refused[-1:]:
        if num in queued:
            continue
        blocked = blocking(artifacts_dir, num) or sorted(load(artifacts_dir))
        steering.add(
            artifacts_dir,
            (
                f"Fix R{num} so it can be submitted: {why(blocked)}. Make the same notebook "
                "without them: take those files from a normal (versioned) dataset, or drop "
                "the part that needs them, and say what changed. Print `FIX_CHECK: passed "
                "<none of the refused datasets is attached>` (or `FIX_CHECK: failed <why>`): "
                "only a passing fix is offered for submission."
            ),
            via="kaggle",
            fixes={
                "round": num,
                "inputs": blocked,
                "attempt": 1,
                "error": "non-versioned datasets",
            },
        )
        lines.append(f"R{num}: fix round queued first in Up next")
    if withdrawn:
        control.notify(
            artifacts_dir,
            "alert",
            (
                f"{len(withdrawn)} submission offer(s) withdrawn "
                f"({', '.join(f'R{n}' for n in withdrawn)}): they attach datasets Kaggle "
                "won't accept in a submission (non-versioned). A fix round is queued to make "
                "a version without them."
            )[:300],
        )
    return lines
