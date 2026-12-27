"""The experience log (roadmap 5.7) and priors on idea families (5.8).

``~/.researchforge/experience.db`` holds one row per finished round of every project:
its tags, its idea family, the lessons it acted on, its reward (the step over its parent
on the most trusted score both have: private, then vault, then public, then local),
whether that reward is trusted (anything but local), whether it beat that score's noise,
and its private score when Kaggle shows one. Local only: no code, keys or data.

**Families** are named the same way in every project, from the round's description, so
rows from different competitions can be pooled: "fix validation", "public notebook",
"external data", "ensemble", "tuning", "postprocess", "features", "model", else
"other".

**Priors (5.8).** For a new project, rows whose tags match it give each family a Beta
posterior over "a trusted reward beyond the noise" (Beta(1 + wins, 1 + losses); local
rewards don't count; with the noise unmeasured, the trusted step's sign decides).
Families are ordered by a Thompson draw, so exploration stays; a
project with no matching rows gets no order at all, the same as before.
"""

from __future__ import annotations

import contextlib
import json
import random
import re
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from researchforge.lessons import ledger

DB_FILE = "experience.db"

# First match wins: what a round changes decides its family.
FAMILIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "fix validation",
        re.compile(r"(?i)\b(group(ed)?[ -]?(k-?fold|split|cv|folds?)|leak|validation|cv split)\b"),
    ),
    (
        "public notebook",
        re.compile(r"(?i)\b(public notebook|adopt|re-?run|port(ed)?|kernel|notebook by)\b"),
    ),
    ("external data", re.compile(r"(?i)\b(external|extlib|pretrain(ed)?|massbank|gnps)\b")),
    (
        "ensemble",
        re.compile(
            r"(?i)\b(ensemble|blend|stack(ing)?|averag(e|ing)|vote|fus(e|ed|ion)|rrf|merge|interleave)\b"
        ),
    ),
    ("tuning", re.compile(r"(?i)\b(tun(e|ing)|sweep|hyperparam|learning rate|epochs?|seeds?)\b")),
    (
        "postprocess",
        re.compile(
            r"(?i)\b(post-?process|threshold|calibrat\w*|clip|re-?rank\w*|overlay|gat(e|ed|ing)|aggregat\w*)\b"
        ),
    ),
    (
        "features",
        re.compile(
            r"(?i)\b(features?|encoding|embedding|tf-?idf|n-?gram|fingerprint|similarity|cosine|entropy|matching|peaks?)\b"
        ),
    ),
    (
        "model",
        re.compile(
            r"(?i)\b(model|xgboost|lightgbm|catboost|transformer|bert|cnn|gnn|mlp|neural|rl|reinforce)\b"
        ),
    ),
)

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS rounds (project TEXT NOT NULL, round INTEGER NOT NULL, "
    "family TEXT NOT NULL, tags TEXT NOT NULL, lessons TEXT NOT NULL, reward REAL, "
    "basis TEXT, trusted INTEGER NOT NULL, beyond_noise INTEGER, private REAL, "
    "description TEXT NOT NULL, at TEXT NOT NULL, PRIMARY KEY (project, round))",
)


def family_of(description: str) -> str:
    for name, pattern in FAMILIES:
        if pattern.search(description or ""):
            return name
    return "other"


@contextlib.contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    path = ledger.home() / DB_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(path)) as conn:
        for statement in _SCHEMA:
            conn.execute(statement)
        yield conn
        conn.commit()


def rows_for_kaggle(art: Path, slug: str) -> list[dict[str, Any]]:
    """One row per finished round, from the project's records (read-only)."""
    from researchforge.kaggle import credit
    from researchforge.lessons.facts import kaggle_facts
    from researchforge.lessons.outcomes import acted_on

    rounds = credit._rounds(art)
    if not rounds:
        return []
    scores = credit.trusted_scores(art, rounds)
    maximize = not credit._minimize(art)
    noise = {b: credit.noise_of(art, b) for b in credit.BASIS_ORDER}
    tags = kaggle_facts(art)
    out: list[dict[str, Any]] = []
    for n, r in sorted(rounds.items()):
        if not (r["full_passed"] and r["full_metric"] is not None):
            continue
        desc = str(r.get("patch_description") or "")
        parent = r.get("parent_round_num")
        reward = basis = beyond = None
        if parent is not None:
            for b in credit.BASIS_ORDER:
                mine, theirs = scores[b].get(n), scores[b].get(int(parent))
                if mine is not None and theirs is not None:
                    reward = mine - theirs if maximize else theirs - mine
                    basis = b
                    sd = noise[b]
                    beyond = None if sd is None else reward > 2 * sd
                    break
        out.append(
            {
                "project": slug,
                "round": n,
                "family": family_of(desc),
                "tags": tags,
                "lessons": acted_on(desc),
                "reward": reward,
                "basis": basis,
                "trusted": basis not in (None, "local"),
                "beyond_noise": beyond,
                "private": scores["private"].get(n),
                "description": desc[:200],
            }
        )
    return out


def record(rows: list[dict[str, Any]]) -> int:
    """Write rows (a project's rows replace its earlier ones). Returns how many."""
    now = datetime.now(UTC).isoformat(timespec="seconds")
    with connect() as conn:
        conn.executemany(
            "insert or replace into rounds values (?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    r["project"],
                    r["round"],
                    r["family"],
                    json.dumps(r["tags"], sort_keys=True),
                    json.dumps(r["lessons"]),
                    r["reward"],
                    r["basis"],
                    int(bool(r["trusted"])),
                    None if r["beyond_noise"] is None else int(r["beyond_noise"]),
                    r["private"],
                    r["description"],
                    now,
                )
                for r in rows
            ],
        )
    return len(rows)


def all_rows() -> list[dict[str, Any]]:
    with connect() as conn:
        cur = conn.execute("select * from rounds order by project, round")
        names = [c[0] for c in cur.description]
        rows = [dict(zip(names, row, strict=True)) for row in cur.fetchall()]
    for r in rows:
        r["tags"] = json.loads(r["tags"])
        r["lessons"] = json.loads(r["lessons"])
        r["trusted"] = bool(r["trusted"])
    return rows


def _matches(row_tags: dict[str, list[str]], facts: dict[str, list[str]]) -> bool:
    """A row speaks to a project on the same platform, with the same data shape."""
    for key in ("platform", "data_shape"):
        if set(row_tags.get(key) or []) != set(facts.get(key) or []):
            return False
    return True


def family_priors(
    facts: dict[str, list[str]], rows: list[dict[str, Any]] | None = None, *, seed: int = 0
) -> list[dict[str, Any]]:
    """Families ranked for a project by a Thompson draw over matching trusted rows.

    Empty when no row matches: autorun then keeps its own order.
    """
    rows = all_rows() if rows is None else rows
    tally: dict[str, list[int]] = {}
    for r in rows:
        if not r["trusted"] or r["reward"] is None or not _matches(r["tags"], facts):
            continue
        # Beyond the noise when that score's noise is measured; otherwise the sign of
        # the trusted step (as `kaggle practice` grades "held").
        won = r["beyond_noise"] if r["beyond_noise"] is not None else r["reward"] > 0
        wins_losses = tally.setdefault(r["family"], [0, 0])
        wins_losses[0 if won else 1] += 1
    rng = random.Random(seed)
    ranked = [
        {
            "family": fam,
            "wins": w,
            "losses": lo,
            "mean": (1 + w) / (2 + w + lo),
            "draw": rng.betavariate(1 + w, 1 + lo),
        }
        for fam, (w, lo) in sorted(tally.items())
    ]
    return sorted(ranked, key=lambda x: -x["draw"])


def prior_line(priors: list[dict[str, Any]]) -> str:
    """One line for a proposer: which idea families worked in similar projects."""
    if not priors:
        return ""
    parts = [f"{p['family']} ({p['wins']} of {p['wins'] + p['losses']} held)" for p in priors[:4]]
    return (
        "In similar projects (same platform and data shape), trusted gains beyond the noise "
        "came from these idea families, most promising first: " + ", ".join(parts) + "."
    )
