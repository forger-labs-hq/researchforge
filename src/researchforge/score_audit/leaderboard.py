"""Local scores against the leaderboard, for rounds measured on both.

A Kaggle project records each round's local score in ``experiment_log.db`` and
Kaggle's public score in ``submissions.json`` (the submission's description names
the round: "RF R81: …"). Where both exist for the same round, they should roughly
agree. A gap far wider than leaderboard noise means the local score measures
something the leaderboard doesn't: a leak, a different metric, or a validation set
unlike the test set. Enveda's first own rounds read 0.931–0.936 locally and
0.200–0.208 publicly.

Both files are read as they are (the database with ``mode=ro``); nothing is
submitted to measure anything.
"""

from __future__ import annotations

import contextlib
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path

# Kaggle's error bar on a score between 0 and 1 is at most 0.5/sqrt(n) for a public
# set of n rows; 0.05 is that bound at n = 100. A gap three times that is not noise
# on any public set of 100 rows or more.
_UNIT_BAR = 0.05
_UNIT_GAP = 3 * _UNIT_BAR
# Scores outside 0–1 (RMSE, instruction counts) have no bound to size an error bar
# from, so only a gap of more than this share of the score itself is flagged.
_RELATIVE_GAP = 0.10


@dataclass(frozen=True)
class Pair:
    round_num: int
    local: float
    public: float
    date: str


@dataclass(frozen=True)
class Comparison:
    pairs: list[Pair]
    beyond: list[Pair]  # pairs whose gap is far wider than leaderboard noise
    threshold: str  # the rule used, in words
    rank_agreement: float | None  # Spearman over the pairs, once there are 3 or more


def local_scores(artifacts_dir: Path) -> dict[int, float]:
    """Rounds that passed their local run, with their local score (read-only)."""
    db = artifacts_dir / "experiment_log.db"
    if not db.is_file():
        return {}
    out: dict[int, float] = {}
    try:
        with contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
            rows = conn.execute(
                "SELECT round_num, full_metric FROM experiments "
                "WHERE full_passed = 1 AND full_metric IS NOT NULL"
            ).fetchall()
    except sqlite3.Error:
        return {}
    for num, metric in rows:
        try:
            value = float(metric)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            out[int(num)] = value
    return out


def _gap_too_wide(local: float, public: float) -> bool:
    if 0.0 <= local <= 1.0 and 0.0 <= public <= 1.0:
        return abs(local - public) > _UNIT_GAP
    scale = max(abs(local), abs(public))
    return scale > 0 and abs(local - public) > _RELATIVE_GAP * scale


def _threshold_words(pairs: list[Pair]) -> str:
    if all(0.0 <= v <= 1.0 for p in pairs for v in (p.local, p.public)):
        return (
            f"a gap over {_UNIT_GAP:.2f}: three times the widest leaderboard error bar "
            f"on a public set of 100 rows or more (0.5/sqrt(100) = {_UNIT_BAR:.2f})"
        )
    return (
        f"a gap over {_RELATIVE_GAP:.0%} of the score (scores outside 0–1 give no bound "
        "to size an error bar from)"
    )


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    return cov / math.sqrt(vx * vy) if vx and vy else None


def compare(artifacts_dir: Path) -> Comparison:
    from researchforge.kaggle.submission import leaderboard_by_round

    local = local_scores(artifacts_dir)
    board = leaderboard_by_round(artifacts_dir)
    pairs = sorted(
        (
            Pair(num, local[num], float(row["public"]), str(row.get("date") or ""))
            for num, row in board.items()
            # A public score of exactly 0 is nearly always a broken submission file,
            # which says nothing about the local score.
            if num in local and row.get("public") not in (None, 0.0)
        ),
        key=lambda p: (p.date, p.round_num),
    )
    beyond = [p for p in pairs if _gap_too_wide(p.local, p.public)]
    return Comparison(
        pairs=pairs,
        beyond=beyond,
        threshold=_threshold_words(pairs) if pairs else "",
        rank_agreement=spearman([p.local for p in pairs], [p.public for p in pairs]),
    )
