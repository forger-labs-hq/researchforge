"""How much a benchmark's score moves on its own: the noise floor a gain must clear.

Two measurements, both from what the baseline already produced:

- **repeats:** a baseline measured more than once (``baseline run --n-runs 3``)
  records each value; their standard deviation is the run-to-run spread.
- **rows:** a benchmark that writes ``row_scores.json`` next to its result file
  (one score per evaluated row, and the primary metric their mean) gives the
  standard error over those rows: what a bootstrap over the eval rows estimates
  for a mean, without resampling. It is nonzero even when every run is identical,
  because it measures how much a different draw of eval rows would move the score.

The floor is the larger of the two. A gain counts as an improvement only when it
is more than ``MARGIN_SDS`` floors (the Ladder rule's two standard deviations).
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROW_SCORES_FILE = "row_scores.json"
MARGIN_SDS = 2.0


@dataclass(frozen=True)
class NoiseFloor:
    sd: float
    source: str  # in words: "3 baseline repeats", "standard error over 3,916 eval rows"

    @property
    def margin(self) -> float:
        return MARGIN_SDS * self.sd


def row_scores(results_path: str | Path | None) -> list[float]:
    """Per-row scores written next to the result file, or [] when there are none.

    Accepts ``{"scores": [...]}`` or a bare list. Non-finite values are dropped.
    """
    if not results_path:
        return []
    path = Path(results_path).parent / ROW_SCORES_FILE
    try:
        raw: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    values = raw.get("scores") if isinstance(raw, dict) else raw
    out: list[float] = []
    for v in values if isinstance(values, list) else []:
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out.append(f)
    return out


def standard_error(scores: list[float]) -> float | None:
    """Standard error of the mean over rows: what a bootstrap of the mean estimates."""
    if len(scores) < 2:
        return None
    return statistics.stdev(scores) / math.sqrt(len(scores))


def noise_floor(
    repeat_sd: float | None, repeats: int, results_path: str | Path | None
) -> NoiseFloor | None:
    """The larger of the run-to-run spread and the row-level standard error, if known."""
    found: list[NoiseFloor] = []
    if repeat_sd is not None and repeats >= 2:
        found.append(NoiseFloor(repeat_sd, f"{repeats} baseline repeats"))
    rows = row_scores(results_path)
    se = standard_error(rows)
    if se is not None:
        found.append(NoiseFloor(se, f"standard error over {len(rows):,} eval rows"))
    found = [f for f in found if f.sd > 0]
    return max(found, key=lambda f: f.sd) if found else None


# ---------------------------------------------------------------------------
# Paired: a candidate against its reference on the same rows (roadmap 3.1-A)
# ---------------------------------------------------------------------------

PAIRED_KEY = "paired"
"""A result file's block of paired stats a benchmark computed where its rows live."""


@dataclass(frozen=True)
class Paired:
    """How far a candidate moved from its reference, row by row, and how sure that is.

    Two models scored on the same rows share each row's difficulty, so the spread
    of their per-row differences is usually far smaller than either score's own
    standard error. On Spooky every child moved its parent by 0.0001–0.005 against
    an unpaired floor of 0.011, so the unpaired floor called every step noise.
    """

    n: int
    mean_diff: float  # candidate minus reference, per row
    se: float
    source: str

    @property
    def margin(self) -> float:
        return MARGIN_SDS * self.se

    def within(self) -> bool:
        return abs(self.mean_diff) <= self.margin


def paired(candidate: list[float], reference: list[float]) -> Paired | None:
    """Paired standard error of the per-row differences, when both cover the same rows.

    Rows pair by position, so both lists must have the same length (the same eval
    rows, written in the same order).
    """
    if len(candidate) != len(reference) or len(candidate) < 2:
        return None
    diffs = [c - r for c, r in zip(candidate, reference, strict=True)]
    se = statistics.stdev(diffs) / math.sqrt(len(diffs))
    return Paired(
        len(diffs), statistics.fmean(diffs), se, f"paired SE over {len(diffs):,} eval rows"
    )


def paired_block(results_path: str | Path | None, reference: str) -> Paired | None:
    """Paired stats a benchmark computed itself (where the rows live) against ``reference``.

    For compute where per-row scores must stay remote: the result file carries
    ``"paired": {"reference": ..., "n": ..., "mean_diff": ..., "se": ...}`` and no rows.
    """
    if not results_path:
        return None
    try:
        raw: Any = json.loads(Path(results_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    block = raw.get(PAIRED_KEY) if isinstance(raw, dict) else None
    blocks = block if isinstance(block, list) else [block]
    for b in blocks:
        if not isinstance(b, dict) or str(b.get("reference", "")) != reference:
            continue
        try:
            n, mean_diff, se = int(b["n"]), float(b["mean_diff"]), float(b["se"])
        except (KeyError, TypeError, ValueError):
            continue
        if n >= 2 and math.isfinite(mean_diff) and math.isfinite(se) and se >= 0:
            return Paired(n, mean_diff, se, f"paired SE over {n:,} eval rows (benchmark's own)")
    return None


def compare(
    candidate_results: str | Path | None,
    reference_results: str | Path | None,
    reference: str,
) -> Paired | None:
    """The paired comparison of a run against its reference: from both runs' per-row
    scores when both were kept, else from the benchmark's own paired block."""
    found = paired(row_scores(candidate_results), row_scores(reference_results))
    return found or paired_block(candidate_results, reference)
