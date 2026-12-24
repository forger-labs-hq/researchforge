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
