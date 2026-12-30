"""Successive halving on the screen: only the best few variants get a full run (3.1-B).

Off by default (``screening_halving``). When on, and a plan has at least
``HALVING_MIN`` variants and a screen, every variant is screened first. Only the top
``screening_keep_fraction`` of those that passed (about a third) go on to the full
benchmark. A variant whose screen is within paired noise of the last one kept goes on
too, since the screen can't tell them apart. A variant the screen doesn't apply to always
goes on.

Why it is off: replaying Spooky seed1 and seed3's recorded screens
(``tests/fixtures/spooky_funnel_replay.json``) keeping the top third loses the run's
best full result in 2 of the 3 runs that screened several variants. In seed3 that one
(exp-029) is the parent of the seed's eventual best. It saves under an hour of 17.7.
Those runs kept no per-row scores, so the noise rule couldn't help. Turn it on only
where the screen ranks variants like the full run (``researchforge audit`` reports the
agreement) and the benchmark writes per-row scores.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from researchforge.domain.contract import MetricDirection
from researchforge.execution.noise import compare

HALVING_MIN = 3


@dataclass(frozen=True)
class Screened:
    experiment_id: str
    value: float | None  # None: the screen didn't apply to it, so it always goes on
    results_path: str | None = None


def halving_keep(
    screened: list[Screened], direction: MetricDirection, fraction: float
) -> tuple[list[str], dict[str, str]]:
    """Which variants go on to a full run, and why each of the others doesn't."""
    sign = 1.0 if direction is MetricDirection.MINIMIZE else -1.0
    ranked = sorted(
        (s for s in screened if s.value is not None), key=lambda s: sign * (s.value or 0.0)
    )
    k = max(1, math.ceil(len(ranked) * fraction)) if ranked else 0
    kept = ranked[:k]
    last = kept[-1] if kept else None
    dropped: dict[str, str] = {}
    for position, s in enumerate(ranked[k:], start=k + 1):
        tie = (
            compare(s.results_path, last.results_path, last.experiment_id)
            if last is not None
            else None
        )
        if tie is not None and tie.within():
            kept.append(s)
            continue
        dropped[s.experiment_id] = (
            f"screen halving: ranked {position} of {len(ranked)} on the screen ({s.value}); "
            f"only the top {k} went on to a full run"
            + (
                f" (worse than {last.experiment_id} by more than two paired standard errors)"
                if tie is not None and last is not None
                else ""
            )
        )
    goes_on = [s.experiment_id for s in kept]
    goes_on += [s.experiment_id for s in screened if s.value is None]
    return goes_on, dropped
