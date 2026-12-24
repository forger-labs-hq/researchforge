"""The leaderboard's own noise, from repeat submissions that already happened.

The same code submitted more than once scores differently each time when the run
itself is random (sampling, a time limit, an agent's choices). ARC-AGI-3's "v5"
went in five times: 31.66, 21.75, 32.51, 27.26 and 28.24 public, a standard
deviation of 4.27. A later "new best" that beats the previous one by less than
two of those is noise; 30 Oct's 32.51 beat 31.66 by 0.85 and scored 25.02 private.

Repeats are found in the submissions list Kaggle already returned: the same
ResearchForge round submitted again ("RF R21 …" twice), or the same version tag in
the description ("v5"). Nothing is ever submitted to measure this.
"""

from __future__ import annotations

import math
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from researchforge.execution.noise import MARGIN_SDS

_ROUND = re.compile(r"\bR(\d+)\b")
_VERSION = re.compile(r"(?i)\bv(\d+)\b")


@dataclass(frozen=True)
class Submission:
    date: str
    description: str
    public: float


@dataclass(frozen=True)
class LeaderboardNoise:
    sd: float
    groups: dict[str, list[float]]  # repeat key -> its public scores

    @property
    def margin(self) -> float:
        return MARGIN_SDS * self.sd


@dataclass(frozen=True)
class Gain:
    date: str
    description: str
    public: float
    previous_best: float
    # True: beat the previous best by more than two leaderboard sds. False: within
    # them. None: at a score level the repeats didn't measure (a spread measured
    # around 27 says nothing about a gain from 1 to 2), so it isn't judged.
    real: bool | None


def scored(raw: list[dict[str, Any]]) -> list[Submission]:
    """Submissions with a public score, oldest first."""
    out: list[Submission] = []
    for x in raw:
        try:
            public = float(str(x.get("publicscore", x.get("publicScore"))))
        except (TypeError, ValueError):
            continue
        if math.isfinite(public):
            out.append(
                Submission(str(x.get("date") or ""), str(x.get("description") or ""), public)
            )
    return sorted(out, key=lambda s: s.date)


def repeat_key(description: str) -> str | None:
    if m := _ROUND.search(description):
        return f"R{m.group(1)}"
    if m := _VERSION.search(description):
        return f"v{m.group(1)}"
    return None


def measure(subs: list[Submission]) -> LeaderboardNoise | None:
    """The leaderboard's spread from repeat submissions; None without enough repeats.

    The widest spread of any configuration submitted 3 or more times: noise differs
    between configurations, and pooling a quiet one in understates a loud one (ARC:
    v5's 4.27 and v6's 1.52 pool to 3.6, at which v5's own first jump, 23.97 to
    31.66, would look real; its private score fell from 36.30 to 24.65). With only
    pairs, their pooled spread, once there are 2 or more pairs.
    """
    groups: dict[str, list[float]] = defaultdict(list)
    for s in subs:
        key = repeat_key(s.description)
        if key:
            groups[key].append(s.public)
    repeated = {k: v for k, v in groups.items() if len(v) >= 2}
    triples = [statistics.stdev(v) for v in repeated.values() if len(v) >= 3]
    if triples:
        return LeaderboardNoise(sd=max(triples), groups=repeated)
    if len(repeated) < 2:
        return None
    pooled = sum(statistics.variance(v) for v in repeated.values()) / len(repeated)
    return LeaderboardNoise(sd=math.sqrt(pooled), groups=repeated)


def gains(subs: list[Submission], noise: LeaderboardNoise, *, maximize: bool = True) -> list[Gain]:
    """Each new public best, and whether it beat the previous best by more than the noise."""
    measured = [v for group in noise.groups.values() for v in group]
    low, high = min(measured) - noise.margin, max(measured) + noise.margin
    out: list[Gain] = []
    best: float | None = None
    for s in subs:
        if best is None:
            best = s.public
            continue
        better = s.public > best if maximize else s.public < best
        if better:
            judged = low <= best <= high
            real = abs(s.public - best) > noise.margin if judged else None
            out.append(Gain(s.date, s.description, s.public, best, real))
            best = s.public
    return out
