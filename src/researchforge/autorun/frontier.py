"""Which hypothesis to try next, and where in the graph to try it.

A hypothesis used to be spent the moment it was planned once, anywhere. That
made the loop a queue that drains rather than a search that expands: a graph
full of promising nodes would sit untouched because every idea had already been
"used" against the baseline, and the run would stop with nothing left to try.

What is actually spent is a hypothesis *at a node*. The same idea applied to a
different ancestor is a different experiment with a different measurement, and
is exactly the move a person makes after a result comes in. Two rules keep that
from degenerating:

1. A pair is tried once. Re-planning the same hypothesis against the same node
   reproduces an experiment already in the graph, patch for patch.
2. A hypothesis already applied anywhere in a node's lineage is not applied
   again on top of itself, where its patch would either conflict or land as a
   change that measures exactly what its parent did.

A pair is tried in steps, so one idea cannot eat the night before the others
have had a turn (on the Spooky benchmark the winning idea waited 9 hours behind
three that each ran 3–4 variants for under 0.004):

- a **probe** first: one variant, the most direct test of the idea;
- then, only if the probe beat its parent, a **deepen**: a fuller plan of new
  variants at the same node;
- and a crash the machine caused (out of memory, a GPU error, a killed process)
  is not held against the idea: the pair gets one **retry**, written to need
  less, before it counts as tried.

Everything here is pure and works on ids, so the policy can be argued with in a
test rather than inferred from a run.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from researchforge.experiments.selection import BASELINE_NODE


@dataclass(frozen=True)
class Attempt:
    """One hypothesis, tried at one node, and what came of it."""

    hypothesis_id: str
    node_id: str
    """The node its patch was written against; the baseline for a fresh start."""

    gain: float | None = None
    """Improvement over the baseline, or None when it never measured."""

    no_op: bool = False
    """It measured exactly what its parent did — the change did nothing."""

    plan_id: str = ""
    """The plan it came from: one plan is one try of the pair."""

    beat_parent: bool = False
    """It measured, and improved on the node it was built on."""

    infra: bool = False
    """It failed because of the machine, not the idea, so it does not count."""


Move = Literal["probe", "deepen", "retry"]
"""What planning a hypothesis at a node means this time (see the module docstring)."""

PROBE_VARIANTS = 1
"""How many variants a probe, or a retry after a crash, may run."""

PLATEAU_VARIANTS = 2
"""Measured variants of one plan that may fail to beat their parent before the
rest of that plan is cancelled."""


def _pair(hypothesis_id: str, node_id: str, attempts: Iterable[Attempt]) -> list[Attempt]:
    return [a for a in attempts if a.hypothesis_id == hypothesis_id and a.node_id == node_id]


def move_at(hypothesis_id: str, node_id: str, attempts: Iterable[Attempt]) -> Move | None:
    """What trying this hypothesis at this node would be, or None if it is spent here."""
    pair = _pair(hypothesis_id, node_id, attempts)
    if not pair:
        return "probe"
    counted = [a for a in pair if not a.infra]
    if not counted:
        # Only machine failures so far: one retry, then the pair is spent.
        return "retry" if len({a.plan_id for a in pair}) < 2 else None
    plans = {a.plan_id for a in counted}
    if len(plans) == 1 and len(counted) == PROBE_VARIANTS and counted[0].beat_parent:
        return "deepen"
    return None


def lineage_hypotheses(
    node_id: str,
    ancestors_of: Mapping[str, set[str]],
    hypothesis_of: Mapping[str, str],
) -> set[str]:
    """Every hypothesis already applied on the way to `node_id`, including its own."""
    if node_id == BASELINE_NODE:
        return set()
    lineage = {node_id, *ancestors_of.get(node_id, set())}
    return {hypothesis_of[node] for node in lineage if node in hypothesis_of}


def available_hypotheses(
    candidates: Sequence[str],
    node_id: str,
    attempts: Iterable[Attempt],
    lineage: set[str],
) -> list[str]:
    """The candidates that can still say something new at this node.

    Order is the caller's, so a deterministic candidate list gives a
    deterministic frontier.
    """
    history = list(attempts)
    return [
        hypothesis
        for hypothesis in candidates
        if hypothesis not in lineage and move_at(hypothesis, node_id, history) is not None
    ]


UNTRIED, PROVEN, SPENT = 0, 1, 2
"""Ranking tiers: what is unknown, what has worked, what has not worked.

Every idea gets its probe before any idea is built on further: an idea that has
never run is the only one whose value is still a guess.
"""

_LEVEL_RANK = {"high": 0, "medium": 1, "low": 2}


def _record(hypothesis_id: str, attempts: Iterable[Attempt]) -> tuple[int, float, int]:
    """This hypothesis's tier, best gain anywhere, and how often it did nothing.

    A run the machine broke says nothing about the idea, so it is left out.
    """
    history = [
        attempt
        for attempt in attempts
        if attempt.hypothesis_id == hypothesis_id and not attempt.infra
    ]
    if not history:
        return UNTRIED, 0.0, 0

    gains = [attempt.gain for attempt in history if attempt.gain is not None]
    best = max(gains, default=0.0)
    no_ops = sum(1 for attempt in history if attempt.no_op)
    return (PROVEN if any(_worked(a) for a in history) else SPENT), best, no_ops


def _worked(attempt: Attempt) -> bool:
    """It improved on what it was built on.

    Beating the baseline is not enough for a child: every child of a good parent
    does that, including one that made it worse.
    """
    if attempt.beat_parent:
        return True
    return attempt.node_id == BASELINE_NODE and (attempt.gain or 0.0) > 0


def rank_hypotheses(
    available: Sequence[str],
    attempts: Iterable[Attempt],
    priors: Mapping[str, tuple[str | None, str | None]] | None = None,
) -> list[str]:
    """Best move first, judged on what each hypothesis has already produced.

    An idea never tried comes first: until every idea has had its probe, the
    unknowns are worth more than a known result. Among those, `priors` (each
    hypothesis's expected gain and estimated effort, as written at synthesis)
    puts the biggest expected gain first and, at equal gain, the cheapest; the
    id breaks what is left. Next comes an idea that improved the metric
    somewhere, strongest first. What is left is ordered by how much it managed
    and how often it changed nothing measurable — a hypothesis whose every
    attempt landed on its parent's exact value is telling you its knob is not
    wired to the benchmark.
    """
    history = list(attempts)
    known = priors or {}

    def key(h: str) -> tuple[int, float, int, int, int, str]:
        tier, best, no_ops = _record(h, history)
        gain, effort = known.get(h, (None, None))
        expected = _LEVEL_RANK.get(gain or "", 3) if tier == UNTRIED else 0
        cost = 2 - _LEVEL_RANK.get(effort or "", 1) if tier == UNTRIED else 0
        return (tier, -best, no_ops, expected, cost, h)

    return sorted(available, key=key)


def round_breadth(
    available: int,
    remaining_minutes: float | None,
    minutes_per_hypothesis: float,
) -> int:
    """How many hypotheses one round should commit to.

    Each hypothesis costs a plan's worth of benchmark runs, so with a time
    budget the round takes as many as the remaining hours can actually pay for.
    With no budget stated there is nothing to divide, and the round takes one:
    a narrow round measures, learns, and re-selects, which is the whole point of
    running a search instead of a batch.
    """
    if available <= 0:
        return 0
    if remaining_minutes is None or minutes_per_hypothesis <= 0:
        return 1
    affordable = int(remaining_minutes // minutes_per_hypothesis)
    return max(1, min(available, affordable))
