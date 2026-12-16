"""Autonomous research loop engine.

Implements `researchforge autorun`: plans every pending hypothesis, runs each
plan with a per-plan stall, re-synthesizes new hypotheses from the results, and
repeats until the global stall, the target metric, the round cap, or the
wall-clock budget stops it.

The engine owns loop control only.  Everything consequential is delegated to
the existing enforcement boundaries: plan import validates AI output, the
executor isolates and measures, and the research log accumulates what was
learned.  Nothing here can approve a contract or bypass a path guard.
"""

from __future__ import annotations

import contextlib
import copy
import sqlite3
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from researchforge.autorun.frontier import (
    PLATEAU_VARIANTS,
    PROBE_VARIANTS,
    Attempt,
    Move,
    available_hypotheses,
    lineage_hypotheses,
    move_at,
    rank_hypotheses,
    round_breadth,
)
from researchforge.autorun.memory import (
    dry_resynthesis,
    failed_merges,
    record_dry_resynthesis,
    record_failed_merge,
)
from researchforge.autorun.state import (
    AutorunState,
    RoundRecord,
    load_state,
    new_state,
    save_state,
    summarize_settings,
)
from researchforge.config.paths import research_log_path
from researchforge.domain.contract import MetricDirection
from researchforge.domain.experiment import (
    NOT_A_PARENT,
    DecisionFlag,
    Experiment,
    ExperimentStatus,
    PlanApproval,
    PlanStatus,
    advance,
)
from researchforge.domain.hypothesis import Hypothesis
from researchforge.execution.metrics import MetricResult
from researchforge.experiments.graph import ancestor_order
from researchforge.experiments.measurements import (
    latest_full_execution,
    measured_metrics,
    measured_values,
    same_measurement,
)
from researchforge.experiments.selection import (
    BASELINE_NODE,
    MergeProposal,
    NodeStats,
    gain_over_baseline,
    propose_merge,
    selection_order,
)
from researchforge.research.research_log import (
    build_initial_log,
    build_resynth_context,
    results_instructions,
    update_log_after_round,
)
from researchforge.storage.baseline_repository import get_latest_baseline
from researchforge.storage.contract_repository import get_active_contract
from researchforge.storage.experiment_repository import (
    list_executions,
    list_experiments,
    list_plans,
    patch_ancestry,
    stored_parents,
    update_experiment,
    update_plan_status,
)
from researchforge.storage.hypothesis_repository import list_hypotheses
from researchforge.storage.project_repository import get_project
from researchforge.utils.progress import LiveProgress

PROGRESS_SEPARATOR = "─" * 60

if TYPE_CHECKING:
    from researchforge.autorun.kaggle_mode import JudgeFn

ProgressFn = Callable[[str], None]


@dataclass
class PlanPreview:
    """What a human is shown before an autorun plan is allowed to execute."""

    plan_id: str
    hypothesis_id: str
    experiments: list[Experiment]
    worst_case_minutes: int


ApprovalGate = Callable[[PlanPreview], bool]


@dataclass
class RoundSummary:
    round_num: int
    hypotheses_planned: list[str]
    plan_ids: list[str]
    experiments_run: int
    promising: list[str]
    rejected: list[str]
    failed: list[str]
    best_experiment_id: str | None
    best_metric_value: float | None
    improved_over_previous: bool
    duration_seconds: float


@dataclass
class AutorunResult:
    rounds: list[RoundSummary] = field(default_factory=list)
    global_stall_count: int = 0
    best_experiment_id: str | None = None
    best_metric_value: float | None = None
    baseline_value: float | None = None
    metric_name: str = ""
    direction: MetricDirection = MetricDirection.MAXIMIZE
    target_value: float | None = None
    stop_reason: str = ""
    total_experiments: int = 0
    total_duration_seconds: float = 0.0
    objective_achieved: bool = False
    resumed_from_round: int = 0
    compute_failures: int = 0  # rounds in a row whose unchanged code failed on the machine
    compute_unavailable: str = ""  # why the loop stopped for the machine, when it did

    @property
    def improved(self) -> bool:
        return self.best_experiment_id is not None


@dataclass
class AutorunConfig:
    stall: int = 2  # per-plan stall (experiments without improvement)
    global_stall: int = 3  # rounds with no improvement → stop
    max_rounds: int | None = None  # hard cap on rounds
    max_hours: float | None = None  # wall-clock safety limit
    target_value: float | None = None  # stop when the metric reaches this
    compound: bool = True  # new experiments build on a chosen graph node
    explore: float = 0.0  # UCB1 constant; 0 = always expand the best
    merge: bool = False  # propose combining independent winners
    observe: bool = False  # read each run's logs into an observation
    resynthesize: bool = True  # generate new hypotheses each round
    yes: bool = False  # skip the round-1 approval gate
    ask_every_plan: bool = False  # consult the gate before every plan, not only the first
    provider: str | None = None  # AI provider for synthesis + planning
    model: str | None = None  # AI model override

    def as_settings(self) -> dict[str, str]:
        return summarize_settings(
            {
                "stall": self.stall,
                "global_stall": self.global_stall,
                "max_rounds": self.max_rounds,
                "max_hours": self.max_hours,
                "target_value": self.target_value,
                "compound": self.compound,
                "explore": self.explore,
                "merge": self.merge,
                "observe": self.observe,
                "resynthesize": self.resynthesize,
                "provider": self.provider,
                "model": self.model,
                "kaggle": self.kaggle,
                "judgment": self.judgment,
            }
        )

    dry_run: bool = False  # preview only — do not execute anything
    # Rounds in a row whose unchanged code failed on the machine before the loop stops
    # for the person (roadmap 1.8). `compute_failures` carries the count in from
    # earlier launches, so a run of one-round launches stops just the same.
    compute_pause_after: int = 3
    compute_failures: int = 0
    no_metric_gate: bool = False  # record every result; a local metric is a signal, not a gate
    kaggle: bool = False  # evidence tiers + Kaggle GPU decisions (autorun/kaggle_mode.py)
    judgment: bool = False  # decide Kaggle GPU validation per experiment instead of by rule
    # Interactive judge for --judgment; None = queue non-blocking questions instead.
    judge: JudgeFn | None = None


# ---------------------------------------------------------------------------
# Metric comparison — direction-aware everywhere, never hardcoded to maximize
# ---------------------------------------------------------------------------


def is_better(candidate: float, incumbent: float, direction: MetricDirection) -> bool:
    """Whether `candidate` beats `incumbent` for this metric's direction."""
    if direction is MetricDirection.MAXIMIZE:
        return candidate > incumbent
    return candidate < incumbent


def reaches_target(value: float, target: float, direction: MetricDirection) -> bool:
    """Whether `value` satisfies the objective's target for this direction."""
    if direction is MetricDirection.MAXIMIZE:
        return value >= target
    return value <= target


def target_progress_pct(
    value: float, baseline: float, target: float, direction: MetricDirection
) -> float:
    """How far the metric has travelled from baseline toward the target (0–100)."""
    span = target - baseline if direction is MetricDirection.MAXIMIZE else baseline - target
    if span <= 0:
        return 100.0
    travelled = value - baseline if direction is MetricDirection.MAXIMIZE else baseline - value
    return max(0.0, min(100.0, travelled / span * 100))


MEASURED_STATUSES = (
    ExperimentStatus.PROMISING,
    ExperimentStatus.VALIDATED,
    ExperimentStatus.IMPLEMENTATION_READY,
)

# The loop only builds on changes it kept. A rejected experiment was measured,
# but it lost to its parent or broke a constraint, so a child of it starts from
# a state the search already decided against. It used to stay branchable and
# carried its absolute gain into the ranking: on Spooky the loop spent four
# experiments on top of exp-004, rejected as worse than its parent (bug B10).
# A person can still branch on one by hand; the importer allows it.
BRANCHABLE_STATUSES = MEASURED_STATUSES


def measured_something_else(
    experiment: Experiment,
    metrics: Mapping[str, MetricResult],
    baseline: MetricResult | None,
) -> bool:
    """Whether this result measures something other than its own change.

    Flagged at judging time (no effect, or an error the run hid), or, for
    records judged before those flags existed, a result identical to its
    parent's (every metric, to full precision). The search never builds on such
    a node: on the Spooky benchmark it expanded one whose change had silently
    never run.
    """
    decision = experiment.decision
    if decision is not None and decision.flag in NOT_A_PARENT:
        return True
    mine = metrics.get(experiment.experiment_id)
    if mine is None:
        return False
    for parent in experiment.parent_experiment_ids or [BASELINE_NODE]:
        reference = baseline if parent == BASELINE_NODE else metrics.get(parent)
        if reference is not None and same_measurement(mine, reference):
            return True
    return False


def get_pending_hypotheses(conn: sqlite3.Connection) -> list[Hypothesis]:
    """Hypotheses that have no plan yet and were not rejected in review.

    This is the manual planner's question — "what have I not looked at at all" —
    and it is deliberately not the autorun loop's, which asks what is still
    worth trying *at a given node*. See `researchforge.autorun.frontier`.
    """
    planned = {plan.hypothesis_id for plan in list_plans(conn)}
    return [h for h in list_hypotheses(conn) if h.hypothesis_id not in planned and h.is_plannable]


def collect_attempts(
    conn: sqlite3.Connection, baseline_value: float, direction: MetricDirection
) -> tuple[list[Attempt], dict[str, str]]:
    """Every hypothesis-at-a-node the graph already contains, and what it did.

    Also returns which hypothesis each node came from, which is what makes the
    lineage rule answerable. A merge counts as an attempt at each of its
    parents: it was written against all of them.
    """
    values = measured_values(list_executions(conn))
    experiments = list_experiments(conn)
    hypothesis_of = {e.experiment_id: e.hypothesis_id for e in experiments}

    attempts: list[Attempt] = []
    for experiment in experiments:
        value = values.get(experiment.experiment_id)
        gain = gain_over_baseline(value, baseline_value, direction) if value is not None else None
        decision = experiment.decision
        infra = decision is not None and decision.flag is DecisionFlag.INFRASTRUCTURE
        for parent in experiment.parent_experiment_ids or [BASELINE_NODE]:
            reference = baseline_value if parent == BASELINE_NODE else values.get(parent)
            measured = value is not None and reference is not None
            attempts.append(
                Attempt(
                    hypothesis_id=experiment.hypothesis_id,
                    node_id=parent,
                    gain=gain,
                    no_op=measured and value == reference,
                    plan_id=experiment.plan_id,
                    beat_parent=(
                        value is not None
                        and reference is not None
                        and experiment.status in MEASURED_STATUSES
                        and is_better(value, reference, direction)
                    ),
                    infra=infra,
                )
            )
    return attempts, hypothesis_of


def get_current_best(
    conn: sqlite3.Connection, baseline_value: float, direction: MetricDirection
) -> tuple[Experiment | None, float]:
    """The best measured experiment across every run, and its metric value.

    Falls back to the baseline when nothing has beaten it yet.
    """
    values = measured_values(list_executions(conn))
    best_experiment: Experiment | None = None
    best_value = baseline_value
    for experiment in list_experiments(conn):
        if experiment.status not in MEASURED_STATUSES:
            continue
        value = values.get(experiment.experiment_id)
        if value is None:
            continue
        if is_better(value, best_value, direction):
            best_value = value
            best_experiment = experiment
    return best_experiment, best_value


# ---------------------------------------------------------------------------
# The experiment graph, as the node selector sees it
# ---------------------------------------------------------------------------


@dataclass
class GraphView:
    """The stored graph reduced to what selection and merging need."""

    nodes: list[NodeStats] = field(default_factory=list)
    ancestors_of: dict[str, set[str]] = field(default_factory=dict)
    already_merged: set[frozenset[str]] = field(default_factory=set)
    hypothesis_of: dict[str, str] = field(default_factory=dict)


def build_graph_view(
    conn: sqlite3.Connection, baseline_value: float, direction: MetricDirection
) -> GraphView:
    """Read the experiment graph and score every node the loop may branch from.

    A node's visit count is how many children were spawned from it, so the
    baseline's visits are the experiments that were written against it directly.
    """
    executions = list_executions(conn)
    values = measured_values(executions)
    metrics = measured_metrics(executions)
    baseline = get_latest_baseline(conn)
    experiments = list_experiments(conn)
    branchable = [
        e
        for e in experiments
        if e.status in BRANCHABLE_STATUSES
        and not measured_something_else(e, metrics, baseline.metrics if baseline else None)
    ]

    visits: dict[str, int] = {BASELINE_NODE: 0}
    for experiment in experiments:
        parents = experiment.parent_experiment_ids or [BASELINE_NODE]
        for parent in parents:
            visits[parent] = visits.get(parent, 0) + 1

    view = GraphView()
    view.nodes.append(NodeStats(BASELINE_NODE, gain=0.0, visits=visits[BASELINE_NODE]))
    for experiment in branchable:
        value = values.get(experiment.experiment_id)
        gain = gain_over_baseline(value, baseline_value, direction) if value is not None else 0.0
        view.nodes.append(
            NodeStats(
                experiment.experiment_id,
                gain=gain,
                visits=visits.get(experiment.experiment_id, 0),
            )
        )

    parents_of = stored_parents(conn)
    for experiment in branchable:
        view.ancestors_of[experiment.experiment_id] = {
            *ancestor_order(experiment.experiment_id, parents_of),
            BASELINE_NODE,
        }
    view.already_merged = {frozenset(e.parent_experiment_ids) for e in experiments if e.is_merge}
    view.hypothesis_of = {e.experiment_id: e.hypothesis_id for e in experiments}
    return view


def choose_next_move(
    conn: sqlite3.Connection,
    view: GraphView,
    config: AutorunConfig,
    loop: _LoopContext,
    remaining_minutes: float | None,
    *,
    retreat: bool = False,
) -> tuple[NodeStats | None, list[Hypothesis]]:
    """The node to expand next and the hypotheses to try there.

    Nodes are considered best-first and the first one with anything left to try
    wins, because the strongest node may be fully explored and the round should
    move down the order rather than declare the search finished.

    Moving down that order has a floor, though. Once something has improved on
    the baseline, a node that improved nothing is a step backwards: trying an
    idea there measures it without the gains already banked, which is an
    ablation, not progress. So those nodes are held back until `retreat` — the
    caller's way of saying it has already asked for new ideas and come up
    empty, and would rather run an ablation than stop.

    `--explore` opts out of that floor: a caller who asked to spend budget on
    under-explored branches has asked for exactly what is being held back.
    """
    attempts, hypothesis_of = collect_attempts(conn, loop.baseline_value, loop.direction)
    by_id = {h.hypothesis_id: h for h in list_hypotheses(conn) if h.is_plannable}
    candidates = sorted(by_id)
    priors = {
        h.hypothesis_id: (
            h.expected_gain.value if h.expected_gain is not None else None,
            h.estimated_effort.value,
        )
        for h in by_id.values()
    }

    order = (
        selection_order(view.nodes, config.explore)
        if config.compound
        else [NodeStats(BASELINE_NODE)]
    )
    if not retreat and config.explore <= 0 and any(node.gain > 0 for node in order):
        order = [node for node in order if node.gain > 0]

    for node in order:
        lineage = lineage_hypotheses(node.node_id, view.ancestors_of, hypothesis_of)
        open_here = available_hypotheses(candidates, node.node_id, attempts, lineage)
        if not open_here:
            continue
        ranked = rank_hypotheses(open_here, attempts, priors)
        take = round_breadth(
            len(ranked),
            remaining_minutes,
            float(worst_case_minutes(conn, _variants_per_plan(conn))),
        )
        return node, [by_id[h] for h in ranked[:take]]
    return None, []


def best_node(view: GraphView, config: AutorunConfig) -> NodeStats | None:
    """The improved node a greedy round should expand, or None.

    Only meaningful for the default greedy search (`explore` 0, compounding):
    there the best node is the one the round is meant to build on. With
    exploration on, leaving it is the point.
    """
    if not config.compound or config.explore > 0:
        return None
    improved = [n for n in view.nodes if n.gain > 0 and n.node_id != BASELINE_NODE]
    return max(improved, key=lambda n: (n.gain, n.node_id)) if improved else None


def deepens_best(
    conn: sqlite3.Connection,
    view: GraphView,
    best: NodeStats,
    node: NodeStats | None,
    pending: list[Hypothesis],
) -> bool:
    """Whether the round tries the best node's own idea again where it won.

    That is a sibling of the best node, not a step away from it: another
    variant of the winning idea on the same parent. On Spooky the best result
    (exp-019) came that way, as the fourth try of its idea on exp-011. Only a
    move elsewhere, to a branch that does not lead through the best node's
    idea, counts as giving up on the best node.
    """
    from researchforge.storage.experiment_repository import get_experiment

    if node is None or not pending:
        return False
    stored = get_experiment(conn, best.node_id)
    if stored is None:
        return False
    parents = stored.parent_experiment_ids or [BASELINE_NODE]
    idea = view.hypothesis_of.get(best.node_id)
    return node.node_id in parents and all(h.hypothesis_id == idea for h in pending)


def _variants_per_plan(conn: sqlite3.Connection) -> int:
    """What one hypothesis costs, at worst: a plan filled to the contract's cap."""
    contract = get_active_contract(conn)
    return contract.spec.execution.max_experiments if contract is not None else 1


def _move_summary(node: NodeStats | None, pending: list[Hypothesis], loop: _LoopContext) -> str:
    """The round's move, in the terms a reader is asking about: where, and what."""
    where = "the baseline"
    if node is not None and node.node_id != BASELINE_NODE:
        where = f"{node.node_id} ({loop.metric_name} {node.gain:+.4f} vs baseline)"
    trying = ", ".join(h.hypothesis_id for h in pending)
    return f"Expanding {where} · trying {trying}"


@dataclass
class NextMove:
    """The move the loop would make next, without making it."""

    node_id: str | None
    """The node to expand. None means the baseline."""

    node_gain: float
    metric_name: str
    hypotheses: list[tuple[str, str]]
    """(id, title) pairs, in the order the frontier ranked them."""

    retreat: bool
    """True when the only moves left are on branches that gained nothing."""

    needs_resynthesis: bool
    """True when the graph is exhausted and only new ideas can continue it."""

    summary: str
    command: str
    move: str = ""
    """What planning the first hypothesis is: probe (one variant), deepen or retry."""

    def as_payload(self) -> dict[str, object]:
        return {
            "node": self.node_id,
            "node_gain": self.node_gain,
            "metric": self.metric_name,
            "hypotheses": [{"id": h, "title": t} for h, t in self.hypotheses],
            "retreat": self.retreat,
            "needs_resynthesis": self.needs_resynthesis,
            "summary": self.summary,
            "command": self.command,
            "move": self.move,
        }


def preview_next_move(conn: sqlite3.Connection, config: AutorunConfig) -> NextMove:
    """Answer "what would you do next?" without planning, running, or calling AI.

    This is the frontier's judgement made available to a caller that supplies its
    own intelligence — an IDE agent driving the loop by hand gets the same node
    and the same ranked hypotheses the autonomous loop would have chosen, instead
    of re-deriving them by eye from a results table.
    """
    loop, _ = _prepare(conn)
    view = build_graph_view(conn, loop.baseline_value, loop.direction)
    remaining = None if config.max_hours is None else config.max_hours * 60

    retreat = False
    node, pending = choose_next_move(conn, view, config, loop, remaining)
    if not pending:
        retreat = True
        node, pending = choose_next_move(conn, view, config, loop, remaining, retreat=True)

    if not pending:
        return NextMove(
            node_id=None,
            node_gain=0.0,
            metric_name=loop.metric_name,
            hypotheses=[],
            retreat=False,
            needs_resynthesis=True,
            summary="Nothing left to try on any node — the graph needs new hypotheses.",
            command="researchforge research synthesize --from-results",
        )

    node_id = node.node_id if node is not None and node.node_id != BASELINE_NODE else None
    head = pending[0].hypothesis_id
    moves = planning_moves(conn, loop.baseline_value, loop.direction, node_id, pending)
    command = f"researchforge experiment plan {head}"
    if node_id is not None:
        command += f" --parent {node_id}"
    command += f" --move {moves[head]}"

    return NextMove(
        node_id=node_id,
        node_gain=node.gain if node is not None else 0.0,
        metric_name=loop.metric_name,
        hypotheses=[(h.hypothesis_id, h.title) for h in pending],
        retreat=retreat,
        needs_resynthesis=False,
        summary=_move_summary(node, pending, loop),
        command=command,
        move=moves[head],
    )


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


def force_plan_parent(plan_yaml: str, parent_experiment_id: str) -> str:
    """Set `parent:` on every plan entry that does not already declare one.

    Compound mode is enforced here rather than trusted to the prompt: the
    engine decides the lineage, the AI only writes the change.
    """
    try:
        document = yaml.safe_load(plan_yaml)
    except yaml.YAMLError:
        return plan_yaml  # import will report the malformed document
    if not isinstance(document, dict):
        return plan_yaml
    entries = document.get("experiments")
    if not isinstance(entries, list):
        return plan_yaml
    for entry in entries:
        if isinstance(entry, dict) and not entry.get("parent"):
            entry["parent"] = parent_experiment_id
    return yaml.safe_dump(document, sort_keys=False)


def _compound_instruction(context: Any, parent_experiment_id: str) -> Any:
    """A copy of the planning context telling the AI it is building on a parent."""
    instructed = copy.deepcopy(context)
    instructed.instructions.append(
        f"COMPOUND MODE: every experiment in this plan builds on {parent_experiment_id} "
        "— not on the baseline. ResearchForge sets "
        f"`parent: {parent_experiment_id}` itself. The REPOSITORY section already "
        f"shows the files as {parent_experiment_id} leaves them, so rewrite those "
        "files as they stand: do not re-apply that experiment's change, and do not "
        "expect the baseline's values."
    )
    return instructed


def planning_moves(
    conn: sqlite3.Connection,
    baseline_value: float,
    direction: MetricDirection,
    node_id: str | None,
    hypotheses: list[Hypothesis],
) -> dict[str, Move]:
    """What planning each hypothesis at this node is: a probe, a deepen or a retry."""
    attempts, _ = collect_attempts(conn, baseline_value, direction)
    node = node_id or BASELINE_NODE
    return {
        h.hypothesis_id: move_at(h.hypothesis_id, node, attempts) or "probe" for h in hypotheses
    }


def _pair_experiments(
    conn: sqlite3.Connection, hypothesis_id: str, node_id: str | None
) -> list[Experiment]:
    node = node_id or BASELINE_NODE
    return [
        e
        for e in list_experiments(conn)
        if e.hypothesis_id == hypothesis_id and node in (e.parent_experiment_ids or [BASELINE_NODE])
    ]


def move_instruction(
    conn: sqlite3.Connection, hypothesis_id: str, node_id: str | None, move: Move
) -> str:
    """The planning instruction for this move, with what earlier tries here showed."""
    if move == "probe":
        return (
            "PROBE: this is the first try of this hypothesis here. Write exactly ONE "
            "variant: the most direct, cheapest test of the idea. More variants follow "
            "only if it beats what it is built on."
        )
    earlier = _pair_experiments(conn, hypothesis_id, node_id)
    if move == "deepen":
        values = measured_values(list_executions(conn))
        tried = ", ".join(
            f"{e.experiment_id} ({e.title}: {values[e.experiment_id]})"
            for e in earlier
            if e.experiment_id in values
        )
        return (
            f"DEEPEN: a single probe of this hypothesis already beat what it was built on "
            f"here — {tried}. Write 2-4 NEW variants that push the idea further (other "
            "settings, stronger versions of it). Do not repeat the probe."
        )
    crashed = [e for e in earlier if e.decision is not None]
    why = crashed[-1].decision.reason if crashed and crashed[-1].decision else "a machine failure"
    return (
        "RETRY AFTER A MACHINE FAILURE: the last try of this hypothesis here failed "
        f"because of the machine, not the idea ({why}). Write exactly ONE variant of the "
        "same idea that needs less: a smaller batch with gradient accumulation, a shorter "
        "maximum length, a smaller model, mixed precision done correctly, or freeing memory "
        "between stages. Let it fail loudly if it still cannot run."
    )


def with_instruction(context: Any, instruction: str) -> Any:
    """A copy of the planning context with one more authoring instruction."""
    instructed = copy.deepcopy(context)
    instructed.instructions.append(instruction)
    return instructed


def limit_plan_variants(plan_yaml: str, limit: int) -> str:
    """Keep only the first `limit` experiments of a plan.

    A probe is one variant whatever the model wrote: the engine decides how much
    a try costs, the AI only writes the change.
    """
    try:
        document = yaml.safe_load(plan_yaml)
    except yaml.YAMLError:
        return plan_yaml  # import will report the malformed document
    if not isinstance(document, dict):
        return plan_yaml
    entries = document.get("experiments")
    if not isinstance(entries, list) or len(entries) <= limit:
        return plan_yaml
    document["experiments"] = entries[:limit]
    return yaml.safe_dump(document, sort_keys=False)


MERGE_PLAN_TEMPLATE = """\
hypothesis_id: {hypothesis_id}
approach_summary: >-
  Combine two independent improvements that were measured separately.
experiments:
  - key: {key}
    title: Combine {left} and {right}
    change_summary: >-
      Apply both {left} and {right} together to measure whether their
      improvements compound or interfere.
    parents: [{left}, {right}]
"""

AUTHORED_MERGE_PLAN_TEMPLATE = """\
hypothesis_id: {hypothesis_id}
approach_summary: >-
  Combine two improvements whose diffs overlap, re-authored as a single patch.
experiments:
  - key: {key}
    title: Combine {left} and {right}
    change_summary: >-
      Apply the changes from both {left} and {right} in one diff. Their patches
      edit the same lines, so they cannot be stacked and the combination was
      written as a single change against the baseline.
    parents: [{left}, {right}]
    patch_file: {patches_dir}/{key}.patch
    patch_includes_parents: true
"""


def merge_key(left: str, right: str) -> str:
    """A plan key naming the pair, within the importer's key pattern."""
    return f"merge-{left}-{right}".replace("exp-", "")


def _write_merge_plan(document: str) -> Path:
    from researchforge.config.paths import experiments_dir

    staging = experiments_dir()
    staging.mkdir(parents=True, exist_ok=True)
    plan_path = staging / "plan.yaml"
    plan_path.write_text(document, encoding="utf-8")
    return plan_path


def author_merged_patch(
    conn: sqlite3.Connection,
    left: Experiment,
    right: Experiment,
    provider_hint: str | None,
    model_hint: str | None,
) -> str:
    """Ask the AI for one patch containing both branches' changes.

    Raises MergeNotPossibleError when no usable diff can be produced — that is
    a normal outcome for two changes that genuinely contradict each other.
    """
    from researchforge.ai.merge_gen import MergeBranch, MergeNotPossibleError, generate_merged_patch
    from researchforge.ai.service import resolve_provider

    contract = get_active_contract(conn)
    if contract is None:
        raise MergeNotPossibleError("no approved contract")

    try:
        ai_provider = resolve_provider(provider_hint=provider_hint, model_hint=model_hint)
    except RuntimeError as exc:
        raise MergeNotPossibleError(str(exc)) from exc

    left_diff, right_diff = branch_diffs_from_baseline(conn, left, right)
    return generate_merged_patch(
        MergeBranch(left.experiment_id, left.title, left.change_summary, left_diff),
        MergeBranch(right.experiment_id, right.title, right.change_summary, right_diff),
        contract.spec.permissions.editable_paths,
        contract.spec.permissions.protected_paths,
        ai_provider,
    )


MERGE_DIFF_WORKTREE = "merge-diff"


def branch_diffs_from_baseline(
    conn: sqlite3.Connection, left: Experiment, right: Experiment
) -> tuple[str, str]:
    """Each branch's whole change, as one diff against the shared baseline.

    An experiment stores only its own step: a child's `patch_text` is written
    against its parent. Handing those to the AI asked it to combine two diffs
    of different files — on Spooky it said exactly that ("the two diffs target
    different baseline revisions") in every merge of two deep branches (B10).
    So each branch's ancestor chain is applied to the baseline in a scratch
    worktree and git reports the cumulative diff, the way shipping rebuilds a
    branch. Shared ancestors appear in both diffs; the merged patch keeps them once.
    """
    from researchforge.ai.merge_gen import MergeNotPossibleError
    from researchforge.execution.worktrees import WorktreeError, WorktreeManager
    from researchforge.storage.experiment_repository import get_experiment, get_plan

    project = get_project(conn)
    if project is None:
        raise MergeNotPossibleError("no project")
    baselines = set()
    for experiment in (left, right):
        plan = get_plan(conn, experiment.plan_id)
        if plan is None:
            raise MergeNotPossibleError(f"{experiment.experiment_id} has no stored plan")
        baselines.add(plan.baseline_commit)
    if len(baselines) != 1:
        raise MergeNotPossibleError("the two branches were measured on different baselines")
    baseline_commit = baselines.pop()

    repo_root = Path(project.repository.path) if project.repository.path else Path.cwd()
    manager = WorktreeManager(repo_root)
    ancestry = patch_ancestry(conn)
    diffs: list[str] = []
    try:
        for experiment in (left, right):
            chain = [
                stored.patch_text
                for node in ancestor_order(experiment.experiment_id, ancestry)
                if (stored := get_experiment(conn, node)) is not None and stored.patch_text
            ]
            if experiment.patch_text:
                chain.append(experiment.patch_text)
            worktree = manager.create(MERGE_DIFF_WORKTREE, baseline_commit, recreate=True)
            for depth, text in enumerate(chain):
                step = worktree / f".rf-merge-step-{depth}.patch"
                step.write_text(text, encoding="utf-8")
                try:
                    manager.apply_patch(worktree, step)
                finally:
                    step.unlink(missing_ok=True)
            diffs.append(manager.staged_diff(worktree))
    except WorktreeError as exc:
        raise MergeNotPossibleError(
            f"could not rebuild {experiment.experiment_id} from the baseline: {exc}"
        ) from exc
    finally:
        with contextlib.suppress(WorktreeError):
            manager.remove(MERGE_DIFF_WORKTREE)
    return diffs[0], diffs[1]


def _plan_authored_merge(
    conn: sqlite3.Connection,
    left: Experiment,
    right: Experiment,
    provider_hint: str | None,
    model_hint: str | None,
    on_progress: ProgressFn | None,
) -> str | None:
    """Fall back to an AI-authored combined patch. Returns a plan id, or None."""
    from researchforge.ai.merge_gen import MergeNotPossibleError
    from researchforge.config.paths import experiments_dir
    from researchforge.experiments.context_export import PATCHES_DIR_NAME
    from researchforge.experiments.importers import import_experiment_plan

    _report(on_progress, "  Diffs overlap — asking the AI for one combined patch…")
    try:
        patch_text = author_merged_patch(conn, left, right, provider_hint, model_hint)
    except MergeNotPossibleError as exc:
        _report(on_progress, f"  ✗ No combined patch: {exc}")
        return None
    except Exception as exc:  # noqa: BLE001 — a failed merge must not end the loop
        _report(on_progress, f"  ✗ Merge authoring failed: {exc}")
        return None

    key = merge_key(left.experiment_id, right.experiment_id)
    patches = experiments_dir() / PATCHES_DIR_NAME
    patches.mkdir(parents=True, exist_ok=True)
    (patches / f"{key}.patch").write_text(patch_text, encoding="utf-8")

    plan_path = _write_merge_plan(
        AUTHORED_MERGE_PLAN_TEMPLATE.format(
            hypothesis_id=left.hypothesis_id,
            key=key,
            left=left.experiment_id,
            right=right.experiment_id,
            patches_dir=PATCHES_DIR_NAME,
        )
    )
    result, plan = import_experiment_plan(conn, plan_path)
    if result.ok and plan is not None:
        _report(on_progress, "  ✓ Combined patch accepted")
        return plan.plan_id

    _report(on_progress, f"  ✗ Combined patch rejected: {'; '.join(result.errors)}")
    return None


def plan_merge(
    conn: sqlite3.Connection,
    proposal: MergeProposal,
    provider_hint: str | None = None,
    model_hint: str | None = None,
    on_progress: ProgressFn | None = None,
) -> str | None:
    """Import a plan combining two winners. Returns its plan id, or None.

    Composition is tried first and needs no AI: a pure merge contributes no
    diff of its own, so the plan is written directly and the importer decides
    whether the two branches actually compose.  Only when they conflict — both
    branches edited the same lines — is the AI asked to author the combination
    as a single patch instead.
    """
    from researchforge.experiments.importers import MERGE_CONFLICT_PREFIX, import_experiment_plan
    from researchforge.storage.experiment_repository import get_experiment

    left_id, right_id = proposal.parents
    left = get_experiment(conn, left_id)
    right = get_experiment(conn, right_id)
    if left is None or right is None:
        return None

    _report(on_progress, f"Proposing merge of {left_id} + {right_id}…")
    plan_path = _write_merge_plan(
        MERGE_PLAN_TEMPLATE.format(
            hypothesis_id=left.hypothesis_id,
            key=merge_key(left_id, right_id),
            left=left_id,
            right=right_id,
        )
    )
    result, plan = import_experiment_plan(conn, plan_path)
    if result.ok and plan is not None:
        return plan.plan_id

    if any(MERGE_CONFLICT_PREFIX in error for error in result.errors):
        return _plan_authored_merge(conn, left, right, provider_hint, model_hint, on_progress)

    _report(
        on_progress,
        f"  ✗ {left_id} + {right_id} cannot be combined: {'; '.join(result.errors)}",
    )
    return None


def plan_all_hypotheses(
    conn: sqlite3.Connection,
    hypotheses: list[Hypothesis],
    provider_hint: str | None,
    model_hint: str | None,
    parent_experiment_id: str | None,
    on_progress: ProgressFn | None = None,
    moves: Mapping[str, Move] | None = None,
) -> list[str]:
    """Plan each hypothesis with the AI. Returns the plan ids that imported.

    `parent_experiment_id` is the graph node the caller chose to expand; None
    means write the diffs against the baseline. `moves` (auto-run's) says what
    each plan is: a probe or a retry is held to one variant.
    """
    from researchforge.ai.plan_gen import (
        describe_plan,
        generate_experiment_plan,
        planning_phase_label,
        write_patch_files,
    )
    from researchforge.ai.service import resolve_provider
    from researchforge.experiments.context_export import (
        build_experiment_context,
        write_experiment_context,
    )
    from researchforge.experiments.importers import import_experiment_plan

    # A round with nothing to plan needs no AI. Resolving the provider before
    # this check made autorun refuse to start without an API key even when every
    # plan was already imported and the round was pure execution — which is the
    # only shape a loop driven from an IDE can take.
    if not hypotheses:
        return []

    try:
        ai_provider = resolve_provider(provider_hint=provider_hint, model_hint=model_hint)
    except RuntimeError as exc:
        raise RuntimeError(f"Cannot plan experiments: {exc}") from exc

    compound_parent = parent_experiment_id
    plan_ids: list[str] = []
    for hypothesis in hypotheses:
        _report(on_progress, f"Planning {hypothesis.hypothesis_id}: {hypothesis.title[:50]}…")
        try:
            # The provider call is the long silence in a round: a minute or two
            # with nothing to show for it. Keep a clock on screen throughout.
            with LiveProgress(
                f"{hypothesis.hypothesis_id} · {ai_provider.name}",
                enabled=on_progress is not None,
            ) as live:
                live.phase(
                    "Reading the editable files as "
                    + (f"{compound_parent} leaves them…" if compound_parent else "the baseline…")
                )
                # Built with the parent, so the files the model rewrites are
                # the ones its patch will actually be applied to.
                context = build_experiment_context(
                    conn, hypothesis.hypothesis_id, parent_experiment_id=compound_parent
                )
                write_experiment_context(context)
                if compound_parent is not None:
                    context = _compound_instruction(context, compound_parent)
                move = (moves or {}).get(hypothesis.hypothesis_id)
                if move is not None:
                    context = with_instruction(
                        context,
                        move_instruction(conn, hypothesis.hypothesis_id, compound_parent, move),
                    )

                live.phase(planning_phase_label(context, ai_provider.name))
                plan_yaml, patches = generate_experiment_plan(context, ai_provider)

                live.phase("Writing plan.yaml and patches…")
                if compound_parent is not None:
                    plan_yaml = force_plan_parent(plan_yaml, compound_parent)
                if move in ("probe", "retry"):
                    plan_yaml = limit_plan_variants(plan_yaml, PROBE_VARIANTS)

                plan_path = Path(context.expected_artifacts.plan_path)
                patches_dir = Path(context.expected_artifacts.patches_dir)
                plan_path.parent.mkdir(parents=True, exist_ok=True)
                plan_path.write_text(plan_yaml, encoding="utf-8")
                write_patch_files(patches_dir, patches)

            _report(on_progress, f"  {describe_plan(plan_yaml, patches)}")

            result, plan = import_experiment_plan(conn, plan_path)
            if result.ok and plan is not None:
                plan_ids.append(plan.plan_id)
                _report(on_progress, f"  ✓ {plan.plan_id} imported")
            else:
                _report(
                    on_progress,
                    f"  ✗ {hypothesis.hypothesis_id} plan rejected: {'; '.join(result.errors)}",
                )
        except Exception as exc:  # noqa: BLE001 — one bad hypothesis must not end the loop
            _report(on_progress, f"  ✗ {hypothesis.hypothesis_id} planning failed: {exc}")
            if driver_unreachable(exc):  # every other hypothesis would fail the same way
                raise DriverUnreachable(str(exc)[:300]) from exc

    return plan_ids


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


def worst_case_minutes(conn: sqlite3.Connection, experiment_count: int) -> int:
    contract = get_active_contract(conn)
    if contract is None:
        return experiment_count * 20
    stages = 2 if contract.spec.execution.screening_command else 1
    return experiment_count * contract.spec.execution.timeout_minutes * stages


def approve_plan(
    conn: sqlite3.Connection, plan_id: str, experiments: list[Experiment], typed: bool
) -> None:
    """Record approval for a plan's runnable experiments."""
    approval = PlanApproval(
        approved_at=datetime.now(UTC),
        method="typed" if typed else "flag",
        experiment_ids=[e.experiment_id for e in experiments],
        estimated_max_minutes=worst_case_minutes(conn, len(experiments)),
    )
    update_plan_status(conn, plan_id, PlanStatus.APPROVED, approval)
    for experiment in experiments:
        update_experiment(
            conn,
            experiment.model_copy(
                update={"status": advance(experiment.status, ExperimentStatus.APPROVED)}
            ),
        )


def run_single_plan(
    conn: sqlite3.Connection,
    plan_id: str,
    stall: int | None,
    on_progress: ProgressFn | None = None,
    gate: ApprovalGate | None = None,
    *,
    metric_gate: bool = True,
) -> tuple[list[Experiment], list[Experiment], list[Experiment]]:
    """Run one plan. Returns its (promising, rejected, failed) experiments.

    When `gate` is supplied the plan only runs if the gate returns True — that
    is the human approval for the first autonomous batch.

    Raises `ComputeUnavailable` when the plan's unchanged code fails on the
    machine: its experiments stay approved, to be run again (`stranded_plans`).
    """
    from researchforge.storage.experiment_repository import get_plan

    plan = get_plan(conn, plan_id)
    if plan is None:
        return [], [], []

    runnable = [e for e in list_experiments(conn, plan_id) if e.status is ExperimentStatus.PLANNED]
    if not runnable:
        return [], [], []

    if gate is not None:
        preview = PlanPreview(
            plan_id=plan_id,
            hypothesis_id=plan.hypothesis_id,
            experiments=runnable,
            worst_case_minutes=worst_case_minutes(conn, len(runnable)),
        )
        if not gate(preview):
            _report(on_progress, f"  {plan_id} not approved — autorun stopped.")
            raise AutorunDeclined(plan_id)

    approve_plan(conn, plan_id, runnable, typed=gate is not None)
    _report(on_progress, f"Running {len(runnable)} experiment(s) for {plan_id}…")
    return _execute_plan(conn, plan_id, len(runnable), stall, on_progress, metric_gate)


def _next_stranded_plan(conn: sqlite3.Connection, on_progress: ProgressFn | None) -> str | None:
    """The oldest plan that never ran and can still run; retire the ones that cannot.

    A stranded plan the checks now refuse (planned against an older baseline) would
    otherwise be picked every round and stop the loop planning anything new.
    """
    from researchforge.execution.experiments import (
        ExperimentBlockedError,
        prepare_run,
        retire_stranded_plan,
        stranded_plans,
    )

    for plan_id in stranded_plans(conn):
        try:
            prepare_run(conn, plan_id)
        except ExperimentBlockedError as exc:
            retire_stranded_plan(conn, plan_id, str(exc))
            _report(on_progress, f"  Dropped {plan_id}, which never ran and now cannot: {exc}")
            continue
        return plan_id
    return None


def rerun_stranded_plan(
    conn: sqlite3.Connection,
    plan_id: str,
    stall: int | None,
    on_progress: ProgressFn | None = None,
    *,
    metric_gate: bool = True,
) -> tuple[list[Experiment], list[Experiment], list[Experiment]]:
    """Run again a plan whose unchanged code failed before any experiment ran.

    Its experiments are already approved and its AI call already paid for, so
    running it is also the cheapest way to learn whether the machine is back.
    """
    waiting = [e for e in list_experiments(conn, plan_id) if e.status is ExperimentStatus.APPROVED]
    _report(
        on_progress,
        f"Running {plan_id} again: it never ran, because the unchanged code failed on the "
        f"machine ({len(waiting)} experiment(s))…",
    )
    return _execute_plan(conn, plan_id, len(waiting), stall, on_progress, metric_gate)


def _execute_plan(
    conn: sqlite3.Connection,
    plan_id: str,
    count: int,
    stall: int | None,
    on_progress: ProgressFn | None,
    metric_gate: bool,
) -> tuple[list[Experiment], list[Experiment], list[Experiment]]:
    from researchforge.execution.experiments import (
        ExperimentBlockedError,
        execute_run,
        screening_failure,
        start_run,
    )

    try:
        prep, run = start_run(conn, plan_id)
        failure = screening_failure(run)
        if failure is not None:
            _report(on_progress, f"  ✗ {plan_id} did not run: {failure}")
            raise ComputeUnavailable(plan_id, failure)
        if not metric_gate:
            prep = replace(prep, settings=prep.settings.model_copy(update={"metric_gate": False}))
        # Each experiment is a full install-and-benchmark cycle, so this is the
        # longest stretch of the round by far. Show the stage it is on.
        with LiveProgress(
            f"{plan_id} · {count} experiment(s)",
            enabled=on_progress is not None,
        ) as live:
            execute_run(
                conn,
                prep,
                run,
                stall_override=stall,
                plateau=PLATEAU_VARIANTS,
                on_phase=live.phase,
                on_result=live.note,
            )
    except ExperimentBlockedError as exc:
        _report(on_progress, f"  ✗ Run blocked: {exc}")
        return [], [], []

    results = list_experiments(conn, plan_id)
    promising = [e for e in results if e.status in MEASURED_STATUSES]
    rejected = [e for e in results if e.status is ExperimentStatus.REJECTED]
    failed = [
        e
        for e in results
        if e.status in (ExperimentStatus.FAILED_SETUP, ExperimentStatus.FAILED_EXECUTION)
    ]
    return promising, rejected, failed


_UNREACHABLE_MARKERS = (
    "can't reach the api server",
    "enotfound",
    "connection_failed",
    "econnrefused",
    "network is unreachable",
    "nodename nor servname",
    "temporary failure in name resolution",
    "connection error",
)


def driver_unreachable(exc: BaseException) -> bool:
    """Whether a planning failure was the AI being out of reach, not a bad answer.

    Seen on the Spooky benchmark: "API Error: Can't reach the API server — check your
    internet or DNS (ENOTFOUND)" from the Claude CLI while the Mac had no network.
    """
    seen: BaseException | None = exc
    while seen is not None:
        if type(seen).__name__ in ("APIConnectionError", "ConnectError", "URLError"):
            return True
        if isinstance(seen, ConnectionError):
            return True
        text = str(seen).lower()
        if any(marker in text for marker in _UNREACHABLE_MARKERS):
            return True
        seen = seen.__cause__
    return False


class DriverUnreachable(RuntimeError):
    """The AI that plans could not be reached at all, so no idea was planned."""


class ComputeUnavailable(RuntimeError):
    """A plan's unchanged code failed on the machine, so none of its ideas ran."""

    def __init__(self, plan_id: str, reason: str) -> None:
        super().__init__(reason)
        self.plan_id = plan_id
        self.reason = reason


class AutorunDeclined(RuntimeError):
    """The human declined the plan at the approval gate."""

    def __init__(self, plan_id: str) -> None:
        super().__init__(f"{plan_id} was not approved")
        self.plan_id = plan_id


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


def observe_experiments(
    conn: sqlite3.Connection,
    experiments: list[Experiment],
    baseline_value: float,
    metric_name: str,
    provider_hint: str | None,
    model_hint: str | None,
    on_progress: ProgressFn | None = None,
) -> dict[str, str]:
    """Read each run's benchmark output back into a one-paragraph observation.

    Returns the observations by experiment id and stores each one on its
    experiment.  Observations are commentary: a failure to produce one is
    reported and skipped, never fatal, and nothing here can change a metric,
    a constraint result or a status.
    """
    from researchforge.ai.observation_gen import (
        ObservationRequest,
        generate_observation,
        read_log_tail,
    )
    from researchforge.ai.service import resolve_provider

    if not experiments:
        return {}

    try:
        ai_provider = resolve_provider(provider_hint=provider_hint, model_hint=model_hint)
    except RuntimeError as exc:
        _report(on_progress, f"  ✗ Cannot write observations: {exc}")
        return {}

    executions = list_executions(conn)
    values = measured_values(executions)
    observations: dict[str, str] = {}

    for experiment in experiments:
        execution = latest_full_execution(executions, experiment.experiment_id)
        if execution is None:
            continue
        request = ObservationRequest(
            experiment_id=experiment.experiment_id,
            title=experiment.title,
            change_summary=experiment.change_summary,
            metric_name=metric_name,
            baseline_value=baseline_value,
            measured_value=values.get(experiment.experiment_id),
            status=experiment.status.value,
            log_tail=read_log_tail(Path(execution.artifacts.stdout_path)),
        )
        try:
            observation = generate_observation(request, ai_provider)
        except Exception as exc:  # noqa: BLE001 — commentary must not end the loop
            _report(on_progress, f"  ✗ {experiment.experiment_id} observation failed: {exc}")
            continue
        if observation is None:
            continue
        observations[experiment.experiment_id] = observation
        update_experiment(conn, experiment.model_copy(update={"observation": observation}))
        _report(on_progress, f"  {experiment.experiment_id}: {observation}")

    return observations


# ---------------------------------------------------------------------------
# Re-synthesis
# ---------------------------------------------------------------------------


def _log_instruction(bundle: Any, log_content: str) -> Any:
    """A copy of the synthesis context carrying the accumulated research log."""
    contextualized = copy.deepcopy(bundle)
    contextualized.instructions = [
        *contextualized.instructions,
        *results_instructions(log_content),
    ]
    return contextualized


def resynthesize_hypotheses(
    conn: sqlite3.Connection,
    provider_hint: str | None,
    model_hint: str | None,
    log_content: str,
    on_progress: ProgressFn | None = None,
) -> list[str]:
    """Generate new hypotheses grounded in the results so far. Returns new ids."""
    from researchforge.ai.service import resolve_provider
    from researchforge.ai.synthesis import synthesize as ai_synthesize
    from researchforge.ai.synthesis import synthesize_hypotheses, write_artifacts
    from researchforge.config.settings import load_settings
    from researchforge.research.context_export import build_context
    from researchforge.research.importers import (
        import_additional_hypotheses,
        import_landscape,
    )
    from researchforge.storage.scan_repository import get_latest_scan

    _report(on_progress, "Re-synthesizing hypotheses from results…")

    try:
        ai_provider = resolve_provider(provider_hint=provider_hint, model_hint=model_hint)
    except RuntimeError as exc:
        _report(on_progress, f"  ✗ Cannot re-synthesize: {exc}")
        return []

    project = get_project(conn)
    scan = get_latest_scan(conn)
    if project is None or scan is None:
        return []

    settings = load_settings()
    bundle = build_context(conn, project, scan, settings)
    if not bundle.papers and not settings.ideas_from_model_knowledge:
        _report(on_progress, "  No papers stored — nothing to re-synthesize from.")
        return []

    if log_content:
        bundle = _log_instruction(bundle, log_content)

    from researchforge.kaggle.hypothesis_pool import leads_instructions

    leads = leads_instructions(conn)
    if leads:
        bundle = copy.deepcopy(bundle)
        bundle.instructions = [*bundle.instructions, *leads]
        _report(on_progress, f"  Including {len(leads) - 2} Kaggle pool lead(s).")

    hypotheses_path = Path(bundle.expected_artifacts.hypotheses_path)
    if not bundle.papers:
        # No paper to ground a landscape in (arXiv refused the search, say). The
        # ideas come from the model's own knowledge, each labelled as such; on
        # Spooky the paper set alone never offered the idea that won (B11).
        _report(
            on_progress, "  No papers stored — asking for ideas from the model's own knowledge."
        )
        try:
            hypotheses_yaml = synthesize_hypotheses(bundle, ai_provider)
        except ValueError as exc:
            _report(on_progress, f"  ✗ Synthesis failed: {exc}")
            return []
        hypotheses_path.parent.mkdir(parents=True, exist_ok=True)
        hypotheses_path.write_text(hypotheses_yaml, encoding="utf-8")
    else:
        try:
            landscape_yaml, hypotheses_yaml = ai_synthesize(bundle, ai_provider)
        except ValueError as exc:
            _report(on_progress, f"  ✗ Synthesis failed: {exc}")
            return []
        landscape_path = Path(bundle.expected_artifacts.landscape_path)
        write_artifacts(landscape_yaml, hypotheses_yaml, landscape_path, hypotheses_path)
        import_landscape(conn, landscape_path, project.id)
    additions = import_additional_hypotheses(conn, hypotheses_path, project.id, settings)
    if not additions.ok:
        _report(
            on_progress,
            f"  ✗ Hypothesis import rejected: {'; '.join(additions.result.errors)}",
        )
        return []

    if additions.restated:
        _report(
            on_progress,
            f"  {len(additions.restated)} candidate(s) restated an idea already "
            f"on record ({', '.join(sorted(set(additions.restated)))}) — skipped.",
        )
    _report(on_progress, f"  ✓ {len(additions.added)} new hypothesis(es)")
    if additions.added:
        try:
            from researchforge.notifications.service import notify_new_hypotheses

            notify_new_hypotheses(len(additions.added), additions.added, project_name=project.id)
        except Exception:
            pass  # notifications must never block the loop
    return additions.added


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


def _report(on_progress: ProgressFn | None, message: str) -> None:
    if on_progress is not None:
        on_progress(message)


@dataclass
class _LoopContext:
    """Everything the loop needs that does not change between rounds."""

    direction: MetricDirection
    metric_name: str
    baseline_value: float
    log: Path


def _prepare(conn: sqlite3.Connection) -> tuple[_LoopContext, str]:
    """Validate the project is loop-ready and initialize the research log."""
    project = get_project(conn)
    if project is None or not project.objective:
        raise RuntimeError("No project found. Run `researchforge project create` first.")

    baseline = get_latest_baseline(conn)
    if baseline is None or baseline.metrics is None:
        raise RuntimeError("No frozen baseline. Run `researchforge baseline run` first.")

    contract = get_active_contract(conn)
    if contract is None:
        raise RuntimeError("No approved contract. Run `researchforge contract approve` first.")

    log = research_log_path()
    if not log.is_file():
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(build_initial_log(project.objective, baseline), encoding="utf-8")

    metric = contract.spec.objective.primary_metric
    return (
        _LoopContext(
            direction=metric.direction,
            metric_name=metric.name,
            baseline_value=baseline.metrics.primary_metric.value,
            log=log,
        ),
        project.objective,
    )


def _restore(result: AutorunResult, state: AutorunState) -> float:
    """Seed a result from persisted state. Returns the elapsed-time offset."""
    result.global_stall_count = state.global_stall_count
    result.best_experiment_id = state.best_experiment_id
    result.best_metric_value = state.best_metric_value
    result.total_experiments = state.total_experiments
    result.resumed_from_round = state.rounds_completed
    result.rounds = [
        RoundSummary(
            round_num=record.round_num,
            hypotheses_planned=record.hypotheses_planned,
            plan_ids=record.plan_ids,
            experiments_run=record.experiments_run,
            promising=record.promising,
            rejected=record.rejected,
            failed=record.failed,
            best_experiment_id=record.best_experiment_id,
            best_metric_value=record.best_metric_value,
            improved_over_previous=record.improved,
            duration_seconds=record.duration_seconds,
        )
        for record in state.rounds
    ]
    return state.elapsed_seconds


def _persist(state: AutorunState, result: AutorunResult, elapsed: float) -> AutorunState:
    updated = state.model_copy(
        update={
            "rounds": [
                RoundRecord(
                    round_num=summary.round_num,
                    hypotheses_planned=summary.hypotheses_planned,
                    plan_ids=summary.plan_ids,
                    experiments_run=summary.experiments_run,
                    promising=summary.promising,
                    rejected=summary.rejected,
                    failed=summary.failed,
                    best_experiment_id=summary.best_experiment_id,
                    best_metric_value=summary.best_metric_value,
                    improved=summary.improved_over_previous,
                    duration_seconds=summary.duration_seconds,
                    completed_at=datetime.now(UTC),
                )
                for summary in result.rounds
            ],
            "rounds_completed": len(result.rounds),
            "global_stall_count": result.global_stall_count,
            "best_experiment_id": result.best_experiment_id,
            "best_metric_value": result.best_metric_value,
            "total_experiments": result.total_experiments,
            "objective_achieved": result.objective_achieved,
            "stop_reason": result.stop_reason,
            "elapsed_seconds": elapsed,
            "status": "stopped" if result.stop_reason else "running",
        }
    )
    save_state(updated)
    return updated


def run_autorun(
    conn: sqlite3.Connection,
    config: AutorunConfig,
    on_progress: ProgressFn | None = None,
    gate: ApprovalGate | None = None,
    resume: bool = False,
) -> AutorunResult:
    """Execute the autonomous research loop, accounting for what it spends.

    The loop is where nearly all of a project's model calls happen, so this is
    where the token ledger is opened and flushed.
    """
    from researchforge.storage.ai_call_repository import metered

    project = get_project(conn)
    with metered(conn, project.id if project is not None else "unknown"):
        return _run_autorun(conn, config, on_progress, gate, resume)


def _run_autorun(
    conn: sqlite3.Connection,
    config: AutorunConfig,
    on_progress: ProgressFn | None = None,
    gate: ApprovalGate | None = None,
    resume: bool = False,
) -> AutorunResult:
    """Execute the autonomous research loop.

    `gate` is consulted before the first plan of a fresh loop runs — the human
    approval for autonomous execution.  Subsequent plans run unattended.
    """
    loop, _objective = _prepare(conn)
    result = AutorunResult(
        baseline_value=loop.baseline_value,
        metric_name=loop.metric_name,
        direction=loop.direction,
        target_value=config.target_value,
    )

    elapsed_offset = 0.0
    state = new_state(config.as_settings())
    if resume:
        previous = load_state()
        if previous is None:
            raise RuntimeError(
                "No autorun state to resume. Start a loop with `researchforge autorun`."
            )
        elapsed_offset = _restore(result, previous)
        state = previous.model_copy(update={"status": "running"})
        _report(
            on_progress,
            f"Resuming after round {previous.rounds_completed} "
            f"(stall {previous.global_stall_count}/{config.global_stall}, "
            f"{elapsed_offset / 3600:.1f}h already spent).",
        )

    started = time.monotonic()

    def elapsed_seconds() -> float:
        return elapsed_offset + (time.monotonic() - started)

    def budget_exhausted() -> bool:
        return config.max_hours is not None and elapsed_seconds() >= config.max_hours * 3600

    best_experiment, best_value = get_current_best(conn, loop.baseline_value, loop.direction)
    result.best_experiment_id = best_experiment.experiment_id if best_experiment else None
    result.best_metric_value = best_value

    round_num = result.resumed_from_round
    result.compute_failures = config.compute_failures

    def machine_failure(why: str, what: str, short: str) -> bool:
        """Count a round that failed for the machine or the AI, not the idea (1.8).

        Returns True when the loop should stop for the person.
        """
        nonlocal state
        result.compute_failures += 1  # no stall: this says nothing about the ideas
        _report(
            on_progress,
            f"  ✗ Nothing ran: {what}, so this is the machine, not the idea "
            f"({result.compute_failures}/{config.compute_pause_after} rounds in a row).",
        )
        stop = result.compute_failures >= config.compute_pause_after
        if stop:
            result.compute_unavailable = why
            result.stop_reason = (
                f"compute unavailable ({short}): {what} {result.compute_failures} rounds in a row"
            )
        state = _persist(state, result, elapsed_seconds())
        return stop

    while True:
        round_num += 1

        if config.max_rounds is not None and round_num > config.max_rounds:
            result.stop_reason = f"max rounds ({config.max_rounds}) reached"
            break
        if result.global_stall_count >= config.global_stall:
            result.stop_reason = (
                f"global stall: {config.global_stall} consecutive rounds with no improvement"
            )
            break
        if budget_exhausted():
            result.stop_reason = f"time limit ({config.max_hours}h) reached"
            break

        _report(on_progress, f"\n{PROGRESS_SEPARATOR}")
        _report(
            on_progress,
            f"Round {round_num}"
            + (f"/{config.max_rounds}" if config.max_rounds else "")
            + f" · best {loop.metric_name} = {best_value:.4f}"
            + (f" ({best_experiment.experiment_id})" if best_experiment else " (baseline)")
            + f" · stall {result.global_stall_count}/{config.global_stall}",
        )
        if config.target_value is not None:
            pct = target_progress_pct(
                best_value, loop.baseline_value, config.target_value, loop.direction
            )
            _report(
                on_progress,
                f"  Target: {best_value:.4f} / {config.target_value} ({pct:.0f}%)",
            )

        # A plan whose unchanged code failed on the machine never ran: run it again
        # before paying for a new one. That retry is also how the loop learns the
        # machine is back (roadmap 1.8; Spooky attempts 2 and 3 paid for 132 plans
        # that never ran).
        retry_plan = _next_stranded_plan(conn, on_progress)
        if retry_plan is not None:
            pending: list[Hypothesis] = []
            round_started = time.monotonic()
            plan_ids = [retry_plan]
        else:
            # Which node the round expands. With --explore 0 this is the current
            # best; above 0 the search can pivot to an under-explored branch.
            view = build_graph_view(conn, loop.baseline_value, loop.direction)

            merge_plan_ids: list[str] = []
            if config.merge:
                proposal = propose_merge(
                    view.nodes,
                    view.ancestors_of,
                    view.already_merged,
                    hypothesis_of=view.hypothesis_of,
                    failed=failed_merges(conn),
                )
                if proposal is not None:
                    merged = plan_merge(conn, proposal, config.provider, config.model, on_progress)
                    if merged is not None:
                        merge_plan_ids.append(merged)
                    else:
                        record_failed_merge(conn, *proposal.parents, reason="could not be planned")

            remaining = (
                None
                if config.max_hours is None
                else max(0.0, config.max_hours * 60 - elapsed_seconds() / 60)
            )
            node, pending = choose_next_move(conn, view, config, loop, remaining)

            # The best node has nothing left to try, so the order fell through to
            # a weaker one. Every idea on record is already in the best node's
            # lineage; what it needs is a new idea, not an old idea somewhere
            # worse. On Spooky the loop never asked: it spent the rest of the run
            # below its best node, which nothing ever built on (B10).
            asked_for_more = False
            best = best_node(view, config)
            if (
                best is not None
                and config.resynthesize
                and (node is None or node.node_id != best.node_id)
                and not deepens_best(conn, view, best, node, pending)
                and dry_resynthesis(conn).get(best.node_id) != len(list_hypotheses(conn))
            ):
                _report(
                    on_progress,
                    f"  Every idea on record has been tried on the best node, {best.node_id}.",
                )
                asked_for_more = True
                new_ids = resynthesize_hypotheses(
                    conn,
                    config.provider,
                    config.model,
                    build_resynth_context(loop.log),
                    on_progress,
                )
                if new_ids:
                    node, pending = choose_next_move(conn, view, config, loop, remaining)
                else:
                    record_dry_resynthesis(conn, best.node_id, len(list_hypotheses(conn)))

            # Nothing left anywhere in the graph is what re-synthesis is for. That
            # is a fact about the frontier, not about which round this happens to
            # be: a second invocation starts at round one with the whole graph
            # already explored.
            if not pending and not merge_plan_ids and config.resynthesize and not asked_for_more:
                asked_for_more = True
                new_ids = resynthesize_hypotheses(
                    conn,
                    config.provider,
                    config.model,
                    build_resynth_context(loop.log),
                    on_progress,
                )
                if new_ids:
                    node, pending = choose_next_move(conn, view, config, loop, remaining)

            # Out of new ideas and out of moves on the winning branches. Old ideas
            # on the branches that never won are all that is left, so take them
            # rather than stop with the clock still running.
            if not pending and not merge_plan_ids:
                node, pending = choose_next_move(conn, view, config, loop, remaining, retreat=True)

            if not pending and not merge_plan_ids:
                result.stop_reason = (
                    "no new hypotheses could be generated"
                    if asked_for_more
                    else "no hypotheses left to try"
                )
                break

            expand_from = (
                node.node_id if node is not None and node.node_id != BASELINE_NODE else None
            )
            if pending:
                _report(on_progress, f"  {_move_summary(node, pending, loop)}")

            round_started = time.monotonic()
            try:
                plan_ids = merge_plan_ids + plan_all_hypotheses(
                    conn,
                    pending,
                    config.provider,
                    config.model,
                    expand_from,
                    on_progress,
                    moves=planning_moves(
                        conn, loop.baseline_value, loop.direction, expand_from, pending
                    ),
                )
            except DriverUnreachable as exc:
                if machine_failure(
                    str(exc), "the AI that plans could not be reached", "AI unreachable"
                ):
                    break
                continue
            if not plan_ids:
                result.global_stall_count += 1
                _report(on_progress, "  No plan survived validation this round.")
                state = _persist(state, result, elapsed_seconds())
                continue

        promising: list[Experiment] = []
        rejected: list[Experiment] = []
        failed: list[Experiment] = []
        first_plan_gate = (
            gate if config.ask_every_plan or (round_num == 1 and not config.yes) else None
        )
        machine_down = ""

        for index, plan_id in enumerate(plan_ids):
            if budget_exhausted():
                _report(
                    on_progress,
                    f"  Time limit reached — {len(plan_ids) - index} plan(s) left unrun.",
                )
                break
            try:
                if plan_id == retry_plan:
                    plan_promising, plan_rejected, plan_failed = rerun_stranded_plan(
                        conn,
                        plan_id,
                        config.stall,
                        on_progress,
                        metric_gate=not config.no_metric_gate,
                    )
                else:
                    plan_promising, plan_rejected, plan_failed = run_single_plan(
                        conn,
                        plan_id,
                        config.stall,
                        on_progress,
                        gate=first_plan_gate if index == 0 or config.ask_every_plan else None,
                        metric_gate=not config.no_metric_gate,
                    )
            except ComputeUnavailable as exc:
                # The rest of this round's plans would hit the same machine.
                machine_down = exc.reason
                break
            except AutorunDeclined:
                result.stop_reason = "plan not approved"
                _persist(state, result, elapsed_seconds())
                result.total_duration_seconds = elapsed_seconds()
                return result
            promising.extend(plan_promising)
            rejected.extend(plan_rejected)
            failed.extend(plan_failed)
            _notify_experiment_results(conn, plan_promising + plan_rejected + plan_failed, loop)
            if config.kaggle or config.judgment:
                _record_kaggle_evidence(
                    conn, plan_promising + plan_rejected + plan_failed, loop, config, on_progress
                )

        if machine_down and not (promising or rejected or failed):
            if machine_failure(
                machine_down, "the unchanged code failed on the machine", "machine down"
            ):
                break
            continue
        if promising or rejected or failed:
            result.compute_failures = 0

        previous_best = best_value
        best_experiment, best_value = get_current_best(conn, loop.baseline_value, loop.direction)
        improved = is_better(best_value, previous_best, loop.direction)

        if improved:
            result.global_stall_count = 0
            result.best_experiment_id = best_experiment.experiment_id if best_experiment else None
            result.best_metric_value = best_value
            _report(
                on_progress,
                f"  ✓ New best: {loop.metric_name} = {best_value:.4f} "
                f"({best_experiment.experiment_id if best_experiment else 'baseline'})",
            )
        else:
            result.global_stall_count += 1
            _report(
                on_progress,
                f"  ✗ No improvement (stall {result.global_stall_count}/{config.global_stall})",
            )

        round_experiments = [*promising, *rejected, *failed]
        observations: dict[str, str] = {}
        if config.observe and round_experiments:
            _report(on_progress, "  Reading run output…")
            observations = observe_experiments(
                conn,
                round_experiments,
                loop.baseline_value,
                loop.metric_name,
                config.provider,
                config.model,
                on_progress,
            )

        update_log_after_round(
            loop.log,
            round_num,
            round_experiments,
            loop.baseline_value,
            loop.metric_name,
            best_experiment,
            best_value,
            loop.direction,
            observations,
        )

        result.rounds.append(
            RoundSummary(
                round_num=round_num,
                hypotheses_planned=[h.hypothesis_id for h in pending],
                plan_ids=plan_ids,
                experiments_run=len(round_experiments),
                promising=[e.experiment_id for e in promising],
                rejected=[e.experiment_id for e in rejected],
                failed=[e.experiment_id for e in failed],
                best_experiment_id=best_experiment.experiment_id if best_experiment else None,
                best_metric_value=best_value,
                improved_over_previous=improved,
                duration_seconds=time.monotonic() - round_started,
            )
        )
        result.total_experiments += len(round_experiments)

        if config.target_value is not None and reaches_target(
            best_value, config.target_value, loop.direction
        ):
            result.objective_achieved = True
            comparison = "≥" if loop.direction is MetricDirection.MAXIMIZE else "≤"
            result.stop_reason = (
                f"objective achieved: {loop.metric_name} = {best_value:.4f} "
                f"{comparison} {config.target_value}"
            )
            state = _persist(state, result, elapsed_seconds())
            break

        state = _persist(state, result, elapsed_seconds())

    result.total_duration_seconds = elapsed_seconds()
    if not result.stop_reason:
        result.stop_reason = "completed all rounds"
    _persist(state, result, result.total_duration_seconds)
    return result


# ---------------------------------------------------------------------------
# Notifications
# ---------------------------------------------------------------------------


def _notify_experiment_results(
    conn: sqlite3.Connection, experiments: list[Experiment], loop: _LoopContext
) -> None:
    """Push one notification per finished experiment: its measured delta and status.

    Errors are swallowed — a notification must never stop the loop.
    """
    if not experiments:
        return
    try:
        from researchforge.notifications.service import Notification, send_notification

        values = measured_values(list_executions(conn))
        for exp in experiments:
            value = values.get(exp.experiment_id)
            status = exp.status.value
            if value is not None and loop.baseline_value:
                gain = gain_over_baseline(value, loop.baseline_value, loop.direction)
                delta = f"{loop.metric_name} {value:.4f} ({gain:+.4f} vs baseline)"
                improved = gain > 0
            else:
                delta = "no metric measured"
                improved = False
            icon = "✅" if improved else "❌" if status.startswith(("rejected", "failed")) else "⚠️"
            send_notification(
                Notification(
                    title=f"RF experiment: {exp.experiment_id}",
                    message=f"{icon} {exp.title[:50]} → {delta} [{status}]",
                    tags=["white_check_mark" if improved else "x"],
                    priority="default",
                )
            )
    except Exception:
        pass


def _record_kaggle_evidence(
    conn: sqlite3.Connection,
    experiments: list[Experiment],
    loop: _LoopContext,
    config: AutorunConfig,
    on_progress: ProgressFn | None,
) -> None:
    """Tag each finished experiment with evidence tier and a Kaggle GPU decision.

    Errors are reported, never raised — evidence bookkeeping must not stop the loop.
    """
    if not experiments:
        return
    try:
        from researchforge.autorun import kaggle_mode

        state_dir = loop.log.parent
        records = kaggle_mode.assess(
            conn, experiments, baseline_value=loop.baseline_value, direction=loop.direction
        )
        if config.judgment:
            kaggle_mode.apply_judgment(state_dir, records, config.judge)
        kaggle_mode.save_evidence(state_dir, records)
        for rec in records:
            worth = {
                True: "worth Kaggle GPU",
                False: "not worth Kaggle GPU",
                None: "awaiting your call",
            }[rec.worth_kaggle_gpu]
            _report(
                on_progress,
                f"  🧭 {rec.experiment_id}: {rec.evidence_tier}, local metric "
                f"{rec.metric_confidence} confidence — {worth}",
            )
    except Exception as exc:
        _report(on_progress, f"  ⚠️  Kaggle evidence not recorded: {type(exc).__name__}: {exc}")
