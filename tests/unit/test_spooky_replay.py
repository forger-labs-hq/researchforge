"""Replay the Spooky benchmark's scheduling with the fixed rules (bugs B4 and B7).

`tests/fixtures/spooky_replay.json` was extracted, read-only, from ResearchForge
0.4.9's database and logs on the MLE-bench Spooky Author Identification run of
2026-11-30: the six hypotheses Claude wrote at minute 6, with the effort each
was rated, the first outcome each produced, and the real log lines of the
crashes. In that run hyp-004 (transformer fine-tuning, the eventual winner)
first ran as the 12th experiment, crashed twice on out-of-memory in under 90 s,
was parked, and only produced its 0.2553 as the 21st of 22.

The replay drives the real frontier, log checks and judging function with
those outcomes. One simplification, stated so it is not mistaken for more: an
outcome is replayed as the value that hypothesis first measured in the real
run, whichever node it is now tried at.
"""

from __future__ import annotations

import json
from pathlib import Path

from researchforge.autorun.frontier import (
    Attempt,
    available_hypotheses,
    move_at,
    rank_hypotheses,
)
from researchforge.domain.baseline import BaselineRun
from researchforge.domain.contract import MetricDirection
from researchforge.domain.experiment import NOT_A_PARENT, DecisionFlag, ExperimentStatus
from researchforge.execution import log_signals
from researchforge.execution.experiments import ParentReference, _full_decision
from researchforge.execution.metrics import MetricResult
from researchforge.experiments.selection import BASELINE_NODE

FIXTURE = Path(__file__).parent.parent / "fixtures" / "spooky_replay.json"


def _metrics(value: float) -> MetricResult:
    return MetricResult.model_validate(
        {"schema_version": 1, "primary_metric": {"name": "log_loss", "value": value}}
    )


def replay(tmp_path: Path, max_experiments: int = 12) -> list[dict[str, object]]:
    data = json.loads(FIXTURE.read_text())
    baseline = BaselineRun.model_construct(metrics=_metrics(data["baseline"]))
    hypotheses = {h["hypothesis_id"]: h for h in data["hypotheses"]}
    outcomes = {h: list(spec["runs"]) for h, spec in hypotheses.items()}
    priors = {h: (None, spec["estimated_effort"]) for h, spec in hypotheses.items()}

    values: dict[str, float] = {BASELINE_NODE: data["baseline"]}
    lineage: dict[str, set[str]] = {BASELINE_NODE: set()}
    usable: set[str] = {BASELINE_NODE}  # nodes the search may build on
    attempts: list[Attempt] = []
    log: list[dict[str, object]] = []
    empty = tmp_path / "parent.log"
    empty.write_text("")

    for number in range(1, max_experiments + 1):
        chosen = None
        for node in sorted(usable, key=lambda n: (values[n], n)):  # best log loss first
            open_here = available_hypotheses(sorted(hypotheses), node, attempts, lineage[node])
            if open_here:
                chosen = node, rank_hypotheses(open_here, attempts, priors)[0]
                break
        if chosen is None or not outcomes[chosen[1]]:
            break
        node, hypothesis = chosen
        move = move_at(hypothesis, node, attempts)
        experiment = f"r{number:02d}"
        plan = f"plan-{number:03d}"
        run = outcomes[hypothesis].pop(0)
        entry: dict[str, object] = {"experiment": experiment, "hypothesis": hypothesis}
        entry.update(node=node, move=move, original=run["experiment_id"])

        if "value" not in run:
            # The stage crashed; the run retries it once as it is, and the
            # retry is the next recorded crash.
            retry = outcomes[hypothesis].pop(0)
            signals = []
            for crash in (run, retry):
                path = tmp_path / f"{crash['experiment_id']}.log"
                path.write_text(crash["log"] + "\n")
                signals.append(log_signals.infrastructure_failure([path], crash["failure_reason"]))
            assert all(s is not None and s.kind == "out_of_memory" for s in signals)
            attempts.append(Attempt(hypothesis, node, plan_id=plan, infra=True))
            entry.update(result="infrastructure", retried_as=retry["experiment_id"])
            log.append(entry)
            continue

        value = run["value"]
        run_log = tmp_path / f"{run['experiment_id']}.log"
        run_log.write_text(run.get("log", "") + "\n")
        hidden = log_signals.hidden_error([run_log], [empty])
        parent = None if node == BASELINE_NODE else ParentReference(node, values[node], ())
        decision, status = _full_decision(
            _metrics(value), [], baseline, MetricDirection.MINIMIZE, parent=parent, hidden=hidden
        )
        values[experiment] = value
        lineage[experiment] = lineage[node] | {hypothesis}
        if decision.flag not in NOT_A_PARENT:
            usable.add(experiment)
        attempts.append(
            Attempt(
                hypothesis,
                node,
                gain=max(0.0, data["baseline"] - value),
                no_op=parent is not None and value == parent.value,
                plan_id=plan,
                beat_parent=status is ExperimentStatus.PROMISING,
            )
        )
        entry.update(result=status.value, flag=decision.flag, value=value)
        log.append(entry)
    return log


def test_the_winning_idea_runs_early_and_its_crash_is_retried(tmp_path: Path) -> None:
    log = replay(tmp_path)
    order = [(e["experiment"], e["hypothesis"], e["move"], e["result"]) for e in log]

    # Every idea gets one variant (a probe) before any is deepened.
    probes = [e["hypothesis"] for e in log if e["move"] == "probe"]
    assert len(probes) == len(set(probes))

    first_try = next(i for i, e in enumerate(log, 1) if e["hypothesis"] == "hyp-004")
    assert first_try <= 5, order  # was the 12th experiment
    crash = log[first_try - 1]
    assert crash["result"] == "infrastructure", order
    assert crash["retried_as"] == "exp-013"  # the in-run retry, not a new plan

    # Not parked: its very next turn is a retry, and it produces the winner.
    retry = next(e for e in log[first_try:] if e["hypothesis"] == "hyp-004")
    assert retry["move"] == "retry", order
    assert retry["original"] == "exp-022" and retry["result"] == "promising", order
    assert log.index(retry) + 1 <= 7, order  # was the 21st of 22

    # The no-op (exp-018's real "continuing WITHOUT" line) is never built on.
    noop = next(e for e in log if e["original"] == "exp-018")
    assert noop["flag"] in (DecisionFlag.HIDDEN_ERROR, DecisionFlag.NO_EFFECT)
    assert all(e["node"] != noop["experiment"] for e in log)


def test_the_original_order_is_what_the_fixture_says(tmp_path: Path) -> None:
    """Guard the comparison: in the real run hyp-004 was the 12th experiment."""
    data = json.loads(FIXTURE.read_text())
    first = next(i for i, e in enumerate(data["original_order"], 1) if e.endswith("hyp-004"))
    winner = next(i for i, e in enumerate(data["original_order"], 1) if e.startswith("exp-022"))
    assert (first, winner) == (12, 21)
