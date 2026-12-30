"""``researchforge health --auto``: below the threshold, start the repo loop on the
top tasks, within a budget (roadmap 8.5, decision H-3).

Proposing stays the default: below the threshold, ``health`` writes a ranked task list
and sends one notification. ``--auto --max-rounds N`` goes one step further:
- it adds the top tasks to the project as hypotheses (source: the health check, each
  with the finding as its evidence);
- it turns on repository auto-run with at most N rounds today;
- it starts one launch through the usual gates.

The loop then plans, benchmarks and judges each fix like any experiment: a fix counts
only when the contract's metric rises beyond the noise, and the next ``health`` run
shows whether the score rose.

Nothing is bypassed:
- the approval mode stays as the person set it, so with "ask" (the default) every plan
  still waits for Approve plan;
- shipping is a draft PR at most, and a human merges;
- with no cap given, ``--auto`` refuses to start.
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from typing import Any

from researchforge.health import checks, hooks

TOP_TASKS = 3
SOURCE = "health check"


def _hypotheses(conn: Any, ranked: list[dict[str, Any]], tree: str) -> list[str]:
    """Add the top tasks as hypotheses (skipping ones already there). Returns their ids."""
    from researchforge.domain.hypothesis import Hypothesis, Level, NoveltyConfidence
    from researchforge.storage.hypothesis_repository import (
        list_hypotheses,
        next_hypothesis_ids,
        replace_hypotheses,
    )
    from researchforge.storage.project_repository import get_project

    project = get_project(conn)
    if project is None:
        return []
    existing = list_hypotheses(conn)
    known = {h.claim for h in existing}
    fresh = [t for t in ranked[:TOP_TASKS] if f"Fix: {t['task']}" not in known]
    ids = next_hypothesis_ids(conn, len(fresh))
    added = [
        Hypothesis(
            hypothesis_id=hid,
            title=f"Health: {t['check']}"[:120],
            claim=f"Fix: {t['task']}",
            rationale=(
                f"`researchforge health` found this on tree {tree[:12]} ({t['check']}); "
                "the repository's health is below its threshold."
            ),
            repository_observations=[t["task"]],
            feasibility=Level.HIGH,
            estimated_effort=Level.LOW,
            novelty_confidence=NoveltyConfidence.UNKNOWN,
            proposed_experiment=(
                "Make the smallest change that fixes the finding, then benchmark it as usual."
            ),
            limitations=[f"from the {SOURCE}; judged by the contract's metric"],
        )
        for hid, t in zip(ids, fresh, strict=True)
    ]
    if added:
        replace_hypotheses(conn, project.id, [*existing, *added])
    return [h.hypothesis_id for h in added]


def start(root: Path, report: checks.Report, max_rounds: int | None) -> str:
    """Below the threshold: add the tasks and start one capped launch. Returns what it did."""
    from researchforge.autorun import unattended as ua
    from researchforge.storage.db import open_project_db

    limit = hooks.threshold(root)
    if limit is None or report.score is None or report.score >= limit:
        return "health is not below its threshold: nothing to start"
    if not max_rounds or max_rounds < 1:
        return "--auto needs a budget: --max-rounds N (the most rounds it may run today)"
    if not (root / ".researchforge" / "researchforge.db").is_file():
        return "not a ResearchForge project: run `researchforge init` here first"
    ranked = hooks.tasks(report)
    if not ranked:
        return "below the threshold but no task to work on"
    with closing(open_project_db(root)) as conn:
        added = _hypotheses(conn, ranked, report.tree)
    cfg = ua.RepoAutoRunConfig.load(root)
    cfg.enabled = True
    cfg.max_rounds_per_day = max_rounds
    cfg.rounds_per_launch = min(cfg.rounds_per_launch, max_rounds)
    cfg.save(root)
    status, detail = ua.start_if_ready(root)
    gate = "each plan waits for Approve plan" if not cfg.standing else "standing approval"
    hyp = f"added {', '.join(added)} from the top tasks" if added else "tasks already added"
    return (
        f"{hyp}; auto-run on, at most {max_rounds} round(s) today ({gate}); "
        f"launch: {status}, {detail}. Stop any time: researchforge auto-run stop"
    )
