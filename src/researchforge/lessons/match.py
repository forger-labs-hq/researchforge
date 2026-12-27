"""Which lessons fit a project, and the lines a proposer sees (roadmap 5.2).

Matching is by tags, deterministic, no embeddings (decision G5-B). A lesson's tag that
says ``any`` fits everything. Otherwise:

- **platform** and **data shape** must agree with the project's facts. "Split by the
  group key" is for projects whose data has repeated groups, so a project without that
  fact doesn't get it (Spooky, text with no group column);
- **task type**, **metric** and **compute** must agree when the project's fact is
  known; an unknown one doesn't rule a lesson out.

At most ``MAX_IN_PROMPT`` lessons go into a prompt, confirmed ones first. Lessons
delivered as code (infra fixes already in ResearchForge) match but are never prompted,
and neither are stale or retired ones.
"""

from __future__ import annotations

import os
from typing import Any

MAX_IN_PROMPT = 5
# The "without" arm of the does-it-learn test (5.9): the same run with lessons and
# priors switched off.
OFF_SWITCH = "RESEARCHFORGE_NO_LESSONS"


def switched_off() -> bool:
    return os.environ.get(OFF_SWITCH, "").strip() not in ("", "0", "false", "no")


STRICT = ("platform", "data_shape")
PROMPTED = ("proposed", "confirmed")


def fits(lesson: dict[str, Any], facts: dict[str, list[str]]) -> bool:
    for key, wanted in (lesson.get("tags") or {}).items():
        values = {str(v) for v in wanted or ["any"]}
        if "any" in values:
            continue
        known = {str(v) for v in facts.get(key) or []}
        if not known:
            if key in STRICT:
                return False
            continue
        if not values & known:
            return False
    return True


def matching(lessons: list[dict[str, Any]], facts: dict[str, list[str]]) -> list[dict[str, Any]]:
    """Every lesson that fits, retired ones left out, confirmed and confident first."""
    fit = [x for x in lessons if x.get("status") != "retired" and fits(x, facts)]
    return sorted(fit, key=_rank)


def _rank(lesson: dict[str, Any]) -> tuple[int, int, int]:
    order = {"confirmed": 0, "proposed": 1, "stale": 2}
    return (
        order.get(str(lesson.get("status")), 3),
        -int(lesson.get("confidence") or 0),
        int(str(lesson["id"]).split("-", 1)[1]),
    )


def for_prompt(lessons: list[dict[str, Any]], facts: dict[str, list[str]]) -> list[dict[str, Any]]:
    """The lessons a proposer is shown: prompt-delivered, live, at most five."""
    live = [
        x for x in matching(lessons, facts) if x["delivery"] == "prompt" and x["status"] in PROMPTED
    ]
    return live[:MAX_IN_PROMPT]


def _evidence(lesson: dict[str, Any]) -> str:
    parts = []
    for e in (lesson.get("evidence") or [])[:2]:
        if not isinstance(e, dict):
            continue
        bits = [str(e[k]) for k in ("project", "rounds", "numbers") if e.get(k)]
        if bits:
            parts.append(" ".join(bits))
    return "; ".join(parts)


def prompt_line(lesson: dict[str, Any]) -> str:
    trust = (
        "confirmed across projects"
        if lesson["status"] == "confirmed"
        else "seen in one project: advice, not a rule"
    )
    evidence = _evidence(lesson)
    line = f"[{lesson['id']}] ({trust}) {lesson['claim']}"
    if evidence:
        line += f" Evidence: {evidence[:300]}"
    return line


FOLLOW_RULE = (
    "These come from other projects. A round that acts on one says so in its description "
    '("from L-001: ..."); a lesson that doesn\'t fit here can be ignored.'
)


def prompt_lines(lessons: list[dict[str, Any]], facts: dict[str, list[str]]) -> list[str]:
    return [prompt_line(x) for x in for_prompt(lessons, facts)]
