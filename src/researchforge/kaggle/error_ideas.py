"""Ideas from where the model is wrong: the vault's error groups (roadmap 3.2).

Inside the Kaggle notebook, the vault harness scores the held-back rows group by group:
each value of a column with few values, and the quartiles of numeric columns and of
text lengths. Only a table comes back with the vault's line: column, group, size,
score and impact (``vault_harness.error_groups``). No rows, ids or predictions leave
the notebook, as the standing rule requires.

After each measured round, the monitor turns the group that costs the most into one
idea for the pool. The group's numbers are its evidence: "rows with `author` = MWS
(31% of the vault) score 0.52 against 0.41 overall". The proposer then aims a change at
them. It is the vault, a trusted split, so the errors are not the training data's own
(G3-C). Once per round; nothing when no group is worse than the whole vault by more
than its noise.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from researchforge.kaggle.workspace import atomic_write_json, read_json

STATE_FILE = "error_ideas.json"
SOURCE = "error_analysis"


def groups_of(art: Path, round_num: int) -> tuple[float | None, float, list[dict[str, Any]]]:
    """(the vault's overall score, its noise, its error groups) for one round."""
    outputs = read_json(art / "round_outputs.json", {}) or {}
    entry = outputs.get(str(round_num)) if isinstance(outputs, dict) else None
    v = entry.get("vault") if isinstance(entry, dict) else None
    if not isinstance(v, dict) or v.get("status") != "measured":
        return None, 0.0, []
    groups = [g for g in v.get("groups") or [] if isinstance(g, dict)]
    overall = v.get("vault")
    noise = v.get("noise")
    return (
        float(overall) if isinstance(overall, int | float) else None,
        float(noise) if isinstance(noise, int | float) else 0.0,
        groups,
    )


def worst(
    groups: list[dict[str, Any]], overall: float, noise: float, maximize: bool
) -> dict[str, Any] | None:
    """The group that costs the most, if any is worse than the whole vault beyond noise."""
    bad = []
    for g in groups:
        try:
            score, impact = float(g["score"]), float(g["impact"])
        except (KeyError, TypeError, ValueError):
            continue
        worse_by = overall - score if maximize else score - overall
        if worse_by > 2 * noise and (impact < 0 if maximize else impact > 0):
            bad.append((abs(impact), g))
    return max(bad, key=lambda pair: pair[0])[1] if bad else None


def describe(g: dict[str, Any]) -> str:
    if g.get("kind") == "value":
        return f"rows with `{g['column']}` = {g['group']}"
    if g.get("kind") == "length quartile":
        return f"rows whose `{g['column']}` length is in {g['group']}"
    return f"rows with `{g['column']}` in {g['group']}"


def idea_for(g: dict[str, Any], overall: float, metric: str, round_num: int) -> dict[str, Any]:
    who = describe(g)
    share = float(g.get("share") or 0.0)
    evidence = (
        f"On round {round_num}'s vault, {who} ({g.get('n')} rows, {share:.0%} of the vault) "
        f"score {g['score']} {metric} against {overall} overall: the largest share of the "
        "vault's error."
    )
    return {
        "idea": f"Target the weakest group: {who} — change what the model does for them",
        "rationale": evidence,
        "source": SOURCE,
        "source_refs": [f"vault round {round_num}"],
        "credit": "error analysis on the vault, by ResearchForge",
        "priority": 2,
        "injected_at": datetime.now().isoformat(timespec="seconds"),
        "tested": False,
        "evidence": {
            "round": round_num,
            "group": {k: g.get(k) for k in ("column", "kind", "group", "n", "share", "score")},
            "overall": overall,
        },
    }


def propose(art: Path, round_num: int) -> dict[str, Any] | None:
    """Add the round's worst group as an idea, once. Returns the entry, or None."""
    from researchforge.kaggle.hypothesis_pool import idea_key, load_pool
    from researchforge.kaggle.vault import maximize_of

    state = read_json(art / STATE_FILE, {}) or {}
    done = set(state.get("rounds") or [])
    if round_num in done:
        return None
    overall, noise, groups = groups_of(art, round_num)
    if overall is None or not groups:
        return None
    state["rounds"] = sorted(done | {round_num})
    atomic_write_json(art / STATE_FILE, state)
    g = worst(groups, overall, noise, maximize_of(art))
    if g is None:
        return None
    meta = read_json(art / "competition_metadata.json", {}) or {}
    metric = str(meta.get("metric_name") or meta.get("kaggle_metric") or "")
    entry = idea_for(g, overall, metric, round_num)
    pool = load_pool(art)
    key = idea_key(entry["idea"])
    if any(idea_key(str(h.get("idea", ""))) == key for h in pool):
        return None
    pool.append(entry)
    atomic_write_json(art / "pending_hypotheses.json", pool)
    return entry


def apply(art: Path) -> str:
    """Monitor step: an idea from each newly measured round's worst error group."""
    outputs = read_json(art / "round_outputs.json", {}) or {}
    if not isinstance(outputs, dict):
        return ""
    added = []
    for key in sorted(outputs, key=lambda k: int(k) if str(k).isdigit() else -1):
        if not str(key).isdigit():
            continue
        entry = propose(art, int(key))
        if entry is not None:
            added.append(f"R{key}: {entry['idea'][:80]}")
    return "; ".join(added)
