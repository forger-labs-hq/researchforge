"""A project's tags for matching lessons (roadmap 5.2), read from what RF recorded.

Kaggle: the platform; the task type and metric from setup's facts; the data shape from
the leak scan and the vault (repeated group columns → ``grouped_rows``); the compute
target. Repo: the platform and where the benchmark runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

_SUPERVISED = {"classification", "regression", "ranking", "retrieval", "multilabel"}


def _read(path: Path) -> Any:
    from researchforge.kaggle.workspace import read_json

    return read_json(path, None)


def group_columns(art: Path) -> list[str]:
    """Repeated group columns the leak scan or the vault found in this project."""
    found: list[str] = []
    vault_cfg = _read(art / "vault.json")
    if isinstance(vault_cfg, dict) and vault_cfg.get("group_column"):
        found.append(str(vault_cfg["group_column"]))
    outputs = _read(art / "round_outputs.json")
    for out in (outputs or {}).values() if isinstance(outputs, dict) else []:
        scan = out.get("leak_scan") if isinstance(out, dict) else None
        groups = scan.get("groups") if isinstance(scan, dict) else None
        for g in groups or []:
            if isinstance(g, dict) and g.get("column") and str(g["column"]) not in found:
                found.append(str(g["column"]))
    return found


def kaggle_facts(art: Path) -> dict[str, list[str]]:
    facts = _read(art / "facts.json")
    facts = facts if isinstance(facts, dict) else {}
    meta = _read(art / "competition_metadata.json")
    meta = meta if isinstance(meta, dict) else {}
    out: dict[str, list[str]] = {"platform": ["kaggle"]}
    # Facts read from Kaggle's API (0.4.60) beat setup's guess from the slug.
    first, second = (meta, facts) if meta.get("api_facts_at") else (facts, meta)
    task = str(first.get("task_type") or second.get("task_type") or "").strip().lower()
    if task:
        out["task_type"] = [task] + (["any_supervised"] if task in _SUPERVISED else [])
    metric = str(facts.get("metric") or meta.get("metric") or "").strip().lower()
    if metric:
        out["metric"] = [metric.replace(" ", "_")]
    if group_columns(art):
        out["data_shape"] = ["grouped_rows"]
    setup = _read(art / "overnight_setup.json")
    compute = str(setup.get("selected_gpu") or "") if isinstance(setup, dict) else ""
    compute = compute or str(facts.get("recommended_compute") or "")
    if compute:
        out["compute"] = [compute]
    return out


def repo_facts(spec: Any) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {"platform": ["repo"]}
    commands = " ".join(
        str(getattr(spec.execution, n, "") or "")
        for n in ("full_command", "screening_command", "setup_command")
    )
    if "colab_run" in commands or "colab" in commands.split():
        out["compute"] = ["colab"]
    return out
