"""Guarded evals (4.2): the approved way to change validation, on the real demo project.

An idea round can't edit the evaluator. The person unlocks it in the contract and
re-approves; a plan editing it then imports, but runs only against a baseline measured
the new way.
"""

from __future__ import annotations

import contextlib
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from researchforge import demo
from researchforge.storage.db import open_project_db
from researchforge.storage.experiment_repository import list_experiments


def _plan_id(output: str) -> str:
    found = re.findall(r"plan-\d{3}", output)
    assert found, output
    return found[-1]


def _plan(repo: Path, key: str) -> Path:
    evaluator = repo / "benchmarks" / "evaluate.py"
    original = evaluator.read_text()
    evaluator.write_text(original + "\n# validation fix: score the full held-out set\n")
    patch = subprocess.run(
        ["git", "-C", str(repo), "diff", "--", "benchmarks/evaluate.py"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    evaluator.write_text(original)
    staging = repo / ".researchforge" / "experiments" / "patches"
    staging.mkdir(parents=True, exist_ok=True)
    (staging / f"{key}.patch").write_text(patch)
    plan = repo / ".researchforge" / "experiments" / f"{key}.yaml"
    plan.write_text(
        "hypothesis_id: hyp-001\n"
        "approach_summary: Fix the validation the approved way.\n"
        "experiments:\n"
        f"  - key: {key}\n"
        "    title: Score the full held-out set\n"
        '    change_summary: "The approved validation fix."\n'
        f"    patch_file: patches/{key}.patch\n"
    )
    return plan


def test_an_unlocked_evaluator_change_waits_for_a_fresh_baseline(tmp_path: Path) -> None:
    repo = tmp_path / "demo"
    demo.run_demo(repo)
    with contextlib.chdir(repo):
        # Locked (the demo protects benchmarks/): the plan is refused at import.
        with pytest.raises(demo.DemoError, match="rejected by the path guard"):
            demo._cli("experiment", "import", str(_plan(repo, "locked")))

        contract = yaml.safe_load((repo / "researchforge.yaml").read_text())
        contract["permissions"]["protected_paths"] = []
        contract["permissions"]["unlocked_paths"] = ["benchmarks/evaluate.py"]
        (repo / "researchforge.yaml").write_text(yaml.safe_dump(contract, sort_keys=False))
        demo._cli("contract", "approve", "--yes")

        plan = _plan_id(demo._cli("experiment", "import", str(_plan(repo, "unlocked"))))
        demo._cli("experiment", "approve", plan, "--yes")
        with pytest.raises(demo.DemoError, match="re-run the baseline"):
            demo._cli("experiment", "run", plan, "--no-monitor")

        demo._cli("baseline", "run", "--json")
        plan = _plan_id(demo._cli("experiment", "import", str(_plan(repo, "rebaselined"))))
        demo._cli("experiment", "approve", plan, "--yes")
        demo._cli("experiment", "run", plan, "--no-monitor")  # goes through now

        # Recorded as the approved validation fix (2.1), for the PR ship opens.
        with contextlib.closing(open_project_db(repo)) as conn:
            (exp,) = list_experiments(conn, plan)
        assert exp.provenance is not None
        assert exp.provenance.kind == "validation_fix"
        assert exp.provenance.unlocked_files == ["benchmarks/evaluate.py"]
