"""Why does it work? Ablating a winner part by part, through the real CLI (roadmap 2.4)."""

from __future__ import annotations

import json
import subprocess
from contextlib import closing
from pathlib import Path

import pytest
from typer.testing import CliRunner

from researchforge.cli import app
from researchforge.experiments.ablation import parts, without

MODEL = '''"""The model."""
BONUS_A = 0.0
'''
EXTRA = '''"""A helper."""
BONUS_B = 0.0
'''
BENCH = '''"""The benchmark (protected)."""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from src.model import BONUS_A
from src.extra import BONUS_B
pathlib.Path("artifacts").mkdir(exist_ok=True)
# Run-to-run noise, the same every time this test runs: the three baseline repeats
# measure +0.001, -0.001 and 0 (a spread to judge against), later runs measure exactly.
counter = pathlib.Path(COUNTER)
n = int(counter.read_text()) if counter.exists() else 0
counter.write_text(str(n + 1))
value = 0.80 + BONUS_A + BONUS_B + ([0.001, -0.001, 0.0][n] if n < 3 else 0.0)
pathlib.Path("artifacts/results.json").write_text(json.dumps(
    {"schema_version": 1, "primary_metric": {"name": "acc", "value": value}}))
'''
CONTRACT = """version: 1
project:
  name: abl
  mode: improve_repository
objective:
  description: "Raise acc"
  primary_metric:
    name: acc
    direction: maximize
repository:
  baseline_ref: main
execution:
  mode: venv
  trusted_repository: true
  setup_command: null
  screening_command: null
  full_command: "python benchmarks/bench.py"
  result_file: artifacts/results.json
  timeout_minutes: 5
  max_experiments: 6
permissions:
  editable_paths:
    - src/
  protected_paths:
    - benchmarks/
network:
  mode: none
secrets:
  forward_environment_variables: []
validation:
  repeat_finalists: 1
  require_existing_tests: false
shipping:
  allow_branch_creation: false
  allow_draft_pr: false
"""


def _patch(model: str, extra: str) -> str:
    from researchforge.ai.file_diff import synthesize_patch

    return synthesize_patch(
        {"src/model.py": MODEL, "src/extra.py": EXTRA},
        {"src/model.py": model, "src/extra.py": extra},
    )


WINNER = _patch(MODEL.replace("0.0", "0.05"), EXTRA.replace("0.0", "0.0001"))


def test_a_patch_splits_by_file_then_by_hunk() -> None:
    found, cut = parts(WINNER)
    assert cut == "file" and [p.label for p in found] == ["src/extra.py", "src/model.py"]
    rest = without(WINNER, 0, cut)
    assert "src/model.py" in rest and "src/extra.py" not in rest
    one_file = _patch("x = 1\n" + MODEL.replace("0.0", "0.05") + "y = 2\n" * 30 + "z = 3\n", EXTRA)
    found, cut = parts(one_file)
    assert cut in ("hunk", "")  # one file: hunks, when it has several


@pytest.fixture
def project(cli_runner: CliRunner, isolated_project_dir: Path) -> Path:
    repo = isolated_project_dir / "abl"
    (repo / "src").mkdir(parents=True)
    (repo / "benchmarks").mkdir()
    (repo / "src" / "__init__.py").write_text("")
    (repo / "src" / "model.py").write_text(MODEL)
    (repo / "src" / "extra.py").write_text(EXTRA)
    counter = isolated_project_dir / "runs.txt"  # outside every worktree
    (repo / "benchmarks" / "bench.py").write_text(f"COUNTER = {str(counter)!r}\n" + BENCH)
    (repo / "researchforge.yaml").write_text(CONTRACT)
    (repo / "requirements.txt").write_text("# standard library only\n")
    (repo / ".gitignore").write_text(".researchforge/\nartifacts/\n__pycache__/\n")
    for args in (
        ["init", "-qb", "main"],
        ["config", "user.email", "t@example.com"],
        ["config", "user.name", "T"],
        ["add", "."],
        ["commit", "-qm", "baseline"],
    ):
        subprocess.run(["git", "-C", str(repo), *args], check=True)
    for args in (
        ["project", "create", "--mode", "improve_repository", "--objective", "Raise acc"],
        ["repo", "scan", str(repo)],
        ["contract", "approve", "--yes"],
        ["baseline", "run", "--n-runs", "3", "--json"],
    ):
        result = cli_runner.invoke(app, args)
        assert result.exit_code == 0, result.output
    return repo


def _hypothesis() -> None:
    from researchforge.domain.hypothesis import Hypothesis, Level, NoveltyConfidence
    from researchforge.storage.db import open_project_db
    from researchforge.storage.hypothesis_repository import replace_hypotheses
    from researchforge.storage.project_repository import get_project

    with closing(open_project_db()) as conn:
        project = get_project(conn)
        assert project is not None
        replace_hypotheses(
            conn,
            project.id,
            [
                Hypothesis(
                    hypothesis_id="hyp-001",
                    title="Bonuses help",
                    claim="Adding bonuses raises acc.",
                    rationale="They are added to the score.",
                    feasibility=Level.HIGH,
                    estimated_effort=Level.LOW,
                    novelty_confidence=NoveltyConfidence.UNKNOWN,
                    proposed_experiment="Change BONUS_A and BONUS_B.",
                )
            ],
        )


def test_ablation_finds_the_part_that_carries_the_score(
    cli_runner: CliRunner, project: Path, isolated_project_dir: Path
) -> None:
    _hypothesis()
    staging = isolated_project_dir / ".researchforge" / "experiments"
    (staging / "patches").mkdir(parents=True, exist_ok=True)
    (staging / "patches" / "win.patch").write_text(WINNER)
    (staging / "plan.yaml").write_text(
        "hypothesis_id: hyp-001\napproach_summary: Bonuses.\nexperiments:\n"
        "  - key: win\n    title: Both bonuses\n    change_summary: Both.\n"
        "    patch_file: patches/win.patch\n"
    )
    for args in (
        ["experiment", "import", str(staging / "plan.yaml")],
        ["experiment", "approve", "plan-001", "--yes"],
        ["experiment", "run", "plan-001"],
        ["experiment", "ablate", "exp-001"],
        ["experiment", "approve", "plan-002", "--yes"],
        ["experiment", "run", "plan-002"],
    ):
        result = cli_runner.invoke(app, args)
        assert result.exit_code == 0, (args, result.output)
        if args[1] == "ablate":
            assert "1. src/extra.py" in result.output and "2. src/model.py" in result.output

    result = cli_runner.invoke(app, ["experiment", "ablation", "plan-002", "--json"])
    assert result.exit_code == 0, result.output
    out = json.loads(result.stdout)
    verdicts = {r["part"]: r["verdict"] for r in out["parts_measured"]}
    assert verdicts == {"src/model.py": "carries the score", "src/extra.py": "within noise"}
    assert out["principle"].startswith("In exp-001, the score comes from src/model.py")
    saved = isolated_project_dir / ".researchforge" / "ablations" / "plan-002.json"
    assert json.loads(saved.read_text())["principle"] == out["principle"]
