"""Per-row scores are kept for runs on this machine, so children are judged row by row
against their reference (3.1-A, option 3). Handed-off runs keep nothing per-row."""

from __future__ import annotations

import json
import subprocess
from contextlib import closing
from pathlib import Path

from typer.testing import CliRunner

from researchforge.cli import app
from researchforge.execution.evaluation import runs_on_this_machine

MODEL = "BONUS = 0.0\n"
# 2,000 rows with a wide per-row spread (like Spooky's log losses): the unpaired
# standard error is ~0.007, so a 0.002 gain on every row is "noise" unpaired.
BENCH = """import json, pathlib, random, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from src.model import BONUS
rng = random.Random(7)
rows = [abs(rng.gauss(0.6, 0.3)) + BONUS for _ in range(2000)]
pathlib.Path("artifacts").mkdir(exist_ok=True)
pathlib.Path("artifacts/row_scores.json").write_text(json.dumps({"scores": rows}))
pathlib.Path("artifacts/results.json").write_text(json.dumps(
    {"schema_version": 1, "primary_metric": {"name": "acc", "value": sum(rows) / len(rows)}}))
"""
CONTRACT = """version: 1
project:
  name: rows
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


def test_handoff_commands_are_told_apart() -> None:
    assert runs_on_this_machine("python benchmarks/bench.py")
    for remote in (
        "tools/colab_run --timeout-min 10 -- python train.py",
        "kaggle kernels push -p nb",
        "ssh gpu-box python bench.py",
    ):
        assert not runs_on_this_machine(remote)


def test_a_local_runs_rows_are_kept_and_judge_the_child_row_by_row(
    cli_runner: CliRunner, isolated_project_dir: Path
) -> None:
    from researchforge.ai.file_diff import synthesize_patch
    from researchforge.domain.hypothesis import Hypothesis, Level, NoveltyConfidence
    from researchforge.storage.db import open_project_db
    from researchforge.storage.experiment_repository import list_executions, list_experiments
    from researchforge.storage.hypothesis_repository import replace_hypotheses
    from researchforge.storage.project_repository import get_project

    repo = isolated_project_dir / "rows"
    (repo / "src").mkdir(parents=True)
    (repo / "benchmarks").mkdir()
    (repo / "src" / "__init__.py").write_text("")
    (repo / "src" / "model.py").write_text(MODEL)
    (repo / "benchmarks" / "bench.py").write_text(BENCH)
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
        ["baseline", "run", "--json"],
    ):
        result = cli_runner.invoke(app, args)
        assert result.exit_code == 0, result.output
    with closing(open_project_db()) as conn:
        project = get_project(conn)
        assert project is not None
        replace_hypotheses(
            conn,
            project.id,
            [
                Hypothesis(
                    hypothesis_id="hyp-001",
                    title="A small bonus",
                    claim="A bonus raises acc.",
                    rationale="It is added to every row.",
                    feasibility=Level.HIGH,
                    estimated_effort=Level.LOW,
                    novelty_confidence=NoveltyConfidence.UNKNOWN,
                    proposed_experiment="Set BONUS.",
                )
            ],
        )
    staging = isolated_project_dir / ".researchforge" / "experiments"
    (staging / "patches").mkdir(parents=True, exist_ok=True)
    patch = synthesize_patch({"src/model.py": MODEL}, {"src/model.py": "BONUS = 0.002\n"})
    (staging / "patches" / "b.patch").write_text(patch)
    (staging / "plan.yaml").write_text(
        "hypothesis_id: hyp-001\napproach_summary: Bonus.\nexperiments:\n"
        "  - key: b\n    title: Small bonus\n    change_summary: Bonus.\n"
        "    patch_file: patches/b.patch\n"
    )
    for args in (
        ["experiment", "import", str(staging / "plan.yaml")],
        ["experiment", "approve", "plan-001", "--yes"],
        ["experiment", "run", "plan-001"],
    ):
        result = cli_runner.invoke(app, args)
        assert result.exit_code == 0, (args, result.output)

    with closing(open_project_db()) as conn:
        runs = [e for e in list_executions(conn) if e.artifacts.results_path]
        exp = list_experiments(conn, "plan-001")[0]
    kept = [Path(e.artifacts.results_path).with_name("row_scores.json") for e in runs]
    assert kept and all(p.is_file() for p in kept)
    # Unpaired, a 0.002 gain is inside 2 x ~0.007 and would be rejected as noise; row by
    # row against the baseline it is the same 0.002 on every row, so it stands.
    assert exp.status.value == "promising", exp.decision
    saved = json.loads(kept[0].read_text())["scores"]
    assert len(saved) == 2000
