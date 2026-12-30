"""The deep tier's performance check (roadmap 8.4): HEAD against the stored baseline."""

from __future__ import annotations

import subprocess
from contextlib import closing
from pathlib import Path

from typer.testing import CliRunner

from researchforge.cli import app
from researchforge.health import deep

MODEL = "BONUS = 0.0\n"
BENCH = """import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from src.model import BONUS
pathlib.Path("artifacts").mkdir(exist_ok=True)
# The same noise every time: each block of three runs measures +0.001, -0.001 and 0.
counter = pathlib.Path(COUNTER)
n = int(counter.read_text()) if counter.exists() else 0
counter.write_text(str(n + 1))
value = 0.80 + BONUS + [0.001, -0.001, 0.0][n % 3]
pathlib.Path("artifacts/results.json").write_text(json.dumps(
    {"schema_version": 1, "primary_metric": {"name": "acc", "value": value}}))
"""
CONTRACT = """version: 1
project:
  name: perf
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


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True)


def _commit(repo: Path, bonus: str) -> None:
    (repo / "src" / "model.py").write_text(f"BONUS = {bonus}\n")
    _git(repo, "commit", "-qam", f"bonus {bonus}")


def test_a_regression_beyond_the_noise_is_flagged_and_nothing_is_stored(
    cli_runner: CliRunner, isolated_project_dir: Path
) -> None:
    from researchforge.storage.db import open_project_db

    repo = isolated_project_dir / "perf"
    (repo / "src").mkdir(parents=True)
    (repo / "benchmarks").mkdir()
    (repo / "src" / "__init__.py").write_text("")
    (repo / "src" / "model.py").write_text(MODEL)
    counter = isolated_project_dir / "runs.txt"  # outside every worktree
    (repo / "benchmarks" / "bench.py").write_text(f"COUNTER = {str(counter)!r}\n" + BENCH)
    (repo / "researchforge.yaml").write_text(CONTRACT)
    (repo / "requirements.txt").write_text("# standard library only\n")
    (repo / ".gitignore").write_text(".researchforge/\nartifacts/\n__pycache__/\n")
    for args in (
        ("init", "-qb", "main"),
        ("config", "user.email", "t@example.com"),
        ("config", "user.name", "T"),
        ("add", "."),
        ("commit", "-qm", "baseline"),
    ):
        _git(repo, *args)
    for args in (
        ["project", "create", "--mode", "improve_repository", "--objective", "Raise acc"],
        ["repo", "scan", str(repo)],
        ["contract", "approve", "--yes"],
        ["baseline", "run", "--n-runs", "3", "--json"],
    ):
        result = cli_runner.invoke(app, args)
        assert result.exit_code == 0, result.output

    def baselines() -> int:
        with closing(open_project_db(isolated_project_dir)) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM baseline_runs").fetchone()[0])

    stored = baselines()
    _git(repo, "checkout", "-q", "--detach", "HEAD")  # main, the baseline ref, stays put
    _commit(repo, "-0.05")  # HEAD scores 0.05 lower: a regression
    regressed = deep.check_performance(isolated_project_dir)
    assert regressed.status == "failed", regressed.summary
    assert regressed.findings[0].startswith("performance regression: acc ")
    assert "beyond two standard errors" in regressed.findings[0]

    _commit(repo, "-0.0001")  # a change far inside the noise
    same = deep.check_performance(isolated_project_dir)
    assert same.status == "passed" and "within noise" in same.summary
    assert baselines() == stored  # measurements never become baselines
