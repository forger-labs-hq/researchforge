"""The fresh-holdout check before ``ship`` (roadmap 4.4, repo side).

End to end on the real-git, real-venv fixture project: the contract names a holdout
benchmark, the search never runs it, and ``ship`` runs it once on the baseline and on
the change and reports both beside the search score.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
from pathlib import Path

from typer.testing import CliRunner

from researchforge.cli import app
from researchforge.domain.contract import PermissionsSection
from researchforge.execution.path_guard import check_changed_paths, evaluation_files
from researchforge.shipping.holdout import HoldoutResult

# The fixture's benchmark, scored 0.02 lower: a holdout slice harder than the search's.
HOLDOUT = (
    "python benchmarks/evaluate.py && python -c \"import json; p='artifacts/results.json'; "
    "r=json.load(open(p)); r['primary_metric']['value']=round(r['primary_metric']['value']"
    "-0.02,4); json.dump(r,open(p,'w'))\""
)


def _add_holdout(project_dir: Path) -> None:
    conn = sqlite3.connect(project_dir / ".researchforge" / "researchforge.db")
    try:
        cid, raw = conn.execute(
            "select contract_id, record from contracts order by contract_version desc limit 1"
        ).fetchone()
        record = json.loads(raw)
        record["spec"]["execution"]["holdout_command"] = HOLDOUT
        conn.execute(
            "update contracts set record = ? where contract_id = ?", (json.dumps(record), cid)
        )
        conn.commit()
    finally:
        conn.close()


def test_ship_reports_the_search_score_and_the_holdout(
    cli_runner: CliRunner, validated_project: Path, isolated_project_dir: Path
) -> None:
    _add_holdout(isolated_project_dir)
    executions = sqlite3.connect(isolated_project_dir / ".researchforge" / "researchforge.db")
    try:
        commands = [r[0] for r in executions.execute("select record from experiment_executions")]
    finally:
        executions.close()
    assert commands and not any("-0.02" in c for c in commands)  # the search never ran it

    result = cli_runner.invoke(app, ["ship", "branch", "--yes", "--json"])
    assert result.exit_code == 0, result.output
    ship = json.loads(result.output)
    holdout = ship["holdout"]
    assert holdout["search"] == 0.85 and holdout["search_baseline"] == 0.8
    assert holdout["holdout"] == 0.83 and holdout["holdout_baseline"] == 0.78
    assert holdout["line"] == "search score 0.85 (baseline 0.8), holdout 0.83 (baseline 0.78)"
    message = subprocess.run(
        ["git", "-C", str(validated_project), "log", "-1", "--format=%B", ship["branch"]],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "Holdout:     f1: search score 0.85 (baseline 0.8), holdout 0.83" in message


def test_without_a_holdout_ship_is_unchanged(
    cli_runner: CliRunner, validated_project: Path, isolated_project_dir: Path
) -> None:
    result = cli_runner.invoke(app, ["ship", "branch", "--yes", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["holdout"] is None


def test_a_round_cant_edit_the_holdout_benchmark() -> None:
    class _Exec:
        full_command = "python bench.py"
        screening_command = test_command = guard_command = None
        holdout_command = "python bench_holdout.py --split holdout"

    class _Spec:
        execution = _Exec()

    files = evaluation_files(_Spec())
    assert "bench_holdout.py" in files
    verdict = check_changed_paths(["bench_holdout.py"], PermissionsSection(), files)
    assert not verdict.allowed


def test_the_line_says_what_was_and_wasnt_measured() -> None:
    held = HoldoutResult("f1", 0.85, 0.80, 0.79, 0.80)
    assert held.line() == "search score 0.85 (baseline 0.8), holdout 0.79 (baseline 0.8)"
    assert held.gain_held(maximize=True) is False  # the search's gain didn't hold
    assert HoldoutResult("rmse", 1.0, 1.2, 1.1, 1.3).gain_held(maximize=False) is True
    failed = HoldoutResult("f1", 0.85, 0.80, None, 0.80, "change: failed_execution (exit 1)")
    assert failed.line().endswith("holdout not measured: change: failed_execution (exit 1)")
    assert failed.gain_held(maximize=True) is None
