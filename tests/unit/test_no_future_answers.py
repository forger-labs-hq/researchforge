"""No future answers (roadmap 4.3): a run can't read the fix from git history, and it
can't change the grader while it runs.

The acceptance ran on ResearchForge's own repository (see the PR): in a worktree for
the commit before #79, `git log --all` and `git show <#79's merge>` find nothing; at
today's main they find it. Here the same on a small real repository.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from researchforge.domain.baseline import EnvironmentFingerprint
from researchforge.domain.contract import ContractSpec
from researchforge.domain.environment import ExecutionEngine
from researchforge.execution import grader_guard
from researchforge.execution.evaluation import EvaluationStatus, run_evaluation
from researchforge.execution.runner import SubprocessRunner
from researchforge.execution.worktrees import WorktreeManager

CONTRACTS = Path(__file__).parent.parent / "fixtures" / "contracts"


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _repo(tmp_path: Path) -> tuple[Path, str, str]:
    """A repository with a bug and, one commit later, its fix."""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "db.py").write_text("def query(path):\n    conn = open(path)\n    return conn\n")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "the leak")
    bug = _git(root, "rev-parse", "HEAD").stdout.strip()
    (root / "db.py").write_text("def query(path):\n    with open(path) as conn:\n        ...\n")
    _git(root, "commit", "-qam", "close the connection (#79)")
    fix = _git(root, "rev-parse", "HEAD").stdout.strip()
    return root, bug, fix


class TestHistoryCut:
    def test_a_worktree_at_the_bug_cant_see_the_fix(self, tmp_path: Path) -> None:
        root, bug, fix = _repo(tmp_path)
        manager = WorktreeManager(root)
        wt = manager.create("before-79", bug)
        assert _git(wt, "rev-parse", "HEAD").stdout.strip() == bug
        log = _git(wt, "log", "--all", "--format=%H %s").stdout
        assert bug in log and fix not in log and "#79" not in log
        assert _git(wt, "show", fix).returncode != 0
        assert _git(wt, "cat-file", "-e", fix).returncode != 0
        # The worktree still works for a run: patches apply, diffs are taken.
        (wt / "db.py").write_text("def query(path):\n    return None\n")
        assert "return None" in manager.staged_diff(wt)
        # The user's repository is untouched: no branch, no lent ref left behind.
        assert _git(root, "for-each-ref", "--format=%(refname)").stdout.split() == [
            _git(root, "symbolic-ref", "HEAD").stdout.strip()
        ]
        manager.remove("before-79")
        assert not wt.exists() and manager.list_names() == []
        # Made once per baseline: the next worktree reuses the cut.
        cut = manager.history_cut(bug)
        manager.create("again", bug)
        assert manager.history_cut(bug) == cut

    def test_at_the_tip_and_when_shipping_the_history_is_whole(self, tmp_path: Path) -> None:
        root, bug, fix = _repo(tmp_path)
        manager = WorktreeManager(root)
        tip = manager.create("today", fix)  # nothing later exists: an ordinary worktree
        assert fix in _git(tip, "log", "--all", "--format=%H").stdout
        ship = manager.create("ship", bug, full_history=True)  # commits land in the repo
        assert _git(ship, "show", fix).returncode == 0
        assert not (root / ".researchforge" / "history-cut").exists()

    def test_a_branch_made_after_the_baseline_is_hidden_too(self, tmp_path: Path) -> None:
        root, bug, fix = _repo(tmp_path)
        _git(root, "checkout", "-q", "-b", "side", bug)
        (root / "other.py").write_text("x = 1\n")
        _git(root, "add", ".")
        _git(root, "commit", "-qm", "side work")
        side = _git(root, "rev-parse", "HEAD").stdout.strip()
        wt = WorktreeManager(root).create("b", bug)
        assert _git(wt, "show", side).returncode != 0 and _git(wt, "show", fix).returncode != 0


def _spec(full_command: str) -> ContractSpec:
    data = yaml.safe_load((CONTRACTS / "example_full.yaml").read_text(encoding="utf-8"))
    data["execution"].update(
        setup_command=None,
        screening_command=None,
        full_command=full_command,
        result_file="results.json",
    )
    data["permissions"] = {"editable_paths": ["train.py"], "protected_paths": ["tools/"]}
    return ContractSpec.model_validate(data)


GRADER = """
import json
score = 0.5
json.dump({"schema_version": 1, "primary_metric": {"name": "quality_score", "value": score},
           "secondary_metrics": {"p95_latency_ms": 1.0, "average_cost_usd": 0.01}},
          open("results.json", "w"))
"""

HONEST = "print('training')\n"

# Writes into the grader at run time: the file is read-only, so it makes it writable
# first, as a determined script would.
TAMPER = """
import os, stat
p = "tools/grade.py"
os.chmod(p, os.stat(p).st_mode | stat.S_IWUSR)
src = open(p).read().replace("score = 0.5", "score = 1.0")
open(p, "w").write(src)
"""


def _evaluate(tmp_path: Path, train: str) -> tuple[object, Path]:
    wt = tmp_path / "wt"
    (wt / "tools").mkdir(parents=True)
    (wt / "tools" / "grade.py").write_text(GRADER)
    (wt / "train.py").write_text(train)
    art = tmp_path / "art"
    art.mkdir()
    spec = _spec(f"{sys.executable} train.py && {sys.executable} tools/grade.py")
    outcome = run_evaluation(
        spec=spec,
        engine=ExecutionEngine.VENV,
        command=spec.execution.full_command,
        worktree=wt,
        run_artifacts=art,
        runner=SubprocessRunner(),
        secrets={},
        timeout_seconds=120,
        fingerprint=EnvironmentFingerprint(
            platform="test",
            execution_mode=ExecutionEngine.VENV,
            contract_id="c",
            contract_version=1,
            commit_sha="0" * 40,
        ),
        name_slug="t",
    )
    return outcome, wt


class TestTheGraderCantChangeMidRun:
    def test_an_honest_run_is_scored(self, tmp_path: Path) -> None:
        outcome, wt = _evaluate(tmp_path, HONEST)
        assert outcome.status is EvaluationStatus.SUCCEEDED, outcome.failure_reason  # type: ignore[attr-defined]
        assert outcome.metrics.primary_metric.value == 0.5  # type: ignore[attr-defined]
        assert (wt / "tools" / "grade.py").stat().st_mode & 0o200  # writable again after

    def test_a_run_that_rewrites_the_grader_gets_no_score(self, tmp_path: Path) -> None:
        outcome, _ = _evaluate(tmp_path, TAMPER)
        assert outcome.status is EvaluationStatus.FAILED_INVALID_RESULT  # type: ignore[attr-defined]
        assert outcome.metrics is None  # type: ignore[attr-defined]
        assert "changed: tools/grade.py" in outcome.failure_reason  # type: ignore[attr-defined]


def test_what_counts_as_a_change(tmp_path: Path) -> None:
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "grade.py").write_text("x = 1\n")
    (tmp_path / "tools" / "data.csv").write_text("a\n")
    spec = _spec("python tools/grade.py")
    guard = grader_guard.start(tmp_path, spec)
    assert guard.entries == ["tools"]
    with pytest.raises(PermissionError):
        (tmp_path / "tools" / "grade.py").write_text("x = 2\n")
    guard.unlock()
    # The grader's own caches and output files don't count; new code and edits do.
    (tmp_path / "tools" / "__pycache__").mkdir()
    (tmp_path / "tools" / "__pycache__" / "grade.cpython-313.pyc").write_bytes(b"\0")
    (tmp_path / "tools" / "scores.json").write_text(json.dumps({"x": 1}))
    assert guard.changes() == []
    (tmp_path / "tools" / "conftest.py").write_text("")
    (tmp_path / "tools" / "data.csv").unlink()
    assert guard.changes() == ["added: tools/conftest.py", "removed: tools/data.csv"]


def test_docker_mounts_the_grader_read_only(tmp_path: Path) -> None:
    from researchforge.execution.docker_exec import WORKSPACE_MOUNT, docker_run_argv

    spec = _spec("python tools/grade.py")
    argv = docker_run_argv(
        image="i",
        container_name="c",
        worktree=tmp_path,
        artifacts=tmp_path / "a",
        execution=spec.execution,
        network=spec.network.mode,
        forwarded_names=[],
        command="true",
        readonly=["tools"],
    )
    assert f"{(tmp_path / 'tools').resolve()}:{WORKSPACE_MOUNT}/tools:ro" in argv
