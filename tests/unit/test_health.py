"""``researchforge health`` fast tier (roadmap 8.1), on a tiny real repository.

The acceptance ran on ResearchForge's own repo across #79 (see the PR): before it, the
tests' ResourceWarnings include unclosed SQLite connections; on #79 that finding is gone.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from researchforge.health import checks

LEAKY_TEST = """
import sqlite3

def test_opens_a_database_and_never_closes_it(tmp_path):
    conn = sqlite3.connect(tmp_path / "x.db")
    conn.execute("create table t (x)")
    del conn  # the connection is dropped, not closed

def test_fine():
    assert 1 + 1 == 2
"""


def _repo(tmp_path: Path, test_body: str = LEAKY_TEST, ruff: bool = True) -> Path:
    root = tmp_path / "repo"
    (root / "tests").mkdir(parents=True)
    (root / "tests" / "test_x.py").write_text(test_body)
    py = '[project]\nname = "x"\nversion = "0.1"\ndependencies = []\n'
    if ruff:
        py += "\n[tool.ruff]\nline-length = 100\n"
    (root / "pyproject.toml").write_text(py)
    for cmd in (["init", "-q"], ["add", "."], ["commit", "-qm", "x"]):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *cmd], cwd=root, check=True
        )
    return root


def test_an_unclosed_sqlite_connection_is_a_finding_even_when_tests_pass(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    c = checks.check_tests(root, seconds=120)
    assert c.status == "failed" and "2 passed" in c.summary
    assert any("unclosed database" in f and "SQLite connection" in f for f in c.findings)


def test_clean_tests_pass(tmp_path: Path) -> None:
    root = _repo(tmp_path, "def test_fine():\n    assert True\n")
    assert checks.check_tests(root, seconds=120).status == "passed"


def test_only_configured_tools_run(tmp_path: Path) -> None:
    assert [n for n, _ in checks.configured_tools(_repo(tmp_path))] == ["ruff"]
    assert checks.configured_tools(_repo(tmp_path / "b", ruff=False)) == []


def test_the_score_and_the_tree_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _repo(tmp_path)
    calls: list[str] = []
    real = checks.check_tests

    def counted(r: Path, seconds: int = 900) -> checks.Check:
        calls.append("tests")
        return real(r, seconds)

    monkeypatch.setattr(checks, "check_tests", counted)
    monkeypatch.setattr(
        checks,
        "check_vulnerable",
        lambda r: checks.Check("vulnerable deps", "hygiene", "skipped", "offline"),
    )
    first = checks.run(root)
    assert first.score is not None and 0 <= first.score < 100  # the leak fails one check
    checks.run(root)
    assert calls == ["tests"]  # same tree: reused
    (root / "tests" / "test_x.py").write_text("def test_fine():\n    assert True\n")
    checks.run(root)
    assert calls == ["tests", "tests"]  # a change runs them again
    assert checks.previous(root)["score"] == first.score


def test_the_command(tmp_path: Path) -> None:
    root = _repo(tmp_path, "def test_fine():\n    assert True\n", ruff=False)
    out = subprocess.run(
        [sys.executable, "-m", "researchforge", "health", str(root), "--json"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert out.returncode == 0, out.stderr
    assert '"name": "tests"' in out.stdout and '"status": "passed"' in out.stdout
