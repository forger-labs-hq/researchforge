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


LEAKY_FILE = """
def test_opens_a_file_and_never_closes_it(tmp_path):
    f = open(tmp_path / "x.txt", "w")
    f.write("x")
    del f  # dropped, not closed

def test_fine():
    assert 1 + 1 == 2
"""


def test_an_unclosed_file_is_a_finding_even_when_tests_pass(tmp_path: Path) -> None:
    root = _repo(tmp_path, LEAKY_FILE)
    c = checks.check_tests(root, seconds=120)
    assert c.status == "failed" and "2 passed" in c.summary
    assert any("unclosed file" in f for f in c.findings)


@pytest.mark.skipif(
    sys.version_info < (3, 13), reason="sqlite3 warns about unclosed connections from 3.13"
)
def test_an_unclosed_sqlite_connection_is_a_finding(tmp_path: Path) -> None:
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


def test_the_hook_keeps_an_existing_hook_and_uninstalls_cleanly(tmp_path: Path) -> None:
    from researchforge.health import hooks

    root = _repo(tmp_path)
    hook = hooks.hooks_dir(root) / "post-merge"
    hook.write_text("#!/bin/sh\necho theirs\n")
    hooks.install(root)
    hooks.install(root)  # twice: still one block
    text = hook.read_text()
    assert "echo theirs" in text and text.count(hooks.BEGIN) == 1
    assert "researchforge health" in text and "--hook" in text and "&" in text  # detached
    assert hook.stat().st_mode & 0o111
    assert hooks.installed(root)
    assert hooks.uninstall(root) and hook.read_text().strip() == "#!/bin/sh\necho theirs"
    assert not hooks.uninstall(root)


def test_below_the_threshold_one_ranked_proposal_and_one_notification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from researchforge.health import hooks

    root = _repo(tmp_path)
    (root / ".researchforge").mkdir()
    (root / ".researchforge" / "health.yaml").write_text("threshold: 99\n")
    sent: list[str] = []
    monkeypatch.setattr(hooks, "_notify", sent.append)
    report = checks.Report(
        str(root),
        "tree-a",
        [
            checks.Check("ruff", "hygiene", "failed", "1 error", ["x.py:1:1: F401 unused"]),
            checks.Check(
                "tests",
                "correctness",
                "failed",
                "2 passed",
                ["12 ResourceWarning(s): unclosed database — close every SQLite connection"],
            ),
            checks.Check("eval integrity", "eval integrity", "passed", "clean"),
        ],
        "2026-12-27T03:00:00",
    )
    assert "proposal written (2 tasks)" in hooks.below_threshold(root, report)
    proposal = (checks.cache_dir(root) / hooks.PROPOSAL).read_text()
    assert proposal.index("unclosed database") < proposal.index("F401")  # the leak first
    assert len(sent) == 1 and "top task: 12 ResourceWarning(s): unclosed database" in sent[0]
    assert hooks.below_threshold(root, report) == ""  # the same tree: not again
    assert len(sent) == 1
