"""The deep tier's flaky-test check (roadmap 8.4), on a throwaway repository."""

from __future__ import annotations

from pathlib import Path

from researchforge.health import deep
from researchforge.health.checks import Check

TESTS = """
from pathlib import Path

COUNTER = Path(__file__).with_name("runs.txt")


def test_steady():
    assert True


def test_alternates():
    n = int(COUNTER.read_text()) if COUNTER.exists() else 0
    COUNTER.write_text(str(n + 1))
    assert n % 2 == 0


def test_broken():
    assert False
"""


def _repo(tmp_path: Path) -> Path:
    (tmp_path / "tests").mkdir(exist_ok=True)
    (tmp_path / "tests" / "test_x.py").write_text(TESTS)
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    return tmp_path


def test_flaky_broken_and_steady_are_told_apart(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    nodes = [
        "tests/test_x.py::test_alternates",
        "tests/test_x.py::test_broken",
        "tests/test_x.py::test_steady",
    ]
    check = deep.check_flaky(root, nodes, reruns=4)
    assert check.status == "failed"
    assert check.findings == [
        "flaky test: tests/test_x.py::test_alternates passed 2 of 4 runs — make it "
        "deterministic or quarantine it"
    ]
    assert "test_broken: passed 0 of 4 runs — always fails (broken, not flaky)" in check.summary
    assert "test_steady: passed 4 of 4 runs — not flaky" in check.summary


def test_nothing_to_rerun_is_skipped_and_failures_come_from_the_fast_tier(
    tmp_path: Path,
) -> None:
    assert deep.check_flaky(_repo(tmp_path), []).status == "skipped"
    fast = Check("tests", "correctness", "failed", "1 failed", ["failing test: tests/a.py::t"])
    assert deep.failing_tests([fast]) == ["tests/a.py::t"]
    missing = deep.check_flaky(_repo(tmp_path), ["tests/test_x.py::nope"], reruns=2)
    assert missing.status == "skipped" and "no such test" in missing.summary


def test_new_major_versions_of_declared_dependencies(tmp_path: Path) -> None:
    from importlib import metadata

    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "x"\ndependencies = ["typer>=0.9", "httpx", "not-installed-pkg"]\n'
    )
    typer_major = int(metadata.version("typer").split(".")[0])
    latest = {"typer": f"{typer_major + 1}.0.0", "httpx": metadata.version("httpx")}
    check = deep.check_new_majors(tmp_path, fetch=latest.get)
    assert check.status == "failed"
    assert len(check.findings) == 1 and check.findings[0].startswith("typer ")
    assert f"(major {typer_major} → {typer_major + 1})" in check.findings[0]

    def offline(pkg: str) -> str:
        raise OSError("no network")

    assert deep.check_new_majors(tmp_path, fetch=offline).status == "skipped"
