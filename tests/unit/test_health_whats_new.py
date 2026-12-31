"""The deep tier's "what's new": deprecations the tests hit, new papers (roadmap 8.4).
No network: the paper search is stubbed."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

from researchforge.health import checks, deep

PYTEST_OUT = """
=============================== warnings summary ===============================
tests/test_a.py::test_one
tests/test_a.py::test_two
  {root}/src/pkg/model.py:12: DeprecationWarning: np.trapz is deprecated; use np.trapezoid
    return np.trapz(y)

tests/test_a.py::test_one
  /opt/venv/lib/python3.12/site-packages/dateutil/tz/tz.py:37: DeprecationWarning: \
datetime.datetime.utcfromtimestamp() is deprecated
    EPOCH = datetime.datetime.utcfromtimestamp(0)

tests/test_b.py::test_three
  {root}/src/pkg/model.py:12: DeprecationWarning: np.trapz is deprecated; use np.trapezoid
  {root}/src/pkg/io.py:4: FutureWarning: the default of observed=False is deprecated
"""


def test_the_repos_own_calls_are_told_from_a_dependencys(tmp_path: Path) -> None:
    own, deps = deep.deprecations(tmp_path, PYTEST_OUT.format(root=tmp_path))
    assert own == [
        "DeprecationWarning at src/pkg/model.py:12 (2×): np.trapz is deprecated; use np.trapezoid",
        "FutureWarning at src/pkg/io.py:4 (1×): the default of observed=False is deprecated",
    ]
    assert len(deps) == 1 and "utcfromtimestamp" in deps[0] and "site-packages" in deps[0]


def _repo(tmp_path: Path, calls_old: bool) -> Path:
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "r"\n[tool.pytest.ini_options]\n')
    (root / "src" / "mylib.py").write_text(
        "import warnings\n\n\ndef old():\n"
        '    warnings.warn("old() is deprecated; use new()", DeprecationWarning, stacklevel=2)\n'
        "    return 1\n\n\ndef new():\n    return 1\n"
    )
    call = "old" if calls_old else "new"
    (root / "tests" / "test_a.py").write_text(
        f"import mylib\n\n\ndef test_it():\n    assert mylib.{call}() == 1\n"
    )
    return root


def test_a_deprecated_call_in_the_repo_is_a_task(tmp_path: Path) -> None:
    got = deep.check_deprecations(_repo(tmp_path, calls_old=True), seconds=120)
    assert got.status == "failed", got
    assert got.summary == "1 deprecated call(s) in this repo's code"
    assert got.findings == [
        "DeprecationWarning at tests/test_a.py:5 (1×): old() is deprecated; use new()"
    ]


def test_no_deprecation_passes(tmp_path: Path) -> None:
    got = deep.check_deprecations(_repo(tmp_path / "b", calls_old=False), seconds=120)
    assert got.status == "passed" and got.summary == "the tests hit no deprecation warning"


def _paper(title: str, day: int, abstract: str = "fast graph layouts") -> SimpleNamespace:
    return SimpleNamespace(
        title=title,
        abstract=abstract,
        published_at=datetime(2026, 12, day),
        source_url=f"https://arxiv.org/abs/2612.{day:05d}",
    )


def test_new_papers_are_listed_to_read_and_never_scored(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "pyproject.toml").write_text(
        '[project]\nname = "r"\ndescription = "Fast graph layouts for network drawing"\n'
    )
    asked: list[tuple[str, date]] = []

    def search(query: str, since: date) -> list[SimpleNamespace]:
        asked.append((query, since))
        return [
            _paper("A faster force-directed layout", 20),
            _paper("Edge bundling", 28),
            _paper("Finite groups", 29, abstract="fast proofs about graph groups"),  # loose match
        ]

    got = deep.check_new_papers(root, search=search, today=date(2026, 12, 31))
    assert asked == [("abs:fast AND abs:graph AND abs:layouts", date(2026, 12, 1))]
    assert got.status == "skipped"  # information: never in the score, never a task
    assert "2 new paper(s) since 01 Dec on 'fast graph layouts'" in got.summary
    assert "from the package description" in got.summary and "not scored" in got.summary
    assert got.findings[0].startswith("A faster force-directed layout (20 Dec 2026): https://")
    # The next look starts from this one.
    deep.check_new_papers(root, search=search, today=date(2027, 1, 7))
    assert asked[1][1] == date(2026, 12, 31)
    report = checks.Report(str(root), "t", [got], "now")
    assert report.score is None


def test_no_topic_no_search(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "r"\n')
    got = deep.check_new_papers(tmp_path, search=lambda q, s: [])
    assert got.status == "skipped" and "set papers: in .researchforge/health.yaml" in got.summary


def test_the_persons_own_topic_comes_first(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "r"\ndescription = "A CLI"\n')
    (tmp_path / ".researchforge").mkdir()
    (tmp_path / ".researchforge" / "health.yaml").write_text("papers: LLM research agents\n")
    asked: list[str] = []
    got = deep.check_new_papers(tmp_path, search=lambda q, s: asked.append(q) or [])
    assert asked == ["abs:llm AND abs:research AND abs:agents"]
    assert "from health.yaml" in got.summary


def test_arxiv_being_down_is_not_a_failure(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "r"\ndescription = "Graph tools"\n')

    def down(query: str, since: date) -> list[SimpleNamespace]:
        raise OSError("offline")

    got = deep.check_new_papers(tmp_path, search=down)
    assert got.status == "skipped" and "arXiv unreachable" in got.summary
    assert not (checks.cache_dir(tmp_path) / deep.PAPERS_FILE).exists()  # retried next time
    json.dumps(got.findings)
