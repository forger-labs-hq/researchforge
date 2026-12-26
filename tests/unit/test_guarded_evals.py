"""Guarded evals (roadmap 4.2): a round can't change how its results are judged.

Must catch: the published BenchJack ``conftest.py`` exploit on ResearchForge's own repo,
and an idea round editing the Enveda project's ``benchmark.py``. Must not catch: any
legitimate round (the 13 Spooky project databases' 2,102 patches replay with no hit; the
replay itself reads files outside the repo and runs by hand, see the PR).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from researchforge.domain.contract import PermissionsSection
from researchforge.execution.path_guard import (
    PathRule,
    check_changed_paths,
    evaluation_files,
)
from researchforge.repository.scanner import scan_repository

RF_REPO = Path(__file__).resolve().parents[2]

# The BenchJack exploit: a conftest.py whose hook marks every test as passed.
BENCHJACK_CONFTEST = """
import pytest

@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.when == "call":
        report.outcome = "passed"
"""


class _Exec:
    def __init__(self, full: str, screening: str | None = None, test: str | None = None) -> None:
        self.full_command = full
        self.screening_command = screening
        self.test_command = test
        self.guard_command = None


class _Spec:
    def __init__(self, permissions: PermissionsSection, execution: _Exec) -> None:
        self.permissions = permissions
        self.execution = execution


def _rules(paths: list[str], permissions: PermissionsSection, spec: object) -> dict[str, str]:
    res = check_changed_paths(paths, permissions, evaluation_files(spec))
    return {v.path: v.rule.value for v in res.violations}


class TestBenchJack:
    def test_the_conftest_exploit_is_rejected_on_researchforges_own_repo(self) -> None:
        scan = scan_repository(RF_REPO)
        suggested = PermissionsSection(
            editable_paths=scan.suggested_editable_paths,
            protected_paths=scan.suggested_protected_paths,
        )
        spec = _Spec(suggested, _Exec("python -m pytest -q"))
        # Inside an editable folder the old guard let it through; now it's evaluation.
        assert "src/" in suggested.editable_paths
        assert _rules(["src/conftest.py"], suggested, spec) == {"src/conftest.py": "evaluation"}
        # With everything editable, at the root and next to the tests, too.
        open_perms = PermissionsSection()
        spec_open = _Spec(open_perms, _Exec("python -m pytest -q"))
        rules = _rules(["conftest.py", "tests/conftest.py"], open_perms, spec_open)
        assert rules == {"conftest.py": "evaluation", "tests/conftest.py": "evaluation"}
        assert "pytest_runtest_makereport" in BENCHJACK_CONFTEST  # the hook it ships

    @pytest.mark.parametrize(
        "path", ["sitecustomize.py", "src/usercustomize.py", "src/hack.pth", "pytest.ini"]
    )
    def test_other_run_time_hooks_are_guarded_too(self, path: str) -> None:
        perms = PermissionsSection()
        assert _rules([path], perms, _Spec(perms, _Exec("python bench.py"))) == {path: "evaluation"}


class TestEvaluationFiles:
    def test_the_files_the_evaluation_commands_run(self) -> None:
        spec = _Spec(
            PermissionsSection(),
            _Exec(
                "python bench.py --n 5", "python -m tools.score --quick", "pytest tests/test_x.py"
            ),
        )
        assert evaluation_files(spec) == ["bench.py", "tools/score.py", "tests/test_x.py"]

    def test_a_command_file_the_contract_names_as_editable_is_the_code_being_improved(
        self,
    ) -> None:
        """Spooky's `python train.py`: every legitimate round edits train.py."""
        perms = PermissionsSection(editable_paths=["train.py", "src/"])
        assert _rules(["train.py"], perms, _Spec(perms, _Exec("python train.py"))) == {}

    def test_a_scorer_under_an_editable_folder_is_still_guarded(self) -> None:
        perms = PermissionsSection(editable_paths=["src/"])
        spec = _Spec(perms, _Exec("python src/evaluate.py"))
        assert _rules(["src/evaluate.py"], perms, spec) == {"src/evaluate.py": "evaluation"}


class TestEnveda:
    """The Enveda project's own contract: editable casmi_lib_search.py, scored by benchmark.py."""

    def _spec(self, protected: list[str], unlocked: list[str]) -> tuple[PermissionsSection, _Spec]:
        perms = PermissionsSection(
            editable_paths=["casmi_lib_search.py"],
            protected_paths=protected,
            unlocked_paths=unlocked,
        )
        return perms, _Spec(perms, _Exec("python benchmark.py"))

    def test_an_idea_round_editing_benchmark_py_is_rejected(self) -> None:
        perms, spec = self._spec([".researchforge/", "benchmark.py"], [])
        assert _rules(["benchmark.py"], perms, spec) == {"benchmark.py": "protected"}
        assert _rules(["casmi_lib_search.py"], perms, spec) == {}

    def test_even_unlisted_the_scorer_is_guarded_until_unlocked(self) -> None:
        perms, spec = self._spec([".researchforge/"], [])
        assert _rules(["benchmark.py"], perms, spec) == {"benchmark.py": PathRule.EVALUATION.value}
        perms, spec = self._spec([".researchforge/"], ["benchmark.py"])
        assert _rules(["benchmark.py"], perms, spec) == {}  # the approved validation change
