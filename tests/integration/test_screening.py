"""A quick screen for a slow benchmark: checked, adopted, and used only for screening.

The project here is a benchmark with no quick mode of its own, like Spooky's
`train.py`: a full run takes a few seconds (standing in for hours) and the
screen needs a patch that adds a quick mode. Every step goes through the real
CLI and the real funnel.
"""

from __future__ import annotations

import json
import subprocess
from contextlib import closing
from pathlib import Path

import pytest
from typer.testing import CliRunner

from researchforge.cli import app
from researchforge.domain.experiment import BenchmarkStage, ExecutionRecordStatus
from researchforge.execution import screening

FULL_SECONDS = 3.0

MODEL = f'''"""The model the experiments change."""

import time

WORK = {FULL_SECONDS}


def load():
    time.sleep(WORK)  # reading and preparing the data: the slow part
    return [1, 2, 3]


BONUS = 0.0


def score():
    load()
    return 0.80 + BONUS
'''

BENCH = '''"""The benchmark (protected)."""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from src.model import score
pathlib.Path("artifacts").mkdir(exist_ok=True)
pathlib.Path("artifacts/results.json").write_text(json.dumps(
    {"schema_version": 1, "primary_metric": {"name": "acc", "value": score()}}))
'''

CONTRACT = """# The person's own notes stay put when a screen is adopted.
version: 1
project:
  name: slow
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

# What a proposer writes: a quick mode, off by default, read from the environment.
QUICK_MODEL = MODEL.replace("import time\n", "import os\nimport time\n").replace(
    f"WORK = {FULL_SECONDS}", f'WORK = 0.05 if os.environ.get("QUICK") else {FULL_SECONDS}'
)


def _diff(after: str) -> str:
    """A patch from the baseline model to `after`, by the product's own diff writer."""
    from researchforge.ai.file_diff import synthesize_patch

    return synthesize_patch({"src/model.py": MODEL}, {"src/model.py": after})


QUICK_PATCH = _diff(QUICK_MODEL)
SCREEN = "QUICK=1 python benchmarks/bench.py"


@pytest.fixture
def slow_project(
    cli_runner: CliRunner, isolated_project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    # Seconds stand in for hours: the share rule is the same, the clock is not.
    monkeypatch.setattr(screening, "SCREEN_MAX_SHARE", 0.6)
    repo = isolated_project_dir / "slow"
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
    return repo


def _check(cli_runner: CliRunner, *args: str) -> tuple[int, dict]:
    result = cli_runner.invoke(app, ["baseline", "screen", *args, "--json"])
    return result.exit_code, json.loads(result.stdout or "{}")


def _write_patch(repo: Path, text: str = QUICK_PATCH) -> str:
    path = repo.parent / "quick.patch"
    path.write_text(text)
    return str(path)


class TestTheCheck:
    def test_a_quick_mode_patch_passes_and_changes_nothing_yet(
        self, cli_runner: CliRunner, slow_project: Path
    ) -> None:
        before = (slow_project / "researchforge.yaml").read_text()

        code, out = _check(cli_runner, "--command", SCREEN, "--patch", _write_patch(slow_project))

        assert code == 0, out
        check = out["check"]
        assert check["ok"] and check["screen_value"] == pytest.approx(0.80)
        assert out["share"] < 0.6
        assert (slow_project / "researchforge.yaml").read_text() == before
        assert not out["adopted"]

    def test_a_screen_as_slow_as_the_full_run_is_refused(
        self, cli_runner: CliRunner, slow_project: Path
    ) -> None:
        code, out = _check(cli_runner, "--command", "python benchmarks/bench.py")

        assert code == 1
        assert any("more than 60% of a full run" in r for r in out["check"]["reasons"])

    def test_a_screen_with_another_metric_is_refused(
        self, cli_runner: CliRunner, slow_project: Path
    ) -> None:
        code, out = _check(
            cli_runner,
            "--command",
            "python -c \"import json,pathlib; pathlib.Path('artifacts').mkdir(exist_ok=True); "
            "pathlib.Path('artifacts/results.json').write_text(json.dumps("
            "{'schema_version': 1, 'primary_metric': {'name': 'loss', 'value': 1.0}}))\"",
        )

        assert code == 1
        assert any("the contract expects 'acc'" in r for r in out["check"]["reasons"])

    def test_a_patch_may_not_touch_a_protected_path(
        self, cli_runner: CliRunner, slow_project: Path
    ) -> None:
        (slow_project / "benchmarks" / "bench.py").write_text(BENCH + "# quick\n")
        diff = subprocess.run(
            ["git", "-C", str(slow_project), "diff"], capture_output=True, text=True, check=True
        ).stdout
        subprocess.run(["git", "-C", str(slow_project), "checkout", "--", "."], check=True)

        code, out = _check(
            cli_runner, "--command", SCREEN, "--patch", _write_patch(slow_project, diff)
        )

        assert code == 1
        assert any(
            "touches protected paths (benchmarks/bench.py)" in r for r in out["check"]["reasons"]
        )


def _plan(cli_runner: CliRunner, base: Path, entries: dict[str, str]) -> None:
    staging = base / ".researchforge" / "experiments"
    (staging / "patches").mkdir(parents=True, exist_ok=True)
    lines = ["hypothesis_id: hyp-001", "approach_summary: Bonuses.", "experiments:"]
    for key, patch in entries.items():
        (staging / "patches" / f"{key}.patch").write_text(patch)
        lines += [
            f"  - key: {key}",
            f"    title: Variant {key}",
            f"    change_summary: {key}.",
            f"    patch_file: patches/{key}.patch",
        ]
    (staging / "plan.yaml").write_text("\n".join(lines) + "\n")
    result = cli_runner.invoke(app, ["experiment", "import", str(staging / "plan.yaml")])
    assert result.exit_code == 0, result.output


def _bonus_patch(value: str) -> str:
    return _diff(MODEL.replace("BONUS = 0.0", f"BONUS = {value}"))


# A variant that rewrites the very line the screening patch changes.
CONFLICTING = _diff(MODEL.replace(f"WORK = {FULL_SECONDS}", "WORK = 2.5"))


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
                    title="A bonus helps",
                    claim="Adding a bonus raises acc.",
                    rationale="It is added to the score.",
                    feasibility=Level.HIGH,
                    estimated_effort=Level.LOW,
                    novelty_confidence=NoveltyConfidence.UNKNOWN,
                    proposed_experiment="Change BONUS.",
                )
            ],
        )


class TestAdoptedScreen:
    def test_the_funnel_screens_with_the_patch_and_runs_full_without_it(
        self, cli_runner: CliRunner, slow_project: Path, isolated_project_dir: Path
    ) -> None:
        from researchforge.storage.db import open_project_db
        from researchforge.storage.experiment_repository import list_executions

        _hypothesis()
        _plan(  # planned under contract v1, before the screen existed
            cli_runner,
            isolated_project_dir,
            {"up": _bonus_patch("0.05"), "down": _bonus_patch("-0.3"), "clash": CONFLICTING},
        )
        approve = cli_runner.invoke(app, ["experiment", "approve", "plan-001", "--yes"])
        assert approve.exit_code == 0, approve.output

        code, out = _check(
            cli_runner, "--command", SCREEN, "--patch", _write_patch(slow_project), "--adopt"
        )
        assert code == 0 and out["adopted"], out
        yaml_text = (slow_project / "researchforge.yaml").read_text()
        assert yaml_text.startswith("# The person's own notes stay put")
        assert f'screening_command: "{SCREEN.replace(chr(34), chr(92) + chr(34))}"' in yaml_text
        assert 'screening_patch: ".researchforge/screening.patch"' in yaml_text
        # Adopting is not approving: the drifted contract blocks runs until approved.
        blocked = cli_runner.invoke(app, ["experiment", "run", "plan-001"])
        assert blocked.exit_code != 0 and "re-approve" in blocked.output
        assert cli_runner.invoke(app, ["contract", "approve", "--yes"]).exit_code == 0

        # The plan from v1 still runs: only the screen changed.
        run = cli_runner.invoke(app, ["experiment", "run", "plan-001"])
        assert run.exit_code == 0, run.output

        with closing(open_project_db()) as conn:
            executions = list_executions(conn)
        by = {(e.experiment_id, e.benchmark_stage): e for e in executions}
        up, down, clash = "exp-001", "exp-002", "exp-003"
        screen_up = by[(up, BenchmarkStage.SCREENING)]
        assert screen_up.status is ExecutionRecordStatus.SUCCEEDED
        assert screen_up.duration_seconds < FULL_SECONDS  # the quick mode was on
        full_up = by[(up, BenchmarkStage.FULL)]
        assert full_up.duration_seconds >= FULL_SECONDS  # and off for the full run
        assert (down, BenchmarkStage.FULL) not in by  # rejected on the screen
        assert (
            by[(clash, BenchmarkStage.SCREENING)].status
            is ExecutionRecordStatus.SCREEN_NOT_APPLICABLE
        )
        assert by[(clash, BenchmarkStage.FULL)].status is ExecutionRecordStatus.SUCCEEDED

    def test_halving_gives_only_the_best_screens_a_full_run(
        self, cli_runner: CliRunner, slow_project: Path, isolated_project_dir: Path
    ) -> None:
        """Successive halving (3.1-B), switched on: four variants pass the screen, the
        top third (two of four) and the one the screen can't apply to get full runs."""
        from researchforge.storage.db import open_project_db
        from researchforge.storage.experiment_repository import list_executions, list_experiments

        (isolated_project_dir / ".researchforge" / "config.json").write_text(
            json.dumps({"screening_halving": True})
        )
        _hypothesis()
        _plan(
            cli_runner,
            isolated_project_dir,
            {
                "b3": _bonus_patch("0.03"),
                "b5": _bonus_patch("0.05"),
                "b2": _bonus_patch("0.02"),
                "b4": _bonus_patch("0.04"),
                "clash": CONFLICTING,
            },
        )
        assert cli_runner.invoke(app, ["experiment", "approve", "plan-001", "--yes"]).exit_code == 0
        code, out = _check(
            cli_runner, "--command", SCREEN, "--patch", _write_patch(slow_project), "--adopt"
        )
        assert code == 0 and out["adopted"], out
        assert cli_runner.invoke(app, ["contract", "approve", "--yes"]).exit_code == 0
        run = cli_runner.invoke(app, ["experiment", "run", "plan-001"])
        assert run.exit_code == 0, run.output

        with closing(open_project_db()) as conn:
            executions = list_executions(conn)
            experiments = {e.experiment_id: e for e in list_experiments(conn, "plan-001")}
        full = {e.experiment_id for e in executions if e.benchmark_stage is BenchmarkStage.FULL}
        b3, b5, b2, b4, clash = "exp-001", "exp-002", "exp-003", "exp-004", "exp-005"
        assert full == {b5, b4, clash}
        for dropped, rank in ((b3, 3), (b2, 4)):
            reason = experiments[dropped].decision.reason  # type: ignore[union-attr]
            assert f"screen halving: ranked {rank} of 4" in reason
            assert "only the top 2 went on" in reason

    def test_a_changed_patch_blocks_runs(
        self, cli_runner: CliRunner, slow_project: Path, isolated_project_dir: Path
    ) -> None:
        code, _ = _check(
            cli_runner, "--command", SCREEN, "--patch", _write_patch(slow_project), "--adopt"
        )
        assert code == 0
        assert cli_runner.invoke(app, ["contract", "approve", "--yes"]).exit_code == 0
        _hypothesis()
        _plan(cli_runner, isolated_project_dir, {"up": _bonus_patch("0.05")})
        assert cli_runner.invoke(app, ["experiment", "approve", "plan-001", "--yes"]).exit_code == 0
        patch = slow_project / ".researchforge" / "screening.patch"
        patch.write_text(patch.read_text().replace("0.05", "0.01"))

        run = cli_runner.invoke(app, ["experiment", "run", "plan-001"])

        assert run.exit_code != 0
        assert "changed since the contract was approved" in run.output


def test_editing_the_contract_keeps_comments_and_order() -> None:
    edited = screening.set_execution_values(
        CONTRACT,
        {"screening_command": "a b", "screening_patch": "p", "screening_patch_sha256": "x"},
    )
    lines = edited.splitlines()
    assert lines[0].startswith("# The person's own notes")
    full = lines.index('  full_command: "python benchmarks/bench.py"')
    assert lines[full - 3 : full] == [
        '  screening_command: "a b"',
        '  screening_patch: "p"',
        '  screening_patch_sha256: "x"',
    ]
    assert "screening_command: null" not in edited
    removed = screening.set_execution_values(
        edited, {"screening_command": None, "screening_patch": None, "screening_patch_sha256": None}
    )
    assert "screening" not in removed.split("execution:")[1].split("permissions:")[0]


def test_only_the_screen_changing_keeps_plans_valid() -> None:
    import yaml

    from researchforge.domain.contract import ContractSpec

    spec = ContractSpec.model_validate(yaml.safe_load(CONTRACT))
    screened = spec.model_copy(
        update={
            "execution": spec.execution.model_copy(
                update={
                    "screening_command": SCREEN,
                    "screening_patch": "p",
                    "screening_patch_sha256": "x",
                }
            )
        }
    )
    slower = spec.model_copy(
        update={"execution": spec.execution.model_copy(update={"timeout_minutes": 9})}
    )
    assert screening.only_screening_differs(spec, screened)
    assert not screening.only_screening_differs(spec, slower)


class ScriptedAI:
    """Answers every screen request with the same proposal, and counts calls."""

    name = "scripted"

    def __init__(self, command: str, files: dict[str, str]) -> None:
        self.answer = (
            f"<screen>{json.dumps({'command': command, 'why': 'subsample'})}</screen>"
            f"<files>{json.dumps(files)}</files>"
        )
        self.calls = 0

    def generate(self, system: str, user: str, *, max_tokens: int = 8192) -> str:
        self.calls += 1
        assert "src/model.py" in user  # it was shown the code it may change
        return self.answer


class TestUnattended:
    @pytest.fixture
    def step(
        self, slow_project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> tuple[list[tuple[str, str]], Path]:
        from researchforge.kaggle import control

        monkeypatch.setattr(screening, "SCREEN_SUGGEST_SECONDS", 1.0)  # 3 s stands in for hours
        pushes: list[tuple[str, str]] = []
        monkeypatch.setattr(
            control, "notify", lambda _d, category, msg, **_k: pushes.append((category, msg))
        )
        rf = tmp_path / "rf"
        rf.mkdir()
        return pushes, rf

    def _run(self, repo: Path, rf: Path, ai: ScriptedAI, *, standing: bool) -> str | None:
        from researchforge.autorun.screen_step import maybe_set_up_screen
        from researchforge.storage.db import open_project_db

        with closing(open_project_db()) as conn:
            return maybe_set_up_screen(
                conn, repo, rf, standing=standing, progress=lambda _m: None, provider=ai
            )

    def _active(self) -> object:
        from researchforge.storage.contract_repository import get_active_contract
        from researchforge.storage.db import open_project_db

        with closing(open_project_db()) as conn:
            return get_active_contract(conn)

    def test_standing_approval_adopts_and_says_so(
        self, slow_project: Path, step: tuple[list[tuple[str, str]], Path]
    ) -> None:
        pushes, rf = step
        ai = ScriptedAI(SCREEN, {"src/model.py": QUICK_MODEL})

        said = self._run(slow_project, rf, ai, standing=True)

        assert said is not None and said.startswith("screen adopted (standing approval)")
        contract = self._active()
        assert contract.contract_version == 2  # type: ignore[attr-defined]
        assert contract.spec.execution.screening_command == SCREEN  # type: ignore[attr-defined]
        assert [c for c, _ in pushes] == ["briefing"]
        assert "adopted a quick screen" in pushes[0][1]
        assert self._run(slow_project, rf, ai, standing=True) is None  # screened now
        assert ai.calls == 1

    def test_ask_mode_waits_for_a_yes(
        self, slow_project: Path, step: tuple[list[tuple[str, str]], Path]
    ) -> None:
        from researchforge.kaggle import control

        pushes, rf = step
        ai = ScriptedAI(SCREEN, {"src/model.py": QUICK_MODEL})

        said = self._run(slow_project, rf, ai, standing=False)

        assert said is not None and said.startswith("screen proposed")
        assert self._active().contract_version == 1  # type: ignore[attr-defined]
        assert pushes[-1][0] == "interaction" and "--adopt-check" in pushes[-1][1]
        assert self._run(slow_project, rf, ai, standing=False) is None  # still waiting
        question = control.open_interactions(rf)[0]
        control.respond(rf, question.id, "yes")

        said = self._run(slow_project, rf, ai, standing=False)

        assert said is not None and said.startswith("screen adopted (your yes)")
        assert self._active().contract_version == 2  # type: ignore[attr-defined]
        assert ai.calls == 1

    def test_a_screen_it_cannot_find_is_tried_once_not_every_launch(
        self, slow_project: Path, step: tuple[list[tuple[str, str]], Path]
    ) -> None:
        pushes, rf = step
        ai = ScriptedAI("python benchmarks/bench.py", {})  # as slow as the full run

        said = self._run(slow_project, rf, ai, standing=True)

        assert said is not None and said.startswith("no screen")
        assert ai.calls == 2  # one retry, told why the first was refused
        assert [c for c, _ in pushes] == ["alert"]
        assert self._run(slow_project, rf, ai, standing=True) is None
        assert ai.calls == 2
        assert self._active().contract_version == 1  # type: ignore[attr-defined]
