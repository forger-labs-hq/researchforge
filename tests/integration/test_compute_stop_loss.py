"""Roadmap 1.8: the loop stops paying for ideas a dead machine cannot run.

On the Spooky benchmark the remote VM died mid-run. Every round after that ran
its screening baseline (the unchanged code) on the dead machine, which exited
255 like ssh does, and the run closed with "no experiments were run". The loop
logged "No improvement", left the plan "running" and its experiments
"approved", and paid the AI to plan the next idea: 89 of 101 runs in attempt 2,
43 of 52 in attempt 3, 0 of 28 in the run whose VM survived.

Only the AI is stubbed here. The machine is the real runner, made to exit 255
for every command while it is "down", so the importer, worktrees, screening
baseline and evaluator are all the real ones.
"""

import sqlite3
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing
from pathlib import Path
from typing import Any, ClassVar

import pytest
from typer.testing import CliRunner

from researchforge.ai import plan_gen
from researchforge.ai import service as ai_service
from researchforge.autorun import engine
from researchforge.autorun.engine import AutorunConfig, ComputeUnavailable, run_autorun
from researchforge.cli import app
from researchforge.domain.experiment import ExperimentStatus, PlanStatus
from researchforge.domain.hypothesis import Hypothesis
from researchforge.execution import experiments as execution
from researchforge.execution.runner import CommandOutcome, SubprocessRunner
from researchforge.experiments.importers import import_experiment_plan
from researchforge.storage.db import open_project_db
from researchforge.storage.experiment_repository import get_plan, list_experiments

real_plan_all = engine.plan_all_hypotheses

KNOB_PATCH = """\
diff --git a/src/algo.py b/src/algo.py
new file mode 100644
--- /dev/null
+++ b/src/algo.py
@@ -0,0 +1,2 @@
+IMPROVEMENT = {improvement}
+LATENCY = 120.0
"""


class Machine(SubprocessRunner):
    """The real runner, until the machine goes down: then every command exits 255."""

    down: ClassVar[bool] = False
    commands_while_down: ClassVar[int] = 0

    def run(
        self,
        argv: list[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        timeout_seconds: float,
        stdout_path: Path,
        stderr_path: Path,
    ) -> CommandOutcome:
        if not Machine.down:
            return super().run(
                argv,
                cwd=cwd,
                env=env,
                timeout_seconds=timeout_seconds,
                stdout_path=stdout_path,
                stderr_path=stderr_path,
            )
        Machine.commands_while_down += 1
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stdout_path.write_text("", encoding="utf-8")
        stderr_path.write_text(
            "ssh: connect to host 10.0.0.2 port 22: Connection refused\n", encoding="utf-8"
        )
        return CommandOutcome(exit_code=255)


class PlanningAI:
    """Stages a one-variant plan per planning call; counts what the AI was paid for."""

    def __init__(self, project_dir: Path) -> None:
        self.project_dir = project_dir
        self.plan_calls = 0

    def plan_all(
        self,
        conn: sqlite3.Connection,
        hypotheses: list[Hypothesis],
        provider_hint: str | None,
        model_hint: str | None,
        parent_experiment_id: str | None,
        on_progress: Callable[[str], None] | None = None,
        moves: object = None,
    ) -> list[str]:
        self.plan_calls += 1
        plan_ids: list[str] = []
        for hypothesis in hypotheses:
            staging = self.project_dir / ".researchforge" / "experiments"
            patches = staging / "patches"
            patches.mkdir(parents=True, exist_ok=True)
            key = f"knob{self.plan_calls}"
            (patches / f"{key}.patch").write_text(KNOB_PATCH.format(improvement=5), "utf-8")
            plan_file = staging / "plan.yaml"
            plan_file.write_text(
                f"hypothesis_id: {hypothesis.hypothesis_id}\n"
                "approach_summary: Turn the knob.\n"
                "experiments:\n"
                f"  - key: {key}\n"
                "    title: Knob up\n"
                "    change_summary: Raise the knob.\n"
                f"    patch_file: patches/{key}.patch\n",
                encoding="utf-8",
            )
            result, plan = import_experiment_plan(conn, plan_file)
            assert result.ok, result.errors
            assert plan is not None
            plan_ids.append(plan.plan_id)
        return plan_ids

    def resynthesize(self, *args: Any, **kwargs: Any) -> list[str]:
        return []

    @property
    def name(self) -> str:
        return "fake/fake"

    def generate(self, system: str, user: str, *, max_tokens: int = 8192) -> str:
        return ""


@pytest.fixture
def ai(
    funnel_project: Path, isolated_project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[PlanningAI]:
    stub = PlanningAI(isolated_project_dir)
    monkeypatch.setattr(engine, "plan_all_hypotheses", stub.plan_all)
    monkeypatch.setattr(engine, "resynthesize_hypotheses", stub.resynthesize)
    monkeypatch.setattr(ai_service, "resolve_provider", lambda **kwargs: stub)
    monkeypatch.setattr(execution, "SubprocessRunner", Machine)
    monkeypatch.setattr(Machine, "down", False)
    monkeypatch.setattr(Machine, "commands_while_down", 0)
    yield stub


def _run(config: AutorunConfig, progress: list[str] | None = None) -> engine.AutorunResult:
    with closing(open_project_db()) as conn:
        return run_autorun(conn, config, on_progress=None if progress is None else progress.append)


class TestAFailedScreeningBaseline:
    def test_leaves_the_plan_waiting_to_run_not_running(self, ai: PlanningAI) -> None:
        Machine.down = True
        with closing(open_project_db()) as conn:
            hypothesis = engine.list_hypotheses(conn)[0]
            (plan_id,) = ai.plan_all(conn, [hypothesis], None, None, None)
            with pytest.raises(ComputeUnavailable) as raised:
                engine.run_single_plan(conn, plan_id, None)
            plan = get_plan(conn, plan_id)
            assert plan is not None
            assert plan.status is PlanStatus.APPROVED
            assert all(
                e.status is ExperimentStatus.APPROVED for e in list_experiments(conn, plan_id)
            )
            assert execution.stranded_plans(conn) == [plan_id]
        assert "Screening baseline failed" in raised.value.reason
        assert "(failed_" in raised.value.reason  # it names how the machine failed


class TestADeadMachine:
    def test_stops_the_loop_after_three_rounds_and_plans_only_once(self, ai: PlanningAI) -> None:
        Machine.down = True
        said: list[str] = []
        result = _run(AutorunConfig(global_stall=99, max_rounds=10, compound=False, yes=True), said)

        assert result.stop_reason.startswith("compute unavailable")
        assert result.compute_failures == 3
        assert "Screening baseline failed" in result.compute_unavailable
        # Round 1 paid for one plan; rounds 2 and 3 ran that same plan again.
        assert ai.plan_calls == 1
        assert result.global_stall_count == 0  # the machine says nothing about the idea
        assert any("this is the machine, not the idea" in line for line in said)
        assert sum("did not run" in line for line in said) == 3

    def test_a_streak_from_earlier_launches_counts(self, ai: PlanningAI) -> None:
        Machine.down = True
        result = _run(
            AutorunConfig(
                global_stall=99, max_rounds=10, compound=False, yes=True, compute_failures=2
            )
        )

        assert result.stop_reason.startswith("compute unavailable")
        assert result.compute_failures == 3

    def test_the_idea_runs_once_the_machine_is_back_without_a_new_plan(
        self, ai: PlanningAI
    ) -> None:
        Machine.down = True
        first = _run(AutorunConfig(global_stall=99, max_rounds=1, compound=False, yes=True))
        assert first.compute_failures == 1

        Machine.down = False
        second = _run(
            AutorunConfig(
                global_stall=99,
                max_rounds=1,
                compound=False,
                yes=True,
                compute_failures=first.compute_failures,
            )
        )

        assert ai.plan_calls == 1  # the stranded plan ran; nothing new was paid for
        assert second.compute_failures == 0
        assert second.best_metric_value == pytest.approx(0.85)
        with closing(open_project_db()) as conn:
            assert execution.stranded_plans(conn) == []


class TestAStrandedPlanThatCanNoLongerRun:
    def test_is_dropped_and_its_idea_planned_again(
        self, ai: PlanningAI, cli_runner: CliRunner
    ) -> None:
        Machine.down = True
        _run(AutorunConfig(global_stall=99, max_rounds=1, compound=False, yes=True))
        with closing(open_project_db()) as conn:
            (stranded,) = execution.stranded_plans(conn)

        # A re-measured baseline makes the stranded plan stale: it can never run now.
        Machine.down = False
        assert cli_runner.invoke(app, ["baseline", "run"]).exit_code == 0
        said: list[str] = []
        result = _run(AutorunConfig(global_stall=99, max_rounds=1, compound=False, yes=True), said)

        assert any(f"Dropped {stranded}" in line for line in said)
        assert ai.plan_calls == 2  # the idea was planned again, against the new baseline
        assert result.best_metric_value == pytest.approx(0.85)
        with closing(open_project_db()) as conn:
            plan = get_plan(conn, stranded)
            assert plan is not None and plan.status is PlanStatus.CANCELLED
            assert execution.stranded_plans(conn) == []


class TestAHealthyMachine:
    def test_never_counts_toward_the_stop(self, ai: PlanningAI) -> None:
        result = _run(AutorunConfig(global_stall=99, max_rounds=3, compound=False, yes=True))

        assert result.compute_failures == 0
        assert result.compute_unavailable == ""
        assert not result.stop_reason.startswith("compute unavailable")
        assert Machine.commands_while_down == 0


# The Claude CLI's own words when this Mac lost its network (Spooky attempt 4, 12 Dec).
ATTEMPT_4_ERROR = (
    'claude exited 1: m_turns":1,"subtype":"success","api_error_status":null,'
    '"api_error":"connection_failed","result":"API Error: Can\'t reach the API server — '
    'check your internet or DNS (ENOTFOUND)","type":"result"'
)


class TestAnUnreachableAI:
    def test_counts_toward_the_pause_not_as_an_idea_stall(
        self, ai: PlanningAI, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The real planner, with only the model call failing the way it did on Spooky.
        monkeypatch.setattr(engine, "plan_all_hypotheses", real_plan_all)

        def unreachable(context: object, provider: object) -> object:
            raise RuntimeError(ATTEMPT_4_ERROR)

        monkeypatch.setattr(plan_gen, "generate_experiment_plan", unreachable)
        said: list[str] = []
        result = _run(AutorunConfig(global_stall=99, max_rounds=10, compound=False, yes=True), said)

        assert result.stop_reason.startswith("compute unavailable (AI unreachable)")
        assert result.compute_failures == 3
        assert result.global_stall_count == 0
        assert "ENOTFOUND" in result.compute_unavailable
        assert Machine.commands_while_down == 0  # nothing was run against the machine

    def test_a_bad_answer_is_still_an_idea_failure(self) -> None:
        assert engine.driver_unreachable(RuntimeError(ATTEMPT_4_ERROR))
        assert not engine.driver_unreachable(RuntimeError("plan.yaml is not valid YAML"))
        assert not engine.driver_unreachable(RuntimeError("claude exited 1: usage limit"))
