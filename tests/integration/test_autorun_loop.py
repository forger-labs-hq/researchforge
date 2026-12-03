"""The autorun loop end to end against the deterministic knob evaluator.

The AI calls are the only thing replaced: planning and re-synthesis are stubbed
to stage real plan.yaml artifacts, which then go through the real importer, the
real worktree executor, and the real ranking — so what is exercised here is the
loop's control flow, its stopping rules, and its persistence.
"""

import json
import re
import sqlite3
import subprocess
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path

import pytest
from typer.testing import CliRunner

from researchforge.ai import service as ai_service
from researchforge.ai.merge_gen import MergeNotPossibleError
from researchforge.autorun import engine
from researchforge.autorun.engine import (
    AutorunConfig,
    PlanPreview,
    preview_next_move,
    run_autorun,
)
from researchforge.autorun.state import load_state
from researchforge.cli import app
from researchforge.config.paths import research_log_path
from researchforge.domain.experiment import Experiment
from researchforge.domain.hypothesis import Hypothesis, Level, NoveltyConfidence
from researchforge.execution.worktrees import WorktreeManager
from researchforge.experiments.importers import import_experiment_plan
from researchforge.storage.db import open_project_db
from researchforge.storage.experiment_repository import get_experiment
from researchforge.storage.hypothesis_repository import list_hypotheses, replace_hypotheses
from researchforge.storage.project_repository import get_project

KNOB_PATCH = """\
diff --git a/src/algo.py b/src/algo.py
new file mode 100644
--- /dev/null
+++ b/src/algo.py
@@ -0,0 +1,2 @@
+IMPROVEMENT = {improvement}
+LATENCY = {latency}
"""


# A child of a knob experiment edits the file its parent created, so it only
# applies when the ancestor chain was composed first.
KNOB_CHILD_PATCH = """\
diff --git a/src/algo.py b/src/algo.py
--- a/src/algo.py
+++ b/src/algo.py
@@ -1,2 +1,2 @@
-IMPROVEMENT = {was}
+IMPROVEMENT = {improvement}
 LATENCY = 120.0
"""


def _stage_plan(
    base: Path,
    hypothesis_id: str,
    key: str,
    improvement: int,
    parent: str | None = None,
    parent_improvement: int = 0,
) -> Path:
    """Write a one-variant plan.yaml + patch into the handshake staging dir."""
    staging = base / ".researchforge" / "experiments"
    patches = staging / "patches"
    patches.mkdir(parents=True, exist_ok=True)
    patch = (
        KNOB_CHILD_PATCH.format(was=parent_improvement, improvement=improvement)
        if parent is not None
        else KNOB_PATCH.format(improvement=improvement, latency=120.0)
    )
    (patches / f"{key}.patch").write_text(patch, encoding="utf-8")
    plan = staging / "plan.yaml"
    plan.write_text(
        f"hypothesis_id: {hypothesis_id}\n"
        f"approach_summary: Knob variant for {hypothesis_id}.\n"
        "experiments:\n"
        f"  - key: {key}\n"
        f"    title: Variant {key}\n"
        f"    change_summary: IMPROVEMENT={improvement}\n"
        f"    patch_file: patches/{key}.patch\n"
        + (f"    parent: {parent}\n" if parent is not None else ""),
        encoding="utf-8",
    )
    return plan


def _knob_value(conn: sqlite3.Connection, experiment_id: str | None) -> int:
    """The IMPROVEMENT a node leaves in src/algo.py, read from its own patch."""
    if experiment_id is None:
        return 0
    experiment = get_experiment(conn, experiment_id)
    assert experiment is not None
    match = re.search(r"^\+IMPROVEMENT = (\d+)$", experiment.patch_text, re.MULTILINE)
    assert match is not None, experiment.patch_text
    return int(match.group(1))


def _hypothesis(hypothesis_id: str) -> Hypothesis:
    return Hypothesis(
        hypothesis_id=hypothesis_id,
        title=f"Knob idea {hypothesis_id}",
        claim="Turning the knob improves F1.",
        rationale="Fixture rationale.",
        feasibility=Level.HIGH,
        estimated_effort=Level.LOW,
        novelty_confidence=NoveltyConfidence.UNKNOWN,
        proposed_experiment="Set the knob and benchmark.",
    )


class FakeAI:
    """Stands in for the AI: stages plans and invents follow-up hypotheses.

    `improvements` is consumed one entry per planning call, so each round's
    measured outcome is fixed by the test rather than by a model.
    """

    def __init__(self, project_dir: Path, improvements: list[int]) -> None:
        self.project_dir = project_dir
        self.improvements = list(improvements)
        self.plan_calls = 0
        self.resynth_calls = 0
        self.parents_seen: list[str | None] = []
        self.last_improvement = 0
        self.merges_seen: list[tuple[str, str]] = []
        self.merge_improvement = 8
        self.observation_prompts: list[str] = []
        self.observation = "<observation>Loss was still falling at the last epoch.</observation>"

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
        self.parents_seen.append(parent_experiment_id)
        improvement = self.improvements.pop(0) if self.improvements else 0
        plan_ids: list[str] = []
        for hypothesis in hypotheses:
            path = _stage_plan(
                self.project_dir,
                hypothesis.hypothesis_id,
                f"knob{self.plan_calls}",
                improvement,
                parent=parent_experiment_id,
                parent_improvement=_knob_value(conn, parent_experiment_id),
            )
            result, plan = import_experiment_plan(conn, path)
            assert result.ok, result.errors
            assert plan is not None
            plan_ids.append(plan.plan_id)
        self.last_improvement = improvement
        return plan_ids

    def author_merge(
        self,
        conn: sqlite3.Connection,
        left: Experiment,
        right: Experiment,
        provider_hint: str | None,
        model_hint: str | None,
    ) -> str:
        """One self-contained patch, as a model would write for a conflict."""
        self.merges_seen.append((left.experiment_id, right.experiment_id))
        return KNOB_PATCH.format(improvement=self.merge_improvement, latency=120.0)

    @property
    def name(self) -> str:
        """FakeAI doubles as the provider the observer resolves."""
        return "fake/fake"

    def generate(self, system: str, user: str, *, max_tokens: int = 8192) -> str:
        self.observation_prompts.append(user)
        return self.observation

    def resynthesize(
        self,
        conn: sqlite3.Connection,
        provider_hint: str | None,
        model_hint: str | None,
        log_content: str,
        on_progress: Callable[[str], None] | None = None,
    ) -> list[str]:
        self.resynth_calls += 1
        self.last_log = log_content
        project = get_project(conn)
        assert project is not None
        existing = list_hypotheses(conn)
        new_id = f"hyp-{len(existing) + 1:03d}"
        replace_hypotheses(conn, project.id, [*existing, _hypothesis(new_id)])
        return [new_id]


@pytest.fixture
def fake_ai(
    funnel_project: Path, isolated_project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[FakeAI]:
    """Loop-ready project with AI planning and re-synthesis stubbed out."""
    ai = FakeAI(isolated_project_dir, improvements=[5, 0, 0, 0])
    monkeypatch.setattr(engine, "plan_all_hypotheses", ai.plan_all)
    monkeypatch.setattr(engine, "resynthesize_hypotheses", ai.resynthesize)
    monkeypatch.setattr(engine, "author_merged_patch", ai.author_merge)
    monkeypatch.setattr(ai_service, "resolve_provider", lambda **kwargs: ai)
    yield ai


def _run(config: AutorunConfig, **kwargs: object) -> engine.AutorunResult:
    with closing(open_project_db()) as conn:
        return run_autorun(conn, config, **kwargs)  # type: ignore[arg-type]


class TestLoopStopsHonestly:
    def test_global_stall_ends_the_loop_and_names_the_reason(self, fake_ai: FakeAI) -> None:
        result = _run(AutorunConfig(global_stall=1, compound=False, yes=True))

        assert len(result.rounds) == 2
        assert result.rounds[0].improved_over_previous is True
        assert result.rounds[1].improved_over_previous is False
        assert "global stall" in result.stop_reason

    def test_round_cap_is_respected(self, fake_ai: FakeAI) -> None:
        result = _run(AutorunConfig(global_stall=99, max_rounds=2, compound=False, yes=True))

        assert len(result.rounds) == 2
        assert result.stop_reason == "max rounds (2) reached"

    def test_target_stops_the_loop_as_soon_as_it_is_reached(self, fake_ai: FakeAI) -> None:
        result = _run(AutorunConfig(target_value=0.85, compound=False, yes=True))

        assert result.objective_achieved is True
        assert len(result.rounds) == 1
        assert "objective achieved" in result.stop_reason

    def test_the_achieving_round_is_still_recorded(self, fake_ai: FakeAI) -> None:
        result = _run(AutorunConfig(target_value=0.85, compound=False, yes=True))

        assert result.rounds[0].best_metric_value == pytest.approx(0.85)
        assert result.total_experiments == 1


class TestMeasuredOutcome:
    def test_the_winner_is_the_improving_experiment(self, fake_ai: FakeAI) -> None:
        result = _run(AutorunConfig(global_stall=1, compound=False, yes=True))

        assert result.best_experiment_id == "exp-001"
        assert result.best_metric_value == pytest.approx(0.85)
        assert result.baseline_value == pytest.approx(0.80)
        assert result.metric_name == "f1"

    def test_new_hypotheses_come_once_the_known_ones_are_spent(self, fake_ai: FakeAI) -> None:
        """Round 1 is hyp-001's single first try; it wins, so round 2 deepens it.
        Only then is there nothing left, and round 3 plans a resynthesized idea."""
        _run(AutorunConfig(global_stall=2, compound=False, yes=True))

        assert fake_ai.resynth_calls == 1
        assert fake_ai.plan_calls == 3

    def test_the_research_log_is_fed_back_into_resynthesis(self, fake_ai: FakeAI) -> None:
        _run(AutorunConfig(global_stall=2, compound=False, yes=True))

        assert "Current best" in fake_ai.last_log
        assert "exp-001" in fake_ai.last_log


class TestResearchLogFile:
    def test_every_round_is_appended(self, fake_ai: FakeAI) -> None:
        _run(AutorunConfig(global_stall=1, compound=False, yes=True))

        text = research_log_path().read_text(encoding="utf-8")
        assert "## Round 1" in text
        assert "## Round 2" in text

    def test_the_objective_and_baseline_head_the_log(self, fake_ai: FakeAI) -> None:
        _run(AutorunConfig(max_rounds=1, compound=False, yes=True))

        text = research_log_path().read_text(encoding="utf-8")
        assert "Improve classification F1 without increasing latency" in text
        assert "0.8000" in text


class TestPersistenceAndResume:
    def test_state_is_written_with_one_record_per_round(self, fake_ai: FakeAI) -> None:
        _run(AutorunConfig(global_stall=1, compound=False, yes=True))

        state = load_state()
        assert state is not None
        assert state.status == "stopped"
        assert state.rounds_completed == 2
        assert [record.round_num for record in state.rounds] == [1, 2]
        assert state.best_experiment_id == "exp-001"

    def test_resume_continues_the_round_numbering(self, fake_ai: FakeAI) -> None:
        _run(AutorunConfig(max_rounds=1, compound=False, yes=True))

        resumed = _run(
            AutorunConfig(max_rounds=2, global_stall=99, compound=False, yes=True),
            resume=True,
        )

        assert resumed.resumed_from_round == 1
        assert [summary.round_num for summary in resumed.rounds] == [1, 2]

    def test_resume_carries_the_stall_counter_forward(self, fake_ai: FakeAI) -> None:
        _run(AutorunConfig(global_stall=2, max_rounds=2, compound=False, yes=True))
        state_before = load_state()
        assert state_before is not None
        assert state_before.global_stall_count == 1

        resumed = _run(
            AutorunConfig(global_stall=2, max_rounds=9, compound=False, yes=True),
            resume=True,
        )

        assert "global stall" in resumed.stop_reason

    def test_resume_without_prior_state_is_refused(
        self, funnel_project: Path, isolated_project_dir: Path
    ) -> None:
        with pytest.raises(RuntimeError, match="No autorun state to resume"):
            _run(AutorunConfig(compound=False, yes=True), resume=True)


class TestApprovalGate:
    def test_declining_the_first_batch_runs_nothing(self, fake_ai: FakeAI) -> None:
        result = _run(
            AutorunConfig(global_stall=1, compound=False, yes=False),
            gate=lambda preview: False,
        )

        assert result.stop_reason == "plan not approved"
        assert result.total_experiments == 0
        assert result.best_experiment_id is None

    def test_approving_the_first_batch_runs_the_loop(self, fake_ai: FakeAI) -> None:
        seen: list[PlanPreview] = []

        def approve(preview: PlanPreview) -> bool:
            seen.append(preview)
            return True

        result = _run(
            AutorunConfig(max_rounds=1, compound=False, yes=False),
            gate=approve,
        )

        assert len(seen) == 1
        assert seen[0].hypothesis_id == "hyp-001"
        assert seen[0].worst_case_minutes > 0
        assert result.best_metric_value == pytest.approx(0.85)

    def test_the_gate_is_not_consulted_again_after_round_one(self, fake_ai: FakeAI) -> None:
        calls: list[str] = []

        def approve(preview: PlanPreview) -> bool:
            calls.append(preview.plan_id)
            return True

        _run(AutorunConfig(global_stall=1, compound=False, yes=False), gate=approve)

        assert calls == ["plan-001"]

    def test_yes_skips_the_gate_entirely(self, fake_ai: FakeAI) -> None:
        calls: list[str] = []

        def approve(preview: PlanPreview) -> bool:
            calls.append(preview.plan_id)
            return True

        _run(AutorunConfig(max_rounds=1, compound=False, yes=True), gate=approve)

        assert calls == []


class TestGraphDrivenPlanning:
    def test_without_compounding_every_round_starts_from_the_baseline(
        self, fake_ai: FakeAI
    ) -> None:
        _run(AutorunConfig(global_stall=1, compound=False, yes=True))

        assert fake_ai.parents_seen == [None, None]

    def test_compounding_expands_the_winning_node(self, fake_ai: FakeAI) -> None:
        """Round 1 has nothing to build on; round 2 builds on round 1's winner."""
        _run(AutorunConfig(global_stall=1, max_rounds=2, compound=True, yes=True))

        assert fake_ai.parents_seen == [None, "exp-001"]

    def test_compounding_does_not_build_on_a_failure(self, fake_ai: FakeAI) -> None:
        """Nothing beat the baseline, so there is no node worth expanding."""
        fake_ai.improvements = [0, 0]

        _run(AutorunConfig(global_stall=99, max_rounds=2, compound=True, yes=True))

        assert fake_ai.parents_seen == [None, None]

    def test_exploration_reports_the_node_it_expanded(self, fake_ai: FakeAI) -> None:
        messages: list[str] = []

        _run(
            AutorunConfig(global_stall=1, max_rounds=2, explore=0.5, yes=True),
            on_progress=messages.append,
        )

        assert any("Expanding" in message for message in messages)

    def test_overlapping_winners_are_re_authored_into_one_patch(self, fake_ai: FakeAI) -> None:
        """Two ideas both win; both create src/algo.py, so composition cannot combine them."""
        _add_hypothesis("hyp-002")
        fake_ai.improvements = [5, 3, 0]

        result = _run(
            AutorunConfig(global_stall=99, max_rounds=3, compound=False, merge=True, yes=True)
        )

        assert fake_ai.merges_seen == [("exp-001", "exp-002")]
        # 0.88 is the authored merge's own patch — neither winner reached it.
        assert result.best_metric_value == pytest.approx(0.88)
        assert len(result.rounds) == 3

    def test_the_re_authored_merge_keeps_both_parents_as_lineage(self, fake_ai: FakeAI) -> None:
        _add_hypothesis("hyp-002")
        fake_ai.improvements = [5, 3, 0]

        _run(AutorunConfig(global_stall=99, max_rounds=3, compound=False, merge=True, yes=True))

        with closing(open_project_db()) as conn:
            merge = get_experiment(conn, "exp-003")
        assert merge is not None
        assert merge.parent_experiment_ids == ["exp-001", "exp-002"]
        assert merge.patch_includes_parents is True

    def test_a_merge_the_ai_declines_is_reported_and_the_loop_continues(
        self, fake_ai: FakeAI, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _add_hypothesis("hyp-002")
        fake_ai.improvements = [5, 3, 0]
        messages: list[str] = []

        def refuse(*args: object, **kwargs: object) -> str:
            raise MergeNotPossibleError("both branches set IMPROVEMENT to different values")

        monkeypatch.setattr(engine, "author_merged_patch", refuse)
        result = _run(
            AutorunConfig(global_stall=99, max_rounds=3, compound=False, merge=True, yes=True),
            on_progress=messages.append,
        )

        assert any("different values" in message for message in messages)
        assert len(result.rounds) == 3


class TestObservations:
    def test_each_experiment_gets_an_observation_from_its_own_logs(self, fake_ai: FakeAI) -> None:
        fake_ai.improvements = [5, 0]

        _run(AutorunConfig(global_stall=99, max_rounds=2, observe=True, yes=True))

        with closing(open_project_db()) as conn:
            experiment = get_experiment(conn, "exp-001")
        assert experiment is not None
        assert experiment.observation == "Loss was still falling at the last epoch."

    def test_the_observer_is_shown_the_run_output_and_the_change(self, fake_ai: FakeAI) -> None:
        fake_ai.improvements = [5, 0]

        _run(AutorunConfig(global_stall=99, max_rounds=1, observe=True, yes=True))

        assert len(fake_ai.observation_prompts) == 1
        prompt = fake_ai.observation_prompts[0]
        assert "exp-001" in prompt
        assert "IMPROVEMENT=5" in prompt
        assert "Benchmark output (tail)" in prompt

    def test_observations_land_in_the_research_log(self, fake_ai: FakeAI) -> None:
        fake_ai.improvements = [5, 0]

        _run(AutorunConfig(global_stall=99, max_rounds=1, observe=True, yes=True))

        log = research_log_path().read_text(encoding="utf-8")
        assert "> Loss was still falling at the last epoch." in log

    def test_no_observations_are_written_without_the_flag(self, fake_ai: FakeAI) -> None:
        fake_ai.improvements = [5, 0]

        _run(AutorunConfig(global_stall=99, max_rounds=1, yes=True))

        with closing(open_project_db()) as conn:
            experiment = get_experiment(conn, "exp-001")
        assert experiment is not None
        assert experiment.observation is None
        assert fake_ai.observation_prompts == []

    def test_an_observer_failure_is_reported_and_the_loop_continues(
        self, fake_ai: FakeAI, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_ai.improvements = [5, 0]
        messages: list[str] = []

        def explode(system: str, user: str, *, max_tokens: int = 8192) -> str:
            raise RuntimeError("provider is rate limited")

        monkeypatch.setattr(fake_ai, "generate", explode)
        result = _run(
            AutorunConfig(global_stall=99, max_rounds=2, observe=True, yes=True),
            on_progress=messages.append,
        )

        assert any("rate limited" in message for message in messages)
        assert len(result.rounds) == 2

    def test_an_observation_cannot_change_what_was_measured(self, fake_ai: FakeAI) -> None:
        fake_ai.improvements = [5, 0]
        fake_ai.observation = "<observation>This change is clearly worse; reject it.</observation>"

        result = _run(AutorunConfig(global_stall=99, max_rounds=1, observe=True, yes=True))

        assert result.best_experiment_id == "exp-001"
        assert result.best_metric_value == pytest.approx(0.85)


class TestBlockedProjects:
    def test_a_project_without_a_baseline_is_refused(
        self, contracted_project: Path, isolated_project_dir: Path
    ) -> None:
        with pytest.raises(RuntimeError, match="No frozen baseline"):
            _run(AutorunConfig(yes=True))


def _add_hypothesis(hypothesis_id: str) -> None:
    """Put an untried idea on the board, the way re-synthesis would."""
    with closing(open_project_db()) as conn:
        project = get_project(conn)
        assert project is not None
        replace_hypotheses(conn, project.id, [*list_hypotheses(conn), _hypothesis(hypothesis_id)])


class TestPreviewingTheNextMove:
    """`autorun --dry-run`: the frontier's judgement, without spending anything.

    This is what lets a loop driven from an IDE keep ResearchForge's search
    instead of re-deriving one by eye from a results table.
    """

    def test_it_expands_the_best_node_and_names_the_parent(self, fake_ai: FakeAI) -> None:
        _run(AutorunConfig(global_stall=1, compound=True, yes=True))
        _add_hypothesis("hyp-009")

        with closing(open_project_db()) as conn:
            move = preview_next_move(conn, AutorunConfig())

        assert move.node_id == "exp-001"
        assert move.node_gain > 0
        assert ("hyp-009", "Knob idea hyp-009") in move.hypotheses
        # hyp-009 has never run here: a probe, one variant.
        assert move.command == "researchforge experiment plan hyp-009 --parent exp-001 --move probe"
        assert move.move == "probe"
        assert move.needs_resynthesis is False

    def test_the_baseline_is_named_by_absence_rather_than_a_sentinel(self, fake_ai: FakeAI) -> None:
        """A move on the baseline carries no --parent, so the command is runnable."""
        _run(AutorunConfig(global_stall=1, compound=True, yes=True))

        with closing(open_project_db()) as conn:
            move = preview_next_move(conn, AutorunConfig())

        assert move.node_id is None
        assert "--parent" not in move.command

    def test_an_ablation_is_flagged_rather_than_dressed_up_as_progress(
        self, fake_ai: FakeAI
    ) -> None:
        """Everything left sits on a node that gained nothing — say so."""
        _run(AutorunConfig(global_stall=1, compound=True, yes=True))

        with closing(open_project_db()) as conn:
            move = preview_next_move(conn, AutorunConfig())

        assert move.retreat is True

    def test_previewing_spends_nothing(self, fake_ai: FakeAI) -> None:
        _run(AutorunConfig(global_stall=1, compound=True, yes=True))
        planned, resynthesized = fake_ai.plan_calls, fake_ai.resynth_calls

        with closing(open_project_db()) as conn:
            preview_next_move(conn, AutorunConfig())
            preview_next_move(conn, AutorunConfig())

        assert (fake_ai.plan_calls, fake_ai.resynth_calls) == (planned, resynthesized)

    def test_it_reports_the_metric_the_contract_named(self, fake_ai: FakeAI) -> None:
        _run(AutorunConfig(global_stall=1, compound=True, yes=True))

        with closing(open_project_db()) as conn:
            move = preview_next_move(conn, AutorunConfig())

        assert move.metric_name == "f1"

    def test_a_project_without_a_baseline_is_refused(
        self, contracted_project: Path, isolated_project_dir: Path
    ) -> None:
        with closing(open_project_db()) as conn, pytest.raises(RuntimeError, match="baseline"):
            preview_next_move(conn, AutorunConfig())


class TestPlanningOnTopOfAWinner:
    """`experiment plan --parent`: the handshake can compound.

    Without it the exported context always described the baseline, so a plan
    written in an editor could only ever restart from zero — the patch would be
    authored against one state and applied to another.
    """

    def test_the_exported_files_are_the_ones_the_parent_leaves(
        self, fake_ai: FakeAI, cli_runner: CliRunner
    ) -> None:
        _run(AutorunConfig(global_stall=1, compound=True, yes=True))
        _add_hypothesis("hyp-009")

        result = cli_runner.invoke(
            app, ["experiment", "plan", "hyp-009", "--parent", "exp-001", "--json"]
        )

        assert result.exit_code == 0, result.output
        context = json.loads(result.output)
        assert context["repository"]["applied"] == ["exp-001"]

    def test_the_author_is_told_to_declare_the_parent(
        self, fake_ai: FakeAI, cli_runner: CliRunner
    ) -> None:
        """Nothing forces `parent:` on a plan typed into an editor, so ask for it."""
        _run(AutorunConfig(global_stall=1, compound=True, yes=True))
        _add_hypothesis("hyp-009")

        result = cli_runner.invoke(
            app, ["experiment", "plan", "hyp-009", "--parent", "exp-001", "--json"]
        )

        instructions = " ".join(json.loads(result.output)["instructions"])
        assert "BUILDING ON exp-001" in instructions
        assert "parent: exp-001" in instructions

    def test_without_a_parent_the_baseline_still_stands_alone(
        self, fake_ai: FakeAI, cli_runner: CliRunner
    ) -> None:
        _run(AutorunConfig(global_stall=1, compound=True, yes=True))
        _add_hypothesis("hyp-009")

        result = cli_runner.invoke(app, ["experiment", "plan", "hyp-009", "--json"])

        context = json.loads(result.output)
        assert context["repository"]["applied"] == []
        assert not any("BUILDING ON" in line for line in context["instructions"])

    def test_an_unknown_parent_is_refused_before_anything_is_written(
        self, fake_ai: FakeAI, cli_runner: CliRunner
    ) -> None:
        _run(AutorunConfig(global_stall=1, compound=True, yes=True))

        result = cli_runner.invoke(
            app, ["experiment", "plan", "hyp-001", "--parent", "exp-404", "--json"]
        )

        assert result.exit_code == 1
        assert "Unknown experiment id: exp-404" in result.output


class TestTheBestNodeIsBuiltOn:
    """Bug B10 from the Spooky 0.4.12 rerun: the same failed merge was proposed
    seven launches in a row, and once every idea on record had been tried on the
    best node, the loop spent the rest of the run on weaker nodes instead of
    asking for a new idea. Nothing ever built on the run's best result."""

    @staticmethod
    def _two_independent_winners(fake_ai: FakeAI) -> None:
        """exp-001 (hyp-001, +0.05) and exp-002 (hyp-002, +0.06), both from the baseline."""
        _add_hypothesis("hyp-002")
        _run(AutorunConfig(global_stall=99, max_rounds=2, compound=False, yes=True))

    def _spooky_shape(self, fake_ai: FakeAI) -> None:
        """exp-003 (+0.08) carries both ideas and is the best; exp-001 still has one open.

        That is Spooky's graph in miniature: its best node exp-019 had all five
        ideas in its lineage while weaker nodes such as exp-013 still had one.
        The third launch spends the one allowed retry of exp-003's idea on its
        parent (exp-004, a sibling): a move that stays with the best node.
        """
        self._two_independent_winners(fake_ai)
        _run(AutorunConfig(global_stall=99, max_rounds=1, compound=True, yes=True))
        _run(AutorunConfig(global_stall=99, max_rounds=1, compound=True, yes=True))
        assert fake_ai.parents_seen == [None, None, "exp-002", "exp-002"]
        assert fake_ai.resynth_calls == 0

    def test_a_failed_merge_is_not_proposed_again_even_after_a_relaunch(
        self, fake_ai: FakeAI, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_ai.improvements = [5, 6, 0, 0]
        self._two_independent_winners(fake_ai)
        asked: list[tuple[str, str]] = []

        def refuse(conn: object, left: Experiment, right: Experiment, *args: object) -> str:
            asked.append((left.experiment_id, right.experiment_id))
            raise MergeNotPossibleError("both branches set IMPROVEMENT to different values")

        monkeypatch.setattr(engine, "author_merged_patch", refuse)
        config = AutorunConfig(global_stall=99, max_rounds=1, compound=False, merge=True, yes=True)
        _run(config)
        _run(config)  # unattended auto-run relaunches every few rounds

        assert asked == [("exp-002", "exp-001")]

    def test_an_exhausted_best_node_gets_new_ideas_instead_of_a_weaker_node(
        self, fake_ai: FakeAI
    ) -> None:
        fake_ai.improvements = [5, 6, 8, 7, 9]
        self._spooky_shape(fake_ai)
        messages: list[str] = []

        _run(
            AutorunConfig(global_stall=99, max_rounds=1, compound=True, yes=True),
            on_progress=messages.append,
        )

        # Before the fix the last round went back to exp-001 with hyp-002.
        assert fake_ai.parents_seen == [None, None, "exp-002", "exp-002", "exp-003"]
        assert fake_ai.resynth_calls == 1
        assert any("tried on the best node, exp-003" in m for m in messages)

    def test_a_node_that_got_no_new_ideas_is_not_asked_again_until_the_pool_changes(
        self, fake_ai: FakeAI, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Both later launches find exp-003 out of ideas while exp-001 still has a
        # move (a probe of hyp-002, then, since it won, one retry).
        fake_ai.improvements = [5, 6, 8, 7, 6, 6]
        self._spooky_shape(fake_ai)
        calls: list[int] = []

        def nothing_new(*args: object, **kwargs: object) -> list[str]:
            calls.append(1)
            return []

        monkeypatch.setattr(engine, "resynthesize_hypotheses", nothing_new)
        config = AutorunConfig(global_stall=99, max_rounds=1, compound=True, yes=True)
        _run(config)
        _run(config)

        assert len(calls) == 1
        # With no new idea for exp-003, each launch still runs a round below it.
        assert fake_ai.parents_seen[-2:] == ["exp-001", "exp-001"]

    def test_a_rejected_experiment_is_never_built_on(self, fake_ai: FakeAI) -> None:
        # exp-002 lands above the baseline but below its parent exp-001, so it
        # is rejected as worse than its parent. It used to keep its absolute
        # gain and stay expandable (Spooky's exp-004 got four children).
        fake_ai.improvements = [5, 3]

        _run(AutorunConfig(global_stall=99, max_rounds=2, compound=True, yes=True))

        with closing(open_project_db()) as conn:
            view = engine.build_graph_view(conn, 0.80, engine.MetricDirection.MAXIMIZE)
            child = get_experiment(conn, "exp-002")
        assert child is not None and child.status.value == "rejected"
        assert "exp-002" not in {node.node_id for node in view.nodes}

    def test_a_merge_is_shown_each_branch_s_whole_change_from_the_baseline(
        self, fake_ai: FakeAI
    ) -> None:
        # exp-003 is a child: its own patch edits the src/algo.py that exp-002
        # created, so on its own it does not apply at the baseline. That is the
        # diff the merge step used to hand the AI ("the two diffs target
        # different baseline revisions", on every Spooky merge of deep branches).
        fake_ai.improvements = [5, 6, 8, 7]
        self._spooky_shape(fake_ai)

        with closing(open_project_db()) as conn:
            deep = get_experiment(conn, "exp-003")
            shallow = get_experiment(conn, "exp-001")
            assert deep is not None and shallow is not None
            assert deep.parent_experiment_ids == ["exp-002"]
            deep_diff, shallow_diff = engine.branch_diffs_from_baseline(conn, deep, shallow)
            project = get_project(conn)
            assert project is not None and project.repository.path is not None
            repo = Path(project.repository.path)

        assert "+IMPROVEMENT = 8" in deep_diff and "new file mode" in deep_diff
        assert "+IMPROVEMENT = 5" in shallow_diff
        for name, text in (("own", deep.patch_text), ("whole", deep_diff)):
            (repo / f".rf-{name}.patch").write_text(text, encoding="utf-8")
        check = ["git", "-C", str(repo), "apply", "--check"]
        assert subprocess.run([*check, ".rf-own.patch"], capture_output=True).returncode != 0
        assert subprocess.run([*check, ".rf-whole.patch"], capture_output=True).returncode == 0
        # The scratch worktree is gone afterwards.
        assert engine.MERGE_DIFF_WORKTREE not in WorktreeManager(repo).list_names()
