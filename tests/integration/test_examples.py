"""The examples/simple-python demo repo must survive the real funnel.

Pins the launch-demo behaviors: the normalize variant wins, the n-gram
variant is rejected on the latency constraint, and the broken variant fails
and is preserved — all through the actual CLI with the venv runner.
"""

import json
import shutil
import subprocess
from contextlib import closing
from pathlib import Path

import pytest
from typer.testing import CliRunner

from researchforge.cli import app

EXAMPLE = Path(__file__).parent.parent.parent / "examples" / "simple-python"

CONFIG_PATCH = '''\
diff --git a/src/config.py b/src/config.py
--- a/src/config.py
+++ b/src/config.py
@@ -1,4 +1,4 @@
 """Tunable classifier settings — experiments patch this file."""

-NORMALIZE = False
+NORMALIZE = True
 NGRAM_EXPANSION = False
'''

NGRAM_PATCH = '''\
diff --git a/src/config.py b/src/config.py
--- a/src/config.py
+++ b/src/config.py
@@ -1,4 +1,4 @@
 """Tunable classifier settings — experiments patch this file."""

 NORMALIZE = False
-NGRAM_EXPANSION = False
+NGRAM_EXPANSION = True
'''

BROKEN_PATCH = '''\
diff --git a/src/config.py b/src/config.py
--- a/src/config.py
+++ b/src/config.py
@@ -1,4 +1,4 @@
 """Tunable classifier settings — experiments patch this file."""

-NORMALIZE = False
+import missing_dependency_for_demo
 NGRAM_EXPANSION = False
'''


# Children of the normalize winner (written against its state), for judging
# against the parent: one adds code that never runs, one prints that it hit an
# error and carried on without its change, one is genuinely worse than its
# parent while still beating the baseline (f1 0.8571: baseline 0.75, parent 0.9).
NOOP_PATCH = """\
diff --git a/src/classifier.py b/src/classifier.py
--- a/src/classifier.py
+++ b/src/classifier.py
@@ -62,3 +62,7 @@ def cost_units(text: str) -> int:
     if config.NGRAM_EXPANSION:
         units += 2 * max(len(tokens) - 1, 0) * len(BIGRAMS)
     return units
+
+
+def _unused_helper() -> int:
+    return 0
"""

SWALLOWED_PATCH = """\
diff --git a/src/classifier.py b/src/classifier.py
--- a/src/classifier.py
+++ b/src/classifier.py
@@ -11,6 +11,11 @@ experiments can address by patching `src/config.py`:
 
 from src import config
 
+try:
+    raise MemoryError("CUDA out of memory while generating synthetic rows")
+except MemoryError as exc:
+    print(f"!!! synthetic rows FAILED ({exc}); continuing WITHOUT them")
+
 KEYWORDS = {
     "great": 2,
     "good": 1,
"""

WORSE_PATCH = """\
diff --git a/src/classifier.py b/src/classifier.py
--- a/src/classifier.py
+++ b/src/classifier.py
@@ -47,7 +47,7 @@ def score(text: str) -> int:
 
 
 def predict(text: str) -> str:
-    return "pos" if score(text) > 0 else "neg"
+    return "pos" if score(text) >= 0 else "neg"
 
 
 def cost_units(text: str) -> int:
"""


# predict() needs a score above 1: f1 falls back to exactly the baseline's 0.75.
FLAT_PATCH = """\
diff --git a/src/classifier.py b/src/classifier.py
--- a/src/classifier.py
+++ b/src/classifier.py
@@ -47,7 +47,7 @@ def score(text: str) -> int:
 
 
 def predict(text: str) -> str:
-    return "pos" if score(text) > 0 else "neg"
+    return "pos" if score(text) > 1 else "neg"
 
 
 def cost_units(text: str) -> int:
"""

# Crashes with a CUDA out-of-memory error the first time it runs, then works.
OOM_ONCE_PATCH = """\
diff --git a/src/classifier.py b/src/classifier.py
--- a/src/classifier.py
+++ b/src/classifier.py
@@ -11,6 +11,13 @@ experiments can address by patching `src/config.py`:
 
 from src import config
 
+import os as _os
+
+_MARK = "MARKER_PATH"
+if not _os.path.exists(_MARK):
+    open(_MARK, "w").close()
+    raise MemoryError("CUDA out of memory. Tried to allocate 20.00 MiB")
+
 KEYWORDS = {
     "great": 2,
     "good": 1,
"""


def _stage_plan(base: Path, entries: list[tuple[str, str]], parent: str | None = None) -> Path:
    staging = base / ".researchforge" / "experiments"
    patches = staging / "patches"
    patches.mkdir(parents=True, exist_ok=True)
    lines = ["hypothesis_id: hyp-001", "approach_summary: Demo variants.", "experiments:"]
    for key, patch_text in entries:
        (patches / f"{key}.patch").write_text(patch_text, encoding="utf-8")
        lines += [
            f"  - key: {key}",
            f"    title: Variant {key}",
            f"    change_summary: Demo variant {key}.",
            f"    patch_file: patches/{key}.patch",
        ]
        if parent is not None:
            lines.append(f"    parent: {parent}")
    plan = staging / "plan.yaml"
    plan.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return plan


@pytest.fixture
def example_project(cli_runner: CliRunner, isolated_project_dir: Path) -> Path:
    """examples/simple-python copied into a fresh git repo, contracted and baselined."""
    from researchforge.domain.hypothesis import Hypothesis, Level, NoveltyConfidence
    from researchforge.storage.db import open_project_db
    from researchforge.storage.hypothesis_repository import replace_hypotheses
    from researchforge.storage.project_repository import get_project

    repo = isolated_project_dir / "demo"
    shutil.copytree(EXAMPLE, repo, ignore=shutil.ignore_patterns("__pycache__", "artifacts"))
    subprocess.run(["git", "init", "-qb", "main"], cwd=repo, check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Demo"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "baseline"], check=True)

    create = cli_runner.invoke(
        app,
        [
            "project",
            "create",
            "--mode",
            "improve_repository",
            "--objective",
            "Improve sentiment classification F1 without exceeding the latency budget",
        ],
    )
    assert create.exit_code == 0, create.output
    assert cli_runner.invoke(app, ["repo", "scan", str(repo)]).exit_code == 0

    shutil.copy(repo / "researchforge.example.yaml", repo / "researchforge.yaml")
    approve = cli_runner.invoke(app, ["contract", "approve", "--yes"])
    assert approve.exit_code == 0, approve.output

    hypothesis = Hypothesis(
        hypothesis_id="hyp-001",
        title="Token normalization improves F1",
        claim="Normalizing case and punctuation recovers missed keywords.",
        rationale="The classifier only matches exact lowercase tokens.",
        feasibility=Level.HIGH,
        estimated_effort=Level.LOW,
        novelty_confidence=NoveltyConfidence.UNKNOWN,
        proposed_experiment="Toggle normalization and n-gram settings; benchmark.",
    )
    with closing(open_project_db()) as conn:
        project = get_project(conn)
        assert project is not None
        replace_hypotheses(conn, project.id, [hypothesis])

    baseline = cli_runner.invoke(app, ["baseline", "run", "--json"])
    assert baseline.exit_code == 0, baseline.output
    return repo


def test_demo_repo_through_the_funnel(
    cli_runner: CliRunner, example_project: Path, isolated_project_dir: Path
) -> None:
    plan = _stage_plan(
        isolated_project_dir,
        [
            ("normalize", CONFIG_PATCH),
            ("ngram", NGRAM_PATCH),
            ("broken", BROKEN_PATCH),
        ],
    )
    assert cli_runner.invoke(app, ["experiment", "import", str(plan)]).exit_code == 0
    assert cli_runner.invoke(app, ["experiment", "approve", "plan-001", "--yes"]).exit_code == 0
    run = cli_runner.invoke(app, ["experiment", "run", "plan-001"])
    assert run.exit_code == 0, run.output

    results = cli_runner.invoke(app, ["results", "show", "run-001", "--json"])
    assert results.exit_code == 0, results.output
    report = json.loads(results.output)

    candidates = {row["title"]: row for row in report["candidates"]}
    rejected = {row["title"]: row for row in report["rejected"]}

    winner = candidates["Variant normalize"]
    assert winner["primary_value"] == 0.9
    assert winner["primary_delta"] is not None and winner["primary_delta"] > 0

    ngram = rejected["Variant ngram"]
    assert ngram["status"] == "rejected"
    assert "p95_latency_ms" in (ngram["decision"] or {}).get("reason", "")

    broken = rejected["Variant broken"]
    assert broken["status"] in ("failed_execution", "failed_setup")

    validate = cli_runner.invoke(app, ["validate", "run-001", "--yes"])
    assert validate.exit_code == 0, validate.output

    ship = cli_runner.invoke(app, ["ship", "branch", "--yes", "--json"])
    assert ship.exit_code == 0, ship.output
    branch = json.loads(ship.output)["branch"]

    log = subprocess.run(
        ["git", "-C", str(example_project), "log", "--format=%s", branch],
        capture_output=True,
        text=True,
        check=True,
    )
    assert len(log.stdout.strip().splitlines()) == 2  # winning commit + baseline

    report_result = cli_runner.invoke(app, ["report", "build", "--json"])
    assert report_result.exit_code == 0, report_result.output
    text = Path(json.loads(report_result.output)["path"]).read_text(encoding="utf-8")
    assert "0.9" in text  # the winner's recorded f1
    assert "Variant ngram" in text  # the rejected variant is preserved


def test_children_are_judged_against_their_parent(
    cli_runner: CliRunner, example_project: Path, isolated_project_dir: Path
) -> None:
    """Bug B4 from the Spooky benchmark: children were judged against the
    baseline alone, so every child of a good parent was "promising", including
    ones whose change never ran, and the search built on them."""
    from contextlib import closing

    from researchforge.autorun.engine import build_graph_view, collect_attempts
    from researchforge.domain.contract import MetricDirection
    from researchforge.domain.experiment import DecisionFlag
    from researchforge.storage.db import open_project_db
    from researchforge.storage.experiment_repository import list_experiments

    def run_plan(plan_id: str, run_id: str) -> None:
        approve = cli_runner.invoke(app, ["experiment", "approve", plan_id, "--yes"])
        assert approve.exit_code == 0, approve.output
        run = cli_runner.invoke(app, ["experiment", "run", plan_id])
        assert run.exit_code == 0, run.output

    first = _stage_plan(isolated_project_dir, [("normalize", CONFIG_PATCH)])
    assert cli_runner.invoke(app, ["experiment", "import", str(first)]).exit_code == 0
    run_plan("plan-001", "run-001")

    children = _stage_plan(
        isolated_project_dir,
        [("noop", NOOP_PATCH), ("swallowed", SWALLOWED_PATCH), ("worse", WORSE_PATCH)],
        parent="exp-001",
    )
    imported = cli_runner.invoke(app, ["experiment", "import", str(children)])
    assert imported.exit_code == 0, imported.output
    run_plan("plan-002", "run-002")

    with closing(open_project_db()) as conn:
        by_title = {e.title: e for e in list_experiments(conn)}
        winner = by_title["Variant normalize"]
        assert winner.status.value == "promising"

        noop = by_title["Variant noop"]
        assert noop.status.value == "rejected"
        assert noop.decision is not None and noop.decision.flag is DecisionFlag.NO_EFFECT
        assert "exp-001" in noop.decision.reason

        swallowed = by_title["Variant swallowed"]
        assert swallowed.status.value == "rejected"
        assert swallowed.decision is not None
        assert swallowed.decision.flag is DecisionFlag.HIDDEN_ERROR
        assert "continuing WITHOUT" in swallowed.decision.reason

        worse = by_title["Variant worse"]
        assert worse.status.value == "rejected"
        assert worse.decision is not None
        assert worse.decision.flag is DecisionFlag.WORSE_THAN_PARENT
        assert "0.8571" in worse.decision.reason

        # The search builds only on the change it kept (B10: a rejected node
        # kept its absolute gain and was expanded, as Spooky's exp-004 was).
        view = build_graph_view(conn, 0.75, MetricDirection.MAXIMIZE)
        nodes = {node.node_id for node in view.nodes}
        assert winner.experiment_id in nodes
        assert worse.experiment_id not in nodes
        assert noop.experiment_id not in nodes
        assert swallowed.experiment_id not in nodes
        attempts, _ = collect_attempts(conn, 0.75, MetricDirection.MAXIMIZE)
        assert any(a.no_op for a in attempts)


def _run_with(isolated_project_dir: Path, plan_id: str, **kwargs: object) -> None:
    from contextlib import closing

    from researchforge.execution.experiments import execute_run, start_run
    from researchforge.storage.db import open_project_db

    with closing(open_project_db()) as conn:
        prep, run = start_run(conn, plan_id)
        execute_run(conn, prep, run, **kwargs)  # type: ignore[arg-type]


def test_a_plateau_cancels_the_rest_of_an_idea(
    cli_runner: CliRunner, example_project: Path, isolated_project_dir: Path
) -> None:
    """B7: one idea ran 3-4 variants for under 0.004 while the winner waited."""
    from contextlib import closing

    from researchforge.domain.experiment import DecisionFlag
    from researchforge.storage.db import open_project_db
    from researchforge.storage.experiment_repository import list_experiments

    plan = _stage_plan(
        isolated_project_dir,
        [("ngram", NGRAM_PATCH), ("flat", FLAT_PATCH), ("normalize", CONFIG_PATCH)],
    )
    assert cli_runner.invoke(app, ["experiment", "import", str(plan)]).exit_code == 0
    assert cli_runner.invoke(app, ["experiment", "approve", "plan-001", "--yes"]).exit_code == 0
    _run_with(isolated_project_dir, "plan-001", plateau=2)

    with closing(open_project_db()) as conn:
        by_title = {e.title: e for e in list_experiments(conn)}
    assert by_title["Variant ngram"].status.value == "rejected"
    assert by_title["Variant flat"].status.value == "rejected"  # worse at screening
    skipped = by_title["Variant normalize"]
    assert skipped.status.value == "cancelled"
    assert skipped.decision is not None and skipped.decision.flag is DecisionFlag.PLATEAU


def test_a_machine_failure_is_retried_once_and_not_held_against_the_idea(
    cli_runner: CliRunner,
    example_project: Path,
    isolated_project_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B7: two 35-second OOM crashes parked the winning idea on Spooky."""
    from contextlib import closing

    from researchforge.execution import experiments as experiments_module
    from researchforge.storage.db import open_project_db
    from researchforge.storage.experiment_repository import list_executions, list_experiments

    monkeypatch.setattr(experiments_module, "INFRA_RETRY_PAUSE_SECONDS", 0.0)
    marker = tmp_path / "oom-once"
    staging = isolated_project_dir / ".researchforge" / "experiments"
    (staging / "patches").mkdir(parents=True, exist_ok=True)
    (staging / "patches" / "oom.patch").write_text(
        CONFIG_PATCH + OOM_ONCE_PATCH.replace("MARKER_PATH", str(marker))
    )
    (staging / "plan.yaml").write_text(
        "hypothesis_id: hyp-001\n"
        "approach_summary: Demo variants.\n"
        "experiments:\n"
        "  - key: oom\n"
        "    title: Variant oom\n"
        "    change_summary: Normalize; the first run hits a CUDA OOM.\n"
        "    patch_file: patches/oom.patch\n"
    )
    imported = cli_runner.invoke(app, ["experiment", "import", str(staging / "plan.yaml")])
    assert imported.exit_code == 0, imported.output
    assert cli_runner.invoke(app, ["experiment", "approve", "plan-001", "--yes"]).exit_code == 0
    _run_with(isolated_project_dir, "plan-001")

    with closing(open_project_db()) as conn:
        (experiment,) = list_experiments(conn)
        executions = list_executions(conn)
    # The first stage crashed on the OOM, was retried as it was, and the run went on.
    first_stage = [
        e.status.value for e in executions if e.benchmark_stage is executions[0].benchmark_stage
    ]
    assert first_stage == ["failed_execution", "succeeded"]
    assert executions[-1].benchmark_stage.value == "full"
    assert executions[-1].status.value == "succeeded"
    assert experiment.status.value == "promising"
    assert marker.exists()
