"""`researchforge demo`: the five-minute quickstart, offline, through the real funnel."""

from __future__ import annotations

import json
import subprocess
import tomllib
from pathlib import Path

import pytest
from typer.testing import CliRunner

from researchforge import __version__, demo
from researchforge.cli import app
from researchforge.config import registry
from researchforge.config.registry import find_temporary_demos
from researchforge.execution.experiments import RunSummary
from researchforge.experiments import cli as experiments_cli
from researchforge.utils import star_prompt

ROOT = Path(__file__).parent.parent.parent


def test_the_demo_runs_the_whole_funnel(cli_runner: CliRunner, tmp_path: Path) -> None:
    target = tmp_path / "researchforge-demo"

    result = cli_runner.invoke(app, ["demo", str(target)])

    assert result.exit_code == 0, result.output
    out = result.output
    assert "Baseline (frozen)  f1 0.75 · p95 latency 72 ms" in out
    assert "✓ kept      Normalize case and punctuation: f1 0.90 (+0.15)" in out
    assert "✗ rejected  Read negations with bigrams" in out
    assert "p95_latency_ms (432.0 <= 200.0 is false)" in out  # broke the contract
    assert "✗ rejected  Stricter positive threshold" in out
    assert "0.5714 is 23.8% worse" in out
    # The steps ran quietly, so the one-time star line comes once, after the summary.
    assert out.count(star_prompt.REPO_URL + "\n") == 1
    assert out.index("✓ kept") < out.index("⭐")
    assert star_prompt.star_prompt_once() is None  # used up on this machine


def test_the_demo_leaves_a_real_project_to_keep_exploring(
    cli_runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "d"
    assert cli_runner.invoke(app, ["demo", str(target)]).exit_code == 0

    log = subprocess.run(
        ["git", "-C", str(target), "log", "--format=%s"], capture_output=True, text=True, check=True
    )
    assert log.stdout.strip() == "Baseline: keyword sentiment classifier"
    status = subprocess.run(
        ["git", "-C", str(target), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert status.stdout == ""  # the experiments never touched the checkout

    # The next steps the demo prints work from the demo folder.
    monkeypatch.chdir(target)
    validate = cli_runner.invoke(app, ["validate", "run-001", "--yes"])
    assert validate.exit_code == 0, validate.output
    assert "exp-001: validated" in validate.output
    report = json.loads(cli_runner.invoke(app, ["results", "show", "run-001", "--json"]).output)
    assert [r["experiment_id"] for r in report["candidates"]] == ["exp-001"]


def test_the_dashboard_finds_a_demo_left_in_a_temporary_folder(
    cli_runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # K-1: `cd $(mktemp -d) && researchforge demo`, then the dashboard opened from any
    # other folder was empty. Temporary folders are never registered, and the demo
    # writes nothing outside its own folder, so the demo leaves a marker inside it.
    from researchforge.kaggle import dashboard_state

    temp = tmp_path / "T"  # stands in for the system's temporary folder
    target = temp / "tmp.k1" / "researchforge-demo"
    assert cli_runner.invoke(app, ["demo", str(target)]).exit_code == 0
    marker = json.loads((target / ".researchforge" / registry.DEMO_MARKER).read_text())
    assert marker["version"] == __version__
    assert registry.load_registry() == []  # still nothing written outside the folder

    monkeypatch.setattr(registry, "temporary_bases", lambda: [temp.resolve()])
    monkeypatch.setattr(registry, "find_temporary_demos", find_temporary_demos)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    state = dashboard_state.build_state(elsewhere)

    [project] = state["projects"]
    assert project["location"] == str(target.resolve())
    assert project["temp_demo"] is True
    assert len(project["experiments"]) == 3
    [note] = [i for i in project["issues"] if "temporary folder" in i["message"]]
    assert str(target.resolve()) in note["message"]
    assert note["hint"] == "For a demo that stays: researchforge demo ~/researchforge-demo"
    assert state["discovery"]["temp_demos"] == [str(target.resolve())]


def test_an_existing_folder_is_never_overwritten(cli_runner: CliRunner, tmp_path: Path) -> None:
    target = tmp_path / "mine"
    target.mkdir()
    (target / "notes.txt").write_text("keep me")

    result = cli_runner.invoke(app, ["demo", str(target)])

    assert result.exit_code == 1
    assert "already exists and is not empty" in result.output
    assert [p.name for p in target.iterdir()] == ["notes.txt"]


def test_a_failing_step_says_which(
    cli_runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = tmp_path / "template"
    broken.mkdir()
    for name in ("researchforge.example.yaml", "README.md"):
        (broken / name).write_text((demo.template_dir() / name).read_text())
    monkeypatch.setattr(demo, "template_dir", lambda: broken)  # no benchmark to run

    result = cli_runner.invoke(app, ["demo", str(tmp_path / "d")])

    assert result.exit_code == 1
    assert "The demo stopped: `researchforge baseline run --json` failed" in result.output


def test_the_wheel_ships_the_demo_repository() -> None:
    """PyPI installs have no examples/ folder: the wheel must carry it where demo looks."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    included = config["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    assert included["examples/simple-python"] == demo._PACKAGED
    # Never inside the package: an editable install would shadow it for mypy.
    assert not demo._PACKAGED.startswith("researchforge/")
    assert (ROOT / "examples" / "simple-python" / "benchmarks" / "evaluate.py").is_file()


def test_a_repository_run_that_beats_the_baseline_asks_for_a_star_once(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Before 0.4.11 only Kaggle rounds asked; repository projects never did."""
    win = RunSummary(
        run_id="run-001", counts={"promising": 1}, promising=["exp-001"], next_action=""
    )
    none = RunSummary(run_id="run-002", counts={"rejected": 2}, promising=[], next_action="")

    experiments_cli._emit_summary(none, json_output=True)
    assert star_prompt.REPO_URL not in capsys.readouterr().err

    # With --json a program reads the output: no ask, and the one-time ask isn't spent.
    experiments_cli._emit_summary(win, json_output=True)
    out, err = capsys.readouterr()
    assert json.loads(out)["promising"] == ["exp-001"]
    assert star_prompt.REPO_URL not in out + err

    experiments_cli._emit_summary(win, json_output=False)
    assert star_prompt.REPO_URL in capsys.readouterr().err

    experiments_cli._emit_summary(win, json_output=False)
    assert star_prompt.REPO_URL not in capsys.readouterr().err  # once per machine


def test_after_the_demo_the_next_step_is_to_validate_its_winner(
    cli_runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """videos chat, 4 Dec 2026: the dashboard's "What to do next" said
    `experiment run plan-001`, a step the demo had just done."""
    from contextlib import closing

    from researchforge.cli import _experiment_next_action
    from researchforge.storage.db import open_project_db

    target = tmp_path / "researchforge-demo"
    assert cli_runner.invoke(app, ["demo", str(target)]).exit_code == 0
    monkeypatch.chdir(target)
    with closing(open_project_db()) as conn:
        step = _experiment_next_action(conn)
    assert step.startswith("researchforge validate run-001")


def test_the_demo_leaves_the_users_claude_skills_alone(
    cli_runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """linkedin chat, 9 Dec 2026: a demo run in a throwaway venv upgraded ~/.claude/skills.
    The demo promises nothing outside its own folder."""
    from researchforge import cli as rf_cli

    monkeypatch.delenv("RESEARCHFORGE_NO_SKILL_REFRESH", raising=False)
    touched: list[str] = []
    monkeypatch.setattr(rf_cli, "_refresh_skills", lambda: touched.append("refresh"))
    monkeypatch.setattr(rf_cli, "_offer_skills_once", lambda: touched.append("offer"))

    assert cli_runner.invoke(app, ["demo", str(tmp_path / "d")]).exit_code == 0
    assert touched == []
    cli_runner.invoke(app, ["status"])  # any other command still keeps them current
    assert "refresh" in touched
