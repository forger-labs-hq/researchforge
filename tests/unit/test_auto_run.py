"""Auto-run: off by default, gated, three drivers, and a child that records what happened."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest
from typer.testing import CliRunner

from researchforge.kaggle import auto_run as ar
from researchforge.kaggle import control, dashboard_state, sensors
from researchforge.kaggle import launch_ledger as ll

SLUG = "comp"


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.delenv("RESEARCHFORGE_OVERNIGHT_DIR", raising=False)
    monkeypatch.delenv("RESEARCHFORGE_SCAN_ROOTS", raising=False)
    monkeypatch.setenv("RESEARCHFORGE_NO_DASHBOARD", "1")
    # The suite may itself run inside Claude Code or Cursor; none of that may leak in.
    for key in (
        *ar.BYOK_KEYS,
        "RESEARCHFORGE_LLM",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "CURSOR_API_KEY",
        "CLAUDECODE",
        "CLAUDE_CODE_EXECPATH",
        "AI_AGENT",
        "CURSOR_AGENT",
        "CURSOR_TRACE_ID",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(ar.shutil, "which", lambda name: None)
    dashboard_state._LAUNCHD_CACHE.clear()
    dashboard_state._READY_CACHE.clear()
    return home


def _project(root: Path, *, ideas: int = 2) -> Path:
    from researchforge.kaggle.experiment_loop import OvernightExperimentLoop

    d = root / f".overnight_{SLUG}"
    d.mkdir(parents=True)
    contract = {"objective": {"primary_metric": {"name": "score", "direction": "maximize"}}}
    (d / "overnight_setup.json").write_text(
        json.dumps({"competition_slug": SLUG, "selected_gpu": "cpu", "contract": contract})
    )
    pool = [{"idea": f"idea {i}", "source": "user"} for i in range(ideas)]
    (d / "pending_hypotheses.json").write_text(json.dumps(pool))
    loop = OvernightExperimentLoop.__new__(OvernightExperimentLoop)
    loop.db_path = d / "experiment_log.db"
    loop._init_database()
    return d


def _env_file(home: Path, text: str, mode: int = 0o600) -> Path:
    path = home / ".config" / "researchforge" / "auto_run.env"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(mode)
    return path


def _fake_cli(tmp_path: Path, body: str) -> str:
    path = tmp_path / "fake-agent"
    path.write_text(f"#!{sys.executable}\n{body}\n")
    path.chmod(0o755)
    return str(path)


class TestOptIn:
    def test_off_by_default_and_toggled_like_any_sensor(self, tmp_path: Path) -> None:
        d = _project(tmp_path)
        cfg = sensors.load_config(d, SLUG)
        assert not sensors.is_enabled(cfg, ar.SENSOR)
        assert sensors.is_enabled(cfg, "kernel_watcher_sensor")
        sensors.set_enabled(d, SLUG, ar.SENSOR, True)
        assert sensors.is_enabled(sensors.load_config(d, SLUG), ar.SENSOR)
        sensors.set_enabled(d, SLUG, ar.SENSOR, False)
        assert not sensors.is_enabled(sensors.load_config(d, SLUG), ar.SENSOR)

    def test_dashboard_shows_it_off_with_its_settings(self, tmp_path: Path) -> None:
        d = _project(tmp_path)
        p = next(p for p in dashboard_state.build_state(tmp_path)["projects"])
        row = next(x for x in p["overnight"]["sensors"]["items"] if x["name"] == ar.SENSOR)
        assert row["enabled"] is False
        view = p["overnight"]["auto_run"]
        assert view["enabled"] is False and view["config"]["driver"] == "claude"
        assert view["gates"] == [] and view["readiness"]["ready"] is False
        assert str(d.parent) in str(Path(view["log"]).parent.parent)


class TestGates:
    def test_each_gate_blocks_and_says_why(self, tmp_path: Path) -> None:
        d = _project(tmp_path)
        cfg = ar.AutoRunConfig(max_rounds_per_day=1)
        assert ar.gates(d, cfg) == []

        control.pause(d, "checking")
        (why,) = ar.gates(d, cfg)
        # Why it is paused, and how to resume: a bare "paused" left people stuck.
        assert why.startswith("the loop is paused (checking)")
        assert "Resume" in why and f"researchforge kaggle resume {d.name[11:]}" in why
        control.resume(d)

        control.request_interaction(d, "Use external data?")  # blocks nothing
        assert ar.gates(d, cfg) == []
        control.request_interaction(d, "Which n range first?", holds_loop=True)
        assert any("on hold" in g for g in ar.gates(d, cfg))

    def test_running_round_empty_pool_daily_limit_and_no_setup(self, tmp_path: Path) -> None:
        d = _project(tmp_path, ideas=0)
        cfg = ar.AutoRunConfig(max_rounds_per_day=1)
        (d / "execute_round.lock").write_text(json.dumps({"pid": os.getpid()}))  # alive
        with closing(sqlite3.connect(d / "experiment_log.db")) as c, c:
            c.execute(
                "INSERT INTO experiments (round_num, patch_description, patch_code, started_at) "
                "VALUES (1, 'a', '', datetime('now', 'localtime'))"
            )
        blockers = ar.gates(d, cfg)
        assert "a round is already running" in blockers
        assert "no untested ideas in the pool" in blockers
        assert any("daily limit of 1" in g for g in blockers)
        assert ar.gates(tmp_path / "nothing", cfg)[0].startswith("setup not done")

    def test_a_weekly_gpu_quota_refusal_stops_launches_until_the_reset(
        self, tmp_path: Path
    ) -> None:
        """2-3 Dec 2026: after Kaggle refused R195 for the weekly GPU quota, every
        launch started a Claude session that read the project and stopped: about
        $3 on Name That LLM for 0 rounds. The gate stops the launch instead."""
        d = _project(tmp_path)
        setup = json.loads((d / "overnight_setup.json").read_text())
        (d / "overnight_setup.json").write_text(json.dumps({**setup, "selected_gpu": "kaggle_gpu"}))
        cfg = ar.AutoRunConfig()
        assert ar.gates(d, cfg) == []
        with closing(sqlite3.connect(d / "experiment_log.db")) as c, c:
            c.execute(
                "INSERT INTO experiments (round_num, patch_description, patch_code, "
                "rejected_reason, started_at, completed_at) VALUES (195, 'r', '', ?, "
                "datetime('now', 'localtime'), datetime('now', 'localtime'))",
                (
                    "Push failed: Kaggle refused the push of justforgags/rf-name-that-llm-"
                    "5f19dd99, so no notebook was created: Maximum weekly GPU quota of 60.00 "
                    "hours reached.",
                ),
            )
        blockers = ar.gates(d, cfg)
        assert any("weekly GPU quota" in g and "R195" in g for g in blockers)
        (d / "overnight_setup.json").write_text(json.dumps({**setup, "selected_gpu": "cpu"}))
        assert not any("weekly GPU quota" in g for g in ar.gates(d, cfg))

    def test_an_ended_competition_and_full_gpu_sessions_stop_launches(self, tmp_path: Path) -> None:
        d = _project(tmp_path)
        setup = json.loads((d / "overnight_setup.json").read_text())
        (d / "overnight_setup.json").write_text(json.dumps({**setup, "selected_gpu": "kaggle_gpu"}))
        cfg = ar.AutoRunConfig()
        assert ar.gates(d, cfg) == []
        with closing(sqlite3.connect(d / "experiment_log.db")) as c, c:
            c.execute(
                "INSERT INTO experiments (round_num, patch_description, patch_code, "
                "rejected_reason, started_at, completed_at) VALUES (174, 'r', '', ?, "
                "datetime('now', 'localtime'), datetime('now', 'localtime'))",
                ("Push failed: … Maximum batch GPU session count of 2 reached.",),
            )
        assert any("GPU sessions are all in use" in g for g in ar.gates(d, cfg))
        (d / "competition_metadata.json").write_text(json.dumps({"deadline": "2026-12-02 23:59"}))
        assert any(g.startswith("the competition ended") for g in ar.gates(d, cfg))


class TestDrivers:
    def test_keys_come_only_from_a_private_env_file(self, _isolated_home: Path) -> None:
        byok = ar.AutoRunConfig(driver="byok")
        assert not ar.readiness(byok).ready
        path = _env_file(_isolated_home, "export ANTHROPIC_API_KEY='sk-test'\n", mode=0o644)
        loose = ar.readiness(byok)
        assert not loose.ready and "chmod 600" in loose.fix
        path.chmod(0o600)
        ready = ar.readiness(byok)
        assert ready.ready and "ANTHROPIC_API_KEY" in ready.detail and "sk-test" not in ready.detail

    def test_claude_needs_a_sign_in_or_token(self, tmp_path: Path, _isolated_home: Path) -> None:
        signed_out = _fake_cli(tmp_path, "print('{\"loggedIn\": false}')")
        cfg = ar.AutoRunConfig(driver="claude", cli_path=signed_out)
        r = ar.readiness(cfg)
        assert not r.ready and "driver-login claude" in r.fix and r.binary == signed_out
        _env_file(_isolated_home, "CLAUDE_CODE_OAUTH_TOKEN=tok\n")
        assert ar.readiness(cfg).ready
        assert not ar.readiness(ar.AutoRunConfig(driver="cursor")).ready  # not installed

    def test_commands_stay_inside_the_loop(self, tmp_path: Path) -> None:
        d = _project(tmp_path)
        claude = ar.build_command(d, SLUG, ar.AutoRunConfig(driver="claude", rounds_per_launch=3))
        assert claude[1] == "-p" and "at most 3 round(s)" in claude[2]
        assert "Never submit to Kaggle" in claude[2]
        assert claude[claude.index("--permission-mode") + 1] == "dontAsk"
        assert "Bash(researchforge kaggle:*)" in claude and "Bash" not in claude
        assert "Edit(./**)" in claude and not any(a.startswith("Write(") for a in claude)
        assert f"researchforge kaggle ask {SLUG}" in claude[2] and "--blocks" in claude[2]
        cursor = ar.build_command(d, SLUG, ar.AutoRunConfig(driver="cursor", model="m"))
        assert cursor[1] == "-p" and cursor[-2:] == ["--model", "m"]
        byok = ar.build_command(d, SLUG, ar.AutoRunConfig(driver="byok", rounds_per_launch=4))
        assert byok[-4:] == ["run", SLUG, "--rounds", "4"]


class TestLaunches:
    def test_sensor_skips_with_reasons_then_launches(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        d = _project(tmp_path, ideas=0)
        assert ar.sensor_check(d, SLUG) == ("skipped", "no untested ideas in the pool")

        d2 = _project(tmp_path / "b")
        status, detail = ar.sensor_check(d2, SLUG)  # waiting on the person, not an error
        assert status == "skipped" and detail.startswith("waiting for the claude driver")

        started: list[str] = []
        monkeypatch.setattr(ar, "readiness", lambda cfg: ar.Readiness(True, "ok"))
        monkeypatch.setattr(
            ar, "launch", lambda art, slug, cfg: started.append(slug) or {"pid": 42}
        )
        status, detail = ar.sensor_check(d2, SLUG)
        assert status == "ok" and "pid 42" in detail and started == [SLUG]

    def test_child_runs_the_driver_and_records_rounds(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        d = _project(tmp_path)
        agent = _fake_cli(
            tmp_path,
            "import os, sqlite3, shutil\n"
            "assert os.environ['RESEARCHFORGE_AUTO_RUN'] == '1'\n"
            "assert shutil.which('researchforge')\n"
            f"c = sqlite3.connect({str(d / 'experiment_log.db')!r})\n"
            'c.execute("INSERT INTO experiments (round_num, patch_description, patch_code) '
            "VALUES (1, 'r', '')\")\n"
            "c.commit()",
        )
        ar.AutoRunConfig(driver="claude", cli_path=agent).save(d)
        sent: list[str] = []
        monkeypatch.setattr(control, "notify", lambda art, cat, msg, **k: sent.append(msg))
        assert ar.run_child(d, SLUG) == 0
        last = ar.load_state(d)["last"]
        assert last["status"] == "finished" and last["rounds_run"] == 1
        assert sent and "1 round(s) ran" in sent[0]

    def test_a_claude_launch_logs_its_reply_and_meters_every_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        d = _project(tmp_path)
        reply = {"result": "I ran 2 rounds.", "is_error": False, "modelUsage": _MODELS}
        agent = _fake_cli(tmp_path, f"print({json.dumps(reply)!r})")
        assert "json" in ar.build_command(d, SLUG, ar.AutoRunConfig(driver="claude"))
        ar.AutoRunConfig(driver="claude", cli_path=agent).save(d)
        monkeypatch.setattr(control, "notify", lambda *a, **k: True)
        with (d / ar.LOG_FILE).open("a") as log:
            monkeypatch.setattr(sys, "stdout", log)
            assert ar.run_child(d, SLUG) == 0
        text = (d / ar.LOG_FILE).read_text()
        assert "I ran 2 rounds." in text and '"modelUsage"' not in text  # the words, not JSON
        rows = [json.loads(ln) for ln in (d / "token_usage.jsonl").read_text().splitlines()]
        assert {r["model"] for r in rows} == {"claude-opus-5-5", "claude-haiku-5-5"}
        assert all(r["purpose"] == "auto_run" for r in rows)
        opus = next(r for r in rows if r["model"] == "claude-opus-5-5")
        assert opus["input_tokens"] == 1914 and opus["cache_write_tokens"] == 1912
        assert ar.load_state(d)["last"]["cost_usd"] == pytest.approx(0.02)

    def test_a_launch_past_its_limit_is_stopped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        d = _project(tmp_path)
        agent = _fake_cli(tmp_path, "import time\ntime.sleep(60)")
        cfg = ar.AutoRunConfig(driver="claude", cli_path=agent)
        cfg.max_minutes = 0.02  # type: ignore[assignment]  # 1.2 s, below the saved minimum
        monkeypatch.setattr(ar.AutoRunConfig, "load", classmethod(lambda cls, art: cfg))
        monkeypatch.setattr(control, "notify", lambda *a, **k: True)
        assert ar.run_child(d, SLUG) == 1
        assert ar.load_state(d)["last"]["status"] == "timed_out"


def test_cli_configures_reports_and_refuses_to_start_when_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from researchforge.cli import app

    d = _project(tmp_path)
    monkeypatch.chdir(tmp_path)
    out = CliRunner().invoke(
        app, ["kaggle", "auto-run", SLUG, "--driver", "byok", "--rounds", "50", "--on"]
    )
    assert out.exit_code == 0, out.output
    assert "Auto-run: ON · driver byok · 20 round(s)" in out.output  # clamped
    assert "NOT READY" in out.output and "Gates:   all clear" in out.output
    assert json.loads((d / ar.CONFIG_FILE).read_text())["driver"] == "byok"

    assert CliRunner().invoke(app, ["kaggle", "auto-run", SLUG, "--driver", "gpt"]).exit_code == 1
    refused = CliRunner().invoke(app, ["kaggle", "auto-run", SLUG, "--now"])
    assert refused.exit_code == 1 and ar.load_state(d) == {}


class TestDetection:
    def test_the_host_agent_is_read_from_its_own_markers(self) -> None:
        assert ar.detect_host({"CLAUDECODE": "1"})[0] == "claude"
        assert ar.detect_host({"AI_AGENT": "claude-code_2-1-309_agent"})[0] == "claude"
        assert ar.detect_host({"CURSOR_AGENT": "1"})[0] == "cursor"
        assert ar.detect_host({"CURSOR_TRACE_ID": "x"})[0] == "cursor"
        assert ar.detect_host({"TERM_PROGRAM": "Apple_Terminal"}) == ("", "")

    def test_the_driver_follows_how_setup_runs_the_project(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        d = _project(tmp_path)
        setup_path = d / "overnight_setup.json"
        setup = json.loads(setup_path.read_text())
        monkeypatch.setattr(ar, "detect_host", lambda env=None: ("cursor", "in Cursor"))
        assert ar.suggested_driver(d)[0] == "cursor"  # nothing recorded: the agent running now

        setup["agent_host"] = "claude"
        setup_path.write_text(json.dumps(setup))
        assert ar.suggested_driver(d) == ("claude", "setup ran inside Claude Code")
        assert ar.AutoRunConfig.load(d).driver == "claude"  # first use takes the suggestion

        setup["ai_provider_mode"] = "gemini"
        setup_path.write_text(json.dumps(setup))
        assert ar.suggested_driver(d)[0] == "byok"  # a headless project keeps its key

        ar.AutoRunConfig(driver="cursor").save(d)
        assert ar.AutoRunConfig.load(d).driver == "cursor"  # a saved choice is kept

    def test_the_running_claude_binary_is_used_first(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        running = _fake_cli(tmp_path, "")
        monkeypatch.setenv("CLAUDE_CODE_EXECPATH", running)
        assert ar.find_binary("claude") == running

    def test_turning_on_without_a_driver_saves_the_detected_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from researchforge.cli import app

        d = _project(tmp_path)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(ar, "detect_host", lambda env=None: ("cursor", "in Cursor"))
        out = CliRunner().invoke(app, ["kaggle", "auto-run", SLUG, "--on"])
        assert out.exit_code == 0, out.output
        assert "driver cursor" in out.output and "matches how this project runs" in out.output
        assert json.loads((d / ar.CONFIG_FILE).read_text())["driver"] == "cursor"


class TestKeys:
    def test_stored_keys_replace_old_values_and_stay_private(self, _isolated_home: Path) -> None:
        path = ar.store_key("ANTHROPIC_API_KEY", "one")
        ar.store_key("CLAUDE_CODE_OAUTH_TOKEN", "tok")
        ar.store_key("ANTHROPIC_API_KEY", "two")
        assert path.stat().st_mode & 0o777 == 0o600
        values, problem = ar.load_env_file()
        assert problem == "" and values == {
            "CLAUDE_CODE_OAUTH_TOKEN": "tok",
            "ANTHROPIC_API_KEY": "two",
        }
        with pytest.raises(ValueError):
            ar.store_key("PATH", "/tmp")

    def test_the_key_command_needs_a_person_at_a_terminal(self) -> None:
        from researchforge.cli import app

        out = CliRunner().invoke(app, ["kaggle", "auto-run-key", "ANTHROPIC_API_KEY"], input="sk\n")
        assert out.exit_code == 1 and "own terminal" in out.output
        assert not ar.env_file().exists()


def _claude_json(tmp_path: Path, result: str = "IDEAS", code: int = 0) -> str:
    payload = json.dumps(
        {"result": result, "is_error": False, "usage": {"input_tokens": 120, "output_tokens": 30}}
    )
    return _fake_cli(
        tmp_path,
        "import sys\n"
        "assert '--tools' in sys.argv and sys.argv[sys.argv.index('--tools') + 1] == ''\n"
        f"print({payload!r})\nsys.exit({code})",
    )


class TestSwitching:
    def test_switching_updates_the_driver_and_the_setup_together(self, tmp_path: Path) -> None:
        d = _project(tmp_path)
        ar.set_driver(d, "claude", model="opus")
        cfg = ar.set_driver(d, "cursor", route_sensors=False)
        assert (cfg.driver, cfg.model, cfg.route_sensors) == ("cursor", "", False)
        setup = json.loads((d / "overnight_setup.json").read_text())
        assert setup["agent_host"] == "cursor" and setup["ai_provider_mode"] == "claude_code"
        with pytest.raises(ValueError):
            ar.set_driver(d, "gpt")
        assert ar.setup_steps("byok")[0].endswith("researchforge kaggle driver-login byok")

    def test_the_driver_command_shows_the_steps_for_the_new_driver(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from researchforge.cli import app

        d = _project(tmp_path)
        monkeypatch.chdir(tmp_path)
        out = CliRunner().invoke(app, ["kaggle", "driver", SLUG, "cursor"])
        assert out.exit_code == 0, out.output
        assert "Driver: Cursor agent" in out.output and "driver-login cursor" in out.output
        assert ar.AutoRunConfig.load(d).driver == "cursor"
        assert CliRunner().invoke(app, ["kaggle", "driver", SLUG, "gpt"]).exit_code == 1


class TestSensorsUseTheDriver:
    def test_sensor_calls_go_through_a_ready_agent_and_are_metered(
        self, tmp_path: Path, _isolated_home: Path
    ) -> None:
        d = _project(tmp_path)
        ar.set_driver(d, "claude")
        cfg = ar.AutoRunConfig.load(d)
        cfg.cli_path = _claude_json(tmp_path)
        cfg.save(d)
        _env_file(_isolated_home, "CLAUDE_CODE_OAUTH_TOKEN=tok\n")
        provider = ar.project_provider(d, "kernel_ideas")
        assert provider is not None and provider.name == "claude-cli/default"
        assert provider.generate("sys", "extract ideas") == "IDEAS"
        logged = [json.loads(ln) for ln in (d / "token_usage.jsonl").read_text().splitlines()]
        assert logged[-1]["purpose"] == "kernel_ideas" and logged[-1]["input_tokens"] == 120
        # Proposals for the API-key loop never use the agent.
        assert ar.project_provider(d, "proposal", sensor=False) is None

    def test_not_routed_when_off_or_inside_the_same_agent(
        self, tmp_path: Path, _isolated_home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        d = _project(tmp_path)
        cfg = ar.set_driver(d, "claude")
        cfg.cli_path = _claude_json(tmp_path)
        cfg.save(d)
        _env_file(_isolated_home, "CLAUDE_CODE_OAUTH_TOKEN=tok\n")
        monkeypatch.setenv("CLAUDECODE", "1")  # a chat or a launch: the agent does it itself
        assert ar.project_provider(d, "resynthesize") is None
        monkeypatch.delenv("CLAUDECODE")
        ar.set_driver(d, "claude", route_sensors=False)
        assert ar.project_provider(d, "resynthesize") is None

    def test_a_failing_agent_call_raises(self, tmp_path: Path) -> None:
        agent = ar.AgentCLIProvider("claude", _claude_json(tmp_path, code=3))
        with pytest.raises(RuntimeError, match="exited 3"):
            agent.generate("s", "u")

    def test_a_prompt_starting_with_a_dash_is_sent_on_stdin_and_cached_tokens_count(
        self, tmp_path: Path
    ) -> None:
        from researchforge.ai.usage import recording

        reply = {"result": "[]", "is_error": False, "total_cost_usd": 0.017, "modelUsage": _MODELS}
        agent = ar.AgentCLIProvider(
            "claude",
            _fake_cli(
                tmp_path,
                "import sys\n"
                "assert not any(a.startswith('- ') for a in sys.argv), sys.argv\n"
                "assert sys.stdin.read() == '- Fast GBDT (by a)'\n"
                f"print({json.dumps(reply)!r})",
            ),
        )
        with recording() as ledger:
            assert agent.generate("sys", "- Fast GBDT (by a)") == "[]"
        call = ledger.calls[0]
        assert call.model == "claude-opus-5-5"  # the model that answered, not "default"
        assert call.usage.input_tokens == 2 + 1912 + 100 and call.usage.output_tokens == 85 + 9
        assert call.usage.cache_read_tokens == 100 and call.usage.cost_usd == pytest.approx(0.02)


_MODELS = {
    "claude-opus-5-5": {
        "inputTokens": 2,
        "outputTokens": 85,
        "cacheReadInputTokens": 0,
        "cacheCreationInputTokens": 1912,
        "costUSD": 0.017,
    },
    "claude-haiku-5-5": {
        "inputTokens": 0,
        "outputTokens": 9,
        "cacheReadInputTokens": 100,
        "costUSD": 0.003,
    },
}


class TestRoundsAndStopping:
    def test_each_round_records_its_driver_and_the_runs_view_shows_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        d = _project(tmp_path)
        monkeypatch.setenv("RESEARCHFORGE_DRIVER", "cursor")
        monkeypatch.setenv("RESEARCHFORGE_AUTO_RUN", "1")
        assert ar.record_round_driver(d, 1) == "cursor"
        monkeypatch.delenv("RESEARCHFORGE_DRIVER")
        monkeypatch.delenv("RESEARCHFORGE_AUTO_RUN")
        assert ar.record_round_driver(d, 2, "byok") == "byok"
        assert ar.record_round_driver(d, 3) == "manual"
        with closing(sqlite3.connect(d / "experiment_log.db")) as c, c:
            c.execute(
                "INSERT INTO experiments (round_num, patch_description, patch_code) "
                "VALUES (1, 'a', ''), (2, 'b', '')"
            )
        p = next(p for p in dashboard_state.build_state(tmp_path)["projects"])
        runs = {e["num"]: (e["driver"], e["auto_run"]) for e in p["experiments"]}
        assert runs == {1: ("cursor", True), 2: ("byok", False)}

    def test_a_running_launch_can_be_stopped(
        self, tmp_path: Path, _isolated_home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import time

        d = _project(tmp_path)
        monkeypatch.setenv("HOME", str(_isolated_home))  # the child process's home too
        cfg = ar.AutoRunConfig(
            driver="claude", cli_path=_fake_cli(tmp_path, "import time\ntime.sleep(120)")
        )
        cfg.save(d)
        rec = ar.launch(d, SLUG, cfg)
        deadline = time.time() + 20
        while time.time() < deadline and not (d / ar.LOG_FILE).read_text():
            time.sleep(0.2)
        time.sleep(0.5)  # the child has started its driver
        assert ar.stop_launch(d)["pid"] == rec["pid"]
        while time.time() < deadline and ar.load_state(d).get("current"):
            time.sleep(0.2)
        last = ar.load_state(d)["last"]
        assert last["status"] == "stopped" and ar.stop_launch(d) is None

    def test_the_dashboard_offers_every_driver_with_its_steps(self, tmp_path: Path) -> None:
        d = _project(tmp_path)
        (d / "monitor_state.json").write_text(
            json.dumps(
                {
                    "sensors": {
                        ar.SENSOR: {"status": "disabled", "last_run_at": "2026-11-06T10:00:00"}
                    }
                }
            )
        )
        sensors.set_enabled(d, SLUG, ar.SENSOR, True)
        p = next(p for p in dashboard_state.build_state(tmp_path)["projects"])
        view = p["overnight"]["auto_run"]
        assert set(view["drivers"]) == {"claude", "cursor", "byok"}
        assert all(v["steps"] for v in view["drivers"].values())
        row = next(x for x in p["overnight"]["sensors"]["items"] if x["name"] == ar.SENSOR)
        assert row["status"] == "pending" and "next monitor cycle" in row["detail"]


def test_driver_login_needs_a_person_at_a_terminal() -> None:
    from researchforge.cli import app

    out = CliRunner().invoke(app, ["kaggle", "driver-login", "claude"], input="tok\n")
    assert out.exit_code == 1 and "own terminal" in out.output
    assert CliRunner().invoke(app, ["kaggle", "driver-login", "gpt"]).exit_code == 1
    assert not ar.env_file().exists()


def test_every_driver_names_one_copy_paste_command() -> None:
    for name in ar.DRIVERS:
        assert any(
            f"researchforge kaggle driver-login {name}" in step for step in ar.setup_steps(name)
        )


class TestUsageLimits:
    def test_the_reset_time_is_read_from_the_message(self) -> None:
        from datetime import datetime

        now = datetime(2026, 11, 8, 18, 6)
        msg, until = ar.usage_limit_in(
            "You've hit your weekly limit · resets 5:30am (Asia/Calcutta)", now
        ) or ("", now)
        assert "weekly limit" in msg and until == datetime(2026, 11, 9, 5, 30)
        assert ar.usage_limit_in("Error: rate limit exceeded", now)[1] > now  # type: ignore[index]
        assert ar.usage_limit_in("Round 6 finished", now) is None

    def test_a_limited_launch_pauses_auto_run_instead_of_failing_each_cycle(
        self, tmp_path: Path, _isolated_home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        d = _project(tmp_path)
        agent = _fake_cli(
            tmp_path,
            'import sys\nprint("You\'ve hit your weekly limit · resets 5:30am")\nsys.exit(1)',
        )
        ar.AutoRunConfig(driver="claude", cli_path=agent).save(d)
        sent: list[str] = []
        monkeypatch.setattr(control, "notify", lambda art, cat, msg, **k: sent.append(msg))
        with (d / ar.LOG_FILE).open("a") as log:
            monkeypatch.setattr(sys, "stdout", log)
            import subprocess as sp

            real_popen = sp.Popen
            monkeypatch.setattr(
                ar.subprocess, "Popen", lambda cmd, **kw: real_popen(cmd, **{**kw, "stdout": log})
            )
            ar.run_child(d, SLUG)
        last = ar.load_state(d)["last"]
        assert last["status"] == "usage_limit" and "auto-run waits until" in last["error"]
        assert sent and sent[0].startswith("Auto-run paused")
        assert any("usage limit" in g for g in ar.gates(d, ar.AutoRunConfig.load(d)))
        ar.set_driver(d, "byok")  # another driver is not held back by Claude's limit
        assert not any("usage limit" in g for g in ar.gates(d, ar.AutoRunConfig.load(d)))


def test_launches_run_back_to_back_and_questions_never_stop_them(tmp_path: Path) -> None:
    """Defaults: 20 rounds a day, the next launch within minutes; only a held question stops it."""
    from researchforge.kaggle.run_config import set_field

    d = _project(tmp_path)
    cfg = ar.AutoRunConfig.load(d)
    assert (cfg.max_rounds_per_day, cfg.back_to_back) == (20, True)
    sub = d / "submission.csv"
    sub.write_text("id,y\n")
    from researchforge.kaggle import submission

    submission.record_round_outputs(d, 1, {"submission_file": str(sub)})
    control.ask(d, "Submit R1 to Kaggle?", options=["yes", "no"])
    control.ask(d, "Which loss next?", options=["a", "b"])
    assert not any("question" in g for g in ar.gates(d, cfg))
    control.ask(d, "Stop everything until I look?", options=["ok"], holds_loop=True)
    assert any("on hold" in g for g in ar.gates(d, cfg))
    assert set_field(d, "auto_run_back_to_back", "false") == (True, False)
    assert ar.AutoRunConfig.load(d).back_to_back is False


class TestLaunchLedger:
    """Every launch lands in launch_ledger.jsonl with what it cost, even one cut off.

    Spooky attempt 4's auto-run launches after 04:50 were summed nowhere, so a run's
    total Claude spend could not be told, let alone held under its $40 cap. A launch
    stopped at its time limit never replies with JSON, but Claude Code's transcript
    of the session still has every turn it paid for.
    """

    # The shape Claude Code 2.1 writes: an assistant message split over two lines
    # (same message id, counted once) and the session's cost-state at the end.
    _TURN = {
        "type": "assistant",
        "version": "2.1.336",
        "message": {
            "id": "msg_1",
            "model": "claude-opus-5-5",
            "usage": {
                "input_tokens": 2,
                "cache_creation_input_tokens": 6502,
                "cache_read_input_tokens": 17992,
                "output_tokens": 183,
            },
        },
    }
    _COST_STATE = {
        "type": "cost-state",
        "totalCostUSD": 0.9053696,
        "modelUsage": {
            "claude-opus-5-5": {
                "inputTokens": 20,
                "outputTokens": 14313,
                "cacheReadInputTokens": 562068,
                "cacheCreationInputTokens": 63327,
                "costUSD": 0.9053696,
            }
        },
    }

    def _agent_writing_a_transcript(self, tmp_path: Path, lines: list[dict]) -> str:
        """A fake claude that writes its session transcript, then never replies."""
        body = (
            "import json, os, sys, time\n"
            "sid = sys.argv[sys.argv.index('--session-id') + 1]\n"
            "folder = os.path.join(os.environ['CLAUDE_CONFIG_DIR'], 'projects', '-x-comp')\n"
            "os.makedirs(folder, exist_ok=True)\n"
            "with open(os.path.join(folder, sid + '.jsonl'), 'w') as fh:\n"
            f"    for row in {lines!r}:\n"
            "        fh.write(json.dumps(row) + '\\n')\n"
            "time.sleep(60)\n"
        )
        return _fake_cli(tmp_path, body)

    def _run_cut_off(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lines: list[dict]
    ) -> Path:
        d = _project(tmp_path)
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude-config"))
        monkeypatch.setenv(ll.RUN_ID_ENV, "spooky/seed3")
        agent = self._agent_writing_a_transcript(tmp_path, lines)
        cfg = ar.AutoRunConfig(driver="claude", cli_path=agent)
        cfg.max_minutes = 0.03  # type: ignore[assignment]  # 1.8 s
        monkeypatch.setattr(ar.AutoRunConfig, "load", classmethod(lambda cls, art: cfg))
        monkeypatch.setattr(control, "notify", lambda *a, **k: True)
        assert ar.run_child(d, SLUG) == 1
        return d

    def test_a_cut_off_launch_is_charged_from_its_transcript(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        d = self._run_cut_off(tmp_path, monkeypatch, [self._TURN, self._TURN, self._COST_STATE])
        (row,) = ll.read(d)
        assert row["status"] == "timed_out"
        assert row["max_quota_estimate_usd"] == pytest.approx(0.9054)  # never a bare cost
        assert "cost_usd" not in row and "billed_usd" not in row
        assert row["cost_basis"] == ll.MAX_QUOTA_ESTIMATE  # no API key: the plan's quota
        assert row["metered_from"] == "transcript"
        assert row["claude_code_version"] == "2.1.336"  # read from the transcript
        assert row["run_id"] == "spooky/seed3" and row["ended_utc"].endswith("+00:00")
        usage = [json.loads(ln) for ln in (d / "token_usage.jsonl").read_text().splitlines()]
        assert [u["purpose"] for u in usage] == ["auto_run"]
        assert usage[0]["cost_usd"] == pytest.approx(0.9053696)

    def test_without_a_cost_record_its_tokens_are_still_counted_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        d = self._run_cut_off(tmp_path, monkeypatch, [self._TURN, self._TURN])
        (row,) = ll.read(d)
        assert "max_quota_estimate_usd" not in row and row["tokens"] == 2 + 6502 + 17992 + 183
        assert row["cost_unknown"]  # null and a reason, never 0
        (usage,) = [json.loads(ln) for ln in (d / "token_usage.jsonl").read_text().splitlines()]
        assert usage["cache_read_tokens"] == 17992 and "cost_usd" not in usage

    def test_the_session_id_is_passed_to_claude(self, tmp_path: Path) -> None:
        d = _project(tmp_path)
        cmd = ar.build_command(d, SLUG, ar.AutoRunConfig(driver="claude"), "abc-123")
        assert cmd[cmd.index("--session-id") + 1] == "abc-123"
        assert "--session-id" not in ar.build_command(d, SLUG, ar.AutoRunConfig(driver="claude"))

    def test_an_api_key_means_money_billed(self) -> None:
        assert ll.cost_basis({"ANTHROPIC_API_KEY": "x"}) == ll.API_BILLED
        assert ll.cost_basis({"CLAUDE_CODE_OAUTH_TOKEN": "x"}) == ll.MAX_QUOTA_ESTIMATE
        assert ll.cost_basis({}, "byok") == ll.API_BILLED
        assert ll.cost_basis({}, "cursor") == ""

    def test_the_cost_command_sums_a_run_and_labels_the_estimate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from researchforge.cli import app

        d = _project(tmp_path)
        launches = [
            ("2026-12-13T18:00:00", "finished", 2, 6.9),
            ("2026-12-14T05:39:00", "finished", 3, 1.25),
            ("2026-12-14T09:00:00", "timed_out", 0, None),
            ("2026-12-15T10:00:00", "finished", 1, 4.0),
        ]
        for started, status, rounds, cost in launches:
            rec = {"started_at": started, "status": status, "rounds_run": rounds}
            if cost is not None:
                rec |= {"cost_usd": cost, "cost_basis": ll.MAX_QUOTA_ESTIMATE}
            else:
                rec |= {"tokens": 12345, "cost_basis": ll.MAX_QUOTA_ESTIMATE}
            ll.append(d, rec)
        monkeypatch.chdir(tmp_path)
        out = CliRunner().invoke(
            app, ["kaggle", "cost", SLUG, "--since", "2026-12-13", "--until", "2026-12-15"]
        )
        assert out.exit_code == 0, out.output
        assert (
            "Total: $8.15 Max-quota estimate over 3 launch(es), 5 round(s). A lower bound: "
            "1 launch(es) with no reported cost"
        ) in out.output
        assert "12,345 tokens, cost unknown" in out.output
        assert "Not money charged" in out.output
        assert "$" not in out.output.replace("$8.15", "").replace("$6.90", "").replace(
            "$1.25", ""
        )  # no other dollar figure, so none reads as spend
        js = json.loads(CliRunner().invoke(app, ["kaggle", "cost", SLUG, "--json"]).output)
        assert js["launches"] == 4 and js["max_quota_estimate_usd"] == pytest.approx(12.15)
        assert js["launches_cost_unknown"] == 1 and "cost_usd" not in js
