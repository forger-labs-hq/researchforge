"""The dashboard picks up a ResearchForge update instead of serving old code for weeks."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from researchforge.kaggle import cli, dashboard

# What the 2 Dec background dashboard answered on 25 Dec: no version, started 2 Dec.
OLD_HEALTH = {
    "ok": True,
    "service": "researchforge-dashboard",
    "pid": 55432,
    "port": 7842,
    "started_at": "2026-12-02T18:53:20",
}


class FakeServer:
    def __init__(self) -> None:
        self.stopped = threading.Event()

    def shutdown(self) -> None:
        self.stopped.set()


def test_an_update_stops_the_server_so_it_restarts(monkeypatch: pytest.MonkeyPatch) -> None:
    stamps = iter([100.0, 100.0, 200.0])
    monkeypatch.setattr(cli, "_code_stamp", lambda: next(stamps, 200.0))
    server, stop = FakeServer(), threading.Event()
    updated = dashboard._watch_for_update(server, 100.0, stop, interval=0.01)
    assert server.stopped.wait(2)
    assert updated.is_set()
    stop.set()


def test_no_update_no_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_code_stamp", lambda: 100.0)
    server, stop = FakeServer(), threading.Event()
    updated = dashboard._watch_for_update(server, 100.0, stop, interval=0.01)
    assert not server.stopped.wait(0.2)
    stop.set()
    assert not updated.is_set()


class TestOlderDashboards:
    @pytest.fixture
    def calls(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
        seen: dict[str, Any] = {"killed": [], "started": []}
        health = iter([OLD_HEALTH, OLD_HEALTH, None])
        monkeypatch.setattr(dashboard, "_health", lambda port, timeout=1.0: next(health, None))
        monkeypatch.setattr(cli, "_code_stamp", lambda: 1_798_100_000.0)  # 24 Dec 2026, after 2 Dec

        def kill(pid: int, sig: int) -> None:
            if sig == 0:
                raise ProcessLookupError  # gone at once
            seen["killed"].append(pid)

        monkeypatch.setattr(dashboard.os, "kill", kill)
        monkeypatch.setattr(dashboard, "config_dir", lambda: tmp_path)
        monkeypatch.setattr(
            dashboard, "start_daemon", lambda port, cwd: seen["started"].append((port, cwd)) or port
        )
        monkeypatch.setattr(dashboard, "_process_cwd", lambda pid: Path("/Users/me/forge_hub"))
        return seen

    def _ps(self, monkeypatch: pytest.MonkeyPatch, cmd: str) -> None:
        class Done:
            stdout = cmd

        monkeypatch.setattr(dashboard.subprocess, "run", lambda *a, **k: Done())

    def test_the_background_one_is_restarted_in_its_folder(
        self, calls: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._ps(
            monkeypatch,
            "Python -m researchforge kaggle dashboard --port 7842 --no-open --daemon-internal",
        )
        did = dashboard.refresh_stale_dashboard(7842)
        assert "restarted the dashboard on port 7842" in did and "2026-12-02T18:53:20" in did
        assert calls["killed"] == [55432]
        assert calls["started"] == [(7842, Path("/Users/me/forge_hub"))]

    def test_one_started_in_a_terminal_is_left_alone(
        self, calls: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._ps(monkeypatch, "Python -m researchforge dashboard --port 7842")
        assert "restart it to get the new version" in dashboard.refresh_stale_dashboard(7842)
        assert calls["killed"] == [] and calls["started"] == []

    def test_a_dashboard_that_restarts_itself_is_left_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 25 Dec: monitors on 0.4.27 stopped a 0.4.26 dashboard mid self-restart; none came up.
        older = {**OLD_HEALTH, "version": "0.4.26"}
        monkeypatch.setattr(dashboard, "_health", lambda port, timeout=1.0: older)
        killed: list[int] = []
        monkeypatch.setattr(dashboard.os, "kill", lambda pid, sig: killed.append(pid))
        assert dashboard.refresh_stale_dashboard(7842) == ""
        assert killed == []

    def test_no_dashboard_nothing_to_do(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(dashboard, "_health", lambda port, timeout=1.0: None)
        assert dashboard.refresh_stale_dashboard(7842) == ""


def test_a_background_dashboard_runs_the_same_code_as_its_starter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A checkout monitor restarting the dashboard must not start the older installed copy."""
    import researchforge

    seen: dict[str, Any] = {}

    class FakePopen:
        def __init__(self, args: list[str], **kw: Any) -> None:
            seen.update(kw)

    monkeypatch.setattr(dashboard.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(dashboard, "is_running", lambda port: (False, port))
    monkeypatch.setattr(dashboard, "_health", lambda port, timeout=1.0: {"ok": True})
    monkeypatch.setattr(dashboard, "config_dir", lambda: tmp_path)
    monkeypatch.setenv("PYTHONPATH", "/elsewhere")
    dashboard.start_daemon(port=7999, cwd=tmp_path)
    here = str(Path(researchforge.__file__).resolve().parent.parent)
    assert seen["env"]["PYTHONPATH"].split(dashboard.os.pathsep) == [here, "/elsewhere"]
