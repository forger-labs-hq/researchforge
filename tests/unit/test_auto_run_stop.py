"""`auto-run stop` stops for real (bug B5 from the Spooky benchmark).

These run real processes: a stand-in launch child that installs the same
SIGTERM handler the real one does, starts a grandchild in its process group,
and then runs the way a launch does, through `except Exception` handlers.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from researchforge.autorun import unattended as ua
from researchforge.cli import app
from researchforge.kaggle import auto_run as ar

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")

CHILD = textwrap.dedent(
    """
    import signal, subprocess, sys, time
    from researchforge.kaggle import auto_run as ar

    signal.signal(signal.SIGTERM, {handler})
    grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
    open(sys.argv[1], "w").write(str(grandchild.pid))
    while True:
        try:  # a launch's plan, merge and round steps all look like this
            time.sleep(0.05)
        except Exception:
            print("swallowed the stop and carried on", flush=True)
    """
)


def _alive(pid: int) -> bool:
    return ar._running(pid)


_STARTED: list[subprocess.Popen[bytes]] = []


@pytest.fixture(autouse=True)
def _kill_what_the_test_started() -> Iterator[None]:
    """Each launch child runs in its own session and one ignores SIGTERM, so a test that
    fails or is interrupted before the stop must not leave it running: one did, from
    1 Dec to 30 Dec (pid 34960). Its whole process group goes, grandchild included."""
    yield
    while _STARTED:
        proc = _STARTED.pop()
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            proc.wait(timeout=5)


def _start_child(d: Path, handler: str) -> tuple[subprocess.Popen[bytes], int]:
    """A launch child recorded as the current launch; returns it and its grandchild's pid."""
    d.mkdir(parents=True, exist_ok=True)
    marker = d / "grandchild.pid"
    proc = subprocess.Popen(
        [sys.executable, "-c", CHILD.format(handler=handler), str(marker)],
        start_new_session=True,  # as both real launches are started
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    _STARTED.append(proc)
    deadline = time.time() + 20
    while not (marker.is_file() and marker.read_text()) and time.time() < deadline:
        time.sleep(0.05)
    grandchild = int(marker.read_text())
    (d / ar.STATE_FILE).write_text(
        json.dumps({"current": {"pid": proc.pid, "driver": "claude", "started_at": "now"}})
    )
    return proc, grandchild


def _reap(proc: subprocess.Popen[bytes]) -> None:
    # Stand in for init, which reaps a real detached launch child.
    import threading

    threading.Thread(target=proc.wait, daemon=True).start()


def test_stop_ends_a_launch_whose_handlers_catch_exception(tmp_path: Path) -> None:
    """The stop used to be an Exception, so a launch mid-plan logged "planning
    failed:" and went on to its next round and AI call."""
    assert not issubclass(ar._StopRequested, Exception)

    d = tmp_path / "proj"
    proc, grandchild = _start_child(d, "ar._on_sigterm")
    _reap(proc)

    stopped = ar.stop_launch(d, wait_seconds=10)

    assert stopped is not None and stopped["forced"] is False
    assert not _alive(proc.pid)
    # The call it had under way is ended too, not left running and spending.
    deadline = time.time() + 10
    while _alive(grandchild) and time.time() < deadline:
        time.sleep(0.1)
    assert not _alive(grandchild)
    assert ar.current_launch(d) is None


def test_a_launch_that_ignores_the_stop_is_killed_and_recorded(tmp_path: Path) -> None:
    d = tmp_path / "proj"
    proc, grandchild = _start_child(d, "signal.SIG_IGN")
    _reap(proc)

    stopped = ar.stop_launch(d, wait_seconds=1)

    assert stopped is not None and stopped["forced"] is True
    assert not _alive(proc.pid)
    deadline = time.time() + 10
    while _alive(grandchild) and time.time() < deadline:
        time.sleep(0.1)
    assert not _alive(grandchild)
    state = ar.load_state(d)
    assert state["current"] is None
    assert state["last"]["status"] == "stopped" and "killed" in state["last"]["error"]


def test_an_exited_unreaped_launch_is_not_running(tmp_path: Path) -> None:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    deadline = time.time() + 10
    while ar._running(proc.pid) and time.time() < deadline:
        time.sleep(0.05)
    assert ar._pid_alive(proc.pid)  # a zombie still answers signal 0…
    (tmp_path / ar.STATE_FILE).write_text(json.dumps({"current": {"pid": proc.pid}}))
    assert ar.current_launch(tmp_path) is None  # …but it is not a running launch
    proc.wait()


def test_no_launch_means_nothing_to_stop(tmp_path: Path) -> None:
    assert ar.stop_launch(tmp_path, wait_seconds=1) is None


class TestMonitor:
    @pytest.fixture
    def project(self, tmp_path: Path) -> Path:
        root = tmp_path / "repo"
        (root / ".researchforge").mkdir(parents=True)
        (root / ".researchforge" / "researchforge.db").write_bytes(b"")
        return root

    def test_only_one_monitor_per_project(self, project: Path) -> None:
        other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        try:
            (project / ".researchforge" / ua.MONITOR_PID_FILE).write_text(str(other.pid))
            assert ua.claim_monitor(project) == other.pid
        finally:
            other.kill()
            other.wait()
        # A pid file left by a monitor that has gone is taken over.
        assert ua.claim_monitor(project) is None
        assert ua.monitor_holder(project) is None  # ours, not another's
        ua.release_monitor(project)
        assert not (project / ".researchforge" / ua.MONITOR_PID_FILE).exists()

    def test_monitor_exits_when_there_is_nothing_to_watch(self, project: Path) -> None:
        cfg = ua.RepoAutoRunConfig(enabled=True, papers_hours=0, briefing_at="")
        cfg.save(project)
        assert ua.monitor_done(project) is None
        cfg.enabled = False  # `auto-run settings --off`
        cfg.save(project)
        assert ua.monitor_done(project) == "auto-run, the paper scan and the briefing are all off"
        (project / ".researchforge" / "researchforge.db").unlink()
        assert ua.monitor_done(project) == "the project is gone"

    def test_a_second_monitor_command_refuses_to_start(
        self, project: Path, cli_runner: CliRunner
    ) -> None:
        other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        try:
            (project / ".researchforge" / ua.MONITOR_PID_FILE).write_text(str(other.pid))
            result = cli_runner.invoke(app, ["auto-run", "monitor", "--path", str(project)])
        finally:
            other.kill()
            other.wait()
        assert result.exit_code == 1
        assert f"Another monitor (pid {other.pid})" in result.output
