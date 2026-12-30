"""Keys stay out of background-service files (0.4.64)."""

from __future__ import annotations

import json
import os
import plistlib
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from researchforge.kaggle import monitors, service_keys

FAKE = "sk-test-not-a-real-key-123"


@pytest.fixture()
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setattr(monitors, "LAUNCHERS", h / ".local/share/researchforge/launchers")
    for name in service_keys.SECRET_ENV:
        monkeypatch.delenv(name, raising=False)
    return h


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _env_file(home: Path) -> Path:
    return home / ".config" / "researchforge" / "auto_run.env"


def _fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args, 0, "", "")


def _install(home: Path, monkeypatch: pytest.MonkeyPatch, platform: str) -> str:
    from researchforge.cli import app

    project = home / "proj"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", FAKE + "-tg")
    monkeypatch.setenv("NTFY_SERVER", "https://ntfy.example")
    if platform != "darwin":
        from researchforge.kaggle import service_install

        monkeypatch.setattr(service_install, "install", lambda *a: (True, "a test service"))
    res = CliRunner().invoke(app, ["kaggle", "scheduler-install", "titanic"])
    assert res.exit_code == 0, res.output
    return res.output


def test_macos_install_puts_no_key_in_the_plist(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = _install(home, monkeypatch, "darwin")
    plist = home / "Library/LaunchAgents/com.researchforge.watcher.titanic.plist"
    text = plist.read_text()
    assert FAKE not in text and "ANTHROPIC_API_KEY" not in text and "TELEGRAM" not in text
    assert "NTFY_SERVER" in text  # settings still go in
    assert _mode(plist) == 0o600
    env = _env_file(home)
    assert _mode(env) == 0o600
    assert f"ANTHROPIC_API_KEY={FAKE}" in env.read_text()
    keys_line = next(ln for ln in out.splitlines() if "Keys" in ln)
    assert "ANTHROPIC_API_KEY" in keys_line and "TELEGRAM_BOT_TOKEN" in keys_line
    assert FAKE not in out
    launcher = monitors.LAUNCHERS / "monitor_titanic.py"
    assert FAKE not in launcher.read_text()


def test_linux_install_puts_no_key_in_the_launcher(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(home, monkeypatch, "linux")
    launcher = monitors.LAUNCHERS / "monitor_titanic.py"
    text = launcher.read_text()
    assert FAKE not in text and "ANTHROPIC_API_KEY" not in text
    assert "NTFY_SERVER" in text
    assert f"TELEGRAM_BOT_TOKEN={FAKE}-tg" in _env_file(home).read_text()


def test_systemd_units_are_private(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from researchforge.kaggle import service_install

    monkeypatch.setattr(subprocess, "run", _fake_run)
    ok, _ = service_install.install("linux", "t", "/usr/bin/python3", home / "l.py", 6, home / "x")
    assert ok
    units = list(service_install.systemd_dir().iterdir())
    assert units and all(_mode(u) == 0o600 for u in units)


def test_scrub_moves_keys_out_of_old_service_files(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    agents = home / "Library" / "LaunchAgents"
    agents.mkdir(parents=True)
    old = agents / "com.researchforge.watcher.old.plist"
    old.write_bytes(
        plistlib.dumps(
            {
                "Label": "com.researchforge.watcher.old",
                "EnvironmentVariables": {"PATH": "/bin", "OPENAI_API_KEY": FAKE},
            }
        )
    )
    old.chmod(0o644)
    other = agents / "com.researchforge.linkedin.plist"  # not one we wrote: left alone
    other.write_bytes(plistlib.dumps({"EnvironmentVariables": {"SOME_TOKEN": "x"}}))
    other.chmod(0o644)
    monitors.LAUNCHERS.mkdir(parents=True)
    launcher = monitors.LAUNCHERS / "monitor_old.py"
    launcher.write_text(
        "import sys, os\n"
        f"os.environ.update({{'KAGGLE_KEY': '{FAKE}k', 'NTFY_SERVER': 'https://n'}})\n"
        "print('run')\n"
    )
    env = _env_file(home)
    env.parent.mkdir(parents=True)
    env.write_text("OPENAI_API_KEY=already-here\n")
    env.chmod(0o600)

    lines = service_keys.scrub()

    assert lines == [
        "com.researchforge.watcher.old.plist: OPENAI_API_KEY",
        "monitor_old.py: KAGGLE_KEY",
    ]
    data = plistlib.loads(old.read_bytes())
    assert data["EnvironmentVariables"] == {"PATH": "/bin"}
    assert _mode(old) == 0o600
    assert _mode(other) == 0o644 and b"SOME_TOKEN" in other.read_bytes()
    text = launcher.read_text()
    assert FAKE not in text and "'NTFY_SERVER': 'https://n'" in text and "print('run')" in text
    saved = env.read_text()
    assert "OPENAI_API_KEY=already-here" in saved and FAKE + "\n" not in saved  # kept theirs
    assert f"KAGGLE_KEY={FAKE}k" in saved
    assert _mode(env) == 0o600
    assert service_keys.scrub() == []  # nothing left to move


def test_kaggle_key_left_to_kaggles_own_files(home: Path) -> None:
    kdir = home / ".kaggle"
    kdir.mkdir()
    (kdir / "kaggle.json").write_text(json.dumps({"username": "u", "key": "k"}))
    saved, kept = service_keys.save_secrets({"KAGGLE_KEY": FAKE, "GEMINI_API_KEY": FAKE})
    assert saved == ["GEMINI_API_KEY"] and kept == ["KAGGLE_KEY"]
    assert "KAGGLE_KEY" not in _env_file(home).read_text()


def test_monitor_reads_saved_keys_without_overriding(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _env_file(home)
    env.parent.mkdir(parents=True)
    env.write_text(f"TELEGRAM_BOT_TOKEN={FAKE}\nNTFY_TOPIC=from-file\n")
    env.chmod(0o600)
    monkeypatch.setenv("NTFY_TOPIC", "from-terminal")
    assert service_keys.apply_saved_keys() == ""
    assert os.environ["TELEGRAM_BOT_TOKEN"] == FAKE
    assert os.environ["NTFY_TOPIC"] == "from-terminal"
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN")
    env.chmod(0o644)
    assert "readable by others" in service_keys.apply_saved_keys()
    assert "TELEGRAM_BOT_TOKEN" not in os.environ


def test_scrub_once_per_version_and_tells_the_person(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from researchforge.notifications import service

    sent: list[str] = []
    monkeypatch.setattr(service, "send_notification", lambda n: sent.append(n.message) or True)
    monkeypatch.delenv(service_keys.SCRUB_ENV)
    monkeypatch.setattr(sys, "platform", "darwin")
    agents = home / "Library" / "LaunchAgents"
    agents.mkdir(parents=True)
    (agents / "com.researchforge.repo.x.plist").write_bytes(
        plistlib.dumps({"EnvironmentVariables": {"ANTHROPIC_API_KEY": FAKE}})
    )
    service_keys.scrub_once()
    service_keys.scrub_once()
    assert len(sent) == 1 and "ANTHROPIC_API_KEY" in sent[0] and FAKE not in sent[0]
    err = capsys.readouterr().err
    assert "com.researchforge.repo.x.plist: ANTHROPIC_API_KEY" in err and FAKE not in err
