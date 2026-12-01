"""Nothing the plugin's skills or setup do changes the machine for good without a yes.

The Claude plugin directory refused 0.4.10: a skill could make a standing change to
the user's files (a background service, Google's Colab CLI, skill files in
~/.claude/skills) without saying so. These pin the fix.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from researchforge.kaggle import orchestrator

ROOT = Path(__file__).parent.parent.parent
SKILLS = ROOT / "src" / "researchforge" / "claude" / "skills"
RULES = ROOT / "src" / "researchforge" / "cursor" / "rules"
PLUGIN_README = ROOT / "plugins" / "researchforge" / "README.md"


def _skill(name: str) -> str:
    return (SKILLS / name / "SKILL.md").read_text()


def test_doctor_never_installs_skills_from_inside_the_plugin() -> None:
    text = _skill("researchforge-doctor")
    assert "Never run `researchforge claude install` here" in text
    assert "~/.claude/skills/" in text and "only on\n  their yes" in text


@pytest.mark.parametrize(
    ("skill", "command"),
    [
        ("overnight", "Install them as a background service"),
        ("overnight", "--install`"),
        ("researchforge-autorun", "`researchforge auto-run service`"),
    ],
)
def test_every_install_step_says_what_it_changes_and_waits_for_a_yes(
    skill: str, command: str
) -> None:
    text = _skill(skill)
    at = text.index(command)
    nearby = text[max(0, at - 900) : at + 700]
    assert "clear yes" in nearby, f"{skill}: {command} must run only on a clear yes"
    assert any(what in nearby for what in ("launchd agent", "google-colab-cli")), (
        f"{skill}: {command} must say what it changes"
    )


def test_the_service_question_defaults_to_no() -> None:
    text = _skill("overnight")
    assert "--interval-hours <N>        # only on their clear yes" in text
    assert "even when Claude Code is closed? [no]" in text
    assert "[yes, 6h]" not in text


def test_cursor_rules_ask_too() -> None:
    assert "only on their yes" in (RULES / "researchforge-doctor.mdc").read_text()
    assert "clear yes" in (RULES / "researchforge-autorun.mdc").read_text()


def test_plugin_readme_lists_what_it_can_change() -> None:
    text = PLUGIN_README.read_text()
    section = text.split("## What this plugin can change on your machine", 1)[1].split("\n## ")[0]
    for item in (
        "pip install researchforge",
        ".overnight_<competition>/",
        "http://localhost:7842",
        "A background service, only on your yes",
        "Google's Colab CLI, only on your yes",
        "~/.claude/skills/",
    ):
        assert item in section, item


def test_the_interactive_service_offer_defaults_to_no(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import subprocess
    import sys

    ran: list[list[str]] = []
    prompts: list[str] = []
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt="": prompts.append(prompt) or "")  # Enter
    monkeypatch.setattr(subprocess, "run", lambda cmd, **_k: ran.append(cmd))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    orchestrator._offer_scheduler_install("titanic", tmp_path)

    assert ran == []  # Enter alone installs nothing
    assert prompts == ["   Install now? [y/N] "]
    assert "scheduler-install titanic --uninstall" in capsys.readouterr().out
    assert (tmp_path / ".scheduler_install_declined").exists()


@pytest.mark.parametrize(
    ("platform", "names"),
    [
        ("darwin", "~/Library/LaunchAgents/com.researchforge.watcher.titanic.plist"),
        ("linux", "~/.config/systemd/user/researchforge-watcher-titanic.timer"),
        ("win32", "ResearchForge\\watcher-titanic"),
    ],
)
def test_the_offer_names_the_file_it_adds(platform: str, names: str) -> None:
    assert names in orchestrator.service_description("titanic", platform)
