"""The one-time GitHub star ask: CLI line after a first improvement, dashboard card and link."""

from __future__ import annotations

from pathlib import Path

import pytest

from researchforge.kaggle import cli as kaggle_cli
from researchforge.utils import star_prompt


def test_shown_once_per_machine() -> None:
    first = star_prompt.star_prompt_once()
    assert first is not None and star_prompt.REPO_URL in first
    assert star_prompt.star_prompt_once() is None
    assert star_prompt.star_prompt_once() is None


@pytest.mark.parametrize("value", ["1", "true", "yes"])
def test_switched_off_by_env(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("RESEARCHFORGE_NO_STAR_PROMPT", value)
    assert star_prompt.star_prompt_once() is None
    monkeypatch.delenv("RESEARCHFORGE_NO_STAR_PROMPT")
    assert star_prompt.star_prompt_once() is not None  # switching it off didn't use it up


def test_unwritable_home_never_asks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    monkeypatch.setenv("RESEARCHFORGE_HOME", str(blocker / "rf"))
    # Can't remember showing it, so it isn't shown: nobody gets asked every round.
    assert star_prompt.star_prompt_once() is None
    assert star_prompt.star_prompt_once() is None


def test_cli_prints_to_stderr_only(capsys: pytest.CaptureFixture[str]) -> None:
    kaggle_cli._star_prompt()
    out, err = capsys.readouterr()
    assert out == ""  # execute-round's stdout is JSON that Claude Code parses
    assert star_prompt.REPO_URL in err
    kaggle_cli._star_prompt()
    assert capsys.readouterr() == ("", "")


def test_dashboard_has_star_link_and_one_time_card() -> None:
    html = Path(kaggle_cli.__file__).with_name("dashboard_app.html").read_text()
    assert html.count(star_prompt.REPO_URL) >= 2  # static footer + REPO_URL constant
    # Any project's improvement counts, a demo's too, not only a live competition's.
    assert "function starCard(live)" in html
    assert 'h += starCard(ps.filter(p => p.role === "primary"));' in html
    # The card only shows after an improvement and is gone once starred or dismissed.
    assert 'lsGet("rf.star")' in html and 'e.status === "improved"' in html
    assert 'if (a === "star") { lsSet("rf.star"' in html


def test_dashboard_has_a_teams_link_that_only_opens_a_page() -> None:
    html = Path(kaggle_cli.__file__).with_name("dashboard_app.html").read_text()
    # Static footer (HTML-escaped &) and the TEAMS_URL constant the live footer uses.
    assert star_prompt.TEAMS_URL.replace("&", "&amp;") in html
    assert f'const TEAMS_URL = "{star_prompt.TEAMS_URL}";' in html
    assert "${STAR_LINK}${TEAMS_LINK}" in html
    for link in ('class="teams" href="https://www.researchforgehq.com/', 'class="teams" href="${'):
        tag = html[html.index(link) : html.index(">", html.index(link))]
        assert 'target="_blank" rel="noopener"' in tag
    # It points at the website, so the booking tool can change without a release.
    assert "cal.com" not in html
    assert star_prompt.TEAMS_URL.startswith("https://www.researchforgehq.com/enterprise?")
    assert "utm_source=dashboard" in star_prompt.TEAMS_URL


def test_user_install_ends_with_the_teams_line_on_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from researchforge.cli import app

    monkeypatch.setenv("HOME", str(tmp_path))
    runner = CliRunner()
    result = runner.invoke(app, ["claude", "install", "--user"])
    assert result.exit_code == 0, result.output
    assert star_prompt.TEAMS_URL in result.stderr
    assert star_prompt.TEAMS_URL not in result.stdout

    as_json = runner.invoke(app, ["claude", "install", "--user", "--json"])
    assert as_json.exit_code == 0
    assert star_prompt.TEAMS_URL not in as_json.output  # machine output stays clean
