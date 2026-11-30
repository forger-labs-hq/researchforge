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
    assert "function starCard(live)" in html and "h += starCard(live);" in html
    # The card only shows after an improvement and is gone once starred or dismissed.
    assert 'lsGet("rf.star")' in html and 'e.status === "improved"' in html
    assert 'if (a === "star") { lsSet("rf.star"' in html
