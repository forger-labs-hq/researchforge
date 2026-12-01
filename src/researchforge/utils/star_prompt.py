"""One polite GitHub star ask, shown once per machine after a first improvement.

ResearchForge is free and open source; stars are how other people find it.
The CLI asks once, right after a round (Kaggle) or an experiment (a repository
project, `researchforge demo` included) first beats the baseline, and never
again: a marker file in the ResearchForge home folder remembers it was shown.
Set ``RESEARCHFORGE_NO_STAR_PROMPT=1`` to turn it off entirely.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from researchforge.config.registry import researchforge_home

REPO_URL = "https://github.com/forger-labs-hq/researchforge"

TEAMS_URL = (
    "https://www.researchforgehq.com/enterprise?utm_source=dashboard&utm_medium=product#pilot"
)
"""Where "ResearchForge for teams" points: the website's pilot section, not the
booking tool itself, so the calendar can change without a release. Opening it
sends nothing; the page is only opened."""

TEAMS_LINE = f"Using ResearchForge with a team? Book a pilot: {TEAMS_URL}"

STAR_LINE = (
    "⭐ ResearchForge just found its first improvement for you. If it saved you "
    f"time, a GitHub star helps other people find it: {REPO_URL}\n"
    "   (Shown once. RESEARCHFORGE_NO_STAR_PROMPT=1 turns it off.)"
)


def _marker() -> Path:
    return researchforge_home() / "star_prompt_shown"


def star_prompt_once() -> str | None:
    """The star line the first time this is called on this machine, else None.

    Returns None when the prompt is switched off, was already shown, or the
    marker can't be written: if we can't remember showing it, we don't show
    it, so nobody is asked twice.
    """
    if os.environ.get("RESEARCHFORGE_NO_STAR_PROMPT", "").strip() not in ("", "0"):
        return None
    marker = _marker()
    if marker.exists():
        return None
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(datetime.now().isoformat(timespec="seconds") + "\n")
    except OSError:
        return None
    return STAR_LINE


def echo_star_prompt() -> None:
    """Print the star line if it is due, on stderr so JSON output stays clean."""
    import typer

    line = star_prompt_once()
    if line:
        typer.secho(f"\n{line}", fg=typer.colors.YELLOW, err=True)
