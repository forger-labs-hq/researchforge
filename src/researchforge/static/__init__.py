"""Files ResearchForge ships with: the logo its pages show."""

from __future__ import annotations

from pathlib import Path

LOGO = Path(__file__).with_name("logo.png")


def logo_path() -> Path | None:
    """The logo bundled with this version of ResearchForge.

    Pages used to read a copy in ``~/.researchforge/``, which no install ever
    updated: one machine kept showing the old logo, with other companies' marks, a
    week after the clean one shipped. The package's own copy changes with it.
    """
    return LOGO if LOGO.is_file() else None
