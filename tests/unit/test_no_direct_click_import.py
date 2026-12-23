"""ResearchForge must run on a plain `pip install`, where `click` may not be installed.

Typer 0.29 bundles its own click (`typer._click`) instead of depending on click, so
`import click` works only where something else installed it (uvicorn does, in the
dev and test environments). 0.4.19's audit command imported it and crashed every
`researchforge` command on a fresh install; this keeps that from coming back.
"""

from __future__ import annotations

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "researchforge"
_DIRECT = re.compile(r"^\s*(import click\b|from click\b)", re.MULTILINE)


def test_no_module_imports_click_directly() -> None:
    offenders = [
        str(p.relative_to(SRC))
        for p in sorted(SRC.rglob("*.py"))
        if _DIRECT.search(p.read_text(encoding="utf-8"))
    ]
    assert offenders == []
