"""``researchforge health``: score a repository on what's lacking, fast and measured."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer

from researchforge.health import checks

ICON = {"passed": "✅", "failed": "❌", "skipped": "·"}


def render(report: checks.Report, before: dict | None = None) -> str:  # type: ignore[type-arg]
    score = report.score
    head = f"Health {score if score is not None else '—'}"
    if before and before.get("score") is not None and score is not None:
        delta = score - int(before["score"])
        new = {f for c in report.checks for f in c.findings} - set(before.get("findings", []))
        gone = set(before.get("findings", [])) - {f for c in report.checks for f in c.findings}
        head += f" ({delta:+d} since last run): {len(new)} new finding(s), {len(gone)} gone"
    lines = [head + f"  ·  {len(report.decided)} checks decided, tree {report.tree[:12]}"]
    for c in report.checks:
        took = f" ({c.seconds:.0f}s)" if c.seconds >= 1 else ""
        lines.append(f"{ICON[c.status]} {c.name}: {c.summary}{took}")
        lines += [f"     - {f}" for f in c.findings]
    return "\n".join(lines)


def health_command(
    path: Annotated[Path, typer.Argument(help="The repository (default: here)")] = Path("."),
    tests: Annotated[bool, typer.Option("--tests/--no-tests", help="Run the test suite")] = True,
    fresh: Annotated[bool, typer.Option("--fresh", help="Ignore cached results")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON")] = False,
) -> None:
    """Score this repository on what's lacking: tests (with ResourceWarnings), eval
    integrity, the hygiene tools it already configures, and known-vulnerable
    dependencies. No AI; results are cached until the code changes."""
    before = checks.previous(path.resolve()) if not fresh else None
    report = checks.run(path, tests=tests, use_cache=not fresh)
    if as_json:
        typer.echo(
            json.dumps(
                {
                    "score": report.score,
                    "tree": report.tree,
                    "checks": [asdict(c) for c in report.checks],
                },
                indent=2,
            )
        )
        return
    typer.echo(render(report, checks.previous(path.resolve()) or before))
