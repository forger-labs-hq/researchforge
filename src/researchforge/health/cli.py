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
    hook: Annotated[bool, typer.Option("--hook", hidden=True)] = False,
    deep: Annotated[
        bool,
        typer.Option("--deep", help="Also the deep tier: re-run failing or named tests for flakes"),
    ] = False,
    flaky: Annotated[
        list[str] | None,
        typer.Option("--flaky", help="A test to re-run for flakes (pytest node id; repeatable)"),
    ] = None,
    reruns: Annotated[
        int, typer.Option("--reruns", help="How many times each test is re-run (--deep)")
    ] = 20,
    auto: Annotated[
        bool,
        typer.Option(
            "--auto", help="Below the threshold, start the repo loop on the top tasks (8.5)"
        ),
    ] = False,
    max_rounds: Annotated[
        int | None,
        typer.Option("--max-rounds", help="With --auto: the most rounds it may run today"),
    ] = None,
) -> None:
    """Score this repository on what's lacking: tests (with ResourceWarnings), eval
    integrity, the hygiene tools it already configures, and known-vulnerable
    dependencies. No AI; results are cached until the code changes.

    --deep adds the deep tier: every failing test, and every one named with
    --flaky, re-run on its own --reruns times (a test that both passes and fails is
    flaky); and, in a ResearchForge project, HEAD measured three times with the
    contract's benchmark against the stored baseline, a regression counting only beyond
    the noise. That measurement is never stored as a baseline. It also lists new major
    versions of dependencies, the deprecated APIs the tests hit (the repo's own calls
    count; a dependency's are noted), and new arXiv papers on the repo's topic (to read,
    never scored).
    """
    from researchforge.health import deep as deep_tier
    from researchforge.health import hooks

    before = checks.previous(path.resolve()) if not fresh else None
    report = checks.run(path, tests=tests, use_cache=not fresh)
    if deep or flaky:
        nodes = deep_tier.failing_tests(report.checks) + list(flaky or [])
        report.checks.append(
            deep_tier.check_flaky(path.resolve(), nodes, reruns=max(2, min(reruns, 500)))
        )
    if deep:
        report.checks.append(deep_tier.check_performance(path.resolve()))
        report.checks.append(deep_tier.check_new_majors(path.resolve()))
        report.checks.append(deep_tier.check_deprecations(path.resolve()))
        report.checks.append(deep_tier.check_new_papers(path.resolve()))
    proposed = hooks.below_threshold(path.resolve(), report)
    if auto:
        from researchforge.health import auto as auto_mode

        typer.echo(f"--auto: {auto_mode.start(path.resolve(), report, max_rounds)}")
    if hook:  # after a pull, from the post-merge hook: one line to the terminal
        _tell_terminal(path.resolve(), report, proposed)
        return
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
    if proposed:
        typer.echo(f"Below the threshold: {proposed} ({checks.cache_dir(path.resolve())})")


def _tell_terminal(root: Path, report: checks.Report, proposed: str) -> None:
    before = checks.previous(root)
    line = f"ResearchForge health {report.score if report.score is not None else '—'}"
    if before.get("score") is not None and report.score is not None:
        new = {f for c in report.checks for f in c.findings} - set(before.get("findings", []))
        line += (
            f" ({report.score - int(before['score']):+d} since last run): {len(new)} new finding(s)"
        )
    line += f" in {root.name}. Details: researchforge health {root}"
    if proposed:
        line += f". Below the threshold: {proposed}"
    with (checks.cache_dir(root) / "hook.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    try:
        with open("/dev/tty", "w") as tty:
            tty.write("\n" + line + "\n")
    except OSError:
        pass  # no terminal (a GUI git client): hook.log has it


hooks_app = typer.Typer(help="Run the health check after every git pull (a post-merge hook).")


@hooks_app.command("install")
def hooks_install(
    path: Annotated[Path, typer.Argument(help="The repository (default: here)")] = Path("."),
) -> None:
    """Add the post-merge hook: after each pull, health runs in the background."""
    from researchforge.health import hooks

    try:
        hook = hooks.install(path)
    except ValueError as exc:
        typer.secho(f"❌ {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from None
    typer.secho(f"✅ Installed: {hook}", fg=typer.colors.GREEN)
    typer.echo("   After each pull, `researchforge health` runs in the background and prints")
    typer.echo("   its score change here. Remove it: researchforge hooks uninstall")


@hooks_app.command("uninstall")
def hooks_uninstall(
    path: Annotated[Path, typer.Argument(help="The repository (default: here)")] = Path("."),
) -> None:
    """Remove ResearchForge's lines from the post-merge hook (others stay)."""
    from researchforge.health import hooks

    typer.echo("✅ Removed." if hooks.uninstall(path) else "No ResearchForge hook here.")


@hooks_app.command("status")
def hooks_status(
    path: Annotated[Path, typer.Argument(help="The repository (default: here)")] = Path("."),
) -> None:
    """Whether the post-merge hook is installed, and its last line."""
    from researchforge.health import hooks

    typer.echo("installed" if hooks.installed(path) else "not installed")
    log = checks.cache_dir(path.resolve()) / "hook.log"
    if log.exists():
        last = log.read_text(encoding="utf-8").strip().splitlines()
        if last:
            typer.echo(f"last: {last[-1]}")
