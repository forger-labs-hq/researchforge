"""`researchforge audit [PATH]`: can the local score in this folder be trusted?"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

import typer

from researchforge.score_audit.models import AuditReport, FindingStatus, Verdict
from researchforge.utils.output import JsonOption, echo_model

# `audit log` / `audit export` were the project's event trail until 0.4.19, which
# moved them to `researchforge trail`. The old spelling still works for this release.
_OLD_TRAIL_COMMANDS = ("log", "export")

_MARK = {
    FindingStatus.PROBLEM: "❌",
    FindingStatus.WARNING: "⚠️ ",
    FindingStatus.OK: "✅",
    FindingStatus.UNKNOWN: "❔",
}


def render(report: AuditReport) -> str:
    lines = [f"ResearchForge audit: {report.path}"]
    if report.project:
        what = f"Found: {report.project}"
        if report.competition:
            what += f" (competition: {report.competition})"
        lines.append(what)
    else:
        lines.append("No ResearchForge project here; checking the folder as it is.")
    for f in report.findings:
        lines.append("")
        lines.append(f"{_MARK[f.status]} {f.check.capitalize()}: {f.title}")
        if f.detail:
            lines.append(f"   {f.detail}")
        for e in f.evidence:
            lines.append(f"   · {e}")
    lines.append("")
    word = {
        Verdict.TRUSTED: "TRUSTED",
        Verdict.NOT_TRUSTED: "NOT TRUSTED",
        Verdict.UNKNOWN: "UNKNOWN",
    }[report.verdict]
    lines.append(f"Local score: {word} ({report.reason})")
    return "\n".join(lines)


def _run_old_trail_command(ctx: typer.Context, name: str, json_output: bool) -> None:
    from researchforge.audit.cli import trail_app
    from researchforge.config.paths import find_project_root, is_initialized

    typer.secho(
        f"`researchforge audit {name}` is now `researchforge trail {name}`. "
        "The old name works until the next release.",
        fg=typer.colors.YELLOW,
        err=True,
    )
    if not is_initialized():
        root = find_project_root()
        if root is not None:
            os.chdir(root)
    args = [name, *ctx.args, *(["--json"] if json_output else [])]
    command = typer.main.get_command(trail_app)
    # Typer 0.29 bundles its own click (typer._click) and a plain install has no
    # `click` to import, so the forwarded command's exit is read off the exception.
    try:
        code = command.main(args=args, prog_name="researchforge trail", standalone_mode=False)
    except Exception as exc:  # noqa: BLE001 - click's Exit / usage errors, either copy
        exit_code = getattr(exc, "exit_code", None)
        if not isinstance(exit_code, int):
            raise
        show = getattr(exc, "show", None)
        if callable(show):
            show()
        raise typer.Exit(exit_code) from None
    if isinstance(code, int) and code:
        raise typer.Exit(code)


def audit_command(
    ctx: typer.Context,
    path: Annotated[
        str | None,
        typer.Argument(help="Folder to audit (default: the current one)."),
    ] = None,
    competition: Annotated[
        str | None,
        typer.Option(
            "--competition",
            "-c",
            help="Kaggle competition slug, when the folder holds more than one project.",
        ),
    ] = None,
    manifest: Annotated[
        Path | None,
        typer.Option(
            "--manifest",
            help="Split manifest to check (default: artifacts/split_manifest.json).",
        ),
    ] = None,
    json_output: JsonOption = False,
) -> None:
    """Can this folder's local score be trusted? Read-only; needs no project.

    On any folder it reads the Python code: which validation split it makes (a random
    row split, a group-aware one like GroupKFold) and whether held-out rows keep their
    group's other rows in training. With a split manifest it checks the split's rows.
    On a ResearchForge project it also compares local with leaderboard scores, reports
    the measured noise, and checks whether an experiment could edit what decides its
    score. A plain folder has no such records, so those come back unknown, and the
    verdict is usually "unknown" unless the code shows a leak.
    """
    from researchforge.score_audit.run import run_audit

    if path in _OLD_TRAIL_COMMANDS and not Path(path).is_dir():
        _run_old_trail_command(ctx, path, json_output)
        return
    if ctx.args:
        raise typer.BadParameter(f"unexpected argument(s): {' '.join(ctx.args)}")
    root = Path(path or ".").expanduser()
    if not root.is_dir():
        typer.secho(f"❌ Not a folder: {root}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    report = run_audit(root, competition, manifest)
    if json_output:
        echo_model(report)
        return
    typer.echo(render(report))
