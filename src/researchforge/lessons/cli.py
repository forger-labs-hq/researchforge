"""``researchforge lessons``: the ledger of what RF learned across projects (5.1–5.2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from researchforge.lessons import ledger, match

lessons_app = typer.Typer(
    help="What ResearchForge learned across projects: import, list, sync with lessons.md.",
    no_args_is_help=True,
)


def _synced() -> list[dict]:  # type: ignore[type-arg]
    try:
        ledger.sync()
    except ledger.LessonError as exc:
        typer.echo(f"lessons.md has an error, so it wasn't read: {exc}", err=True)
        raise typer.Exit(1) from None
    return ledger.all_lessons()


@lessons_app.command("import")
def import_cmd(
    path: Annotated[Path, typer.Argument(help="A file in the seed format (lessons-seed.md)")],
) -> None:
    """Bring lessons from a seed-format file into the ledger."""
    try:
        counts = ledger.import_file(path)
    except (OSError, ledger.LessonError) as exc:
        typer.echo(f"Not imported: {exc}", err=True)
        raise typer.Exit(1) from None
    typer.echo(
        f"{counts['added']} added, {counts['updated']} updated, {counts['unchanged']} unchanged. "
        f"Edit them in {ledger.md_file()}."
    )


def _facts(project: Path | None) -> dict[str, list[str]] | None:
    if project is None:
        return None
    from researchforge.lessons.facts import kaggle_facts

    if project.name.startswith(".overnight_"):
        return kaggle_facts(project)
    found = sorted(project.glob(".overnight_*"))
    if not found:
        typer.echo(f"No Kaggle project in {project} (no .overnight_* folder).", err=True)
        raise typer.Exit(1)
    return kaggle_facts(found[0])


@lessons_app.command("list")
def list_cmd(
    project: Annotated[
        Path | None,
        typer.Option("--project", help="Only the lessons that fit this Kaggle project folder"),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON")] = False,
) -> None:
    """List the lessons, with their evidence; or those that fit a project."""
    lessons = _synced()
    facts = _facts(project)
    if facts is not None:
        lessons = match.matching(lessons, facts)
    if as_json:
        typer.echo(json.dumps({"facts": facts, "lessons": lessons}, indent=2))
        return
    if facts is not None:
        typer.echo("Project tags: " + "; ".join(f"{k} {', '.join(v)}" for k, v in facts.items()))
        prompted = {x["id"] for x in match.for_prompt(lessons, facts)}
    if not lessons:
        typer.echo("No lessons." if facts is None else "No lesson fits this project.")
        return
    for x in lessons:
        mark = ""
        if facts is not None:
            mark = "  → given to proposals" if x["id"] in prompted else "  (in code, not prompted)"
        typer.echo(f"{x['id']} [{x['status']}, confidence {x['confidence']}, {x['kind']}]{mark}")
        typer.echo(f"    {x['claim']}")
        for e in x.get("evidence") or []:
            if isinstance(e, dict):
                bits = [str(e[k]) for k in ("project", "rounds", "numbers", "date") if e.get(k)]
                typer.echo(f"    evidence: {' · '.join(bits)[:240]}")


@lessons_app.command("proposed")
def proposed_cmd(
    project: Annotated[Path, typer.Argument(help="The Kaggle project folder")],
    keep: Annotated[str, typer.Option("--keep", help="Numbers to keep, e.g. 1,3")] = "",
    drop: Annotated[str, typer.Option("--drop", help="Numbers to drop, e.g. 2")] = "",
    keep_all: Annotated[bool, typer.Option("--keep-all", help="Keep every one")] = False,
) -> None:
    """A finished project's proposed lessons: keep (file in the ledger) or drop each one.

    Nothing reaches the ledger without this. A kept lesson stays "proposed" there
    (advice from one project) until outcomes confirm it; a dropped one never returns.
    """
    from researchforge.lessons import proposed

    art = (
        project
        if project.name.startswith(".overnight_")
        else next(iter(sorted(project.glob(".overnight_*"))), None)
    )
    if art is None:
        typer.echo(f"No Kaggle project in {project}.", err=True)
        raise typer.Exit(1)
    waiting = proposed.pending(art)

    def nums(text: str) -> list[int]:
        try:
            return [int(x) for x in text.replace(" ", "").split(",") if x]
        except ValueError:
            typer.echo(f"Not numbers: {text!r}", err=True)
            raise typer.Exit(1) from None

    picks = [x["n"] for x in waiting] if keep_all else nums(keep)
    if picks or drop:
        try:
            said = proposed.decide(art, picks, nums(drop))
        except ValueError as exc:
            typer.echo(f"Nothing changed: {exc}", err=True)
            raise typer.Exit(1) from None
        typer.echo("; ".join(said))
        waiting = proposed.pending(art)
    if not waiting:
        typer.echo("No proposed lessons wait for you.")
        return
    for x in waiting:
        typer.echo(f"{x['n']}. [{x.get('kind')}] {x['claim']}")
        for e in x.get("evidence") or []:
            if isinstance(e, dict) and e.get("numbers"):
                typer.echo(f"     evidence: {str(e['numbers'])[:220]}")
    typer.echo("Keep with --keep 1,3 (or --keep-all); drop with --drop 2.")


@lessons_app.command("show")
def show_cmd(lesson_id: Annotated[str, typer.Argument(help="L-001")]) -> None:
    """One lesson in full."""
    _synced()
    lesson = ledger.get(lesson_id)
    if lesson is None:
        typer.echo(f"No lesson {lesson_id}.", err=True)
        raise typer.Exit(1)
    typer.echo(json.dumps(lesson, indent=2, ensure_ascii=False))


@lessons_app.command("update")
def update_cmd(
    project: Annotated[
        Path | None,
        typer.Option("--project", help="Also read this Kaggle project's lesson-driven rounds"),
    ] = None,
) -> None:
    """Move confidence from outcomes: rounds that acted on a lesson, and stale ones fade."""
    from researchforge.lessons import outcomes

    _synced()
    changes: list[str] = []
    if project is not None:
        art = (
            project
            if project.name.startswith(".overnight_")
            else next(iter(sorted(project.glob(".overnight_*"))), None)
        )
        if art is None:
            typer.echo(f"No Kaggle project in {project}.", err=True)
            raise typer.Exit(1)
        changes += outcomes.record_project(art, art.name.removeprefix(".overnight_"))
    changes += outcomes.refresh_all()
    typer.echo("\n".join(changes) if changes else "Nothing changed.")


@lessons_app.command("experience")
def experience_cmd(
    project: Annotated[
        Path | None,
        typer.Option("--project", help="Record this Kaggle project's finished rounds first"),
    ] = None,
) -> None:
    """The experience log (5.7): rows per finished round, and the family priors (5.8)."""
    from researchforge.lessons import experience
    from researchforge.lessons.facts import kaggle_facts

    facts: dict[str, list[str]] = {"platform": ["kaggle"]}
    if project is not None:
        art = (
            project
            if project.name.startswith(".overnight_")
            else next(iter(sorted(project.glob(".overnight_*"))), None)
        )
        if art is None:
            typer.echo(f"No Kaggle project in {project}.", err=True)
            raise typer.Exit(1)
        n = experience.record(experience.rows_for_kaggle(art, art.name.removeprefix(".overnight_")))
        typer.echo(f"Recorded {n} finished round(s) from {art.name}.")
        facts = kaggle_facts(art)
    rows = experience.all_rows()
    trusted = sum(1 for r in rows if r["trusted"])
    typer.echo(
        f"{len(rows)} rows from {len({r['project'] for r in rows})} project(s), "
        f"{trusted} with a trusted reward."
    )
    priors = experience.family_priors(facts, rows)
    typer.echo(experience.prior_line(priors) or "No trusted rows match this project's tags yet.")


@lessons_app.command("sync")
def sync_cmd() -> None:
    """Read your edits in lessons.md (they win), then rewrite it from the ledger."""
    try:
        counts = ledger.sync()
    except ledger.LessonError as exc:
        typer.echo(f"lessons.md has an error, so it wasn't read: {exc}", err=True)
        raise typer.Exit(1) from None
    typer.echo(
        f"From lessons.md: {counts['added']} added, {counts['updated']} updated. "
        f"{len(ledger.all_lessons())} lessons in {ledger.db_file()}."
    )
