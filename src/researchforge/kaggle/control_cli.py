"""Human-in-the-loop commands for a running overnight loop.

  researchforge kaggle status <slug>                     where the loop is, in one screen
  researchforge kaggle pause <slug> [--reason]           stop starting new rounds
  researchforge kaggle resume <slug>                     start again
  researchforge kaggle respond <slug> [<id> <answer>]    answer a question the loop asked
  researchforge kaggle compute <slug> <target>           change compute for the next rounds
  researchforge kaggle add-hypothesis <slug> "<idea>"    inject an idea into the pool now
  researchforge kaggle settings <slug> [--notify-level ...] [--submission-policy ...]

None of these interrupt a round that is already running; they take effect at the next
prepare-round / execute-round.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

import typer

from researchforge.kaggle import control
from researchforge.kaggle.cli import kaggle_app
from researchforge.kaggle.gpu_detector import COMPUTE_CHOICES
from researchforge.kaggle.hypothesis_pool import setup_direction as _setup_direction
from researchforge.kaggle.orchestrator import OvernightOrchestrator
from researchforge.kaggle.workspace import (
    atomic_write_json,
    has_setup,
    read_json,
    resolve_artifacts_dir,
)
from researchforge.storage.db import db_connection
from researchforge.utils.output import JsonOption

_LOCAL_TARGETS = {"cpu"}

SlugArg = Annotated[str, typer.Argument(help="Kaggle competition slug or URL")]


def _artifacts(competition: str) -> Path:
    slug = OvernightOrchestrator._parse_slug(competition)
    d = resolve_artifacts_dir(slug, register=False)
    if not (d / "overnight_setup.json").exists():
        typer.secho(
            f"❌ No overnight setup for '{slug}' (looked in {d}). "
            f"Run 'researchforge kaggle overnight {slug}' first.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(1)
    return d


def _repo_project(d: Path) -> dict[str, Any] | None:
    """The repo project sharing this overnight dir's root, if any (read-only)."""
    import sqlite3

    db = d.parent / ".researchforge" / "researchforge.db"
    if not db.is_file():
        return None
    try:
        with db_connection(f"file:{db}?mode=ro", uri=True, timeout=2.0) as conn:
            (count,) = conn.execute("SELECT COUNT(*) FROM experiments").fetchone()
    except sqlite3.Error:
        count = 0
    return {
        "root": str(d.parent),
        "experiments": int(count),
        "next_command": "researchforge autorun --dry-run",
    }


def build_status(d: Path) -> dict[str, Any]:
    """One-screen status, read from the same files the dashboard reads."""
    from researchforge.kaggle.dashboard_state import _best, _read_overnight

    slug = d.name.removeprefix(".overnight_")
    o = _read_overnight(d, slug, [])
    exps = o["experiments"]
    done = [e for e in exps if e.get("status") not in ("running", "stale")]
    best = _best(exps)
    pool = o["hypotheses"]
    blocked = control.blocked_ideas(d)
    untested = [h for h in pool if not h.get("tested")]
    ctl = control.LoopControl.load(d)
    inflight = [e for e in exps if e.get("status") == "running"]
    return {
        "slug": slug,
        "artifacts_dir": str(d),
        # A new chat or `kaggle overnight` resumes a set-up project instead of
        # repeating setup; this is the field they check.
        "set_up": has_setup(d),
        "next_command": f"researchforge kaggle prepare-round {slug}"
        if has_setup(d)
        else f"researchforge kaggle overnight {slug}",
        # Runs driven by repo autorun live in the repo project, not experiment_log.db.
        "repo_project": _repo_project(d),
        "paused": ctl.paused,
        "pause_reason": ctl.pause_reason,
        "compute": o["setup"]["gpu"] or "cpu",
        "baseline": o["setup"]["baseline_cv"],
        "metric": o["competition"]["metric"],
        "direction": o["competition"]["direction"],
        "rounds_completed": len(done),
        "running": [{"round": e.get("num"), "title": e.get("title")} for e in inflight],
        "best": {"round": best.get("num"), "metric": best.get("metric"), "title": best.get("title")}
        if best
        else None,
        "hypotheses": {
            "untested": len(untested),
            "blocked_by_questions": len([h for h in untested if h.get("idea") in blocked]),
            "total": len(pool),
        },
        "open_questions": [asdict(i) for i in control.open_interactions(d)],
        "settings": {
            "notification_level": ctl.notification_level,
            "submission_policy": ctl.submission_policy,
            "kaggle_gpu_daily_cap": ctl.kaggle_gpu_daily_cap,
            "kaggle_gpu_runs_today": control.kaggle_gpu_runs_today(d),
        },
        "merge_candidate": o["merge_candidate"],
        "next_sensor_cycle": (read_json(d / "monitor_state.json", {}) or {}).get("next_cycle_at"),
    }


@kaggle_app.command("status")
def status_cmd(
    competition: SlugArg,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output")] = False,
) -> None:
    """Where the loop is: paused?, running round, best result, pool, open questions."""
    st = build_status(_artifacts(competition))
    if as_json:
        typer.echo(json.dumps(st, indent=2, default=str))
        return
    typer.secho(f"\n{st['slug']}", bold=True)
    state = "⏸  PAUSED" + (f" — {st['pause_reason']}" if st["pause_reason"] else "")
    typer.echo(f"  State:      {state if st['paused'] else '▶  active'}")
    typer.echo(f"  Compute:    {st['compute']}")
    typer.echo(f"  Baseline:   {st['baseline']}  ({st['metric']}, {st['direction']})")
    best = st["best"]
    typer.echo(
        f"  Best:       R{best['round']} = {best['metric']}  {best['title'] or ''}"
        if best
        else "  Best:       no scored round yet"
    )
    typer.echo(f"  Rounds:     {st['rounds_completed']} completed")
    for r in st["running"]:
        typer.echo(f"  Running:    R{r['round']} {r['title'] or ''}")
    h = st["hypotheses"]
    typer.echo(
        f"  Ideas:      {h['untested']} untested of {h['total']}"
        + (
            f" ({h['blocked_by_questions']} waiting on your answer)"
            if h["blocked_by_questions"]
            else ""
        )
    )
    s = st["settings"]
    cap = s["kaggle_gpu_daily_cap"]
    typer.echo(
        f"  Settings:   notify={s['notification_level']}  submit={s['submission_policy']}  "
        f"kaggle-gpu today={s['kaggle_gpu_runs_today']}" + (f"/{cap}" if cap else "")
    )
    if st["merge_candidate"]:
        typer.echo("  🔀 Merge opportunity — see prepare-round output")
    if st["open_questions"]:
        typer.secho(f"\n  {len(st['open_questions'])} question(s) for you:", fg=typer.colors.YELLOW)
        for q in st["open_questions"]:
            opts = f"  [{' / '.join(q['options'])}]" if q["options"] else ""
            typer.echo(f"    {q['id']}: {q['question']}{opts}")
        typer.echo(f'  Answer: researchforge kaggle respond {st["slug"]} <id> "<answer>"')


@kaggle_app.command("pause")
def pause_cmd(
    competition: SlugArg,
    reason: Annotated[str, typer.Option("--reason", help="Why (shown on the dashboard)")] = "",
) -> None:
    """Stop starting new rounds. A round already running finishes; sensors keep running."""
    d = _artifacts(competition)
    control.pause(d, reason)
    typer.secho(
        "⏸  Paused. prepare-round and execute-round will not start new rounds.",
        fg=typer.colors.YELLOW,
    )
    typer.echo(f"   Resume with: researchforge kaggle resume {d.name.removeprefix('.overnight_')}")


@kaggle_app.command("resume")
def resume_cmd(competition: SlugArg) -> None:
    """Start new rounds again after a pause."""
    d = _artifacts(competition)
    was = control.LoopControl.load(d).paused
    control.resume(d)
    typer.secho("▶  Resumed." if was else "▶  The loop was not paused.", fg=typer.colors.GREEN)


@kaggle_app.command("ask")
def ask_cmd(
    competition: SlugArg,
    question: Annotated[str, typer.Argument(help="The question, in one sentence")],
    options: Annotated[
        str,
        typer.Option(
            "--options",
            help='Allowed answers, separated by | (e.g. "yes|no"), so a comma inside an '
            "answer stays in it. Without a |, commas separate (except inside brackets or "
            "quotes).",
        ),
    ] = "",
    default: Annotated[str, typer.Option("--default", help="Suggested answer")] = "",
    recommend: Annotated[
        str,
        typer.Option(
            "--recommend",
            help="The answer you would pick; the dashboard tags it Recommended, and "
            '"whichever is best" resolves to it. Give --why with it.',
        ),
    ] = "",
    why: Annotated[
        str, typer.Option("--why", help="Why that answer, in one line (shown beside the tag)")
    ] = "",
    blocks: Annotated[
        list[str] | None,
        typer.Option("--blocks", help="An exact pool idea that waits for the answer (repeatable)"),
    ] = None,
    hold: Annotated[
        bool, typer.Option("--hold", help="Start no new round until it is answered")
    ] = False,
    action: Annotated[
        list[str] | None,
        typer.Option(
            "--action",
            help='Settings an answer changes when the person picks it: "<answer> => '
            'compute:kaggle, max_experiments:40" (repeatable, one per answer)',
        ),
    ] = None,
) -> None:
    """Ask the person a question without stopping the loop; it reaches their phone.

    Ideas named with --blocks wait for the answer; everything else keeps running.
    Answers come from the dashboard's bell, `kaggle respond`, or a chat. An answer
    given an --action changes those Run configs settings when the person picks it.
    """
    import os as _os

    from researchforge.kaggle.auto_run import detect_host

    d = _artifacts(competition)
    if _os.environ.get("RESEARCHFORGE_AUTO_RUN") == "1":
        source = f"auto-run ({_os.environ.get('RESEARCHFORGE_DRIVER') or 'agent'})"
    else:
        host = detect_host()[0]
        source = {"claude": "Claude Code chat", "cursor": "Cursor chat"}.get(host, "you")
    opts = control.split_options(options)
    if default and opts and default not in opts:
        typer.secho(f"❌ --default must be one of {opts}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    try:
        actions = dict(control.parse_action(a) for a in action or [])
        item = control.ask(
            d,
            question,
            options=opts,
            default=default,
            blocks=blocks or [],
            holds_loop=hold,
            source=source,
            actions=actions,
            recommended=recommend,
            recommended_why=why,
        )
    except ValueError as exc:
        typer.secho(f"❌ {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from None
    typer.secho(f"✅ Asked {item.id}: {item.question}", fg=typer.colors.GREEN)
    if item.options:  # shown as buttons, one each: a wrong split is plain to see here
        typer.echo("   Answers: " + " · ".join(f"[{o}]" for o in item.options))
    if item.recommended:
        typer.echo(f"   Recommended: {item.recommended}: {item.recommended_why}")
    if item.kind == "submission_approval":
        typer.echo("   It is this round's submission question: answering yes submits it.")
    if item.blocks:
        typer.echo(f"   {len(item.blocks)} idea(s) wait for the answer; the rest keep running.")
    if item.holds_loop:
        typer.echo("   No new round starts until it is answered.")
    for ans, changes in item.actions.items():
        what = ", ".join(f"{k} → {v}" for k, v in changes.items())
        typer.echo(f"   Picking {ans!r} changes Run configs: {what}")
    slug = d.name.removeprefix(".overnight_")
    typer.echo(f'   Answer: researchforge kaggle respond {slug} {item.id} "<answer>"')


@kaggle_app.command("offer-submission")
def offer_submission_cmd(
    competition: SlugArg,
    round_num: Annotated[int, typer.Argument(help="The round to offer, e.g. 21")],
    note: Annotated[
        str, typer.Option("--note", help="What the person should know, e.g. its LB claim")
    ] = "",
) -> None:
    """Ask the person whether to submit one round; their "yes" submits it.

    For a round the loop did not offer by itself, such as a public notebook run
    unscored. Nothing is submitted until the person answers.
    """
    import os as _os

    from researchforge.kaggle.late_rounds import _round_title

    d = _artifacts(competition)
    title = _round_title(d, round_num)
    question = f"Submit R{round_num} '{title}'" + (f" ({note})" if note else "") + " to Kaggle?"
    source = (
        f"auto-run ({_os.environ.get('RESEARCHFORGE_DRIVER') or 'agent'})"
        if _os.environ.get("RESEARCHFORGE_AUTO_RUN") == "1"
        else "you"
    )
    try:
        item = control.ask_submission(d, round_num, question, source=source)
    except ValueError as exc:
        typer.secho(f"❌ {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from None
    slug = d.name.removeprefix(".overnight_")
    typer.secho(f"✅ Asked {item.id}: {item.question}", fg=typer.colors.GREEN)
    typer.echo(f"   Approve: researchforge kaggle respond {slug} {item.id} yes (or the 🔔)")


@kaggle_app.command("respond")
def respond_cmd(
    competition: SlugArg,
    interaction_id: Annotated[str, typer.Argument(help="Question id from `kaggle status`")] = "",
    answer: Annotated[str, typer.Argument(help="Your answer")] = "",
    dismiss: Annotated[
        bool, typer.Option("--dismiss", help="Close it without answering; its ideas run again")
    ] = False,
    comment: Annotated[
        str, typer.Option("--comment", help="Your own words with it; the next proposal reads them")
    ] = "",
) -> None:
    """Answer a question the loop asked. With no id, lists the open questions."""
    d = _artifacts(competition)
    if dismiss:
        try:
            control.dismiss(d, interaction_id, "dismissed in a terminal", comment)
        except (KeyError, ValueError) as exc:
            typer.secho(f"❌ {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(1) from None
        typer.secho(f"✅ {interaction_id} dismissed.", fg=typer.colors.GREEN)
        return
    open_qs = control.open_interactions(d)
    if not interaction_id:
        if not open_qs:
            typer.echo("No open questions.")
            return
        for q in open_qs:
            opts = f"  [{' / '.join(q.options)}]" if q.options else ""
            dflt = f"  (default: {q.default})" if q.default else ""
            typer.echo(f"{q.id}: {q.question}{opts}{dflt}")
            if q.recommended:
                typer.echo(f"    Recommended: {q.recommended}: {q.recommended_why}")
        return
    asked = next((q for q in open_qs if q.id == interaction_id), None)
    if not answer and not (asked is not None and asked.recommended and comment):
        rec = (
            f' (or leave it out and say --comment "whichever is best" to take the '
            f"recommended {asked.recommended!r})"
            if asked is not None and asked.recommended
            else ""
        )
        typer.secho(
            f'❌ Give the answer too: kaggle respond <slug> <id> "<answer>"{rec}',
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(1)
    if asked is not None and asked.kind == "submission_approval":
        from researchforge.kaggle.submission import answer as answer_submission

        slug = d.name.removeprefix(".overnight_")
        try:
            line = answer_submission(d, slug, interaction_id, answer, comment)
        except (KeyError, ValueError) as exc:
            typer.secho(f"❌ {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(1) from None
        typer.secho(f"✅ {line}", fg=typer.colors.GREEN)
        return
    try:
        item = control.respond(d, interaction_id, answer, comment)
    except (KeyError, ValueError) as exc:
        typer.secho(f"❌ {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from None
    typer.secho(f"✅ {item.id} answered: {item.answer}", fg=typer.colors.GREEN)
    for change in item.applied:
        typer.echo(f"   Run configs: {change}")
    if item.blocks:
        typer.echo(f"   {len(item.blocks)} idea(s) it was blocking are runnable again.")


@kaggle_app.command("compute")
def compute_cmd(
    competition: SlugArg,
    target: Annotated[str, typer.Argument(help=f"One of: {COMPUTE_CHOICES}")],
) -> None:
    """Switch compute for the next rounds.

    Refuses targets the data policy forbids, and ssh / cloud until they are configured.
    """
    from researchforge.kaggle.run_config import set_compute

    d = _artifacts(competition)
    try:
        before, backend = set_compute(d, target)
    except ValueError as e:
        typer.secho(f"❌ {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from None
    typer.secho(f"✅ Compute: {before} → {backend} (from the next round)", fg=typer.colors.GREEN)


@kaggle_app.command("queue")
def queue_cmd(
    competition: SlugArg,
    cancel: Annotated[int, typer.Option("--cancel", help="Take this round out of the queue")] = 0,
) -> None:
    """The submission queue: rounds you approved that wait for Kaggle to take them.

    The monitor sends them in the order you approved them, as soon as Kaggle can take one
    (today's limit, a submission still being sent or scored). --cancel R takes one out.
    """
    from researchforge.kaggle import submit_queue

    d = _artifacts(competition)
    if cancel:
        try:
            item = submit_queue.cancel(d, cancel)
        except KeyError as e:
            typer.secho(f"❌ {e.args[0]}", fg=typer.colors.RED, err=True)
            raise typer.Exit(1) from None
        typer.secho(f"✅ R{item.round} is no longer queued; nothing was sent.", fg="green")
        return
    q = submit_queue.pending(d)
    if not q:
        typer.echo("Nothing queued.")
    for n, i in enumerate(q, 1):
        typer.echo(f"{n}. R{i.round} {i.title[:60]} (approved {i.approved_at[:16]})")
        if i.wait:
            typer.echo(f"   waiting: {i.wait}")
    for i in submit_queue.view(d)["recent"]:
        typer.echo(f"   {i['state']}: R{i['round']} {i['detail'][:100]}")


@kaggle_app.command("close-report")
def close_report_cmd(
    competition: SlugArg,
    show: Annotated[bool, typer.Option("--print", help="Print the report too")] = False,
) -> None:
    """Write the close report now: what the finished competition taught, from private scores.

    The monitor writes it on its own once the competition has ended and Kaggle shows
    private scores. This writes it whenever private scores exist, ended or not. Reads
    submissions.json and the experiment log only; proposed lessons go in a file of their own.
    """
    from researchforge.kaggle import close_report

    d = _artifacts(competition)
    facts = read_json(d / "facts.json", {}) or {}
    rep = close_report.build(d, maximize=str(facts.get("metric_direction") or "") != "minimize")
    if rep is None:
        typer.secho(
            "❌ No submission has a private score yet: Kaggle shows them when the "
            "competition closes.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(1)
    close_report.write(d, rep)
    typer.secho(f"✅ Wrote {d / close_report.REPORT_MD}", fg=typer.colors.GREEN)
    typer.echo(f"   Proposed lessons: {d / close_report.LESSONS_FILE}")
    for line in rep.headline:
        typer.echo(f"   · {line}")
    if show:
        typer.echo("")
        typer.echo(close_report.render_md(rep))


@kaggle_app.command("add-hypothesis")
def add_hypothesis_cmd(
    competition: SlugArg,
    idea: Annotated[str, typer.Argument(help="The idea, in one sentence")],
    rationale: Annotated[str, typer.Option("--rationale")] = "",
    priority: Annotated[int, typer.Option("--priority", help="1 = try first")] = 1,
) -> None:
    """Inject your own idea into the pool now; the next prepare-round sees it first."""
    d = _artifacts(competition)
    pool_path = d / "pending_hypotheses.json"
    pool: list[dict[str, Any]] = read_json(pool_path, []) or []
    if any(h.get("idea") == idea for h in pool):
        typer.echo("That idea is already in the pool.")
        return
    pool.insert(
        0,
        {
            "idea": idea,
            "rationale": rationale,
            "source": "user",
            "priority": priority,
            "tested": False,
        },
    )
    atomic_write_json(pool_path, pool)
    typer.secho(f"✅ Added to the pool ({len(pool)} ideas).", fg=typer.colors.GREEN)


@kaggle_app.command("draft")
def draft_cmd(
    competition: SlugArg,
    start: Annotated[
        bool, typer.Option("--start", help="Make a draft from gather-facts' output")
    ] = False,
    form_json: Annotated[
        str, typer.Option("--form-json", help="Answers to merge into the draft (JSON)")
    ] = "",
    run: Annotated[bool, typer.Option("--run", help="Run the draft's setup now")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print the draft as JSON")] = False,
) -> None:
    """A setup in progress, shared with the dashboard's New competition page.

    The dashboard saves its answers here; /overnight reads them instead of asking again.
    A chat can also save answers (--start, --form-json) for the person to finish on the
    dashboard, or run the setup itself (--run) — the same commands either way.
    """
    import subprocess
    import sys

    from researchforge.kaggle import new_project as np

    slug = np.parse_slug(competition)
    d = resolve_artifacts_dir(slug, register=False)
    draft = np.load_draft(d)
    if start:
        facts = read_json(d / "facts.json", None)
        if not isinstance(facts, dict):
            typer.secho(f"❌ Run: researchforge kaggle gather-facts {slug}", fg="red", err=True)
            raise typer.Exit(1)
        form = (draft or {}).get("form") or np.default_form(facts)
        draft = np.save_draft(
            d,
            {"slug": slug, "root": str(d.parent), "via": "chat", "facts": facts,
             "form": form, "status": "answering"},
        )  # fmt: skip
        from researchforge.kaggle.workspace import register_overnight_dir

        register_overnight_dir(slug, d)
    if draft is None:
        typer.echo(f"No setup draft for {slug} (looked in {d}).")
        raise typer.Exit(1)
    if form_json:
        try:
            patch = json.loads(form_json)
        except ValueError as exc:
            typer.secho(f"❌ --form-json: {exc}", fg="red", err=True)
            raise typer.Exit(1) from None
        form = dict(draft.get("form") or {})
        for k, v in patch.items():  # one level deep: {"colab": {"gpu": "L4"}} keeps the plan
            form[k] = (
                {**form[k], **v} if isinstance(v, dict) and isinstance(form.get(k), dict) else v
            )
        draft = np.save_draft(d, {"form": form})
    form = draft.get("form") or {}
    try:
        cmds = np.setup_commands(slug, form, draft.get("facts") or {}) if form else []
        problem = ""
    except ValueError as exc:
        cmds, problem = [], str(exc)
    missing = np.missing_keys(form) if form else []
    if as_json:
        typer.echo(json.dumps({**draft, "commands": cmds, "problem": problem,
                               "missing_keys": missing}, indent=2))  # fmt: skip
    elif not run:
        typer.echo(f"Setup draft for {slug} — {draft.get('status')} (from {draft.get('via')})")
        typer.echo(f"   {d}")
        if problem:
            typer.secho(f"   ⚠️  {problem}", fg="yellow")
        for k in missing:
            typer.echo(f"   🔑 needs {k}: researchforge kaggle keys open {k}")
        for c in cmds:
            typer.echo("   researchforge kaggle " + " ".join(c))
        typer.echo("   Finish it on the dashboard (New competition) or with --run.")
    if not run:
        return
    if problem or missing:
        typer.secho(f"❌ {problem or 'set these keys first: ' + ', '.join(missing)}", fg="red")
        raise typer.Exit(1)
    np.save_draft(d, {"status": "setting_up"})
    for c in cmds:
        typer.secho("→ researchforge kaggle " + " ".join(c), bold=True)
        if subprocess.run([sys.executable, "-m", "researchforge", "kaggle", *c],
                          cwd=d.parent, check=False).returncode != 0:  # fmt: skip
            np.save_draft(d, {"status": "answering"})
            typer.secho("❌ That step failed; the draft is kept. Fix it and --run again.", fg="red")
            raise typer.Exit(1)
    if str(form.get("ntfy_topic") or "").strip():
        from researchforge.kaggle.run_config import set_field

        set_field(d, "ntfy_topic", str(form["ntfy_topic"]).strip(), via="cli")
    (d / np.DRAFT_FILE).unlink(missing_ok=True)
    typer.secho(f"✅ {slug} is set up.", fg="green")


@kaggle_app.command("steer")
def steer_cmd(
    competition: SlugArg,
    text: Annotated[str, typer.Argument(help="The direction, or the reply with --reply")] = "",
    standing: Annotated[
        bool, typer.Option("--standing", help="Keep it for every round until removed")
    ] = False,
    reply_to: Annotated[
        str, typer.Option("--reply", help="Answer this direction id (the proposer does this)")
    ] = "",
    remove: Annotated[str, typer.Option("--remove", help="Remove this direction id")] = "",
    rounds: Annotated[
        int, typer.Option("--rounds", help="How many rounds must follow it (next-round only)")
    ] = 1,
    order: Annotated[
        str, typer.Option("--order", help="Comma-separated direction ids to put first, in order")
    ] = "",
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON")] = False,
) -> None:
    """Steer the research: add a direction, answer one, remove one, reorder — or list them.

    Without --standing a direction is for the next round (or --rounds N): it goes to the
    top of Up next and stays until that many rounds have followed it. The next
    prepare-round hands it to the proposer, who answers it once with --reply.
    """
    from researchforge.kaggle import steering

    d = _artifacts(competition)
    try:
        if reply_to:
            hit = steering.reply(d, reply_to, text)
            typer.secho(f"✅ Replied to {hit.id}.", fg=typer.colors.GREEN)
            return
        if remove:
            hit = steering.remove(d, remove)
            typer.secho(f"✅ Removed {hit.id}: {hit.text}", fg=typer.colors.GREEN)
            return
        if order.strip():
            steering.reorder(d, [i.strip() for i in order.split(",") if i.strip()])
            typer.secho("✅ Reordered.", fg=typer.colors.GREEN)
        elif text.strip():
            kind = "standing" if standing else "next"
            hit = steering.add(d, text, kind, via="cli", rounds=rounds)
            when = (
                "every round until removed"
                if standing
                else "the next round"
                if rounds == 1
                else f"the next {rounds} rounds"
            )
            typer.secho(f"✅ {hit.id} added at the top of Up next, for {when}.", fg="green")
            return
    except (KeyError, ValueError) as exc:
        typer.secho(f"❌ {str(exc).strip(chr(39))}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from None
    items = steering.load(d)
    if as_json:
        typer.echo(json.dumps([asdict(i) for i in items], indent=2))
        return
    if not items:
        typer.echo("No directions yet.")
    for i in items:
        followed = f", followed by R{', R'.join(map(str, i.followed_by))}" if i.followed_by else ""
        typer.echo(f"{i.id} [{i.kind}, {i.status}{followed}] {i.text}")
        for r in i.replies:
            typer.echo(f"    ↳ {r['by']}: {r['text']}")
        for x in i.declined:
            typer.echo(f"    ✗ declined by R{x['round']}: {x['reason']}")
    queue = steering.up_next(d)
    if queue:
        typer.echo("\nUp next:")
        for item in queue:
            typer.echo(f"  {item['place']}. [{item['id']}] {item['text'][:120]}")


@kaggle_app.command("pin")
def pin_cmd(
    competition: SlugArg,
    idea: Annotated[
        str, typer.Argument(help="A pool idea, as prepare-round shows it, or its p-id")
    ] = "",
    place: Annotated[
        int, typer.Option("--place", help="Its place among pinned ideas (1 = first)")
    ] = 0,
    remove: Annotated[bool, typer.Option("--remove", help="Unpin it")] = False,
) -> None:
    """Pin an idea so it is tried before the engine's ranking — or list pinned ideas.

    Pinned ideas come after your next-round directions in Up next, in the order you set.
    """
    from researchforge.kaggle import hypothesis_pool as pool

    d = _artifacts(competition)
    try:
        if idea.strip():
            pins = pool.unpin(d, idea) if remove else pool.pin(d, idea, place or None)
            typer.secho("✅ " + ("Unpinned." if remove else "Pinned."), fg=typer.colors.GREEN)
        else:
            pins = pool.pinned(d)
    except ValueError as exc:
        typer.secho(f"❌ {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from None
    if not pins:
        typer.echo("No pinned ideas.")
    for h in pins:
        typer.echo(f"  {h['pin']}. [{h['pin_id']}] {str(h['idea'])[:140]}")


@kaggle_app.command("skip-idea")
def skip_idea_cmd(
    competition: SlugArg,
    idea: Annotated[str, typer.Argument(help="The pool idea, as prepare-round shows it")],
    reason: Annotated[str, typer.Option("--reason", help="Why it cannot run")] = "",
) -> None:
    """Take an idea out of the pool's ranking (it stays listed as skipped, with the reason)."""
    from researchforge.kaggle.hypothesis_pool import skip_idea

    d = _artifacts(competition)
    if not reason.strip():
        typer.secho("❌ Say why with --reason.", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    hit = skip_idea(d, idea, reason.strip())
    if hit is None:
        typer.secho(f"❌ No untested pool idea matches: {idea!r}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    typer.secho(f"✅ Skipped: {hit}", fg=typer.colors.GREEN)


@kaggle_app.command("settings")
def settings_cmd(
    competition: SlugArg,
    notify_level: Annotated[
        str | None,
        typer.Option(
            "--notify-level", help="verbose = every result · balanced · minimal = candidates only"
        ),
    ] = None,
    submission_policy: Annotated[
        str | None,
        typer.Option(
            "--submission-policy",
            help=(
                "aggressive = any improved round · balanced = an improved round that left a "
                "notebook or file to submit · conservative = only when asked"
            ),
        ),
    ] = None,
    kaggle_gpu_daily_cap: Annotated[
        int | None,
        typer.Option(
            "--kaggle-gpu-daily-cap", help="Max Kaggle GPU experiments per day (0 = no cap)"
        ),
    ] = None,
    metric_direction: Annotated[
        str | None,
        typer.Option(
            "--metric-direction",
            help="maximize (higher is better) or minimize (lower is better), if setup got it wrong",
        ),
    ] = None,
    ntfy_topic: Annotated[
        str | None,
        typer.Option(
            "--ntfy-topic",
            help="This competition's ntfy topic for phone alerts ('' = use the machine-wide one)",
        ),
    ] = None,
    arxiv_query: Annotated[
        str | None,
        typer.Option(
            "--arxiv-query",
            help="The daily arXiv scan's search, e.g. 'all:addition AND all:chain' "
            "('' = built from the competition's own description)",
        ),
    ] = None,
) -> None:
    """Show or change notification level, submission policy, the Kaggle GPU cap, the
    phone-alert topic, the arXiv search and which way the metric improves."""
    d = _artifacts(competition)
    if arxiv_query is not None:
        from researchforge.kaggle.run_config import arxiv_query as _query
        from researchforge.kaggle.run_config import set_arxiv_query

        set_arxiv_query(d, arxiv_query)
        typer.echo(f"arXiv search: {_query(d)}")
    if metric_direction is not None:
        _set_metric_direction(d, metric_direction)
    if ntfy_topic is not None:
        from researchforge.kaggle.run_config import set_ntfy_topic

        set_ntfy_topic(d, ntfy_topic)
    from researchforge.kaggle.run_config import set_control

    for field, value in (
        ("notification_level", notify_level),
        ("submission_policy", submission_policy),
        ("kaggle_gpu_daily_cap", kaggle_gpu_daily_cap),
    ):
        if value is None:
            continue
        try:
            set_control(d, field, value)
        except ValueError as exc:
            typer.secho(f"❌ {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(1) from None
    ctl = control.LoopControl.load(d)
    typer.echo(
        f"notification_level={ctl.notification_level}  submission_policy={ctl.submission_policy}  "
        f"kaggle_gpu_daily_cap={ctl.kaggle_gpu_daily_cap or 'none'}  "
        f"metric_direction={_setup_direction(d)}"
    )
    topic, where = control.notify_topic(d)
    typer.echo(f"phone alerts: {f'ntfy topic {topic} ({where})' if topic else 'off (no topic)'}")


def _set_metric_direction(d: Path, direction: str) -> None:
    """Point every reader of the direction the same way (see run_config)."""
    from researchforge.kaggle.experiment_loop import load_rounds
    from researchforge.kaggle.run_config import set_metric_direction

    try:
        before, direction = set_metric_direction(d, direction)
    except ValueError as exc:
        typer.secho(f"❌ --{exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from None
    typer.secho(f"✅ Metric direction: {before} → {direction}", fg=typer.colors.GREEN)
    done = len(load_rounds(d / "experiment_log.db"))
    if before != direction and done:
        typer.secho(
            f"⚠️  {done} finished round(s) were judged {before}. Their recorded scores and "
            "improved flags are unchanged; if a script reported a flipped score to work "
            "around the old direction, change it to print the real score.",
            fg=typer.colors.YELLOW,
        )


@kaggle_app.command("cost")
def cost_cmd(
    competition: SlugArg,
    since: Annotated[
        str, typer.Option("--since", help="Only launches started at or after (YYYY-MM-DD[THH:MM])")
    ] = "",
    until: Annotated[
        str, typer.Option("--until", help="Only launches started before (YYYY-MM-DD[THH:MM])")
    ] = "",
    run_id: Annotated[
        str, typer.Option("--run-id", help="Only one run's launches (RESEARCHFORGE_RUN_ID)")
    ] = "",
    as_json: Annotated[bool, typer.Option("--json", help="Print the ledger as JSON")] = False,
) -> None:
    """What auto-run's launches cost, one line each, with the total for a run.

    On a Claude plan the dollars are a Max-quota estimate (the plan's quota used up,
    not money charged); with an API key they are billed. Rounds you drive from your
    own chat are not in it.
    """
    print_ledger(_artifacts(competition), since, until, run_id, as_json)


def print_ledger(folder: Path, since: str, until: str, run_id: str, as_json: bool) -> None:
    """The ledger in ``folder`` for a window and run, as text or JSON (shared with repos)."""
    from datetime import datetime

    from researchforge.kaggle import launch_ledger as ll

    try:
        start = datetime.fromisoformat(since) if since else None
        end = datetime.fromisoformat(until) if until else None
    except ValueError:
        typer.secho("❌ --since/--until take a date: YYYY-MM-DD or YYYY-MM-DDTHH:MM", err=True)
        raise typer.Exit(1) from None
    from researchforge.kaggle.token_log import TOKEN_LOG

    rows = ll.read(folder, start, end, run_id)
    # Every metered AI call in the window, launch or not (a killed launch writes no
    # ledger line; its calls are still in the token log). Not narrowed by --run-id.
    calls = ll.calls_spend(folder / TOKEN_LOG, 0, start, end) if not run_id else None
    if as_json:
        out = {**ll.summary(rows), "rows": rows}
        if calls is not None:
            out["metered_calls"] = calls
        typer.echo(json.dumps(out, indent=2))
        return
    if rows:
        for line in ll.report_lines(rows):
            typer.echo(line)
    else:
        typer.echo(f"No auto-run launches in {folder / ll.LEDGER_FILE} for that selection.")
    if calls and calls.get("calls"):
        cost = calls.get("cost_usd")
        typer.echo(
            f"Every metered AI call in this window: {calls['calls']} call(s), "
            + (f"${cost:.2f} as the AI reported it" if cost is not None else "no reported cost")
            + (
                f", a lower bound ({calls['unpriced_calls']} recorded no cost)"
                if calls.get("unpriced_calls") and cost is not None
                else ""
            )
            + ". With Claude Code on a Claude plan that is a Max-quota estimate, not money "
            "charged."
        )


@kaggle_app.command("auto-run")
def auto_run_cmd(
    competition: SlugArg,
    on: Annotated[
        bool | None,
        typer.Option("--on/--off", help="Turn the auto_run_sensor on or off for this project"),
    ] = None,
    driver: Annotated[
        str | None,
        typer.Option(
            "--driver",
            help="claude (Claude Code), cursor (Cursor agent), byok (API key), or auto: "
            "match how this project runs (the default the first time)",
        ),
    ] = None,
    rounds: Annotated[int | None, typer.Option("--rounds", help="Rounds per launch (1-20)")] = None,
    daily_max: Annotated[
        int | None, typer.Option("--daily-max", help="Most rounds per day, all launches (1-100)")
    ] = None,
    max_minutes: Annotated[
        int | None, typer.Option("--max-minutes", help="Stop a launch after this long")
    ] = None,
    model: Annotated[
        str | None, typer.Option("--model", help="Model for the claude / cursor driver")
    ] = None,
    cli_path: Annotated[
        str | None, typer.Option("--cli-path", help="Path to the claude / cursor-agent binary")
    ] = None,
    stop: Annotated[
        bool, typer.Option("--stop", help="Stop the launch that is running now")
    ] = False,
    now: Annotated[
        bool, typer.Option("--now", help="Check the gates and start a launch now")
    ] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Show the gates and the exact command; start nothing")
    ] = False,
) -> None:
    """Run experiments automatically when the pool has untested ideas.

    Each monitor cycle the auto_run_sensor starts up to --rounds rounds with the
    chosen driver, unless the loop is paused, a question is open, a round is
    running, the pool is empty or today's limit is reached. It never submits.
    Keys for unattended runs go in ~/.config/researchforge/auto_run.env (mode 600).
    """
    from researchforge.kaggle import auto_run as ar
    from researchforge.kaggle import sensors as _sensors

    d = _artifacts(competition)
    slug = OvernightOrchestrator._parse_slug(competition)
    cfg = ar.AutoRunConfig.load(d)
    suggested, why = ar.suggested_driver(d)
    if driver == "auto":
        driver = suggested
    if driver is not None:
        if driver not in ar.DRIVERS:
            typer.secho(
                f"❌ --driver must be one of {', '.join(ar.DRIVERS)}", fg=typer.colors.RED, err=True
            )
            raise typer.Exit(1)
        if driver != cfg.driver:
            cfg = ar.set_driver(d, driver)  # keeps the setup file in step
    for name, value in (
        ("rounds_per_launch", rounds),
        ("max_rounds_per_day", daily_max),
        ("max_minutes", max_minutes),
        ("model", model),
        ("cli_path", cli_path),
    ):
        if value is not None:
            setattr(cfg, name, value)
    changed = any(v is not None for v in (driver, rounds, daily_max, max_minutes, model, cli_path))
    changed = changed or (on is True and not (d / ar.CONFIG_FILE).exists())  # keep the detected one
    if changed:
        cfg.save(d)
        cfg = ar.AutoRunConfig.load(d)  # clamped
    if on is not None:
        _sensors.set_enabled(d, slug, ar.SENSOR, on)
    enabled = _sensors.is_enabled(_sensors.load_config(d, slug), ar.SENSOR)

    if stop:
        stopped = ar.stop_launch(d)
        if stopped is None:
            typer.echo("No launch is running.")
        else:
            how = (
                f"didn't stop within {ar.STOP_WAIT_SECONDS} s of the request, so it was killed"
                if stopped.get("forced")
                else f"stopped after {stopped['waited_seconds']} s"
            )
            typer.secho(
                f"✅ The {stopped['driver']} launch (pid {stopped['pid']}) {how}. Rounds it "
                "finished are kept.",
                fg=typer.colors.GREEN,
            )
        return
    ready = ar.readiness(cfg)
    blockers = ar.gates(d, cfg)
    running = ar.current_launch(d)
    last = ar.load_state(d).get("last") or {}
    typer.echo(
        f"Auto-run: {'ON' if enabled else 'off'} · driver {cfg.driver} · {cfg.rounds_per_launch} "
        f"round(s) per launch · at most {cfg.max_rounds_per_day}/day · stop after "
        f"{cfg.max_minutes} min"
    )
    match = (
        "matches how this project runs" if cfg.driver == suggested else f"suggested: {suggested}"
    )
    typer.echo(f"  Why:     {match} — {why}")
    typer.echo(f"  Driver:  {'ready' if ready.ready else 'NOT READY'} — {ready.detail}")
    if ready.fix:
        typer.echo(f"           fix: {ready.fix}")
    if running:
        typer.echo(
            f"  Running: {running['driver']} since {running['started_at']} (pid {running['pid']})"
        )
    if last:
        err = f" — {last['error']}" if last.get("error") else ""
        typer.echo(
            f"  Last:    {last.get('status')} at {last.get('finished_at', '?')}, "
            f"{last.get('rounds_run', 0)} round(s){err}"
        )
    typer.echo(
        "  Gates:   " + ("all clear" if not blockers else "waiting — " + "; ".join(blockers))
    )
    if enabled and not now and not dry_run:
        typer.echo(
            "  Starts on the next monitor cycle (or now: "
            f"researchforge kaggle auto-run {slug} --now)."
        )
    if dry_run:
        cmd = ar.build_command(d, slug, cfg)
        shown = [a if len(a) < 120 else a[:117] + "..." for a in cmd]
        typer.echo("  Command: " + " ".join(f'"{a}"' if " " in a else a for a in shown))
        typer.echo(f"  In:      {d.parent}")
        return
    if now:
        if running:
            typer.echo("  A launch is already running.")
            return
        if blockers or not ready.ready:
            typer.secho(
                "❌ Not starting: " + "; ".join(blockers or [ready.detail]),
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(1)
        rec = ar.launch(d, slug, cfg)
        typer.secho(
            f"✅ Started {cfg.driver} for up to {cfg.rounds_per_launch} round(s), "
            f"pid {rec['pid']}. Log: {d / ar.LOG_FILE}",
            fg=typer.colors.GREEN,
        )


@kaggle_app.command("auto-run-key")
def auto_run_key_cmd(
    name: Annotated[
        str, typer.Argument(help="CLAUDE_CODE_OAUTH_TOKEN, CURSOR_API_KEY or an AI API key")
    ],
) -> None:
    """Store a token or API key for unattended auto-run, typed at a hidden prompt.

    Run it yourself in a terminal. The value goes to ~/.config/researchforge/auto_run.env
    (mode 600) and is passed only to the auto-run driver. It is never printed.
    """
    import sys as _sys

    from researchforge.kaggle import auto_run as ar

    if name not in ar.STORABLE_KEYS:
        typer.secho(f"❌ Use one of: {', '.join(ar.STORABLE_KEYS)}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    if not _sys.stdin.isatty():
        typer.secho(
            "❌ Run this in your own terminal: the value is typed at a hidden prompt, "
            "never passed by another program.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(1)
    value = typer.prompt(name, hide_input=True).strip()
    path = ar.store_key(name, value)
    typer.secho(f"✅ Saved {name} to {path} (mode 600).", fg=typer.colors.GREEN)


_DRIVER_NAMES = {"claude": "Claude Code", "cursor": "Cursor agent", "byok": "API key"}


@kaggle_app.command("driver")
def driver_cmd(
    competition: SlugArg,
    driver: Annotated[
        str | None,
        typer.Argument(help="claude, cursor or byok — omit to see the current one"),
    ] = None,
    model: Annotated[str | None, typer.Option("--model", help="Model for this driver")] = None,
    sensors: Annotated[
        bool | None,
        typer.Option(
            "--sensors/--no-sensors",
            help="Route the sensors' AI calls (notebook ideas, arXiv, re-synthesis) "
            "through this driver",
        ),
    ] = None,
) -> None:
    """Show or switch the project's driver: who runs rounds and sensors unattended.

    Switching takes effect at the next auto-run launch and sensor call. A launch
    already running finishes on its driver (stop it with `kaggle auto-run --stop`).
    """
    from researchforge.kaggle import auto_run as ar

    d = _artifacts(competition)
    cfg = ar.AutoRunConfig.load(d)
    if driver is not None or model is not None or sensors is not None:
        try:
            cfg = ar.set_driver(d, driver or cfg.driver, model=model, route_sensors=sensors)
        except ValueError as exc:
            typer.secho(f"❌ {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(1) from None
        typer.secho(f"✅ Driver: {_DRIVER_NAMES[cfg.driver]}", fg=typer.colors.GREEN)
    ready = ar.readiness(cfg)
    running = ar.current_launch(d)
    typer.echo(
        f"Driver: {_DRIVER_NAMES[cfg.driver]}{' · model ' + cfg.model if cfg.model else ''} · "
        f"sensors {'use it' if cfg.route_sensors and cfg.driver != 'byok' else 'use an API key'}"
    )
    typer.echo(f"  {'✅ ready' if ready.ready else '⚠️  not ready'} — {ready.detail}")
    typer.echo("  Setup:")
    for step in ar.setup_steps(cfg.driver):
        typer.echo(f"    • {step}")
    if running and running.get("driver") != cfg.driver:
        typer.echo(
            f"  A {running['driver']} launch is still running; the next one uses "
            f"{_DRIVER_NAMES[cfg.driver]}."
        )


_BYOK_PROVIDERS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
}


@kaggle_app.command("driver-login")
def driver_login_cmd(
    driver: Annotated[str, typer.Argument(help="claude, cursor, byok or colab")],
    provider: Annotated[
        str | None,
        typer.Option("--provider", help="byok only: anthropic, gemini or openai"),
    ] = None,
) -> None:
    """Sign a driver in for unattended runs — one command, run in your own terminal.

    claude: runs Claude Code's `setup-token` (a browser opens once), then asks you
    to paste the token it prints. cursor: runs `cursor-agent login`. byok: asks for
    your API key. Tokens and keys are saved to ~/.config/researchforge/auto_run.env
    (mode 600) and never printed.
    """
    import subprocess as _sp
    import sys as _sys

    from researchforge.kaggle import auto_run as ar

    if driver not in (*ar.DRIVERS, "colab"):
        typer.secho(f"❌ Use one of: {', '.join(ar.DRIVERS)}, colab", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    if not _sys.stdin.isatty():
        typer.secho(
            "❌ Run this in your own terminal: it signs you in and asks for a token at a "
            "hidden prompt.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(1)

    if driver == "colab":
        from researchforge.kaggle import colab

        if not colab.find_cli():
            if not typer.confirm(
                "Google's Colab CLI is not installed. Install it now "
                "(uv tool install google-colab-cli)?"
            ):
                raise typer.Exit(1)
            ok, last = colab.install()
            if not ok:
                typer.secho(f"❌ Install failed: {last}", fg=typer.colors.RED)
                raise typer.Exit(1)
        typer.echo("Signing in to Colab — open the link it prints, approve, and paste the code.\n")
        _sp.run([colab.find_cli(), "whoami"], check=False)
        st = colab.status()
        if st["signed_in"]:
            typer.secho(
                f"✅ Colab: {st['detail']}. Rounds can run on Colab unattended.",
                fg=typer.colors.GREEN,
            )
            return
        typer.secho(f"⚠️  Still not signed in: {st['detail']}", fg=typer.colors.YELLOW)
        raise typer.Exit(1)

    if driver == "byok":
        name = provider or typer.prompt("Provider (anthropic, gemini, openai)", default="anthropic")
        key_name = _BYOK_PROVIDERS.get(name.strip().lower())
        if key_name is None:
            typer.secho("❌ Provider must be anthropic, gemini or openai", fg=typer.colors.RED)
            raise typer.Exit(1)
        ar.store_key(key_name, typer.prompt(f"{key_name}", hide_input=True).strip())
    else:
        binary = ar.find_binary(driver)
        if not binary:
            install = (
                "npm i -g @anthropic-ai/claude-code"
                if driver == "claude"
                else "curl https://cursor.com/install -fsS | bash"
            )
            typer.secho(f"❌ Not installed. Install it first: {install}", fg=typer.colors.RED)
            raise typer.Exit(1)
        if driver == "claude":
            typer.echo("Running Claude Code's setup-token — finish the sign-in in your browser.\n")
            if _sp.run([binary, "setup-token"], check=False).returncode != 0:
                typer.secho("❌ setup-token did not finish.", fg=typer.colors.RED)
                raise typer.Exit(1)
            token = typer.prompt(
                "\nPaste the token it printed (starts with sk-ant-)", hide_input=True
            ).strip()
            ar.store_key("CLAUDE_CODE_OAUTH_TOKEN", token)
        else:
            typer.echo("Running cursor-agent login — finish the sign-in in your browser.\n")
            if _sp.run([binary, "login"], check=False).returncode != 0:
                typer.secho("❌ cursor-agent login did not finish.", fg=typer.colors.RED)
                raise typer.Exit(1)

    ready = ar.readiness(ar.AutoRunConfig(driver=driver))
    if ready.ready:
        typer.secho(
            f"✅ {_DRIVER_NAMES[driver]} is ready for unattended runs.", fg=typer.colors.GREEN
        )
    else:
        typer.secho(f"⚠️  Still not ready: {ready.detail}. {ready.fix}", fg=typer.colors.YELLOW)
        raise typer.Exit(1)


@kaggle_app.command("final-picks")
def final_picks_cmd(competition: SlugArg) -> None:
    """Which two submissions to select as finals: the trusted best, and a hedge.

    Pick 1 is the best vault score, else the last public best that beat the
    leaderboard's noise (later "bests" inside the noise are flagged as luck), else the
    best public score. Pick 2 is the same choice among the other families. Nothing is
    selected for you: you select the finals on Kaggle.
    """
    from researchforge.kaggle import final_picks

    for line in final_picks.describe(final_picks.for_project(_artifacts(competition))):
        typer.echo(line)


@kaggle_app.command("split")
def split_cmd(
    competition: SlugArg,
    round_num: Annotated[str, typer.Argument(help="The round, e.g. 336")],
    public: Annotated[
        float, typer.Option("--public", help="Gain from public work (an improvement, ≥ 0)")
    ] = 0.0,
    own: Annotated[float, typer.Option("--own", help="Gain from RF's own change (≥ 0)")] = 0.0,
    note: Annotated[str, typer.Option("--note", help="Where the numbers come from")] = "",
) -> None:
    """Record how a round's gain splits between public work and RF's own change.

    For a round whose log doesn't print the split: e.g. a merge that added 0 and a
    search that won 2.75e-5 (--own 2.75e-5). The credit split and the diagnosis read
    it before anything else. A round can also print `RF_SPLIT {"public": …, "own": …}`.
    """
    from researchforge.kaggle import diagnosis

    if public < 0 or own < 0:
        typer.secho(
            "❌ Gains are improvements: give them as numbers ≥ 0", fg=typer.colors.RED, err=True
        )
        raise typer.Exit(1)
    n = _round_number(round_num)
    diagnosis.record_split(_artifacts(competition), n, public, own, note)
    typer.secho(f"✅ R{n}: public {public:g}, own {own:g}", fg=typer.colors.GREEN)


@kaggle_app.command("monitors")
def monitors_cmd(
    repair: Annotated[
        bool,
        typer.Option(
            "--repair",
            help="Do it: rewrite stale launchers and restart those monitors, stop the "
            "monitors of ended competitions, remove ones whose project is gone",
        ),
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON")] = False,
) -> None:
    """Which code each background monitor runs, and which should stop.

    Without --repair it only looks. Monitors whose launcher loads an old development
    checkout first keep that checkout's code (no news sensor, no stop after the end).
    """
    import json as _json

    from researchforge.kaggle import monitors

    found = monitors.plan()
    if as_json and not repair:
        typer.echo(_json.dumps(monitors.as_records(found), indent=2))
        return
    if not found:
        typer.echo("No background monitors installed.")
        return
    for m in found:
        state = f"pid {m.pid}" if m.pid else "not running"
        ended = f", ended {m.ended}" if m.ended else ""
        typer.echo(f"{m.slug}: runs {m.runs} ({state}{ended}) → {m.action}: {m.why}")
    todo = [m for m in found if m.action != "ok"]
    if not repair:
        if todo:
            typer.echo(f"\n{len(todo)} to change. Run with --repair to do it.")
        return
    for line in monitors.repair(todo):
        typer.echo(line)


@kaggle_app.command("idea-add")
def idea_add_cmd(
    competition: SlugArg,
    idea: Annotated[str, typer.Argument(help="The idea, in your own words")],
    url: Annotated[str, typer.Option("--url", help="Where it came from")],
    author: Annotated[str, typer.Option("--author", help="Who to credit")],
    date: Annotated[str, typer.Option("--date", help="The source's date, YYYY-MM-DD")] = "",
    source: Annotated[
        str, typer.Option("--source", help="web, writeup, github, forum, docs, blog or qa")
    ] = "web",
) -> None:
    """Add an idea found on the web to the pool, with its URL and author.

    A replay of a closed competition refuses sources dated after its cutoff.
    """
    from researchforge.kaggle import web_ideas

    try:
        entry = web_ideas.add(
            _artifacts(competition), idea, url=url, author=author, date=date, source=source
        )
    except web_ideas.IdeaRefused as exc:
        typer.echo(f"Not added: {exc}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"Added to the pool: {entry['idea']}  ({entry['credit']})")


@kaggle_app.command("replay-offer")
def replay_offer_cmd(
    competition: SlugArg,
    run: Annotated[
        bool, typer.Option("--run", help="Run the accepted offer's replays now (one by one)")
    ] = False,
    wait_days: Annotated[
        int,
        typer.Option("--wait-days", help="Days after the end to wait for private scores"),
    ] = 0,
) -> None:
    """After the end: the wait for private scores, and the one-time replay offer.

    Shows where an ended competition stands: waiting for its private scores (checked
    once a day), the close report, and the replay offer with its rounds. --wait-days
    changes how long RF waits (30 by default). --run replays the accepted offer's rounds
    one at a time, each after any live competition's round; a "yes" starts it on its own.
    """
    from researchforge.kaggle import control, ending

    art = _artifacts(competition)
    if wait_days:
        ending.set_wait_days(art, wait_days)
        typer.echo(f"RF waits up to {wait_days} days after the end for private scores.")
    state = ending._state(art)
    if run:
        offer_id = state.get("offer_id")
        item = next((i for i in control.load_interactions(art) if i.id == offer_id), None)
        if item is None or item.answer != ending.YES:
            typer.echo("No accepted replay offer: nothing runs without your yes.", err=True)
            raise typer.Exit(1)
        for entry in ending.run_offer(art):
            typer.echo(f"R{entry['round']}: {entry['status']}")
        return
    ended = control.competition_ended(art)
    if ended is None:
        typer.echo("The competition hasn't ended.")
        return
    typer.echo(f"Ended {ended.astimezone():%d %b %Y %H:%M}.")
    if (art / "close_report.json").exists():
        typer.echo("Private scores are out: the close report is written.")
    elif ending.waiting(art):
        typer.echo(
            f"Waiting for private scores: checked once a day, up to {ending.wait_days(art)} days."
        )
    elif state.get("gave_up_at"):
        typer.echo(f"No private scores after {ending.wait_days(art)} days: RF stopped checking.")
    rows = state.get("offer_rounds") or []
    if rows:
        offer_id = state.get("offer_id")
        item = next((i for i in control.load_interactions(art) if i.id == offer_id), None)
        answer = (item.answer or item.status) if item is not None else "unknown"
        typer.echo(f"Replay offer ({answer}): " + ", ".join(f"R{r['round']}" for r in rows))
        for n in state.get("replayed") or []:
            typer.echo(f"  replayed R{n}")


@kaggle_app.command("replay-round")
def replay_round_cmd(
    competition: SlugArg,
    round_num: Annotated[int, typer.Argument(help="The recorded round to replay")],
    gpu: Annotated[bool, typer.Option("--gpu", help="Run on Kaggle GPU (default: CPU)")] = False,
    minutes: Annotated[int, typer.Option("--minutes", help="Wait at most this long")] = 120,
    collect: Annotated[
        str,
        typer.Option("--collect", help="Pick up a replay notebook already pushed (its ref)"),
    ] = "",
    json_out: JsonOption = False,
) -> None:
    """Replay a recorded round of an ENDED competition with the vault.

    Runs the round's recorded code again in a private Kaggle notebook, wrapped in the
    vault, and turns the vault's worst error group into one idea (3.2). Nothing is
    submitted or offered, and only the vault's line comes back: the notebook's log is
    read and deleted. The result goes to replays.json; the round's own records stay as
    they were. Refused while the competition is open: real rounds use execute-round.
    """
    import json

    from researchforge.kaggle import replay

    art = _artifacts(competition)
    slug = OvernightOrchestrator._parse_slug(competition)
    try:
        entry = (
            replay.collect(art, round_num, collect, gpu=gpu, minutes=minutes)
            if collect
            else replay.replay(art, slug, round_num, gpu=gpu, minutes=minutes)
        )
    except ValueError as exc:
        typer.echo(f"Not replayed: {exc}", err=True)
        raise typer.Exit(1) from None
    if json_out:
        typer.echo(json.dumps(entry, indent=2))
        return
    for line in replay.lines(entry):
        typer.echo(line)


@kaggle_app.command("novelty")
def novelty_cmd(
    competition: SlugArg,
    idea: Annotated[str, typer.Argument(help="The idea to check, or '' with --replay")] = "",
    replay: Annotated[
        str,
        typer.Option("--replay", help="Check recorded rounds instead, e.g. 62-87 or 184"),
    ] = "",
    credit: Annotated[str, typer.Option("--credit", help="Who the idea came from, if anyone")] = "",
) -> None:
    """Has someone already done this? Check an idea against public notebooks.

    A public notebook counts only when the monitor saw it run before the idea (now, or
    the round's start with --replay). Verdicts: public_rerun (runs a notebook's code;
    copy budget), published (credited, ranked below untried ideas), tried (one of our
    own earlier rounds), novel. Titles only: every flag names the notebook it matched.
    Reads the project's files; changes nothing.
    """
    from datetime import datetime

    from researchforge.kaggle import novelty

    art = _artifacts(competition)
    if replay:
        first, _, last = replay.partition("-")
        try:
            lo, hi = int(first), int(last or first)
        except ValueError:
            typer.echo("--replay takes a round or a range, e.g. 62-87", err=True)
            raise typer.Exit(1) from None
        rows = novelty.replay(art, lo, hi)
        if not rows:
            typer.echo(f"No recorded rounds between {lo} and {hi}.")
            return
        for n, start, verdict in rows:
            typer.echo(f"R{n} ({start[:16]}): {verdict.line()}")
        kinds = [v.kind for _, _, v in rows]
        typer.echo(
            "\n"
            + ", ".join(f"{kinds.count(k)} {k}" for k in dict.fromkeys(kinds))
            + f" of {len(rows)} rounds"
        )
        return
    if not idea.strip():
        typer.echo("Give an idea to check, or --replay with rounds.", err=True)
        raise typer.Exit(1)
    verdict = novelty.check(art, idea, before=datetime.now().isoformat(), credit=credit)
    typer.echo(verdict.line())
    for m in verdict.matches:
        typer.echo(
            f"  · {m.ref}: seen {m.seen[:16] or '?'}" + (f", {m.result}" if m.result else "")
        )


@kaggle_app.command("github-ideas")
def github_ideas_cmd(
    competition: SlugArg,
    query: Annotated[str, typer.Argument(help="What to search GitHub issues and PRs for")],
    limit: Annotated[int, typer.Option("--limit")] = 8,
) -> None:
    """Search GitHub issues and pull requests (free API, no key) for ideas.

    Prints them with URL, author and date; add the useful ones with `idea-add`. In a
    replay only those opened before its cutoff are searched.
    """
    from researchforge.kaggle import web_ideas

    before = web_ideas.cutoff(_artifacts(competition))
    try:
        found = web_ideas.github_issues(query, before=before, limit=limit)
    except Exception as exc:
        typer.echo(f"GitHub search failed: {type(exc).__name__}: {str(exc)[:160]}", err=True)
        raise typer.Exit(1) from None
    if not found:
        typer.echo("Nothing found." + (f" (opened before {before})" if before else ""))
    for x in found:
        typer.echo(f"{x['date']}  {x['title'][:90]}  — {x['author']}  {x['url']}")


@kaggle_app.command("practice")
def practice_cmd(
    competition: SlugArg,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON")] = False,
) -> None:
    """Grade the pick rule and the reviewer against the private scores.

    For an ended competition whose private scores Kaggle shows: from records only, no
    runs and no submissions.
    """
    import json as _json

    from researchforge.kaggle import practice

    result = practice.grade(_artifacts(competition), competition)
    if result is None:
        typer.echo("No private scores yet: Kaggle shows them after the competition ends.")
        raise typer.Exit(1)
    if as_json:
        typer.echo(_json.dumps(practice.as_record(result), indent=2))
        return
    typer.echo("\n".join(result.lines()))


@kaggle_app.command("review")
def review_cmd(
    competition: SlugArg,
    round_num: Annotated[
        str | None, typer.Argument(help="The round, e.g. 21; default: every improved round")
    ] = None,
) -> None:
    """Try to explain a round's gain away: tampered grader, leak, noise, lucky seed.

    The gain survives only if none holds up on the records (roadmap 4.1). Runs on its
    own before a round is offered for submission; this prints the verdict and the check.
    """
    from researchforge.kaggle import reviewer

    d = _artifacts(competition)
    if round_num:
        rounds = [_round_number(round_num)]
    else:
        import contextlib
        import sqlite3

        with contextlib.closing(
            sqlite3.connect(f"file:{d / 'experiment_log.db'}?mode=ro", uri=True)
        ) as conn:
            rounds = [
                r[0]
                for r in conn.execute(
                    "select round_num from experiments where full_improved = 1 order by round_num"
                )
            ]
    for n in rounds:
        v = reviewer.review_round(d, n)
        if v is None:
            typer.echo(f"R{n}: nothing to review (no scored parent)")
            continue
        mark = "✅ kept" if v.kept else f"❌ {v.explanation}"
        typer.echo(f"R{n}: {mark} — {v.check}")
        for u in v.unchecked:
            typer.echo(f"     not checked: {u}")


@kaggle_app.command("diagnose")
def diagnose_cmd(competition: SlugArg) -> None:
    """Write a sealed diagnosis: where the project stands, why, and what it tests next.

    From ResearchForge's own records only: the best score and how it was reached, 3-5
    bottlenecks with estimated gains and how each was derived, at most two proposed
    changes with their cheapest decisive experiment and kill criterion, and the
    sources used. Writes diagnosis-vN.md and .json into the project folder and prints
    the .md's sha256 (also kept in diagnoses.jsonl). A version is never written over:
    run it again for the next one. Share the hash first and the file later to show
    the plan was fixed before it was tested.
    """
    from researchforge.kaggle import diagnosis

    sealed = diagnosis.seal(_artifacts(competition), competition)
    typer.echo(f"Wrote {sealed['path']} (version {sealed['version']})")
    typer.echo(f"sha256 {sealed['sha256']}")
    typer.echo(f"Check it: shasum -a 256 {sealed['path']}")


@kaggle_app.command("pull-kernel")
def pull_kernel_cmd(
    competition: SlugArg,
    ref: Annotated[str, typer.Argument(help="Public notebook, owner/notebook-slug")],
    outputs: Annotated[
        bool | None,
        typer.Option(
            "--outputs/--no-outputs",
            help=(
                "Also download the notebook's output files. Only where the data policy "
                "allows local copies (local compute); never for Kaggle or Colab compute"
            ),
        ),
    ] = None,
    datasets: Annotated[
        bool,
        typer.Option(
            "--datasets", help="Also download the datasets it attaches (if the data policy allows)"
        ),
    ] = False,
) -> None:
    """Download a public notebook into reference_kernels/<name>/ to read or port from.

    Gets the source and kernel-metadata.json. Its output files come too only when the
    data policy allows local copies (local compute): for Kaggle or Colab compute a
    round attaches them on Kaggle instead (`kernel_sources`), and nothing of the
    competition lands on this machine. Public notebooks' outputs held installed
    packages, caches and copies of competition files: 53 GB for Enveda alone, with 30
    copies of a test.parquet. The datasets it attaches are listed so a proposal can
    attach them to a Kaggle run (`dataset_sources`); --datasets downloads them here
    only when the data policy allows local copies.
    """
    import subprocess as _sp

    from researchforge.kaggle.api import KaggleAPIError, pull_kernel_source
    from researchforge.kaggle.compute_policy import ComputePolicy

    d = _artifacts(competition)
    if ref.count("/") != 1 or not all(ref.split("/")):
        typer.secho("❌ Give the notebook as owner/notebook-slug", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    dest = d.parent / "reference_kernels" / ref.split("/")[1]
    try:
        pull_kernel_source(ref, dest)
    except KaggleAPIError as exc:
        typer.secho(f"❌ {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from None
    meta = read_json(dest / "kernel-metadata.json", {}) or {}
    files = sorted(p.name for p in dest.iterdir() if p.is_file())
    typer.secho(f"✅ {ref} → {dest}", fg=typer.colors.GREEN)
    typer.echo(f"   Files: {', '.join(files)}")
    policy = ComputePolicy.load(d)
    # Unknown counts as remote: no competition files on this machine unless allowed.
    local_ok = policy is not None and policy.data.can_download_locally
    if outputs and not local_ok:
        where = policy.data.location if policy is not None else "on Kaggle (no data policy yet)"
        typer.echo(
            f"   Outputs not downloaded: the data policy keeps competition data {where}. "
            "A round built on this notebook attaches its outputs on Kaggle (kernel_sources)."
        )
    if outputs is None and not local_ok:
        typer.echo(
            "   Outputs left on Kaggle: a round built on this notebook attaches them there "
            "(kernel_sources)."
        )
    outputs = local_ok if outputs is None else outputs and local_ok
    if outputs:
        out_dir = dest / "output"
        out_dir.mkdir(exist_ok=True)
        res = _sp.run(
            ["kaggle", "kernels", "output", ref, "-p", str(out_dir)],
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        got = sorted(p.name for p in out_dir.iterdir())
        if res.returncode == 0:
            typer.echo(
                f"   Outputs ({len(got)}): {', '.join(got[:10])}{' …' if len(got) > 10 else ''}"
            )
        else:
            typer.echo(f"   Outputs: not downloaded — {(res.stderr or res.stdout).strip()[:200]}")
    from researchforge.kaggle.api import kernel_inputs

    found = kernel_inputs(meta)
    attached = list(found.get("dataset_sources", []))
    for key, label in _INPUT_LABELS:
        if found.get(key):
            value = found[key]
            typer.echo(f"   {label}: {', '.join(value) if isinstance(value, list) else value}")
    if found:
        typer.echo(
            "   propose-from-kernel attaches all of these to the round; a proposal written by "
            "hand names them with the same keys in proposal.json."
        )
    if datasets and attached:
        if not local_ok:
            where = policy.data.location if policy is not None else "on Kaggle"
            typer.echo(
                f"   Datasets not downloaded: the data policy keeps data at "
                f"'{where}'. Use dataset_sources on a Kaggle run instead."
            )
        else:
            for ds in attached:
                target = dest / "input" / ds.split("/")[-1]
                res = _sp.run(
                    ["kaggle", "datasets", "download", ds, "-p", str(target), "--unzip"],
                    capture_output=True,
                    text=True,
                    timeout=1800,
                    check=False,
                )
                status = (
                    "downloaded" if res.returncode == 0 else f"failed: {res.stderr.strip()[:120]}"
                )
                typer.echo(f"   Dataset {ds}: {status}")


# A notebook's inputs, as proposal.json and kernel-metadata.json name them.
_INPUT_LABELS = (
    ("dataset_sources", "Datasets attached"),
    ("kernel_sources", "Notebook outputs attached"),
    ("model_sources", "Models attached"),
    ("docker_image", "Docker image"),
    ("machine_shape", "GPU type"),
)


@kaggle_app.command("propose-from-kernel")
def propose_from_kernel_cmd(
    competition: SlugArg,
    ref: Annotated[str, typer.Argument(help="Public notebook, owner/notebook-slug")],
    title: Annotated[str, typer.Option("--title", help="The round's title")],
    description: Annotated[str, typer.Option("--description")] = "",
    rationale: Annotated[str, typer.Option("--rationale")] = "",
    expected_impact: Annotated[str, typer.Option("--expected-impact")] = "",
    hypothesis: Annotated[
        str, typer.Option("--hypothesis", help="The exact pool idea this round tests")
    ] = "",
    parent: Annotated[
        str | None, typer.Option("--parent", help="Parent round, e.g. 3 or R3")
    ] = None,
    branch: Annotated[str, typer.Option("--branch", help="Branch tag")] = "model",
    append: Annotated[
        Path | None,
        typer.Option("--append", help="A .py file appended after the notebook (scoring code)"),
    ] = None,
    dataset: Annotated[
        list[str] | None,
        typer.Option("--dataset", help="Another dataset to attach, owner/slug (repeatable)"),
    ] = None,
) -> None:
    """Write proposal.json from a public notebook, so it runs as a round on the chosen compute.

    Pulls the notebook into reference_kernels/ if it is not there yet, turns its code
    cells into one script (shell and magic lines rewritten for plain Python),
    attaches its datasets, and checks that the script parses. Nothing runs here;
    execute-round runs it next.
    """
    from researchforge.kaggle.api import KaggleAPIError, pull_kernel_source
    from researchforge.kaggle.kernel_port import build_proposal

    d = _artifacts(competition)
    if ref.count("/") != 1 or not all(ref.split("/")):
        typer.secho("❌ Give the notebook as owner/notebook-slug", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    if (d / "execute_round.lock").exists():
        typer.secho("❌ A round is running; propose after it ends.", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    # The copy budget (roadmap 2.3): a re-run must be earned.
    from researchforge.kaggle import copy_budget

    verdict = copy_budget.check(d, ref, title)
    if not verdict.allowed:
        typer.secho(f"❌ Not re-run: {verdict.reason}", fg=typer.colors.RED, err=True)
        if verdict.learn_from:
            typer.echo(
                f"   On the learn-from list ({copy_budget.LEARN_FROM}): take one idea from it "
                "and build it on our best as an own change.",
                err=True,
            )
        raise typer.Exit(1)
    typer.echo(f"   Copy budget: {verdict.reason}")
    kernel_dir = d.parent / "reference_kernels" / ref.split("/")[1]
    if (
        not kernel_dir.is_dir()
        or not any(kernel_dir.glob("*.ipynb"))
        and not any(kernel_dir.glob("*.py"))
    ):
        try:
            pull_kernel_source(ref, kernel_dir)
        except KaggleAPIError as exc:
            typer.secho(f"❌ {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(1) from None
    try:
        proposal, notes = build_proposal(
            kernel_dir,
            ref,
            title=title,
            description=description,
            rationale=rationale,
            expected_impact=expected_impact,
            hypothesis=hypothesis,
            parent=_round_number(parent) if parent else None,
            branch=branch,
            append=append.read_text(encoding="utf-8") if append else "",
            extra_datasets=dataset or [],
        )
    except (ValueError, OSError) as exc:
        typer.secho(f"❌ {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from None
    atomic_write_json(d / "proposal.json", proposal)
    typer.secho(
        f"✅ proposal.json written from {ref} ({len(proposal['code_changes']):,} chars)",
        fg=typer.colors.GREEN,
    )
    for key, label in _INPUT_LABELS:
        if proposal.get(key):
            value = proposal[key]
            typer.echo(f"   {label}: {', '.join(value) if isinstance(value, list) else value}")
    for note in notes:
        typer.echo(f"   Note: {note}")
    typer.echo(f"   Next: researchforge kaggle execute-round {competition}")


@kaggle_app.command("merge-history")
def merge_history_cmd(competition: SlugArg) -> None:
    """Fold the repo project beside this competition into its one history.

    Copies the repo project's experiments that ran into the Kaggle loop's log and
    its untested hypotheses into the pool. The repo project is only read. The
    monitor does the same each cycle; this does it now.
    """
    from researchforge.kaggle.history_import import import_repo_history

    d = _artifacts(competition)
    result = import_repo_history(d, force=True)
    if result is None:
        typer.echo("No repo project beside this competition; nothing to merge.")
        return
    added = result["ideas_added"]
    typer.secho(
        f"✅ {result['experiments']} repo experiment(s) are in this competition's history"
        + (f", {added} untested idea(s) added to the pool." if added else "."),
        fg=typer.colors.GREEN,
    )
    if result["not_run"]:
        typer.echo(f"   {result['not_run']} repo plan(s) that never ran stay in the repo project.")
    if result.get("metric_name"):
        typer.echo(
            f"   Their scores are the repo benchmark's {result['metric_name']}, not comparable "
            "with round scores: shown, never best or a parent."
        )


@kaggle_app.command("relink")
def relink_cmd(competition: SlugArg, json_output: JsonOption = False) -> None:
    """Report how this competition's rounds link to the ideas they tried. Writes nothing.

    Rounds are linked to pool ideas by id, notebook ref or text; a failure Kaggle or
    the machine caused is labelled infrastructure instead of counting against the
    idea. This shows what that changes for the rounds already run.
    """
    from researchforge.kaggle.idea_links import relink_report

    report = relink_report(_artifacts(competition))
    if json_output:
        typer.echo(json.dumps(report, indent=2))
        return
    by = report["by"]
    typer.echo(f"{report['rounds']} rounds.")
    typer.echo(
        f"  Linked to a pool idea: {report['linked_before']} now, {report['linked_after']} with "
        f"the new links (+{by['notebook']} by notebook ref, +{by['text']} by text, "
        f"+{by['id']} by idea id)."
    )
    typer.echo(
        f"  Ran a whole public notebook (a source of its own): {len(report['notebook_runs'])}"
    )
    if report["no_proposal"]:
        typer.echo(f"  No archived proposal to read: {len(report['no_proposal'])}")
    typer.echo(f"  Not linked to any pool idea: {len(report['unlinked'])}")
    for change, count in sorted(report["relabelled"].items()):
        typer.echo(f"  Outcome {change}: {count} round(s)")


def _round_number(value: str) -> int:
    try:
        return int(value.lstrip("Rr"))
    except ValueError:
        typer.secho("❌ Give a round number, e.g. 7 or R7", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from None


@kaggle_app.command("archive")
def archive_cmd(
    competition: SlugArg,
    round_id: Annotated[str, typer.Argument(help="Round number, e.g. 7 or R7")],
    restore: Annotated[
        bool, typer.Option("--restore", help="Bring an archived round back")
    ] = False,
    reason: Annotated[str, typer.Option("--reason", help="Why, for the record")] = "",
) -> None:
    """Archive a round: it leaves the views, is never a parent and never "best". Reversible."""
    from researchforge.kaggle.experiment_loop import load_rounds, set_archived

    d = _artifacts(competition)
    num = _round_number(round_id)
    if num not in {
        r.round_num for r in load_rounds(d / "experiment_log.db", include_archived=True)
    }:
        typer.secho(f"❌ No round {num}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    set_archived(d, num, not restore, reason or "cli")
    typer.secho(f"✅ R{num} {'restored' if restore else 'archived'}.", fg=typer.colors.GREEN)


@kaggle_app.command("delete-round")
def delete_round_cmd(
    competition: SlugArg,
    round_id: Annotated[str, typer.Argument(help="Round number, e.g. 7 or R7")],
    yes: Annotated[bool, typer.Option("--yes", help="Skip the confirmation")] = False,
) -> None:
    """Delete a round from the log for good. Prefer `kaggle archive`, which can be undone."""
    import os as _os

    from researchforge.kaggle.experiment_loop import delete_round

    if _os.environ.get("RESEARCHFORGE_AUTO_RUN") == "1":
        typer.secho("❌ An unattended run may not delete history.", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    d = _artifacts(competition)
    num = _round_number(round_id)
    if not yes and not typer.confirm(f"Delete R{num} for good? This cannot be undone"):
        raise typer.Exit(1)
    if not delete_round(d, num):
        typer.secho(f"❌ No round {num}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    typer.secho(f"✅ R{num} deleted.", fg=typer.colors.GREEN)


@kaggle_app.command("colab-setup")
def colab_setup_cmd(
    competition: SlugArg,
    plan: Annotated[
        str | None,
        typer.Option("--plan", help="free, pro, pro_plus, payg or enterprise"),
    ] = None,
    gpu: Annotated[str | None, typer.Option("--gpu", help="T4, L4, G4, A100 or H100")] = None,
    high_mem: Annotated[
        bool | None, typer.Option("--high-mem/--no-high-mem", help="High-RAM machine (Pro/Pro+)")
    ] = None,
    install: Annotated[
        bool, typer.Option("--install", help="Install Google's Colab CLI if it is missing")
    ] = False,
) -> None:
    """Set up Colab for unattended rounds: the plan, the GPU, and Google's Colab CLI.

    Sign in afterwards with `researchforge kaggle driver-login colab` in your own
    terminal, or from the dashboard's Run configs.
    """
    from researchforge.kaggle import colab

    d = _artifacts(competition)
    try:
        cfg = colab.set_config(d, plan=plan, gpu=gpu, high_mem=high_mem)
    except ValueError as exc:
        typer.secho(f"❌ {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from None
    if install and not colab.find_cli():
        ok, last = colab.install()
        typer.echo(f"   Colab CLI: {'installed' if ok else 'install failed: ' + last}")
    st = colab.status()
    typer.echo(
        f"Colab: {colab.PLAN_LABELS[cfg.plan]} · GPU {cfg.gpu or '—'}"
        f"{' · high-RAM' if cfg.high_mem else ''}"
    )
    typer.echo(f"  CLI: {st['detail']}" + (f" — {st['fix']}" if st["fix"] else ""))
    if cfg.plan == "enterprise":
        typer.echo("  Colab Enterprise is not supported yet; rounds need regular Colab.")
