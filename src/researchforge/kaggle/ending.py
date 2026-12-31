"""After the deadline: wait for the private scores, then ask once (roadmap M-E).

A competition "ends" three times: the deadline (no more submissions), the private
scores (often at once, but hours to days later in a code competition while Kaggle
reruns notebooks, and weeks to months in a forecasting one), and the final ranks.
Before 0.4.81 the watcher stopped 3 days after the deadline, so private scores that
came later were never read and the close report was never written.

Now:
1. **At the deadline**, one quiet line: the private scores aren't out yet; RF checks
   once a day for up to ``wait_days`` (30 by default), and nothing else runs.
2. **When they land**, one notification: the close report, its proposed lessons (the
   person keeps or drops each; nothing is kept on its own) and a one-time replay offer
   (exact rounds, minutes and compute).
3. **If they never come**, after ``wait_days`` one last notice, and the same offer
   without lessons: there is nothing to learn from yet.

The replay offer runs nothing unless the person answers yes, themself: an AI driver's
answer is refused. No answer, "No" or closing the card means nothing ever runs; there
is no reminder. A yes covers exactly the rounds listed, each on the compute it needs
(Kaggle CPU or GPU, never Colab or paid). Replays run one at a time and wait while a
live competition's round is running, so they never take its notebook slot or GPU.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from researchforge.kaggle.workspace import atomic_write_json, read_json

STATE_FILE = "ending.json"
WAIT_DAYS = 30
CHECK_HOURS = 24
OFFER_KEY = "replay_offer"
YES = "Yes, replay them"
NO = "No"
MAX_ROUNDS = 3
DEFAULT_MINUTES = 30


def _state(art: Path) -> dict[str, Any]:
    data = read_json(art / STATE_FILE, {}) or {}
    return data if isinstance(data, dict) else {}


def _save(art: Path, state: dict[str, Any]) -> None:
    atomic_write_json(art / STATE_FILE, state)


def wait_days(art: Path) -> int:
    value = _state(art).get("wait_days")
    return int(value) if isinstance(value, int) and value > 0 else WAIT_DAYS


def set_wait_days(art: Path, days: int) -> None:
    if days < 1:
        raise ValueError("wait days must be at least 1")
    state = _state(art)
    state["wait_days"] = days
    _save(art, state)


def _private_out(art: Path) -> bool:
    from researchforge.kaggle import close_report

    return bool(close_report.scored_submissions(art))


def waiting(art: Path, now: datetime | None = None) -> bool:
    """Ended, no private scores yet, and still within the wait."""
    from researchforge.kaggle import control

    ended = control.competition_ended(art)
    if ended is None or _private_out(art) or _state(art).get("gave_up_at"):
        return False
    return (now or datetime.now(UTC)) - ended < timedelta(days=wait_days(art))


def private_check_due(art: Path, now: datetime | None = None) -> bool:
    """While waiting: is the once-a-day look at Kaggle's list due? Marks it as done."""
    now = now or datetime.now(UTC)
    if not waiting(art, now):
        return False
    state = _state(art)
    last = state.get("checked_at")
    try:
        if last and now - datetime.fromisoformat(str(last)) < timedelta(hours=CHECK_HOURS):
            return False
    except ValueError:
        pass
    state["checked_at"] = now.isoformat(timespec="seconds")
    _save(art, state)
    return True


def done(art: Path) -> bool:
    """Nothing left to wait for: the close report is written, or the wait ran out."""
    return (art / "close_report.json").exists() or bool(_state(art).get("gave_up_at"))


# ---------------------------------------------------------------------------
# The replay offer
# ---------------------------------------------------------------------------


def _durations(art: Path) -> dict[int, float]:
    db = art / "experiment_log.db"
    if not db.is_file():
        return {}
    with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
        try:
            rows = conn.execute(
                "SELECT round_num, full_duration FROM experiments WHERE full_duration > 0"
            ).fetchall()
        except sqlite3.Error:
            return {}
    return {int(r): float(d) for r, d in rows}


def _uses_gpu(art: Path, inputs: dict[str, Any]) -> bool:
    shape = str(inputs.get("machine_shape") or "").lower()
    if "gpu" in shape or "nvidia" in shape or "tpu" in shape:
        return True
    setup = read_json(art / "overnight_setup.json", {}) or {}
    return str(setup.get("selected_gpu") or "") == "kaggle_gpu"


def candidates(art: Path, rep: Any | None) -> list[int]:
    """The rounds worth replaying, best first, at most MAX_ROUNDS.

    With private scores: the finals, the best private round and the best own change.
    Without: the last submitted round and the best public one.
    """
    from researchforge.kaggle import submission

    picks: list[int] = []
    if rep is not None:
        picks += [int(f["round_num"]) for f in rep.finals if f.get("round_num")]
        if rep.best_private.get("round_num"):
            picks.append(int(rep.best_private["round_num"]))
        best_own = [
            r for r in rep.own_rows if r.get("private") == rep.own_best_private and r.get("round")
        ]
        picks += [int(best_own[0]["round"])] if best_own else []
    else:
        # No private scores: the rounds sent last, newest first (the likely finals).
        sent = [e.get("round") for e in reversed(submission._log_entries(art))]
        picks += [int(n) for n in sent if isinstance(n, int)]
    out: list[int] = []
    for n in picks:
        if n not in out:
            out.append(n)
    return out


def plan(art: Path, rep: Any | None) -> list[dict[str, Any]]:
    """Each candidate round that can still run: its compute and minutes."""
    from researchforge.kaggle import replay

    durations = _durations(art)
    rows: list[dict[str, Any]] = []
    for n in candidates(art, rep):
        try:
            _code, inputs = replay.recorded_round(art, n)
        except ValueError:
            continue  # no recorded code: nothing to replay
        minutes = round(durations.get(n, DEFAULT_MINUTES * 60) / 60) or 1
        rows.append({"round": n, "gpu": _uses_gpu(art, inputs), "minutes": int(minutes * 1.3) + 1})
        if len(rows) == MAX_ROUNDS:
            break
    return rows


def _question(slug: str, rows: list[dict[str, Any]], with_lessons: bool) -> str:
    each = ", ".join(
        f"R{r['round']} (Kaggle {'GPU' if r['gpu'] else 'CPU'}, about {r['minutes']} min)"
        for r in rows
    )
    total = sum(r["minutes"] for r in rows)
    after = "the close report and lessons are in the project folder. " if with_lessons else ""
    return (
        f"{slug} is over: {after}Replay {len(rows)} round(s) with the vault to find where "
        f"the models were weakest? {each}: {len(rows)} run(s), about {total} min in all, "
        "$0 (free Kaggle; never Colab or paid), nothing submitted. Asked once: no answer "
        "means nothing runs."
    )


def offer(art: Path, rep: Any | None) -> str:
    """Ask once whether to replay. Returns what it did, or ""."""
    from researchforge.kaggle import control

    state = _state(art)
    if state.get("offer_id"):
        return ""
    rows = plan(art, rep)
    state["offer_rounds"] = rows
    if not rows:
        state["offer_id"] = "none"
        _save(art, state)
        return ""
    slug = art.name.removeprefix(".overnight_")
    item = control.request_interaction(
        art,
        _question(slug, rows, rep is not None),
        options=[YES, NO],
        answer_key=OFFER_KEY,
        source="ResearchForge, after the end",
    )
    state["offer_id"] = item.id
    _save(art, state)
    return f"replay offer {item.id}: {len(rows)} round(s)"


# ---------------------------------------------------------------------------
# Monitor step
# ---------------------------------------------------------------------------


def apply(art: Path, now: datetime | None = None) -> str:
    """After the deadline: the waiting notice once, then the give-up notice and offer."""
    from researchforge.kaggle import control

    now = now or datetime.now(UTC)
    ended = control.competition_ended(art, now)
    if ended is None or _private_out(art):
        return ""  # open, or the close report's step takes it from here
    state = _state(art)
    slug = art.name.removeprefix(".overnight_")
    days = wait_days(art)
    over = now - ended >= timedelta(days=days)
    if not state.get("ended_notice_at") and not over:
        state["ended_notice_at"] = now.isoformat(timespec="seconds")
        _save(art, state)
        control.notify(
            art,
            "briefing",
            f"{slug} ended {ended.astimezone():%d %b %Y}. Its private scores aren't out yet: "
            f"RF checks Kaggle once a day for up to {days} days, and nothing else runs.",
        )
        return "waiting for private scores"
    if state.get("gave_up_at") or not over:
        return ""
    state["gave_up_at"] = now.isoformat(timespec="seconds")
    _save(art, state)
    control.notify(
        art,
        "briefing",
        f"{slug}: no private scores {days} days after the end, so RF stopped checking. "
        "No lessons yet (nothing to learn from without them).",
    )
    return "gave up waiting; " + (offer(art, None) or "nothing to replay")


# ---------------------------------------------------------------------------
# A yes: run the listed rounds, one at a time, after any live round
# ---------------------------------------------------------------------------


def accepted(art: Path, item: Any) -> str:
    """The person said yes: start the replays in the background. Returns what it did."""
    if os.environ.get("RESEARCHFORGE_AUTO_RUN") == "1":
        raise ValueError("only the person can start replays (on the dashboard or in a terminal)")
    slug = art.name.removeprefix(".overnight_")
    log = (art / "replays.log").open("a", encoding="utf-8")
    subprocess.Popen(  # noqa: S603 - our own CLI, fixed arguments
        [sys.executable, "-m", "researchforge", "kaggle", "replay-offer", slug, "--run"],
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
        env={**os.environ, "RESEARCHFORGE_REPLAY_OFFER": item.id},
    )
    return f"replaying {len(_state(art).get('offer_rounds') or [])} round(s) in the background"


def _live_round_running(art: Path) -> str:
    """Another project's round in progress, which a replay must not crowd out."""
    from researchforge.kaggle import monitors

    try:
        projects = monitors.plan()
    except Exception:
        return ""
    for m in projects:
        other = Path(m.artifacts_dir)
        if other.resolve() == art.resolve():
            continue
        if (other / "execute_round.lock").exists():
            return m.slug
    return ""


def run_offer(art: Path, sleep: Any = None, now: Any = None) -> list[dict[str, Any]]:
    """Replay the offer's rounds one by one, each after any live round has finished."""
    import time

    from researchforge.kaggle import control, replay

    sleep = sleep or time.sleep
    now = now or time.monotonic
    state = _state(art)
    slug = art.name.removeprefix(".overnight_")
    done_rounds = set(state.get("replayed") or [])
    results: list[dict[str, Any]] = []
    for row in state.get("offer_rounds") or []:
        n = int(row["round"])
        if n in done_rounds:
            continue
        started = now()
        while _live_round_running(art) and now() - started < 24 * 3600:
            sleep(300)  # a live competition's round comes first
        entry = replay.replay(art, slug, n, gpu=bool(row.get("gpu")), minutes=240)
        results.append(entry)
        state = _state(art)
        state["replayed"] = sorted({*(state.get("replayed") or []), n})
        _save(art, state)
        propose_lesson(art, slug, entry)
    if results:
        ideas = sum(1 for e in results if e.get("idea"))
        control.notify(
            art,
            "briefing",
            f"{slug}: {len(results)} replay(s) done, {ideas} idea(s) from the vault. They are "
            "proposed lessons, not proven: keep or drop them with "
            f"researchforge lessons proposed {art.parent}",
        )
    return results


def propose_lesson(art: Path, slug: str, entry: dict[str, Any]) -> None:
    """A replay's idea goes to the proposed lessons, labelled as unproven."""
    from researchforge.kaggle import close_report

    idea = entry.get("idea")
    if not idea:
        return
    path = art / close_report.LESSONS_FILE
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    claim = f"{idea['idea']} (an idea from the vault, not proven)"
    if claim in text:
        return
    block = "\n".join(
        [
            "id: L-NEW-R  # placeholder: number it when filing",
            f"claim: {close_report._yaml_str(claim)}",
            "kind: validation",
            "delivery: prompt",
            "code_status: idea",
            "status: proposed",
            "confidence: 1",
            "tags:",
            "  platform: [kaggle]",
            "evidence:",
            f"  - project: {slug}",
            f"    rounds: {close_report._yaml_str('R' + str(entry['round']) + ' replay')}",
            f"    numbers: {close_report._yaml_str(idea['rationale'])}",
            f"    date: {datetime.now():%Y-%m-%d}",
            "    source: replays.json",
            "applied: []",
        ]
    )
    joined = (text.rstrip("\n") + "\n---\n" + block + "\n") if text.strip() else block + "\n"
    path.write_text(joined, encoding="utf-8")
