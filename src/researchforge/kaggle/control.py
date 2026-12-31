"""Human control of a running overnight loop — without stopping it.

Two files in ``.overnight_<slug>/``:

``loop_control.json``
    What the human has decided: paused or not, notification level, submission
    policy, and the daily Kaggle GPU cap. Every loop entry point
    (prepare-round, execute-round, run-parallel) reads it before doing work.

``pending_interaction.json``
    Questions the loop needs a human for. Asking never blocks: the request is
    recorded, a notification goes out, and the loop keeps working on anything the
    question does not block. ``kaggle respond`` answers it, and the experiments it
    blocked become runnable again.
"""

from __future__ import annotations

import contextlib
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from researchforge.kaggle.workspace import atomic_write_json, project_lock, read_json

CONTROL_FILE = "loop_control.json"
INTERACTIONS_FILE = "pending_interaction.json"

NotificationLevel = Literal["verbose", "balanced", "minimal"]
SubmissionPolicy = Literal["aggressive", "balanced", "conservative"]
InteractionKind = Literal["submission_approval", "domain_question", "compute_question", "other"]

NOTIFICATION_LEVELS: tuple[NotificationLevel, ...] = ("verbose", "balanced", "minimal")
SUBMISSION_POLICIES: tuple[SubmissionPolicy, ...] = ("aggressive", "balanced", "conservative")

# What each notification level lets through. Categories are assigned by the sender.
#   result       — every experiment result, including no-change and failures
#   improvement  — a result that beat the best so far
#   ideas        — new ideas reached the pool (kernel watcher, arXiv, pool growth)
#   kernel       — a public kernel that beats your baseline
#   merge        — two independent wins that can be combined
#   candidate    — a submission candidate is ready
#   interaction  — the loop needs your answer
#   briefing     — the scheduled morning summary
#   alert        — something is wrong (hung experiment, sensor error)
_LEVEL_ALLOWS: dict[NotificationLevel, frozenset[str]] = {
    "verbose": frozenset(
        {
            "result",
            "improvement",
            "ideas",
            "kernel",
            "merge",
            "candidate",
            "interaction",
            "briefing",
            "alert",
        }
    ),
    "balanced": frozenset(
        {"improvement", "kernel", "merge", "candidate", "interaction", "briefing", "alert"}
    ),
    "minimal": frozenset({"candidate", "interaction", "alert"}),
}


@dataclass
class LoopControl:
    """The human's standing decisions for one competition's loop."""

    paused: bool = False
    paused_at: str = ""
    pause_reason: str = ""
    notification_level: NotificationLevel = "balanced"
    submission_policy: SubmissionPolicy = "balanced"
    # Max experiments per local calendar day that may run on Kaggle GPU. 0 = no cap.
    kaggle_gpu_daily_cap: int = 0
    updated_at: str = ""

    def save(self, artifacts_dir: Path) -> None:
        self.updated_at = datetime.now().isoformat(timespec="seconds")
        atomic_write_json(artifacts_dir / CONTROL_FILE, asdict(self))

    @classmethod
    def load(cls, artifacts_dir: Path) -> LoopControl:
        raw = read_json(artifacts_dir / CONTROL_FILE, {}) or {}
        known = set(cls.__dataclass_fields__)
        ctl = cls(**{k: v for k, v in raw.items() if k in known})
        # An edited file with an unknown value falls back to the default, never crashes.
        if ctl.notification_level not in NOTIFICATION_LEVELS:
            ctl.notification_level = "balanced"
        if ctl.submission_policy not in SUBMISSION_POLICIES:
            ctl.submission_policy = "balanced"
        return ctl


def pause(artifacts_dir: Path, reason: str = "") -> LoopControl:
    ctl = LoopControl.load(artifacts_dir)
    ctl.paused = True
    ctl.paused_at = datetime.now().isoformat(timespec="seconds")
    ctl.pause_reason = reason
    ctl.save(artifacts_dir)
    return ctl


def resume(artifacts_dir: Path) -> LoopControl:
    ctl = LoopControl.load(artifacts_dir)
    ctl.paused = False
    ctl.paused_at = ""
    ctl.pause_reason = ""
    ctl.save(artifacts_dir)
    return ctl


def feed_update(artifacts_dir: Path, title: str, message: str) -> None:
    """Put an update on the dashboard (Updates, the card's Latest) without a phone push.

    The notification level decides what reaches the phone; the dashboard shows all of
    it. At the default level "ideas" were never logged at all, so a competition whose
    watcher found 8 new notebooks and 8 ideas showed only its morning briefing (Santa).
    """
    from researchforge.notifications.service import Notification, _append_notification_log

    slug = artifacts_dir.name.removeprefix(".overnight_")
    _append_notification_log(
        Notification(
            title=f"ResearchForge: {title} ({slug})", message=message[:300], priority="low"
        ),
        False,
    )


def should_notify(artifacts_dir: Path | None, category: str) -> bool:
    """True if this competition's notification level lets ``category`` through."""
    level: NotificationLevel = (
        LoopControl.load(artifacts_dir).notification_level if artifacts_dir else "balanced"
    )
    return category in _LEVEL_ALLOWS[level]


# ---------------------------------------------------------------------------
# Pending interactions
# ---------------------------------------------------------------------------


@dataclass
class Interaction:
    id: str
    kind: InteractionKind
    question: str
    options: list[str] = field(default_factory=list)
    default: str = ""
    # Hypothesis ideas (exact pool text) that must wait for the answer.
    blocks: list[str] = field(default_factory=list)
    created_at: str = ""
    status: Literal["open", "answered", "dismissed"] = "open"
    answer: str = ""
    answered_at: str = ""
    # Where the answer is applied: a setup question id goes into user_answers.json.
    answer_key: str = ""
    # Who asked: "setup", "auto-run (claude)", "you", … — shown next to the question.
    source: str = ""
    # True: no new round starts until it is answered. False: only `blocks` ideas wait.
    holds_loop: bool = False
    # The person's own words beside their answer; the next proposal reads it.
    comment: str = ""
    # Settings an answer changes, applied when the person picks it: {answer: {field: value}}.
    actions: dict[str, dict[str, Any]] = field(default_factory=dict)
    # What picking the answer changed, e.g. "compute: colab_gpu → kaggle_gpu".
    applied: list[str] = field(default_factory=list)
    # The answer the asker recommends, and why in one line. Empty for questions asked
    # before 0.4.58 or without a recommendation: the dashboard then shows no tag.
    recommended: str = ""
    recommended_why: str = ""


def load_interactions(artifacts_dir: Path) -> list[Interaction]:
    raw = read_json(artifacts_dir / INTERACTIONS_FILE, []) or []
    known = set(Interaction.__dataclass_fields__)
    out: list[Interaction] = []
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, dict) and item.get("id") and item.get("question"):
            out.append(Interaction(**{k: v for k, v in item.items() if k in known}))
    return out


def _save_interactions(artifacts_dir: Path, items: list[Interaction]) -> None:
    atomic_write_json(artifacts_dir / INTERACTIONS_FILE, [asdict(i) for i in items])


def open_interactions(artifacts_dir: Path) -> list[Interaction]:
    return [i for i in load_interactions(artifacts_dir) if i.status == "open"]


def request_interaction(
    artifacts_dir: Path,
    question: str,
    *,
    kind: InteractionKind = "other",
    options: list[str] | None = None,
    default: str = "",
    blocks: list[str] | None = None,
    answer_key: str = "",
    source: str = "",
    holds_loop: bool = False,
    actions: dict[str, dict[str, Any]] | None = None,
    recommended: str = "",
    recommended_why: str = "",
) -> Interaction:
    """Record a question for the human. Never blocks; an identical open question is reused."""
    actions = check_actions(options or [], actions or {})
    recommended, recommended_why = check_recommendation(options or [], recommended, recommended_why)
    with project_lock(artifacts_dir):
        return _request(
            artifacts_dir, question, kind, options, default, blocks, answer_key, source,
            holds_loop, actions, recommended, recommended_why,
        )  # fmt: skip


def check_recommendation(options: list[str], answer: str, why: str) -> tuple[str, str]:
    """A recommendation names one of the answers and says why; ValueError otherwise."""
    answer, why = answer.strip(), " ".join(why.split())
    if not answer:
        return "", ""
    if options and answer not in options:
        raise ValueError(f"The recommended answer must be one of {options}")
    if not why:
        raise ValueError("A recommended answer needs its reason, in one line")
    return answer, why[:240]


def _request(
    artifacts_dir: Path,
    question: str,
    kind: InteractionKind,
    options: list[str] | None,
    default: str,
    blocks: list[str] | None,
    answer_key: str,
    source: str,
    holds_loop: bool,
    actions: dict[str, dict[str, Any]],
    recommended: str = "",
    recommended_why: str = "",
) -> Interaction:
    items = load_interactions(artifacts_dir)
    for existing in items:
        if existing.status == "open" and existing.question == question:
            return existing
    item = Interaction(
        id=f"q-{uuid.uuid4().hex[:6]}",
        kind=kind,
        question=question,
        options=list(options or []),
        default=default,
        blocks=list(blocks or []),
        created_at=datetime.now().isoformat(timespec="seconds"),
        answer_key=answer_key,
        source=source,
        holds_loop=holds_loop,
        actions=actions,
        recommended=recommended,
        recommended_why=recommended_why,
    )
    items.append(item)
    _save_interactions(artifacts_dir, items)
    return item


# Run configs fields an answer may change. Topics, drivers and auto-run limits stay
# with the person's own Run configs.
ACTION_FIELDS = (
    "compute",
    "max_experiments",
    "time_budget_hours",
    "round_time_limit_minutes",
    "kaggle_gpu_daily_cap",
    "colab_plan",
    "colab_gpu",
    "colab_high_mem",
    "metric_direction",
)


def check_actions(
    options: list[str], actions: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Validate the settings each answer changes: known answers, known fields."""
    out: dict[str, dict[str, Any]] = {}
    for answer, changes in actions.items():
        if answer not in options:
            raise ValueError(f"a settings change is for {answer!r}, which is not an answer")
        if not isinstance(changes, dict) or not changes:
            raise ValueError(f"name the settings {answer!r} changes")
        for name in changes:
            if name not in ACTION_FIELDS:
                raise ValueError(
                    f"an answer cannot change {name!r}; it can change {', '.join(ACTION_FIELDS)}"
                )
        out[answer] = dict(changes)
    return out


def parse_action(text: str) -> tuple[str, dict[str, str]]:
    """``"<answer> => field:value, field:value"`` from the command line."""
    answer, sep, rest = text.rpartition("=>")
    if not sep or not answer.strip():
        raise ValueError(f'write it as "<answer> => field:value", not {text!r}')
    changes: dict[str, str] = {}
    for part in rest.split(","):
        name, colon, value = part.partition(":")
        if not colon or not name.strip() or not value.strip():
            raise ValueError(f"write each change as field:value, not {part.strip()!r}")
        changes[name.strip()] = value.strip()
    return answer.strip(), changes


def _apply_actions(artifacts_dir: Path, item: Interaction, answer: str) -> list[str]:
    """Apply the settings ``answer`` changes, through the same setters as Run configs."""
    import os

    from researchforge.kaggle import run_config

    changes = item.actions.get(answer) or {}
    if not changes:
        return []
    if os.environ.get("RESEARCHFORGE_AUTO_RUN") == "1":
        raise ValueError(
            "this answer changes Run configs, so only the person can pick it "
            "(on the dashboard or with kaggle respond in their own terminal)"
        )
    done: list[str] = []
    for name, value in changes.items():
        try:
            before, after = run_config.set_field(
                artifacts_dir, name, value, via=f"answer to {item.id}"
            )
        except ValueError as exc:
            made = f" (already changed: {'; '.join(done)})" if done else ""
            raise ValueError(f"could not set {name} to {value}: {exc}{made}") from None
        if str(before) != str(after):  # an answer picked after the change was made by hand
            done.append(f"{name}: {before} → {after}")
    return done


def ask(
    artifacts_dir: Path,
    question: str,
    *,
    options: list[str] | None = None,
    default: str = "",
    blocks: list[str] | None = None,
    holds_loop: bool = False,
    source: str = "",
    actions: dict[str, dict[str, Any]] | None = None,
    recommended: str = "",
    recommended_why: str = "",
) -> Interaction:
    """Ask the person a question mid-loop and push it to their phone.

    ``recommended`` / ``recommended_why``: the answer the asker would pick and why, so
    the dashboard can tag it and "whichever is best" can resolve to it.

    ``blocks``: pool ideas that wait for the answer (every other idea keeps
    running). ``holds_loop``: nothing new starts until it is answered.
    ``actions``: the Run configs settings an answer changes, applied when the
    person picks it — so "switch to Kaggle GPU" does what it says.

    A yes/no question about submitting a round ("Submit R21's output to Kaggle?")
    becomes that round's submission question, so a "yes" submits it. ValueError
    when that round left nothing Kaggle takes.
    """
    round_num = submission_round(question, options)
    if round_num is not None:
        return ask_submission(artifacts_dir, round_num, question, source=source)
    item = request_interaction(
        artifacts_dir,
        question,
        options=options,
        default=default,
        blocks=blocks,
        source=source,
        holds_loop=holds_loop,
        actions=actions,
        recommended=recommended,
        recommended_why=recommended_why,
    )
    slug = artifacts_dir.name.removeprefix(".overnight_")
    opts = f" [{' / '.join(item.options)}]" if item.options else ""
    notify(
        artifacts_dir,
        "interaction",
        f"Question{' (loop on hold)' if holds_loop else ''}: {question}{opts}\n"
        f'Answer on the dashboard, or: researchforge kaggle respond {slug} {item.id} "<answer>"',
        priority="high" if holds_loop else "default",
    )
    return item


def holding_questions(artifacts_dir: Path) -> list[Interaction]:
    """Open questions that hold the whole loop (see ``ask``)."""
    return [i for i in open_interactions(artifacts_dir) if i.holds_loop]


def person_notes(artifacts_dir: Path, limit: int = 8) -> list[str]:
    """The person's directions, then their recent comments (answers, dismissals, repo plans).

    Unattended launches and prepare-round pass these to whoever proposes next, so a
    comment like "stop trying LoRA, the adapter is broken" is acted on.
    """
    notes: list[tuple[str, str]] = []
    for i in load_interactions(artifacts_dir):
        if i.comment:
            notes.append(
                (i.answered_at, f'On "{i.question[:120]}" ({i.answer or i.status}): {i.comment}')
            )
    feedback = artifacts_dir.parent / ".researchforge" / PLAN_FEEDBACK_FILE
    if feedback.is_file():
        import json

        for line in feedback.read_text(encoding="utf-8").splitlines():
            try:
                f = json.loads(line)
            except ValueError:
                continue
            if f.get("comment"):
                notes.append(
                    (
                        str(f.get("at")),
                        f"On repo {f.get('plan')} ({f.get('decision')}): {f['comment']}",
                    )
                )
    notes.sort(key=lambda n: n[0] or "", reverse=True)
    from researchforge.kaggle.steering import prompt_lines

    # Directions first and never cut: the person set them to steer every proposal.
    return prompt_lines(artifacts_dir) + [n for _at, n in notes[:limit]]


PLAN_FEEDBACK_FILE = "plan_feedback.jsonl"


def record_plan_feedback(repo_dir: Path, plan_id: str, decision: str, comment: str) -> None:
    import json

    with (repo_dir / PLAN_FEEDBACK_FILE).open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "at": datetime.now().isoformat(timespec="seconds"),
                    "plan": plan_id,
                    "decision": decision,
                    "comment": comment.strip(),
                }
            )
            + "\n"
        )


def dismiss(
    artifacts_dir: Path, interaction_id: str, reason: str = "", comment: str = ""
) -> Interaction:
    """Close a question without answering it. Ideas it blocked run again; nothing is applied.

    For questions that no longer matter (the situation changed, or the person is
    fixing it another way). Submission questions dismissed this way mean "not now".
    """
    with project_lock(artifacts_dir):
        return _dismiss(artifacts_dir, interaction_id, reason, comment)


def _dismiss(artifacts_dir: Path, interaction_id: str, reason: str, comment: str) -> Interaction:
    items = load_interactions(artifacts_dir)
    match = next((i for i in items if i.id == interaction_id), None)
    if match is None:
        raise KeyError(f"No interaction with id {interaction_id!r}")
    if match.status != "open":
        raise ValueError(f"{interaction_id} is already {match.status}")
    match.status = "dismissed"
    match.answer = reason
    match.comment = comment.strip()
    match.answered_at = datetime.now().isoformat(timespec="seconds")
    _save_interactions(artifacts_dir, items)
    return match


def respond(
    artifacts_dir: Path, interaction_id: str, answer: str, comment: str = ""
) -> Interaction:
    """Answer an open interaction. Domain answers are merged into user_answers.json."""
    with project_lock(artifacts_dir):
        return _respond(artifacts_dir, interaction_id, answer, comment)


_DEFERS = re.compile(
    r"(?i)^\s*(whichever|whatever|either)\b.*\b(best|better|works|recommend\w*|think)\b"
    r"|^\s*(you (choose|decide|pick)|your (call|choice|pick)|go with (your|the) "
    r"(pick|recommendation)|recommended|as recommended|use your judge?ment)\b"
)


def defers_to_recommendation(comment: str) -> bool:
    """Whether a comment leaves the choice to RF ("whichever is best", "your call")."""
    return bool(_DEFERS.search(comment or ""))


def _respond(artifacts_dir: Path, interaction_id: str, answer: str, comment: str) -> Interaction:
    items = load_interactions(artifacts_dir)
    match = next((i for i in items if i.id == interaction_id), None)
    if match is None:
        raise KeyError(f"No interaction with id {interaction_id!r}")
    if match.status != "open":
        raise ValueError(f"{interaction_id} was already {match.status}: {match.answer!r}")
    if not answer.strip() or answer.strip().lower() == "recommended":
        # No answer picked: "whichever is best" (or "recommended") takes the asker's
        # recommendation. Without one, nothing is guessed.
        if match.recommended and (
            answer.strip().lower() == "recommended" or defers_to_recommendation(comment)
        ):
            answer = match.recommended
        elif match.options:
            hint = (
                f" (recommended: {match.recommended!r})"
                if match.recommended
                else " (this question has no recommended answer)"
            )
            raise ValueError(f"Pick one of {match.options}{hint}")
    if match.options and answer not in match.options:
        raise ValueError(f"Answer must be one of {match.options}")
    import os

    from researchforge.kaggle import ending

    replay_yes = match.answer_key == ending.OFFER_KEY and answer == ending.YES
    if replay_yes and os.environ.get("RESEARCHFORGE_AUTO_RUN") == "1":
        raise ValueError("only the person can start replays (on the dashboard or in a terminal)")
    # Settings first: if one is refused, the question stays open with the reason.
    match.applied = _apply_actions(artifacts_dir, match, answer)
    match.status = "answered"
    match.answer = answer
    match.comment = comment.strip()
    match.answered_at = datetime.now().isoformat(timespec="seconds")
    _save_interactions(artifacts_dir, items)
    if replay_yes:
        match.applied = [ending.accepted(artifacts_dir, match)]
        _save_interactions(artifacts_dir, items)

    if match.answer_key and match.kind == "domain_question":
        from researchforge.kaggle.human_questions import UserAnswers

        answers = UserAnswers.load(artifacts_dir)
        answers.answers[match.answer_key] = answer
        answers.save(artifacts_dir)
        # Proposals read the answers embedded in overnight_setup.json, so update that copy too.
        setup_path = artifacts_dir / "overnight_setup.json"
        setup = read_json(setup_path, None)
        if isinstance(setup, dict):
            ua = setup.get("user_answers") or {"answers": {}, "asked_at": ""}
            ua.setdefault("answers", {})[match.answer_key] = answer
            setup["user_answers"] = ua
            atomic_write_json(setup_path, setup)
    return match


def reopen(artifacts_dir: Path, interaction_id: str, why: str) -> bool:
    """Open an answered question again (a queued submission Kaggle refused)."""
    with project_lock(artifacts_dir):
        items = load_interactions(artifacts_dir)
        hit = next((i for i in items if i.id == interaction_id and i.status == "answered"), None)
        if hit is None:
            return False
        hit.status, hit.answer, hit.answered_at = "open", "", ""
        hit.comment = why[:300]
        _save_interactions(artifacts_dir, items)
        return True


def restore_yes(artifacts_dir: Path, interaction_id: str, answered_at: str) -> bool:
    """Undo a ``reopen`` that RF got wrong: the person's "yes" stands again.

    Only for a question still open with RF's own "Not submitted:" note (nobody has
    touched it since), whose submission failed for a reason that wasn't Kaggle's.
    """
    with project_lock(artifacts_dir):
        items = load_interactions(artifacts_dir)
        hit = next((i for i in items if i.id == interaction_id and i.status == "open"), None)
        if hit is None or not (hit.comment or "").startswith("Not submitted:"):
            return False
        hit.status, hit.answer, hit.answered_at, hit.comment = "answered", "yes", answered_at, ""
        _save_interactions(artifacts_dir, items)
        return True


def blocked_ideas(artifacts_dir: Path) -> set[str]:
    """Hypothesis ideas that wait on an unanswered question."""
    return {idea for i in open_interactions(artifacts_dir) for idea in i.blocks}


# ---------------------------------------------------------------------------
# Kaggle GPU daily cap
# ---------------------------------------------------------------------------

_KAGGLE_TARGETS = ("kaggle_gpu", "kaggle_gpu_offline", "competition_gpu")


def kaggle_gpu_runs_today(artifacts_dir: Path) -> int:
    """Experiments started today on Kaggle compute, from compute_usage.json."""
    usage = read_json(artifacts_dir / "compute_usage.json", {}) or {}
    today = datetime.now().date().isoformat()
    day = usage.get(today, {}) if isinstance(usage, dict) else {}
    return sum(int(day.get(t, 0)) for t in _KAGGLE_TARGETS)


def record_compute_use(artifacts_dir: Path, target: str) -> None:
    usage: dict[str, Any] = read_json(artifacts_dir / "compute_usage.json", {}) or {}
    today = datetime.now().date().isoformat()
    day = usage.setdefault(today, {})
    day[target] = int(day.get(target, 0)) + 1
    atomic_write_json(artifacts_dir / "compute_usage.json", usage)


def kaggle_gpu_cap_reached(artifacts_dir: Path, target: str) -> bool:
    if target not in _KAGGLE_TARGETS:
        return False
    cap = LoopControl.load(artifacts_dir).kaggle_gpu_daily_cap
    return cap > 0 and kaggle_gpu_runs_today(artifacts_dir) >= cap


# Kaggle's own words when an account's weekly GPU hours are spent, e.g.
# "Maximum weekly GPU quota of 60.00 hours reached." (refused push, 2 Dec 2026).
_GPU_QUOTA_RE = re.compile(r"weekly GPU quota", re.IGNORECASE)


@dataclass(frozen=True)
class GpuQuotaPause:
    """Kaggle refused a GPU round for the account's weekly quota; wait for the reset."""

    round_num: int
    refused_at: datetime  # aware, UTC
    until: datetime  # aware, UTC

    def describe(self) -> str:
        local = self.until.astimezone()
        return (
            f"Kaggle's weekly GPU quota is used up (R{self.round_num} was refused); "
            f"GPU rounds wait for it to reset, about {local:%a %d %b %H:%M}"
        )


def gpu_quota_resets_after(refused_at: datetime) -> datetime:
    """When to try a GPU round again after a weekly-quota refusal at `refused_at`.

    Kaggle resets the weekly GPU quota once a week, Saturday 00:00 UTC as far as
    its users report; the API does not say. So: the next Saturday 00:00 UTC. A
    refusal on a Saturday itself means the reset has not happened yet that day,
    so the next try is six hours later rather than a week.
    """
    from datetime import UTC, timedelta

    refused = refused_at.astimezone(UTC)
    midnight = refused.replace(hour=0, minute=0, second=0, microsecond=0)
    if refused.weekday() == 5:  # Saturday
        return refused + timedelta(hours=6)
    return midnight + timedelta(days=(5 - refused.weekday()) % 7)


def gpu_quota_pause(
    artifacts_dir: Path, target: str, now: datetime | None = None
) -> GpuQuotaPause | None:
    """The pause in force when the newest round was refused for the weekly GPU quota.

    Only the newest round counts: once any later round gets through, there is no
    pause. Rounds that run somewhere other than Kaggle's GPU are never paused.
    """
    import sqlite3
    from datetime import UTC

    if target not in _KAGGLE_TARGETS:
        return None
    db = artifacts_dir / "experiment_log.db"
    if not db.is_file():
        return None
    try:
        with contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
            row = conn.execute(
                "SELECT round_num, completed_at, rejected_reason FROM experiments "
                "ORDER BY round_num DESC LIMIT 1"
            ).fetchone()
    except sqlite3.Error:
        return None
    if row is None or not row[1] or not _GPU_QUOTA_RE.search(str(row[2] or "")):
        return None
    try:
        refused_at = datetime.fromisoformat(str(row[1])).astimezone(UTC)  # naive = local
    except ValueError:
        return None
    until = gpu_quota_resets_after(refused_at)
    if until <= (now or datetime.now(UTC)):
        return None
    return GpuQuotaPause(round_num=int(row[0]), refused_at=refused_at, until=until)


# Kaggle's reply when the account already has as many GPU notebooks running as it may,
# e.g. "Maximum batch GPU session count of 2 reached." (Enveda R174-R176, 7 Dec 2026).
_GPU_SESSIONS_RE = re.compile(r"batch GPU session count", re.IGNORECASE)
GPU_SESSION_WAIT_MINUTES = 30


def gpu_session_wait(artifacts_dir: Path, target: str, now: datetime | None = None) -> str:
    """Why a GPU round should wait for a free session, or "" when it needn't.

    The account may run only so many GPU notebooks at once. After a refusal for that,
    a new push within minutes is refused again (Enveda: three in 81 minutes), so the
    loop waits GPU_SESSION_WAIT_MINUTES. It names this project's own notebooks still
    running on Kaggle, which the monitor collects as they finish; a question to the
    person about "stuck sessions" is never needed (q-4be911 asked about two that had
    already finished).
    """
    import sqlite3
    from datetime import UTC, timedelta

    if target not in _KAGGLE_TARGETS:
        return ""
    db = artifacts_dir / "experiment_log.db"
    if not db.is_file():
        return ""
    try:
        with contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
            row = conn.execute(
                "SELECT round_num, completed_at, rejected_reason FROM experiments "
                "ORDER BY round_num DESC LIMIT 1"
            ).fetchone()
    except sqlite3.Error:
        return ""
    if row is None or not row[1] or not _GPU_SESSIONS_RE.search(str(row[2] or "")):
        return ""
    try:
        refused_at = datetime.fromisoformat(str(row[1])).astimezone(UTC)  # naive = local
    except ValueError:
        return ""
    until = refused_at + timedelta(minutes=GPU_SESSION_WAIT_MINUTES)
    if until <= (now or datetime.now(UTC)):
        return ""
    from researchforge.kaggle.late_rounds import pending_rounds

    running = sorted(pending_rounds(artifacts_dir))
    ours = (
        f"this project's {', '.join(f'R{n}' for n in running)} still on Kaggle (collected as "
        "they finish)"
        if running
        else "the sessions belong to other projects on the account"
    )
    return (
        f"Kaggle's GPU sessions are all in use (R{row[0]} was refused); {ours}. "
        f"Next try about {until.astimezone():%H:%M}"
    )


def competition_ended(artifacts_dir: Path, now: datetime | None = None) -> datetime | None:
    """The competition's deadline once it has passed, else None.

    Setup stores Kaggle's deadline (UTC) in competition_metadata.json. Nothing read
    it, so ended competitions kept polling Kaggle and offering Submit (Gemma 4
    closed 2 Dec 2026). An unknown deadline counts as open.
    """
    from datetime import UTC

    meta = read_json(artifacts_dir / "competition_metadata.json", {}) or {}
    raw = str(meta.get("deadline") or "").strip() if isinstance(meta, dict) else ""
    if not raw:
        return None
    try:
        deadline = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=UTC)
    return deadline if deadline <= (now or datetime.now(UTC)) else None


def withdraw_offers_after_end(artifacts_dir: Path) -> list[str]:
    """Close every open question of a competition that has ended. Returns the ids closed.

    Kaggle takes no submissions after the deadline, so a "yes" could only fail, and no
    other answer (a compute choice, a next step) changes anything either: ended cards
    still said "2 question(s) wait for your answer" weeks after the end (Gemma).
    """
    ended = competition_ended(artifacts_dir)
    if ended is None:
        return []
    from researchforge.kaggle.ending import OFFER_KEY

    closed = []
    for item in open_interactions(artifacts_dir):
        if item.answer_key == OFFER_KEY:
            continue  # the one question made for after the end: the replay offer
        why = (
            "so Kaggle takes no more submissions"
            if item.kind == "submission_approval"
            else "so the answer would change nothing"
        )
        dismiss(
            artifacts_dir,
            item.id,
            f"withdrawn: the competition ended {ended.astimezone():%d %b %Y}, {why}",
        )
        closed.append(item.id)
    return closed


RETIRED_FILE = "watcher_retired.json"


def watcher_done(artifacts_dir: Path) -> str:
    """Why the background watcher of an ended competition can stop now, or "".

    After the deadline it only waits for the last scores: until the close report is
    written, or SCORING_GRACE_DAYS have passed with no submission still being scored.
    """
    from datetime import UTC, timedelta

    ended = competition_ended(artifacts_dir)
    if ended is None:
        return ""
    from researchforge.kaggle.submission import leaderboard_by_round

    if any(v.get("status") == "pending" for v in leaderboard_by_round(artifacts_dir).values()):
        return ""
    when = f"the competition ended {ended.astimezone():%d %b %Y}"
    if (artifacts_dir / "close_report.json").exists():
        return f"{when} and its close report is written"
    from researchforge.kaggle import ending

    if ending.waiting(artifacts_dir):
        return ""  # its private scores may still come: checked once a day (0.4.81)
    if ending.done(artifacts_dir):
        return f"{when}; no private scores after {ending.wait_days(artifacts_dir)} days"
    if datetime.now(UTC) - ended >= timedelta(days=SCORING_GRACE_DAYS):
        return f"{when}; nothing has been left to score for {SCORING_GRACE_DAYS} days"
    return ""


def retired(artifacts_dir: Path) -> dict[str, Any] | None:
    """When and why the watcher stopped for good, if it did."""
    data = read_json(artifacts_dir / RETIRED_FILE, None)
    return data if isinstance(data, dict) and data.get("at") else None


def retire_watcher(artifacts_dir: Path, slug: str, why: str) -> str:
    """Record that the watcher stopped for good and remove its background service.

    On macOS removing the launchd job ends this very process, so the record is written
    first. Returns what was done.
    """
    import subprocess
    import sys

    atomic_write_json(
        artifacts_dir / RETIRED_FILE,
        {"at": datetime.now().isoformat(timespec="seconds"), "reason": why},
    )
    if sys.platform == "darwin":
        label = f"com.researchforge.watcher.{slug}"
        plist = Path.home() / "Library" / "LaunchAgents" / f"{label}.plist"
        plist.unlink(missing_ok=True)
        subprocess.run(["launchctl", "remove", label], capture_output=True, check=False)
        return f"removed {label}"
    from researchforge.kaggle import service_install

    _, detail = service_install.uninstall(sys.platform, slug)
    return f"removed {detail}"


# Sensors that only make sense while a competition takes rounds and submissions.
# After the end the idea sensors and the daily briefing stop too: a closed competition
# sent "0 experiments, 0 improved" every morning, and gathered ideas nothing would try.
ENDED_STOPS = (
    "kernel_watcher_sensor",
    "submission_status_sensor",
    "auto_run_sensor",
    "hypothesis_pool_sensor",
    "arxiv_scanner_sensor",
    "news_sensor",
    "morning_briefing_sensor",
)
SCORING_GRACE_DAYS = 3


def stopped_by_end(artifacts_dir: Path, sensor: str) -> str:
    """Why a sensor is off because the competition ended, or "" when it should run.

    Submission checks go on for a few days after the end while a submission is still
    being scored, so its score isn't missed; nothing else needs Kaggle any more, and no
    new idea or daily briefing helps. The close report announces itself once.
    """
    from datetime import UTC, timedelta

    if sensor not in ENDED_STOPS:
        return ""
    ended = competition_ended(artifacts_dir)
    if ended is None:
        return ""
    if sensor == "submission_status_sensor":
        from researchforge.kaggle import ending

        if ending.private_check_due(artifacts_dir):
            return ""  # waiting for the private scores: one look a day (0.4.81)
    if sensor == "submission_status_sensor" and datetime.now(UTC) - ended < timedelta(
        days=SCORING_GRACE_DAYS
    ):
        from researchforge.kaggle.submission import leaderboard_by_round

        if any(v.get("status") == "pending" for v in leaderboard_by_round(artifacts_dir).values()):
            return ""
    return f"the competition ended {ended.astimezone():%d %b %Y}"


# ---------------------------------------------------------------------------
# Notifications and submission offers
# ---------------------------------------------------------------------------


def split_options(text: str) -> list[str]:
    """A question's answers from one string.

    Split on ``|`` when there is one, else on commas outside brackets and double quotes, so an
    answer like "Switch to local (runs run_benchmark.py here, which pushes kernels)"
    stays whole instead of turning into two half-answers.
    """
    if "|" in text:
        return [o.strip() for o in text.split("|") if o.strip()]
    out: list[str] = []
    buf: list[str] = []
    depth, quote = 0, ""
    for ch in text:
        if quote:
            quote = "" if ch == quote else quote
        elif ch == '"':
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            out.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    out.append("".join(buf))
    return [o.strip() for o in out if o.strip()]


def notify_topic(artifacts_dir: Path | None) -> tuple[str, str]:
    """The ntfy topic this competition's alerts go to, and where it is set.

    ``NTFY_TOPIC`` in the environment wins, then the project's own topic (Run configs),
    then the machine-wide one (``researchforge notify setup``, or Run configs). Where is
    "env", "project", "machine", or "" when no topic is set and alerts are not sent.
    """
    import os

    env = os.environ.get("NTFY_TOPIC", "").strip()
    if env:
        return env, "env"
    if artifacts_dir is not None and artifacts_dir.name == ".researchforge":
        repo = read_json(artifacts_dir / "auto_run.json", {}) or {}  # a repo project's own
        own = str(repo.get("ntfy_topic") or "").strip() if isinstance(repo, dict) else ""
        if own:
            return own, "project"
    elif artifacts_dir is not None:
        setup = read_json(artifacts_dir / "overnight_setup.json", {}) or {}
        setup = setup if isinstance(setup, dict) else {}
        answers = (setup.get("user_answers") or {}).get("answers") or {}
        # A topic the person gave as a setup answer counts: that is where they subscribed.
        own = str(setup.get("ntfy_topic") or answers.get("ntfy_topic") or "").strip()
        if own:
            return own, "project"
    from researchforge.notifications.service import _load_notify_config

    machine = str(_load_notify_config().get("ntfy_topic") or "").strip()
    return (machine, "machine") if machine else ("", "")


LAST_PUSH_FILE = "last_push.json"
REPEAT_WINDOW_SECONDS = 24 * 3600


def _repeat(artifacts_dir: Path | None, category: str, message: str) -> bool:
    """Whether this exact push was the last one this project sent, within a day."""
    if artifacts_dir is None:
        return False
    last = read_json(artifacts_dir / LAST_PUSH_FILE, None)
    if not isinstance(last, dict):
        return False
    if last.get("category") != category or last.get("message") != message:
        return False
    try:
        sent_at = datetime.fromisoformat(str(last.get("sent_at")))
    except ValueError:
        return False
    return (datetime.now() - sent_at).total_seconds() < REPEAT_WINDOW_SECONDS


def _remember_sent(artifacts_dir: Path | None, category: str, message: str) -> None:
    if artifacts_dir is None:
        return
    with contextlib.suppress(OSError):
        atomic_write_json(
            artifacts_dir / LAST_PUSH_FILE,
            {
                "category": category,
                "message": message,
                "sent_at": datetime.now().isoformat(timespec="seconds"),
            },
        )


def notify(
    artifacts_dir: Path, category: str, message: str, *, topic: str = "", priority: str = "default"
) -> bool:
    """Push a notification if this competition's level allows ``category``. Never raises.

    The same message is never pushed twice in a row for one project within a day:
    a loop that repeats itself must not spend the machine's ntfy quota. (A Kaggle
    auto-run pushing "0 round(s) ran" every 5 minutes once used it all up, and the
    day's other messages never arrived.)
    """
    import os

    if not should_notify(artifacts_dir, category):
        return False
    topic = topic or notify_topic(artifacts_dir)[0]
    if not topic:
        return False
    if _repeat(artifacts_dir, category, message):
        return False
    try:
        from researchforge.notifications.service import Channel, Notification, send_notification

        old = os.environ.get("NTFY_TOPIC")
        os.environ["NTFY_TOPIC"] = topic
        try:
            slug = (
                artifacts_dir.parent.name  # a repo project: its folder's name
                if artifacts_dir.name == ".researchforge"
                else artifacts_dir.name.removeprefix(".overnight_")
            )
            sent = send_notification(
                Notification(
                    title=f"ResearchForge: {slug}",
                    message=message,
                    channel=Channel.NTFY,
                    priority=priority,
                )
            )
            if sent:
                _remember_sent(artifacts_dir, category, message)
            return sent
        finally:
            if old is None:
                os.environ.pop("NTFY_TOPIC", None)
            else:
                os.environ["NTFY_TOPIC"] = old
    except Exception:
        return False


# "Submit R21's output to Kaggle?", "Should we submit R5?" (the round asked about).
_ASKS_SUBMIT = re.compile(r"(?i)\bsubmit\b[^?]*?\bR(\d+)\b")
_YES_NO = {"yes", "no", "y", "n"}


def submission_round(question: str, options: list[str] | None = None) -> int | None:
    """The round a yes/no question asks to submit, or None for any other question."""
    m = _ASKS_SUBMIT.search(question or "")
    if m is None or any(o.strip().lower() not in _YES_NO for o in options or []):
        return None
    return int(m.group(1))


def _with_public_share(artifacts_dir: Path, question: str) -> str:
    """The question, ending with how much of the test set the public leaderboard scores.

    Quoted from the competition's own pages, or "unknown"; never guessed (K-2).
    """
    from researchforge.kaggle.public_share import public_share, share_line

    if "Public leaderboard" in question:
        return question
    slug = artifacts_dir.name.removeprefix(".overnight_")
    try:
        line = share_line(public_share(artifacts_dir, slug))
    except Exception:  # a convenience line must never stop the question being asked
        line = share_line({"status": "unreadable"})
    return f"{question} {line}"


def ask_submission(
    artifacts_dir: Path,
    round_num: int,
    question: str,
    *,
    source: str = "",
    require_output: bool = True,
    notify_person: bool = True,
) -> Interaction:
    """Ask whether to submit one round; answering "yes" submits it (kaggle.submission).

    A round already offered and still open is not asked again: the engine and the
    agent driving a launch both offer improved rounds, seconds apart.
    """
    from researchforge.kaggle.submission import submittable_or_recovered

    if require_output:
        can = submittable_or_recovered(artifacts_dir, round_num)
        if can is None:
            raise ValueError(
                f"Kaggle couldn't be read for R{round_num}'s output just now, so whether it "
                "wrote a submission file is unknown; nothing was asked. Try again later."
            )
        if not can:
            raise ValueError(
                f"R{round_num} left nothing Kaggle takes (it wrote no submission file), "
                "so it cannot be submitted; nothing was asked"
            )
    key = f"round:{round_num}"
    for open_item in open_interactions(artifacts_dir):
        if open_item.kind == "submission_approval" and open_item.answer_key == key:
            return open_item
    question = _with_public_share(artifacts_dir, question)
    item = request_interaction(
        artifacts_dir,
        question,
        kind="submission_approval",
        options=["yes", "no"],
        default="no",
        answer_key=key,
        source=source or "submission offer",
    )
    if not notify_person:
        return item
    slug = artifacts_dir.name.removeprefix(".overnight_")
    notify(
        artifacts_dir,
        "candidate",
        f"🎯 Submission candidate: {question}\n"
        f"Approve on the dashboard (🔔) to submit it, or: researchforge kaggle respond {slug} "
        f"{item.id} yes",
        priority="high",
    )
    return item


def _reviewer_keeps(artifacts_dir: Path, round_num: int) -> bool:
    """Run the reviewer on the round's gain and record its verdict; never blocks on error."""
    from researchforge.kaggle import reviewer
    from researchforge.kaggle.submission import record_round_outputs, round_outputs

    try:
        verdict = reviewer.review_round(artifacts_dir, round_num)
    except Exception:  # the reviewer only argues from records; a failure is no verdict
        return True
    if verdict is None:
        return True
    out = dict(round_outputs(artifacts_dir, round_num))
    out["reviewer"] = reviewer.as_record(verdict)
    record_round_outputs(artifacts_dir, round_num, out)
    return verdict.kept


def offer_submission(
    artifacts_dir: Path,
    round_num: int,
    title: str,
    metric: float | None,
    target: str,
    *,
    note: str = "",
) -> Interaction | None:
    """Ask the human whether to submit an improved round, as the submission policy says.

    ``note`` is added to the question (a steered round: what it followed, and whether
    it beat the best).

    aggressive   — after any improved round, even one that left nothing to submit
    balanced     — after an improved round that left something Kaggle takes (its
                   Kaggle notebook or a submission file), wherever it ran
    conservative — never proactively; the user asks for candidates themselves

    Nothing is submitted until the person answers "yes" (kaggle.submission does it then).
    """
    from researchforge.kaggle.fixes import unproven
    from researchforge.kaggle.submission import round_outputs, submittable_or_recovered

    policy = LoopControl.load(artifacts_dir).submission_policy
    if policy == "conservative":
        return None
    if round_outputs(artifacts_dir, round_num).get("vault_held") is False:
        return None  # its local gain didn't hold on the vault (roadmap 1.5b)
    if not _reviewer_keeps(artifacts_dir, round_num):
        return None  # the reviewer explained the gain away (roadmap 4.1)
    if unproven(artifacts_dir, round_num):
        return None  # a fix round that has not shown the error is gone would fail again
    if policy == "balanced" and not submittable_or_recovered(artifacts_dir, round_num):
        return None
    scored = isinstance(metric, (int, float))
    shown = f"{metric:.4f}" if scored else "unscored"
    measured = (
        f"metric {shown}, measured on {target}"
        if scored
        else f"ran on {target} and wrote a submission but printed no score; "
        "only Kaggle can score it"
    )
    if note:
        measured += f"; {note}"
    return ask_submission(
        artifacts_dir,
        round_num,
        f"Submit R{round_num} '{title}' ({measured}) to Kaggle?",
        require_output=policy == "balanced",
    )
