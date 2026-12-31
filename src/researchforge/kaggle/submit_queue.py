"""The submission queue: approve now, and RF sends it when Kaggle can take it.

Kaggle takes a submission only when today's limit has room, nothing else for the
competition is being sent, and (on competitions that take one at a time) the last
submission has its score. Before this, approving at the wrong moment failed and left
the question open, so the person had to come back and approve again. Now an approval
that has to wait goes into this queue: the question closes, and the monitor sends the
queued rounds in the order they were approved, as soon as Kaggle is ready.

Only the person's own "yes" puts a round here; the queue never adds one, and it sends
a round only while that round's offer is still answered "yes": a later "no", a bulk
clear or a dismissal takes it out (27 Dec, S6E12 R14 was sent after its offer was
cleared). A queued round can be cancelled until it's sent. A refusal that waiting won't fix (Kaggle
refused the notebook itself) takes the round out of the queue and says why in the
notifications, with what happens next.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from researchforge.kaggle.workspace import atomic_write_json, project_lock, read_json

FILE = "submit_queue.json"
_KEEP_DONE = 20  # sent / refused / cancelled items kept for the dashboard's history
# The "approve it again" endings of the wait messages: in the queue nothing needs redoing.
_AGAIN = re.compile(
    r";?\s*the question stays open, approve it again then\.?|\s*approve again once that "
    r"one has its score \(the offer stays open\)\.?",
    re.I,
)


@dataclass
class Item:
    round: int
    title: str
    qid: str
    approved_at: str
    state: str = "queued"  # queued | sent | refused | cancelled
    wait: str = ""  # why it is still waiting, in words
    detail: str = ""  # Kaggle's reply once sent, or why it was refused
    updated_at: str = ""
    key: str = ""  # this approval's own id: a round approved again gets a new entry


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _load_raw(artifacts_dir: Path) -> dict[str, Any]:
    raw = read_json(artifacts_dir / FILE, {}) or {}
    return raw if isinstance(raw, dict) else {}


def load(artifacts_dir: Path) -> list[Item]:
    known = set(Item.__dataclass_fields__)
    out: list[Item] = []
    for x in _load_raw(artifacts_dir).get("items", []):
        if isinstance(x, dict) and isinstance(x.get("round"), int):
            out.append(Item(**{k: v for k, v in x.items() if k in known}))
    return out


def _save(artifacts_dir: Path, items: list[Item], **extra: Any) -> None:
    raw = _load_raw(artifacts_dir)
    queued = [i for i in items if i.state == "queued"]
    # Newest last, by when it changed: a round sent or refused just now is the newest,
    # wherever it sat in the list, and the oldest are the ones trimmed.
    done = sorted((i for i in items if i.state != "queued"), key=lambda i: i.updated_at)
    done = done[-_KEEP_DONE:]
    raw.update(extra)
    raw["items"] = [asdict(i) for i in queued + done]
    atomic_write_json(artifacts_dir / FILE, raw)


def pending(artifacts_dir: Path) -> list[Item]:
    """Queued rounds, oldest approval first."""
    return sorted(
        (i for i in load(artifacts_dir) if i.state == "queued"), key=lambda i: i.approved_at
    )


def mark_one_at_a_time(artifacts_dir: Path) -> None:
    """This competition refused a submission while scoring the last: wait for scores first."""
    with project_lock(artifacts_dir):
        raw = _load_raw(artifacts_dir)
        if not raw.get("one_at_a_time"):
            _save(artifacts_dir, load(artifacts_dir), one_at_a_time=True)


def plain_wait(reason: str) -> str:
    return _AGAIN.sub("", reason).strip().rstrip(".") or reason


def enqueue(artifacts_dir: Path, round_num: int, title: str, qid: str, reason: str) -> Item:
    with project_lock(artifacts_dir):
        items = load(artifacts_dir)
        for i in items:
            if i.round == round_num and i.state == "queued":
                return i
        item = Item(
            round_num,
            title,
            qid,
            _now(),
            wait=plain_wait(reason),
            updated_at=_now(),
            key=uuid.uuid4().hex[:10],
        )
        items.append(item)
        _save(artifacts_dir, items)
        return item


def withdraw(artifacts_dir: Path, qid: str, why: str) -> list[int]:
    """Take out the queued rounds a closed offer had put here. Returns their rounds."""
    with project_lock(artifacts_dir):
        items = load(artifacts_dir)
        out = []
        for i in items:
            if i.state == "queued" and i.qid == qid:
                i.state, i.detail, i.updated_at = "cancelled", why, _now()
                out.append(i.round)
        if out:
            _save(artifacts_dir, items)
        return out


def offer_still_yes(artifacts_dir: Path, item: Item) -> str:
    """ "" when the round's offer is answered "yes"; else why it may not be sent."""
    from researchforge.kaggle import control

    offer = next((q for q in control.load_interactions(artifacts_dir) if q.id == item.qid), None)
    if offer is None:
        return f"its offer {item.qid} can't be found"
    if offer.status == "answered" and offer.answer.strip().lower() == "yes":
        return ""
    if offer.status == "open":
        return f"its offer {item.qid} has no yes recorded"
    return f"its offer {item.qid} was {offer.status} {offer.answer!r} at {offer.answered_at[11:16]}"


def queued_line(artifacts_dir: Path, round_num: int) -> str:
    """What the person sees after approving a round that has to wait."""
    q = pending(artifacts_dir)
    pos = next((n for n, i in enumerate(q, 1) if i.round == round_num), None)
    item = next((i for i in q if i.round == round_num), None)
    where = f" (#{pos} of {len(q)} in the queue)" if pos and len(q) > 1 else ""
    if item is not None and item.wait == plain_wait("sending now"):
        return (
            f"R{round_num} is approved and queued{where}: RF is sending it to Kaggle now. "
            "The result shows in the submission queue, also after a refresh."
        )
    why = f" Waiting: {item.wait}." if item and item.wait else ""
    return f"R{round_num} is queued{where}: RF sends it as soon as Kaggle can take it.{why}"


def entry(artifacts_dir: Path, key: str) -> Item | None:
    return next((i for i in load(artifacts_dir) if key and i.key == key), None)


def outcome_line(artifacts_dir: Path, round_num: int, key: str = "") -> str:
    """What happened to a round just approved: sent, refused (and why), or still queued."""
    last = entry(artifacts_dir, key)
    if last is None:
        return f"R{round_num} isn't in the submission queue"
    if last.state == "sent":
        return f"R{round_num} submitted to Kaggle: {last.detail}"
    if last.state == "refused":
        return f"R{round_num} was not submitted: {last.detail} Its offer is open again."
    if last.state == "cancelled":
        return f"R{round_num} was not submitted: {last.detail}"
    return queued_line(artifacts_dir, round_num)


def cancel(artifacts_dir: Path, round_num: int) -> Item:
    with project_lock(artifacts_dir):
        items = load(artifacts_dir)
        hit = next((i for i in items if i.round == round_num and i.state == "queued"), None)
        if hit is None:
            raise KeyError(f"R{round_num} isn't in the submission queue")
        hit.state, hit.detail, hit.updated_at = "cancelled", "cancelled by you", _now()
        _save(artifacts_dir, items)
        return hit


def _waiting_for_scores(artifacts_dir: Path) -> str:
    from researchforge.kaggle.submission import still_scoring

    if not _load_raw(artifacts_dir).get("one_at_a_time"):
        return ""
    busy = still_scoring(artifacts_dir)
    return f"Kaggle is still scoring {busy}; this competition takes one at a time" if busy else ""


RECONCILE_HOURS = 48


def reconcile(artifacts_dir: Path) -> str:
    """Rounds marked refused that Kaggle has anyway: recorded as sent, once each.

    On 30 Dec S6E12's R66 reached Kaggle while the process sending it was restarted,
    then showed as "refused: left no submission file" because its local copy had been
    cleared after scoring. Each recently refused round not in the send log is looked up
    on Kaggle's list once; one that is there becomes "sent", with its Kaggle ref.
    """
    from researchforge.kaggle import control
    from researchforge.kaggle.submission import _log_entries, _record_found, on_kaggle

    items = load(artifacts_dir)
    logged = {e.get("round") for e in _log_entries(artifacts_dir)}
    raw = _load_raw(artifacts_dir)
    checked = set(raw.get("reconciled_keys") or [])
    cutoff = (datetime.now() - timedelta(hours=RECONCILE_HOURS)).isoformat(timespec="seconds")
    slug = artifacts_dir.name.removeprefix(".overnight_")
    from researchforge.kaggle.submission import _NETWORK

    fixed: list[str] = []
    restored: list[str] = []
    for item in items:
        if item.state != "refused" or item.round in logged or item.updated_at < cutoff:
            continue
        mark = item.key or f"{item.round}@{item.updated_at}"
        if mark in checked:
            continue
        found = on_kaggle(slug, item.round)
        if found is None:
            return ""  # Kaggle's list unreadable: try again at the next check
        checked.add(mark)
        if found:
            item.state = "sent"
            item.detail = _record_found(artifacts_dir, item.round, found[0])
            item.updated_at = _now()
            logged.add(item.round)
            fixed.append(f"R{item.round}")
        elif _NETWORK.search(item.detail) and control.restore_yes(
            artifacts_dir, item.qid, item.approved_at
        ):
            # Refused only because the network failed, and the person hasn't touched the
            # question since: their approval stands and the round goes back in line.
            item.state, item.wait, item.updated_at = "queued", "", _now()
            item.detail = "back in the queue: the network failed, not Kaggle"
            restored.append(f"R{item.round}")
    _save(artifacts_dir, items, reconciled_keys=sorted(checked))
    if fixed:
        control.notify(
            artifacts_dir,
            "candidate",
            f"{', '.join(fixed)} were on Kaggle after all: recorded as submitted, not sent again.",
        )
    if restored:
        control.notify(
            artifacts_dir,
            "alert",
            f"{', '.join(restored)} were closed by a network failure, not by Kaggle: your "
            "approvals are back in the queue and go out in order.",
        )
    done = [f"recorded {', '.join(fixed)} from Kaggle's list"] if fixed else []
    done += [f"restored {', '.join(restored)} to the queue"] if restored else []
    return "; ".join(done)


MIN_GAP_SECONDS = 120  # between two sends for one competition (the person, 30 Dec)


def _rate_limited() -> str:
    from researchforge.kaggle import rate_limit

    if rate_limit.wait_left():
        return (
            f"Kaggle asked for fewer requests (429); the next try is after {rate_limit.next_try()}"
        )
    return ""


def _too_soon(artifacts_dir: Path) -> str:
    """A short gap between two sends, so a burst of approvals doesn't hit Kaggle at once."""
    from researchforge.kaggle.submission import _log_entries

    sent = [str(e.get("at") or "") for e in _log_entries(artifacts_dir)]
    if not sent:
        return ""
    try:
        last = datetime.fromisoformat(max(sent))
    except ValueError:
        return ""
    gap = (datetime.now() - last).total_seconds()
    if gap >= MIN_GAP_SECONDS:
        return ""
    after = (last + timedelta(seconds=MIN_GAP_SECONDS)).strftime("%H:%M:%S")
    return f"spacing sends {MIN_GAP_SECONDS // 60} min apart; this one goes after {after}"


def _tell_once_about_limit(artifacts_dir: Path, queue: list[Item], limit: str) -> None:
    """One notice per reset: which approved rounds wait for tomorrow's submissions."""
    from researchforge.kaggle import control
    from researchforge.kaggle.submission import daily_allowance

    left = daily_allowance(artifacts_dir) or {}
    resets = str(left.get("resets_at") or "")
    raw = _load_raw(artifacts_dir)
    if not resets or raw.get("limit_notice_for") == resets:
        return
    raw["limit_notice_for"] = resets
    atomic_write_json(artifacts_dir / FILE, raw)
    rounds = ", ".join(f"R{i.round}" for i in queue)
    at = resets[11:16] if len(resets) >= 16 else "the reset"
    control.notify(
        artifacts_dir,
        "alert",
        f"Today's Kaggle submissions are used up. {rounds} stay queued, in order, and go out "
        f"after the reset at {at}: no need to approve them again.",
    )


def process(artifacts_dir: Path) -> str:
    """Send the oldest queued round if Kaggle can take it. Returns what it did, or ""."""
    with project_lock(artifacts_dir):
        return _process(artifacts_dir)


def _process(artifacts_dir: Path) -> str:
    from researchforge.kaggle import control
    from researchforge.kaggle.submission import SubmitWait, _limit_reached, submit_round

    queue = pending(artifacts_dir)
    if not queue:
        return ""
    if control.competition_ended(artifacts_dir) is not None:
        items = load(artifacts_dir)
        for i in items:
            if i.state == "queued":
                i.state, i.detail, i.updated_at = "cancelled", "the competition ended", _now()
        _save(artifacts_dir, items)
        control.notify(
            artifacts_dir,
            "alert",
            f"The competition ended with {len(queue)} round(s) still queued "
            f"({', '.join(f'R{i.round}' for i in queue)}); Kaggle takes no more submissions.",
        )
        return f"cancelled {len(queue)}: the competition ended"
    head = queue[0]
    items = load(artifacts_dir)
    item = next(i for i in items if i.round == head.round and i.state == "queued")
    # The gate: only the person's standing "yes" sends a round.
    stale = offer_still_yes(artifacts_dir, item)
    if stale:
        item.state, item.detail, item.updated_at = "cancelled", f"not sent: {stale}", _now()
        _save(artifacts_dir, items)
        control.notify(
            artifacts_dir,
            "alert",
            f"Queued R{item.round} was not submitted: {stale}. Approve it again to send it.",
        )
        return f"R{item.round} not sent: {stale}"
    # Waits that need no call to Kaggle to see.
    limit = _limit_reached(artifacts_dir)
    if limit:
        _tell_once_about_limit(artifacts_dir, queue, limit)
    wait = (
        limit or _waiting_for_scores(artifacts_dir) or _rate_limited() or _too_soon(artifacts_dir)
    )
    if wait:
        item.wait, item.updated_at = plain_wait(wait), _now()
        _save(artifacts_dir, items)
        return ""
    slug = artifacts_dir.name.removeprefix(".overnight_")
    try:
        reply = submit_round(artifacts_dir, slug, item.round, item.title)
    except SubmitWait as w:
        item.wait, item.updated_at = plain_wait(str(w)), _now()
        _save(artifacts_dir, items)
        return ""
    except ValueError as exc:
        item.state, item.detail, item.updated_at = "refused", str(exc), _now()
        _save(artifacts_dir, items)
        # The offer opens again, so the person can approve it once the reason is fixed;
        # the refusal and its reason stay in the queue's recent list.
        control.reopen(artifacts_dir, item.qid, f"Not submitted: {exc}")
        rest = len(queue) - 1
        control.notify(
            artifacts_dir,
            "alert",
            (
                f"Queued R{item.round} was not submitted: {exc}"
                + (f" The {rest} round(s) behind it stay queued." if rest else "")
            )[:300],
            priority="high",
        )
        return f"R{item.round} refused: {str(exc)[:120]}"
    item.state, item.detail, item.wait, item.updated_at = "sent", reply[-300:], "", _now()
    _save(artifacts_dir, items)
    rest = len(queue) - 1
    control.notify(
        artifacts_dir,
        "candidate",
        (
            f"Queued R{item.round} submitted to Kaggle (approved {item.approved_at[11:16]})."
            + (f" {rest} more queued." if rest else "")
        ),
    )
    return f"R{item.round} submitted from the queue"


def view(artifacts_dir: Path) -> dict[str, Any]:
    """The queue for the dashboard: queued in order, then recent results."""
    items = load(artifacts_dir)
    return {
        "queued": [asdict(i) for i in pending(artifacts_dir)],
        "recent": [
            asdict(i)
            for i in sorted(
                (i for i in items if i.state != "queued"), key=lambda i: i.updated_at, reverse=True
            )[:5]
        ],
        "one_at_a_time": bool(_load_raw(artifacts_dir).get("one_at_a_time")),
    }
