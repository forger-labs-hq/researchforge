"""A project's proposed lessons: the person keeps or drops each one (roadmap M-E).

The close report and replays write ``proposed_lessons.yaml`` in the project folder,
every lesson ``status: proposed``. Nothing reaches the ledger on its own:

- **keep** files the lesson in the ledger with the next ``L-NNN`` id. It stays
  ``proposed`` there ("seen in one project: advice, not a rule") until outcomes or the
  person confirm it;
- **drop** removes it for good.

Either way the choice is remembered in ``proposed_lessons_done.json``, so a close report
rewritten when more private scores arrive doesn't bring a decided lesson back.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from researchforge.kaggle.workspace import atomic_write_json, read_json

LESSONS_FILE = "proposed_lessons.yaml"
DONE_FILE = "proposed_lessons_done.json"


def _blocks(text: str) -> list[str]:
    body = "\n".join(line for line in text.splitlines() if not line.startswith("# "))
    return [b.strip("\n") for b in body.split("\n---\n") if b.strip()]


def _decided(art: Path) -> dict[str, Any]:
    data = read_json(art / DONE_FILE, {}) or {}
    return data if isinstance(data, dict) else {}


def decided_claims(art: Path) -> set[str]:
    return {str(e.get("claim")) for e in _decided(art).get("decided") or [] if isinstance(e, dict)}


def pending(art: Path) -> list[dict[str, Any]]:
    """The proposed lessons not yet kept or dropped, numbered from 1."""
    path = art / LESSONS_FILE
    if not path.is_file():
        return []
    done = decided_claims(art)
    out: list[dict[str, Any]] = []
    for block in _blocks(path.read_text(encoding="utf-8")):
        try:
            raw = yaml.safe_load(block)
        except yaml.YAMLError:
            continue
        if isinstance(raw, dict) and raw.get("claim") and str(raw["claim"]) not in done:
            out.append({"n": len(out) + 1, **raw})
    return out


def without_decided(art: Path, text: str) -> str:
    """The proposed-lessons file minus lessons already kept or dropped."""
    done = decided_claims(art)
    if not done:
        return text
    header = "\n".join(line for line in text.splitlines() if line.startswith("# "))
    kept = []
    for block in _blocks(text):
        try:
            raw = yaml.safe_load(block)
        except yaml.YAMLError:
            raw = None
        if not (isinstance(raw, dict) and str(raw.get("claim")) in done):
            kept.append(block)
    return (header + "\n" if header else "") + "\n---\n".join(kept) + ("\n" if kept else "")


def _next_id() -> str:
    from researchforge.lessons import ledger

    ids = [int(x["id"].split("-", 1)[1]) for x in ledger.all_lessons()]
    return f"L-{(max(ids) + 1) if ids else 1:03d}"


def decide(art: Path, keep: list[int], drop: list[int]) -> list[str]:
    """Keep (file in the ledger) or drop the numbered lessons. Returns what was done."""
    from researchforge.lessons import ledger

    lessons = {x["n"]: x for x in pending(art)}
    unknown = [n for n in [*keep, *drop] if n not in lessons]
    if unknown:
        raise ValueError(f"no pending lesson numbered {', '.join(map(str, unknown))}")
    if set(keep) & set(drop):
        raise ValueError("a lesson can't be both kept and dropped")
    state = _decided(art)
    log = list(state.get("decided") or [])
    said = []
    ledger.sync()
    for n in keep:
        raw = {k: v for k, v in lessons[n].items() if k != "n"}
        raw["id"] = _next_id()
        raw["status"] = "proposed"
        lid = raw["id"]
        ledger.put(raw)
        log.append({"claim": str(raw["claim"]), "kept_as": lid, "at": _now()})
        said.append(f"kept {n} as {lid}")
    for n in drop:
        log.append({"claim": str(lessons[n]["claim"]), "dropped": True, "at": _now()})
        said.append(f"dropped {n}")
    state["decided"] = log
    atomic_write_json(art / DONE_FILE, state)
    path = art / LESSONS_FILE
    path.write_text(without_decided(art, path.read_text(encoding="utf-8")), encoding="utf-8")
    return said


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")
