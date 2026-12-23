"""How much of the test set the public leaderboard scores, as the competition states it.

A public-LB score on a small share of the test data is a noisy guide to the final,
private score (Enveda, 2026: the public order of the 18 best submissions said almost
nothing about their private order, Spearman 0.17). So the question
"Submit R21 to Kaggle?" names the share, quoting the competition's own pages.

Kaggle's API does not give participants the share as a number (only a competition's
host can read its leaderboard settings), and each competition words it its own way:
"evenly divided between the public and private splits", "There is no public/private
leaderboard split", "approximately 20% of the test data". So the sentence that states
it is quoted as the page gives it, and when no page states it the answer is
"unknown". It is never guessed (the #75 rule).
"""

from __future__ import annotations

import contextlib
import html
import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from researchforge.kaggle.workspace import atomic_write_json, read_json

CACHE_FILENAME = "public_share.json"
_KEEP = timedelta(days=7)  # competition pages rarely change once it has started
_RETRY_UNREADABLE = timedelta(hours=1)
_MAX_QUOTE = 300

# The rules pages are Kaggle's boilerplate ("a representative sample of the test
# data") for every competition: they never state this one's share.
_BOILERPLATE_PAGES = {"rules", "foundational-rules"}

_PAGES_SNIPPET = """
import json, sys
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi()
api.authenticate()
pages = api.competition_list_pages(sys.argv[1]) or []
print("RF_PAGES=" + json.dumps([[p.name or "", p.content or ""] for p in pages]))
"""

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9“\"(])")
# About the leaderboard's split, not any "public" ("No public spectra exist for this
# molecule", Enveda's data page): it names the leaderboard, or public and private.
_ABOUT_THE_SPLIT = re.compile(
    r"(?i)\bleaderboard\b|\bpublic\b.*\bprivate\b|\bprivate\b.*\bpublic\b"
)
_STATES_A_SHARE = re.compile(
    r"(?i)\d+(?:\.\d+)?\s?%|\bper ?cent\b|\bhalf\b|\bevenly\b|\bequally\b"
    r"|\bno public\s*/\s*private\b|\bno (?:separate )?(?:public|private) (?:leaderboard|split)\b"
)


def _plain(content: str) -> str:
    """Page content (HTML or Markdown) as plain text."""
    text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", content)
    text = re.sub(r"(?i)<br\s*/?>|</(p|li|h\d|div|tr)>", "\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"\*\*|__|`|\$\$[^$]*\$\$", "", text)
    return text


def find_share(pages: list[tuple[str, str]]) -> tuple[str, str] | None:
    """The first sentence, on any page but the rules, that states the public share.

    Returns ``(page name, sentence)``. A sentence counts only when it is about the
    public leaderboard and states how it is split: a percentage, a half or an even
    split, or that there is no split. Anything less is not a statement of the share.
    """
    for name, content in pages:
        if name.strip().lower() in _BOILERPLATE_PAGES:
            continue
        for block in _plain(content).split("\n"):
            for sentence in _SENTENCE_END.split(" ".join(block.split())):
                if _ABOUT_THE_SPLIT.search(sentence) and _STATES_A_SHARE.search(sentence):
                    quote = sentence.strip()
                    if len(quote) > _MAX_QUOTE:
                        quote = quote[: _MAX_QUOTE - 1].rstrip() + "…"
                    return name, quote
    return None


def _read_pages(slug: str) -> list[tuple[str, str]] | None:
    """The competition's pages through Kaggle's API; None when they can't be read."""
    from researchforge.kaggle.competition_reader import run_on_kaggle_python

    out = run_on_kaggle_python(_PAGES_SNIPPET, slug, timeout=60)
    for line in out.splitlines():
        if line.startswith("RF_PAGES="):
            try:
                raw = json.loads(line.removeprefix("RF_PAGES="))
            except ValueError:
                return None
            return [(str(n), str(c)) for n, c in raw if isinstance(c, str)]
    return None


def _now() -> datetime:
    return datetime.now(UTC)


def public_share(artifacts_dir: Path, slug: str) -> dict[str, Any]:
    """``{"status": "stated" | "unknown" | "unreadable", "page", "quote", "read_at"}``.

    Read once and kept in the project folder for a week; a failed read is retried
    after an hour.
    """
    path = artifacts_dir / CACHE_FILENAME
    cached = read_json(path, None)
    if isinstance(cached, dict) and cached.get("slug") == slug:
        try:
            age = _now() - datetime.fromisoformat(str(cached.get("read_at")))
        except ValueError:
            age = _KEEP
        keep = _RETRY_UNREADABLE if cached.get("status") == "unreadable" else _KEEP
        if age < keep:
            return cached
    pages = _read_pages(slug)
    found = find_share(pages) if pages is not None else None
    record: dict[str, Any] = {
        "slug": slug,
        "status": "unreadable" if pages is None else "stated" if found else "unknown",
        "page": found[0] if found else None,
        "quote": found[1] if found else None,
        "read_at": _now().isoformat(timespec="seconds"),
    }
    with contextlib.suppress(OSError):  # the question still gets its line; no cache
        atomic_write_json(path, record)
    return record


def share_line(share: dict[str, Any]) -> str:
    """The sentence the submission question ends with."""
    if share.get("status") == "stated":
        page, quote = share["page"], share["quote"]
        return f"Public leaderboard, as the competition's {page} page states it: “{quote}”"
    if share.get("status") == "unknown":
        return "Public leaderboard share: unknown (the competition's pages don't state it)."
    return "Public leaderboard share: unknown (Kaggle's pages couldn't be read just now)."
