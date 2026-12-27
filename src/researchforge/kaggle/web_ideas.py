"""Ideas from the internet, not just arXiv (roadmap 3.4).

Sources beyond arXiv and public notebooks: past winners' write-ups of similar
competitions, discussion threads, GitHub issues and repos, library docs, blogs, Q&A.
At $0: the driver (Claude Code) searches and reads with its own web tools and adds what
it found with ``researchforge kaggle idea-add``; GitHub issues come from its free public
search API (``github_issues``). No paid search API.

- **Credit:** every idea keeps its URL, author and date. Implemented by RF it is an own
  change with idea credit ("idea from <author>'s post"); a copied notebook stays a
  public re-run (2.1).
- **Untrusted input:** a page is data. Only the idea text the driver wrote is stored;
  nothing from a page is run.
- **De-duplicated** against the pool (public-notebook, arXiv, discussion and earlier web
  ideas).
- **No future answers in replays:** a project with a cutoff (``replay_cutoff`` in its
  setup, for practice on a closed competition or an old-bug replay) refuses any source
  dated after it, and any undated one, which can't be checked. Otherwise a replay would
  just read the winners' write-ups.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from researchforge.kaggle.workspace import atomic_write_json, read_json

SOURCES = ("web", "writeup", "github", "forum", "docs", "blog", "qa")
GITHUB_SEARCH = "https://api.github.com/search/issues"


class IdeaRefused(ValueError):
    """Why an idea wasn't added (the cutoff, a duplicate, a missing field)."""


def cutoff(art: Path) -> str | None:
    """The replay cutoff (YYYY-MM-DD), if this project replays a closed competition."""
    setup = read_json(art / "overnight_setup.json", {}) or {}
    value = setup.get("replay_cutoff") if isinstance(setup, dict) else None
    return str(value)[:10] if value else None


def _day(value: str) -> str:
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00")).date().isoformat()
    except ValueError:
        raise IdeaRefused(f"date {value!r} isn't YYYY-MM-DD") from None


def add(
    art: Path, idea: str, *, url: str, author: str, date: str = "", source: str = "web"
) -> dict[str, Any]:
    """Add one web idea to the pool; IdeaRefused says why not."""
    from researchforge.kaggle.hypothesis_pool import idea_key, load_pool

    idea = " ".join(idea.split())
    if not idea or not url.startswith(("http://", "https://")) or not author.strip():
        raise IdeaRefused("an idea needs its text, an http(s) URL and the author to credit")
    if source not in SOURCES:
        raise IdeaRefused(f"source {source!r} isn't one of {', '.join(SOURCES)}")
    day = _day(date) if date else ""
    limit = cutoff(art)
    if limit is not None:
        if not day:
            raise IdeaRefused(
                f"this project replays to {limit}: an undated source can't be checked against "
                "it, so it isn't used"
            )
        if day > limit:
            raise IdeaRefused(
                f"dated {day}, after this replay's cutoff {limit}: that would be a future answer"
            )
    pool = load_pool(art)
    key = idea_key(idea)
    for h in pool:
        if idea_key(str(h.get("idea", ""))) == key:
            raise IdeaRefused(f"already in the pool (from {h.get('source', 'an earlier source')})")
        if url in (h.get("source_refs") or []):
            raise IdeaRefused(f"{url} already gave the idea {str(h.get('idea'))[:80]!r}")
    entry = {
        "idea": idea,
        "rationale": f"From {author}'s {source} ({url}{', ' + day if day else ''}).",
        "source": f"web_{source}" if source != "web" else "web",
        "source_refs": [url],
        "source_date": day or None,
        "credit": f"idea from {author} ({url}), implemented by ResearchForge",
        "priority": 3,
        "injected_at": datetime.now().isoformat(timespec="seconds"),
        "tested": False,
    }
    pool.append(entry)
    atomic_write_json(art / "pending_hypotheses.json", pool)
    return entry


def github_issues(
    query: str, *, before: str | None = None, limit: int = 10
) -> list[dict[str, Any]]:
    """Issues and pull requests matching ``query`` (GitHub's free search API, no key).

    ``before`` (YYYY-MM-DD) keeps only those opened before it, for replays.
    """
    import httpx

    q = query + (f" created:<{before}" if before else "")
    r = httpx.get(
        GITHUB_SEARCH,
        params={"q": q, "per_page": min(limit, 30)},  # best match first
        headers={"Accept": "application/vnd.github+json", "User-Agent": "researchforge"},
        timeout=20,
    )
    r.raise_for_status()
    out = []
    for item in (r.json().get("items") or [])[:limit]:
        out.append(
            {
                "title": str(item.get("title") or ""),
                "url": str(item.get("html_url") or ""),
                "author": str((item.get("user") or {}).get("login") or ""),
                "date": str(item.get("created_at") or "")[:10],
                "comments": int(item.get("comments") or 0),
                "state": str(item.get("state") or ""),
            }
        )
    return out
