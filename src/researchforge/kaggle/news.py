"""The news sensor: what people are saying about the competition, every monitor cycle.

Two free sources, no paid API:

- **Kaggle discussions** of the competition (Kaggle's own API, the account RF already
  uses): new topics, and pinned posts (the host's announcements) marked as such.
- **Hacker News** (its public Algolia search): stories that match the competition.

New items go to the dashboard's Updates (``control.feed_update``; a pinned announcement
also to the phone, as an alert). A discussion that people found useful (votes or
replies) and that is about method rather than teams or rules becomes a candidate idea in
the pool, with its author and link credited; the loop reads it like any other idea.

Only titles, authors, counts and links are read: no competition data. A source that
fails (rate limit, network) is recorded and tried again next cycle; the others still run.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from researchforge.kaggle.workspace import atomic_write_json, read_json

STATE = "news_state.json"
SOURCES = "Kaggle discussions and announcements, Hacker News"
HN_SEARCH = "https://hn.algolia.com/api/v1/search_by_date"
IDEA_VOTES = 5  # votes that make a discussion worth an idea
QUESTION_VOTES = 10  # a question ("…?") needs more: most ask, few report
# Threads about people, rules or logistics, not method.
_NOT_METHOD = re.compile(
    r"\b(team(mate)?s?|teaming|merge request|looking for|recruit|discord|allowed|rules?|"
    r"deadline|prize|congrat\w*|thank\w*|hello|hi all|question|credit|original authors?|"
    r"how to|how do|help)\b",
    re.I,
)


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------


def kaggle_topics(slug: str) -> list[dict[str, Any]]:
    """The competition's discussion topics, newest activity first (Kaggle's API)."""
    import importlib

    try:  # the kaggle package the Kaggle CLI comes in; not a ResearchForge dependency
        KaggleApi = importlib.import_module("kaggle.api.kaggle_api_extended").KaggleApi
        types = importlib.import_module("kagglesdk.competitions.types.competition_api_service")
    except ImportError as exc:
        raise RuntimeError(
            "the kaggle package isn't importable here (pip install -U kaggle)"
        ) from exc
    ApiListCompetitionTopicsRequest = types.ApiListCompetitionTopicsRequest
    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as kaggle:
        req = ApiListCompetitionTopicsRequest()
        req.competition_name = slug
        resp = kaggle.competitions.competition_api_client.list_competition_topics(req)
    out = []
    for t in resp.topics or []:
        out.append(
            {
                "id": int(t.id),
                "title": str(t.title or "").strip(),
                "url": "https://www.kaggle.com" + str(t.topic_url or ""),
                "author": str(t.author_name or ""),
                "votes": int(t.votes or 0),
                "replies": int(t.comment_count or 0),
                "posted": str(t.post_date or "")[:19],
                "pinned": bool(t.is_sticky),
            }
        )
    return out


def hn_stories(query: str, limit: int = 10) -> list[dict[str, Any]]:
    """Hacker News stories matching ``query``, newest first (free, no key)."""
    import httpx  # its own CA bundle: urllib failed certificate checks on python.org builds

    r = httpx.get(
        HN_SEARCH,
        params={"query": query, "tags": "story", "hitsPerPage": limit},
        headers={"User-Agent": "researchforge-news-sensor"},
        timeout=20,
    )
    r.raise_for_status()
    hits = r.json().get("hits", [])
    return [
        {
            "id": str(h.get("objectID")),
            "title": str(h.get("title") or "").strip(),
            "url": h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID')}",
            "points": int(h.get("points") or 0),
            "posted": str(h.get("created_at") or "")[:19],
        }
        for h in hits
        if h.get("title")
    ]


def hn_queries(artifacts_dir: Path, slug: str) -> list[str]:
    """The competition by name, plus the project's own topic when Run configs sets one."""
    meta = read_json(artifacts_dir / "competition_metadata.json", {}) or {}
    title = str((meta if isinstance(meta, dict) else {}).get("title") or slug.replace("-", " "))
    setup = read_json(artifacts_dir / "overnight_setup.json", {}) or {}
    topic = str((setup if isinstance(setup, dict) else {}).get("arxiv_query") or "").strip()
    return [f'"{title}" kaggle'] + ([topic] if topic else [])


# ---------------------------------------------------------------------------
# One cycle
# ---------------------------------------------------------------------------


def worth_an_idea(topic: dict[str, Any]) -> bool:
    if topic["pinned"] or _NOT_METHOD.search(topic["title"]):
        return False
    needed = QUESTION_VOTES if topic["title"].rstrip().endswith("?") else IDEA_VOTES
    return bool(topic["votes"] >= needed)


def _add_ideas(artifacts_dir: Path, topics: list[dict[str, Any]]) -> int:
    from researchforge.kaggle.hypothesis_pool import idea_key, load_pool

    pool = load_pool(artifacts_dir)
    known = {idea_key(str(h.get("idea", ""))) for h in pool}
    added = 0
    for t in topics:
        idea = f'Test what the Kaggle discussion "{t["title"]}" reports'
        if idea_key(idea) in known:
            continue
        pool.append(
            {
                "idea": idea,
                "rationale": (
                    f"{t['author']}'s discussion ({t['votes']} votes, {t['replies']} replies): "
                    "read it, take the method or the measured result it describes, and test it "
                    "against our best."
                ),
                "source": "kaggle_discussion",
                "source_refs": [t["url"]],
                "credit": f"{t['author']} ({t['url']})",
                "priority": 3,
                "injected_at": datetime.now().isoformat(timespec="seconds"),
                "tested": False,
            }
        )
        added += 1
    if added:
        atomic_write_json(artifacts_dir / "pending_hypotheses.json", pool)
    return added


def run(artifacts_dir: Path, slug: str) -> tuple[str, str]:
    """One news check. Returns (status, detail) for the sensor record."""
    from researchforge.kaggle import control

    state = read_json(artifacts_dir / STATE, {}) or {}
    state = state if isinstance(state, dict) else {}
    seen_topics = set(state.get("kaggle_seen") or [])
    seen_hn = set(state.get("hn_seen") or [])
    first = "kaggle_seen" not in state
    errors: list[str] = []

    new_topics: list[dict[str, Any]] = []
    topics: list[dict[str, Any]] = []
    try:
        topics = kaggle_topics(slug)
        new_topics = [t for t in topics if t["id"] not in seen_topics]
        seen_topics |= {t["id"] for t in topics}
    except Exception as exc:  # rate limit, network, auth: try again next cycle
        errors.append(f"Kaggle discussions: {type(exc).__name__}: {str(exc)[:120]}")
    new_hn: list[dict[str, Any]] = []
    try:
        stories = [s for q in hn_queries(artifacts_dir, slug) for s in hn_stories(q)]
        new_hn = list({s["id"]: s for s in stories if s["id"] not in seen_hn}.values())
        seen_hn |= {s["id"] for s in stories}
    except Exception as exc:
        errors.append(f"Hacker News: {type(exc).__name__}: {str(exc)[:120]}")

    # Every topic in the list is judged on its votes now, not only when it is new: a
    # topic first seen with 0 votes (they all are, at first) and voted up later used to
    # be skipped for good. A topic that became an idea isn't added again.
    made = set(state.get("idea_topics") or [])
    ripe = [t for t in topics if t["id"] not in made and worth_an_idea(t)]
    ideas = _add_ideas(artifacts_dir, ripe)
    made |= {t["id"] for t in ripe}
    pinned = [t for t in new_topics if t["pinned"]]
    if new_topics or new_hn:
        lines = [
            f"{'📌 ' if t['pinned'] else ''}{t['title']} ({t['author']}, {t['votes']} votes)"
            for t in new_topics[:4]
        ] + [f"HN: {s['title']} ({s['points']} points)" for s in new_hn[:2]]
        label = "already open" if first else "new"
        control.feed_update(
            artifacts_dir,
            "news",
            f"{len(new_topics)} {label} discussion topic(s)"
            + (f", {len(new_hn)} Hacker News stor(y/ies)" if new_hn else "")
            + (f", {ideas} idea(s) added" if ideas else "")
            + ": "
            + "; ".join(lines),
        )
    for t in pinned if not first else []:  # the host's announcements reach the phone
        control.notify(
            artifacts_dir, "alert", f"Kaggle announcement on {slug}: {t['title']} {t['url']}"
        )
    state.update(
        {
            "kaggle_seen": sorted(seen_topics)[-500:],
            "idea_topics": sorted(made)[-500:],
            "hn_seen": sorted(seen_hn)[-500:],
            "last_run_at": datetime.now().isoformat(timespec="seconds"),
            "last_found": {"kaggle": len(new_topics), "hn": len(new_hn), "ideas": ideas},
            "recent": (new_topics[:10] + (state.get("recent") or []))[:20],
        }
    )
    atomic_write_json(artifacts_dir / STATE, state)
    detail = (
        f"{len(new_topics)} new discussion topic(s), {len(new_hn)} Hacker News, "
        f"{ideas} idea(s) added · sources: {SOURCES}"
    )
    if errors:
        return ("error" if len(errors) == 2 else "ok"), detail + " · failed: " + "; ".join(errors)
    return "ok", detail
