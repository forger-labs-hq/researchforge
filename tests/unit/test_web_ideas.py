"""Ideas from the internet (roadmap 3.4): credit kept, duplicates refused, no future answers.

The acceptance searched GitHub from #79's symptom with #79's date as the cutoff (see the
PR): python/cpython#109234 (2023, document `contextlib.closing` for sqlite3 connections)
and #135333 (2025, "sqlite3 context manager does not close …") came back, the real root
cause of #79, with URL, author and date.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from researchforge.kaggle import web_ideas


def _art(tmp_path: Path, cutoff: str | None = None) -> Path:
    art = tmp_path / ".overnight_comp"
    art.mkdir()
    setup = {"replay_cutoff": cutoff} if cutoff else {}
    (art / "overnight_setup.json").write_text(json.dumps(setup))
    return art


def test_an_idea_keeps_its_url_author_and_date(tmp_path: Path) -> None:
    art = _art(tmp_path)
    entry = web_ideas.add(
        art,
        "Pseudo-label the test set with high-confidence predictions",
        url="https://www.kaggle.com/competitions/x/discussion/1",
        author="winner",
        date="2025-03-01",
        source="writeup",
    )
    assert entry["credit"] == (
        "idea from winner (https://www.kaggle.com/competitions/x/discussion/1), "
        "implemented by ResearchForge"
    )
    pool = json.loads((art / "pending_hypotheses.json").read_text())
    assert pool[0]["source"] == "web_writeup" and pool[0]["source_date"] == "2025-03-01"
    with pytest.raises(web_ideas.IdeaRefused, match="already in the pool"):
        web_ideas.add(
            art,
            "pseudo-label the test set with high-confidence predictions",
            url="https://example.com/b",
            author="b",
        )
    with pytest.raises(web_ideas.IdeaRefused, match="already gave"):
        web_ideas.add(art, "Another idea", url=pool[0]["source_refs"][0], author="winner")
    with pytest.raises(web_ideas.IdeaRefused, match="URL"):
        web_ideas.add(art, "x", url="not a url", author="a")


def test_a_replay_refuses_future_and_undated_sources(tmp_path: Path) -> None:
    art = _art(tmp_path, cutoff="2026-12-21")
    with pytest.raises(web_ideas.IdeaRefused, match="after this replay's cutoff"):
        web_ideas.add(
            art, "Use the winning trick", url="https://x.io/w", author="w", date="2026-12-22"
        )
    with pytest.raises(web_ideas.IdeaRefused, match="undated"):
        web_ideas.add(art, "Use the winning trick", url="https://x.io/w", author="w")
    assert (
        web_ideas.add(
            art, "Use contextlib.closing", url="https://x.io/a", author="a", date="2023-09-10"
        )["source_date"]
        == "2023-09-10"
    )


def test_github_search_is_cut_off_in_a_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def fake_get(url: str, params: dict[str, object], **kw: object) -> httpx.Response:
        seen.update(params)
        body = {
            "items": [
                {
                    "title": "sqlite3 context manager does not close",
                    "html_url": "https://github.com/python/cpython/issues/135333",
                    "user": {"login": "pnsaevik"},
                    "created_at": "2025-06-10T00:00:00Z",
                    "comments": 4,
                    "state": "open",
                }
            ]
        }
        return httpx.Response(200, json=body, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", fake_get)
    found = web_ideas.github_issues("sqlite3 close", before="2026-12-21")
    assert seen["q"] == "sqlite3 close created:<2026-12-21"
    assert found == [
        {
            "title": "sqlite3 context manager does not close",
            "url": "https://github.com/python/cpython/issues/135333",
            "author": "pnsaevik",
            "date": "2025-06-10",
            "comments": 4,
            "state": "open",
        }
    ]
