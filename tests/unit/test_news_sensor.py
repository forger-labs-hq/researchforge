"""The news sensor: the competition's Kaggle discussions and Hacker News, every cycle.

Its real acceptance ran on copies of Santa's and S6E12's records against the live
sources (20 discussion topics each; 3 and 1 credited ideas). Here the sources are
stand-ins with the same shape.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from researchforge.kaggle import control, news

SLUG = "santa-2026"


def _topic(i: int, title: str, votes: int = 0, pinned: bool = False) -> dict:  # type: ignore[type-arg]
    url = f"https://www.kaggle.com/competitions/{SLUG}/discussion/{i}"
    return {
        "id": i, "title": title, "url": url, "author": f"user{i}", "votes": votes,
        "replies": 3, "posted": "2026-12-26", "pinned": pinned,
    }  # fmt: skip


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, list[str], list[str]]:
    d = tmp_path / f".overnight_{SLUG}"
    d.mkdir()
    (d / "competition_metadata.json").write_text(json.dumps({"title": "Santa 2026"}))
    (d / "pending_hypotheses.json").write_text("[]")
    feed: list[str] = []
    alerts: list[str] = []
    monkeypatch.setattr(control, "feed_update", lambda art, title, msg: feed.append(msg))
    monkeypatch.setattr(control, "notify", lambda art, kind, msg, **k: alerts.append(msg))
    return d, feed, alerts


def test_new_topics_reach_updates_and_useful_ones_become_credited_ideas(
    project, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    d, feed, alerts = project
    topics = [
        _topic(1, "How to get started + Official Discord", 13, pinned=True),
        _topic(2, "What did NOT move the frontier: measured null results", 5),
        _topic(3, "Looking for teammates", 20),
        _topic(4, "Is 0.839 CV actually achievable?", 6),  # a question needs 10
        _topic(5, "A tiny note", 1),
    ]
    monkeypatch.setattr(news, "kaggle_topics", lambda slug: topics)
    monkeypatch.setattr(news, "hn_stories", lambda q: [])
    status, detail = news.run(d, SLUG)
    assert status == "ok"
    assert detail.startswith("5 new discussion topic(s), 0 Hacker News, 1 idea(s) added")
    assert detail.endswith("sources: Kaggle discussions and announcements, Hacker News")
    pool = json.loads((d / "pending_hypotheses.json").read_text())
    assert [h["source"] for h in pool] == ["kaggle_discussion"]
    assert "measured null results" in pool[0]["idea"]
    assert pool[0]["credit"].startswith("user2 (https://www.kaggle.com/")
    assert "already open" in feed[0] and alerts == []  # the first look alerts nothing

    topics.append(_topic(6, "Host update: the private split", 2, pinned=True))
    assert news.run(d, SLUG)[1].startswith("1 new discussion topic(s)")
    assert alerts and "Kaggle announcement" in alerts[0]
    assert news.run(d, SLUG)[1].startswith("0 new")  # nothing twice


def test_a_topic_voted_up_after_it_was_first_seen_becomes_an_idea(
    project, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """Every topic is new with 0 votes; the sensor used to judge it only then (30 Dec:
    "0 idea(s) added" on every run, though S6E12's EDA notes and Quantum's "invsqrt
    carry edit lifts the public best" were voted up later)."""
    d, _feed, _alerts = project
    topics = [_topic(7, "RezOps Briefing: an invsqrt carry edit lifts the public best", 0)]
    monkeypatch.setattr(news, "kaggle_topics", lambda slug: topics)
    monkeypatch.setattr(news, "hn_stories", lambda q: [])
    assert "0 idea(s) added" in news.run(d, SLUG)[1]
    topics[0] = {**topics[0], "votes": 6}  # a day later, the same topic voted up
    assert "1 idea(s) added" in news.run(d, SLUG)[1]
    assert "0 idea(s) added" in news.run(d, SLUG)[1]  # and only once
    pool = json.loads((d / "pending_hypotheses.json").read_text())
    assert len(pool) == 1 and "invsqrt" in pool[0]["idea"]


def test_a_failing_source_is_reported_and_the_other_still_runs(
    project, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    d, feed, _ = project

    def limited(slug: str) -> list:  # type: ignore[type-arg]
        raise RuntimeError("429 Too Many Requests")

    story = {"id": "9", "title": "Santa 2026 on HN", "url": "u", "points": 40, "posted": ""}
    monkeypatch.setattr(news, "kaggle_topics", limited)
    monkeypatch.setattr(news, "hn_stories", lambda q: [story])
    status, detail = news.run(d, SLUG)
    assert status == "ok" and "1 Hacker News" in detail and "429 Too Many Requests" in detail
    assert "Santa 2026 on HN" in feed[0]
    monkeypatch.setattr(news, "hn_stories", limited)
    assert news.run(d, SLUG)[0] == "error"  # both failed


def test_it_stops_with_the_competition() -> None:
    assert "news_sensor" in control.ENDED_STOPS
