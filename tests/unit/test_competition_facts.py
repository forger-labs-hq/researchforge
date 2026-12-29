"""The competition's facts from Kaggle's API, and the arXiv search built from them (0.4.60).

Every project had task "classification", metric "score" and a slug for a title: the
public page is a script-built app, so scraping it found only "<title> | Kaggle", and
every arXiv scan searched "classification score machine learning" (662,669 papers).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from researchforge.kaggle import competition_reader as cr
from researchforge.kaggle.run_config import arxiv_query, query_from_facts

SANTA = {
    "title": "Santa 2026 - The Elf Calculator",
    "subtitle": "Write arithmetic programs to build large target numbers from small starting "
    "values in the fewest steps",
    "metric": "Santa 2026 Metric",
    "category": "Featured",
    "tags": ["optimization", "holidays and cultural events", "custom metric"],
}


def test_the_query_comes_from_what_the_competition_says_it_is() -> None:
    assert query_from_facts(SANTA["title"], SANTA["subtitle"]) == (
        "all:arithmetic AND all:programs AND all:target AND all:numbers"
    )
    s6e12 = query_from_facts(
        "Predicting Employee Attrition", "Playground Series - Season 6 Episode 12"
    )
    assert s6e12 == "all:employee AND all:attrition"  # a generic subtitle: the title
    assert query_from_facts("Santa 2026", "") == ""  # one word matches anything


def test_an_old_project_is_backfilled_once_and_its_scoring_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    art = tmp_path / ".overnight_santa-2026"
    art.mkdir()
    old = {
        "slug": "santa-2026", "title": "Santa 2026", "description": "Santa 2026 | Kaggle",
        "evaluation_section": "", "metric_name": "score", "metric_direction": "minimize",
        "metric_direction_source": "leaderboard", "task_type": "classification",
    }  # fmt: skip
    (art / "competition_metadata.json").write_text(json.dumps(old))
    (art / "overnight_setup.json").write_text(json.dumps({"competition_slug": "santa-2026"}))
    calls: list[str] = []
    monkeypatch.setattr(cr, "fetch_api_facts", lambda slug: calls.append(slug) or SANTA)
    assert "The Elf Calculator" in cr.backfill(art)
    now = json.loads((art / "competition_metadata.json").read_text())
    assert now["subtitle"].startswith("Write arithmetic programs")
    assert now["task_type"] == "optimization" and now["kaggle_metric"] == "Santa 2026 Metric"
    assert now["metric_name"] == "score" and now["metric_direction"] == "minimize"
    assert arxiv_query(art).startswith("all:arithmetic")
    assert cr.backfill(art) == "" and calls == ["santa-2026"]  # once
    assert cr.CompetitionMetadata.load(art) is not None  # extra keys don't break loading


def test_no_facts_no_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    art = tmp_path / ".overnight_x"
    art.mkdir()
    (art / "competition_metadata.json").write_text(json.dumps({"slug": "x", "title": "X"}))
    monkeypatch.setattr(cr, "fetch_api_facts", lambda slug: {})
    assert cr.backfill(art) == ""
