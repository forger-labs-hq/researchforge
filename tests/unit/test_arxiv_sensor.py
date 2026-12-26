"""The arXiv sensor reports the ideas a scan added, and searches what the project says.

It returned the first five arXiv ideas ever pooled, so every day said "5 arXiv ideas"
and repeated them; and Santa's query was "classification score machine learning",
built from a task type setup had got wrong.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from researchforge.kaggle import cli, run_config

SLUG = "santa-2026"


def _project(tmp_path: Path) -> Path:
    d = tmp_path / f".overnight_{SLUG}"
    d.mkdir()
    (d / "overnight_setup.json").write_text(json.dumps({"competition_slug": SLUG}))
    (d / "competition_metadata.json").write_text(
        json.dumps({"task_type": "classification", "metric_name": "score"})
    )
    old = [{"idea": f"old arXiv idea {i}", "source": "arxiv"} for i in range(6)]
    (d / "pending_hypotheses.json").write_text(json.dumps(old))
    return d


def test_only_the_new_ideas_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from researchforge.intelligence import scanner

    d = _project(tmp_path)
    searched: list[str] = []

    def add_one(intel: Path, art: Path) -> None:
        pool = json.loads((art / "pending_hypotheses.json").read_text())
        pool.append({"idea": "large neighbourhood search with restarts", "source": "arxiv"})
        (art / "pending_hypotheses.json").write_text(json.dumps(pool))

    monkeypatch.setattr(scanner, "_run_arxiv_cycle", lambda q, *a: searched.append(q))
    monkeypatch.setattr(scanner, "inject_arxiv_ideas_into_hypothesis_pool", add_one)
    monkeypatch.setattr(cli, "_project_provider", lambda *a: None)
    assert cli._run_arxiv_scan(SLUG, d) == ["large neighbourhood search with restarts"]
    assert searched == ["classification score machine learning"]

    run_config.set_field(d, "arxiv_query", "large neighborhood search program synthesis")
    assert run_config.arxiv_query(d) == "large neighborhood search program synthesis"
    monkeypatch.setattr(scanner, "inject_arxiv_ideas_into_hypothesis_pool", lambda *a: None)
    assert cli._run_arxiv_scan(SLUG, d) == []  # nothing new: says 0, not 5
    assert searched[-1] == "large neighborhood search program synthesis"
    view = run_config.config_view(d)
    assert view["arxiv_query_default"] == "classification score machine learning"
