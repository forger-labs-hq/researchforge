"""Hypotheses from the model's own knowledge, labelled, as well as from stored papers.

B11 from the Spooky benchmark: setup's arXiv search returned only classic text
classification papers, so no hypothesis was ever a pretrained transformer, the
idea that won the run before. And when arXiv refused the search outright, a
project with no papers could never re-synthesize at all.
"""

from __future__ import annotations

import json
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from researchforge.ai import service as ai_service
from researchforge.ai.synthesis import label_model_knowledge, synthesize
from researchforge.autorun import engine
from researchforge.config.settings import ResearchSettings, load_settings
from researchforge.research.context_export import (
    MODEL_KNOWLEDGE_INSTRUCTION,
    MODEL_KNOWLEDGE_LABEL,
    PAPERS_ONLY_INSTRUCTION,
    build_context,
    grounding_instructions,
)
from researchforge.storage.db import open_project_db
from researchforge.storage.hypothesis_repository import list_hypotheses
from researchforge.storage.project_repository import get_project
from researchforge.storage.scan_repository import get_latest_scan


def _idea(hypothesis_id: str, papers: list[str], rationale: str) -> dict[str, object]:
    return {
        "hypothesis_id": hypothesis_id,
        "title": "Fine-tune a pretrained transformer",
        "claim": "A fine-tuned pretrained encoder beats the n-gram stack on log loss.",
        "rationale": rationale,
        "supporting_paper_ids": papers,
        "feasibility": "medium",
        "estimated_effort": "medium",
        "expected_gain": "high",
        "novelty_confidence": "low",
        "status": "speculative",
        "proposed_experiment": "Fine-tune a small encoder for 2 epochs and compare log loss.",
    }


class StubProvider:
    """Returns one canned reply and records what it was asked."""

    name = "stub/stub"

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.systems: list[str] = []
        self.users: list[str] = []

    def generate(self, system: str, user: str, *, max_tokens: int = 8192) -> str:
        self.systems.append(system)
        self.users.append(user)
        return self.reply


def _reply(*ideas: dict[str, object], landscape: bool) -> str:
    hypotheses = yaml.safe_dump({"hypotheses": list(ideas)})
    if not landscape:
        return f"<hypotheses>\n{hypotheses}</hypotheses>"
    land = yaml.safe_dump(
        {
            "summary": "s",
            "directions": [
                {
                    "direction_id": "dir-001",
                    "name": "n",
                    "description": "d",
                    "paper_ids": ["2401.00001"],
                }
            ],
        }
    )
    return f"<landscape>\n{land}</landscape>\n<hypotheses>\n{hypotheses}</hypotheses>"


class TestGroundingRules:
    def test_on_by_default_the_bundle_allows_labelled_ideas(self) -> None:
        rules = grounding_instructions(ResearchSettings())
        assert MODEL_KNOWLEDGE_INSTRUCTION in rules
        assert MODEL_KNOWLEDGE_LABEL in MODEL_KNOWLEDGE_INSTRUCTION
        assert PAPERS_ONLY_INSTRUCTION not in rules

    def test_off_every_hypothesis_must_cite_a_paper(self) -> None:
        rules = grounding_instructions(ResearchSettings(ideas_from_model_knowledge=False))
        assert PAPERS_ONLY_INSTRUCTION in rules
        assert MODEL_KNOWLEDGE_INSTRUCTION not in rules


class TestLabel:
    def test_an_idea_that_cites_no_paper_says_where_it_came_from(self) -> None:
        artifact = {"hypotheses": [_idea("hyp-001", [], "Standard for text classification.")]}
        label_model_knowledge(artifact)
        rationale = artifact["hypotheses"][0]["rationale"]  # type: ignore[index]
        assert rationale == f"{MODEL_KNOWLEDGE_LABEL} Standard for text classification."

    def test_a_cited_idea_and_an_already_labelled_one_are_left_alone(self) -> None:
        cited = _idea("hyp-001", ["2401.00001"], "Shown in the paper.")
        labelled = _idea("hyp-002", [], f"{MODEL_KNOWLEDGE_LABEL} Known to work.")
        artifact = {"hypotheses": [cited, labelled]}
        label_model_knowledge(artifact)
        assert cited["rationale"] == "Shown in the paper."
        assert labelled["rationale"] == f"{MODEL_KNOWLEDGE_LABEL} Known to work."


class TestReSynthesisWithoutPapers:
    """funnel_project has a repository scan and no papers, as after arXiv refused a search."""

    def _bundle(self) -> object:
        with closing(open_project_db()) as conn:
            project = get_project(conn)
            scan = get_latest_scan(conn)
            assert project is not None and scan is not None
            return build_context(conn, project, scan, load_settings())

    def test_the_ideas_come_from_the_model_and_are_labelled(
        self, funnel_project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider = StubProvider(_reply(_idea("hyp-001", [], "Standard practice."), landscape=False))
        monkeypatch.setattr(ai_service, "resolve_provider", lambda **kwargs: provider)
        messages: list[str] = []
        with closing(open_project_db()) as conn:
            before = {h.hypothesis_id for h in list_hypotheses(conn)}
            added = engine.resynthesize_hypotheses(conn, None, None, "", messages.append)
            stored = {h.hypothesis_id: h for h in list_hypotheses(conn)}

        assert len(added) == 1 and added[0] not in before
        idea = stored[added[0]]
        assert idea.supporting_paper_ids == []
        assert idea.evidence_status == "unsupported"
        assert idea.rationale == f"{MODEL_KNOWLEDGE_LABEL} Standard practice."
        assert any("model's own knowledge" in m for m in messages)
        # Asked for hypotheses alone: there is no paper to build a landscape on.
        assert "No papers were retrieved" in provider.systems[0]
        assert "<landscape>" not in provider.systems[0]

    def test_a_small_local_models_unquoted_colon_still_gives_ideas(
        self, funnel_project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """qwen3:8b on Kaggle (benchmarks, 26 Dec) left the label's colon unquoted."""
        reply = (
            "<hypotheses>\n"
            "hypotheses:\n"
            "  - hypothesis_id: hyp-001\n"
            "    title: Quantize the classifier to int8\n"
            "    claim: Int8 weights keep F1 and cut latency.\n"
            f"    rationale: {MODEL_KNOWLEDGE_LABEL} Quantization reduces computation: "
            "fewer bits per weight, faster matmuls\n"
            "    supporting_paper_ids: []\n"
            "    feasibility: high\n"
            "    estimated_effort: low\n"
            "    expected_gain: medium\n"
            "    novelty_confidence: low\n"
            "    status: speculative\n"
            "    proposed_experiment: Quantize with torch.ao and compare F1 and p95 latency.\n"
            "</hypotheses>"
        )
        with pytest.raises(yaml.YAMLError):  # the strict parse rejects it
            yaml.safe_load(reply.split("<hypotheses>\n")[1].split("</hypotheses>")[0])
        monkeypatch.setattr(ai_service, "resolve_provider", lambda **kwargs: StubProvider(reply))
        messages: list[str] = []
        with closing(open_project_db()) as conn:
            added = engine.resynthesize_hypotheses(conn, None, None, "", messages.append)
            stored = {h.hypothesis_id: h for h in list_hypotheses(conn)}
        assert len(added) == 1
        assert stored[added[0]].rationale == (
            f"{MODEL_KNOWLEDGE_LABEL} Quantization reduces computation: fewer bits per weight, "
            "faster matmuls"
        )

    def test_a_bare_list_of_ideas_is_taken_as_the_hypotheses(
        self, funnel_project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """qwen3:8b (benchmarks, 26 Dec) wrote the list without `hypotheses:` above it."""
        bare = yaml.safe_dump([_idea("hyp-001", [], "Standard practice.")])
        reply = f"<hypotheses>\n{bare}</hypotheses>"
        monkeypatch.setattr(ai_service, "resolve_provider", lambda **kwargs: StubProvider(reply))
        messages: list[str] = []
        with closing(open_project_db()) as conn:
            added = engine.resynthesize_hypotheses(conn, None, None, "", messages.append)
        assert len(added) == 1

    def test_with_the_option_off_nothing_is_asked(
        self, funnel_project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from researchforge.config.paths import config_path

        config_path().write_text(json.dumps({"ideas_from_model_knowledge": False}))
        provider = StubProvider("")
        monkeypatch.setattr(ai_service, "resolve_provider", lambda **kwargs: provider)
        messages: list[str] = []
        with closing(open_project_db()) as conn:
            added = engine.resynthesize_hypotheses(conn, None, None, "", messages.append)

        assert added == []
        assert provider.systems == []
        assert any("nothing to re-synthesize from" in m for m in messages)

    def test_with_papers_the_prompt_allows_labelled_ideas_beside_cited_ones(
        self, funnel_project: Path
    ) -> None:
        from researchforge.research.context_export import PaperContext

        bundle = self._bundle()
        paper = PaperContext(
            paper_id="2401.00001",
            title="Character n-grams for authorship",
            authors=["A"],
            published_at=datetime(2024, 1, 1, tzinfo=UTC),
            categories=["cs.CL"],
            relevance_score=0.9,
            abstract="Character n-grams identify authors.",
        )
        bundle = bundle.model_copy(update={"papers": [paper]})  # type: ignore[attr-defined]
        provider = StubProvider(
            _reply(
                _idea("hyp-001", ["2401.00001"], "The paper shows it."),
                _idea("hyp-002", [], "Standard for text classification."),
                landscape=True,
            )
        )
        _, hypotheses_yaml = synthesize(bundle, provider)  # type: ignore[arg-type]

        assert MODEL_KNOWLEDGE_INSTRUCTION in provider.users[0]
        assert "must cite at least one paper_id" not in provider.users[0]
        ideas = yaml.safe_load(hypotheses_yaml)["hypotheses"]
        assert ideas[0]["rationale"] == "The paper shows it."
        assert ideas[1]["rationale"].startswith(MODEL_KNOWLEDGE_LABEL)
