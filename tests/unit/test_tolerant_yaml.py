"""Model-written YAML: the strict parse first, one repair for unquoted colons."""

from __future__ import annotations

import pytest
import yaml

from researchforge.ai import tolerant_yaml


def test_valid_yaml_is_parsed_exactly_as_before() -> None:
    text = 'a: 1\nb: "x: y"\nc:\n  - d: e\n'
    assert tolerant_yaml.load(text) == yaml.safe_load(text)


def test_an_unquoted_colon_in_a_value_is_repaired() -> None:
    text = "items:\n  - id: 1\n    note: Label here: the real text # not a comment\n    n: 3\n"
    got = tolerant_yaml.load(text)
    assert got == {
        "items": [{"id": 1, "note": "Label here: the real text # not a comment", "n": 3}]
    }


def test_quotes_and_backslashes_in_a_repaired_value_survive() -> None:
    got = tolerant_yaml.load('k: say "hi": now \\o/\n')
    assert got == {"k": 'say "hi": now \\o/'}


def test_what_it_cannot_repair_fails_with_the_original_error() -> None:
    with pytest.raises(yaml.YAMLError):
        tolerant_yaml.load("a: [1, 2\nb: c\n")


def test_unquoted_arxiv_ids_stay_exact_text() -> None:
    """qwen3:8b left arXiv ids unquoted: floats to YAML, and 2401.00010 would lose a zero."""
    text = (
        "paper_id: 2401.00010\n"
        "supporting_paper_ids: [1907.02046, 2401.00010v2]\n"
        "paper_ids:\n  - 2312.10000\n"
        "score: 1907.02046\n"
    )
    got = tolerant_yaml.load(text)
    assert got["paper_id"] == "2401.00010"
    assert got["supporting_paper_ids"] == ["1907.02046", "2401.00010v2"]
    assert got["paper_ids"] == ["2312.10000"]
    assert got["score"] == 1907.02046  # any other field keeps YAML's own types


def test_a_hypotheses_file_with_unquoted_ids_imports(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The import path benchmarks hit: load_artifact, then the schema check."""
    from researchforge.research.context_export import HypothesesArtifact
    from researchforge.utils.artifact_io import load_artifact

    path = tmp_path / "hypotheses.yaml"
    path.write_text(
        "hypotheses:\n"
        "  - hypothesis_id: hyp-001\n"
        "    title: Quantize the classifier\n"
        "    claim: Int8 weights keep F1 and cut latency.\n"
        "    rationale: Smaller weights are faster to multiply.\n"
        "    supporting_paper_ids:\n"
        "      - 1907.02046\n"
        "      - 2401.00010\n"
        "    feasibility: high\n"
        "    estimated_effort: low\n"
        "    novelty_confidence: low\n"
        "    proposed_experiment: Quantize and compare F1 and latency.\n"
    )
    artifact = HypothesesArtifact.model_validate(load_artifact(path))
    assert artifact.hypotheses[0].supporting_paper_ids == ["1907.02046", "2401.00010"]
