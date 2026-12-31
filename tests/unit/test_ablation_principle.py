"""The ablation's one-line finding says only what was measured (1 Jan 2027)."""

from __future__ import annotations

from researchforge.experiments.ablation import _principle


def test_without_noise_nothing_is_claimed() -> None:
    rows = [
        {"part": "a", "contribution": 0.0157, "margin": None, "verdict": "unknown"},
        {"part": "b", "contribution": -0.0001, "margin": None, "verdict": "unknown"},
    ]
    said = _principle("exp-019", rows)
    assert said.startswith("No part of exp-019 could be judged: the noise wasn't measured")
    assert "baseline run --n-runs 3" in said


def test_with_noise_the_carrying_parts_are_named() -> None:
    rows = [
        {"part": "a", "margin": 0.004, "verdict": "carries the score"},
        {"part": "b", "margin": 0.004, "verdict": "within noise"},
    ]
    assert _principle("exp-1", rows) == "In exp-1, the score comes from a; b can go without loss"
    rows[0]["verdict"] = "within noise"
    assert _principle("exp-1", rows) == "No single part of exp-1 carries its score beyond the noise"
