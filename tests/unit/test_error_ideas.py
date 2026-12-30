"""Ideas from the vault's error groups (roadmap 3.2). Made-up data only."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

from researchforge.kaggle import error_ideas, vault_harness

AUTHORS = ["EAP", "HPL", "MWS"]


def _vault(n: int = 600) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """A Spooky-shaped vault: the model is sure and right, except on genre 'gothic' and
    on long texts, where it is unsure."""
    rng = random.Random(3)
    ids = [f"id{i:04d}" for i in range(n)]
    genre = [rng.choice(["essay", "gothic", "letter"]) for _ in ids]
    text = ["word " * rng.randint(3, 80) for _ in ids]
    truth = [rng.choice(AUTHORS) for _ in ids]
    features = pd.DataFrame({"id": ids, "genre": genre, "text": text})
    solution = pd.DataFrame({"id": ids})
    preds = pd.DataFrame({"id": ids})
    for a in AUTHORS:
        solution[a] = [1.0 if t == a else 0.0 for t in truth]
    probs = []
    for g, t, tr in zip(genre, text, truth, strict=True):
        sure = 0.4 if g == "gothic" else (0.6 if len(t) > 300 else 0.9)
        probs.append({a: sure if a == tr else (1 - sure) / 2 for a in AUTHORS})
    for a in AUTHORS:
        preds[a] = [p[a] for p in probs]
    return features, solution, preds


def test_groups_are_found_in_the_kernel_and_only_a_table_comes_back() -> None:
    features, solution, preds = _vault()
    state = {"id_col": "id", "features": features, "targets": AUTHORS, "label_col": "author"}
    metric = vault_harness._m_log_loss
    overall = float(metric(solution, preds, "id"))
    groups = vault_harness.error_groups(metric, solution, preds, state, overall)
    top = groups[0]
    assert (top["column"], top["kind"], top["group"]) == ("genre", "value", "gothic")
    assert top["score"] > overall and top["impact"] > 0
    assert any(g["kind"] == "length quartile" and g["column"] == "text" for g in groups)
    # What leaves the notebook: labels, sizes and scores. No ids or rows.
    blob = json.dumps(groups)
    assert "id0" not in blob and "word word" not in blob
    assert set(top) == {"column", "kind", "group", "n", "share", "score", "impact"}


def _project(tmp_path: Path, groups: list[dict[str, object]], noise: float = 0.002) -> Path:
    art = tmp_path / ".overnight_spooky"
    art.mkdir()
    (art / "competition_metadata.json").write_text(
        json.dumps({"metric_direction": "minimize", "metric_name": "log_loss"})
    )
    vault = {"status": "measured", "vault": 0.41, "noise": noise, "groups": groups}
    (art / "round_outputs.json").write_text(json.dumps({"7": {"vault": vault}}))
    return art


GOTHIC = {
    "column": "genre",
    "kind": "value",
    "group": "gothic",
    "n": 190,
    "share": 0.31,
    "score": 0.52,
    "impact": 0.034,
}
BETTER = {**GOTHIC, "group": "letter", "score": 0.30, "impact": -0.03}


def test_the_worst_group_becomes_one_idea_with_its_numbers(tmp_path: Path) -> None:
    art = _project(tmp_path, [BETTER, GOTHIC])
    assert "R7: Target the weakest group" in error_ideas.apply(art)
    pool = json.loads((art / "pending_hypotheses.json").read_text())
    assert len(pool) == 1
    idea = pool[0]
    assert idea["source"] == "error_analysis"
    assert "`genre` = gothic" in idea["idea"]
    assert "190 rows, 31% of the vault" in idea["rationale"] and "0.52" in idea["rationale"]
    assert error_ideas.apply(art) == ""  # once per round


def test_no_idea_when_no_group_is_worse_beyond_noise(tmp_path: Path) -> None:
    art = _project(tmp_path, [BETTER, {**GOTHIC, "score": 0.412}], noise=0.002)
    assert error_ideas.apply(art) == ""
    assert not (art / "pending_hypotheses.json").exists()
