"""Final-pick assistant (roadmap 1.7), replayed on two real competitions.

ARC-AGI-3 (our 33 scored submissions, public and private, from Kaggle's submissions
list): the highest public score scored 25.02 private; the rule must pick 29.18 or more.
Enveda (the decisive rows of our submissions): the finals scored 0.370; with any noise
measure the hedge from another family costs at most 0.003.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from researchforge.kaggle import control, final_picks
from researchforge.kaggle.final_picks import Entry
from researchforge.score_audit import lb_noise

ARC = [
    ("2026-11-02 12:58", "REAP NVFP4 + pruned MTP spec", 5.80, 13.51),
    ("2026-11-01 15:55", "final harvest v5", 28.24, 27.35),
    ("2026-10-31 03:55", "harvest v5", 27.26, 25.93),
    ("2026-10-30 05:06", "harvest v5", 32.51, 25.02),
    ("2026-10-29 17:56", "harvest v5", 21.75, 23.59),
    ("2026-10-28 14:25", "daily harvest v6", 24.37, 26.61),
    ("2026-10-27 06:55", "endgame harvest v6", 25.89, 31.26),
    ("2026-10-20 09:43", "v6 temp0.9 harvest", 27.40, 26.39),
    ("2026-10-08 10:33", "", 24.62, 26.21),
    ("2026-10-07 04:26", "v5 submit ", 31.66, 24.65),
    ("2026-10-06 08:27", "variance harvest", 23.97, 36.30),
    ("2026-10-04 09:26", "variance harvest", 22.91, 29.18),
    ("2026-10-01 17:18", "dfranzen 27.89 base repro", 21.06, 29.18),
    ("2026-09-28 13:23", "harvest h6 (pre-milestone)", 2.68, 6.17),
    ("2026-09-15 12:38", "vanilla variance-harvest h5", 3.28, 2.88),
    ("2026-09-14 13:07", "vanilla variance-harvest h4 (clean generalizing stack)", 2.57, 4.11),
    ("2026-09-12 05:00", "vanilla variance-harvest h3 (2026-09-12)", 2.48, 4.22),
    (
        "2026-09-11 10:35",
        "Phase B hyp-004: strategy-switch (pivot stuck games, no cut)",
        3.52,
        3.89,
    ),
    ("2026-09-10 08:51", "vanilla variance-harvest h2 (2026-09-10)", 3.18, 4.35),
    ("2026-09-09 10:59", "vanilla variance-harvest h1 (2026-09-09)", 3.86, 3.64),
    (
        "2026-09-08 07:41",
        "Phase B hyp-002: plateau early-stop (fixed 60min, cut only level-1 games)",
        2.08,
        4.12,
    ),
    ("2026-09-06 11:47", "Phase B A/B: TOOL_STEPS=8 (more actions)", 3.11, 2.82),
    ("2026-09-05 18:10", "Phase B A/B: TOOL_STEPS=16 (deeper per-action reasoning)", 2.52, 4.43),
    (
        "2026-09-03 13:13",
        "Phase A re-baseline: Flash-Next NVFP4+MTP upstream stack (post re-base)",
        3.62,
        3.51,
    ),
    ("2026-08-27 07:40", "", 1.20, 1.07),
    ("2026-08-26 13:00", "", 1.35, 1.40),
    ("2026-08-25 11:22", "", 1.94, 1.82),
    ("2026-08-18 12:06", "", 1.55, 1.21),
    ("2026-08-14 15:29", "", 0.58, 0.73),
    ("2026-08-10 14:08", "Duck-harness (TAAF) + Qwen3.6-27B-FP8 via vLLM on RTX6000", 1.21, 0.92),
    (
        "2026-08-05 18:55",
        "Qwen3-VL-32B-fp8 (auto-select on RTX6000) + graph-frontier fallback",
        0.08,
        0.00,
    ),
    ("2026-08-03 13:00", "probe", 0.08, 0.00),
    (
        "2026-08-01 07:38",
        "Graph-frontier exploration agent (ResearchForge-validated hyp-002)",
        0.08,
        0.00,
    ),
]

# Enveda: (date, round, public, private, family). R184/R185 were the finals (one
# family); R80 is the least-tuned entry, from another family, within any measured noise.
ENVEDA = [
    ("2026-11-20 02:26", 80, 0.495, 0.367, "R80"),
    ("2026-11-20 02:29", 70, 0.495, 0.364, "R70"),
    ("2026-11-23 04:44", 106, 0.501, 0.367, "R106"),
    ("2026-11-25 06:26", 128, 0.509, 0.358, "R128"),
    ("2026-12-09 17:38", 172, 0.524, 0.364, "R172"),
    ("2026-12-10 12:57", 183, 0.531, 0.364, "R183"),
    ("2026-12-11 05:32", 184, 0.532, 0.370, "R184"),
    ("2026-12-14 09:05", 185, 0.532, 0.370, "R184"),
]


def _arc() -> tuple[list[Entry], float]:
    raw = [{"date": d, "description": t, "publicScore": p} for d, t, p, _ in ARC]
    noise = lb_noise.measure(lb_noise.scored(raw))
    assert noise is not None
    private = {(d, t): q for d, t, _, q in ARC}
    entries = final_picks.entries_from(raw)
    for e in entries:
        e.private = private[(e.date, e.description)]
    return entries, noise.sd


def test_arc_replay_picks_29_18_private_not_the_lucky_public_best() -> None:
    entries, sd = _arc()
    assert sd == pytest.approx(4.27, abs=0.01)  # "v5" submitted five times
    picks = final_picks.suggest(entries, sd)
    assert picks.basis == "leaderboard noise"
    assert picks.first is not None and picks.first.description.startswith("dfranzen")
    assert picks.first.private == pytest.approx(29.18)  # the actual finals scored 25.02
    assert picks.second is not None and picks.second.family != picks.first.family
    # The later "bests", 22.91 through 32.51, are flagged as public-only gains.
    assert [e.public for e in picks.public_only] == [22.91, 23.97, 31.66, 32.51]


def _enveda() -> list[Entry]:
    return [
        Entry(date=d, description=f"RF R{r}: x", public=p, private=q, round=r, family=f)
        for d, r, p, q, f in ENVEDA
    ]


def test_enveda_with_a_small_noise_counts_the_0_524_jump_as_real() -> None:
    """At sd 0.005 the 0.509 -> 0.524 gain (0.015) beats 2 sd: R172 anchors, hedge -0.006."""
    picks = final_picks.suggest(_enveda(), 0.005)
    assert picks.first is not None and picks.first.round == 172
    assert picks.second is not None and picks.second.private == pytest.approx(0.370)


@pytest.mark.parametrize("sd", [0.01, 0.02])  # the roadmap's estimate for Enveda: ~0.02
def test_enveda_replay_with_a_noise_measure_hedges_for_at_most_0_003(sd: float) -> None:
    picks = final_picks.suggest(_enveda(), sd)
    assert picks.first is not None and picks.second is not None
    finals = max(picks.first.private or 0, picks.second.private or 0)
    hedge = min(picks.first.private or 0, picks.second.private or 0)
    assert finals == pytest.approx(0.370) and 0.370 - hedge <= 0.003 + 1e-9
    assert picks.first.family != picks.second.family


def test_without_any_noise_measure_it_says_so_and_takes_the_public_best() -> None:
    picks = final_picks.suggest(_enveda(), None)
    assert picks.basis == "public (noise unknown)"
    assert picks.first is not None and picks.first.round in (184, 185)
    assert any("isn't measured" in n for n in picks.notes)


def test_vault_scores_come_first_and_ties_keep_the_least_tuned() -> None:
    entries = [
        Entry("2026-12-01", "RF R1: a", 0.80, round=1, family="R1", vault=0.830, vault_noise=0.002),
        Entry("2026-12-05", "RF R2: b", 0.85, round=2, family="R1", vault=0.831, vault_noise=0.002),
        Entry("2026-12-07", "RF R3: c", 0.84, round=3, family="R3", vault=0.820, vault_noise=0.002),
    ]
    picks = final_picks.suggest(entries, None)
    assert picks.basis == "vault"
    assert picks.first is not None and picks.first.round == 1  # within noise of R2: earlier
    assert picks.second is not None and picks.second.round == 3


def test_families_follow_the_experiment_log_lineage() -> None:
    lineage = {185: 184, 184: None, 157: 156, 156: None}
    assert final_picks.family_of("RF R185: x", lineage) == "R184"
    assert final_picks.family_of("final harvest v5") == "v5"
    assert final_picks.family_of("dfranzen 27.89 base repro") == "dfranzen base repro"


def test_the_reminder_goes_once_48_hours_before_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import UTC, datetime, timedelta

    sent: list[str] = []
    monkeypatch.setattr(control, "notify", lambda d, kind, text, **k: sent.append(text) or True)
    d = tmp_path / ".overnight_comp"
    d.mkdir()
    deadline = (datetime.now(UTC) + timedelta(hours=30)).isoformat()
    (d / "competition_metadata.json").write_text(json.dumps({"deadline": deadline}))
    (d / "submissions.json").write_text(
        json.dumps(
            {
                "submissions": [
                    {"description": "RF R4: a", "publicScore": "0.8", "date": "2026-12-20"}
                ]
            }
        )
    )
    assert final_picks.remind(d) == "final-pick reminder sent"
    assert len(sent) == 1 and "Suggested finals" in sent[0] and "R4" in sent[0]
    assert final_picks.remind(d) == "" and len(sent) == 1


def test_without_a_private_split_the_public_best_is_final(tmp_path: Path) -> None:
    d = tmp_path / ".overnight_comp"
    d.mkdir()
    (d / "competition_metadata.json").write_text(json.dumps({"metric_direction": "minimize"}))
    (d / "public_share.json").write_text(
        json.dumps({"status": "stated", "quote": "There is no public/private leaderboard split."})
    )
    (d / "submissions.json").write_text(
        json.dumps(
            {
                "submissions": [
                    {"description": "RF R21: a", "publicScore": "123874", "date": "2026-12-23"},
                    {"description": "RF R22: b", "publicScore": "123872", "date": "2026-12-24"},
                ]
            }
        )
    )
    picks = final_picks.for_project(d)
    assert picks.first is not None and picks.first.round == 22  # lower is better here
    assert "no private split" in picks.basis
    assert not any("isn't measured" in n for n in picks.notes)
