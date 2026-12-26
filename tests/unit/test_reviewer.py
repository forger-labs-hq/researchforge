"""The reviewer (roadmap 4.1): a gain survives only if it can't be explained away.

Replayed read-only on real records (see the PR): Enveda's own line R62–R87 (0.92 →
0.936 locally, 0.20 public) is rejected as a leak; S6E12's 0.8366 → 0.8379 (R8) is
kept. ARC's numbers below are our real submissions (noise sd 4.27 from five "v5" repeats
around 27): its big jumps stay, its late public gains go.
"""

from __future__ import annotations

import pytest

from researchforge.kaggle.reviewer import Gain, review

ARC = {"basis": "public", "noise": 4.27, "noise_level": 27.0, "noise_source": "v5 x5"}


@pytest.mark.parametrize(("before", "after"), [(0.08, 1.0), (1.0, 3.28), (2.68, 21.06)])
def test_arcs_big_jumps_are_kept(before: float, after: float) -> None:
    r = review(Gain(1, before, after, True, **ARC))  # type: ignore[arg-type]
    assert r.kept and r.explanation == "no alternative explanation found"


@pytest.mark.parametrize(("before", "after"), [(21.06, 22.91), (22.91, 32.51), (27.26, 32.51)])
def test_arcs_late_public_gains_are_noise(before: float, after: float) -> None:
    r = review(Gain(1, before, after, True, **ARC))  # type: ignore[arg-type]
    assert not r.kept and r.explanation == "noise" and "scaled from 4.27 at 27" in r.check


def test_a_local_gain_the_leaderboard_doesnt_show_is_a_leak() -> None:
    unreliable = "R87 scored 0.9364 locally and 0.2000 on the public leaderboard"
    g = Gain(87, 0.9338, 0.9364, True, local_unreliable=unreliable)
    g.elsewhere["public"] = (0.20, 0.20, 0.004)
    r = review(g)
    assert not r.kept and r.explanation == "leak" and "on the public score +0" in r.check
    # Unmeasured public noise can't confirm, and no public score at all rules nothing out.
    g.elsewhere["public"] = (0.207, 0.208, None)
    assert review(g).explanation == "leak not ruled out"
    g.elsewhere.clear()
    assert review(g).explanation == "leak not ruled out"
    # Confirmed beyond the noise on the vault: kept.
    g.elsewhere["vault"] = (0.30, 0.34, 0.005)
    assert review(g).kept


def test_tampered_grader_and_lucky_seed() -> None:
    assert review(Gain(3, 0.80, 0.85, True, tampered="read the vault rows")).explanation == (
        "tampered grader"
    )
    r = review(Gain(4, 0.80, 0.802, True, repeats=[0.799, 0.803, 0.801]))
    assert not r.kept and r.explanation == "lucky seed"


def test_missing_evidence_is_said_but_doesnt_reject() -> None:
    r = review(Gain(8, 0.8366, 0.8379, True))  # S6E12 R8, called real on 21 Dec
    assert r.kept and r.unchecked == ["noise on the local score isn't measured"]


def test_lower_is_better() -> None:
    assert review(Gain(5, 33.6, 33.5, False, noise=0.01)).kept
    assert not review(Gain(5, 33.6, 33.59, False, noise=0.01)).kept
