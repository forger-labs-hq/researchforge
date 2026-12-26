"""The copy budget (roadmap 2.3): re-running public notebooks is rationed and earned.

The acceptance replay ran on Enveda's real 188 rounds (read-only, noise 0.02 from the
post-mortem; see the PR): the early adoptions to ~0.48 are allowed, 35 of the late
0.50 → 0.532 re-runs are refused as "inside the noise" and go to learn-from, the rest
by the climb rule or for claiming nothing, and the 20% budget refuses what's left.
"""

from __future__ import annotations

from researchforge.kaggle.copy_budget import State, decide, is_rerun, replay


def test_ahead_by_less_than_the_noise_goes_to_learn_from() -> None:
    v = decide(State(30, 2, 0.509, None), 0.512, 0.02, minimize=False)
    assert not v.allowed and v.learn_from and "inside the noise (0.02)" in v.reason
    v = decide(State(30, 2, 0.495, None), 0.515, 0.02, minimize=False)  # exactly the noise
    assert not v.allowed and v.learn_from
    assert decide(State(30, 2, 0.21, None), 0.48, 0.02, minimize=False).allowed


def test_the_budget_and_the_climb_rule() -> None:
    assert decide(State(0, 0, None, None), None, None, minimize=False).allowed  # the first
    v = decide(State(9, 2, 0.30, None), 0.50, 0.02, minimize=False)
    assert not v.allowed and "copy budget is used: 2 of 9 rounds" in v.reason
    v = decide(State(30, 2, 0.48, 29), 0.55, 0.02, minimize=False)
    assert not v.allowed and "climb on it" in v.reason and not v.learn_from


def test_lower_is_better_and_unmeasured_noise() -> None:
    assert decide(State(20, 1, 123872, None), 123500, 50, minimize=True).allowed
    assert not decide(State(20, 1, 123872, None), 123850, 50, minimize=True).allowed
    v = decide(State(20, 1, 0.80, None), 0.81, None, minimize=False)
    assert v.allowed and "noise isn't measured" in v.reason
    assert decide(State(20, 1, 0.80, None), None, None, minimize=False).learn_from


def test_only_rounds_that_re_ran_a_notebook_count_as_copies() -> None:
    backfilled = {"kind": "public_rerun", "by": "backfill"}
    assert is_rerun(backfilled, "Adopt public 0.488 pipeline (heliosli)")
    assert is_rerun(backfilled, "Public 0.531 Rank-1 Swap (ozertuu)")
    assert not is_rerun(backfilled, "Neural scorer fused into library ranks 2-25")
    assert is_rerun({"kind": "public_rerun", "by": "creation"}, "anything")


def test_replay_refuses_late_copies_and_lets_early_jumps_through() -> None:
    seq = [
        {"round": 1, "parent": None, "kind": "own_change", "claim": None, "lb": 0.21},
        {"round": 2, "parent": None, "kind": "public_rerun", "claim": 0.48, "lb": 0.48},
        {"round": 3, "parent": 2, "kind": "own_change", "claim": None, "lb": 0.49},
        {"round": 4, "parent": 3, "kind": "own_change", "claim": None, "lb": None},
        {"round": 5, "parent": 4, "kind": "own_change", "claim": None, "lb": None},
        {"round": 6, "parent": None, "kind": "public_rerun", "claim": 0.50, "lb": 0.50},
        {"round": 7, "parent": None, "kind": "public_rerun", "claim": 0.531, "lb": 0.531},
    ]
    res = {r["round"]: r for r in replay(seq, 0.02, minimize=False)}
    assert res[2]["allowed"]  # 0.21 -> 0.48: well beyond the noise
    assert not res[6]["allowed"] and res[6]["learn_from"]  # 0.49 -> 0.50: inside it
    assert not res[7]["allowed"] and "copy budget is used: 1 of 5" in res[7]["reason"]
    # Four more rounds of our own, and the budget has room for 0.531 again.
    more = [{"round": n, "parent": n - 1, "kind": "own_change", "claim": None, "lb": None}
            for n in range(8, 12)]  # fmt: skip
    res = {r["round"]: r for r in replay([*seq[:5], *more, seq[6]], 0.02, minimize=False)}
    assert res[7]["allowed"] and "beyond the noise" in res[7]["reason"]
