"""Shake-up meter (roadmap 1.6): the public board's top 10 against a public score's noise."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from researchforge.kaggle import shakeup

# S6E12's public top 10 on 25 Dec 2026 (Kaggle's board): within 0.0007.
S6E12_TOP = [0.84613, 0.84610, 0.84573, 0.84570, 0.84566, 0.84560, 0.84556, 0.84550,
             0.84548, 0.84543]  # fmt: skip
# The S6E12 vault acceptance kernel: noise 0.001529 on 105,388 held-back rows.
VAULT = {"status": "measured", "vault": 0.8333, "noise": 0.001529, "n": 105388,
         "test_rows": 299867}  # fmt: skip


def _project(
    tmp_path: Path,
    top: list[float],
    *,
    vault: dict[str, Any] | None = None,
    share: str | None = None,
    submissions: list[dict[str, Any]] | None = None,
) -> Path:
    d = tmp_path / ".overnight_comp"
    d.mkdir(parents=True)
    rows = [[f"team{i}", s] for i, s in enumerate(top)]
    (d / shakeup.BOARD_FILE).write_text(
        json.dumps({"fetched_at": "2026-12-25T18:00", "rows": rows})
    )
    if vault:
        (d / "round_outputs.json").write_text(json.dumps({"5": {"vault": vault}}))
    if share is not None:
        (d / "public_share.json").write_text(
            json.dumps(
                {"slug": "comp", "status": "stated", "quote": share, "read_at": "2026-12-25T18:00"}
            )
        )
    if submissions:
        (d / "submissions.json").write_text(json.dumps({"submissions": submissions}))
    return d


def test_a_competition_without_a_private_split_has_no_shake_up(tmp_path: Path) -> None:
    d = _project(tmp_path, [123872, 123874], share="There is no public/private leaderboard split.")
    m = shakeup.meter(d)
    assert (
        m is not None
        and m["level"] == "none"
        and m["verdict"].startswith("none, ")
        and "no private split" in m["verdict"]
    )


def test_without_any_noise_measure_it_shows_the_spreads_only(tmp_path: Path) -> None:
    m = shakeup.meter(_project(tmp_path, S6E12_TOP))
    assert m is not None and m["level"] == "unknown"
    assert "top 10 within 0.0007" in m["verdict"] and "isn't measurable yet" in m["verdict"]


def test_a_vault_floor_inside_which_the_top_10_sit_means_movement(tmp_path: Path) -> None:
    m = shakeup.meter(_project(tmp_path, S6E12_TOP, vault=VAULT))
    assert m is not None and m["level"] == "movement"
    n = m["noise"]
    assert n["kind"] == "floor"  # the public share isn't stated: the least it can be
    assert n["value"] == pytest.approx(0.001529 * (105388 / 299867) ** 0.5, rel=1e-6)
    assert "expect movement" in m["verdict"] and "≥" in m["verdict"]


def test_a_floor_never_claims_the_order_will_hold(tmp_path: Path) -> None:
    wide = [0.90 - 0.01 * i for i in range(10)]  # spread 0.09, far beyond the floor
    m = shakeup.meter(_project(tmp_path, wide, vault=VAULT))
    assert m is not None and m["level"] == "unknown" and "can't tell" in m["verdict"]


def test_with_the_share_stated_the_vault_gives_an_estimate(tmp_path: Path) -> None:
    share = "The public leaderboard is calculated with approximately 20% of the test data."
    m = shakeup.meter(_project(tmp_path, S6E12_TOP, vault=VAULT, share=share))
    assert m is not None and m["noise"]["kind"] == "estimate"
    assert m["noise"]["value"] == pytest.approx(0.001529 * (105388 / (299867 * 0.2)) ** 0.5)
    assert m["level"] == "movement"
    wide = [0.90 - 0.005 * i for i in range(10)]
    m2 = shakeup.meter(_project(tmp_path / "w", wide, vault=VAULT, share=share))
    assert m2 is not None and m2["level"] == "stable" and "should hold" in m2["verdict"]


def test_the_same_round_submitted_twice_measures_the_noise_first(tmp_path: Path) -> None:
    subs = [
        {"description": "RF R21: a", "publicScore": "0.840", "date": "2026-12-20"},
        {"description": "RF R21: a", "publicScore": "0.846", "date": "2026-12-21"},
        {"description": "RF R22: b", "publicScore": "0.842", "date": "2026-12-22"},
        {"description": "RF R22: b", "publicScore": "0.844", "date": "2026-12-23"},
    ]
    m = shakeup.meter(_project(tmp_path, S6E12_TOP, vault=VAULT, submissions=subs))
    assert m is not None and m["noise"]["kind"] == "estimate"
    assert "submitted more than once" in m["noise"]["source"]


def test_no_saved_board_means_no_meter(tmp_path: Path) -> None:
    d = tmp_path / ".overnight_comp"
    d.mkdir()
    assert shakeup.meter(d) is None
