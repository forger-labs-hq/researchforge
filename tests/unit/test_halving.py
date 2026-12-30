"""Successive halving on the screen (roadmap 3.1-B), and why it is off by default."""

from __future__ import annotations

import json
from pathlib import Path

from researchforge.domain.contract import MetricDirection
from researchforge.execution import noise
from researchforge.execution.halving import Screened, halving_keep

FUNNEL = Path(__file__).parent.parent / "fixtures" / "spooky_funnel_replay.json"


def test_keeps_the_top_third_and_every_unscreened() -> None:
    s = [Screened(f"e{i}", v) for i, v in enumerate([0.50, 0.52, 0.49, 0.55, 0.51, 0.53])]
    s.append(Screened("na", None))
    goes_on, dropped = halving_keep(s, MetricDirection.MINIMIZE, 1 / 3)
    assert goes_on == ["e2", "e0", "na"]
    assert set(dropped) == {"e1", "e3", "e4", "e5"}
    assert "ranked 3 of 6" in dropped["e4"]
    up, _ = halving_keep(s[:3], MetricDirection.MAXIMIZE, 1 / 3)
    assert up == ["e1"]


def test_a_screen_within_paired_noise_of_the_last_kept_goes_on(tmp_path: Path) -> None:
    def run(name: str, rows: list[float]) -> str:
        d = tmp_path / name
        d.mkdir()
        (d / noise.ROW_SCORES_FILE).write_text(json.dumps({"scores": rows}))
        return str(d / "results.json")

    rows = [0.1 * (i % 7) for i in range(500)]
    noisy = [r + (0.3 if i % 2 else -0.3) + 0.001 for i, r in enumerate(rows)]
    s = [
        Screened("best", 0.29, run("best", rows)),
        Screened("tie", 0.291, run("tie", noisy)),
        Screened("bad", 0.40, run("bad", [r + 0.11 for r in rows])),
    ]
    goes_on, dropped = halving_keep(s, MetricDirection.MINIMIZE, 1 / 3)
    assert goes_on == ["best", "tie"]
    assert "more than two paired standard errors" in dropped["bad"]


def test_spooky_evidence_why_it_is_off() -> None:
    """Keeping the top third of each Spooky run's screens loses the run's best full
    result in 2 of the 3 runs that screened several variants."""
    data = json.loads(FUNNEL.read_text())
    lost: list[tuple[str, str, str]] = []
    multi = 0
    for name, seed in data["seeds"].items():
        runs: dict[str, list[dict[str, object]]] = {}
        for e in seed["experiments"]:
            runs.setdefault(e["run"], []).append(e)
        for run_id, exps in runs.items():
            screened = [e for e in exps if e["screen"] is not None and e["full"] is not None]
            if len(screened) < 3:
                continue
            multi += 1
            goes_on, _ = halving_keep(
                [Screened(str(e["experiment"]), float(e["screen"])) for e in screened],  # type: ignore[arg-type]
                MetricDirection.MINIMIZE,
                1 / 3,
            )
            best = min(screened, key=lambda e: float(e["full"]))  # type: ignore[arg-type]
            if best["experiment"] not in goes_on:
                lost.append((name, run_id, str(best["experiment"])))
    assert multi == 3
    assert lost == [("seed1", "run-014", "exp-023"), ("seed3", "run-023", "exp-029")]
