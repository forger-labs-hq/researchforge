"""5.3a close report: reproduces the Enveda hand post-mortem from its two files."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from researchforge.kaggle import close_report, control

# Enveda's scored submissions and their experiment-log rows (round, parent, credit,
# description, local), as recorded; a representative slice of the 47.
ENVEDA_ROUNDS = [
    (
        62,
        61,
        "R61; REINFORCE (Williams 1992); PG-Rank (Singh & Joachims 2019)",
        "RL scaled: 6000 episodes, +3 features, MLP policy (on R61)",
        0.928,
    ),
    (
        69,
        62,
        "R62; heliosli/casmi26-0-495-public-demo",
        "RL reranker post-step on public 0.495 top-25 (rank-1 kept)",
        None,
    ),
    (
        71,
        62,
        "R62; mathleteutd/casmi26-0-495-base-test-set-network; molecular networking",
        "Test-set molecular-network rerank on R62 (rank 1 kept)",
        0.9283,
    ),
    (
        75,
        71,
        "R71; external-library overlay from gloriachen0816/casmi26-0510-trainret",
        "MassBank external-library rank-1 overlay (on R71)",
        0.9305,
    ),
    (
        81,
        75,
        "R75 (justforgags/rf-enveda-casmi26-molec-6634893d + MassBank overlay)",
        "Evidence-gated MassBank overlay: margin over own match (on R75)",
        0.9309,
    ),
    (
        82,
        81,
        "R81 overlay + taeyangg4/casmi26-extlib-gnps-full",
        "Rank-1 overlay with MassBank + GNPS-full extlib (on R81)",
        0.9324,
    ),
    (
        85,
        82,
        "justforgags/rf-enveda-casmi26-molec-b56d628d",
        "RRF fusion of MassBank/GNPS hits into ranks 2-25 (on R82)",
        0.9338,
    ),
    (
        87,
        85,
        "justforgags/rf-enveda-casmi26-molec-b56d628d",
        "Fragment-explanation rank in external-hit fusion (on R85)",
        0.9364,
    ),
    (
        161,
        None,
        "jacobcascone/casmi26-auto-casmi26v50512vtmargin125npf",
        "Public v5 0.515-claim: ozertuu 0.515 + VT c1 1.25 + NPF, wrapper v2",
        None,
    ),
    (
        166,
        None,
        "justforgags/rf-enveda-casmi26-molec-6e52acc7",
        "Fix R161: rerun ozertuu 0.515+VT1.25+NPF fresh version, wrapper v2",
        None,
    ),
    (
        172,
        None,
        "omerfarukmerey/casmi26-lb-0-524-rerank-only-where-it-helps",
        "Public 0.524 rerank only where it helps (omerfarukmerey), wrapper v2",
        None,
    ),
    (
        184,
        None,
        "cosmorin/casmi26-0532-repro-iter17-keep1",
        "Public 0.532 iter17 KEEP1 fusion on 0.531 stack (cosmorin), v2",
        None,
    ),
    (
        185,
        184,
        "dankuomu/casmi26-iter17mh4mass",
        "0.532 stack + [M+H]+ PubChem return + MASS-TOP8 (dankuomu)",
        None,
    ),
    (123, None, "ozertuu/0-512-casmi26-dual", "broken adoption", None),
]
ENVEDA_SUBMISSIONS = [  # round, date (UTC), public, private
    (87, "2026-11-19 09:56:31", "0.200", "0.201"),
    (85, "2026-11-19 09:56:44", "0.200", "0.201"),
    (82, "2026-11-19 09:56:58", "0.208", "0.207"),
    (81, "2026-11-19 09:57:16", "0.208", "0.208"),
    (75, "2026-11-20 02:27:35", "0.208", "0.208"),
    (71, "2026-11-20 02:29:35", "0.208", "0.205"),
    (69, "2026-11-21 02:31:00", "0.207", "0.205"),
    (62, "2026-11-21 02:32:42", "0.207", "0.205"),
    (123, "2026-11-24 12:50:00", "0.000", "0.000"),
    (161, "2026-12-02 11:54:00", "0.508", "0.354"),
    (166, "2026-12-02 11:53:00", "0.508", "0.354"),
    (172, "2026-12-09 17:38:00", "0.524", "0.364"),
    (184, "2026-12-11 05:32:47", "0.532", "0.370"),
    (185, "2026-12-14 09:05:36", "0.532", "0.370"),
]


def _enveda(tmp_path: Path, *, ended: bool = True) -> Path:
    d = tmp_path / ".overnight_enveda-CASMI26-molecule-id-mass-spectra"
    d.mkdir()
    with closing(sqlite3.connect(d / "experiment_log.db")) as conn:
        conn.execute(
            "CREATE TABLE experiments (round_num INTEGER PRIMARY KEY, parent_round_num INTEGER, "
            "source_credit TEXT, patch_description TEXT, full_passed INTEGER, full_metric REAL)"
        )
        conn.executemany(
            "INSERT INTO experiments VALUES (?, ?, ?, ?, ?, ?)",
            [
                (r, p, c, desc, 1 if loc is not None else 0, loc)
                for r, p, c, desc, loc in ENVEDA_ROUNDS
            ],
        )
        conn.commit()
    subs = [
        {"date": date, "description": f"RF R{r}: x", "publicscore": pub, "privatescore": prv}
        for r, date, pub, prv in ENVEDA_SUBMISSIONS
    ]
    (d / "submissions.json").write_text(json.dumps({"submissions": subs}), encoding="utf-8")
    deadline = "2026-12-14T23:59:00Z" if ended else "2099-01-01T00:00:00Z"
    (d / "competition_metadata.json").write_text(json.dumps({"deadline": deadline}))
    return d


class TestWhoseWork:
    """Enveda's eight own-method rounds (R62-R87), as the hand post-mortem lists them."""

    @pytest.mark.parametrize("num", [62, 69, 71, 75, 81, 82, 85, 87])
    def test_an_rf_change_on_an_earlier_round_is_own_work(self, tmp_path: Path, num: int) -> None:
        known = close_report.rounds(_enveda(tmp_path))
        assert close_report.kind_of(num, known) == "own"

    @pytest.mark.parametrize("num", [161, 166, 172, 184, 185])
    def test_a_rerun_of_someone_elses_notebook_is_public_work(
        self, tmp_path: Path, num: int
    ) -> None:
        # 185 has a parent (R184) and 166 is RF's own notebook "Fix R161: rerun …".
        known = close_report.rounds(_enveda(tmp_path))
        assert close_report.kind_of(num, known) == "public"


class TestEnvedaReport:
    def test_it_reproduces_the_post_mortem(self, tmp_path: Path) -> None:
        rep = close_report.build(_enveda(tmp_path))
        assert rep is not None
        # Q1: both finals 0.532 -> 0.370, the best private of all.
        assert [f["private"] for f in rep.finals] == [0.37, 0.37]
        assert rep.best_private["private"] == 0.37
        # Q4: the final score is public work; RF's own best private 0.208.
        assert rep.finals_public_work is True
        assert rep.own_best_private == pytest.approx(0.208)
        # Q5: the own line is flat across both boards, about 0.93 locally.
        assert [r["round"] for r in rep.own_rows] == [62, 69, 71, 75, 81, 82, 85, 87]
        own = rep.families["own"]
        assert (own["public_mean"], own["private_mean"]) == (0.206, 0.205)
        # The gate point is the first own submission Kaggle received: R87, never R61.
        assert rep.first_own["round"] == 87 and rep.first_own["local"] == 0.9364
        assert all("R61" not in h for h in rep.headline)

    def test_the_headline_says_what_the_hand_post_mortem_says(self, tmp_path: Path) -> None:
        rep = close_report.build(_enveda(tmp_path))
        assert rep is not None
        assert rep.headline[0].startswith("The final score (0.370 private) was a re-run of public")
        assert "never beat 0.208" in rep.headline[0]
        assert any("misleading local score hid a weak method" in h for h in rep.headline)

    def test_too_few_for_a_top_group_claim(self, tmp_path: Path) -> None:
        rep = close_report.build(_enveda(tmp_path))
        assert rep is not None and rep.top_n < close_report.MIN_TOP
        assert not any("crowded top" in h for h in rep.headline)

    def test_the_files_and_lessons(self, tmp_path: Path) -> None:
        d = _enveda(tmp_path)
        rep = close_report.build(d)
        assert rep is not None
        close_report.write(d, rep)
        md = (d / close_report.REPORT_MD).read_text(encoding="utf-8")
        assert "| R87 | 0.200 | 0.201 | 0.9364 |" in md
        lessons = (d / close_report.LESSONS_FILE).read_text(encoding="utf-8")
        assert lessons.count("\nstatus: proposed") == lessons.count("id: L-NEW-") == 2
        assert "R87 2026-11-19 09:56 UTC" in lessons


class TestWhenItRuns:
    @pytest.fixture
    def alerts(self, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        sent: list[str] = []
        monkeypatch.setattr(control, "notify", lambda d, kind, text, **k: sent.append(text) or True)
        return sent

    def test_once_the_competition_has_ended(self, tmp_path: Path, alerts: list[str]) -> None:
        d = _enveda(tmp_path)
        assert "close report written (14 private scores)" in close_report.apply(d)
        assert (d / close_report.REPORT_MD).is_file()
        assert len(alerts) == 1 and "private scores are out" in alerts[0]
        assert close_report.apply(d) == ""  # nothing new: not rewritten, no second alert
        assert len(alerts) == 1

    def test_not_while_it_is_open(self, tmp_path: Path, alerts: list[str]) -> None:
        d = _enveda(tmp_path, ended=False)
        assert close_report.apply(d) == ""
        assert not (d / close_report.REPORT_MD).exists()

    def test_rewritten_quietly_when_more_private_scores_arrive(
        self, tmp_path: Path, alerts: list[str]
    ) -> None:
        d = _enveda(tmp_path)
        close_report.apply(d)
        snap = json.loads((d / "submissions.json").read_text())
        snap["submissions"].append(
            {
                "date": "2026-12-14 10:00",
                "description": "RF R185 again",
                "publicscore": "0.531",
                "privatescore": "0.369",
            }
        )
        (d / "submissions.json").write_text(json.dumps(snap))
        assert "15 private scores" in close_report.apply(d)
        assert len(alerts) == 1

    def test_no_private_scores_no_report(self, tmp_path: Path, alerts: list[str]) -> None:
        d = tmp_path / ".overnight_x"
        d.mkdir()
        (d / "submissions.json").write_text(
            json.dumps(
                {
                    "submissions": [
                        {
                            "date": "2026-12-01",
                            "description": "RF R1",
                            "publicscore": "0.5",
                            "privatescore": "",
                        }
                    ]
                }
            )
        )
        (d / "competition_metadata.json").write_text(
            json.dumps({"deadline": "2026-12-02T00:00:00Z"})
        )
        assert close_report.apply(d) == ""
