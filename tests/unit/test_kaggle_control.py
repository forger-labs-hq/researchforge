"""Human control of a running overnight loop: pause/resume, questions, compute, settings."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

import pytest
from typer.testing import CliRunner

from researchforge.cli import app
from researchforge.kaggle import control
from researchforge.kaggle.compute_policy import ComputePolicy, DataRule
from researchforge.kaggle.human_questions import Question, UserAnswers, ask_mid_loop_questions

SLUG = "demo-comp"


@pytest.fixture
def overnight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    d = tmp_path / f".overnight_{SLUG}"
    d.mkdir()
    (d / "overnight_setup.json").write_text(
        json.dumps(
            {
                "competition_slug": SLUG,
                "data_dir": str(tmp_path / "data"),
                "artifacts_dir": str(d),
                "selected_gpu": "kaggle_gpu",
                "baseline_result": None,
                "user_answers": {"answers": {"external_data": "no"}, "asked_at": ""},
            }
        )
    )
    monkeypatch.setenv("RESEARCHFORGE_OVERNIGHT_DIR", str(d))
    monkeypatch.delenv("NTFY_TOPIC", raising=False)
    return d


def _run(*args: str) -> tuple[int, str]:
    result = CliRunner().invoke(app, ["kaggle", *args])
    return result.exit_code, result.output


# ── pause / resume ──────────────────────────────────────────────────────────


def test_pause_stops_prepare_round_and_execute_round(overnight: Path) -> None:
    code, out = _run("pause", SLUG, "--reason", "checking a leak")
    assert code == 0 and "Paused" in out
    assert control.LoopControl.load(overnight).paused

    code, out = _run("prepare-round", SLUG)
    assert code == 0
    payload = json.loads(out)
    assert payload["paused"] is True
    assert payload["pause_reason"] == "checking a leak"
    assert not (overnight / "pending_round_context.json").exists()

    (overnight / "proposal.json").write_text(json.dumps({"title": "x", "code_changes": ""}))
    code, _ = _run("execute-round", SLUG)
    assert code == 1
    assert (overnight / "proposal.json").exists()  # nothing consumed
    assert not (overnight / "execute_round.lock").exists()

    code, out = _run("resume", SLUG)
    assert code == 0 and "Resumed" in out
    assert not control.LoopControl.load(overnight).paused


def test_run_parallel_refuses_while_paused(overnight: Path) -> None:
    control.pause(overnight)
    code, _ = _run("run-parallel", SLUG)
    assert code == 1


# ── non-blocking questions ──────────────────────────────────────────────────


def test_request_is_non_blocking_and_deduplicated(overnight: Path) -> None:
    a = control.request_interaction(
        overnight, "Is external data allowed?", kind="domain_question", blocks=["use COCONUT"]
    )
    b = control.request_interaction(overnight, "Is external data allowed?")
    assert a.id == b.id
    assert control.blocked_ideas(overnight) == {"use COCONUT"}


def test_respond_unblocks_and_feeds_answers_to_proposals(overnight: Path) -> None:
    q = control.request_interaction(
        overnight,
        "Is external data allowed?",
        kind="domain_question",
        options=["yes", "no"],
        blocks=["use COCONUT"],
        answer_key="external_data",
    )
    code, _ = _run("respond", SLUG, q.id, "maybe")
    assert code == 1  # not one of the options

    code, out = _run("respond", SLUG, q.id, "yes")
    assert code == 0 and "answered" in out
    assert control.blocked_ideas(overnight) == set()
    assert UserAnswers.load(overnight).get("external_data") == "yes"
    setup = json.loads((overnight / "overnight_setup.json").read_text())
    assert setup["user_answers"]["answers"]["external_data"] == "yes"

    code, _ = _run("respond", SLUG, q.id, "no")
    assert code == 1  # already answered


def test_mid_loop_questions_become_interactions(overnight: Path) -> None:
    ask_mid_loop_questions(
        [Question(id="leak", text="Is patient age leakage?", choices=["yes", "no"])],
        UserAnswers(),
        overnight,
    )
    open_qs = control.open_interactions(overnight)
    assert [q.answer_key for q in open_qs] == ["leak"]
    assert open_qs[0].options == ["yes", "no"]


def test_status_json_lists_questions_and_settings(overnight: Path) -> None:
    control.pause(overnight, "lunch")
    control.request_interaction(overnight, "Switch to local?", kind="compute_question")
    code, out = _run("status", SLUG, "--json")
    assert code == 0
    st = json.loads(out)
    assert st["paused"] is True and st["pause_reason"] == "lunch"
    assert st["compute"] == "kaggle_gpu"
    assert [q["question"] for q in st["open_questions"]] == ["Switch to local?"]
    assert st["settings"]["notification_level"] == "balanced"


# ── compute, ideas, settings ────────────────────────────────────────────────


def test_compute_switch_respects_data_policy(overnight: Path) -> None:
    ComputePolicy(
        target="kaggle_gpu",
        slug=SLUG,
        data=DataRule(
            location="kaggle_servers",
            experiment_code_path="/kaggle/input/",
            can_download_locally=False,
        ),
    ).save(overnight)
    code, out = _run("compute", SLUG, "local")
    assert code == 1 and "download" in out
    code, _ = _run("compute", SLUG, "colab")
    assert code == 0
    setup = json.loads((overnight / "overnight_setup.json").read_text())
    assert setup["selected_gpu"] == "colab_gpu"
    code, _ = _run("compute", SLUG, "quantum")
    assert code == 1


def test_add_hypothesis_goes_first_once(overnight: Path) -> None:
    pool_path = overnight / "pending_hypotheses.json"
    pool_path.write_text(json.dumps([{"idea": "old", "tested": False}]))
    assert _run("add-hypothesis", SLUG, "try focal loss")[0] == 0
    assert _run("add-hypothesis", SLUG, "try focal loss")[0] == 0
    pool = json.loads((overnight / "pending_hypotheses.json").read_text())
    assert [h["idea"] for h in pool] == ["try focal loss", "old"]
    assert pool[0]["source"] == "user"


def test_settings_validate_and_drive_notification_filter(overnight: Path) -> None:
    assert _run("settings", SLUG, "--notify-level", "loud")[0] == 1
    assert control.should_notify(overnight, "ideas") is False  # balanced default
    assert control.should_notify(overnight, "improvement") is True

    assert _run("settings", SLUG, "--notify-level", "minimal")[0] == 0
    assert control.should_notify(overnight, "improvement") is False
    assert control.should_notify(overnight, "candidate") is True

    assert _run("settings", SLUG, "--notify-level", "verbose")[0] == 0
    assert control.should_notify(overnight, "result") is True


def test_kaggle_gpu_daily_cap_blocks_execute_round(overnight: Path) -> None:
    assert _run("settings", SLUG, "--kaggle-gpu-daily-cap", "2")[0] == 0
    control.record_compute_use(overnight, "kaggle_gpu")
    assert not control.kaggle_gpu_cap_reached(overnight, "kaggle_gpu")
    control.record_compute_use(overnight, "kaggle_gpu")
    assert control.kaggle_gpu_cap_reached(overnight, "kaggle_gpu")
    assert not control.kaggle_gpu_cap_reached(overnight, "ssh_server")  # cap is Kaggle-only

    (overnight / "proposal.json").write_text(json.dumps({"title": "x", "code_changes": ""}))
    code, out = _run("execute-round", SLUG)
    assert code == 1 and "cap" in out


def test_unknown_values_in_control_file_fall_back(overnight: Path) -> None:
    (overnight / control.CONTROL_FILE).write_text(
        json.dumps({"notification_level": "loud", "submission_policy": "yolo", "extra": 1})
    )
    ctl = control.LoopControl.load(overnight)
    assert ctl.notification_level == "balanced"
    assert ctl.submission_policy == "balanced"


# ── submission policy ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("policy", "kept", "offered"),
    [
        ("aggressive", False, True),
        ("balanced", False, False),
        ("balanced", True, True),  # wherever it ran: a local round's kept file counts
        ("conservative", True, False),
    ],
)
def test_submission_offer_follows_policy(
    overnight: Path, policy: str, kept: bool, offered: bool
) -> None:
    from researchforge.kaggle import submission

    assert _run("settings", SLUG, "--submission-policy", policy)[0] == 0
    if kept:
        (overnight / "submission.csv").write_text("id,y\n")
        submission.record_round_outputs(
            overnight, 7, {"submission_file": str(overnight / "submission.csv")}
        )
    item = control.offer_submission(overnight, 7, "focal loss", 0.91, "cpu")
    assert (item is not None) is offered
    if item and not kept:
        assert item.kind == "submission_approval" and item.options == ["yes", "no"]
        code, out = _run("respond", SLUG, item.id, "yes")  # the round left nothing to submit
        assert code == 1 and "nothing was submitted" in out
        assert [q.id for q in control.open_interactions(overnight)] == [item.id]


# ── kernel watcher relevance ────────────────────────────────────────────────


def test_watcher_ideas_are_tagged_by_relation_to_the_experiment_path(overnight: Path) -> None:
    import sqlite3

    from researchforge.kaggle.kernel_watcher import idea_relevance

    with closing(sqlite3.connect(overnight / "experiment_log.db")) as c, c:
        c.execute(
            "CREATE TABLE experiments (round_num INTEGER PRIMARY KEY, patch_description TEXT, "
            "full_improved INTEGER)"
        )
        c.execute("INSERT INTO experiments VALUES (1, 'LightGBM with target encoding', 1)")
        c.execute("INSERT INTO experiments VALUES (2, 'Transformer encoder on raw spectra', 0)")
    assert idea_relevance(overnight, "Stronger target encoding folds")["relevance"] == (
        "builds_on_best"
    )
    assert idea_relevance(overnight, "transformer encoder spectra")["relevance"] == (
        "repeats_failure"
    )
    assert idea_relevance(overnight, "Pseudo-labelling unlabeled molecules")["relevance"] == (
        "new_direction"
    )


# ── Kaggle's weekly GPU quota ───────────────────────────────────────────────

# Kaggle's reply to Name That LLM's R195 push on 2 Dec 2026, as the round recorded it.
QUOTA_REFUSAL = (
    "Push failed: Kaggle refused the push of justforgags/rf-name-that-llm-5f19dd99, so no "
    "notebook was created: Maximum weekly GPU quota of 60.00 hours reached."
)


def _round(overnight: Path, num: int, reason: str, completed_at: str) -> None:
    import sqlite3

    from researchforge.kaggle.experiment_loop import OvernightExperimentLoop

    loop = OvernightExperimentLoop.__new__(OvernightExperimentLoop)
    loop.db_path = overnight / "experiment_log.db"
    loop._init_database()
    with closing(sqlite3.connect(overnight / "experiment_log.db")) as c, c:
        c.execute(
            "INSERT INTO experiments (round_num, patch_description, patch_code, rejected_reason, "
            "started_at, completed_at) VALUES (?, 'r', '', ?, ?, ?)",
            (num, reason, completed_at, completed_at),
        )


class TestGpuQuotaPause:
    def test_a_quota_refusal_pauses_gpu_rounds_until_saturday_utc(self, overnight: Path) -> None:
        from datetime import UTC, datetime

        # Wednesday 2 Dec, 22:54 IST (17:24 UTC), the time R195 was refused.
        _round(overnight, 195, QUOTA_REFUSAL, "2026-12-02T17:24:52+00:00")
        before = datetime(2026, 12, 4, 23, 59, tzinfo=UTC)
        pause = control.gpu_quota_pause(overnight, "kaggle_gpu", now=before)
        assert pause is not None and pause.round_num == 195
        assert pause.until == datetime(2026, 12, 5, 0, 0, tzinfo=UTC)
        assert "weekly GPU quota" in pause.describe() and "R195" in pause.describe()
        after = datetime(2026, 12, 5, 0, 1, tzinfo=UTC)
        assert control.gpu_quota_pause(overnight, "kaggle_gpu", now=after) is None

    def test_only_kaggle_gpu_rounds_are_paused(self, overnight: Path) -> None:
        _round(overnight, 195, QUOTA_REFUSAL, "2099-12-02T17:24:52+00:00")
        assert control.gpu_quota_pause(overnight, "kaggle_gpu") is not None
        assert control.gpu_quota_pause(overnight, "cpu") is None
        assert control.gpu_quota_pause(overnight, "colab_gpu") is None

    def test_a_later_round_that_got_through_lifts_the_pause(self, overnight: Path) -> None:
        _round(overnight, 195, QUOTA_REFUSAL, "2099-12-02T17:24:52+00:00")
        _round(overnight, 196, "", "2099-12-02T18:00:00+00:00")
        assert control.gpu_quota_pause(overnight, "kaggle_gpu") is None

    def test_other_push_failures_do_not_pause(self, overnight: Path) -> None:
        _round(overnight, 9, "Push failed: Kaggle refused the push: bad slug", "2099-01-01T00:00")
        assert control.gpu_quota_pause(overnight, "kaggle_gpu") is None

    def test_reset_times(self) -> None:
        from datetime import UTC, datetime

        def at(day: int, hour: int) -> datetime:
            return datetime(2026, 12, day, hour, tzinfo=UTC)

        assert control.gpu_quota_resets_after(at(2, 17)) == at(5, 0)  # Wednesday
        assert control.gpu_quota_resets_after(at(4, 23)) == at(5, 0)  # Friday night
        assert control.gpu_quota_resets_after(at(6, 1)) == at(12, 0)  # Sunday
        # A refusal on Saturday: the reset has not come yet that day; try again later.
        assert control.gpu_quota_resets_after(at(5, 3)) == at(5, 9)

    def test_execute_round_refuses_without_starting_or_counting_a_round(
        self, overnight: Path
    ) -> None:
        import sqlite3

        _round(overnight, 195, QUOTA_REFUSAL, "2099-12-02T17:24:52+00:00")
        (overnight / "proposal.json").write_text(json.dumps({"title": "x", "code_changes": ""}))
        code, out = _run("execute-round", SLUG)
        assert code == 1 and "weekly GPU quota" in out
        with closing(sqlite3.connect(overnight / "experiment_log.db")) as c, c:
            assert c.execute("SELECT MAX(round_num) FROM experiments").fetchone() == (195,)


# ── Kaggle's limit on GPU sessions at a time ───────────────────────────────

# Kaggle's reply to Enveda's R174 push on 7 Dec 2026, as the round recorded it.
SESSIONS_REFUSAL = (
    "Push failed: Kaggle refused the push of justforgags/rf-enveda-casmi26-molec-ecddc549, so "
    "no notebook was created: Maximum batch GPU session count of 2 reached."
)


class TestGpuSessionWait:
    def test_a_session_count_refusal_waits_half_an_hour_and_names_our_running_rounds(
        self, overnight: Path
    ) -> None:
        from datetime import UTC, datetime, timedelta

        from researchforge.kaggle.submission import record_round_outputs

        refused = datetime(2026, 12, 7, 0, 2, tzinfo=UTC)
        _round(overnight, 174, SESSIONS_REFUSAL, refused.isoformat())
        record_round_outputs(overnight, 172, {"kernel_ref": "me/r172", "pending": True})

        why = control.gpu_session_wait(overnight, "kaggle_gpu", now=refused + timedelta(minutes=5))
        assert "R174 was refused" in why and "R172 still on Kaggle" in why
        assert control.gpu_session_wait(overnight, "cpu", now=refused) == ""
        later = refused + timedelta(minutes=control.GPU_SESSION_WAIT_MINUTES + 1)
        assert control.gpu_session_wait(overnight, "kaggle_gpu", now=later) == ""

    def test_the_weekly_quota_is_not_mistaken_for_it(self, overnight: Path) -> None:
        _round(overnight, 195, QUOTA_REFUSAL, "2099-12-02T17:24:52+00:00")
        assert control.gpu_session_wait(overnight, "kaggle_gpu") == ""

    def test_execute_round_refuses_while_waiting(self, overnight: Path) -> None:
        import sqlite3

        _round(overnight, 174, SESSIONS_REFUSAL, "2099-12-07T00:02:00+00:00")
        (overnight / "proposal.json").write_text(json.dumps({"title": "x", "code_changes": ""}))
        code, out = _run("execute-round", SLUG)
        assert code == 1 and "GPU sessions are all in use" in out
        with closing(sqlite3.connect(overnight / "experiment_log.db")) as c, c:
            assert c.execute("SELECT MAX(round_num) FROM experiments").fetchone() == (174,)


# ── Competitions past their deadline ───────────────────────────────────────


def _deadline(overnight: Path, when: str) -> None:
    (overnight / "competition_metadata.json").write_text(json.dumps({"deadline": when}))


class TestEndedCompetition:
    def test_the_stored_deadline_decides(self, overnight: Path) -> None:
        from datetime import UTC, datetime

        _deadline(overnight, "2026-12-02 23:59:00")  # Gemma 4's, as Kaggle stored it
        assert (
            control.competition_ended(overnight, now=datetime(2026, 12, 2, 23, 0, tzinfo=UTC))
            is None
        )
        ended = control.competition_ended(overnight, now=datetime(2026, 12, 3, tzinfo=UTC))
        assert ended is not None and ended.day == 2
        (overnight / "competition_metadata.json").write_text("{}")
        assert control.competition_ended(overnight) is None  # unknown counts as open

    def test_its_kaggle_sensors_stop_but_a_last_score_is_still_awaited(
        self, overnight: Path
    ) -> None:
        from datetime import UTC, datetime, timedelta

        _deadline(overnight, (datetime.now(UTC) - timedelta(days=1)).isoformat())
        for sensor in control.ENDED_STOPS:
            if sensor != "submission_status_sensor":
                assert "the competition ended" in control.stopped_by_end(overnight, sensor)
        # Waiting for the private scores: one look at Kaggle's list a day, no more.
        assert control.stopped_by_end(overnight, "submission_status_sensor") == ""
        assert "the competition ended" in control.stopped_by_end(
            overnight, "submission_status_sensor"
        )
        assert "morning_briefing_sensor" in control.ENDED_STOPS  # no daily "0 experiments"
        assert control.stopped_by_end(overnight, "experiment_heartbeat_sensor") == ""
        (overnight / "submissions.json").write_text(
            json.dumps(
                {"submissions": [{"description": "RF R9: x", "status": "PENDING", "date": "x"}]}
            )
        )
        assert control.stopped_by_end(overnight, "submission_status_sensor") == ""  # scoring
        assert control.stopped_by_end(overnight, "auto_run_sensor")

    def test_open_submission_questions_are_withdrawn_and_rounds_refused(
        self, overnight: Path
    ) -> None:
        q = control.request_interaction(
            overnight, "Submit R7 to Kaggle?", kind="submission_approval", answer_key="round:7"
        )
        assert control.withdraw_offers_after_end(overnight) == []  # still open
        _deadline(overnight, "2026-12-02 23:59:00")
        assert control.withdraw_offers_after_end(overnight) == [q.id]
        assert control.open_interactions(overnight) == []

        (overnight / "proposal.json").write_text(json.dumps({"title": "x", "code_changes": ""}))
        code, out = _run("execute-round", SLUG)
        assert code == 1 and "The competition ended" in out


class TestAfterTheEndNothingLooksActive:
    """The ended cards said "Scheduler: running, next sensor cycle in 1h" and "2
    question(s) wait for your answer" weeks after the deadline (Enveda, Gemma)."""

    def test_every_open_question_is_closed_with_the_reason(self, overnight: Path) -> None:
        ask = control.request_interaction(overnight, "Wait for the quota, or Colab?", kind="other")
        _deadline(overnight, "2026-12-02 23:59:00")
        assert control.withdraw_offers_after_end(overnight) == [ask.id]
        closed = next(i for i in control.load_interactions(overnight) if i.id == ask.id)
        assert closed.status == "dismissed" and "the competition ended" in closed.answer

    def test_the_watcher_stops_once_nothing_is_left_to_score(self, overnight: Path) -> None:
        from datetime import UTC, datetime, timedelta

        assert control.watcher_done(overnight) == ""  # open
        _deadline(overnight, (datetime.now(UTC) - timedelta(days=1)).isoformat())
        assert control.watcher_done(overnight) == ""  # inside the scoring grace
        (overnight / "close_report.json").write_text("{}")
        assert "close report is written" in control.watcher_done(overnight)
        (overnight / "submissions.json").write_text(
            json.dumps({"submissions": [{"description": "RF R9: x", "status": "PENDING"}]})
        )
        assert control.watcher_done(overnight) == ""  # a score still to come
        (overnight / "submissions.json").unlink()
        (overnight / "close_report.json").unlink()
        _deadline(overnight, (datetime.now(UTC) - timedelta(days=4)).isoformat())
        # 0.4.81: no private scores yet, so it keeps its once-a-day look (30 days).
        assert control.watcher_done(overnight) == ""
        _deadline(overnight, (datetime.now(UTC) - timedelta(days=31)).isoformat())
        from researchforge.kaggle import ending

        assert "gave up waiting" in ending.apply(overnight)
        assert "no private scores after 30 days" in control.watcher_done(overnight)

    def test_retiring_records_why_and_removes_the_service(
        self, overnight: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import subprocess
        import sys

        calls: list[list[str]] = []
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr(subprocess, "run", lambda cmd, **k: calls.append(cmd))
        agents = Path.home() / "Library" / "LaunchAgents"
        agents.mkdir(parents=True)
        plist = agents / f"com.researchforge.watcher.{SLUG}.plist"
        plist.write_text("<plist/>")
        done = control.retire_watcher(overnight, SLUG, "the competition ended 2 Dec 2026")
        assert done.startswith("removed") and not plist.exists()
        assert calls == [["launchctl", "remove", f"com.researchforge.watcher.{SLUG}"]]
        assert control.retired(overnight)["reason"] == "the competition ended 2 Dec 2026"

    def test_feed_updates_reach_the_dashboard_without_a_push(
        self, overnight: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from researchforge.notifications import service

        log = overnight.parent / "log.jsonl"
        monkeypatch.setattr(service, "_NOTIFICATION_LOG", log)
        control.feed_update(overnight, "public notebooks checked", "8 new, 9 re-run notebooks")
        entry = json.loads(log.read_text())
        assert entry["title"] == f"ResearchForge: public notebooks checked ({SLUG})"
        assert entry["sent"] is False and entry["priority"] == "low"


def test_a_new_competition_gets_70_rounds() -> None:
    from researchforge.kaggle.orchestrator import DEFAULT_MAX_EXPERIMENTS, OvernightSetup

    assert DEFAULT_MAX_EXPERIMENTS == 70
    assert OvernightSetup.__dataclass_fields__["max_experiments"].default == 70
