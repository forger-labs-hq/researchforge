"""9.1: offers Kaggle would refuse for non-versioned datasets, and the stuck answered card."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from researchforge.kaggle import blocked_inputs, control, steering, submission
from researchforge.kaggle.round_target import brief

# Kaggle's refusal of Name That LLM R159, 24 Dec 2026 (submissions_refused.jsonl).
R159_REPLY = (
    "400 Client Error: Bad Request for url: https://api.kaggle.com/v1/competitions."
    "CompetitionApiService/CreateCodeSubmission | Kaggle's reason: "
    '{"error":{"code":400,"message":"Submission not allowed:  Your Notebook uses '
    "non-versioned datasets [/datasets/jamesliebel/glm53-flash-iq3xxs-segs-mirror, "
    "/datasets/jamesliebel/glm53-iq3xxs-segs-b-mirror, "
    '/datasets/jamesliebel/glm53-iq3xxs-segs-a-mirror] (see Dataset Settings).",'
    '"status":"FAILED_PRECONDITION"}}'
)
BLOCKED = [
    "jamesliebel/glm53-flash-iq3xxs-segs-mirror",
    "jamesliebel/glm53-iq3xxs-segs-b-mirror",
    "jamesliebel/glm53-iq3xxs-segs-a-mirror",
]
# R159's notebook attached 27 datasets; Kaggle objected to these three only.
R159_DATASETS = [
    "jamesliebel/glm53-iq3xxs-segs-a-mirror",
    "jamesliebel/glm53-iq3xxs-segs-b-mirror",
    "jamesliebel/glm53-flash-iq3xxs-segs-mirror",
    "dhruvtibarewal/nlm-l24-adapters",
    "prvsiyan/prvsiyans-extended-name-that-llm-dataset",
]


def _project(tmp_path: Path) -> Path:
    d = tmp_path / ".overnight_name-that-llm"
    d.mkdir()
    for num, datasets in (
        (157, R159_DATASETS),
        (158, R159_DATASETS),
        (159, R159_DATASETS),
        (205, ["prvsiyan/prvsiyans-extended-name-that-llm-dataset"]),
    ):
        (d / f"proposal_round_{num}.json").write_text(json.dumps({"dataset_sources": datasets}))
    return d


def _offer(d: Path, num: int) -> str:
    return control.request_interaction(
        d,
        f"Submit R{num} 'Lineup' (ran on kaggle_gpu and wrote a submission) to Kaggle?",
        kind="submission_approval",
        options=["yes", "no"],
        default="no",
        answer_key=f"submit:{num}",
        source="submission offer",
    ).id


@pytest.fixture
def alerts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    sent: list[str] = []
    monkeypatch.setattr(control, "notify", lambda d, kind, text, **k: sent.append(text) or True)
    return sent


class TestLearning:
    def test_the_refusal_names_the_datasets(self) -> None:
        assert blocked_inputs.parse_refusal(R159_REPLY) == BLOCKED

    def test_other_refusals_name_none(self) -> None:
        assert blocked_inputs.parse_refusal("400 Client Error: daily limit exceeded") == []

    def test_learned_once(self, tmp_path: Path) -> None:
        d = _project(tmp_path)
        assert blocked_inputs.learn(d, 159, R159_REPLY) == BLOCKED
        assert blocked_inputs.learn(d, 159, R159_REPLY) == []
        assert blocked_inputs.load(d)[BLOCKED[0]]["first_refused_round"] == 159

    def test_past_refusals_are_read(self, tmp_path: Path) -> None:
        d = _project(tmp_path)
        (d / submission.REFUSED_FILE).write_text(
            json.dumps({"at": "2026-11-30T14:33:40", "round": 159, "reply": R159_REPLY}) + "\n"
        )
        assert sorted(blocked_inputs.learn_from_past_refusals(d)) == sorted(BLOCKED)


class TestOffers:
    def test_every_offer_that_uses_them_is_withdrawn_and_one_fix_is_queued(
        self, tmp_path: Path, alerts: list[str]
    ) -> None:
        d = _project(tmp_path)
        blocked_inputs.learn(d, 159, R159_REPLY)
        for num in (157, 158, 159, 205):
            _offer(d, num)
        lines = blocked_inputs.withdraw_and_fix(d)
        open_rounds = {
            submission.round_of(i.answer_key, i.question)
            for i in control.open_interactions(d)
            if i.kind == "submission_approval"
        }
        assert open_rounds == {205}  # R205 attaches no blocked dataset
        assert "withdrew R157, R158, R159" in lines
        fix = steering.load(d)[0]
        assert fix.text.startswith("Fix R159 so it can be submitted")
        assert fix.fixes["inputs"] == [
            "jamesliebel/glm53-iq3xxs-segs-a-mirror",
            "jamesliebel/glm53-iq3xxs-segs-b-mirror",
            "jamesliebel/glm53-flash-iq3xxs-segs-mirror",
        ]
        assert len(alerts) == 1 and "3 submission offer(s) withdrawn" in alerts[0]
        # Run again: nothing new to withdraw, and the fix isn't queued twice.
        assert blocked_inputs.withdraw_and_fix(d) == []
        assert len(steering.load(d)) == 1

    def test_approving_one_anyway_sends_nothing(self, tmp_path: Path) -> None:
        d = _project(tmp_path)
        blocked_inputs.learn(d, 159, R159_REPLY)
        with pytest.raises(ValueError, match="R158 can't be submitted"):
            submission.submit_round(d, "name-that-llm", 158, "Lineup")
        assert not (d / submission.LOG_FILE).exists()

    def test_a_refusal_at_submit_time_learns_and_withdraws(
        self, tmp_path: Path, alerts: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        d = _project(tmp_path)
        _offer(d, 157)
        monkeypatch.setattr(
            submission, "submit_command", lambda *a, **k: ["kaggle", "x", "-m", "m"]
        )
        monkeypatch.setattr(submission, "_send", lambda cmd, slug: (1, R159_REPLY))
        with pytest.raises(ValueError, match="Kaggle refused R159: it attaches dataset"):
            submission.submit_round(d, "name-that-llm", 159, "Lineup")
        assert sorted(blocked_inputs.load(d)) == sorted(BLOCKED)
        assert not [i for i in control.open_interactions(d) if i.kind == "submission_approval"]


class TestLaterRounds:
    def test_the_round_brief_says_not_to_attach_them(self, tmp_path: Path) -> None:
        d = _project(tmp_path)
        assert not any("non-versioned" in r for r in brief(d)["rules"])
        blocked_inputs.learn(d, 159, R159_REPLY)
        rule = brief(d)["rules"][0]
        assert "Don't attach these datasets" in rule and BLOCKED[2] in rule

    def test_a_pinned_version_of_a_blocked_dataset_is_still_blocked(self, tmp_path: Path) -> None:
        d = _project(tmp_path)
        blocked_inputs.learn(d, 159, R159_REPLY)
        (d / "proposal_round_300.json").write_text(
            json.dumps({"dataset_sources": ["jamesliebel/glm53-iq3xxs-segs-a-mirror/1"]})
        )
        assert blocked_inputs.blocking(d, 300) == ["jamesliebel/glm53-iq3xxs-segs-a-mirror/1"]


def test_the_dashboard_lets_the_panel_redraw_after_an_answer() -> None:
    """The For you panel skips redraws while an answer box has focus; Enter sends from it."""
    html = (
        Path(__file__).resolve().parents[2] / "src/researchforge/kaggle/dashboard_app.html"
    ).read_text(encoding="utf-8")
    handler = html[html.index('(a === "q-answer" || a === "q-send")') :][:2500]
    assert "document.activeElement.blur()" in handler
    assert "no open question" in handler and "already answered or withdrawn" in handler
