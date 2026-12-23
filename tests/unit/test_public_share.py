"""K-2: the submission question names the public-leaderboard share, or says "unknown"."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from researchforge.kaggle import control, public_share
from researchforge.kaggle.public_share import find_share, share_line

# Sentences as the live competitions' pages gave them on 23 Dec 2026.
GEMMA_DATA = (
    "<p>Each task is a real issue. There are about 120 tasks in the test set, evenly "
    "divided between the public and private splits. The test set was curated from a "
    "set of private repositories.</p>"
)
SANTA_EVALUATION = (
    "Your score is the total number of instructions across all 1,000 programs. "
    "**Lower is better.** There is no public/private leaderboard split.\n\n"
    "$$\\text{Score} = \\sum_{p=1}^{1000} |\\text{program}_p|$$"
)
ENVEDA_DATA = (
    "| 2 — known structure, no public spectra | No public spectra exist for this molecule, "
    "but the structure is in PubChem. |"
)
NAME_THAT_LLM_EVALUATION = (
    "The number of test passages per model is **not** equal, and the mix of models "
    "differs between the public and private leaderboard."
)
RULES = (
    "<h5>The “Public Leaderboard” is a ranked display of Participants’ Submission scores "
    "against a representative sample of the test data. 100% of prizes are paid.</h5>"
)


@pytest.mark.parametrize(
    ("pages", "expected"),
    [
        (
            [("rules", RULES), ("data-description", GEMMA_DATA)],
            (
                "data-description",
                "There are about 120 tasks in the test set, evenly divided between the "
                "public and private splits.",
            ),
        ),
        (
            [("Evaluation", SANTA_EVALUATION)],
            ("Evaluation", "There is no public/private leaderboard split."),
        ),
        (
            [
                (
                    "Evaluation",
                    "<p>This leaderboard is calculated with approximately 20% of the test "
                    "data.</p>",
                )
            ],
            (
                "Evaluation",
                "This leaderboard is calculated with approximately 20% of the test data.",
            ),
        ),
        # Not statements of the share: "public" about something else, a split without a
        # size, and Kaggle's rules boilerplate (the same on every competition).
        ([("data-description", ENVEDA_DATA)], None),
        ([("Evaluation", NAME_THAT_LLM_EVALUATION)], None),
        ([("rules", RULES), ("foundational-rules", RULES)], None),
        ([], None),
    ],
)
def test_the_share_is_quoted_as_the_page_states_it(
    pages: list[tuple[str, str]], expected: tuple[str, str] | None
) -> None:
    assert find_share(pages) == expected


def test_a_long_sentence_is_cut_not_reworded() -> None:
    sentence = "The public leaderboard uses 25% of the test data " + "and so on " * 60 + "."
    page, quote = find_share([("Evaluation", sentence)]) or ("", "")
    assert page == "Evaluation"
    assert len(quote) <= 300 and quote.endswith("…")
    assert sentence.startswith(quote[:-1])


class TestCachedRead:
    @pytest.fixture
    def reads(self, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        calls: list[str] = []

        def read(slug: str) -> list[tuple[str, str]] | None:
            calls.append(slug)
            return self.pages

        self.pages: list[tuple[str, str]] | None = [("Evaluation", SANTA_EVALUATION)]
        monkeypatch.setattr(public_share, "_read_pages", read)
        return calls

    def test_read_once_and_kept_for_a_week(
        self, tmp_path: Path, reads: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        share = public_share.public_share(tmp_path, "santa-2026")
        assert share["status"] == "stated" and share["page"] == "Evaluation"
        assert public_share.public_share(tmp_path, "santa-2026") == share
        assert reads == ["santa-2026"]
        later = datetime.now(UTC) + timedelta(days=8)
        monkeypatch.setattr(public_share, "_now", lambda: later)
        public_share.public_share(tmp_path, "santa-2026")
        assert len(reads) == 2

    def test_pages_that_cannot_be_read_are_tried_again_after_an_hour(
        self, tmp_path: Path, reads: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.pages = None
        assert public_share.public_share(tmp_path, "c")["status"] == "unreadable"
        assert public_share.public_share(tmp_path, "c")["status"] == "unreadable"
        assert len(reads) == 1
        self.pages = [("Evaluation", "Nothing about the split.")]
        later = datetime.now(UTC) + timedelta(hours=2)
        monkeypatch.setattr(public_share, "_now", lambda: later)
        assert public_share.public_share(tmp_path, "c")["status"] == "unknown"
        assert len(reads) == 2


def _overnight(tmp_path: Path, slug: str) -> Path:
    d = tmp_path / f".overnight_{slug}"
    d.mkdir()
    return d


@pytest.mark.parametrize(
    ("pages", "ending"),
    [
        (
            [("data-description", GEMMA_DATA)],
            "Public leaderboard, as the competition's data-description page states it: "
            "“There are about 120 tasks in the test set, evenly divided between the public "
            "and private splits.”",
        ),
        (
            [("Evaluation", "Score is accuracy.")],
            "Public leaderboard share: unknown (the competition's pages don't state it).",
        ),
        (None, "Public leaderboard share: unknown (Kaggle's pages couldn't be read just now)."),
    ],
)
def test_the_submission_question_and_its_alert_end_with_the_share(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pages: list[tuple[str, str]] | None,
    ending: str,
) -> None:
    sent: list[str] = []
    monkeypatch.setattr(public_share, "_read_pages", lambda slug: pages)
    monkeypatch.setattr(control, "notify", lambda d, kind, text, **k: sent.append(text))
    d = _overnight(tmp_path, "gemma-4-developer-agent")

    item = control.ask_submission(
        d, 21, "Submit R21 'idea' (metric 0.5, measured on kaggle) to Kaggle?", require_output=False
    )

    assert (
        item.question == f"Submit R21 'idea' (metric 0.5, measured on kaggle) to Kaggle? {ending}"
    )
    assert ending in sent[0]
    assert control.submission_round(item.question, item.options) == 21
    # The same round offered again gets the open question back, not a second line.
    again = control.ask_submission(d, 21, "Submit R21 to Kaggle?", require_output=False)
    assert again.id == item.id and again.question.count("Public leaderboard") == 1


def test_a_failing_read_never_stops_the_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(artifacts_dir: Path, slug: str) -> dict[str, str]:
        raise RuntimeError("boom")

    monkeypatch.setattr(public_share, "public_share", broken)
    monkeypatch.setattr(control, "notify", lambda *a, **k: True)
    item = control.ask_submission(
        _overnight(tmp_path, "c"), 3, "Submit R3 to Kaggle?", require_output=False
    )
    assert item.question.endswith(share_line({"status": "unreadable"}))
