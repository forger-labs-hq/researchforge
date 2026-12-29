"""A question can carry the answer its asker recommends, and why (0.4.58)."""

from __future__ import annotations

from pathlib import Path

import pytest

from researchforge.kaggle import control


class TestARecommendedAnswer:
    """0.4.58: the person typed "whichever is best" and pressed Enter; nothing was sent."""

    Q = (
        "Should rounds keep using public OOF banks (accepting the contamination flag), "
        "or only train in-round models?"
    )
    OPTS = ["keep using public OOF banks", "in-round models only"]

    def test_it_is_stored_with_its_reason_and_checked(self, tmp_path: Path) -> None:
        item = control.ask(
            tmp_path, self.Q, options=self.OPTS, recommended=self.OPTS[0],
            recommended_why="all gains since R8 come from the banks; in-round plateaus at 0.8366",
        )  # fmt: skip
        assert item.recommended == self.OPTS[0] and "0.8366" in item.recommended_why
        with pytest.raises(ValueError, match="must be one of"):
            control.ask(
                tmp_path, "Another?", options=["a", "b"], recommended="c", recommended_why="x"
            )
        with pytest.raises(ValueError, match="needs its reason"):
            control.ask(tmp_path, "Another?", options=["a", "b"], recommended="a")

    def test_whichever_is_best_takes_the_recommendation(self, tmp_path: Path) -> None:
        item = control.ask(
            tmp_path, self.Q, options=self.OPTS, recommended=self.OPTS[1], recommended_why="why"
        )
        done = control.respond(tmp_path, item.id, "", comment="whichever is best")
        assert done.answer == self.OPTS[1] and done.comment == "whichever is best"

    def test_without_one_nothing_is_guessed(self, tmp_path: Path) -> None:
        item = control.ask(tmp_path, self.Q, options=self.OPTS)
        with pytest.raises(ValueError, match="no recommended answer"):
            control.respond(tmp_path, item.id, "", comment="whichever is best")
        assert control.open_interactions(tmp_path)[0].id == item.id  # still open

    def test_what_counts_as_leaving_it_to_rf(self) -> None:
        for c in (
            "whichever is best",
            "Whatever works best",
            "your call",
            "you decide",
            "go with your recommendation",
            "recommended",
        ):
            assert control.defers_to_recommendation(c), c
        for c in ("keep the banks", "best is the banks", "", "either way, ask me later"):
            assert not control.defers_to_recommendation(c), c
