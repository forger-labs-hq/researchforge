"""What the loop is still allowed to try, and in what order.

The properties here are the difference between a search that expands a graph
and a queue that drains: the same idea may be worth trying again somewhere
else, and never worth trying twice in the same place.
"""

from researchforge.autorun.frontier import (
    Attempt,
    available_hypotheses,
    lineage_hypotheses,
    move_at,
    rank_hypotheses,
    round_breadth,
)
from researchforge.experiments.selection import BASELINE_NODE

ALL = ["hyp-001", "hyp-002", "hyp-003"]

ANCESTORS = {
    "exp-008": {BASELINE_NODE},
    "exp-012": {"exp-008", BASELINE_NODE},
}
HYPOTHESIS_OF = {"exp-008": "hyp-003", "exp-012": "hyp-001"}


class TestLineage:
    def test_the_baseline_has_no_history(self) -> None:
        assert lineage_hypotheses(BASELINE_NODE, ANCESTORS, HYPOTHESIS_OF) == set()

    def test_a_node_counts_its_own_hypothesis(self) -> None:
        assert lineage_hypotheses("exp-008", ANCESTORS, HYPOTHESIS_OF) == {"hyp-003"}

    def test_a_deeper_node_counts_the_whole_chain(self) -> None:
        assert lineage_hypotheses("exp-012", ANCESTORS, HYPOTHESIS_OF) == {"hyp-001", "hyp-003"}


class TestAvailability:
    def test_an_untouched_node_offers_everything(self) -> None:
        assert available_hypotheses(ALL, "exp-008", [], set()) == ALL

    def test_a_pair_is_only_tried_once(self) -> None:
        attempts = [Attempt("hyp-002", "exp-008", gain=0.0)]

        assert available_hypotheses(ALL, "exp-008", attempts, set()) == ["hyp-001", "hyp-003"]

    def test_the_same_hypothesis_is_still_open_elsewhere(self) -> None:
        """This is the whole point: a different parent is a different experiment."""
        attempts = [Attempt("hyp-002", BASELINE_NODE, gain=0.0)]

        assert "hyp-002" in available_hypotheses(ALL, "exp-008", attempts, set())

    def test_a_hypothesis_already_in_the_lineage_is_refused(self) -> None:
        """Applying it on top of itself either conflicts or changes nothing."""
        lineage = lineage_hypotheses("exp-008", ANCESTORS, HYPOTHESIS_OF)

        assert available_hypotheses(ALL, "exp-008", [], lineage) == ["hyp-001", "hyp-002"]

    def test_the_baseline_cannot_repeat_itself(self) -> None:
        """It has no lineage, so only the pair rule stops an exact re-run."""
        attempts = [Attempt(h, BASELINE_NODE, gain=0.0) for h in ALL]

        assert available_hypotheses(ALL, BASELINE_NODE, attempts, set()) == []


class TestRanking:
    def test_every_idea_gets_its_probe_before_any_is_built_on(self) -> None:
        """Spooky: the winning idea waited 9 h behind ideas that kept deepening."""
        attempts = [
            Attempt("hyp-001", BASELINE_NODE, gain=0.0),
            Attempt("hyp-003", BASELINE_NODE, gain=0.009),
        ]

        assert rank_hypotheses(ALL, attempts) == ["hyp-002", "hyp-003", "hyp-001"]

    def test_untried_ideas_go_by_expected_gain_then_cost(self) -> None:
        priors = {
            "hyp-001": ("low", "low"),
            "hyp-002": ("high", "high"),
            "hyp-003": ("high", "low"),
        }

        assert rank_hypotheses(ALL, [], priors) == ["hyp-003", "hyp-002", "hyp-001"]

    def test_without_priors_untried_ideas_keep_their_written_order(self) -> None:
        assert rank_hypotheses(ALL, []) == ALL

    def test_a_machine_failure_leaves_an_idea_untried(self) -> None:
        """Spooky: two 35 s OOM crashes parked the transformer idea as spent."""
        attempts = [
            Attempt("hyp-001", BASELINE_NODE, gain=0.002),
            Attempt("hyp-002", BASELINE_NODE, gain=None, infra=True),
        ]

        assert rank_hypotheses(["hyp-001", "hyp-002"], attempts) == ["hyp-002", "hyp-001"]

    def test_an_untried_idea_outranks_one_that_failed(self) -> None:
        attempts = [Attempt("hyp-001", BASELINE_NODE, gain=0.0)]

        ranked = rank_hypotheses(["hyp-001", "hyp-002"], attempts)

        assert ranked == ["hyp-002", "hyp-001"]

    def test_a_hypothesis_that_never_changed_anything_sinks(self) -> None:
        """Measuring its parent's exact value means the knob is not wired up."""
        attempts = [
            Attempt("hyp-001", BASELINE_NODE, gain=0.0, no_op=True),
            Attempt("hyp-001", "exp-008", gain=0.0, no_op=True),
            Attempt("hyp-002", BASELINE_NODE, gain=0.0),
        ]

        assert rank_hypotheses(["hyp-001", "hyp-002"], attempts) == ["hyp-002", "hyp-001"]

    def test_the_strongest_result_wins_among_proven_ideas(self) -> None:
        attempts = [
            Attempt("hyp-001", BASELINE_NODE, gain=0.002),
            Attempt("hyp-002", BASELINE_NODE, gain=0.009),
        ]

        assert rank_hypotheses(["hyp-001", "hyp-002"], attempts) == ["hyp-002", "hyp-001"]

    def test_an_unmeasured_attempt_does_not_count_as_a_result(self) -> None:
        """A run that crashed says nothing about the idea."""
        attempts = [Attempt("hyp-001", BASELINE_NODE, gain=None)]

        assert rank_hypotheses(["hyp-001", "hyp-002"], attempts) == ["hyp-002", "hyp-001"]

    def test_the_order_is_stable_for_the_same_history(self) -> None:
        attempts = [Attempt("hyp-002", BASELINE_NODE, gain=0.009)]

        assert rank_hypotheses(ALL, attempts) == rank_hypotheses(ALL, attempts)


class TestBreadth:
    def test_nothing_available_costs_nothing(self) -> None:
        assert round_breadth(0, 480, 60) == 0

    def test_without_a_budget_a_round_takes_one_move(self) -> None:
        assert round_breadth(4, None, 60) == 1

    def test_a_budget_pays_for_as_many_as_it_can(self) -> None:
        assert round_breadth(4, 480, 120) == 4
        assert round_breadth(4, 200, 120) == 1

    def test_it_never_commits_to_more_than_exists(self) -> None:
        assert round_breadth(2, 4800, 60) == 2

    def test_a_round_always_tries_something(self) -> None:
        """Better one experiment that may overrun than a round that does nothing."""
        assert round_breadth(3, 10, 120) == 1


class TestMoves:
    """Probe first, deepen only what beat its parent, retry what the machine broke."""

    def test_a_fresh_pair_is_a_probe(self) -> None:
        assert move_at("hyp-001", BASELINE_NODE, []) == "probe"

    def test_a_probe_that_beat_its_parent_may_be_deepened_once(self) -> None:
        probe = Attempt("hyp-001", "exp-008", gain=0.01, plan_id="plan-004", beat_parent=True)
        assert move_at("hyp-001", "exp-008", [probe]) == "deepen"

        deepened = [
            probe,
            Attempt("hyp-001", "exp-008", gain=0.02, plan_id="plan-007", beat_parent=True),
            Attempt("hyp-001", "exp-008", gain=0.0, plan_id="plan-007"),
        ]
        assert move_at("hyp-001", "exp-008", deepened) is None

    def test_a_probe_that_did_not_beat_its_parent_spends_the_pair(self) -> None:
        probe = Attempt("hyp-001", "exp-008", gain=0.01, plan_id="plan-004")
        assert move_at("hyp-001", "exp-008", [probe]) is None
        assert available_hypotheses(["hyp-001"], "exp-008", [probe], set()) == []

    def test_a_machine_failure_gets_one_retry(self) -> None:
        crash = Attempt("hyp-004", "exp-011", plan_id="plan-004", infra=True)
        assert move_at("hyp-004", "exp-011", [crash]) == "retry"
        assert available_hypotheses(["hyp-004"], "exp-011", [crash], set()) == ["hyp-004"]

        again = Attempt("hyp-004", "exp-011", plan_id="plan-005", infra=True)
        assert move_at("hyp-004", "exp-011", [crash, again]) is None

    def test_a_retry_that_runs_is_judged_like_a_probe(self) -> None:
        crash = Attempt("hyp-004", "exp-011", plan_id="plan-004", infra=True)
        ran = Attempt("hyp-004", "exp-011", gain=0.03, plan_id="plan-005", beat_parent=True)
        assert move_at("hyp-004", "exp-011", [crash, ran]) == "deepen"
