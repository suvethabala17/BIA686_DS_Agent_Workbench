"""Deterministic parsing of recall / precision / F1 targets in the goal text (core.goals)."""

from __future__ import annotations

import pytest

from dsagent.core.goals import parse_goal_targets, with_parsed_targets
from dsagent.core.run import create_run
from dsagent.core.state import GoalTarget, UserGoal, load_state

GOAL = "predict which customers will churn and tell me what drives it. Keep recall above 70%."


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (GOAL, [("recall", 0.7)]),
        ("recall >= 0.8 and precision of at least 60%", [("recall", 0.8), ("precision", 0.6)]),
        ("I need precision ≥ 90% and recall over 0.5", [("precision", 0.9), ("recall", 0.5)]),
        ("an F1 score of 0.65 or better", [("f1", 0.65)]),
        ("keep the f1 above 70 percent", [("f1", 0.7)]),
        ("catch at least 80% recall", [("recall", 0.8)]),
        ("90% of recall please", [("recall", 0.9)]),
        ("sensitivity at least 85", [("recall", 0.85)]),
        ("we want 95 percent precision", [("precision", 0.95)]),
        ("recall 70% (and later recall 90%)", [("recall", 0.7)]),  # one target per metric: the first mention
        # upper bounds and non-targets are ignored, never misread as a lower bound
        ("keep precision below 30%", []),
        ("at most 40% precision", []),
        ("recall of 250", []),
        ("catch at least 85% of churners", []),
        ("Explain recall. We have 5 years of data", []),  # no number in the same sentence
        ("predict churn and tell me what drives it", []),
        ("", []),
        (None, []),
    ],
)
def test_parse_goal_targets(text, expected):
    assert [(t.metric, t.min_value) for t in parse_goal_targets(text)] == expected


def test_targets_keep_the_phrase_and_a_display_label():
    (t,) = parse_goal_targets(GOAL)
    assert t.text == "recall above 70%"
    assert t.label() == "Recall ≥ 70%"
    assert GoalTarget(metric="f1", min_value=0.6, text="f1 0.6").label() == "F1 ≥ 0.60"


def test_with_parsed_targets_is_idempotent_and_keeps_free_text_constraints():
    g = UserGoal(text=GOAL, constraints=["interpretable model"])
    with_parsed_targets(g)
    with_parsed_targets(g)
    assert g.constraints[0] == "interpretable model"
    assert [(t.metric, t.min_value) for t in g.targets()] == [("recall", 0.7)]


def test_create_run_stores_targets_in_goal_constraints_and_they_survive_a_reload(small_csv, runs_root):
    goal = "predict y; recall at least 75%"
    s = create_run(small_csv, goal=goal, target="y", runs_root=runs_root, run_id="g1")
    assert [(t.metric, t.min_value) for t in s.goal.targets()] == [("recall", 0.75)]
    again = load_state("g1", runs_root)
    assert isinstance(again.goal.constraints[0], GoalTarget)
    assert again.goal.targets() == s.goal.targets()
