"""The decision threshold is chosen on out-of-fold predictions of the TRAIN split. Report prose may not say it
was chosen on the evaluation / test data."""

from __future__ import annotations

import pytest

from dsagent.agents.common import THRESHOLD_SOURCE, threshold_source_problems
from dsagent.agents.principal import fallback_narrative, narrative_task
from dsagent.tools.classification import ThresholdAnalysisInput, threshold_analysis
from tests.agents.test_critic import build


@pytest.mark.parametrize(
    "text",
    [
        "The threshold was chosen on the evaluation data and may be optimistic.",
        "The decision threshold was selected on the held-out test split.",
        "We tuned the cut-off using the test set.",
        "The threshold is picked from the same evaluation data.",
    ],
)
def test_the_wrong_claim_is_rejected(text):
    problems = threshold_source_problems(text, "limitations")
    assert problems and "cross-validation" in problems[0]


@pytest.mark.parametrize(
    "text",
    [
        THRESHOLD_SOURCE,
        "The threshold was chosen on cross-validation predictions from the training data.",
        "The threshold was not chosen on the held-out test split.",
        "The model was selected on cross-validation. The held-out test data was used once.",
        "",
    ],
)
def test_correct_wording_is_accepted(text):
    assert threshold_source_problems(text, "limitations") == []


def test_the_writer_prompt_and_the_template_limitations_say_where_the_threshold_comes_from(small_run, runs_root):
    ctx = build(small_run, runs_root)
    assert "cross-validation predictions from the TRAINING data" in narrative_task(small_run, ctx)
    ref = next(e.ref for e in small_run.experiments if e.selected)
    threshold_analysis(ctx, ThresholdAnalysisInput(cv_ref=ref))
    assert fallback_narrative(small_run, ctx).limitations in ("", THRESHOLD_SOURCE)
