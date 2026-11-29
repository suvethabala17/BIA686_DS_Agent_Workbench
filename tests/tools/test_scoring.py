"""save_final_model + score_new_data (Phase 6): the fitted final pipeline is saved with skops and a model card,
then new files are cleaned the same way, schema-checked, predicted and explained. No LLM, no network."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from dsagent.core.context import ToolContext
from dsagent.core.run import create_run
from dsagent.tools.features import FeatureSpec, with_exclusions
from dsagent.tools.modeling import FinalEvalInput, TrainCVInput, final_holdout_evaluation, train_cv
from dsagent.tools.scoring import (
    SaveModelInput,
    ScoreInput,
    ScoringError,
    _trusted,
    load_card,
    save_final_model,
    score_new_data,
)


def _messy_frame(n: int = 400, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    amount = rng.gamma(2.0, 500.0, n) + y * 800
    return pl.DataFrame(
        {
            "customer_id": [f"C-{i:05d}" for i in range(n)],
            "amount": [f"${v:,.2f}" for v in amount],  # currency text -> numeric
            "plan": rng.choice(["basic", "plus", "pro"], n).tolist(),
            "is_member": np.where(rng.random(n) < 0.3 + 0.4 * y, "Yes", "No").tolist(),
            "signup": [f"2023-{1 + i % 12:02d}-{1 + i % 27:02d}" for i in range(n)],
            "churn": np.where(y == 1, "Yes", "No").tolist(),
        }
    )


@pytest.fixture(scope="module", params=["lightgbm", "linear"])
def saved(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(f"scoring_{request.param}")
    src = root / "messy.csv"
    _messy_frame().write_csv(src)
    state = create_run(src, goal="predict churn", target="churn", runs_root=root, run_id="r1")
    ctx = ToolContext.from_run(state, root, agent="principal")
    spec = with_exclusions(FeatureSpec(), ["customer_id"])
    cv = train_cv(ctx, TrainCVInput(family=request.param, spec=spec, folds=3))
    state.critic_signoff = True
    fe = final_holdout_evaluation(ctx, FinalEvalInput(cv_ref=cv.output_id, require_critic_signoff=True))
    out = save_final_model(ctx, SaveModelInput(final_eval_output_id=fe.output_id))
    return root, state, out, fe


def test_model_and_card_are_written(saved):
    root, state, out, fe = saved
    model_dir = root / state.run_id / "model"
    assert (model_dir / "pipeline.skops").exists()
    card = load_card(model_dir)
    assert card.target == "churn" and card.task_type == "binary"
    assert card.positive_class == "Yes" and card.classes == ["No", "Yes"]
    assert {f.name for f in card.features} == {"amount", "plan", "is_member", "signup"}
    assert any(e.column == "customer_id" for e in card.excluded)
    assert card.test_score == fe.test_score and card.cv_mean == fe.cv_mean  # copied, never recomputed
    assert card.threshold == 0.5 and "default" in card.threshold_source
    assert card.training_data_sha256 == state.dataset.sha256
    assert {c.column for c in card.coercions} >= {"amount"}
    assert _trusted(card.skops_types) == card.skops_types  # every type in the file is allowlisted


def test_scoring_messy_new_rows_end_to_end(saved, tmp_path):
    root, state, _, _ = saved
    new = _messy_frame(30, seed=7).drop("churn")
    new = new.with_columns(pl.Series("amount", [" ", "N/A"] + new["amount"].to_list()[2:]))  # blanks
    path = tmp_path / "new.csv"
    new.write_csv(path)
    res = score_new_data(
        ScoreInput(
            model_dir=str(root / state.run_id / "model"),
            data_path=str(path),
            out_path=str(tmp_path / "o.csv"),
        )
    )
    assert res.n_rows == 30 and res.n_explained == 30
    assert (
        res.schema_report.ok and res.schema_report.extra_ignored == []
    )  # customer_id is a known excluded col
    r0 = res.rows[0]
    assert r0.prediction in ("No", "Yes") and 0.0 <= r0.probability <= 1.0
    assert r0.decision == ("Yes" if r0.probability >= res.threshold else "No")
    assert len(r0.reasons) == 3 and r0.reasons[0].column in {"amount", "plan", "is_member", "signup"}
    # one reason per INPUT column: one-hot levels and date parts are summed (telco showed Contract twice)
    for r in res.rows:
        assert len({x.column for x in r.reasons}) == len(r.reasons)
    scored = pl.read_csv(tmp_path / "o.csv")
    assert {"prediction", "p_Yes", "decision", "reason_1"} <= set(scored.columns)
    assert scored.height == 30


def test_missing_and_wrong_type_columns_are_clear_errors(saved, tmp_path):
    root, state, _, _ = saved
    bad = _messy_frame(10).drop(["plan", "churn"]).with_columns(pl.lit("lots").alias("amount"))
    path = tmp_path / "bad.csv"
    bad.write_csv(path)
    with pytest.raises(ScoringError) as exc:
        score_new_data(ScoreInput(model_dir=str(root / state.run_id / "model"), data_path=str(path)))
    text = json.dumps(exc.value.problems)
    assert "missing column 'plan'" in text
    assert "'amount' should hold numbers" in text


def test_extra_columns_are_listed_and_ignored(saved, tmp_path):
    root, state, _, _ = saved
    path = tmp_path / "extra.csv"
    _messy_frame(5).with_columns(pl.lit(1).alias("surprise")).write_csv(path)
    res = score_new_data(ScoreInput(model_dir=str(root / state.run_id / "model"), data_path=str(path)))
    assert res.schema_report.extra_ignored == ["surprise"]


def test_untrusted_types_are_refused():
    with pytest.raises(ScoringError):
        _trusted(["sklearn.pipeline.Pipeline", "os.system"])


def test_save_needs_the_in_memory_model(saved):
    root, state, _, fe = saved
    ctx = ToolContext.from_run(state, root, agent="principal")  # a fresh context: nothing in memory
    with pytest.raises(RuntimeError, match="in memory"):
        save_final_model(ctx, SaveModelInput(final_eval_output_id=fe.output_id))
