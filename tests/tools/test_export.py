"""export_pipeline_code: the generated pipeline.py must run on its own and reproduce the recorded CV score."""

from __future__ import annotations

import ast
import re
import subprocess
import sys

import pytest

from dsagent.core.context import ToolContext
from dsagent.core.run import create_run
from dsagent.core.splitting import step_scope
from dsagent.core.state import StepKind
from dsagent.evals.benchmarks import load_manifest
from dsagent.tools import export as E
from dsagent.tools import features as F
from dsagent.tools import modeling as M


def make_ctx(bench_dir, tmp_path, name, run_id):
    spec = load_manifest(bench_dir).get(name)
    state = create_run(
        bench_dir / spec.file, goal=f"export {name}", target=spec.target, time_column=spec.time_column,
        runs_root=tmp_path / "runs", run_id=run_id,
    )  # fmt: skip
    return spec, ToolContext.from_run(state, tmp_path / "runs", agent="test")


def run_script(path, data, *extra):
    done = subprocess.run(
        [sys.executable, "-I", str(path), "--data", str(data), *extra],
        capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout


def parse(stdout, label):
    m = re.search(rf"{label} (\w+)(?:: | = )?([-\d.]+)(?: \+/- ([\d.]+))?", stdout)
    assert m, stdout
    return float(m.group(2))


def export_for(ctx, spec, family, params, excluded=()):
    fs = F.with_exclusions(F.FeatureSpec(), list(excluded))
    cv = M.train_cv(ctx, M.TrainCVInput(family=family, params=params, spec=fs))
    out = E.export_pipeline_code(
        ctx,
        E.ExportPipelineInput(
            family=family, params=params, spec=fs, metric=cv.metric,
            recorded_cv_mean=cv.mean, recorded_cv_std=cv.std, excluded_columns=list(excluded),
            data_file=spec.file,
        ),
    )  # fmt: skip
    return cv, out


@pytest.mark.parametrize(
    "name,family,params,excluded",
    [
        ("leaky_churn", "lightgbm", {"n_estimators": 25}, ["churn_risk_score"]),
        ("leaky_churn", "linear", {}, ["churn_risk_score"]),
        ("clean_housing", "random_forest", {"n_estimators": 20}, []),
    ],
)
def test_generated_script_runs_and_reproduces_the_recorded_cv_score(
    bench_dir, tmp_path, name, family, params, excluded
):
    spec, ctx = make_ctx(bench_dir, tmp_path, name, f"exp-{name}-{family}")
    cv, out = export_for(ctx, spec, family, params, excluded)

    ast.parse(out.pipeline_py)  # valid Python
    assert out.files == ["export/pipeline.py", "export/requirements.txt"]
    run_dir = tmp_path / "runs" / f"exp-{name}-{family}" / "export"
    assert (run_dir / "pipeline.py").read_text(encoding="utf-8") == out.pipeline_py
    assert "scikit-learn==" in (run_dir / "requirements.txt").read_text(encoding="utf-8")
    for col in excluded:
        assert col not in out.input_columns  # an excluded column is never even read
    assert "dsagent" not in out.pipeline_py.replace("BIA686 DS Agent Workbench", "")  # standalone

    stdout = run_script(run_dir / "pipeline.py", bench_dir / spec.file)
    got = parse(stdout, "CV")
    assert got == pytest.approx(cv.mean, abs=5e-3), (
        got,
        cv.mean,
        stdout,
    )  # the same split, folds and features
    assert "recorded in the workbench" in stdout


def test_the_script_can_also_reproduce_the_held_out_score_when_asked(bench_dir, tmp_path):
    spec, ctx = make_ctx(bench_dir, tmp_path, "leaky_churn", "exp-holdout")
    cv, out = export_for(ctx, spec, "linear", {}, ["churn_risk_score"])
    # without --holdout the script never touches the held-out rows
    assert "held-out" not in run_script(
        tmp_path / "runs" / "exp-holdout" / "export" / "pipeline.py", bench_dir / spec.file
    )
    with step_scope(StepKind.final_evaluation):
        final = M.final_holdout_evaluation(ctx, M.FinalEvalInput(cv_ref=cv.output_id))
    stdout = run_script(
        tmp_path / "runs" / "exp-holdout" / "export" / "pipeline.py", bench_dir / spec.file, "--holdout"
    )
    assert parse(stdout, "held-out") == pytest.approx(final.test_score, abs=5e-3)


def test_time_ordered_runs_reproduce_too(bench_dir, tmp_path):
    spec, ctx = make_ctx(bench_dir, tmp_path, "temporal_default", "exp-time")
    assert spec.time_column
    cv, out = export_for(ctx, spec, "lightgbm", {"n_estimators": 20})
    assert "TIME_COLUMN = " + repr(spec.time_column) in out.pipeline_py
    stdout = run_script(tmp_path / "runs" / "exp-time" / "export" / "pipeline.py", bench_dir / spec.file)
    assert parse(stdout, "CV") == pytest.approx(cv.mean, abs=5e-3)


def test_dummy_is_refused_and_a_bad_spec_is_reported(train_ctx):
    with pytest.raises(ValueError, match="dummy"):
        E.generate_pipeline_code(
            family="dummy", params={}, spec=F.FeatureSpec(), columns=train_ctx.columns, target="y",
            task_type="binary", metric="roc_auc", seed=1, folds=3, test_size=0.2, stratify=True, n_jobs=2,
        )  # fmt: skip
    with pytest.raises(F.FeatureSpecError):
        E.export_pipeline_code(
            train_ctx,
            E.ExportPipelineInput(family="linear", spec=F.FeatureSpec(steps=[F.LogOp(columns=["nope"])])),
        )


def test_messy_text_columns_are_cleaned_the_same_way_in_the_script(tmp_path):
    """Phase 6 (telco_churn / messy_adult): Yes/No flags, currency text, blanks and mixed date formats. The
    exported script used pd.to_numeric(errors="coerce") and silently turned those columns into all-NaN."""
    import numpy as np
    import polars as pl

    rng = np.random.default_rng(3)
    n = 300
    y = rng.integers(0, 2, n)
    amount = rng.gamma(2.0, 400.0, n) + 900 * y
    df = pl.DataFrame(
        {
            "amount": [f"${v:,.2f}" if i % 17 else " " for i, v in enumerate(amount)],
            "member": np.where(rng.random(n) < 0.25 + 0.5 * y, "Yes", "No").tolist(),
            "signup": [("2023-03-%02d", "03/%02d/2023", "%02d Mar 2023")[i % 3] % (1 + i % 28) for i in range(n)],
            "churn": np.where(y == 1, "Yes", "No").tolist(),
        }
    )
    data = tmp_path / "messy.csv"
    df.write_csv(data)
    state = create_run(data, goal="g", target="churn", runs_root=tmp_path / "runs", run_id="messy")
    assert {c.column for c in state.dataset.coercions} == {"amount", "signup"}
    ctx = ToolContext.from_run(state, tmp_path / "runs", agent="test")
    spec = type("S", (), {"file": "messy.csv"})
    cv, out = export_for(ctx, spec, "linear", {})
    assert "'amount': ('numeric', [])" in out.pipeline_py
    stdout = run_script(tmp_path / "runs" / "messy" / "export" / "pipeline.py", data)
    assert parse(stdout, "CV") == pytest.approx(cv.mean, abs=5e-3)
