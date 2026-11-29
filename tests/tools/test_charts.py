from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from dsagent.core.context import ToolContext
from dsagent.core.loading import read_table
from dsagent.tools import charts as C


@pytest.fixture(scope="module")
def ctx(bench_dir) -> ToolContext:
    return ToolContext.from_frame(
        read_table(bench_dir / "clean_housing.csv"), target="price", task_type="regression"
    )


def _hex_colors(fig: dict) -> set[str]:
    return {h.lower() for h in re.findall(r"#[0-9a-fA-F]{6}", json.dumps(fig))}


def _all_charts(ctx):
    return [
        C.histogram(ctx, C.HistogramInput(column="sqft")),
        C.bar_top_k(ctx, C.BarTopKInput(column="neighborhood", k=4)),
        C.missingness_matrix(ctx, C.MissingnessInput()),
        C.correlation_heatmap(ctx, C.CorrelationInput()),
        C.correlation_heatmap(ctx, C.CorrelationInput(method="pearson")),
        C.target_distribution_chart(ctx, C.TargetChartInput()),
    ]


def test_every_chart_returns_plotly_json(ctx):
    for out in _all_charts(ctx):
        assert set(out.figure) >= {"data", "layout"} and out.figure["data"], out.title
        json.dumps(out.figure)  # plain JSON, no numpy leftovers
        assert "bdata" not in json.dumps(out.figure)  # plain lists, not binary-encoded arrays
        assert out.title and out.summary


def test_one_colorblind_safe_palette_is_used_everywhere(ctx):
    allowed = {c.lower() for c in C.PALETTE.values()} | {c.lower() for c in C.NEUTRALS.values()}
    assert len(C.PALETTE) == 8 and C.PALETTE["blue"] == "#0072B2" and C.PALETTE["vermillion"] == "#D55E00"
    for out in _all_charts(ctx):
        assert _hex_colors(out.figure) <= allowed, (out.title, _hex_colors(out.figure) - allowed)
    multiclass = ToolContext.from_frame(pl.DataFrame({"c": ["a", "b", "c"] * 20, "x": range(60)}), target="c")
    assert _hex_colors(C.target_distribution_chart(multiclass, C.TargetChartInput()).figure) <= allowed


def test_palette_is_defined_in_exactly_one_module():
    root = Path(__file__).resolve().parents[2] / "src" / "dsagent"
    holders = [p.name for p in root.rglob("*.py") if "#0072B2" in p.read_text(encoding="utf-8")]
    assert holders == ["charts.py"]


def test_histogram_counts_add_up(ctx):
    out = C.histogram(ctx, C.HistogramInput(column="sqft", bins=10))
    assert sum(out.figure["data"][0]["y"]) == ctx.df["sqft"].drop_nulls().len()
    assert len(out.figure["data"][0]["x"]) == 10


def test_bar_top_k_is_sorted_and_limited(ctx):
    out = C.bar_top_k(ctx, C.BarTopKInput(column="neighborhood", k=4))
    x = out.figure["data"][0]["x"]
    assert len(x) == 4 and x == sorted(x)  # horizontal bars are reversed so the largest is on top


def test_missingness_matrix_shows_only_columns_with_gaps(ctx):
    out = C.missingness_matrix(ctx, C.MissingnessInput())
    assert out.figure["data"][0]["y"] == ["condition_score"]
    z = np.array(out.figure["data"][0]["z"])
    assert z.shape[0] == 1 and 0.02 < z.mean() < 0.2  # ~8% missing


def test_missingness_matrix_without_gaps():
    c = ToolContext.from_frame(pl.DataFrame({"a": [1, 2, 3]}))
    out = C.missingness_matrix(c, C.MissingnessInput())
    assert "No column" in out.summary


def test_correlation_heatmap_is_symmetric_with_unit_diagonal(ctx):
    z = np.array(C.correlation_heatmap(ctx, C.CorrelationInput()).figure["data"][0]["z"])
    assert np.allclose(z, z.T, atol=1e-6) and np.allclose(np.diag(z), 1.0, atol=1e-6)


def test_correlation_needs_two_numeric_columns():
    with pytest.raises(ValueError, match="two numeric"):
        C.correlation_heatmap(
            ToolContext.from_frame(pl.DataFrame({"a": [1.0, 2.0, 3.0]})), C.CorrelationInput()
        )


def test_target_chart_for_classification_shows_shares(bench_dir):
    c = ToolContext.from_frame(read_table(bench_dir / "imbalanced_fraud.csv"), target="is_fraud")
    out = C.target_distribution_chart(c, C.TargetChartInput())
    assert out.figure["data"][0]["text"][-1] == "3.0%"


def test_unknown_column_raises(ctx):
    with pytest.raises(ValueError, match="Unknown column"):
        C.histogram(ctx, C.HistogramInput(column="nope"))
    with pytest.raises(ValueError, match="Unknown column"):
        C.bar_top_k(ctx, C.BarTopKInput(column="nope"))
