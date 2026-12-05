"""Evidence references: placeholders resolve from saved tool outputs and FAIL on anything made up."""

from __future__ import annotations

import pytest

from dsagent.core.refs import (
    EvidenceRef,
    Ref,
    RefError,
    RefResolver,
    extract_refs,
    find_bare_numbers,
    format_value,
    resolve_refs,
)
from dsagent.tools import profiling as P
from dsagent.tools import quality as Q


@pytest.fixture
def outputs(run_ctx):
    prof = P.profile_dataset(run_ctx, P.ProfileDatasetInput())
    dup = Q.duplicates(run_ctx, Q.DuplicatesInput())
    return run_ctx, prof, dup


def test_resolves_scalars_nested_fields_and_list_selectors(outputs):
    ctx, prof, dup = outputs
    p = ctx.paths
    assert resolve_refs(f"{{{{ref:{prof.output_id}.n_rows}}}} rows", p) == f"{prof.n_rows} rows"
    assert resolve_refs(f"{{{{ref:{dup.output_id}.pct_duplicate}}}}", p, ctx.state) == format_value(
        dup.pct_duplicate
    )
    col = prof.columns[1]
    by_index = resolve_refs(f"{{{{ref:{prof.output_id}.columns[1].n_unique}}}}", p)
    by_dot = resolve_refs(f"{{{{ref:{prof.output_id}.columns.1.n_unique}}}}", p)
    by_key = resolve_refs(f"{{{{ref:{prof.output_id}.columns[name={col.name}].n_unique}}}}", p)
    assert by_index == by_dot == by_key == str(col.n_unique)
    # deep optional fields and the summary string
    assert resolve_refs(f"{{{{ref:{prof.output_id}.summary}}}}", p) == prof.summary


def test_a_ref_that_does_not_exist_fails(outputs):
    ctx, prof, dup = outputs
    p = ctx.paths
    for bad, why in [
        ("{{ref:profile_dataset-999.n_rows}}", "no tool output"),  # fake output id
        (f"{{{{ref:{prof.output_id}.no_such_field}}}}", "no field"),  # fake field
        (f"{{{{ref:{prof.output_id}.columns[99].name}}}}", "out of range"),
        (f"{{{{ref:{prof.output_id}.columns[name=ghost].n_unique}}}}", "no list element"),
        (f"{{{{ref:{prof.output_id}.columns}}}}", "not a single value"),  # lists are not numbers
        (f"{{{{ref:{dup.output_id}.n_rows..x}}}}", "cannot parse"),
    ]:
        with pytest.raises(RefError, match=why):
            resolve_refs(f"ok {bad}", p)
    # one bad ref among good ones fails the whole text, and lists every problem
    with pytest.raises(RefError) as ei:
        resolve_refs(
            f"{{{{ref:{prof.output_id}.n_rows}}}} {{{{ref:x_tool-001.a}}}} {{{{ref:y_tool-002.b}}}}", p
        )
    assert "x_tool-001" in str(ei.value) and "y_tool-002" in str(ei.value)


def test_state_check_rejects_outputs_not_recorded_or_failed(outputs):
    ctx, prof, _ = outputs
    # a failed call has a record with ok=False: references to it are refused
    with pytest.raises(ValueError):
        P.target_distribution(ctx, P.TargetDistributionInput(target="ghost"))
    failed = [r for r in ctx.state.tool_calls if not r.ok][-1]
    with pytest.raises(RefError, match="failed call"):
        resolve_refs(f"{{{{ref:{failed.output_id}.summary}}}}", ctx.paths, ctx.state)


def test_evidence_may_point_at_a_list_but_placeholders_may_not(outputs):
    ctx, prof, _ = outputs
    r = RefResolver(ctx.paths, ctx.state)
    assert isinstance(r.value(EvidenceRef(output_id=prof.output_id, field="columns"), scalar=False), list)
    with pytest.raises(RefError):
        r.value(EvidenceRef(output_id=prof.output_id, field="columns"))
    with pytest.raises(RefError):
        r.value(EvidenceRef(output_id=prof.output_id, field="nope"), scalar=False)


def test_extract_and_format():
    refs = extract_refs("a {{ref:t_x-001.issues[0].metrics.cv_score}} b {{ ref: u-12.n }}")
    assert refs == [Ref("t_x-001", "issues[0].metrics.cv_score"), Ref("u-12", "n")]
    assert format_value(0.123456) == "0.1235" and format_value(12345.6) == "12,346"
    assert format_value(True) == "yes" and format_value(None) == "n/a" and format_value(7) == "7"


def test_pct_int_and_round2_formats(outputs):
    ctx, prof, dup = outputs
    p = ctx.paths
    frac = dup.pct_duplicate
    assert resolve_refs(f"{{{{ref:{dup.output_id}.pct_duplicate|pct}}}}", p) == f"{frac * 100:.1f}%"
    assert resolve_refs(f"{{{{ref:{prof.output_id}.n_rows|round2}}}}", p) == f"{prof.n_rows:.2f}"
    assert resolve_refs(f"{{{{ref:{prof.output_id}.n_rows | int}}}}", p) == str(prof.n_rows)
    assert extract_refs("{{ref:o_x-001.a.b|pct}}") == [Ref("o_x-001", "a.b", "pct")]
    assert Ref("o_x-001", "a.b", "pct").text == "{{ref:o_x-001.a.b|pct}}"
    # a format on a placeholder never creates a bare number
    assert find_bare_numbers("Share {{ref:o_x-001.rows[3].pct_robust_z|pct}} of rows.") == []


def test_format_examples_from_the_spec():
    from dsagent.core.refs import format_with

    assert format_with(0.018, "pct") == "1.8%"
    assert format_with(12.6, "int") == "13"
    assert format_with(0.9312, "round2") == "0.93"
    assert format_with(0.0031, "round2") == "0.0031"  # a small non-zero number never reads as zero
    assert format_with(-0.0123, "round2") == "-0.01" and format_with(0.0, "round2") == "0.00"
    assert format_with(0.9312, None) == "0.9312"


def test_unknown_format_and_non_numeric_values_are_rejected(outputs):
    from dsagent.core.refs import format_with

    ctx, prof, _ = outputs
    with pytest.raises(RefError, match="unknown format"):
        resolve_refs(f"{{{{ref:{prof.output_id}.n_rows|bogus}}}}", ctx.paths)
    with pytest.raises(RefError, match="needs a number"):
        resolve_refs(f"{{{{ref:{prof.output_id}.summary|pct}}}}", ctx.paths)
    with pytest.raises(RefError):
        format_with(True, "pct")
    # check() reports the same problems, so verify_numbers and the validators catch them
    problems = RefResolver(ctx.paths, ctx.state).check(f"{{{{ref:{prof.output_id}.n_rows|bogus}}}}")
    assert problems and "unknown format" in problems[0]


def test_find_bare_numbers_ignores_placeholders_output_ids_and_digit_columns():
    ref = "{{ref:single_feature_leakage_screen-013.issues[0].metrics.cv_score}}"
    text = f"x_2 is leaky ({ref}) in duplicates-002"
    assert find_bare_numbers(text, ["x_2"]) == []
    assert find_bare_numbers("It reaches 0.99 AUC on 12 rows, 5%") == ["0.99", "12", "5%"]
    assert find_bare_numbers("F1 and top3 are names") == []


def test_identifier_like_names_with_digits_are_not_bare_numbers():
    from dsagent.core.refs import find_bare_numbers

    text = "Columns num__age_2024, 2024_sales and x2 matter, as does feature `v3`."
    assert find_bare_numbers(text) == []  # identifier-like tokens are names even when not declared
    assert find_bare_numbers("Top 3 features carry 45% of it, about 0.93.") == ["3", "45%", "0.93"]
    assert find_bare_numbers("The 3-month plan has 12 tiers", ["3-month plan"]) == ["12"]
    assert find_bare_numbers("See {{ref:duplicates-003.pct_duplicate}} and duplicates-003.") == []
