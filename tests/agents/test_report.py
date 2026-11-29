"""render_report: every ref must resolve and LLM prose may not contain bare numbers, or NOTHING is written."""

from __future__ import annotations

import pytest

from dsagent.core.state import EvidenceRef, Finding
from dsagent.tools.reporting import RenderReportInput, ReportError, render_report
from tests.agents.test_critic import build


@pytest.fixture
def modeled(small_run, runs_root):
    ctx = build(small_run, runs_root)
    lb = next(r.output_id for r in small_run.tool_calls if r.tool == "leaderboard")
    return small_run, ctx, lb


def report_files(ctx):
    return [ctx.paths.dir / "report.html", ctx.paths.dir / "report.md"]


def test_a_valid_report_resolves_every_ref_and_writes_both_files(modeled):
    state, ctx, lb = modeled
    out = render_report(
        ctx,
        RenderReportInput(
            executive_summary=f"The {{{{ref:{lb}.selected_family}}}} model leads with {{{{ref:{lb}.selected_mean}}}}.",
            next_steps=["Collect more rows."],
        ),
    )
    html, md = (p.read_text(encoding="utf-8") for p in report_files(ctx))
    assert out.n_refs_resolved == 2 and out.html_path == "report.html"
    assert "{{ref" not in html and "{{ref" not in md
    assert "Executive summary" in md and "Model comparison" in md and "Run statistics" in md
    assert (
        "The final evaluation did not run." in md
    )  # sections without data say so instead of inventing numbers
    assert "Plotly.newPlot" in html and "<!doctype html>" in html
    assert {a.path for a in state.artifacts} >= {"report.html", "report.md"}


def test_the_narrative_writer_sees_the_decisions_with_their_rationales(modeled):
    from dsagent.agents.principal import narrative_task
    from dsagent.core.state import Decision

    state, ctx, lb = modeled
    state.decisions.append(
        Decision(
            id="D1",
            action="exclude_column",
            column="churn_risk_score",
            rationale="Near-perfect single-feature predictor, a leak ({{ref:%s.selected_mean}})." % lb,
            status="approved",
            auto_approved=True,
        )
    )
    task = narrative_task(state, ctx)
    assert "D1 exclude_column churn_risk_score [approved]" in task
    assert "Near-perfect single-feature predictor, a leak" in task
    assert "never claim a reason is missing" in task


def test_the_narrative_task_says_so_when_there_are_no_decisions(modeled):
    from dsagent.agents.principal import decisions_text

    state, _, _ = modeled
    state.decisions.clear()
    assert decisions_text(state) == "none"


def test_the_critic_section_is_labelled_as_before_the_final_evaluation(modeled):
    state, ctx, lb = modeled
    render_report(ctx, RenderReportInput(executive_summary=f"Model {{{{ref:{lb}.selected_family}}}}."))
    md = (ctx.paths.dir / "report.md").read_text(encoding="utf-8")
    assert "## Critic review (before final evaluation)" in md
    assert "runs after sign-off" in md


def test_the_critic_prompt_says_the_held_out_step_runs_after_sign_off():
    from dsagent.agents.critic import SYSTEM_PROMPT

    assert "AFTER your sign-off" in SYSTEM_PROMPT and "has not run" not in SYSTEM_PROMPT


def test_pct_format_works_in_prose_and_the_report(modeled):
    state, ctx, lb = modeled
    render_report(
        ctx,
        RenderReportInput(
            executive_summary=f"{{{{ref:{lb}.selected_mean|round2}}}} score of {{{{ref:{lb}.selected_family}}}}."
        ),
    )


def test_a_fake_ref_in_the_executive_summary_fails_and_writes_nothing(modeled):
    _, ctx, _ = modeled
    with pytest.raises(ReportError, match="leaderboard-099"):
        render_report(
            ctx,
            RenderReportInput(executive_summary="Score {{ref:leaderboard-099.selected_mean}} {{ref:x-1.y}}."),
        )
    assert not any(p.exists() for p in report_files(ctx))


def test_a_bare_number_in_the_executive_summary_fails(modeled):
    _, ctx, lb = modeled
    with pytest.raises(ReportError, match="bare number"):
        render_report(
            ctx, RenderReportInput(executive_summary=f"It scored 0.93 ({{{{ref:{lb}.selected_family}}}}).")
        )
    assert not any(p.exists() for p in report_files(ctx))


def test_a_stored_finding_with_an_unresolvable_ref_fails_the_report(modeled):
    state, ctx, lb = modeled
    state.findings.append(
        Finding(
            id="F1",
            agent="data_auditor",
            category="profile",
            severity="info",
            title="t",
            detail="Missing {{ref:profile_dataset-077.pct_missing_cells}}.",
            evidence=[EvidenceRef(output_id=lb, field="selected_family")],
        )
    )
    with pytest.raises(ReportError, match="F1 detail"):
        render_report(ctx, RenderReportInput(executive_summary=f"Done {{{{ref:{lb}.selected_family}}}}."))


def test_column_names_with_digits_are_fine_in_prose(modeled):
    state, ctx, lb = modeled
    state.dataset.columns[0] = state.dataset.columns[0].model_copy(update={"name": "sales_2024"})
    render_report(
        ctx,
        RenderReportInput(
            executive_summary=f"The column sales_2024 matters; model {{{{ref:{lb}.selected_family}}}}."
        ),
    )
    assert "sales_2024" in (ctx.paths.dir / "report.md").read_text(encoding="utf-8")


def test_text_is_html_escaped(modeled):
    state, ctx, lb = modeled
    state.findings.append(
        Finding(
            id="F1",
            agent="model_builder",
            category="model",
            severity="info",
            title="<script>alert(1)</script>",
            detail="ok {{ref:%s.selected_family}}" % lb,
            evidence=[EvidenceRef(output_id=lb, field="selected_family")],
        )
    )
    # the title has a bare "1" inside script tags: rejected as a bare number, so use a harmless escape check
    with pytest.raises(ReportError):
        render_report(ctx, RenderReportInput(executive_summary=f"x {{{{ref:{lb}.selected_family}}}}"))
    state.findings[-1] = state.findings[-1].model_copy(update={"title": "<b>bold</b> & more"})
    render_report(ctx, RenderReportInput(executive_summary=f"x {{{{ref:{lb}.selected_family}}}}"))
    html = (ctx.paths.dir / "report.html").read_text(encoding="utf-8")
    assert "&lt;b&gt;bold&lt;/b&gt; &amp; more" in html and "<b>bold</b>" not in html
