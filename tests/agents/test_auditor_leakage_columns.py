"""A leakage finding with no columns would let the decision and Critic leak checks pass vacuously."""

from __future__ import annotations

from dsagent.agents.auditor import AuditReport, FindingDraft, make_validator
from dsagent.core.refs import RefResolver
from dsagent.core.state import EvidenceRef


def _draft(category: str, columns: list[str], ev) -> AuditReport:
    return AuditReport(
        findings=[
            FindingDraft(
                category=category,
                severity="critical",
                title="A column leaks the target",
                detail="It predicts the target almost perfectly.",
                columns=columns,
                evidence=[ev],
            )
        ]
    )


def test_a_leakage_finding_must_name_its_columns(small_run, run_ctx):
    from dsagent.tools import profiling as P

    out = P.profile_dataset(run_ctx, P.ProfileDatasetInput())
    ev = EvidenceRef(output_id=out.output_id, field="summary")
    validate = make_validator(small_run, RefResolver(run_ctx.paths, small_run))
    bad = validate(_draft("leakage", [], ev))
    assert any("must list the leaking column" in p for p in bad)
    assert validate(_draft("leakage", ["x"], ev)) == []
    assert validate(_draft("quality", [], ev)) == []  # only leakage findings need columns
