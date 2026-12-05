"""Playbook files: agent prompts, front-matter validation, the trigger language and selection. No LLM."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from dsagent.core import playbooks as P
from dsagent.core.config import OrchestratorConfig, load_orchestrator

REQUIRED = {
    "imbalanced_data",
    "time_ordered_data",
    "small_data",
    "high_cardinality",
    "recall_precision_goal",
    "clustering_segmentation",
    "fairness_sensitive_domain",
}
GOOD = """---
name: demo
description: A demonstration playbook.
applies_to: [critic]
trigger: n_rows < 2000
---
Be careful.
"""


def facts(goal: str = "predict churn", **values) -> P.Facts:
    return P.Facts(goal=goal, values={k: P.Fact(v, f"tool-001.{k}") for k, v in values.items()})


@pytest.fixture
def folder(tmp_path) -> Path:
    """A copy of the repository's playbooks to break."""
    dst = tmp_path / "playbooks"
    shutil.copytree(P.DEFAULT_PLAYBOOKS_DIR, dst)
    return dst


def test_repository_playbooks_are_valid_and_complete():
    books = P.validate_playbooks()
    assert REQUIRED <= {b.name for b in books}
    assert [b.priority for b in books] == sorted((b.priority for b in books), reverse=True)


def test_every_agent_prompt_loads_with_its_variables_filled():
    for key in P.AGENT_PROMPT_KEYS:
        text = P.load_agent_prompt(key, max_candidates=2, max_questions=2)
        assert text.startswith("You are") and "<<" not in text and not text.endswith("\n")


def test_agent_specs_use_the_prompt_files():
    from dsagent.agents.critic import CRITIC_SPEC
    from dsagent.agents.feature_engineer import FE_SPEC

    assert CRITIC_SPEC.system_prompt == P.load_agent_prompt("critic")
    assert "Try at most 2 candidate specs" in FE_SPEC.system_prompt
    assert "Writing rules (checked by code" in FE_SPEC.system_prompt  # shared/number_rules.md


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("name: demo\n", "name: demo\nauthor: me\n", "author: Extra inputs are not permitted"),
        ("description: A demonstration playbook.\n", "", "description: Field required"),
        ("applies_to: [critic]", "applies_to: [reporter]", "unknown agent"),
        ("name: demo", "name: other", "equal to the file name"),
        ("n_rows < 2000", "n_row < 2000", "unknown fact 'n_row'"),
        ("n_rows < 2000", "n_rows <", "syntax error"),
        ("n_rows < 2000", "n_rows < 'many'", "cannot be compared"),
        ("n_rows < 2000", "task == ranking", "unknown task"),
        ("n_rows < 2000", "task > regression", "supports only == and !="),
        ("n_rows < 2000", "n_rows", "not a true/false fact"),
        ("n_rows < 2000", "__import__('os').system('x')", "bad trigger"),
        ("n_rows < 2000", "1 < n_rows < 5", "bad trigger"),
        ("n_rows < 2000", "goal_mentions()", "quoted words"),
        ("---\nname", "name", "front matter"),
        ("Be careful.\n", "", "body is empty"),
    ],
)
def test_a_bad_playbook_is_a_clear_error_never_skipped(folder, old, new, message):
    (folder / "situations" / "demo.md").write_text(GOOD.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(P.PlaybookError, match="demo.md") as err:
        P.load_playbooks(folder)
    assert message in str(err.value)


def test_all_bad_files_are_reported_at_once(folder):
    (folder / "situations" / "demo.md").write_text("nothing", encoding="utf-8")
    (folder / "situations" / "notes.txt").write_text("x", encoding="utf-8")
    with pytest.raises(P.PlaybookError) as err:
        P.validate_playbooks(folder)
    assert "demo.md" in str(err.value) and "notes.txt" in str(err.value)


def test_missing_or_unknown_agent_prompts_are_errors(folder):
    (folder / "agents" / "critc.md").write_text("typo", encoding="utf-8")
    with pytest.raises(P.PlaybookError, match="unknown agent prompt"):
        P.validate_playbooks(folder)
    (folder / "agents" / "critc.md").unlink()
    (folder / "agents" / "critic.md").unlink()
    with pytest.raises(P.PlaybookError, match="critic.md"):
        P.validate_playbooks(folder)


def test_unknown_prompt_variable_is_an_error(folder):
    (folder / "agents" / "chat.md").write_text("Hello <<nobody>>", encoding="utf-8")
    with pytest.raises(P.PlaybookError, match="<<nobody>>"):
        P.load_agent_prompt("chat", folder)


@pytest.mark.parametrize(
    ("trigger", "values", "fired"),
    [
        ("imbalance_ratio > 3", {"imbalance_ratio": 32.3}, True),
        ("imbalance_ratio > 3", {"imbalance_ratio": 2.9}, False),
        ("imbalance_ratio > 3", {}, False),  # unknown fact: never fires
        ("not (imbalance_ratio > 3)", {}, False),  # nor does its negation
        ("task == regression", {"task": "regression"}, True),
        ('task in ("binary", "multiclass") and n_rows < 2000', {"task": "binary", "n_rows": 900}, True),
        (
            "has_time_column or n_datetime_columns > 0",
            {"has_time_column": False, "n_datetime_columns": 2},
            True,
        ),
        ("has_time_column or n_rows < 10", {"has_time_column": True}, True),
        ("not has_time_column", {"has_time_column": False}, True),
    ],
)
def test_trigger_evaluation(trigger, values, fired):
    assert P.parse_trigger(trigger).evaluate(facts(**values))[0] is fired


def test_goal_words_match_whole_words_only_and_explain_themselves():
    t = P.parse_trigger('goal_mentions("loan", "hiring")')
    fired, why = t.evaluate(facts("Who will repay a LOAN?"))
    assert fired and why == [('the goal mentions "loan"', None)]
    assert not t.evaluate(facts("predict the loanword count"))[0]


def test_selection_filters_by_agent_and_respects_the_token_cap():
    books = P.load_playbooks()
    f = facts("keep recall high for insurance claims", imbalance_ratio=10.0, task="binary", n_rows=500)
    chosen = P.select_playbooks(books, f, "critic", 10_000)
    names = [s.playbook.name for s in chosen]
    assert names == ["fairness_sensitive_domain", "recall_precision_goal", "imbalanced_data", "small_data"]
    assert all(s.injected and s.reasons for s in chosen)
    assert P.select_playbooks(books, f, "cluster_builder", 10_000) == []
    capped = P.select_playbooks(books, f, "critic", chosen[0].playbook.tokens + 5)
    assert [s.injected for s in capped] == [True, False, False, False]
    assert "token" in capped[1].note
    block = P.playbook_block(capped)
    assert "### fairness_sensitive_domain" in block and "### small_data" not in block
    assert P.playbook_block([]) == ""


def test_orchestrator_yaml_matches_the_built_in_defaults():
    assert load_orchestrator() == OrchestratorConfig()


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"steps": {"modelling": {}}}, "unknown step"),
        ({"steps": {"modeling": {"retries": 3}}}, "Extra inputs"),
        ({"steps": {"modeling": {"fallbacks": ["untuned_model"]}}}, "has no fallback"),
        ({"steps": {"modeling": {"on_exhausted": "skip"}}}, "cannot be skipped"),
        ({"steps": {"final_evaluation": {"max_attempts": 2}}}, "never retried"),
        ({"steps": {"final_evaluation": {"fallbacks": ["autopilot"]}}}, "has no fallback"),
        ({"steps": {"tuning": {"preconditions": ["sunny"]}}}, "preconditions"),
        ({"llm": {"on_provider_failure": "ignore"}}, "on_provider_failure"),
    ],
)
def test_a_bad_orchestrator_config_is_rejected(raw, message):
    with pytest.raises(ValueError, match=message):
        OrchestratorConfig.model_validate(raw)


def test_a_partial_config_keeps_the_other_defaults():
    cfg = OrchestratorConfig.model_validate({"steps": {"tuning": {"fallbacks": []}}})
    assert cfg.policy("tuning").fallbacks == [] and cfg.policy("tuning").on_exhausted == "skip"
    assert cfg.policy("explain").fallbacks == ["autopilot", "permutation_importance"]
