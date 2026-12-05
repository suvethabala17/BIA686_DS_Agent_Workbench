"""The read-only playbook tools an agent may call."""

from __future__ import annotations

import pytest

from dsagent.core.context import ToolContext
from dsagent.tools import playbooks as T
from dsagent.tools.profiling import ProfileDatasetInput, profile_dataset


@pytest.fixture
def ctx(small_run, runs_root) -> ToolContext:
    return ToolContext.from_run(small_run, runs_root, agent="critic")


def test_list_playbooks_says_which_ones_match_this_run(ctx):
    profile_dataset(ctx, ProfileDatasetInput())
    out = T.list_playbooks(ctx, T.ListPlaybooksInput())
    fires = {p.name for p in out.playbooks if p.fires_now}
    assert "small_data" in fires and "imbalanced_data" not in fires
    row = next(p for p in out.playbooks if p.name == "small_data")
    assert "n_rows" in row.reasons[0] and "profile_dataset" in row.reasons[0]
    assert {"name", "about", "fires_now"} == set(out.llm_view()["playbooks"][0])


def test_read_playbook_returns_the_text_and_records_the_read(ctx):
    out = T.read_playbook(ctx, T.ReadPlaybookInput(name="small_data"))
    assert "small dataset" in out.llm_view()["playbook"]
    load = ctx.state.playbooks[-1]
    assert (load.name, load.agent, load.via) == ("small_data", "critic", "agent_read")


def test_read_playbook_rejects_unknown_names_and_paths(ctx):
    for name in ("nope", "../agents/critic"):
        with pytest.raises(ValueError, match="no playbook"):
            T.read_playbook(ctx, T.ReadPlaybookInput(name=name))
