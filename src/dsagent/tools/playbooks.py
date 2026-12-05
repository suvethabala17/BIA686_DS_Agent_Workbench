"""Read-only access to the situational playbooks (``playbooks/situations/``).

The orchestrator already puts the matching playbooks into an agent's task; these tools let an agent see what
exists and read one. They read Markdown files and the run's facts, never data rows, and change nothing except
the run's record of which playbooks were read.
"""

from __future__ import annotations

from pydantic import Field

from dsagent.core.context import ToolContext
from dsagent.core.outputs import ToolInput, ToolOutput, tool
from dsagent.core.playbooks import collect_facts, load_playbooks
from dsagent.core.state import PlaybookLoad
from dsagent.tools.common import Row

PLAYBOOK_TOOLS: tuple[str, ...] = ("list_playbooks", "read_playbook")


class ListPlaybooksInput(ToolInput):
    pass


class PlaybookRow(Row):
    name: str
    description: str
    applies_to: list[str]
    trigger: str
    priority: int
    fires_now: bool  # its trigger is true on what is known about this run
    reasons: list[str] = Field(default_factory=list)


class ListPlaybooksOutput(ToolOutput):
    playbooks: list[PlaybookRow]

    def llm_view(self) -> dict:
        return {
            "output_id": self.output_id,
            "summary": self.summary,
            "playbooks": [
                {"name": p.name, "about": p.description, "fires_now": p.fires_now} for p in self.playbooks
            ],
        }


@tool()
def list_playbooks(ctx: ToolContext, inp: ListPlaybooksInput) -> ListPlaybooksOutput:
    """List the situational playbooks, with whether each one's trigger is true for this run."""
    state = ctx.state
    facts = collect_facts(state, ctx.paths) if state is not None else None
    rows = []
    for b in load_playbooks():
        fired, why = b.trigger.evaluate(facts) if facts is not None else (False, [])
        rows.append(
            PlaybookRow(
                name=b.name,
                description=b.description,
                applies_to=list(b.applies_to),
                trigger=b.trigger.text,
                priority=b.priority,
                fires_now=fired,
                reasons=[t for t, _ in why],
            )
        )
    on = [r.name for r in rows if r.fires_now]
    return ListPlaybooksOutput(
        summary=f"{len(rows)} playbooks; matching this run: {', '.join(on) or 'none'}.", playbooks=rows
    )


class ReadPlaybookInput(ToolInput):
    name: str = Field(description="A playbook name from list_playbooks.")


class ReadPlaybookOutput(ToolOutput):
    name: str
    description: str
    body: str

    def llm_view(self) -> dict:
        return {"output_id": self.output_id, "name": self.name, "playbook": self.body}


@tool()
def read_playbook(ctx: ToolContext, inp: ReadPlaybookInput) -> ReadPlaybookOutput:
    """Read the text of one situational playbook (guidance only; it never overrides tool results)."""
    books = {b.name: b for b in load_playbooks()}
    book = books.get(inp.name)
    if book is None:
        raise ValueError(f"no playbook {inp.name!r}; known: {', '.join(sorted(books))}")
    if ctx.state is not None:
        ctx.state.playbooks.append(
            PlaybookLoad(
                name=book.name,
                agent=ctx.agent or "",
                via="agent_read",
                trigger=book.trigger.text,
                reasons=["the agent asked to read it"],
                tokens=book.tokens,
            )
        )
    return ReadPlaybookOutput(
        summary=f"Playbook {book.name}: {book.description}",
        name=book.name,
        description=book.description,
        body=book.body,
    )
