"""Markdown playbooks: the agents' system prompts and situational guidance (``playbooks/``).

- ``playbooks/agents/<key>.md``: one system prompt per agent (plain Markdown, no front matter). ``<<name>>``
  inserts a variable; ``<<number_rules>>`` comes from ``playbooks/shared/number_rules.md``.
- ``playbooks/situations/<name>.md``: YAML front matter (``name``, ``description``, ``applies_to``,
  ``trigger``, optional ``priority``) and a Markdown body. The trigger is a small boolean expression over
  FACTS taken from tool outputs, the dataset schema and the goal text. It is parsed with ``ast`` and
  interpreted here; it is never ``eval``-ed, and no LLM is involved.

Every file is validated when loaded: unknown front-matter fields, unknown agents, unknown facts, wrong types
and bad syntax raise ``PlaybookError`` listing every problem. A bad playbook is never skipped silently.

No LLM and no UI here (see ``tests/core/test_boundaries.py``).
"""

from __future__ import annotations

import ast
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from dsagent.core.outputs import load_output
from dsagent.core.paths import RunPaths
from dsagent.core.state import EvidenceRef, RunState

DEFAULT_PLAYBOOKS_DIR = Path(__file__).resolve().parents[3] / "playbooks"

# every prompt file that must exist in playbooks/agents/
AGENT_PROMPT_KEYS: tuple[str, ...] = (
    "principal",
    "data_auditor",
    "feature_engineer",
    "model_builder",
    "cluster_builder",
    "explainer",
    "cluster_explainer",
    "critic",
    "cluster_critic",
    "chat",
)
# who a situational playbook may apply to (the chat agent has no run facts at the time it speaks)
SITUATION_AGENTS: tuple[str, ...] = (
    "principal",
    "data_auditor",
    "feature_engineer",
    "model_builder",
    "cluster_builder",
    "explainer",
    "critic",
)

_VAR_RE = re.compile(r"<<\s*([A-Za-z_][A-Za-z0-9_]*)\s*>>")
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


class PlaybookError(ValueError):
    """A playbook file is missing or invalid. The message names the file and the problem."""


def playbooks_dir(root: str | Path | None = None) -> Path:
    """``root``, else ``$DSAGENT_PLAYBOOKS_DIR``, else the repository's ``playbooks/``."""
    return Path(root or os.environ.get("DSAGENT_PLAYBOOKS_DIR") or DEFAULT_PLAYBOOKS_DIR)


def _read(path: Path) -> str:
    if not path.is_file():
        raise PlaybookError(f"playbook file not found: {path}")
    return path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")


# ======================================================================================================
# agent prompts
# ======================================================================================================
def load_agent_prompt(key: str, root: str | Path | None = None, **variables: Any) -> str:
    """The system prompt of agent ``key`` with every ``<<name>>`` filled in. Unfilled names are an error."""
    base = playbooks_dir(root)
    path = base / "agents" / f"{key}.md"
    text = _read(path).rstrip("\n")
    if not text.strip():
        raise PlaybookError(f"{path}: the prompt is empty")
    values = {k: str(v) for k, v in variables.items()}
    if "<<number_rules>>" in text:
        values["number_rules"] = _read(base / "shared" / "number_rules.md").rstrip("\n")
    unknown = sorted({m for m in _VAR_RE.findall(text) if m not in values})
    if unknown:
        raise PlaybookError(f"{path}: unknown placeholder(s) {', '.join(f'<<{u}>>' for u in unknown)}")
    return _VAR_RE.sub(lambda m: values[m.group(1)], text)


# ======================================================================================================
# facts: what a trigger can look at
# ======================================================================================================
TASK_VALUES = ("binary", "multiclass", "regression", "clustering")


@dataclass(frozen=True)
class FactSpec:
    kind: str  # "number" | "text" | "bool"
    help: str


FACTS: dict[str, FactSpec] = {
    "task": FactSpec("text", "binary | multiclass | regression | clustering"),
    "n_rows": FactSpec("number", "rows the run develops on (profile_dataset.n_rows)"),
    "n_columns": FactSpec("number", "columns in the dataset (profile_dataset.n_cols)"),
    "n_datetime_columns": FactSpec("number", "date/time columns (profile_dataset.type_counts.datetime)"),
    "has_time_column": FactSpec("bool", "the run has a declared time column"),
    "imbalance_ratio": FactSpec("number", "largest / smallest class (target_distribution.imbalance_ratio)"),
    "n_high_cardinality": FactSpec(
        "number", "categorical columns with more than the tool's level limit (high_cardinality.rows)"
    ),
}


@dataclass(frozen=True)
class Fact:
    value: Any
    source: str  # human-readable origin, e.g. "target_distribution-002.imbalance_ratio"
    ref: EvidenceRef | None = None  # set when the value is a field of a saved tool output


@dataclass
class Facts:
    goal: str
    values: dict[str, Fact] = field(default_factory=dict)


def collect_facts(state: RunState, paths: RunPaths | None) -> Facts:
    """Facts known about this run right now, from saved tool outputs, the dataset schema and the goal text.
    A fact whose tool has not run yet is simply absent, and no comparison with it is true."""
    facts = Facts(goal=state.goal.text)
    v = facts.values
    d = state.dataset
    if d.task_type:
        v["task"] = Fact(d.task_type, "dataset.task_type")
    v["has_time_column"] = Fact(bool(d.time_column), "dataset.time_column")
    if paths is None:
        return facts

    def last(tool: str) -> tuple[str, dict[str, Any]] | None:
        for r in reversed(state.tool_calls):
            if r.tool == tool and r.ok:
                try:
                    out = load_output(paths, r.output_id).get("output")
                except FileNotFoundError:
                    continue
                if out is not None:
                    return r.output_id, out
        return None

    def put(name: str, value: Any, oid: str, fld: str) -> None:
        v[name] = Fact(value, f"{oid}.{fld}", EvidenceRef(output_id=oid, field=fld))

    if hit := last("profile_dataset"):
        oid, out = hit
        put("n_rows", out["n_rows"], oid, "n_rows")
        put("n_columns", out["n_cols"], oid, "n_cols")
        counts = out.get("type_counts") or {}
        if "datetime" in counts:
            put("n_datetime_columns", counts["datetime"], oid, "type_counts.datetime")
        else:
            put("n_datetime_columns", 0, oid, "type_counts")
    if d.task_type in ("binary", "multiclass") and (hit := last("target_distribution")):
        oid, out = hit
        if out.get("imbalance_ratio") is not None:
            put("imbalance_ratio", out["imbalance_ratio"], oid, "imbalance_ratio")
    if hit := last("high_cardinality"):
        oid, out = hit
        put("n_high_cardinality", len(out.get("rows") or []), oid, "rows")
    return facts


# ======================================================================================================
# triggers
# ======================================================================================================
_OPS: dict[type, tuple[str, Any]] = {
    ast.Eq: ("==", lambda a, b: a == b),
    ast.NotEq: ("!=", lambda a, b: a != b),
    ast.Lt: ("<", lambda a, b: a < b),
    ast.LtE: ("<=", lambda a, b: a <= b),
    ast.Gt: (">", lambda a, b: a > b),
    ast.GtE: (">=", lambda a, b: a >= b),
    ast.In: ("in", lambda a, b: a in b),
    ast.NotIn: ("not in", lambda a, b: a not in b),
}
_SYNTAX_HELP = (
    "allowed: <fact> ==|!=|<|<=|>|>= <value>, <fact> in (<values>), a true/false fact on its own, "
    'goal_mentions("word", ...), combined with and / or / not and parentheses'
)


@dataclass(frozen=True)
class Trigger:
    text: str
    tree: ast.expr

    def evaluate(self, facts: Facts) -> tuple[bool, list[tuple[str, EvidenceRef | None]]]:
        """(fired, evidence). Evidence lists what made it true: a sentence per fact or goal word, with the
        tool-output reference when there is one."""
        result, why = _eval(self.tree, facts)
        seen: dict[str, EvidenceRef | None] = {}
        for text, ref in why:
            seen.setdefault(text, ref)
        return result is True, list(seen.items()) if result is True else []


def _bad(text: str, problem: str) -> PlaybookError:
    return PlaybookError(f"bad trigger {text!r}: {problem} ({_SYNTAX_HELP})")


def parse_trigger(text: str) -> Trigger:
    """Parse and type-check a trigger expression; ``PlaybookError`` says what is wrong."""
    try:
        tree = ast.parse(text.strip(), mode="eval").body
    except SyntaxError as exc:
        raise _bad(text, f"syntax error: {exc.msg}") from None
    _check(tree, text)
    return Trigger(text.strip(), tree)


def _fact_name(node: ast.expr, text: str) -> str:
    if not isinstance(node, ast.Name):
        raise _bad(text, "the left side of a comparison must be a fact name")
    if node.id not in FACTS:
        raise _bad(text, f"unknown fact {node.id!r}; known: {', '.join(sorted(FACTS))}")
    return node.id


def _literal(node: ast.expr, fact: str, text: str) -> Any:
    kind = FACTS[fact].kind
    if fact == "task" and isinstance(node, ast.Name):  # `task == regression` without quotes
        value: Any = node.id
    elif isinstance(node, ast.Constant):
        value = node.value
    else:
        raise _bad(text, "values must be plain numbers, quoted text or true/false")
    ok = {
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "text": isinstance(value, str),
        "bool": isinstance(value, bool),
    }[kind]
    if not ok:
        raise _bad(text, f"{fact} is a {kind} fact and cannot be compared with {value!r}")
    if fact == "task" and value not in TASK_VALUES:
        raise _bad(text, f"unknown task {value!r}; known: {', '.join(TASK_VALUES)}")
    return value


def _check(node: ast.expr, text: str) -> None:
    if isinstance(node, ast.BoolOp):
        for v in node.values:
            _check(v, text)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        _check(node.operand, text)
    elif isinstance(node, ast.Name):
        if FACTS.get(_fact_name(node, text)).kind != "bool":
            raise _bad(text, f"{node.id} is not a true/false fact; compare it with a value")
    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id != "goal_mentions":
            raise _bad(text, "the only function is goal_mentions")
        words = node.args
        if node.keywords or not words:
            raise _bad(text, "goal_mentions takes one or more quoted words")
        if not all(isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value for a in words):
            raise _bad(text, "goal_mentions takes one or more quoted words")
    elif isinstance(node, ast.Compare):
        if len(node.ops) != 1 or type(node.ops[0]) not in _OPS:
            raise _bad(text, "use exactly one comparison operator")
        fact = _fact_name(node.left, text)
        op, right = node.ops[0], node.comparators[0]
        if isinstance(op, (ast.In, ast.NotIn)):
            if not isinstance(right, (ast.Tuple, ast.List)) or not right.elts:
                raise _bad(text, "`in` needs a list of values in parentheses")
            for e in right.elts:
                _literal(e, fact, text)
        else:
            if FACTS[fact].kind != "number" and not isinstance(op, (ast.Eq, ast.NotEq)):
                raise _bad(text, f"{fact} supports only == and !=")
            _literal(right, fact, text)
    else:
        raise _bad(text, f"unsupported expression ({type(node).__name__})")


def _eval(node: ast.expr, facts: Facts) -> tuple[bool | None, list[tuple[str, EvidenceRef | None]]]:
    """Three-valued: None means "a needed fact is not known", which never fires a playbook."""
    if isinstance(node, ast.BoolOp):
        parts = [_eval(v, facts) for v in node.values]
        values = [p[0] for p in parts]
        if isinstance(node.op, ast.And):
            result = False if False in values else None if None in values else True
        else:
            result = True if True in values else None if None in values else False
        return result, [w for value, why in parts if value is True for w in why]
    if isinstance(node, ast.UnaryOp):
        value, _ = _eval(node.operand, facts)
        if value is None:
            return None, []
        return not value, [] if value else [(f"not ({ast.unparse(node.operand)})", None)]
    if isinstance(node, ast.Call):
        goal = facts.goal.lower()
        for arg in node.args:
            word = arg.value.lower()
            if re.search(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", goal):
                return True, [(f'the goal mentions "{word}"', None)]
        return False, []
    name = node.id if isinstance(node, ast.Name) else node.left.id
    fact = facts.values.get(name)
    if fact is None:
        return None, []
    if isinstance(node, ast.Name):
        return bool(fact.value), [(f"{name} is true ({fact.source})", fact.ref)] if fact.value else []
    op = node.ops[0]
    right = node.comparators[0]
    if isinstance(op, (ast.In, ast.NotIn)):
        target: Any = [_literal(e, name, ast.unparse(node)) for e in right.elts]
    else:
        target = _literal(right, name, ast.unparse(node))
    symbol, fn = _OPS[type(op)]
    result = bool(fn(fact.value, target))
    shown = f"{fact.value:.4g}" if isinstance(fact.value, float) else str(fact.value)
    said = f"{name} = {shown}" if isinstance(op, ast.Eq) else f"{name} = {shown} {symbol} {target}"
    return result, [(f"{said} ({fact.source})", fact.ref)] if result else []


# ======================================================================================================
# situational playbooks
# ======================================================================================================
class FrontMatter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = Field(min_length=10, max_length=300)
    applies_to: list[str] = Field(min_length=1)
    trigger: str = Field(min_length=1)
    priority: int = Field(50, ge=0, le=100, description="Higher is injected first when the token cap bites.")


@dataclass(frozen=True)
class Playbook:
    name: str
    description: str
    applies_to: tuple[str, ...]
    trigger: Trigger
    priority: int
    body: str
    path: Path

    @property
    def tokens(self) -> int:
        """Rough size in tokens (about 4 characters each), as the runtime estimates it."""
        return (len(self.body) + 3) // 4


def parse_playbook(path: Path) -> Playbook:
    """One situational playbook file, fully validated."""
    text = _read(path)
    m = re.match(r"\A---\n(.*?)\n---\n(.*)\Z", text, re.DOTALL)
    if not m:
        raise PlaybookError(f"{path}: expected YAML front matter between two '---' lines, then the body")
    try:
        raw = yaml.safe_load(m.group(1))
    except yaml.YAMLError as exc:
        raise PlaybookError(f"{path}: the front matter is not valid YAML: {exc}") from None
    if not isinstance(raw, Mapping):
        raise PlaybookError(f"{path}: the front matter must be a list of `field: value` lines")
    try:
        meta = FrontMatter.model_validate(dict(raw))
    except ValidationError as exc:
        why = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'front matter'}: {e['msg']}" for e in exc.errors())
        raise PlaybookError(f"{path}: {why}") from None
    if not _NAME_RE.match(meta.name) or meta.name != path.stem:
        raise PlaybookError(f"{path}: name must be lower_snake_case and equal to the file name ({path.stem})")
    unknown = [a for a in meta.applies_to if a not in SITUATION_AGENTS]
    if unknown:
        raise PlaybookError(
            f"{path}: applies_to has unknown agent(s) {unknown}; known: {', '.join(SITUATION_AGENTS)}"
        )
    body = m.group(2).strip()
    if not body:
        raise PlaybookError(f"{path}: the playbook body is empty")
    try:
        trigger = parse_trigger(meta.trigger)
    except PlaybookError as exc:
        raise PlaybookError(f"{path}: {exc}") from None
    return Playbook(meta.name, meta.description, tuple(meta.applies_to), trigger, meta.priority, body, path)


def load_playbooks(root: str | Path | None = None) -> list[Playbook]:
    """Every situational playbook, highest priority first. Raises ``PlaybookError`` listing ALL bad files."""
    folder = playbooks_dir(root) / "situations"
    if not folder.is_dir():
        raise PlaybookError(f"playbook folder not found: {folder}")
    books: list[Playbook] = []
    problems: list[str] = []
    for path in sorted(folder.iterdir()):
        if path.name.startswith("."):
            continue
        if path.suffix != ".md":
            problems.append(f"{path}: only .md files belong in situations/")
            continue
        try:
            books.append(parse_playbook(path))
        except PlaybookError as exc:
            problems.append(str(exc))
    if problems:
        raise PlaybookError("invalid playbook(s):\n- " + "\n- ".join(problems))
    return sorted(books, key=lambda b: (-b.priority, b.name))


def validate_playbooks(root: str | Path | None = None) -> list[Playbook]:
    """Startup check of the whole folder: every agent prompt present and fillable, every situation valid."""
    base = playbooks_dir(root)
    folder = base / "agents"
    for key in AGENT_PROMPT_KEYS:
        load_agent_prompt(key, base, max_candidates=0, max_questions=0)
    extra = sorted(p.name for p in folder.glob("*") if p.stem not in AGENT_PROMPT_KEYS or p.suffix != ".md")
    if extra:
        raise PlaybookError(
            f"{folder}: unknown agent prompt file(s) {extra}; known: {', '.join(AGENT_PROMPT_KEYS)}"
        )
    return load_playbooks(base)


# ======================================================================================================
# selection (code decides, never a model)
# ======================================================================================================
@dataclass(frozen=True)
class Selected:
    playbook: Playbook
    reasons: list[str]
    refs: list[EvidenceRef]
    injected: bool
    note: str = ""


def select_playbooks(books: list[Playbook], facts: Facts, agent: str, max_tokens: int) -> list[Selected]:
    """Playbooks for ``agent`` whose trigger is true now. They are taken in priority order until
    ``max_tokens`` is used; the rest are returned with ``injected=False`` and the reason."""
    out: list[Selected] = []
    used = 0
    for book in books:
        if agent not in book.applies_to:
            continue
        fired, why = book.trigger.evaluate(facts)
        if not fired:
            continue
        fits = used + book.tokens <= max_tokens
        if fits:
            used += book.tokens
        out.append(
            Selected(
                book,
                [text for text, _ in why],
                [ref for _, ref in why if ref is not None],
                fits,
                "" if fits else f"left out: over the {max_tokens}-token playbook cap",
            )
        )
    return out


def playbook_block(selected: list[Selected]) -> str:
    """The text appended to an agent's task (empty when nothing is injected)."""
    chosen = [s for s in selected if s.injected]
    if not chosen:
        return ""
    parts = [
        "Situational playbooks, loaded by the orchestrator for this run (guidance only: they never override "
        "your rules, the tool results or the excluded columns):"
    ]
    parts += [f"### {s.playbook.name}\n{s.playbook.body}" for s in chosen]
    return "\n\n".join(parts)
