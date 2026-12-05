"""Evidence references: ``{{ref:<output_id>.<field>}}`` placeholders resolved from saved tool outputs.

Agents write prose, never numbers. Wherever a number belongs, the agent writes a placeholder such as
``{{ref:single_feature_leakage_screen-013.issues[0].metrics.cv_score}}``. ``resolve_refs`` replaces each one
with the value stored in ``runs/<run_id>/outputs/<output_id>.json`` and FAILS (``RefError``) if the output or
the field does not exist, so a made-up reference can never reach a report.

Field path syntax (applied to the tool's ``output`` document):

- ``name``            a key:            ``summary``, ``n_duplicate_rows``
- ``a.b.c``           nested keys:      ``issues.0.metrics.cv_score``
- ``[3]`` or ``.3``   a list position:  ``issues[0].severity``
- ``[key=value]``     first list element whose ``key`` equals ``value`` (or, for a list-valued key, contains
                      it): ``issues[columns=churn_risk_score].metrics.cv_score``,
                      ``rows[column=age].mutual_info``

A reference must end on a scalar (number, string, bool); lists and objects are rejected.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from dsagent.core.outputs import load_output
from dsagent.core.paths import RunPaths
from dsagent.core.state import EvidenceRef, RunState

PLACEHOLDER_RE = re.compile(
    r"\{\{\s*ref:\s*([A-Za-z_][A-Za-z0-9_]*-\d+)\.([^{}|]+?)\s*(?:\|\s*([A-Za-z0-9_]+)\s*)?\}\}"
)
# Optional display formats: {{ref:<output_id>.<path>|pct}}. Values are stored as fractions (0.018 = 1.8%).
FORMATS: dict[str, str] = {
    "pct": "a fraction shown as a percentage with one decimal: 0.018 -> 1.8%",
    "int": "a number rounded to a whole number: 12.6 -> 13",
    "round2": "a number rounded to two decimals: 0.9312 -> 0.93",
}
_OUTPUT_ID_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*-\d+")
_TOKEN_RE = re.compile(r"\.?([A-Za-z_][A-Za-z0-9_]*)|\.?\[(\d+)\]|\[([^\]=]+)=([^\]]*)\]|\.(\d+)")
_BARE_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])\d+(?:[.,]\d+)*%?")


class RefError(ValueError):
    """A reference points at a tool output or field that does not exist (or is not a scalar)."""


@dataclass(frozen=True)
class Ref:
    output_id: str
    field: str
    fmt: str | None = None  # one of FORMATS, or None for the default format

    @property
    def text(self) -> str:
        suffix = f"|{self.fmt}" if self.fmt else ""
        return f"{{{{ref:{self.output_id}.{self.field}{suffix}}}}}"


def _ref_from_match(m: re.Match[str]) -> Ref:
    return Ref(m.group(1), m.group(2).strip(), m.group(3))


def extract_refs(text: str) -> list[Ref]:
    """Every placeholder in ``text``, in order."""
    return [_ref_from_match(m) for m in PLACEHOLDER_RE.finditer(text)]


def _parse_path(field: str) -> list[tuple[str, Any]]:
    tokens: list[tuple[str, Any]] = []
    pos = 0
    while pos < len(field):
        m = _TOKEN_RE.match(field, pos)
        if not m or m.end() == pos:
            raise RefError(f"cannot parse field path {field!r} at {field[pos:]!r}")
        if m.group(1) is not None:
            tokens.append(("key", m.group(1)))
        elif m.group(2) is not None or m.group(5) is not None:
            tokens.append(("index", int(m.group(2) or m.group(5))))
        else:
            tokens.append(("filter", (m.group(3).strip(), m.group(4).strip())))
        pos = m.end()
    if not tokens:
        raise RefError("empty field path")
    return tokens


def _walk(root: Any, field: str) -> Any:
    cur = root
    for kind, tok in _parse_path(field):
        if kind == "key":
            if not isinstance(cur, dict) or tok not in cur:
                have = sorted(cur)[:12] if isinstance(cur, dict) else type(cur).__name__
                raise RefError(f"no field {tok!r} (available: {have})")
            cur = cur[tok]
        elif kind == "index":
            if not isinstance(cur, list) or not -len(cur) <= tok < len(cur):
                size = len(cur) if isinstance(cur, list) else "not a list"
                raise RefError(f"index {tok} out of range ({size})")
            cur = cur[tok]
        else:
            key, value = tok
            if not isinstance(cur, list):
                raise RefError(f"[{key}={value}] needs a list")
            hit = next(
                (
                    el
                    for el in cur
                    if isinstance(el, dict)
                    and (
                        value in [str(v) for v in el[key]]
                        if isinstance(el.get(key), list)
                        else str(el.get(key)) == value
                    )
                ),
                None,
            )
            if hit is None:
                raise RefError(f"no list element with {key}={value}")
            cur = hit
    return cur


def format_value(value: Any) -> str:
    """Deterministic text for a scalar (floats to 4 significant digits; large numbers with separators)."""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:,.0f}" if abs(value) >= 1e4 else f"{value:.4g}"
    return str(value)


def format_with(value: Any, fmt: str | None) -> str:
    """``format_value`` with an optional display format (``pct`` | ``int`` | ``round2``).

    Raises ``RefError`` for an unknown format or a non-numeric value."""
    if fmt is None:
        return format_value(value)
    if fmt not in FORMATS:
        raise RefError(f"unknown format {fmt!r} (use one of: {', '.join(FORMATS)})")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RefError(f"format |{fmt} needs a number, got {type(value).__name__} {value!r}")
    if fmt == "pct":
        return f"{value * 100:.1f}%"
    if fmt == "int":
        return f"{round(value):d}"
    text = f"{value:.2f}"
    if value and float(text) == 0:  # a small non-zero number must not read as nothing (e.g. a standard error)
        return f"{value:.2g}"
    return text


class RefResolver:
    """Resolves references against a run's saved tool outputs (read once, cached)."""

    def __init__(self, paths: RunPaths, state: RunState | None = None) -> None:
        self.paths, self.state = paths, state
        self._docs: dict[str, dict[str, Any]] = {}

    def _doc(self, output_id: str) -> dict[str, Any]:
        if self.state is not None:
            rec = next((r for r in self.state.tool_calls if r.output_id == output_id), None)
            if rec is None:
                raise RefError(f"no tool output {output_id!r} in this run")
            if not rec.ok:
                raise RefError(f"tool output {output_id!r} is a failed call and has no data")
        if output_id not in self._docs:
            try:
                self._docs[output_id] = load_output(self.paths, output_id)
            except FileNotFoundError:
                raise RefError(f"no tool output {output_id!r} in this run") from None
        return self._docs[output_id]

    def value(self, ref: Ref | EvidenceRef, scalar: bool = True) -> Any:
        """The raw value a reference points at. Raises ``RefError`` if it does not exist, or (with
        ``scalar=True``, the default used by placeholders) if it is not a single value. Evidence references
        may point at a list or object (``scalar=False``)."""
        field = ref.field
        doc = self._doc(ref.output_id)
        out = doc.get("output")
        if out is None:
            raise RefError(f"tool output {ref.output_id!r} has no data")
        try:
            val = _walk(out, field)
        except RefError as exc:
            raise RefError(f"{ref.output_id}.{field}: {exc}") from None
        if scalar and isinstance(val, (dict, list)):
            raise RefError(f"{ref.output_id}.{field}: points at a {type(val).__name__}, not a single value")
        return val

    def check(self, text: str) -> list[str]:
        """Problems with the placeholders in ``text`` (empty list when every one resolves)."""
        problems = []
        for ref in extract_refs(text):
            try:
                format_with(self.value(ref), ref.fmt)
            except RefError as exc:
                problems.append(str(exc))
        return problems

    def resolve(self, text: str, display: Callable[[Ref, str], str] | None = None) -> str:
        """Replace every placeholder by its value; raise ``RefError`` listing all unresolvable ones.

        ``display(ref, formatted)`` may restyle a resolved value for presentation (e.g. a model family id shown
        as its display name); it never changes which value is read."""
        problems = self.check(text)
        if problems:
            raise RefError("Unresolvable reference(s): " + "; ".join(problems))

        def one(m: re.Match[str]) -> str:
            r = _ref_from_match(m)
            s = format_with(self.value(r), r.fmt)
            return display(r, s) if display else s

        return PLACEHOLDER_RE.sub(one, text)


def resolve_refs(text: str, paths: RunPaths, state: RunState | None = None) -> str:
    """Resolve ``{{ref:<output_id>.<field>}}`` placeholders from the run's saved tool outputs.

    Fails with ``RefError`` if any referenced output or field does not exist. With ``state`` given, the output
    must also be a successful call recorded in ``state.tool_calls``.
    """
    return RefResolver(paths, state).resolve(text)


_IDENTIFIER_WITH_DIGITS_RE = re.compile(
    r"\b\d+_[A-Za-z][A-Za-z0-9_]*"
)  # e.g. 2024_sales (letter-first ones are
# already ignored by the number pattern's lookbehind)


def find_bare_numbers(text: str, known_names: list[str] | None = None) -> list[str]:
    """Numbers written directly in prose.

    Column / feature names are NOT numbers and may appear as plain text, even when they contain digits:
    anything in ``known_names`` is ignored, and so are identifier-like tokens (``age_2024``, ``x2``,
    ``2024_sales``). Placeholders and output ids are ignored too. Everything else that looks like a number
    (``0.93``, ``12``, ``45%``) is reported: the author must write it as a ``{{ref:...}}`` placeholder.
    """
    cleaned = PLACEHOLDER_RE.sub(" ", text)
    for name in sorted(known_names or [], key=len, reverse=True):
        if any(ch.isdigit() for ch in name):
            cleaned = cleaned.replace(name, " ")
    cleaned = _OUTPUT_ID_RE.sub(" ", cleaned)
    cleaned = _IDENTIFIER_WITH_DIGITS_RE.sub(" ", cleaned)
    return [m.group(0) for m in _BARE_NUMBER_RE.finditer(cleaned)]
