"""Deterministic parsing of performance targets in the user's goal text (no LLM).

"Keep recall above 70%", "precision of at least 0.9", "an F1 score >= 0.6", "catch 80% recall"...
become ``GoalTarget``s in ``RunState.goal.constraints`` when the run is created. The Model Builder then
checks each one with ``threshold_analysis`` on the selected model and the Critic verifies, from that tool's
output, that every target is met or explicitly reported as unmet.

Only LOWER bounds are understood (at least / above / over / >= / no less than, or a plain number). A phrase
with an upper bound ("recall below 50%", "at most 30% precision") is ignored rather than misread. One target
per metric (the first mention). A number without % above 1 is read as a percentage (``recall 85`` -> 0.85);
a value that is still outside (0, 1] is ignored.
"""

from __future__ import annotations

import re

from dsagent.core.state import GoalTarget, UserGoal

_KIND_WORDS = (
    r"recall|sensitivity|true[\s-]positive[\s-]rate|tpr|hit[\s-]rate|precision|positive[\s-]predictive[\s-]value|"
    r"ppv|f1(?:[\s-]?score)?|f[\s-]score|f[\s-]measure"
)
_KIND = rf"\b(?P<kind>{_KIND_WORDS})\b"
_NUM = r"(?P<num>\d+(?:\.\d+)?|\.\d+)\s*(?P<pct>%|percent\b|per\s*cent\b|pct\b)?"
_FWD = re.compile(_KIND + r"(?P<gap>[^\d.;!?\n]{0,40}?)" + _NUM, re.IGNORECASE)
_BACK = re.compile(_NUM + r"(?P<gap>\s*(?:of\s+|in\s+|for\s+)?(?:the\s+)?)" + _KIND, re.IGNORECASE)
_ANY_KIND = re.compile(rf"\b(?:{_KIND_WORDS})\b", re.IGNORECASE)
_UPPER = re.compile(
    r"\b(?:below|under|less\s+than|lower\s+than|at\s+most|no\s+more\s+than|not\s+more\s+than|max(?:imum)?|"
    r"up\s+to|within)\b|<|≤",
    re.IGNORECASE,
)


_SEGMENT = re.compile(
    r"\b(?:segment(?:s|ed|ation|ing)?|cluster(?:s|ed|ing)?|personas?)\b|"
    r"\bgroup(?:ing)?\s+(?:(?:my|the|our|these|all|similar)\s+)?(?:\w+\s+){0,2}?(?:into|by\s+similarity|together)\b|"
    r"\b(?:find|discover|identify)\s+(?:natural\s+|distinct\s+|similar\s+)?(?:\w+\s+)?groups?\b|"
    r"\b(?:types|kinds)\s+of\s+(?:customers?|users?|clients?|patients?|products?)\b",
    re.IGNORECASE,
)
_PREDICT = re.compile(
    r"\b(?:predict\w*|forecast\w*|estimat\w*|classif\w*|which\s+\w+\s+will)\b", re.IGNORECASE
)


def wants_clustering(text: str | None) -> bool:
    """True when the goal asks for groups / segments and not for a prediction. Deterministic (no LLM); only
    consulted when the user named no target."""
    if not text:
        return False
    return bool(_SEGMENT.search(text)) and not _PREDICT.search(text)


def _metric(kind: str) -> str:
    k = re.sub(r"[\s-]+", " ", kind.lower())
    if k in ("recall", "sensitivity", "true positive rate", "tpr", "hit rate"):
        return "recall"
    if k in ("precision", "positive predictive value", "ppv"):
        return "precision"
    return "f1"


def _value(num: str, pct: str | None) -> float | None:
    v = float(num)
    if pct or v > 1:
        v /= 100.0
    return round(v, 4) if 0.0 < v <= 1.0 else None


def parse_goal_targets(text: str | None) -> list[GoalTarget]:
    """Recall / precision / F1 lower-bound targets named in ``text``, in order of first mention."""
    if not text:
        return []
    hits: list[tuple[int, str, float, str]] = []
    for m in _FWD.finditer(text):
        gap = m.group("gap")
        if _UPPER.search(gap) or _ANY_KIND.search(gap):
            continue
        v = _value(m.group("num"), m.group("pct"))
        if v is not None:
            hits.append((m.start(), _metric(m.group("kind")), v, m.group(0).strip()))
    for m in _BACK.finditer(text):
        before = text[max(0, m.start() - 16) : m.start()]
        if _UPPER.search(before):
            continue
        v = _value(m.group("num"), m.group("pct"))
        if v is not None:
            hits.append((m.start(), _metric(m.group("kind")), v, m.group(0).strip()))
    out: dict[str, GoalTarget] = {}
    for _, metric, value, phrase in sorted(hits, key=lambda h: h[0]):
        if metric not in out:
            out[metric] = GoalTarget(metric=metric, min_value=value, text=phrase)  # type: ignore[arg-type]
    return list(out.values())


def with_parsed_targets(goal: UserGoal) -> UserGoal:
    """``goal`` with the targets parsed from its text added to ``constraints`` (idempotent; existing free-text
    constraints are kept, a target already present for a metric is not duplicated)."""
    have = {t.metric for t in goal.targets()}
    new = [t for t in parse_goal_targets(goal.text) if t.metric not in have]
    if new:
        goal.constraints = [*goal.constraints, *new]
    return goal
