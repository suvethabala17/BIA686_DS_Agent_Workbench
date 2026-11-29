"""Human-readable names for model families, for display only (the stored family ids never change).

``linear`` is logistic regression on a classification task and linear (ridge) regression on a regression task,
so its display name depends on the task type.
"""

from __future__ import annotations

import re

FAMILY_LABEL: dict[str, str] = {
    "dummy": "Dummy baseline",
    "random_forest": "Random forest",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "hist_gb": "Histogram gradient boosting",
    "catboost": "CatBoost",
}


def family_label(family: str | None, task_type: str | None) -> str:
    """``linear`` -> "Logistic regression" (classification) / "Linear regression" (regression)."""
    if not family:
        return ""
    if family == "linear":
        return "Linear regression" if task_type == "regression" else "Logistic regression"
    return FAMILY_LABEL.get(family, family.replace("_", " ").capitalize())


_FAMILY_WORD = re.compile(
    r"(?<![:\-/._`])\b(linear|random_forest)\b(?![:\-/._`])(?!\s+(?:relationship|trend|effect|association|scale))"
)


def name_families(text: str | None, task_type: str | None) -> str | None:
    """Replace raw family ids in a TOOL-generated sentence ("Selected: linear; linear has the best CV")
    with display names, lower-cased mid-sentence. Leaves other words alone."""
    if not text:
        return text

    def sub(m: re.Match[str]) -> str:
        label = family_label(m.group(1), task_type)
        at_start = m.start() == 0 or text[: m.start()].rstrip().endswith((".", ":", ";", "!", "?"))
        return label if at_start else (label if label[:3].isupper() else label[0].lower() + label[1:])

    return _FAMILY_WORD.sub(sub, text)
