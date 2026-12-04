"""Plain-English explanations for the dashboard: deterministic templates, no LLM.

Every function takes numbers that came from tool outputs and puts them into a sentence meant for someone who is
NOT a data scientist. When a number is missing the sentence falls back to a general definition (without any
number) or the function returns ``None``; nothing here invents a value, and nothing here calculates one (it only
formats and compares numbers a tool already produced).
"""

from __future__ import annotations

from typing import Any

FAMILY_PLAIN = {
    "linear": "a linear model (a weighted sum of the inputs)",
    "logistic_regression": "logistic regression (a weighted sum of the inputs turned into a probability)",
    "linear_regression": "linear regression (a weighted sum of the inputs)",
    "random_forest": "a random forest (many decision trees voting)",
    "lightgbm": "LightGBM (boosted decision trees)",
    "xgboost": "XGBoost (boosted decision trees)",
    "dummy": "the do-nothing baseline",
}
PARAM_PLAIN = {
    "n_estimators": "trees",
    "max_depth": "tree depth",
    "num_leaves": "leaves per tree",
}
METRIC_NAME = {
    "roc_auc": "AUC",
    "pr_auc": "average precision",
    "f1": "F1",
    "macro_f1": "macro F1",
    "accuracy": "accuracy",
    "log_loss": "log loss",
    "rmse": "RMSE",
    "mae": "MAE",
    "r2": "R²",
}


def family_plain(family: str | None, task: str | None = None) -> str:
    """Everyday description of a model family; ``linear`` is logistic or linear regression by task."""
    if family == "linear" and task:
        family = "linear_regression" if task == "regression" else "logistic_regression"
    return FAMILY_PLAIN.get(family or "", family or "")


def goal_check_tip(rows: list[Any]) -> str:
    """One sentence per user-stated target, from ``goal_target_status`` (tool numbers only)."""
    base = (
        "Your goal named a target. The model gives every row a probability, and a threshold decides which rows get "
        "flagged. We checked, on practice tests of the training data, whether some threshold reaches your target."
    )
    lines = []
    for g in rows:
        if g.status == "met" and g.threshold is not None:
            extra = (
                f"; about {_pct(g.precision)} of the flagged rows are real cases"
                if g.metric == "recall" and g.precision is not None
                else f"; that still finds {_pct(g.recall)} of all real cases"
                if g.metric == "precision" and g.recall is not None
                else ""
            )
            lines.append(f"To reach {g.label}, flag every row scoring {g.threshold:.2f} or higher{extra}.")
        else:
            lines.append(f"{g.text}.")
    return base + " " + " ".join(lines)


def metric_name(metric: str | None) -> str:
    return METRIC_NAME.get(metric or "", metric or "score")


def _num(x: Any, nd: int = 3) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def _pct(x: Any) -> str:
    return "—" if x is None else f"{x:.0%}"


def metric_plain(
    metric: str | None,
    value: float | None,
    *,
    target: str | None = None,
    positive: str | None = None,
    prevalence: float | None = None,
) -> str | None:
    """One or two sentences that say what a metric value means. A general definition when ``value`` is None."""
    t = target or "the outcome"
    pos = f"{t} = {positive}" if positive is not None and target else "the positive case"
    v = value
    if metric == "roc_auc":
        head = f"AUC {_num(v, 2)}: " if v is not None else "AUC: "
        tail = f" {_pct(v)} of the time" if v is not None else " most of the time when it works well"
        return (
            f"{head}if you pick one row where {pos} and one where it isn't, the model scores the {pos} row higher"
            f"{tail}. 50% is a coin flip; 100% is perfect."
        )
    if metric == "pr_auc":
        base = f" Guessing would score about {_num(prevalence, 2)}." if prevalence is not None else ""
        return (
            f"Average precision{' ' + _num(v, 2) if v is not None else ''}: how many of the model's top picks are "
            f"real {pos} cases, while still finding most of them. 1.0 is perfect." + base
        )
    if metric in ("f1", "macro_f1"):
        return (
            f"F1{' ' + _num(v, 2) if v is not None else ''}: one number that balances false alarms and missed "
            "cases. 1.0 is perfect, 0 is useless."
            + (" It is averaged over every class equally." if metric == "macro_f1" else "")
        )
    if metric == "accuracy":
        return f"Accuracy{' ' + _pct(v) if v is not None else ''}: the share of rows the model got right."
    if metric == "log_loss":
        return (
            f"Log loss{' ' + _num(v, 3) if v is not None else ''}: penalizes confident wrong answers. "
            "Lower is better; 0 is perfect."
        )
    if metric == "rmse":
        return (
            f"RMSE{' ' + format(v, ',.4g') if v is not None else ''}: a typical size of the model's miss, in the "
            f"same units as {t}. Lower is better."
        )
    if metric == "mae":
        return (
            f"MAE{' ' + format(v, ',.4g') if v is not None else ''}: on average the prediction misses {t} by "
            "this much, in the same units. Lower is better."
        )
    if metric == "r2":
        return (
            f"R²{' ' + _num(v, 2) if v is not None else ''}: the share of the ups and downs in {t} that the "
            "model explains. 1.0 is perfect; 0 is no better than guessing the average."
        )
    return None


# ---- KPI cards ---------------------------------------------------------------------------------------------
def champion_tip(
    family: str | None,
    metric: str | None,
    cv: float | None,
    test: float | None,
    n_test: int | None,
    within_noise: bool | None,
    *,
    target: str | None,
    positive: str | None,
    prevalence: float | None,
    task: str | None = None,
) -> str:
    if family is None:
        return "The champion is the model that scored best in practice tests. It appears here once the Model Builder has finished."
    name = metric_name(metric)
    fp = family_plain(family, task)
    parts = [f"{fp[0].upper() + fp[1:]} scored best."]
    if cv is not None:
        fmt = (lambda x: format(x, ",.4g")) if metric in ("rmse", "mae") else (lambda x: f"{x:.3f}")
        parts.append(f"In practice tests on the training data (cross-validation) it got {name} {fmt(cv)}.")
        if test is not None:
            parts.append(
                f"On {n_test if n_test else 'the'} held-out rows it had never seen it got {fmt(test)}."
                + (
                    " The two are close, so the result looks trustworthy."
                    if within_noise
                    else " They differ by more than normal variation, so treat the result with caution."
                    if within_noise is not None
                    else ""
                )
            )
    mp = metric_plain(
        metric, test if test is not None else cv, target=target, positive=positive, prevalence=prevalence
    )
    return " ".join(parts) + (" " + mp if mp else "")


def leakage_tip(blocked: list[dict[str, Any]], n_features: int | None, target: str | None) -> str:
    base = (
        "Leakage means a column secretly contains the answer (for example something recorded after the outcome "
        "happened), so the model looks brilliant in testing and then fails in real use."
    )
    if not blocked:
        return base + " No column looked suspicious, so none was blocked."
    names = ", ".join(b["column"] for b in blocked[:4]) + (
        f" (+{len(blocked) - 4} more)" if len(blocked) > 4 else ""
    )
    first = next((b for b in blocked if b.get("screen_score") is not None), None)
    why = (
        f" On its own, {first['column']} scores {metric_name(first.get('screen_metric'))} {first['screen_score']:.2f} "
        f"at predicting {target or 'the target'} (pure chance is {_num(first.get('screen_chance'), 2)}), which is too good to be true."
        if first
        else ""
    )
    return f"{base} {len(blocked)} column{'s' if len(blocked) != 1 else ''} blocked before modeling: {names}.{why}"


def features_tip(tested: int, kept: int, gain: float | None, metric: str | None) -> str:
    base = (
        "Feature engineering tries new combinations of columns (ratios, logs, dates...). An idea is kept only if it "
        "beats the plain version by more than random noise."
    )
    if not tested:
        return base + " Only the plain feature set was used."
    if not kept:
        return f"{base} {tested} idea{'s' if tested != 1 else ''} tried; no new idea beat the plain features, so the plain set was kept."
    g = (
        f" The kept idea improved {metric_name(metric)} by {abs(gain):.4f}."
        if kept and gain is not None
        else ""
    )
    return (
        f"{base} {tested} idea{'s' if tested != 1 else ''} tried, {kept} kept, {tested - kept} rejected.{g}"
    )


def critic_tip(
    passed: int | None,
    total: int | None,
    signoff: bool,
    brier: float | None,
    brier_ref: float | None,
    verdict: str | None,
) -> str:
    base = "The Critic is the reviewer: it re-checks the work for leakage, honest testing and unsupported claims."
    if not total:
        return base + " Its verdict appears once the review has run."
    s = f" {passed} of {total} checks passed and it {'signed off' if signoff else 'did not sign off'}."
    b = ""
    if brier is not None:
        b = (
            f" Brier score {brier:.3f} measures how honest the predicted probabilities are: 0 is perfect, "
            f"{_num(brier_ref)} is what always guessing the overall rate gets."
            + (f" Verdict: {verdict.replace('_', ' ')}." if verdict else "")
        )
    return base + s + b


# ---- charts -------------------------------------------------------------------------------------------------
def shap_tip(top_feature: str | None, top_share: float | None, top3: float | None, n_rows: int | None) -> str:
    base = (
        "Each bar is how strongly one input moves the model's predictions on average. "
        "Red bars: higher values push the prediction up. Blue bars: higher values push it down."
    )
    if top_feature is None:
        return base
    extra = f" The top three carry {_pct(top3)} of the total influence." if top3 is not None else ""
    return f"{base} {top_feature} matters most ({_pct(top_share)} of the total).{extra}"


def curve_tip(c: dict[str, Any]) -> str | None:
    """Plain recommendation for one validation curve, from the tool's own recommendation fields."""
    p, rec, best = c.get("param"), c.get("recommended_value"), c.get("best_value")
    if p is None or rec is None:
        return None
    what = PARAM_PLAIN.get(p, p)
    name = metric_name(c.get("metric"))
    r, b = f"{rec:g}", (f"{best:g}" if best is not None else None)
    if c.get("chose_simpler") and b is not None and r != b:
        return (
            f"The score is highest at {b} {what}, but {r} is within normal noise of that and simpler, so use {r}. "
            f"More {what} beyond that adds complexity without a real gain in {name}."
        )
    edge = (
        " The best value sits at the edge of the range tested, so more could help."
        if c.get("best_is_grid_edge")
        else ""
    )
    return f"Use {r} {what}: it gives the best {name} that was measured.{edge}"


def optuna_tip(o: dict[str, Any] | None) -> str:
    base = (
        "Each dot is one automatic try at better model settings; the line follows the best result so far. "
        "Tries that looked hopeless were stopped early."
    )
    if not o:
        return base
    bits = []
    if o.get("n_complete") is not None:
        bits.append(f"{o['n_complete']} tries finished and {o.get('n_pruned', 0)} were stopped early.")
    if o.get("best_cv_mean") is not None and o.get("first_trial_cv_mean") is not None:
        bits.append(
            f"The best scored {o['best_cv_mean']:.3f} against {o['first_trial_cv_mean']:.3f} for the first try. "
            "That best score is a little optimistic, because it is the best of several tries."
        )
    return base + " " + " ".join(bits)


def leaderboard_tip(
    rows: list[dict[str, Any]], metric: str | None, selected: str | None, task: str | None = None
) -> str:
    base = (
        "All models were scored on the same practice splits of the training data. The bar is the average score; "
        "the thin line shows how much it varies between splits."
    )
    if not rows:
        return base
    ties = sum(1 for r in rows if r.get("within_one_se_of_best")) - 1
    fp = family_plain(selected, task)
    sel = f" {fp[0].upper() + fp[1:]} was selected." if selected else ""
    tie = (
        f" {ties} other model{'s are' if ties != 1 else ' is'} within normal noise of the best, so the simpler one wins ties."
        if ties > 0
        else ""
    )
    return base + sel + tie


def threshold_tip(t: dict[str, Any] | None) -> str:
    base = (
        "The model gives every row a probability. A threshold decides how high it must be to raise a flag: a higher "
        "threshold means fewer false alarms (higher precision) but more missed cases (lower recall)."
    )
    if not t:
        return base
    r = t.get("recommended") or {}
    goal = ""
    if t.get("target_kind"):
        goal = f" Your goal asked for {t['target_kind']} of at least {_pct(t.get('target_value'))}: " + (
            "met." if t.get("target_met") else "not met."
        )
    return (
        f"{base} Suggested: {_num(r.get('threshold'), 2)} (precision {_pct(r.get('precision'))}, recall "
        f"{_pct(r.get('recall'))}).{goal}"
    )


def calibration_tip(c: dict[str, Any] | None) -> str:
    base = (
        "If the model says '70%', is it right about 70% of the time? Dots on the diagonal mean the probabilities "
        "can be taken at face value."
    )
    if not c or c.get("brier") is None:
        return base
    return (
        f"{base} Brier score {c['brier']:.3f} (always guessing the overall rate scores {_num(c.get('brier_reference'))}); "
        f"on average the stated probability is off by {_pct(c.get('ece'))}: "
        f"{str(c.get('verdict', '')).replace('_', ' ')}."
    )


def tool_summary_tip(base: str, summary: str | None) -> str:
    """A chart's generic reading guide followed by the tool's own one-line summary (which carries its numbers)."""
    return f"{base} {summary}" if summary else base


ROC_BASE = (
    "Each point on the curve is a possible cut-off. Up means more real cases found; right means more false alarms. "
    "The more the curve bows to the top-left, the better; the dashed diagonal is guessing."
)
CONFUSION_BASE = "Rows are what was really true, columns are what the model predicted. The diagonal cells are correct calls."
RESIDUALS_BASE = (
    "Each dot is one row: how far the prediction missed. A shapeless cloud around zero is healthy; "
    "a pattern means the model is missing something."
)
LEARNING_BASE = (
    "Shows whether more data would help. If the validation line is still climbing, more rows should improve the "
    "model; if the two lines are far apart, the model is memorizing the training data."
)


def exclusion_reason(by: str, tool: str | None, rationale: str, target: str | None) -> str:
    """Why a column was left out, in everyday words. A code-policy exclusion is described by the tool that
    found it; an agent's or a reviewer's own words are quoted."""
    goal = target or "the answer"
    if by == "policy":
        if tool == "single_feature_leakage_screen":
            return f"On its own it predicts {goal} almost perfectly, so it very likely contains the answer."
        if tool == "temporal_leakage_check":
            return "It is a date that is only known after the outcome has happened."
        if tool == "id_like_columns":
            return "It is an ID (different on almost every row), so there is nothing to learn from it."
        if tool == "constant_and_near_constant":
            return "It has the same value on every row."
    return rationale or "Left out during the review of the data."
