"""What happens around a step: preconditions, attempts with backoff, a time limit, and what to do on failure.

The policies come from ``config/orchestrator.yaml`` (snapshotted in ``RunState.orchestrator``). Code decides
everything here; no model is asked how to recover. Every retry, fallback, skip and stop becomes a
``Recovery`` in the RunState and a ``recovery`` event in the trace, so the dashboard and the report can show
what went wrong and how it was handled.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from dsagent.agents.runtime import AgentRuntime, TurnResult
from dsagent.agents.tracing import Tracer
from dsagent.core.config import StepPolicy
from dsagent.core.context import ToolContext
from dsagent.core.outputs import TOOL_REGISTRY
from dsagent.core.state import PlanStep, Recovery, RunState, RunWarning

logger = logging.getLogger("dsagent.agents.orchestrator")

ORCHESTRATOR = "orchestrator"
Run = Callable[[AgentRuntime], TurnResult]  # one try of a step, with the runtime that should answer it
Local = Mapping[str, Callable[[], TurnResult]]  # fallback name -> what it does for this step

FALLBACK_ACTIONS: dict[str, str] = {
    "autopilot": "ran the fixed autopilot recipe for this step instead of the agent",
    "baseline_features": "used the plain baseline feature set",
    "untuned_model": "kept the best untuned model from the comparison",
    "permutation_importance": "explained the model with permutation importance instead of SHAP",
    "template_report": "wrote the report summary from a fixed template",
}

_PRECONDITIONS: dict[str, tuple[Callable[[RunState], bool], str]] = {
    "data_loaded": (lambda s: bool(s.dataset.columns), "a dataset is loaded"),
    "target_set": (lambda s: s.dataset.target is not None, "the target column is chosen"),
    "data_split": (
        lambda s: s.dataset.split is not None or s.dataset.unsplit_sha256 is not None,
        "the development data is prepared",
    ),
    "features_chosen": (lambda s: s.feature_spec is not None, "a feature set is chosen"),
    "models_compared": (lambda s: bool(s.experiments), "models have been compared"),
    "model_selected": (lambda s: any(e.selected and e.ref for e in s.experiments), "a model is selected"),
    "clusters_chosen": (lambda s: s.clustering is not None, "the clustering step has finished"),
    "critic_signoff": (lambda s: s.critic_signoff, "the Critic has signed off"),
}


def unmet_preconditions(state: RunState, policy: StepPolicy) -> list[str]:
    return [
        text for name in policy.preconditions for check, text in [_PRECONDITIONS[name]] if not check(state)
    ]


def ensure_facts(state: RunState, ctx: ToolContext) -> None:
    """Run the cheap tools whose outputs the playbook triggers read, once, as soon as the data is prepared."""
    done = {r.tool for r in state.tool_calls if r.ok}
    wanted = ["high_cardinality"]
    if state.dataset.task_type in ("binary", "multiclass"):
        wanted.append("target_distribution")
    prev, ctx.agent = ctx.agent, ORCHESTRATOR
    try:
        for name in wanted:
            if name not in done:
                spec = TOOL_REGISTRY[name]
                try:
                    spec.fn(ctx, spec.input_model())
                except Exception:  # noqa: BLE001 - a missing fact only means a playbook cannot fire
                    logger.exception("could not compute playbook facts with %s", name)
    finally:
        ctx.agent = prev


def record(
    state: RunState,
    tracer: Tracer,
    kind: str,
    step: str,
    *,
    agent: str,
    action: str,
    reason: str,
    step_id: str = "",
    ok: bool = True,
    warn: bool = True,  # False when the caller already records a more specific warning
) -> Recovery:
    rec = Recovery(
        kind=kind, step=step, step_id=step_id, agent=agent, action=action, reason=reason[:400], ok=ok
    )
    state.recoveries.append(rec)
    tracer.event(
        "recovery", recovery=kind, step=step, step_id=step_id, agent=agent, action=action,
        reason=rec.reason, ok=ok,
    )  # fmt: skip
    code = {"fallback": "STEP_FALLBACK", "skip": "STEP_SKIPPED", "stop": "STEP_STOPPED"}.get(kind)
    if code and warn:
        state.warnings.append(
            RunWarning(code=code, message=f"{step}: {action}. Reason: {rec.reason}", source=agent)
        )
    logger.warning("%s (%s): %s: %s", kind, step, action, rec.reason)
    return rec


def _why(res: TurnResult) -> str:
    return f"{res.stop_reason}: {res.error}" if res.error else res.stop_reason


@dataclass
class Orchestrator:
    """Applies the step policies. ``runtime`` / ``autopilot`` give the runtime bound to the current state."""

    runtime: Callable[[], AgentRuntime]
    autopilot: Callable[[], AgentRuntime]
    tracer: Tracer
    sleep: Callable[[float], None] = time.sleep

    # ---- one try -----------------------------------------------------------------------------------------
    def once(self, state: RunState, key: str, runtime: AgentRuntime, run: Run) -> TurnResult:
        """One try with the step's time limit; an exception is a failed try, never a crashed run."""
        limit = state.orchestrator.policy(key).timeout_s
        runtime.deadline = None if limit is None else time.monotonic() + limit
        try:
            res = run(runtime)
        except Exception as exc:  # noqa: BLE001 - a crashing step must not take the whole run down
            logger.exception("step %s raised", key)
            res = TurnResult(ok=False, stop_reason="exception", error=f"{type(exc).__name__}: {exc}"[:300])
        finally:
            late = runtime.deadline is not None and time.monotonic() > runtime.deadline
            runtime.deadline = None
        if not res.ok and late and res.stop_reason != "timeout":
            res.stop_reason, res.error = "timeout", f"over the {limit:g}s limit; {res.error}"
        return res

    # ---- pieces of the policy ----------------------------------------------------------------------------
    @staticmethod
    def _provider_stop(state: RunState, res: TurnResult) -> bool:
        return res.stop_reason == "llm_unavailable" and state.orchestrator.llm.on_provider_failure == "stop"

    def _failed_try(self, state, key, agent, step_id, n: int, cap: int, res: TurnResult) -> bool:
        """Warn about a failed try; True when another one follows (after the backoff wait)."""
        label = f"{step_id} ({key})" if step_id else key
        state.warnings.append(
            RunWarning(
                code="STEP_ATTEMPT_FAILED",
                message=f"{label} attempt {n}/{cap} failed: {res.stop_reason}: {res.error}",
                source=agent,
            )
        )
        if n >= cap or res.stop_reason == "llm_budget" or self._provider_stop(state, res):
            return False
        policy = state.orchestrator.policy(key)
        wait = 0.0 if state.mode == "autopilot" else policy.backoff_s * policy.backoff_factor ** (n - 1)
        record(
            state, self.tracer, "retry", key, agent=agent, step_id=step_id,
            action=f"trying again (attempt {n + 1} of {cap}) after {wait:g}s", reason=_why(res),
        )  # fmt: skip
        if wait:
            self.sleep(wait)
        return True

    def _fall_back(self, state, key, agent, step_id, res: TurnResult, run: Run | None, local: Local):
        """The first fallback of the policy that works, or None."""
        if self._provider_stop(state, res):
            return None
        for name in state.orchestrator.policy(key).fallbacks:
            if name == "autopilot":
                if state.mode == "autopilot" or run is None:
                    continue  # the recipe is what just failed
                fn = lambda: self.once(state, key, self.autopilot(), run)  # noqa: E731
            elif name in local:
                fn = lambda name=name: self.once(state, key, self.runtime(), lambda _: local[name]())  # noqa: E731
            else:
                continue
            # recorded BEFORE it runs, so a report written by the fallback itself already lists it
            rec = record(
                state, self.tracer, "fallback", key, agent=agent, step_id=step_id,
                action=FALLBACK_ACTIONS[name], reason=_why(res),
            )  # fmt: skip
            out = fn()
            if out.ok:
                return out
            rec.ok = False
            rec.action = f"{FALLBACK_ACTIONS[name]}, which failed too ({_why(out)})"[:400]
            state.warnings.append(
                RunWarning(code="FALLBACK_FAILED", message=f"{key}: {rec.action}", source=agent)
            )
        return None

    def _give_up(self, state, key, agent, step_id, res: TurnResult) -> str:
        """Nothing worked: skip the step with a warning, or stop the run with the reason."""
        policy = state.orchestrator.policy(key)
        provider = self._provider_stop(state, res)
        if policy.on_exhausted == "skip" and not provider:
            record(
                state, self.tracer, "skip", key, agent=agent, step_id=step_id,
                action="skipped this step; the run continues without it", reason=_why(res),
            )  # fmt: skip
            return "skip"
        if provider:
            text = f"The LLM provider failed and the policy is to stop (no profile switch): {res.error}"
        elif key == "final_evaluation":
            text = f"The final evaluation failed: {res.error}"
        elif key == "plan":
            text = f"planning failed ({res.stop_reason}): {res.error}"
        else:
            text = f"step failed: {step_id or key} ({key}): {_why(res)}"
        record(
            state, self.tracer, "stop", key, agent=agent, step_id=step_id,
            action="stopped the run", reason=_why(res),
        )  # fmt: skip
        state.stop_reason = text[:600]
        return "stop"

    @staticmethod
    def _unmet(state: RunState, key: str) -> TurnResult | None:
        unmet = unmet_preconditions(state, state.orchestrator.policy(key))
        if not unmet:
            return None
        return TurnResult(
            ok=False, stop_reason="precondition", error=f"not ready: it needs that {' and '.join(unmet)}"
        )

    # ---- a plan step (retries come back through the router) -----------------------------------------------
    def plan_step(
        self, state: RunState, step: PlanStep, agent: str, run: Run, local: Local | None = None
    ) -> TurnResult:
        key, local = step.kind.value, local or {}
        if (blocked := self._unmet(state, key)) is not None:
            step.status = (
                "skipped" if self._give_up(state, key, agent, step.id, blocked) == "skip" else "failed"
            )
            return blocked
        step.status, step.attempts = "running", step.attempts + 1
        res = self.once(state, key, self.runtime(), run)
        if res.ok:
            step.status = "done"
            return res
        cap = state.orchestrator.max_attempts(key, state.limits)
        if self._failed_try(state, key, agent, step.id, step.attempts, cap, res):
            step.status = "pending"
            return res
        step.attempts = cap
        if (out := self._fall_back(state, key, agent, step.id, res, run, local)) is not None:
            step.status = "done"
            return out
        step.status = "skipped" if self._give_up(state, key, agent, step.id, res) == "skip" else "failed"
        return res

    # ---- a Principal turn that is not a plan step (plan, review) ------------------------------------------
    def turn(self, state: RunState, key: str, agent: str, run: Run, local: Local | None = None) -> TurnResult:
        if (blocked := self._unmet(state, key)) is not None:
            self._give_up(state, key, agent, "", blocked)
            return blocked
        cap = state.orchestrator.max_attempts(key, state.limits)
        n = 0
        while True:
            n += 1
            res = self.once(state, key, self.runtime(), run)
            if res.ok:
                return res
            if not self._failed_try(state, key, agent, "", n, cap, res):
                break
        if (out := self._fall_back(state, key, agent, "", res, run, local or {})) is not None:
            return out
        self._give_up(state, key, agent, "", res)
        return res
