"""The single LLM adapter for dsagent. Every LLM call in the project goes through here.

Responsibilities:
- resolve role -> profile -> model from ``config/llm.yaml`` (nothing hard-coded),
- client-side rate-limit guard (sliding 60 s window, RPM and TPM) per provider,
- retry with exponential backoff + jitter on transient errors,
- automatic fallback to the next profile (logged at WARNING),
- LiteLLM response caching for development,
- per-run token / request accounting.

Secrets: the adapter checks whether a key env var is *set*. It never logs or returns its value.
"""

from __future__ import annotations

import logging
import os
import random
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from dsagent.llm.cache import ResponseCache
from dsagent.llm.config import LLMConfig, ModelSpec, load_llm_config

logger = logging.getLogger("dsagent.llm")

CompletionFn = Callable[..., Any]

_RETRYABLE_ERROR_NAMES = {
    "RateLimitError",
    "APIConnectionError",
    "Timeout",
    "APITimeoutError",
    "ServiceUnavailableError",
    "InternalServerError",
}
_RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


class LLMUnavailableError(RuntimeError):
    """Raised when every profile in the chain failed."""


class CallRecord(BaseModel):
    role: str
    profile: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    cache_hit: bool = False
    attempts: int = 1
    latency_s: float = 0.0


def _bucket() -> dict[str, float]:
    return {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "tokens": 0, "cost_usd": 0.0}


class UsageSummary(BaseModel):
    """Per-run accounting. ``by_role`` is the per-agent split (role == agent name), ``by_profile`` the provider
    split. A cache hit counts as a request but uses no provider tokens and costs nothing."""

    run_id: str | None = None
    requests: int = 0
    cache_hits: int = 0
    retries: int = 0
    fallbacks: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    by_model: dict[str, dict[str, int]] = Field(default_factory=dict)
    by_role: dict[str, dict[str, float]] = Field(default_factory=dict)
    by_profile: dict[str, dict[str, float]] = Field(default_factory=dict)
    calls: list[CallRecord] = Field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMResponse(BaseModel):
    content: str | None
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    role: str
    profile: str
    model: str
    fell_back: bool = False
    cache_hit: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


class RateLimiter:
    """Sliding-window RPM/TPM guard. ``clock`` and ``sleep`` are injectable for tests."""

    def __init__(
        self,
        rpm: int | None,
        tpm: int | None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        window_s: float = 60.0,
    ) -> None:
        self.rpm, self.tpm, self.window = rpm, tpm, window_s
        self._clock, self._sleep = clock, sleep
        self._reqs: deque[float] = deque()
        self._toks: deque[tuple[float, int]] = deque()
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        while self._reqs and now - self._reqs[0] >= self.window:
            self._reqs.popleft()
        while self._toks and now - self._toks[0][0] >= self.window:
            self._toks.popleft()

    def wait_time(self) -> float:
        now = self._clock()
        self._prune(now)
        waits = [0.0]
        if self.rpm and len(self._reqs) >= self.rpm:
            waits.append(self.window - (now - self._reqs[0]))
        if self.tpm and self._toks and sum(t for _, t in self._toks) >= self.tpm:
            waits.append(self.window - (now - self._toks[0][0]))
        return max(waits)

    def acquire(self) -> float:
        """Block until a request slot is available. Returns seconds waited."""
        waited = 0.0
        with self._lock:
            while (w := self.wait_time()) > 0:
                logger.info("rate-limit guard: sleeping %.1fs", w)
                self._sleep(w)
                waited += w
            self._reqs.append(self._clock())
        return waited

    def record_tokens(self, n: int) -> None:
        if n > 0:
            with self._lock:
                self._toks.append((self._clock(), n))


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _normalize(raw: Any) -> dict[str, Any]:
    """The part of a provider reply the adapter uses, as plain dicts (what the response cache stores)."""
    usage = _get(raw, "usage")
    msg = _get((_get(raw, "choices") or [None])[0], "message")
    calls = [
        {
            "id": _get(tc, "id"),
            "function": {
                "name": _get(_get(tc, "function"), "name"),
                "arguments": _get(_get(tc, "function"), "arguments"),
            },
        }
        for tc in _get(msg, "tool_calls") or []
    ]
    return {
        "choices": [{"message": {"content": _get(msg, "content"), "tool_calls": calls or None}}],
        "usage": {
            "prompt_tokens": int(_get(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(_get(usage, "completion_tokens", 0) or 0),
        },
    }


def _is_retryable(exc: Exception) -> bool:
    if type(exc).__name__ in _RETRYABLE_ERROR_NAMES:
        return True
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and status in _RETRYABLE_STATUS


class LLMAdapter:
    """Provider-agnostic chat completion with fallback, caching, rate limiting and accounting."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        *,
        completion_fn: CompletionFn | None = None,
        run_id: str | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        enable_cache: bool | None = None,
    ) -> None:
        self.config = config or load_llm_config()
        self._completion_fn = completion_fn
        self._sleep = sleep
        self._clock = clock
        self.usage = UsageSummary(run_id=run_id)
        self.events: list[dict[str, Any]] = []  # retries / fallbacks / rate-limit waits, see drain_events()
        self._limiters = {
            name: RateLimiter(p.rpm, p.tpm, clock=clock, sleep=sleep)
            for name, p in self.config.providers.items()
        }
        # An injected completion_fn (tests) means "no real provider": caching stays off unless requested.
        use_cache = (
            (self.config.cache.enabled and completion_fn is None) if enable_cache is None else enable_cache
        )
        self._cache: ResponseCache | None = None
        if use_cache:
            c = self.config.cache
            self._cache = ResponseCache(c.type, c.dir, c.ttl_seconds)
            logger.info("LLM response cache enabled (type=%s)", c.type)

    def _completion(self) -> CompletionFn:
        if self._completion_fn is None:
            import litellm

            self._completion_fn = litellm.completion
        return self._completion_fn

    def _profile_available(self, name: str) -> bool:
        prof = self.config.profiles[name]
        env_names = [prof.requires_env]
        prov = self.config.providers.get(prof.provider)
        if prov and prov.api_key_env:
            env_names.append(prov.api_key_env)
        missing = [e for e in env_names if e and not os.environ.get(e)]
        if missing:
            logger.info("profile %r skipped: env var(s) not set: %s", name, ", ".join(missing))
            return False
        return True

    def drain_events(self) -> list[dict[str, Any]]:
        """Events since the last drain: ``retry``, ``fallback``, ``profile_skipped``, ``rate_limit_wait``.

        The agent runtime copies them into the run trace. No secrets are ever stored in an event."""
        out, self.events = self.events, []
        return out

    # ---- main API ----------------------------------------------------------------------------
    def complete(
        self,
        role: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format: Any = None,
        **extra: Any,
    ) -> LLMResponse:
        """Run one chat completion for an agent ``role``, falling back across profiles."""
        chain = self.config.profile_chain(role)
        errors: list[str] = []
        last_exc: Exception | None = None
        for idx, profile_name in enumerate(chain):
            if not self._profile_available(profile_name):
                errors.append(f"{profile_name}: missing credentials")
                self.events.append(
                    {"type": "profile_skipped", "profile": profile_name, "reason": "no credentials"}
                )
                continue
            profile = self.config.profiles[profile_name]
            spec = profile.spec_for(role)
            try:
                resp = self._call_with_retry(
                    role, profile_name, profile.provider, spec, messages, tools, response_format, extra
                )
            except Exception as exc:  # noqa: BLE001 - we log and fall back on any failure
                last_exc = exc
                errors.append(f"{profile_name}: {type(exc).__name__}")
                nxt = next((p for p in chain[idx + 1 :] if self._profile_available(p)), None)
                logger.warning(
                    "LLM profile %r failed for role %r (%s); falling back to %r",
                    profile_name,
                    role,
                    type(exc).__name__,
                    nxt,
                )
                if nxt is not None:
                    self.usage.fallbacks += 1
                self.events.append(
                    {"type": "fallback", "from": profile_name, "to": nxt, "error": type(exc).__name__}
                )
                continue
            resp.fell_back = profile_name != chain[0]
            return resp
        raise LLMUnavailableError(f"All LLM profiles failed for role {role!r}: {errors}") from last_exc

    def _call_with_retry(
        self, role, profile_name, provider, spec: ModelSpec, messages, tools, response_format, extra
    ) -> LLMResponse:
        rc = self.config.retry
        limiter = self._limiters.get(provider)
        prov_cfg = self.config.providers.get(provider)
        kwargs: dict[str, Any] = {
            "model": spec.model,
            "messages": messages,
            "temperature": spec.temperature,
            "max_tokens": spec.max_tokens,
            "timeout": rc.timeout_s,
            # Some models reject params others accept (e.g. gemini-3.8-flash rejects `temperature`).
            # Drop unsupported params instead of failing so the fallback chain stays usable.
            "drop_params": True,
            **spec.params,
            **extra,
        }
        if tools:
            kwargs["tools"] = tools
        if response_format is not None:
            kwargs["response_format"] = response_format
        if prov_cfg and prov_cfg.api_base:
            kwargs["api_base"] = prov_cfg.api_base

        ckey = self._cache.key(kwargs) if self._cache is not None else None
        if ckey is not None and (hit := self._cache.get(ckey)) is not None:
            return self._record(role, profile_name, spec.model, hit, 1, 0.0, None, cache_hit=True, spec=spec)

        attempt = 0
        while True:
            if limiter:
                waited = limiter.acquire()
                if waited > 0:
                    self.events.append(
                        {"type": "rate_limit_wait", "model": spec.model, "seconds": round(waited, 1)}
                    )
            t0 = self._clock()
            try:
                raw = self._completion()(**kwargs)
            except Exception as exc:
                if attempt < rc.max_retries and _is_retryable(exc):
                    delay = min(rc.max_delay_s, rc.base_delay_s * (2**attempt))
                    delay *= 0.5 + random.random()  # jitter
                    attempt += 1
                    self.usage.retries += 1
                    self.events.append(
                        {
                            "type": "retry",
                            "model": spec.model,
                            "error": type(exc).__name__,
                            "attempt": attempt,
                            "delay_s": round(delay, 1),
                        }
                    )
                    logger.info(
                        "retryable %s on %s (attempt %d/%d), backing off %.1fs",
                        type(exc).__name__,
                        spec.model,
                        attempt,
                        rc.max_retries,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                raise
            if ckey is not None:
                reply = _normalize(raw)
                if reply["choices"][0]["message"]["content"] or reply["choices"][0]["message"]["tool_calls"]:
                    self._cache.set(ckey, reply)  # never cache an empty reply
            return self._record(
                role, profile_name, spec.model, raw, attempt + 1, self._clock() - t0, limiter, spec=spec
            )

    @staticmethod
    def _cost(raw: Any, spec: ModelSpec | None, pt: int, ct: int) -> float:
        """USD for one provider call: LiteLLM's own price for the model, else the profile's explicit prices,
        else 0. Never raises (accounting must not break a run)."""
        if not isinstance(raw, dict):  # a real LiteLLM response object (tests pass plain dicts)
            try:
                import litellm

                c = litellm.completion_cost(completion_response=raw)
                if c:
                    return float(c)
            except Exception:  # noqa: BLE001 - unknown model in the price table, etc.
                pass
        if spec is not None and spec.price_in_per_mtok is not None and spec.price_out_per_mtok is not None:
            return (pt * spec.price_in_per_mtok + ct * spec.price_out_per_mtok) / 1_000_000
        return 0.0

    def _record(
        self,
        role,
        profile_name,
        model,
        raw,
        attempts,
        latency,
        limiter,
        cache_hit: bool = False,
        spec: ModelSpec | None = None,
    ) -> LLMResponse:
        usage = _get(raw, "usage")
        pt = int(_get(usage, "prompt_tokens", 0) or 0)
        ct = int(_get(usage, "completion_tokens", 0) or 0)
        hidden = _get(raw, "_hidden_params", {}) or {}
        cache_hit = cache_hit or bool(_get(hidden, "cache_hit", False))
        if limiter and not cache_hit:
            limiter.record_tokens(pt + ct)

        choice = (_get(raw, "choices") or [None])[0]
        msg = _get(choice, "message")
        tool_calls = []
        for tc in _get(msg, "tool_calls") or []:
            fn = _get(tc, "function")
            tool_calls.append(
                {"id": _get(tc, "id"), "name": _get(fn, "name"), "arguments": _get(fn, "arguments")}
            )

        cost = 0.0 if cache_hit else self._cost(raw, spec, pt, ct)
        u = self.usage
        u.requests += 1
        u.cache_hits += int(cache_hit)
        m = u.by_model.setdefault(model, {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0})
        m["requests"] += 1
        buckets = (
            u.by_role.setdefault(role, _bucket()),
            u.by_profile.setdefault(profile_name, _bucket()),
        )
        for b in buckets:
            b["requests"] += 1
        if not cache_hit:  # a cache hit used no provider tokens; its CallRecord still shows the original size
            u.prompt_tokens += pt
            u.completion_tokens += ct
            u.cost_usd += cost
            m["prompt_tokens"] += pt
            m["completion_tokens"] += ct
            for b in buckets:
                b["prompt_tokens"] += pt
                b["completion_tokens"] += ct
                b["tokens"] += pt + ct
                b["cost_usd"] += cost
        u.calls.append(
            CallRecord(
                role=role,
                profile=profile_name,
                model=model,
                prompt_tokens=pt,
                completion_tokens=ct,
                cost_usd=cost,
                cache_hit=cache_hit,
                attempts=attempts,
                latency_s=round(latency, 3),
            )
        )
        logger.info(
            "llm call role=%s profile=%s model=%s tokens=%d+%d cost=$%.5f cache=%s",
            role,
            profile_name,
            model,
            pt,
            ct,
            cost,
            cache_hit,
        )
        return LLMResponse(
            content=_get(msg, "content"),
            tool_calls=tool_calls,
            role=role,
            profile=profile_name,
            model=model,
            cache_hit=cache_hit,
            prompt_tokens=pt,
            completion_tokens=ct,
            cost_usd=cost,
        )

    def log_usage_summary(self) -> UsageSummary:
        """Log and return the per-run token/request totals."""
        u = self.usage
        logger.info(
            "LLM usage run=%s requests=%d cache_hits=%d retries=%d fallbacks=%d tokens=%d+%d cost=$%.4f",
            u.run_id,
            u.requests,
            u.cache_hits,
            u.retries,
            u.fallbacks,
            u.prompt_tokens,
            u.completion_tokens,
            u.cost_usd,
        )
        return u
