"""Adapter tests. No network and no real LLM: a fake completion_fn stands in for LiteLLM."""

from __future__ import annotations

import pytest

from dsagent.llm import LLMAdapter, LLMUnavailableError, RateLimiter
from dsagent.llm import load_llm_config as _load_llm_config


class RateLimitError(Exception):
    """Same class name LiteLLM uses, so the adapter treats it as retryable."""


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


def _ok(content: str = "hi", pt: int = 10, ct: int = 5, cache_hit: bool = False):
    return {
        "choices": [{"message": {"content": content, "tool_calls": None}}],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct},
        "_hidden_params": {"cache_hit": cache_hit},
    }


@pytest.fixture
def keys(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def load_llm_config():
    """The shipped config, pinned to the free-tier chain these tests were written for (dev -> backup)."""
    cfg = _load_llm_config()
    cfg.active_profile, cfg.fallback_order = "dev", ["dev", "backup", "offline"]
    return cfg


def make(fn, clock=None):
    clock = clock or FakeClock()
    return LLMAdapter(
        load_llm_config(), completion_fn=fn, clock=clock, sleep=clock.sleep, enable_cache=False, run_id="t"
    )


def test_config_has_required_profiles():
    cfg = _load_llm_config()
    assert cfg.active_profile == "claude_dev"
    assert cfg.fallback_order == ["claude_dev", "dev", "backup"]
    assert {"claude_dev", "claude", "dev", "backup", "offline"} <= set(cfg.profiles)
    for role in ("principal", "critic", "data_auditor", "model_builder"):
        assert cfg.profiles["claude_dev"].spec_for(role).model == "anthropic/claude-haiku-5-5"
    assert cfg.profiles["offline"].default.model.endswith("qwen3:1.7b")
    assert cfg.profiles["claude"].spec_for("principal").model.endswith("claude-sonnet-5-5")
    assert cfg.profiles["claude"].spec_for("critic").model.endswith("claude-sonnet-5-5")
    assert cfg.profiles["claude"].spec_for("profiler").model.endswith("claude-haiku-5-5")


def test_backup_profile_turns_thinking_down_via_config(keys):
    seen = {}

    def fn(**kw):
        seen.update(kw)
        return _ok()

    cfg = load_llm_config()
    cfg.agent_profiles = {"x": "backup"}
    clock = FakeClock()
    a = LLMAdapter(cfg, completion_fn=fn, clock=clock, sleep=clock.sleep, enable_cache=False)
    a.complete("x", [{"role": "user", "content": "hi"}])
    assert seen["model"] == "gemini/gemini-3.5-flash-lite"
    assert seen["reasoning_effort"] == "minimal"  # comes from config/llm.yaml, not from agent code


def test_dev_profile_used_and_usage_counted(keys):
    calls = []

    def fn(**kw):
        calls.append(kw["model"])
        return _ok()

    a = make(fn)
    r = a.complete("profiler", [{"role": "user", "content": "x"}])
    assert r.profile == "dev" and not r.fell_back and r.content == "hi"
    assert calls == ["groq/openai/gpt-oss-120b"]
    s = a.log_usage_summary()
    assert (s.requests, s.prompt_tokens, s.completion_tokens) == (1, 10, 5)


def test_retry_then_fallback_to_backup(keys):
    def fn(**kw):
        if kw["model"].startswith("groq/"):
            raise RateLimitError("429")
        return _ok("from gemini")

    a = make(fn)
    r = a.complete("modeler", [{"role": "user", "content": "x"}])
    assert r.profile == "backup" and r.fell_back
    assert a.usage.retries == a.config.retry.max_retries
    assert a.usage.fallbacks == 1


def test_claude_profile_skipped_without_key(keys):
    a = make(lambda **kw: _ok())
    a.config.agent_profiles["principal"] = "claude"
    r = a.complete("principal", [{"role": "user", "content": "x"}])
    assert r.profile == "dev"


def test_all_profiles_fail_raises(keys):
    def fn(**kw):
        raise ValueError("bad request")  # non-retryable

    with pytest.raises(LLMUnavailableError):
        make(fn).complete("critic", [{"role": "user", "content": "x"}])


def test_rate_limiter_blocks_when_rpm_exceeded():
    clock = FakeClock()
    rl = RateLimiter(rpm=2, tpm=None, clock=clock, sleep=clock.sleep)
    assert rl.acquire() == 0 and rl.acquire() == 0
    waited = rl.acquire()
    assert waited == pytest.approx(60.0)


def test_rate_limiter_blocks_when_tpm_exceeded():
    clock = FakeClock()
    rl = RateLimiter(rpm=None, tpm=100, clock=clock, sleep=clock.sleep)
    rl.acquire()
    rl.record_tokens(150)
    assert rl.acquire() == pytest.approx(60.0)


def test_drop_params_passed_so_models_rejecting_temperature_still_work(keys):
    seen = {}

    def fn(**kw):
        seen.update(kw)
        return _ok()

    make(fn).complete("profiler", [{"role": "user", "content": "x"}])
    assert seen["drop_params"] is True


def _tool_reply(pt=100, ct=20):
    r = _ok(pt=pt, ct=ct)
    r["choices"][0]["message"]["tool_calls"] = [
        {"id": "c1", "function": {"name": "duplicates", "arguments": '{"a": 1}'}}
    ]
    return r


@pytest.mark.parametrize("kind", ["disk", "local"])
def test_response_cache_serves_identical_requests_without_calling_the_provider(keys, tmp_path, kind):
    calls = []

    def fn(**kw):
        calls.append(kw["model"])
        return _tool_reply()

    cfg = load_llm_config()
    cfg.cache.type, cfg.cache.dir = kind, str(tmp_path / "c")
    a = LLMAdapter(cfg, completion_fn=fn, enable_cache=True, sleep=lambda s: None)
    msgs = [{"role": "user", "content": "x"}] * 9  # long conversation: LiteLLM's own cache skips these
    r1 = a.complete("principal", msgs)
    r2 = a.complete("principal", msgs)
    assert len(calls) == 1 and (r1.cache_hit, r2.cache_hit) == (False, True)
    assert r2.tool_calls == r1.tool_calls == [{"id": "c1", "name": "duplicates", "arguments": '{"a": 1}'}]
    u = a.usage
    assert (u.requests, u.cache_hits) == (2, 1)
    assert (u.prompt_tokens, u.completion_tokens) == (100, 20)  # a hit uses no provider tokens
    assert (r2.prompt_tokens, r2.completion_tokens) == (100, 20)  # but still reports the original size
    a.complete("principal", msgs + [{"role": "user", "content": "different"}])
    a.complete("principal", msgs, tools=[{"type": "function", "function": {"name": "t"}}])
    assert len(calls) == 3  # a different conversation or different tools is a different request


def test_cache_persists_across_adapters_and_ignores_failures_and_empty_replies(keys, tmp_path):
    cfg = load_llm_config()
    cfg.cache.type, cfg.cache.dir = "disk", str(tmp_path / "c")
    n = []

    def empty(**kw):
        n.append(1)
        return {"choices": [{"message": {"content": None, "tool_calls": None}}], "usage": {}}

    a = LLMAdapter(cfg, completion_fn=empty, enable_cache=True, sleep=lambda s: None)
    a.complete("p", [{"role": "user", "content": "x"}])
    a.complete("p", [{"role": "user", "content": "x"}])
    assert len(n) == 2  # empty replies are never cached

    b = LLMAdapter(cfg, completion_fn=lambda **kw: _ok("first"), enable_cache=True, sleep=lambda s: None)
    b.complete("p", [{"role": "user", "content": "y"}])
    c = LLMAdapter(cfg, completion_fn=lambda **kw: _ok("SHOULD NOT BE CALLED"), enable_cache=True)
    assert c.complete("p", [{"role": "user", "content": "y"}]).content == "first"  # a new process would too


def test_cache_is_off_by_default_when_a_completion_fn_is_injected(keys):
    n = []

    def fn(**kw):
        n.append(1)
        return _ok()

    a = LLMAdapter(load_llm_config(), completion_fn=fn, sleep=lambda s: None)
    a.complete("p", [{"role": "user", "content": "x"}])
    a.complete("p", [{"role": "user", "content": "x"}])
    assert len(n) == 2 and a.usage.cache_hits == 0


def test_adapter_events_record_retries_and_fallbacks(keys):
    def fn(**kw):
        if kw["model"].startswith("groq/"):
            raise RateLimitError("429")
        return _ok()

    a = make(fn)
    a.complete("modeler", [{"role": "user", "content": "x"}])
    kinds = [e["type"] for e in a.drain_events()]
    assert kinds == ["retry"] * a.config.retry.max_retries + ["fallback"]
    assert a.drain_events() == []  # draining clears


def test_unavailable_error_chains_last_exception(keys):
    def fn(**kw):
        raise ValueError("boom")

    with pytest.raises(LLMUnavailableError) as ei:
        make(fn).complete("profiler", [{"role": "user", "content": "x"}])
    assert isinstance(ei.value.__cause__, ValueError)


# ---- Phase 3: cost, per-agent totals, provider split, fallback chain ---------------------------------------
def test_usage_is_split_per_role_and_per_profile_with_cost(keys):
    cfg = load_llm_config()
    cfg.profiles["dev"].default.price_in_per_mtok = 1.0  # explicit prices: used when LiteLLM has none
    cfg.profiles["dev"].default.price_out_per_mtok = 10.0
    clock = FakeClock()
    a = LLMAdapter(
        cfg, completion_fn=lambda **kw: _ok(pt=1000, ct=100), sleep=clock.sleep, enable_cache=False
    )
    a.complete("data_auditor", [{"role": "user", "content": "x"}])
    a.complete("data_auditor", [{"role": "user", "content": "y"}])
    r = a.complete("critic", [{"role": "user", "content": "z"}])
    assert r.cost_usd == pytest.approx(0.002)  # 1000 * $1/M + 100 * $10/M
    u = a.usage
    assert u.cost_usd == pytest.approx(0.006)
    assert u.by_role["data_auditor"]["requests"] == 2 and u.by_role["data_auditor"]["tokens"] == 2200
    assert u.by_role["critic"]["prompt_tokens"] == 1000 and u.by_role["critic"]["cost_usd"] == pytest.approx(
        0.002
    )
    assert u.by_profile["dev"]["requests"] == 3 and u.by_profile["dev"]["tokens"] == 3300
    dumped = u.model_dump(exclude={"calls"})  # what lands in RunState.llm_usage
    assert dumped["by_role"]["critic"]["tokens"] == 1100 and "cost_usd" in dumped


def test_cache_hits_cost_nothing_and_use_no_tokens_in_the_split(keys, tmp_path):
    cfg = load_llm_config()
    cfg.profiles["dev"].default.price_in_per_mtok = cfg.profiles["dev"].default.price_out_per_mtok = 1.0
    cfg.cache.dir = str(tmp_path / "c")
    a = LLMAdapter(
        cfg, completion_fn=lambda **kw: _ok(pt=1000, ct=0), enable_cache=True, sleep=lambda s: None
    )
    a.complete("p", [{"role": "user", "content": "x"}])
    hit = a.complete("p", [{"role": "user", "content": "x"}])
    assert hit.cache_hit and hit.cost_usd == 0.0
    assert a.usage.cost_usd == pytest.approx(0.001) and a.usage.by_role["p"]["requests"] == 2
    assert a.usage.by_role["p"]["tokens"] == 1000


def test_claude_dev_is_the_default_and_falls_back_to_dev_then_backup(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    seen: list[str] = []

    def fn(**kw):
        seen.append(kw["model"])
        if not kw["model"].startswith("gemini/"):
            raise ValueError("down")  # not retryable: straight to the next profile
        return _ok("from gemini")

    clock = FakeClock()
    a = LLMAdapter(_load_llm_config(), completion_fn=fn, sleep=clock.sleep, enable_cache=False)
    r = a.complete("critic", [{"role": "user", "content": "x"}])
    assert seen == ["anthropic/claude-haiku-5-5", "groq/openai/gpt-oss-120b", "gemini/gemini-3.5-flash-lite"]
    assert r.profile == "backup" and r.fell_back and a.usage.fallbacks == 2
    fb = [e for e in a.drain_events() if e["type"] == "fallback"]
    assert [(e["from"], e["to"]) for e in fb] == [("claude_dev", "dev"), ("dev", "backup")]


def test_fallback_event_names_the_next_profile_that_is_actually_available(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    cfg = _load_llm_config()
    cfg.agent_profiles = {"x": "dev"}  # chain: dev, claude_dev (no key), backup

    def fn(**kw):
        if kw["model"].startswith("groq/"):
            raise ValueError("down")
        return _ok()

    a = LLMAdapter(cfg, completion_fn=fn, sleep=lambda s: None, enable_cache=False)
    a.complete("x", [{"role": "user", "content": "x"}])
    fb = [e for e in a.drain_events() if e["type"] == "fallback"]
    assert [(e["from"], e["to"]) for e in fb] == [("dev", "backup")]  # not the skipped claude_dev
