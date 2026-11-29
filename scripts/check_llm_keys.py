"""Check which LLM profiles in config/llm.yaml are usable. Never prints key values.

For each profile: report whether its API key env var is *set*; if so, send one tiny request through
``dsagent.llm`` (no cache, one retry) and report pass/fail and latency.
Offline is skipped when Ollama isn't running; claude is skipped when ANTHROPIC_API_KEY is unset.

Usage:  uv run python scripts/check_llm_keys.py              # one tiny request per profile
        uv run python scripts/check_llm_keys.py --keys-only  # only whether each key is set (no requests)
"""

from __future__ import annotations

import os
import sys
import time
import urllib.request

from dotenv import load_dotenv

from dsagent.llm.adapter import LLMAdapter
from dsagent.llm.config import LLMConfig, load_llm_config


def _required_envs(cfg: LLMConfig, profile: str) -> list[str]:
    prof = cfg.profiles[profile]
    prov = cfg.providers.get(prof.provider)
    names = [prof.requires_env, prov.api_key_env if prov else None]
    return [n for n in dict.fromkeys(names) if n]


def _ollama_up(api_base: str) -> bool:
    try:
        with urllib.request.urlopen(f"{api_base.rstrip('/')}/api/tags", timeout=2) as r:  # noqa: S310
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def _scrub(text: str) -> str:
    """Remove any env-var secret values from an error string before printing."""
    for k, v in os.environ.items():
        if v and len(v) >= 8 and any(t in k.upper() for t in ("KEY", "TOKEN", "SECRET")):
            text = text.replace(v, "<redacted>")
    return text


def check_profile(cfg: LLMConfig, profile: str) -> tuple[str, str]:
    """Return (status, detail) for one profile. status in {PASS, FAIL, SKIP}."""
    prof = cfg.profiles[profile]
    envs = _required_envs(cfg, profile)
    for env in envs:
        if not os.environ.get(env):
            return "SKIP", f"{env} not set"
    prov = cfg.providers.get(prof.provider)
    if prof.provider == "ollama" and not _ollama_up(
        (prov.api_base if prov else None) or "http://localhost:11434"
    ):
        return "SKIP", "Ollama not running"

    one = cfg.model_copy(deep=True)
    one.agent_profiles = {"keycheck": profile}
    one.fallback_order = [profile]  # test exactly this profile, no fallback
    one.retry.max_retries = 1
    one.retry.timeout_s = 60.0
    adapter = LLMAdapter(one, enable_cache=False)
    t0 = time.perf_counter()
    try:
        resp = adapter.complete("keycheck", [{"role": "user", "content": "Reply with the word OK"}])
    except Exception as exc:  # noqa: BLE001
        cause = exc.__cause__ or exc
        return "FAIL", _scrub(
            f"{type(cause).__name__}: {str(cause)[:120]}"
        ) + f" ({time.perf_counter() - t0:.1f}s)"
    dt = time.perf_counter() - t0
    reply = (resp.content or "").strip().replace("\n", " ")[:30]
    return "PASS", f"{dt:.2f}s, model={resp.model}, reply={reply!r}"


def keys_only(cfg: LLMConfig) -> int:
    """Which profiles have their key SET (no requests, no cost). Exit 1 when no cloud profile is usable."""
    usable = []
    for name in ("claude_dev", "claude", "dev", "backup"):
        if name not in cfg.profiles:
            continue
        envs = _required_envs(cfg, name)
        ok = all(os.environ.get(e) for e in envs)
        usable += [name] if ok else []
        print(f"  {name:<11}{', '.join(envs) or 'no key needed':<22}{'set' if ok else 'NOT SET'}")
    if not usable:
        print(
            "  No API key is set. Put at least one key in .env (see .env.example); claude_dev is the default."
        )
        return 1
    return 0


def main() -> int:
    load_dotenv()  # values go into os.environ only; never echoed
    cfg = load_llm_config()
    if "--keys-only" in sys.argv:
        return keys_only(cfg)
    print(f"{'profile':<9}{'key set?':<22}{'status':<7}detail")
    print("-" * 78)
    failed = 0
    for name in ("claude_dev", "dev", "backup", "offline", "claude"):
        if name not in cfg.profiles:
            print(f"{name:<9}{'-':<22}{'SKIP':<7}profile not in config")
            continue
        envs = _required_envs(cfg, name)
        keyinfo = ", ".join(f"{e}={'yes' if os.environ.get(e) else 'no'}" for e in envs) or "none needed"
        status, detail = check_profile(cfg, name)
        failed += status == "FAIL"
        print(f"{name:<9}{keyinfo:<22}{status:<7}{detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
