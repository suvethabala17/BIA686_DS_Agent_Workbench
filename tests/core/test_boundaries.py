"""CLAUDE.md rules 3 and 4: core/tools never import UI or LLM code; only dsagent.llm may import litellm."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"


def test_core_and_tools_import_without_llm_or_ui():
    code = (
        "import sys\n"
        "import dsagent.core.state, dsagent.core.loading, dsagent.core.splitting, dsagent.core.metrics,\\\n"
        "       dsagent.core.outputs, dsagent.core.run, dsagent.tools.profiling, dsagent.tools.quality,\\\n"
        "       dsagent.tools.charts, dsagent.evals.benchmarks, dsagent.evals.detection\n"
        "bad = [m for m in sys.modules "
        "if m.split('.')[0] in {'litellm','streamlit','fastapi','openai','anthropic'}"
        " or m.startswith('dsagent.llm') or m.startswith('dsagent.agents') or m.startswith('dsagent.api')]\n"
        "print(','.join(sorted(bad)))\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(SRC), "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")},
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "", f"forbidden imports pulled in: {r.stdout}"


def test_only_the_llm_package_mentions_litellm():
    offenders = []
    for py in (SRC / "dsagent").rglob("*.py"):
        if "llm" in py.relative_to(SRC / "dsagent").parts[:1]:
            continue
        text = py.read_text(encoding="utf-8")
        if "import litellm" in text or "from litellm" in text:
            offenders.append(str(py))
    assert offenders == []
