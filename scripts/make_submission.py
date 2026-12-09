"""Build the course submission package: ``dist/BIA686_DS_Agent_Workbench_Balakrishnan.zip``.

    uv run python scripts/make_submission.py

What goes in: source, tests, config, playbooks, ui, scripts, docs, README / HOW_TO_RUN / notices,
pyproject + uv.lock, ``.env.example``, the benchmark CSVs, the eval scorecards, and three finished runs
copied into ``runs/`` so they show up under *Past runs* -> *My runs* in the dashboard with no API key.

What stays out: ``.env`` and every ``.env.*`` except ``.env.example``, virtualenvs, ``.git``, caches,
``.claude``, ``reference/``, ``*.log``, ``data/real/``, everything else under ``runs/``, and
``evals/results/*/runs/``.

After writing the zip the script scans every member for secrets: known key formats, generic ``api_key = ...``
assignments, and the literal values of every key in the local ``.env`` (read only to compare; values are never
printed). Any hit deletes the zip and exits non-zero.

The zip has no wrapper folder: Windows "Extract All" and macOS Archive Utility create a folder named after
the zip, so one level is enough and keeps Windows paths under the 260-character limit once ``.venv`` exists.
"""

from __future__ import annotations

import argparse
import fnmatch
import io
import json
import logging
import re
import sys
import time
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

logger = logging.getLogger("dsagent.scripts.make_submission")

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
ZIP_NAME = "BIA686_DS_Agent_Workbench_Balakrishnan.zip"

# (source folder, why it is included). Each is copied to runs/<folder name>/ in the zip.
EXAMPLE_RUNS: list[tuple[str, str]] = [
    ("evals/results/phase8/runs/claude-dev--leaky-churn--r1", "leaky_churn, AI agents (claude_dev)"),
    ("evals/results/phase8-real/runs/20261205-182211-f15072", "telco_churn (real data), AI agents"),
    ("evals/results/phase8-clustering/runs/claude_dev-segments_four", "segments_four clustering, AI agents"),
]

# Must exist in the zip, or the build fails.
REQUIRED = [
    "HOW_TO_RUN.txt",
    "README.md",
    "THIRD_PARTY_NOTICES.md",
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    ".env.example",
    "scripts/start.ps1",
    "scripts/start.sh",
    "src/dsagent/api/app.py",
    "ui/web/index.html",
    "config/llm.yaml",
    "playbooks/README.md",
    "data/benchmarks/manifest.json",
    "data/benchmarks/leaky_churn.csv",
    "data/benchmarks/segments_four.csv",
    "docs/ARCHITECTURE.md",
    "docs/AUTOPILOT_VS_AGENTS.md",
    "docs/REAL_DATA_RESULTS.md",
    "docs/examples/model_validation_leaky_churn.md",
    "docs/img/welcome.png",
    "evals/results/autopilot_vs_agents.md",
    "evals/results/phase8/scorecard.md",
    "evals/results/phase8/scorecard.json",
    "evals/results/phase8/scorecard.html",
    "evals/results/phase8-clustering/clustering.md",
]

# Directories never descended into, matched against the path relative to the repo root.
EXCLUDED_DIRS = [
    ".venv", "venv", ".git", ".cache", ".claude", "reference", "dist", "build", "runs", ".vscode", ".idea",
    "mlruns", "mlartifacts", "catboost_info", "htmlcov", "data/real", "evals/results/*/runs",
]  # fmt: skip
EXCLUDED_DIR_NAMES = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".ipynb_checkpoints"}
EXCLUDED_FILE_GLOBS = [
    "*.log", "*.pyc", "*.pyo", ".DS_Store", "Thumbs.db", ".coverage", "mlflow.db", "optuna*.db", "*.sqlite",
    "*.sqlite3", "secrets.toml",
]  # fmt: skip

# Secret patterns, specific enough not to fire on random bytes inside compressed parquet / model files.
SECRET_PATTERNS: dict[str, re.Pattern[bytes]] = {
    "Anthropic key (sk-ant-)": re.compile(rb"sk-ant-[A-Za-z0-9_\-]{16,}"),
    "Groq key (gsk_)": re.compile(rb"gsk_[A-Za-z0-9]{20,}"),
    "Google key (AIza)": re.compile(rb"AIza[0-9A-Za-z_\-]{30,}"),
    "OpenAI key (sk-)": re.compile(rb"\bsk-(?:proj-)?[A-Za-z0-9_\-]{32,}"),
    "GitHub token": re.compile(rb"\bgh[pousr]_[A-Za-z0-9]{36,}"),
    "Hugging Face token": re.compile(rb"\bhf_[A-Za-z0-9]{30,}"),
    "AWS access key": re.compile(rb"\bAKIA[0-9A-Z]{16}\b"),
    "Slack token": re.compile(rb"\bxox[abposr]-[A-Za-z0-9\-]{10,}"),
    "private key block": re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "bearer token": re.compile(rb"(?i)\bbearer\s+[A-Za-z0-9_\-.=]{24,}"),
    "generic key assignment": re.compile(
        rb"(?i)\b[A-Z0-9_]*(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret)"
        rb"[\"']?\s*[:=]\s*[\"']?[A-Za-z0-9_\-/+]{20,}"
    ),
}  # fmt: skip
MIN_ENV_VALUE_LEN = 8  # shorter .env values (flags, model names) are not secrets and would match by chance


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _dir_excluded(rel: str) -> bool:
    if PurePosixPath(rel).name in EXCLUDED_DIR_NAMES or rel.endswith(".egg-info"):
        return True
    return any(fnmatch.fnmatchcase(rel, pat) for pat in EXCLUDED_DIRS)


def _file_excluded(rel: str) -> bool:
    name = PurePosixPath(rel).name
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        return True
    return any(fnmatch.fnmatchcase(name, pat) for pat in EXCLUDED_FILE_GLOBS)


def collect_files() -> list[tuple[Path, str]]:
    """``(source path, path inside the zip)`` for every file to ship, sorted by zip path."""
    out: list[tuple[Path, str]] = []

    def walk(d: Path, prefix: str | None) -> None:
        for p in sorted(d.iterdir()):
            rel = _rel(p)
            arc = rel if prefix is None else f"{prefix}/{p.relative_to(d).as_posix()}"
            if p.is_symlink():
                continue
            if p.is_dir():
                if prefix is None and _dir_excluded(rel):
                    continue
                if prefix is not None and (p.name in EXCLUDED_DIR_NAMES):
                    continue
                walk(p, None if prefix is None else arc)
            elif p.is_file() and not _file_excluded(rel):
                out.append((p, arc))

    walk(ROOT, None)
    for src, why in EXAMPLE_RUNS:
        d = ROOT / src
        state = d / "state.json"
        if not state.is_file():
            raise SystemExit(f"example run missing or unreadable: {src} ({why})")
        run_id = json.loads(state.read_text(encoding="utf-8")).get("run_id")
        if run_id != d.name:  # the dashboard addresses a run by its folder name; state must agree
            raise SystemExit(f"example run {src}: state.json run_id {run_id!r} != folder name {d.name!r}")
        walk(d, f"runs/{d.name}")
    out.sort(key=lambda t: t[1])
    seen: set[str] = set()
    for _, arc in out:
        if arc in seen:
            raise SystemExit(f"duplicate path in package: {arc}")
        seen.add(arc)
    return out


def write_zip(files: list[tuple[Path, str]], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arc in files:
            info = zipfile.ZipInfo(arc, date_time=time.localtime(max(src.stat().st_mtime, 315532800))[:6])
            info.compress_type = zipfile.ZIP_DEFLATED
            mode = 0o755 if arc.endswith(".sh") else 0o644  # start.sh stays executable on macOS / Linux
            info.external_attr = (0o100000 | mode) << 16
            zf.writestr(info, src.read_bytes())


# ---------------------------------------------------------------- secret scan


def _env_values(env_path: Path) -> dict[str, bytes]:
    """Non-trivial values in ``.env``, keyed by variable name. Values are only compared, never shown."""
    out: dict[str, bytes] = {}
    if not env_path.is_file():
        return out
    for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        name = name.removeprefix("export").strip()
        value = value.split(" #", 1)[0].strip().strip("'\"")
        if len(value) >= MIN_ENV_VALUE_LEN:
            out[name] = value.encode("utf-8")
    return out


@dataclass
class Finding:
    member: str
    rule: str  # never the matched text


def _scan_bytes(data: bytes, member: str, env: dict[str, bytes], findings: list[Finding]) -> None:
    for rule, pat in SECRET_PATTERNS.items():
        if pat.search(data):
            findings.append(Finding(member, rule))
    for name, value in env.items():
        if value in data:
            findings.append(Finding(member, f"literal value of .env key {name}"))
    if member.lower().endswith(".zip"):  # nested archives are scanned too
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as inner:
                for n in inner.namelist():
                    _scan_bytes(inner.read(n), f"{member}!{n}", env, findings)
        except zipfile.BadZipFile:
            pass


def scan_zip(zip_path: Path, env: dict[str, bytes]) -> list[Finding]:
    findings: list[Finding] = []
    with zipfile.ZipFile(zip_path) as zf:
        for n in zf.namelist():
            name = PurePosixPath(n).name
            if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
                findings.append(Finding(n, "an .env file is in the package"))
            _scan_bytes(zf.read(n), n, env, findings)
    return findings


# ---------------------------------------------------------------- report


def summarize(zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
    size = zip_path.stat().st_size
    print(f"\nBuilt {zip_path.relative_to(ROOT)}")
    print(f"  size:  {size / 1024 / 1024:.1f} MB  ({size:,} bytes)")
    print(f"  files: {len(infos):,}")
    top: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for i in infos:
        head = i.filename.split("/", 1)[0] + ("/" if "/" in i.filename else "")
        top[head][0] += 1
        top[head][1] += i.file_size
    print("\nTop-level contents (files, uncompressed size):")
    for head in sorted(top, key=lambda h: (not h.endswith("/"), h.lower())):
        n, b = top[head]
        print(f"  {head:<28} {n:>5}  {b / 1024 / 1024:>8.2f} MB")
    print("\nExample runs (Past runs -> My runs):")
    for src, why in EXAMPLE_RUNS:
        print(f"  runs/{Path(src).name:<38} {why}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=DIST / ZIP_NAME, help="where to write the zip")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    files = collect_files()
    arcs = {a for _, a in files}
    missing = [r for r in REQUIRED if r not in arcs]
    if missing:
        print(
            "ERROR: required files are missing from the package:\n  " + "\n  ".join(missing), file=sys.stderr
        )
        return 1

    out: Path = args.out.resolve()
    if out.exists():
        out.unlink()
    print(f"Packing {len(files):,} files ...")
    write_zip(files, out)

    env = _env_values(ROOT / ".env")
    print(f"Scanning for secrets: {len(SECRET_PATTERNS)} patterns + the values of {len(env)} .env key(s) "
          f"({', '.join(sorted(env)) or 'no .env values'})")  # fmt: skip
    findings = scan_zip(out, env)
    if findings:
        out.unlink()
        print("\n" + "!" * 78, file=sys.stderr)
        print(f"SECRET SCAN FAILED: {len(findings)} finding(s). The zip has been DELETED.", file=sys.stderr)
        for f in findings:
            print(f"  {f.member}: {f.rule}", file=sys.stderr)
        print("!" * 78, file=sys.stderr)
        return 2
    print("Secret scan: clean.")
    summarize(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
