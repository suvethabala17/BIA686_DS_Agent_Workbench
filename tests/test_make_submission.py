"""scripts/make_submission.py: exclusion rules and the secret scan. No network, no real keys.

Fake keys are assembled at runtime so this file itself never matches the scanner when it is packaged."""

from __future__ import annotations

import importlib.util
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ms():
    spec = importlib.util.spec_from_file_location("make_submission", ROOT / "scripts" / "make_submission.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # @dataclass looks the module up
    spec.loader.exec_module(mod)
    return mod


def _zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


@pytest.mark.parametrize(
    "rel", [".env", ".env.local", "sub/.env.production", "evals_b.log", "x/__init__.cpython-313.pyc"]
)
def test_secret_and_noise_files_are_excluded(ms, rel):
    assert ms._file_excluded(rel)


@pytest.mark.parametrize(
    "rel", [".env.example", "README.md", "src/dsagent/api/app.py", "data/benchmarks/a.csv"]
)
def test_normal_files_are_kept(ms, rel):
    assert not ms._file_excluded(rel)


@pytest.mark.parametrize(
    "rel",
    [
        ".venv",
        ".git",
        ".claude",
        "reference",
        "runs",
        "data/real",
        "evals/results/phase8/runs",
        "src/__pycache__",
    ],
)
def test_excluded_dirs(ms, rel):
    assert ms._dir_excluded(rel)


@pytest.mark.parametrize("rel", ["src", "data/benchmarks", "evals/results/phase8", "docs/img", ".github"])
def test_kept_dirs(ms, rel):
    assert not ms._dir_excluded(rel)


def test_clean_zip_has_no_findings(ms, tmp_path):
    z = _zip(
        tmp_path / "ok.zip", {"a.py": b"api_key = os.environ['ANTHROPIC_API_KEY']\n", ".env.example": b"X=\n"}
    )
    assert ms.scan_zip(z, {}) == []


@pytest.mark.parametrize(
    "secret",
    [
        "sk-" + "ant-" + "api03-" + "A" * 40,
        "gs" + "k_" + "B" * 40,
        "AI" + "za" + "C" * 35,
        "MY_API_" + "KEY=" + "d" * 32,
    ],
)
def test_known_key_formats_are_found(ms, tmp_path, secret):
    z = _zip(tmp_path / "bad.zip", {"notes.txt": f"hello {secret} bye".encode()})
    found = ms.scan_zip(z, {})
    assert found and found[0].member == "notes.txt"
    assert all(secret not in f.rule for f in found)  # the matched text is never reported


def test_env_values_are_matched_by_name_not_value(ms, tmp_path):
    value = "Zq" + "9" * 12 + "localvalue"
    env = tmp_path / ".env"
    env.write_text(f"# comment\nSOME_KEY={value}\nEMPTY=\nSHORT=abc\n", encoding="utf-8")
    vals = ms._env_values(env)
    assert set(vals) == {"SOME_KEY"}
    z = _zip(tmp_path / "leak.zip", {"run/trace.jsonl": f'{{"h": "{value}"}}'.encode()})
    found = ms.scan_zip(z, vals)
    assert [f.rule for f in found] == ["literal value of .env key SOME_KEY"]


def test_env_file_inside_the_zip_is_a_finding(ms, tmp_path):
    z = _zip(tmp_path / "e.zip", {"sub/.env": b"X=\n"})
    assert any("an .env file" in f.rule for f in ms.scan_zip(z, {}))


def test_nested_zip_is_scanned(ms, tmp_path):
    inner = _zip(tmp_path / "inner.zip", {"k.txt": ("gs" + "k_" + "E" * 30).encode()})
    z = _zip(tmp_path / "outer.zip", {"bundle.zip": inner.read_bytes()})
    assert "bundle.zip!k.txt" in [f.member for f in ms.scan_zip(z, {})]
