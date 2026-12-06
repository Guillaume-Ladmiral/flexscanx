"""Regression tests for the gate items of the 2026-11-22 integrated audit (IA-14)."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # Python 3.10: pytest itself depends on tomli there
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
checkout_only = pytest.mark.skipif(
    not (ROOT / "scripts").is_dir(), reason="requires development checkout files"
)


def test_bare_pytest_collects_only_the_tests_folder(tmp_path):
    """IA-14: the project's pytest settings keep collection inside ``tests/``.

    A scratch repository receives this project's ``[tool.pytest.ini_options]``
    unchanged, one test under ``tests/`` and one test module inside an audit
    scratch folder under ``archive/``. Collection from the scratch root must
    find only the first.
    """
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    options = config["tool"]["pytest"]["ini_options"]
    lines = ["[tool.pytest.ini_options]"]
    for key, value in options.items():
        if isinstance(value, list):
            rendered = "[" + ", ".join(f'"{item}"' for item in value) + "]"
        else:
            rendered = f'"{value}"'
        lines.append(f"{key} = {rendered}")
    (tmp_path / "pyproject.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_kept.py").write_text("def test_kept():\n    pass\n")
    scratch = tmp_path / "archive" / "reports" / "2026" / "audit" / "scratch"
    scratch.mkdir(parents=True)
    (scratch / "test_stray.py").write_text("def test_stray():\n    raise SystemExit(1)\n")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "tests/test_kept.py::test_kept" in proc.stdout
    assert "test_stray" not in proc.stdout


def _tracked_python_files(*folders: str) -> list[Path]:
    proc = subprocess.run(
        ["git", "ls-files", "-z", "--", *[f"{folder}/*.py" for folder in folders]],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    return [ROOT / name for name in proc.stdout.decode("utf-8").split("\0") if name]


def _imports_tomllib(node: ast.AST) -> bool:
    return isinstance(node, ast.Import) and any(alias.name == "tomllib" for alias in node.names)


def _falls_back_to_tomli(handler: ast.ExceptHandler) -> bool:
    caught = ast.unparse(handler.type) if handler.type is not None else ""
    if "ModuleNotFoundError" not in caught and "ImportError" not in caught:
        return False
    return any(
        isinstance(node, ast.Import)
        and any(a.name == "tomli" and a.asname == "tomllib" for a in node.names)
        for node in ast.walk(handler)
    )


@checkout_only
def test_no_test_or_script_needs_tomllib_on_python_3_10():
    """IA-12: tomllib exists only from Python 3.11; CI also tests 3.10.

    Every ``import tomllib`` in a tracked test or script must sit in a ``try``
    whose handler imports ``tomli as tomllib`` (pytest itself requires tomli on
    Python < 3.11).  A static check, because no 3.10 interpreter is available here.
    """
    offenders: list[str] = []
    files = _tracked_python_files("tests", "scripts")
    assert files
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        guarded: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Try) and any(_falls_back_to_tomli(h) for h in node.handlers):
                guarded.update(id(child) for stmt in node.body for child in ast.walk(stmt))
        for node in ast.walk(tree):
            if _imports_tomllib(node) and id(node) not in guarded:
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert offenders == []


@checkout_only
def test_tracked_python_parses_with_the_python_3_10_grammar():
    """IA-12: the declared minimum is Python 3.10 (``requires-python``)."""
    failures: list[str] = []
    for path in _tracked_python_files("src", "tests", "scripts"):
        try:
            ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 10))
        except SyntaxError as exc:
            failures.append(f"{path.relative_to(ROOT)}: {exc}")
    assert failures == []


@checkout_only
def test_release_sanity_mypy_step_accepts_the_tomli_fallback():
    """The IA-12 fallback re-binds ``tomllib``; release_sanity.py type-checks the
    script, and mypy reported ``no-redef`` until the fallback line was marked."""
    pytest.importorskip("mypy")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--ignore-missing-imports",
            "--no-error-summary",
            "scripts/verify_release_artifacts.py",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
