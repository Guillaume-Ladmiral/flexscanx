"""Regression tests for developer-script items of the 2026-11-22 integrated audit (IA-36)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bench_sweeps_several_k_values():
    """R25: a single handle built for max(K) made every smaller K fail."""
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/bench.py",
            "--grid",
            "3",
            "--K",
            "2",
            "3",
            "--clustersize",
            "2",
            "--simcounts",
            "0",
            "--repeat",
            "1",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    rows = json.loads(proc.stdout)
    assert sorted(row["K"] for row in rows) == [2, 3]


def test_perf_curves_sweeps_several_k_values(tmp_path):
    out = tmp_path / "curves.json"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/perf_curves.py",
            "--grid",
            "3",
            "--K",
            "2",
            "3",
            "--simcounts",
            "0",
            "--repeats",
            "1",
            "--out",
            str(out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "wrote 2 rows" in proc.stdout


def test_debug_log_parser_reads_the_current_native_format(tmp_path):
    """R36: the parser expected an obsolete format and found no rows in current logs."""
    log = tmp_path / "debug.log"
    log.write_text(
        "[flexscanx][debug_prune] scanner=flexible model=poisson tail=hot stat=restricted "
        "centers_scanned=4 centers_skipped=1 dfs_nodes_expanded=12 bound_prunes=0 "
        "center_ub_prunes=2 best_updates=3\n"
        "unrelated line\n"
        "[flexscanx][debug_prune] scanner=circular model=binomial tail=cold stat=original "
        "centers_scanned=9 centers_skipped=0 dfs_nodes_expanded=20 best_updates=5\n",
        encoding="utf-8",
    )
    module = _load("summarize_perf_test", "scripts/summarize_perf.py")
    frame = module.parse_debug_logs([str(log)])
    assert frame["scanner"].tolist() == ["flexible", "circular"]
    assert frame["centers_scanned"].tolist() == [4, 9]
    assert frame.loc[0, "center_ub_prunes"] == 2
