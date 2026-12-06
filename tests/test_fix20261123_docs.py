"""Regression tests for documentation items of the 2026-11-22 integrated audit.

IA-13: the signature checker also checks arrow-less signature blocks, and the
complete workflow example runs.  IA-41: the "Fast Scan" example runs.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
checkout_only = pytest.mark.skipif(
    not (ROOT / "scripts").is_dir(), reason="requires development checkout files"
)
API_REFERENCE = ROOT / "API_REFERENCE.md"

_CHECKER_DRIVER = (
    "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[2]);"
    " import check_docs_signatures as c;"
    " c.DOC_SIGNATURES = {Path(sys.argv[1]): c.DOCUMENTED_SIGNATURES}; sys.exit(c.main())"
)


def _run_checker_on(doc_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", _CHECKER_DRIVER, str(doc_path), str(ROOT / "scripts")],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=ROOT,
    )


@checkout_only
def test_signature_checker_reports_a_stale_arrowless_block(tmp_path):
    """IA-13: a signature block without "-> ..." is still compared with the code."""
    text = API_REFERENCE.read_text(encoding="utf-8")
    current = "    cmaps=('Reds', 'Blues'),\n"
    assert text.count(current) == 1  # only the plot_both_membership block
    stale = text.replace(current, "")
    doc = tmp_path / "API_REFERENCE.md"
    doc.write_text(stale, encoding="utf-8")
    proc = _run_checker_on(doc)
    assert proc.returncode == 1, proc.stdout
    assert "plot_both_membership parameter order/name drift" in proc.stdout


@checkout_only
def test_signature_checker_accepts_the_current_reference(tmp_path):
    doc = tmp_path / "API_REFERENCE.md"
    doc.write_text(API_REFERENCE.read_text(encoding="utf-8"), encoding="utf-8")
    proc = _run_checker_on(doc)
    assert proc.returncode == 0, proc.stdout


def _block_after(marker: str) -> str:
    text = API_REFERENCE.read_text(encoding="utf-8")
    start = text.index(marker)
    match = re.compile(r"```python\n(.*?)```", flags=re.DOTALL).search(text, start)
    assert match is not None
    return match.group(1)


def _grid(side: int):
    coords = np.array([[i % side, i // side] for i in range(side * side)], dtype=float)
    import flexscanx as flx

    row_ptr, col_idx = flx.csr_knn_from_coords(coords, 4)
    return coords, row_ptr, col_idx


def test_fast_scan_example_runs():
    """IA-41: the example passes the required clustersize and runs as documented."""
    code = _block_after("**Fast Scan (No Monte Carlo)**:")
    import flexscanx as flx

    coords, row_ptr, col_idx = _grid(6)
    rng = np.random.default_rng(1)
    expected = np.full(36, 5.0)
    observed = rng.poisson(expected)
    namespace = dict(
        flx=flx,
        np=np,
        coords=coords,
        row_ptr=row_ptr,
        col_idx=col_idx,
        observed=observed,
        expected=expected,
    )
    exec(compile(code, "API_REFERENCE.md: Fast Scan", "exec"), namespace)
    assert isinstance(namespace["is_significant"], (bool, np.bool_))
    assert namespace["cal"]["alpha_attainable"] <= 0.05


def test_complete_workflow_example_runs(tmp_path, monkeypatch):
    """IA-13: the end-to-end example runs; only its data placeholders are replaced."""
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("matplotlib")
    from shapely.geometry import box

    code = _block_after("## Complete Workflow Example")
    placeholder_obs = "observed_TN = ...  # shape (12, N)"
    placeholder_exp = "expected_TN = ..."
    assert placeholder_obs in code and placeholder_exp in code
    side = 6
    n = side * side
    rng = np.random.default_rng(7)
    expected_tn = np.full((12, n), 6.0)
    observed_tn = rng.poisson(expected_tn)
    observed_tn[:, [14, 15, 20, 21]] += 14  # a persistent, clearly significant HOT block
    code = code.replace(placeholder_obs, "observed_TN = _observed_tn").replace(
        placeholder_exp, "expected_TN = _expected_tn"
    )
    gdf = gpd.GeoDataFrame(
        {"id": list(range(1, n + 1))},
        geometry=[
            box(
                0.01 * (i % side), 0.01 * (i // side), 0.01 * (i % side + 1), 0.01 * (i // side + 1)
            )
            for i in range(n)
        ],
        crs="EPSG:4326",
    )
    monkeypatch.chdir(tmp_path)
    gdf.to_file("regions.geojson", driver="GeoJSON")
    namespace = {"_observed_tn": observed_tn, "_expected_tn": expected_tn}
    import matplotlib.pyplot as plt

    try:
        exec(compile(code, "API_REFERENCE.md: Complete Workflow Example", "exec"), namespace)
    finally:
        plt.close("all")
    assert (tmp_path / "map_t11.png").exists()
    assert namespace["sequences"].shape[1] == 12


# ---------------------------------------------------------------------------
# IA-41 (2): the scan() docstring states the handle-reuse rule the code enforces.
# ---------------------------------------------------------------------------


def _handle_problem():
    import flexscanx as flx

    coords, row_ptr, col_idx = _grid(4)
    handle = flx.build_static(coords, (row_ptr, col_idx), K=5, knn_mode="K_FIXED")
    observed = np.random.default_rng(3).poisson(np.full(16, 5.0))
    base = dict(handle=handle, observed=observed, expected=np.full(16, 5.0), simcount=0)
    return flx, coords, (row_ptr, col_idx), base


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ("coords", "caller-supplied coords"),
        ("adjacency", "caller-supplied adjacency"),
        ("knn_refill_force", "explicit knn_refill_force"),
        ("knn_method", "knn_method other than 'graph'"),
    ],
)
def test_handle_rejects_any_build_time_input_even_an_identical_one(extra, message):
    flx, coords, adjacency, base = _handle_problem()
    value = {
        "coords": coords,
        "adjacency": adjacency,
        "knn_refill_force": False,
        "knn_method": "geometry",
    }[extra]
    with pytest.raises(ValueError, match=message):
        flx.scan(**base, **{extra: value})


def test_handle_accepts_k_radius_and_mode_only_when_they_agree():
    flx, _coords, _adjacency, base = _handle_problem()
    flx.scan(**base, K=5, clusterradius=float("inf"), knn_mode="K_FIXED", knn_method="graph")
    with pytest.raises(ValueError, match="incompatible requested K"):
        flx.scan(**base, K=4)
    with pytest.raises(ValueError, match="incompatible requested clusterradius"):
        flx.scan(**base, clusterradius=2.0)
    with pytest.raises(ValueError, match="incompatible requested knn_mode"):
        flx.scan(**base, knn_mode="K_REFILL")


def test_scan_docstring_states_the_enforced_handle_rule():
    """Guards the documented wording that IA-41 corrected (a deliberate text check)."""
    import flexscanx as flx

    doc = " ".join(flx.scan.__doc__.split())
    assert "*coords* and *adjacency* must be omitted" in doc
    assert "explicit *knn_refill_force*" in doc
    assert "may be repeated only when they agree with the handle" in doc


# ---------------------------------------------------------------------------
# IA-38 / IA-42 / IA-37: documents that drifted from the code they describe.
# ---------------------------------------------------------------------------


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _pyproject() -> dict:
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10: pytest itself depends on tomli there
        import tomli as tomllib
    return tomllib.loads(_read("pyproject.toml"))


@checkout_only
def test_recorded_traminex_pin_matches_the_enforced_pin():
    """IA-38 (A2, FD-08): ECOSYSTEM.md and the changelog named an older pin."""
    from .traminex_parity_utils import TRAMINEX_TESTED_COMMIT

    ecosystem = _read("ECOSYSTEM.md")
    assert f"The current parity pin is traminex `{TRAMINEX_TESTED_COMMIT}`" in ecosystem
    # The newest changelog section that has entries: "Unreleased", or right after a
    # release, when "Unreleased" is empty, the newest release.
    sections = _read("CHANGELOG.md").split("## Unreleased", 1)[1].split("\n## ")
    newest = sections[0] if sections[0].strip() else sections[1]
    assert f"Advance the test-time traminex pin to `{TRAMINEX_TESTED_COMMIT}`" in newest


def test_changelog_versioning_note_names_the_declared_version():
    """IA-38 (A3, FD-07): the note said 0.3.0 while pyproject.toml declares 0.3.3."""
    version = _pyproject()["project"]["version"]
    note = _read("CHANGELOG.md").split("## Unreleased", 1)[0]
    assert f"(currently **{version}**)" in note
    assert "audit/*/VERIFICATION.md" not in note  # the audit/ tree left the repository


def test_readme_strict_parity_sentence_is_complete():
    """IA-38 (A7, FD-06): the sentence ended in a colon followed by an unrelated paragraph."""
    readme = _read("README.md")
    head, tail = readme.split("Strict parity runs verify the imported traminex checkout", 1)
    first_line = tail.split("\n", 1)[1]
    assert first_line.strip(), "the colon must be followed by the description"
    assert "git rev-parse HEAD" in tail.split("\n\n", 1)[0]


@checkout_only
def test_developer_guide_names_every_package_module():
    """IA-38 (FD-01): eight live modules were missing from the architecture section."""
    guide = _read("docs/DEVELOPER_GUIDE.md")
    modules = sorted(p.name for p in (ROOT / "src" / "flexscanx").glob("*.py"))
    missing = [name for name in modules if name not in guide]
    assert len(modules) >= 22
    assert missing == []


@checkout_only
def test_developer_guide_lists_every_extra_and_runtime_dependency():
    """IA-38 (FD-04) and IA-42 (SciPy): the extras list and dependency line were incomplete."""
    project = _pyproject()["project"]
    guide = _read("docs/DEVELOPER_GUIDE.md")
    for extra in project["optional-dependencies"]:
        assert f"python -m pip install .[{extra}]" in guide, extra
    assert "Dependencies: numpy, pandas and SciPy." in guide
    assert {d.split(">")[0] for d in project["dependencies"]} == {"numpy", "pandas", "scipy"}


@checkout_only
def test_developer_guide_states_the_interpreter_and_geodata_variables():
    """IA-38 (A5, ENV-01): the datasci interpreter alone cannot import flexscanx."""
    guide = _read("docs/DEVELOPER_GUIDE.md")
    assert "`./.venv/bin/python`" in guide
    assert "cannot\nimport `flexscanx`" in guide or "cannot import `flexscanx`" in guide
    assert "PROJ_DATA=" in guide and "GDAL_DATA=" in guide


def test_environment_manifest_covers_every_extra():
    """IA-38 (FD-03): the manifest claimed all optional dependencies but lacked two."""
    project = _pyproject()["project"]
    env_lines = {
        line.strip()[2:].split("=")[0]
        for line in _read("environment.yml").splitlines()
        if line.strip().startswith("- ")
    }
    wanted = set()
    for deps in [project["dependencies"], *project["optional-dependencies"].values()]:
        wanted |= {d.split(">")[0].split("[")[0] for d in deps}
    assert sorted(wanted - env_lines) == []
    assert "pip install flexscanx[" not in _read("environment.yml")  # not on PyPI


@checkout_only
def test_scripts_readme_inventories_helpers_and_dataset_users():
    """IA-38 (FD-09): two helpers and three dataset-dependent scripts were not listed."""
    readme = _read("scripts/README.md")
    scripts = ROOT / "scripts"
    for path in sorted([*scripts.glob("*.ps1"), *scripts.glob("*.bat")]):
        assert f"`{path.name}`" in readme, path.name
    users = sorted(
        p.name for p in scripts.glob("*.py") if "NYS_Cancer" in p.read_text(encoding="utf-8")
    )
    assert len(users) == 4
    for name in users:
        assert f"`{name}`" in readme, name


def test_source_digest_docstring_states_the_recursive_scope():
    """IA-38 (FD-15): the docstring described a flat glob; the build recurses."""
    import flexscanx._core as core

    nested = [
        p
        for p in (ROOT / "src" / "flexscanx_core").rglob("*")
        if p.suffix in {".cpp", ".hpp", ".in"} and p.parent.name != "flexscanx_core"
    ]
    assert nested, "the distinction matters only while subfolders hold sources"
    doc = " ".join(core.source_digest.__doc__.split())
    assert "subfolders included" in doc


def test_series_summary_index_is_zero_based_and_rank_one_based():
    """IA-38 (FD-30): the behaviour the guide and docstring now state."""
    import flexscanx as flx

    series = flx.scan_series(
        coords=[[0.0, 0.0], [1.0, 0.1], [2.0, 0.5], [4.0, 0.4]],
        adjacency=([0, 1, 3, 5, 6], [1, 0, 2, 1, 3, 2]),
        observed=[[1, 2, 8, 9], [9, 9, 1, 1]],
        expected=[[5.0] * 4] * 2,
        K=4,
        clustersize=2,
        simcount=0,
        secondary=2,
    )
    df = flx.summarize_result(series)
    assert list(df.index.names) == ["time", "cluster"]
    for t in (0, 1):
        block = df.loc[t]
        assert list(block.index) == list(range(len(block)))
        assert list(block["Rank"]) == list(range(1, len(block) + 1))
    assert "0-based row positions" in flx.summarize_result.__doc__


def test_metrics_give_zero_expected_areas_ratio_and_residual_zero():
    """IA-38 (FD-31): the documented zero-expected convention of the metrics."""
    import flexscanx as flx

    rp, ci = [0, 1, 3, 4], [1, 0, 2, 1]
    out = flx.boundary_contrast([5, 9, 3], [0.0, 3.0, 3.0], rp, ci, [1, 0, 0])
    assert out["mean_delta"] == pytest.approx(0.0 - 3.0)  # member ratio 0, neighbour 9/3
    rp4, ci4 = [0, 1, 3, 5, 6], [1, 0, 2, 1, 3, 2]
    a = flx.morans_I_within([5, 9, 3, 4], [0.0, 3.0, 3.0, 2.0], rp4, ci4, [1, 1, 1, 0])
    b = flx.morans_I_within([50, 9, 3, 4], [0.0, 3.0, 3.0, 2.0], rp4, ci4, [1, 1, 1, 0])
    assert a == b  # the zero-expected area's residual is 0 whatever it observed
    for fn in (flx.boundary_contrast, flx.morans_I_within, flx.cv_glm_gain):
        assert "expected* values of zero are" in " ".join(fn.__doc__.split())


def test_documents_no_longer_cite_the_removed_audit_tree_as_a_path():
    """IA-38 (FD-05): `audit/` left the tree on 2026-10-26; cite it through git history."""
    text = _read("docs/TRAMINEX_SEQUENCE_PROVENANCE.md")
    assert "`audit/whole_codebase_audit_and_fix_20260907" not in text
    assert "git show a1109cf^:audit/whole_codebase_audit_and_fix_20260907" in text


@checkout_only
def test_notes_do_not_claim_visit_once_enumeration_or_scale_drift():
    """IA-37: K is not the maximum cluster size; the enumeration is not visit-once;
    rescaling expected does not move the LLR or the MULTINOMIAL p-value."""
    memo = _read("vignettes/notes/Pruning_Heuristics_Memo.qmd")
    assert "visit-once" not in memo
    assert "maximum cluster size K" not in memo
    parity = _read("vignettes/notes/HOT_ORIGINAL_Parity_Otani_Takahashi_2021.qmd")
    assert "will drift" not in parity
    assert "refill only matters" not in parity


def test_both_report_tables_are_documented_as_truncated():
    """IA-42: the reference said the BOTH tables retain every branch cluster."""
    text = _read("API_REFERENCE.md")
    assert "retain every branch cluster" not in text
    assert "at most\n`table_max_rows` rows" in text


def test_migration_guide_does_not_claim_scans_call_ensure_projected():
    """IA-42: no scan path calls ensure_projected; scan_from_geodataframe raises."""
    text = _read("docs/MIGRATION_FROM_RFLEXSCAN.md")
    assert "warns (`ensure_projected`)" not in text
    assert "`scan_from_geodataframe` raises on a geographic CRS" in text


def test_scan_docstring_does_not_claim_conditional_reproduces_old_values():
    """Verification V-01: the conditional null does not reproduce older releases'
    secondary p-values, so the docstring must not claim it does (a text check)."""
    import flexscanx as flx

    doc = " ".join(flx.scan.__doc__.split())
    assert "reproduce the old secondary p-values" not in doc
    assert "reproduce" not in doc.split("``'conditional'``", 1)[1].split("Returns", 1)[0]
