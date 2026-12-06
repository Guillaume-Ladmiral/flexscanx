"""Regression tests for BOTH-result significance (2026-11-22 integrated audit).

IA-05: BOTH plots decide significance from the envelope's two-sided values only, and
one-sided values that are shown are labelled one-sided.
IA-16: no BOTH secondary is returned whose reported (two-sided) p-value exceeds
``secondary_p_stop``.
"""

from __future__ import annotations

import numpy as np
import pytest

import flexscanx as flx
from flexscanx._result_format import _build_both_result

gpd = pytest.importorskip("geopandas")
pytest.importorskip("matplotlib")
from shapely.geometry import box  # noqa: E402

SIDE = 4


def _grid_gdf():
    n = SIDE * SIDE
    return gpd.GeoDataFrame(
        {"id": list(range(1, n + 1))},
        geometry=[box(i % SIDE, i // SIDE, i % SIDE + 1, i // SIDE + 1) for i in range(n)],
        crs="EPSG:32618",
    )


def _p04_like_both_result() -> dict:
    """The audit's probe p04 case: HOT one-sided p 0.045, BOTH two-sided p 0.125."""
    hot = {"type": "HOT", "area": [7, 11], "stats": 6.1, "pval": 0.045, "secondaries": []}
    cold = {"type": "COLD", "area": [3], "stats": 1.2, "pval": 0.62, "secondaries": []}
    primary = dict(hot, pval=0.125, pval_hot=0.045, pval_cold=0.62)
    return {"type": "BOTH", "primary_type": "HOT", "primary": primary, "hot": hot, "cold": cold}


def _drawn_layers(result: dict, significance_alpha):
    import matplotlib.pyplot as plt

    from flexscanx.plotting import plot_all_both_clusters

    fig, ax = plot_all_both_clusters(
        _grid_gdf(),
        result,
        "id",
        overlay=True,
        significance_alpha=significance_alpha,
        show_legend=False,
        return_fig=True,
    )
    try:
        return len(ax.collections)
    finally:
        plt.close(fig)


def test_both_plot_ignores_a_one_sided_pass_when_two_sided_fails():
    """IA-05: one-sided 0.045 <= 0.05 < two-sided 0.125 draws nothing at alpha 0.05."""
    result = _p04_like_both_result()
    assert _drawn_layers(result, 0.05) == 1  # base outlines only


def test_both_plot_draws_the_envelope_when_its_two_sided_value_passes():
    result = _p04_like_both_result()
    assert _drawn_layers(result, 0.2) == 2  # base + the HOT envelope cluster


def test_both_plot_without_filter_draws_both_directional_diagnostics():
    result = _p04_like_both_result()
    assert _drawn_layers(result, None) == 3  # base + HOT union + COLD union


def test_both_report_labels_directional_p_values_as_one_sided(monkeypatch, tmp_path):
    """IA-05: the HOT/COLD maps of a BOTH report show one-sided values, labelled so."""
    import flexscanx.plotting as plotting
    from flexscanx.report import export_cluster_report

    titles: list[str] = []
    original = plotting.plot_cluster_membership

    def recording(*args, **kwargs):
        titles.append(str(kwargs.get("title")))
        return original(*args, **kwargs)

    monkeypatch.setattr(plotting, "plot_cluster_membership", recording)
    export_cluster_report(_grid_gdf(), _p04_like_both_result(), "id", str(tmp_path / "r.png"))
    p_titles = [t for t in titles if "p=" in t]
    assert p_titles, titles
    assert all("one-sided p=" in t for t in p_titles), p_titles


def _sub_result(direction: str, stats: float, secondary_stats: list[float], sim_max):
    sim = np.asarray(sim_max, dtype=float)

    def one_sided(value: float) -> dict:
        rank = 1 + int(np.count_nonzero(sim >= value))
        return {"rank": rank, "pval": rank / (sim.size + 1)}

    return {
        "type": direction,
        "area": [1],
        "stats": stats,
        **one_sided(stats),
        "secondaries": [
            {"area": [i + 2], "stats": value, **one_sided(value)}
            for i, value in enumerate(secondary_stats)
        ],
        "sim_max": sim.tolist(),
    }


def test_both_secondary_p_stop_uses_the_reported_two_sided_value():
    """IA-16: secondaries are cut where their two-sided p exceeds the stop.

    HOT null maxima are small and COLD ones large, so a HOT secondary with
    statistic 5 has one-sided p 1/20 = 0.05 (it passed the native one-sided stop)
    but two-sided p 11/20 = 0.55 against max(hot, cold).
    """
    hot_null = [1.0] * 19
    cold_null = [9.0] * 10 + [0.5] * 9
    res_hot = _sub_result("HOT", 20.0, [5.0], hot_null)
    res_cold = _sub_result("COLD", 3.0, [], cold_null)
    assert res_hot["secondaries"][0]["pval"] == pytest.approx(0.05)
    both = _build_both_result(res_hot, res_cold, secondary_p_stop=0.05)
    assert both["primary"]["secondaries"] == []
    # The directional branch keeps its one-sided diagnostics, which passed the stop.
    assert both["hot"]["secondaries"][0]["pval"] == pytest.approx(0.05)
    kept = _build_both_result(
        _sub_result("HOT", 20.0, [5.0], hot_null),
        _sub_result("COLD", 3.0, [], cold_null),
        secondary_p_stop=0.6,
    )
    assert [s["pval"] for s in kept["primary"]["secondaries"]] == [pytest.approx(11 / 20)]


def test_both_scan_never_returns_a_secondary_above_secondary_p_stop():
    """IA-16, end to end: the audit's probe p12 generator, which found a reported 0.145."""
    r = np.random.default_rng(404)
    checked = 0
    for _trial in range(30):
        n = 20
        coords = r.uniform(0, 10, size=(n, 2))
        rp, ci = flx.csr_knn_from_coords(coords, 3)
        expected = np.full(n, 6.0)
        rr = np.ones(n)
        rr[r.choice(n, 4, replace=False)] = r.uniform(1.5, 2.5, 4)
        observed = r.poisson(expected * rr)
        res = flx.scan(
            coords=coords,
            adjacency=(rp, ci),
            observed=observed,
            expected=expected,
            K=4,
            clustersize=2,
            clustertype="BOTH",
            simcount=199,
            seed=9,
            secondary="ALL",
            secondary_p_stop=0.05,
        )
        for secondary in res["primary"].get("secondaries", []):
            checked += 1
            assert secondary["pval"] <= 0.05, secondary
    assert checked > 0


def test_both_scan_series_never_returns_a_secondary_above_secondary_p_stop():
    """IA-16 sibling path: scan_series applies the same two-sided stop per slice."""
    r = np.random.default_rng(404)
    slices = []
    coords = None
    for trial in range(67):
        n = 20
        trial_coords = r.uniform(0, 10, size=(n, 2))
        rp_t, ci_t = flx.csr_knn_from_coords(trial_coords, 3)
        expected = np.full(n, 6.0)
        rr = np.ones(n)
        rr[r.choice(n, 4, replace=False)] = r.uniform(1.5, 2.5, 4)
        observed = r.poisson(expected * rr)
        if trial == 66:  # a winning-branch secondary with one-sided p 0.03 that the
            # two-sided stop must remove (found by scripts/search_ia16_series_case.py in
            # the record folder, after IA-04 changed the gate)
            coords, rp, ci = trial_coords, rp_t, ci_t
            slices = [observed, observed[::-1].copy(), observed]
    res = flx.scan_series(
        coords=coords,
        adjacency=(rp, ci),
        observed=np.vstack(slices),
        expected=np.full((3, 20), 6.0),
        K=4,
        clustersize=2,
        clustertype="BOTH",
        simcount=199,
        seed=9,
        secondary="ALL",
        secondary_p_stop=0.05,
    )
    directional = 0
    for entry in res["per_time"]:
        for secondary in entry["primary"].get("secondaries", []):
            assert secondary["pval"] <= 0.05, secondary
        # Non-vacuous: the winning branch holds secondaries that passed the native
        # one-sided stop, so the two-sided stop had something to decide.
        directional += len(entry[entry["primary_type"].lower()].get("secondaries", []))
    assert directional > 0


def test_both_envelope_secondaries_ignore_secondary_null_as_documented():
    """Final review: the envelope's secondaries are always ranked against the
    combined two-sided full null; secondary_null affects only the hot and cold
    sub-results (now stated in scan()'s docstring and the API reference)."""
    import warnings

    side = 6
    n = side * side
    coords = np.array([[i % side, i // side] for i in range(n)], float)
    coords += np.random.default_rng(0).uniform(0, 1e-3, (n, 2))
    rp, ci = flx.csr_knn_from_coords(coords, 4)
    rng = np.random.default_rng(4)
    expected = np.full(n, 5.0)
    observed = rng.poisson(expected)
    observed[[7, 8, 13]] += 9
    observed[[27, 28]] = 0
    runs = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for null in ("full", "conditional"):
            runs[null] = flx.scan(
                coords=coords,
                adjacency=(rp, ci),
                observed=observed,
                expected=expected,
                clustertype="BOTH",
                K=6,
                clustersize=3,
                simcount=99,
                seed=2,
                secondary=4,
                secondary_null=null,
            )

    def pvals(part):
        return [s["pval"] for s in part.get("secondaries") or []]

    assert pvals(runs["full"]["primary"]) == pvals(runs["conditional"]["primary"])
    assert pvals(runs["full"]["primary"])  # the envelope has secondaries to compare
    assert pvals(runs["full"]["cold"]) != pvals(runs["conditional"]["cold"])
