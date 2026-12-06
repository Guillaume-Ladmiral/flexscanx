"""Regression tests for low-severity scan-API items of the 2026-11-22 integrated audit.

IA-17 provenance of the neighbour mode; IA-20 names; IA-23 both_parallel in
one-sided scan_series; IA-30 (FX-10) mc_progress validation.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

import flexscanx as flx


def _grid(side: int):
    coords = np.array([[i % side, i // side] for i in range(side * side)], dtype=float)
    rp, ci = flx.csr_knn_from_coords(coords, 4)
    return coords, (rp, ci)


def test_provenance_says_whether_refill_was_built_under_the_guardrail():
    """IA-17: beyond N = 5,000 the K_REFILL extended list is not built (guardrail)."""
    rng = np.random.default_rng(2)
    n = 5001
    coords = rng.uniform(0, 100, size=(n, 2))
    rp, ci = flx.csr_knn_from_coords(coords, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        big = flx.scan(
            coords=coords,
            adjacency=(rp, ci),
            observed=rng.poisson(np.full(n, 5.0)),
            expected=np.full(n, 5.0),
            K=3,
            clustersize=1,
            simcount=0,
        )
    assert big["scan_settings"]["knn_mode"] == "K_REFILL"
    assert big["scan_settings"]["knn_refill_enabled"] is False
    coords_s, adj_s = _grid(4)
    small = flx.scan(
        coords=coords_s,
        adjacency=adj_s,
        observed=np.full(16, 5),
        expected=np.full(16, 5.0),
        K=4,
        clustersize=2,
        simcount=0,
    )
    assert small["scan_settings"]["knn_refill_enabled"] is True
    fixed = flx.scan(
        coords=coords_s,
        adjacency=adj_s,
        observed=np.full(16, 5),
        expected=np.full(16, 5.0),
        K=4,
        clustersize=2,
        simcount=0,
        knn_mode="K_FIXED",
    )
    assert fixed["scan_settings"]["knn_refill_enabled"] is False


@pytest.mark.parametrize("bad", [1, 2.5, None, float("nan"), b"x"])
def test_non_string_names_are_rejected(bad):
    """IA-20: names are labels; a non-string one would break strict JSON."""
    coords, adj = _grid(2)
    names = ["a", "b", "c", bad]
    with pytest.raises(ValueError, match=r"names\[3\] must be a string"):
        flx.scan(
            coords=coords,
            adjacency=adj,
            observed=[5, 5, 5, 9],
            expected=[5.0] * 4,
            K=4,
            clustersize=2,
            simcount=0,
            names=names,
        )


def test_string_names_serialise_to_strict_json():
    coords, adj = _grid(2)
    res = flx.scan(
        coords=coords,
        adjacency=adj,
        observed=[5, 5, 5, 20],
        expected=[5.0] * 4,
        K=4,
        clustersize=2,
        simcount=0,
        names=["a", "b", np.str_("c"), "d"],
    )
    json.dumps(res, allow_nan=False)
    assert res["name"] == ["d"]


def test_both_parallel_does_not_throttle_a_one_sided_series():
    """IA-23: scan keeps the requested centre threads for one-sided scans; so must scan_series."""
    coords, adj = _grid(3)
    observed = np.full((2, 9), 5)
    expected = np.full((2, 9), 5.0)
    common = dict(
        coords=coords,
        adjacency=adj,
        K=4,
        clustersize=2,
        simcount=0,
        n_jobs_centers=4,
        both_parallel=True,
    )
    single = flx.scan(observed=observed[0], expected=expected[0], **common)
    series = flx.scan_series(observed=observed, expected=expected, **common)
    assert single["scan_settings"]["n_jobs_centers"] == 4
    assert series["scan_settings"]["n_jobs_centers"] == 4


def test_non_callable_mc_progress_is_rejected_before_scanning():
    """IA-30 (FX-10): it used to fail inside the native Monte Carlo loop."""
    coords, adj = _grid(2)
    with pytest.raises(TypeError, match="mc_progress must be callable"):
        flx.scan(
            coords=coords,
            adjacency=adj,
            observed=[5, 5, 5, 9],
            expected=[5.0] * 4,
            K=4,
            clustersize=2,
            simcount=19,
            mc_progress="report",
        )


# ---------------------------------------------------------------------------
# IA-30: FD-26 (one message for one misuse), FD-27 (validate before building),
# FD-28 (membership dtype message).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "extra"),
    [
        ("BINOMIAL", {"expected": [5.0] * 4}),
        ("BINOMIAL", {"expected": [5.0] * 4, "population": [20] * 4}),
        ("POISSON", {"expected": [5.0] * 4, "population": [20] * 4}),
    ],
)
def test_cross_model_misuse_gives_one_message_everywhere(model, extra):
    """FD-26: scan and scan_series worded the same misuse differently."""
    coords, adj = _grid(2)
    messages = []
    with pytest.raises(ValueError) as single:
        flx.scan(
            coords=coords,
            adjacency=adj,
            observed=[1, 2, 3, 4],
            model=model,
            K=4,
            clustersize=2,
            simcount=0,
            **extra,
        )
    messages.append(str(single.value))
    series_extra = {k: [v] for k, v in extra.items()}
    with pytest.raises(ValueError) as series:
        flx.scan_series(
            coords=coords,
            adjacency=adj,
            observed=[[1, 2, 3, 4]],
            model=model,
            K=4,
            clustersize=2,
            simcount=0,
            **series_extra,
        )
    messages.append(str(series.value))
    assert messages[0] == messages[1]


def test_scan_from_geodataframe_rejects_internal_kwargs_before_building_the_graph(monkeypatch):
    """FD-27: the contiguity graph was built before forbidden kwargs were rejected."""
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    import flexscanx.graph as graph

    def must_not_run(*args, **kwargs):
        raise AssertionError("contiguity built before the kwargs check")

    monkeypatch.setattr(graph, "csr_from_geodataframe_contiguity", must_not_run)
    gdf = gpd.GeoDataFrame(
        {"id": [1, 2]}, geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)], crs="EPSG:32618"
    )
    with pytest.raises(TypeError, match="'coords' is built internally"):
        flx.scan_from_geodataframe(
            gdf, observed=[1, 2], expected=[1.0, 1.0], id_col="id", coords=[[0, 0], [1, 0]]
        )


def test_scan_checks_observed_length_before_building_or_warning():
    """FD-27: the length check came after the handle build and the cost warnings."""
    coords, adj = _grid(2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="observed length"):
            flx.scan(
                coords=coords,
                adjacency=adj,
                observed=[1, 2, 3],
                expected=[1.0] * 3,
                K=4,
                clustersize=2,
                simcount=0,
                enable_frame_ub_prune=True,
            )
    assert [str(w.message) for w in caught] == []


def test_float_membership_message_names_the_dtype():
    """FD-28: float 0.0/1.0 membership was rejected as 'must contain only 0 or 1'."""
    with pytest.raises(ValueError, match="integer or boolean"):
        flx.conductance([0, 1, 2], [1, 0], np.array([0.0, 1.0]))


def test_scan_series_checks_observed_width_before_building():
    """FD-27 sibling (final review): scan() rejected a short observed vector early
    with a ValueError; scan_series let it reach the native layer (RuntimeError)."""
    coords, adj = _grid(2)
    common = dict(coords=coords, adjacency=adj, K=4, clustersize=2, simcount=0)
    with pytest.raises(
        ValueError, match=r"observed length mismatch: got 3, expected N=4"
    ) as single:
        flx.scan(observed=[1, 2, 3], expected=[1.0] * 3, **common)
    with pytest.raises(
        ValueError, match=r"observed length mismatch: got 3, expected N=4"
    ) as series:
        flx.scan_series(observed=[[1, 2, 3]], expected=[[1.0] * 3], **common)
    assert str(series.value) == str(single.value)
