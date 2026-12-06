"""Regression tests for IA-08 (cluster_pool on scan_series BOTH entries)."""

from __future__ import annotations

import flexscanx as flx

COORDS4 = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]
ADJ4 = ([0, 1, 3, 5, 6], [1, 0, 2, 1, 3, 2])
BOTH_KW = dict(
    coords=COORDS4,
    adjacency=ADJ4,
    K=4,
    clustersize=2,
    stattype="ORIGINAL",
    clustertype="BOTH",
    simcount=0,
)


def _pool(result) -> list[list[int]]:
    return sorted(sorted(s) for s in flx.cluster_pool(result))


def test_series_both_pool_keeps_both_branches_like_a_single_both_result():
    """IA-08: the register's case, [[1, 2], [3, 4]] for both forms."""
    single = flx.scan(observed=[1, 2, 8, 9], expected=[5.0] * 4, **BOTH_KW)
    series = flx.scan_series(observed=[[1, 2, 8, 9]], expected=[[5.0] * 4], **BOTH_KW)
    assert _pool(single) == [[1, 2], [3, 4]]
    assert _pool(series) == _pool(single)


def test_series_both_pool_collects_every_slice():
    series = flx.scan_series(
        observed=[[1, 2, 8, 9], [9, 8, 2, 1]], expected=[[5.0] * 4] * 2, **BOTH_KW
    )
    assert _pool(series) == [[1, 2], [3, 4]]  # exact duplicates removed across slices
    assert len(flx.cluster_pool(series, exact_dedup=False)) == 4


# ---------------------------------------------------------------------------
# IA-10: grid_search_stable and screen_stable_significant honour coverage_floor.
# ---------------------------------------------------------------------------
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flexscanx._stability import StabilityThresholds, match_clusters_jaccard  # noqa: E402


def _p14_problem():
    r = np.random.default_rng(12)
    n = 30
    coords = r.uniform(0, 10, size=(n, 2))
    rp, ci = flx.csr_knn_from_coords(coords, 4)
    expected = np.full(n, 5.0)
    observed = r.poisson(expected * np.where(np.arange(n) < 5, 2.0, 1.0))
    return dict(coords=coords, adjacency=(rp, ci), observed=observed, expected=expected)


def _reference_coverage(problem, floor):
    """Coverage against the (8, 3) anchor, computed outside grid_search_stable."""
    pools = {}
    for k in (4, 6, 8):
        for s in (2, 3):
            res = flx.scan(
                **problem,
                K=k,
                clustersize=s,
                clustertype="HOT",
                simcount=0,
                secondary="ALL",
                knn_mode="K_FIXED",
            )
            pools[(k, s)] = flx.cluster_pool(res)
    return [
        match_clusters_jaccard(pools[(k, s)], pools[(8, 3)], coverage_floor=floor).coverage
        for k in (4, 6, 8)
        for s in (2, 3)
    ]


def test_grid_search_stable_uses_the_requested_coverage_floor():
    """The audit's probe p14: coverage 1.0 everywhere at floor 0.5, lower at 0.9."""
    problem = _p14_problem()
    kw = dict(K_grid=[4, 6, 8], S_grid=[2, 3], clustertype="HOT")
    strict = flx.grid_search_stable(**problem, **kw, coverage_floor=0.9)
    reference = _reference_coverage(problem, 0.9)
    assert strict["coverage"].tolist() == pytest.approx(reference)
    assert min(reference) < 0.9  # the floor changes the result on this data
    default = flx.grid_search_stable(**problem, **kw)
    assert default["coverage"].tolist() == pytest.approx(_reference_coverage(problem, 0.5))


def test_screen_stable_significant_passes_the_thresholds_floor():
    problem = _p14_problem()
    lax = dict(mean_jaccard=0.0, min_jaccard=0.0, coverage=0.0, count_tol=100)
    out = flx.screen_stable_significant(
        **problem,
        K_grid=[4, 6, 8],
        S_grid=[2, 3],
        clustertype="HOT",
        alpha=0.5,
        simcount=19,
        seed=3,
        thresholds=StabilityThresholds(**lax, coverage_floor=0.9),
    )
    reference = dict(
        zip([(k, s) for k in (4, 6, 8) for s in (2, 3)], _reference_coverage(problem, 0.9))
    )
    assert not out.empty
    for k, s, coverage in zip(out["K"], out["S"], out["coverage"]):
        assert coverage == pytest.approx(reference[(int(k), int(s))])


def test_screen_rejects_a_coverage_floor_that_contradicts_thresholds():
    with pytest.raises(ValueError, match="coverage_floor"):
        flx.screen_stable_significant(
            **_p14_problem(),
            K_grid=[4],
            S_grid=[2],
            simcount=0,
            thresholds=StabilityThresholds(coverage_floor=0.9),
            coverage_floor=0.5,
        )


# ---------------------------------------------------------------------------
# IA-22: find_stable_params_all_series rejects the wrong-model denominator.
# IA-30 (FX-16): find_stable_params_all validates its adjacency.
# IA-42: the default K_min floor is 1 + require_K_gt_S.
# ---------------------------------------------------------------------------


def test_series_tuning_rejects_expected_together_with_population():
    coords, adj = COORDS4, ADJ4
    obs = np.array([[1, 2, 8, 9], [2, 1, 9, 8]])
    with pytest.raises(ValueError, match="'population' parameter is not accepted for POISSON"):
        flx.find_stable_params_all_series(
            observed=obs,
            expected=np.full((2, 4), 5.0),
            population=np.full((2, 4), 20),
            coords=coords,
            adjacency=adj,
        )
    with pytest.raises(ValueError, match="'expected' is not accepted for BINOMIAL"):
        flx.find_stable_params_all_series(
            observed=obs,
            expected=np.full((2, 4), 5.0),
            population=np.full((2, 4), 20),
            coords=coords,
            adjacency=adj,
            model="BINOMIAL",
        )


@pytest.mark.parametrize(
    "adjacency",
    [
        None,  # the audit's case: "cannot unpack non-iterable NoneType object"
        ([0, 1, 2, 3, 4],),
        ([0, 1, 2, 3, 4], [9, 0, 1, 2]),
        ([0, 1, 1, 1, 1], [1]),
        ([0, 2, 2], [1, 0]),
    ],
)
def test_find_stable_params_all_validates_adjacency(adjacency):
    with pytest.raises(ValueError, match="adjacency|row_ptr|col_idx|symmetric"):
        flx.find_stable_params_all(
            coords=COORDS4, adjacency=adjacency, observed=[1, 2, 8, 9], expected=[5.0] * 4
        )


def test_default_k_min_floor_follows_require_k_gt_s():
    from flexscanx.tuning import _normalize_tuning_bounds

    assert (
        _normalize_tuning_bounds(
            N=4, K_start=None, S_start=None, K_min=None, S_min=None, require_K_gt_S=False
        )[2]
        == 1
    )
    assert (
        _normalize_tuning_bounds(
            N=4, K_start=None, S_start=None, K_min=None, S_min=None, require_K_gt_S=True
        )[2]
        == 2
    )


@pytest.mark.parametrize("model", [" binomial ", "BINOMIALX"])
def test_series_tuner_rejects_an_unknown_model_name_as_scan_does(model):
    """FD-29: the series tuner upper-cased the name and treated anything that was
    not exactly "BINOMIAL" as POISSON, so a padded or misspelt name got the
    misleading "population is not accepted for POISSON".  It now gives scan()'s
    "Unknown model" message (the package-wide rule: names are not stripped)."""
    coords = np.array([[float(i), 0.0] for i in range(6)])
    adjacency = ([0, 1, 3, 5, 7, 9, 10], [1, 0, 2, 1, 3, 2, 4, 3, 5, 4])
    observed = np.array([[9, 2, 2, 2, 2, 2]])
    population = np.full((1, 6), 20.0)
    with pytest.raises(ValueError) as from_scan:
        flx.scan(
            coords=coords,
            adjacency=adjacency,
            observed=observed[0],
            population=population[0],
            model=model,
            K=3,
            clustersize=2,
            simcount=0,
        )
    with pytest.raises(ValueError) as from_tuner:
        flx.find_stable_params_all_series(
            observed=observed,
            population=population,
            coords=coords,
            adjacency=adjacency,
            K_start=3,
            S_start=2,
            model=model,
        )
    assert str(from_tuner.value) == str(from_scan.value)
    assert "Unknown model" in str(from_tuner.value)
