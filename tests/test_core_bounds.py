import numpy as np
import pytest

import flexscanx._core as core
from flexscanx import scan

# ---------------------------------------------------------------------------
# Binomial middle-p numerical correctness at extreme p values (S2-1 regression)
# ---------------------------------------------------------------------------


def test_binomial_middle_p_upper_extreme_p_near_zero():
    """binomial_middle_p_upper well above the mean (p near 0) should be near 0."""
    # X ~ Bin(1000, 1e-6): mean = 0.001. P(X > 5) + 0.5*P(X=5) is negligible.
    # Note: midp_upper(0) is NOT tiny — it equals P(X>0)+0.5*P(X=0) ≈ 0.5, so use k >> mean.
    result = core.binomial_middle_p_upper(5, 1000, 1e-6)
    assert 0.0 <= result <= 1.0
    assert result < 1e-10  # negligible upper tail far above the mean


def test_binomial_middle_p_lower_extreme_p_near_one():
    """The binomial lower mid-p does not underflow when p is close to 1."""
    # History: the native binom_cdf, removed as dead code in IA-33, once summed a
    # recurrence starting from (1 - p)^n, which underflows (0.01^50 at n = 50, p = 0.99)
    # and returned 0 instead of 1 - 0.99^50 = 0.395.  The exact values below guard the
    # live mid-p functions against the same failure; the identity lo + hi == 1 cannot,
    # because some branches compute one tail as 1 minus the other (IA-35, tests A F4).
    n = 1000
    p = 0.9999
    # k = n (all observations): lower-tail middle-p = F(n) - 0.5*PMF(n) = 1 - 0.5*p^n,
    # and p^n = 0.9999^1000 = exp(-0.10005) = 0.9048, so the value is 0.5476 (not ~1).
    # A range check also accepted the underflow result 0 this test guards against
    # (IA-35, tests A F4).
    result_k_n = core.binomial_middle_p_lower(n, n, p)
    assert result_k_n == pytest.approx(1.0 - 0.5 * p**n, rel=1e-12)
    assert result_k_n == pytest.approx(0.5475835532207218, rel=1e-12)

    # k = 0 (no observations): lower-tail middle-p = 0.5*P(X=0) = 0.5*(1-p)^n ≈ tiny
    result_k_0 = core.binomial_middle_p_lower(0, n, p)
    assert 0.0 <= result_k_0 <= 1.0
    assert result_k_0 < 1e-10  # (1-0.9999)^1000 = 1e-4000 ≈ 0


def test_binomial_middle_p_lower_plus_upper_equals_one():
    """midp_lower(ax) + midp_upper(ax) must equal 1 for all valid ax."""
    for n, p, k in [(10, 0.3, 5), (100, 0.9, 90), (50, 0.99, 49), (200, 0.01, 2)]:
        lo = core.binomial_middle_p_lower(k, n, p)
        hi = core.binomial_middle_p_upper(k, n, p)
        assert abs(lo + hi - 1.0) < 1e-10, f"n={n} p={p} k={k}: lo+hi={lo+hi}"


def test_poisson_middle_p_lower_plus_upper_equals_one():
    """Poisson midp_lower(ax) + midp_upper(ax) must equal 1."""
    for mean, k in [(1.5, 0), (10.0, 7), (100.0, 99), (0.01, 0)]:
        lo = core.poisson_middle_p_lower(k, mean)
        hi = core.poisson_middle_p_upper(k, mean)
        assert abs(lo + hi - 1.0) < 1e-10, f"mean={mean} k={k}: lo+hi={lo+hi}"


def test_poisson_middle_p_lower_zero_cases():
    """poisson_middle_p_lower(0, mean) must be 0.5*P(X=0) = 0.5*e^{-mean} > 0."""
    import math

    mean = 2.5
    result = core.poisson_middle_p_lower(0, mean)
    expected = 0.5 * math.exp(-mean)
    assert abs(result - expected) < 1e-12


# ---------------------------------------------------------------------------
# Regression: cache-reset and baseline precompute don't change scan results
# ---------------------------------------------------------------------------


def _make_chain(n):
    coords = np.column_stack([np.arange(n, dtype=float), np.zeros(n)])
    row_ptr = [0]
    col_idx = []
    for i in range(n):
        nbrs = []
        if i > 0:
            nbrs.append(i - 1)
        if i < n - 1:
            nbrs.append(i + 1)
        col_idx.extend(nbrs)
        row_ptr.append(len(col_idx))
    return coords, (row_ptr, col_idx)


def test_scan_results_unchanged_with_cache_llr_true_vs_false():
    """cache_candidate_llr=True must produce identical cluster areas to False."""
    coords, adjacency = _make_chain(10)
    observed = [8, 7, 1, 1, 1, 1, 1, 1, 1, 1]
    expected = [4.0] * 10

    res_cached = scan(
        coords=coords,
        adjacency=adjacency,
        observed=observed,
        expected=expected,
        simcount=0,
        seed=0,
        cache_candidate_llr=True,
    )
    res_nocache = scan(
        coords=coords,
        adjacency=adjacency,
        observed=observed,
        expected=expected,
        simcount=0,
        seed=0,
        cache_candidate_llr=False,
    )
    assert sorted(res_cached["area"]) == sorted(res_nocache["area"])
    assert abs(res_cached["stats"] - res_nocache["stats"]) < 1e-12


def test_scan_results_unchanged_binomial_cache_vs_nocache():
    """Binomial cache_candidate_llr=True == False."""
    coords, adjacency = _make_chain(8)
    observed = [8, 7, 2, 1, 1, 1, 1, 1]
    population = [10] * 8

    res_cached = scan(
        coords=coords,
        adjacency=adjacency,
        observed=observed,
        population=population,
        model="BINOMIAL",
        simcount=0,
        seed=0,
        cache_candidate_llr=True,
    )
    res_nocache = scan(
        coords=coords,
        adjacency=adjacency,
        observed=observed,
        population=population,
        model="BINOMIAL",
        simcount=0,
        seed=0,
        cache_candidate_llr=False,
    )
    assert sorted(res_cached["area"]) == sorted(res_nocache["area"])
    assert abs(res_cached["stats"] - res_nocache["stats"]) < 1e-12


def test_scan_results_unchanged_cold_spot():
    """COLD scan with cache == without cache."""
    coords, adjacency = _make_chain(10)
    observed = [1, 1, 1, 1, 1, 1, 1, 1, 8, 7]
    expected = [4.0] * 10

    res_cached = scan(
        coords=coords,
        adjacency=adjacency,
        observed=observed,
        expected=expected,
        clustertype="COLD",
        simcount=0,
        seed=0,
        cache_candidate_llr=True,
    )
    res_nocache = scan(
        coords=coords,
        adjacency=adjacency,
        observed=observed,
        expected=expected,
        clustertype="COLD",
        simcount=0,
        seed=0,
        cache_candidate_llr=False,
    )
    assert sorted(res_cached["area"]) == sorted(res_nocache["area"])
    assert abs(res_cached["stats"] - res_nocache["stats"]) < 1e-12


def test_stats_monotone_wrt_clustersize_hot():
    # A hot pair {2, 3}: raising clustersize from 1 to 2 must strictly raise the
    # statistic.  (The old data were rejected by the RESTRICTED gate, so both
    # runs returned 0 and the check was 0 >= 0; IA-35, tests A F3.)
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    row_ptr = [0, 1, 3, 5, 6]
    col_idx = [1, 0, 2, 1, 3, 2]
    observed = [1, 9, 9, 1]
    expected = [3.0, 4.0, 4.0, 3.0]
    res1 = scan(
        coords=coords,
        adjacency=(row_ptr, col_idx),
        observed=observed,
        expected=expected,
        model="POISSON",
        scanmethod="FLEXIBLE",
        stattype="RESTRICTED",
        clustertype="HOT",
        K=3,
        clustersize=1,
        simcount=0,
        knn_method="graph",
    )
    res2 = scan(
        coords=coords,
        adjacency=(row_ptr, col_idx),
        observed=observed,
        expected=expected,
        model="POISSON",
        scanmethod="FLEXIBLE",
        stattype="RESTRICTED",
        clustertype="HOT",
        K=3,
        clustersize=2,
        simcount=0,
        knn_method="graph",
    )
    assert res1["area"] == [2] and res2["area"] == [2, 3]
    assert 0.0 < res1["stats"] < res2["stats"]
