"""Independent controls for Poisson complement mass and Binomial gating tails."""

import csv
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import permutations, product
from math import comb, prod

import numpy as np
import pytest

import flexscanx as fx


@pytest.mark.parametrize("method", ["CIRCULAR", "FLEXIBLE"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "counts,exposure",
    [([1, 1], [1.0, 2.0**-j]) for j in (51, 52, 53, 60, 200)]
    + [([1000, 500], [scale, scale]) for scale in (1.0, 1e-306)]
    + [([0, 2], [1.0, 1e-16])],
)
def test_complementary_singletons(method, reverse, counts, exposure):
    if reverse:
        counts, exposure = counts[::-1], exposure[::-1]
    with localcontext() as ctx:
        ctx.prec = 90
        e = list(map(Decimal.from_float, exposure))
        rate = sum(counts) / sum(e)
        rates = [c / mass for c, mass in zip(counts, e)]
        score = sum(c * (r / rate).ln() for c, r in zip(counts, rates) if c)
        hot = int(rates[1] > rates[0])
        result = fx.scan(
            coords=[[0, 0], [1, 0]],
            adjacency=([0, 1, 2], [1, 0]),
            K=2,
            clustersize=1,
            observed=counts,
            expected=exposure,
            stattype="ORIGINAL",
            scanmethod=method,
            clustertype="BOTH",
            simcount=0,
            ratio_smoothing="NONE",
        )
        for tail, i in [("hot", hot), ("cold", 1 - hot)]:
            entry = result[tail]
            assert entry["area"] == [i + 1]
            assert entry["stats"] == pytest.approx(float(score), rel=2e-14)
            if rates[1 - i]:
                assert entry["Rate_Ratio"] == pytest.approx(float(rates[i] / rates[1 - i]), abs=0)


@pytest.mark.parametrize("method", ["CIRCULAR", "FLEXIBLE"])
@pytest.mark.parametrize("tiny", [2.0**-64, 1e-200, None])
def test_small_positive_llr_is_retained(method, tiny):
    if tiny is None:
        # Equal counts, exposures one float apart: log((e1+e2)^2/(4*e1*e2)).
        eps = np.spacing(1.0)
        y, e = [10**9, 10**9], [1.0, 1.0 + eps]
        reference = y[0] * np.log1p(eps * eps / (4 * e[1]))
    else:
        y, e = [100, 0], [1.0, tiny]
        reference = 100 * np.log1p(tiny)
    result = fx.scan(
        coords=[[0, 0], [1, 0]],
        adjacency=([0, 1, 2], [1, 0]),
        observed=y,
        expected=e,
        K=2,
        clustersize=1,
        scanmethod=method,
        stattype="ORIGINAL",
        clustertype="BOTH",
        simcount=0,
    )
    for tail, area in [("hot", [1]), ("cold", [2])]:
        assert result[tail]["area"] == area
        assert result[tail]["stats"] == pytest.approx(reference, rel=2e-14, abs=0)


@pytest.mark.parametrize("k", [0, 1, 2, 3, 12, 32, 33])
def test_sparse_binomial_midp(k):
    n = 2_000_000_000
    p = 1e-9 if k < 12 else k / n
    with localcontext() as ctx:
        ctx.prec = 90
        prob = Decimal.from_float(p)
        mass = (1 - prob) ** n
        lower = Decimal(0)
        for j in range(k):
            lower += mass
            mass *= (n - j) * prob / ((j + 1) * (1 - prob))
        lower += mass / 2
    assert fx._core.binomial_middle_p_lower(k, n, p) == pytest.approx(float(lower), abs=2e-14)
    assert fx._core.binomial_middle_p_upper(k, n, p) == pytest.approx(float(1 - lower), abs=2e-14)


@pytest.mark.parametrize("n", [1, 2, 4])
def test_rare_success_upper_endpoint(n):
    p = 1e-20
    assert fx._core.binomial_middle_p_upper(n, n, p) == pytest.approx(0.5 * p**n, rel=2e-14, abs=0)


def test_sparse_binomial_gate_changes_at_reference_threshold():
    # With 4 successes in 3e9 trials the first
    # area's lower mid-p is 0.37829878983296944 (90-digit mass recurrence).
    options = dict(
        coords=[[0, 0], [1, 0]],
        adjacency=([0, 1, 2], [1, 0]),
        observed=[2, 2],
        population=[2_000_000_000, 1_000_000_000],
        K=1,
        clustersize=1,
        model="BINOMIAL",
        clustertype="COLD",
        stattype="RESTRICTED",
        simcount=0,
    )
    assert fx.scan(**options, ralpha=0.3782987904)["area"] == [1]
    assert fx.scan(**options, ralpha=0.3782987897)["area"] == []


@pytest.mark.parametrize("p", [0.0009999999, 0.001, 0.0010000001, 0.9989999999, 0.9990000001])
def test_midp_transition_and_symmetry(p):
    n = 200_000
    reflected = p > 0.5
    q = 1 - p if reflected else p
    k = 201
    with localcontext() as ctx:
        ctx.prec = 90
        prob = Decimal.from_float(q)
        mass = (1 - prob) ** n
        lower = Decimal(0)
        for j in range(k):
            lower += mass
            mass *= (n - j) * prob / ((j + 1) * (1 - prob))
        lower += mass / 2
    method = fx._core.binomial_middle_p_upper if reflected else fx._core.binomial_middle_p_lower
    assert method(n - k if reflected else k, n, p) == pytest.approx(float(lower), abs=2e-14)


def test_binomial_fitted_null_and_finite_sample_size():
    from scipy.special import betainc

    n = (1, 1, 1, 10)
    states = list(product(*(range(m + 1) for m in n)))

    def profile(hits, trials):
        return Fraction(hits**hits * (trials - hits) ** (trials - hits), trials**trials)

    def maximum(y):
        total = sum(y)
        return max(
            [Fraction(1)]
            + [
                profile(hits, trials) * profile(total - hits, 13 - trials) / profile(total, 13)
                for hits, trials in zip(y, n)
                if hits * 13 > total * trials
            ]
        )

    ratios = [maximum(y) for y in states]
    alpha = 0.05
    finite = 0.0
    infinite = Fraction(0)
    observed = (1, 1, 1, 0)
    fitted_tail = 0.0
    for y, ratio in zip(states, ratios):
        fitted = Fraction(sum(y), 13)
        q = sum(
            prod(comb(m, k) for m, k in zip(n, z))
            * fitted ** sum(z)
            * (1 - fitted) ** (13 - sum(z))
            for z, r in zip(states, ratios)
            if r >= ratio
        )
        pop = Fraction(29, 50)
        weight = prod(comb(m, k) for m, k in zip(n, y)) * pop ** sum(y) * (1 - pop) ** (13 - sum(y))
        finite += float(weight) * betainc(9500, 500, float(1 - q))
        if q <= Fraction(1, 20):
            infinite += weight
        if y == observed:
            fitted_tail = float(q)
    assert finite == pytest.approx(0.05263652959405644, abs=2e-14)
    assert float(infinite) == pytest.approx(0.054033409826263284, abs=2e-14)
    settings = dict(
        coords=[[0, 0], [1, 0], [2, 0], [3, 0]],
        adjacency=([0, 1, 3, 5, 6], [1, 0, 2, 1, 3, 2]),
        observed=observed,
        population=n,
        stattype="ORIGINAL",
        model="BINOMIAL",
        K=1,
        clustersize=1,
        seed=42,
    )
    r = fx.scan(**settings, simcount=9999)
    assert r["scan_settings"]["null_parameters"] == "pooled_probability_fitted"
    # Six binomial sampling SDs plus the add-one resolution.
    assert abs(r["pval"] - fitted_tail) < 6 * np.sqrt(fitted_tail * (1 - fitted_tail) / 9999) + 1e-4
    cal = fx.calibrate_llr_threshold(**settings, n_sims=999, alpha=alpha)
    assert cal["fitted_common_probability"] == pytest.approx(3 / 13)
    attainable_scores = np.log([float(ratio) for ratio in ratios])
    assert min(abs(attainable_scores - cal["tau"])) < 2e-14


def test_square_circular_prefixes_and_whole_shells():
    xy = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    counts = np.array([1, 1, 9, 9])
    observed_maxima = Counter()
    for perm in permutations(range(4)):
        points, y = xy[list(perm)], counts[list(perm)]
        d2 = np.sum((points[:, None, :] - points) ** 2, axis=-1)
        h = fx.build_static(points, fx.csr_from_dense(d2 == 1), K=4)
        diagnostic = fx.describe_static(h)
        assert diagnostic["knn_tie_boundary_centers"] == 0
        assert diagnostic["circular_tie_interior_centers"] == 4
        assert diagnostic["circular_first_tied_prefix"] == 2
        prefixes = []
        shells = []
        for row in d2:
            order = np.argsort(row, kind="stable")
            prefixes.extend([order[:1], order[:2]])
            shells.extend(np.flatnonzero(row <= r) for r in set(row) if np.sum(row <= r) <= 2)

        def score(window):
            hits, expected = y[window].sum(), 5 * len(window)
            if hits <= expected:
                return 0
            return hits * np.log(hits / expected) + (20 - hits) * np.log(
                (20 - hits) / (20 - expected)
            )

        assert max(map(score, shells)) == pytest.approx(1.878375770)
        options = dict(
            handle=h, observed=y, expected=[5.0] * 4, clustersize=2, stattype="ORIGINAL", simcount=0
        )
        with pytest.warns(UserWarning, match="prefixes"):
            circ = fx.scan(**options, scanmethod="CIRCULAR")
        assert circ["stats"] == pytest.approx(max(map(score, prefixes)))
        observed_maxima[round(circ["stats"], 5)] += 1
        assert fx.scan(**options, scanmethod="FLEXIBLE")["stats"] == pytest.approx(7.36128414)
    assert observed_maxima == {1.87838: 6, 7.36128: 18}


def test_directional_thresholds_survive_both_series_export(tmp_path):
    options = dict(
        coords=[[0, 0], [1, 0], [2.1, 0], [4, 0]],
        adjacency=([0, 1, 3, 5, 6], [1, 0, 2, 1, 3, 2]),
        K=4,
        clustersize=1,
        stattype="ORIGINAL",
        clustertype="BOTH",
        simcount=199,
        seed=42,
        n_jobs_centers=1,
    )
    y, e = [12, 3, 3, 3], [4.0] * 4
    single = fx.scan(**options, observed=y, expected=e)
    series = fx.scan_series(**options, observed=[y], expected=[e])
    for result in [single, series["per_time"][0]]:
        assert [result[b]["pval"] for b in ("hot", "primary", "cold")] == [0.020, 0.025, 0.690]
    fx.write_clusters_csv(series, str(tmp_path / "p.csv"))
    with (tmp_path / "p.csv").open() as source:
        row = next(csv.DictReader(source))
    assert [float(row[k]) for k in ("pval_hot", "pval", "pval_cold")] == [0.020, 0.025, 0.690]


@pytest.mark.parametrize("method", ["CIRCULAR", "FLEXIBLE"])
@pytest.mark.parametrize("e", [1e-18, 1e-30, 1e-100])
def test_mixed_exposure_preserves_hot_singleton(method, e):
    # The outside group contains one case with exposure 1 + e.
    result = fx.scan(
        coords=[[0, 0], [1, 0], [2, 0]],
        adjacency=([0, 1, 3, 4], [1, 0, 2, 1]),
        K=1,
        clustersize=1,
        observed=[1, 1, 0],
        expected=[1, 1, e],
        stattype="ORIGINAL",
        clustertype="HOT",
        scanmethod=method,
        simcount=0,
    )
    assert result["stats"] == pytest.approx(np.log1p(e**2 / (4 * (1 + e))), rel=1e-14, abs=0)
    assert result["area"] == [1]


@pytest.mark.parametrize("scale", [1e-306, 1e-160, 1e160, 1e305])
def test_poisson_eb_ratio_and_interval_preserve_units(scale):
    options = dict(
        coords=[[0, 0], [1, 0]],
        adjacency=([0, 1, 2], [1, 0]),
        K=2,
        clustersize=1,
        observed=[1000, 500],
        stattype="ORIGINAL",
        clustertype="BOTH",
        simcount=0,
        ratio_smoothing="EB",
    )
    base = fx.scan(**options, expected=[1.0, 1.0])
    scaled = fx.scan(**options, expected=[scale, scale])
    for tail in ("hot", "cold"):
        assert (
            scaled[tail]["ratio_smoothing_applied"] == base[tail]["ratio_smoothing_applied"] == "EB"
        )
        for field in ("Rate_Ratio", "Rate_Ratio_CI", "stats"):
            assert scaled[tail][field] == pytest.approx(base[tail][field], rel=2e-14)


def test_eb_poisson_zero_excess_variance_preserves_fallback():
    for scale in (1.0, 1e-306, 1e305):
        result = fx.scan(
            coords=[[0, 0], [1, 0]],
            adjacency=([0, 1, 2], [1, 0]),
            observed=[2, 6],
            expected=[scale, scale],
            K=2,
            clustersize=1,
            stattype="ORIGINAL",
            simcount=0,
            ratio_smoothing="EB",
        )
        assert result["ratio_smoothing_applied"] == "NONE"
        assert result["Rate_Ratio"] == 3
        assert result["Rate_Ratio_CI"] is None
