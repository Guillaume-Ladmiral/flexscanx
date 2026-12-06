"""Boundary regressions for geometric membership and numerical input contracts."""

import math
from decimal import Decimal, localcontext

import numpy as np
import pytest

import flexscanx as fx
from flexscanx.sequence import seq_dist_matrix_info

CHAIN = ([0, 1, 3, 5, 6], [1, 0, 2, 1, 3, 2])
COORDS = [[0, 0], [1, 0], [3, 0], [6, 0]]


@pytest.mark.parametrize("backend", ["kdtree", "balltree"])
@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e155])
def test_knn_at_extreme_scales(scale, backend):
    if backend == "balltree":
        pytest.importorskip("sklearn.neighbors")
    points = np.array([[0, 0], [3, 0], [1, 0], [1, 1]]) * scale
    for radius in [np.inf, scale, np.nextafter(scale, 0), 1.5 * scale]:
        # Scalar hypot keeps the radius boundary meaningful in original units.
        edges = [set() for _ in points]
        for i, point in enumerate(points):
            ordered = sorted((math.dist(point, p), j) for j, p in enumerate(points) if j != i)
            distance, j = ordered[0]
            if distance <= radius:
                edges[i].add(j)
                edges[j].add(i)
        ptr, cols = fx.csr_knn_from_coords(points, 1, radius=radius, backend=backend)
        assert [set(cols[a:b]) for a, b in zip(ptr, ptr[1:])] == edges


@pytest.mark.parametrize("scale", [1e-200, 1e-24, 1.0, 1e24, 1e155])
def test_native_geometry_reports_distances_in_original_units(scale):
    for radius in [np.inf, scale, np.nextafter(scale, 0)]:
        handle = fx.build_static(
            [[0, 0], [scale, 0]], ([0, 1, 2], [1, 0]), K=2, clusterradius=radius
        )
        info = fx._core.DescribeUniverse(handle, 0)
        assert info["flexible"] == info["circular_order"] == ([0, 1] if radius >= scale else [0])
        expected = [0.0, scale] if radius >= scale else [0.0]
        assert info["circular_dist"] == expected
        assert info["circular_dist2"] == [x * x for x in expected]


@pytest.mark.parametrize("scale", [1e-300, 1.0, 1e308])
def test_distance_moments_under_rescaling(scale):
    d = np.array([[0, 0.5, 1], [0.5, 0, 0.5], [1, 0.5, 0]]) * scale
    with localcontext() as ctx:
        ctx.prec = 80
        vals = [Decimal.from_float(float(x)) for x in d[np.triu_indices(3, 1)]]
        mean = sum(vals) / len(vals)
        std = (sum((v - mean) ** 2 for v in vals) / len(vals)).sqrt()
    info = seq_dist_matrix_info(d)
    assert info["mean"] == pytest.approx(float(mean), rel=1e-15, abs=0)
    assert info["std"] == pytest.approx(float(std), rel=1e-15, abs=0)


@pytest.mark.parametrize("value", [0.0, np.finfo(float).max])
def test_equal_distance_moments(value):
    d = np.full((4, 4), value)
    np.fill_diagonal(d, 0.0)
    info = seq_dist_matrix_info(d)
    assert info["mean"] == info["median"] == value
    assert info["std"] == 0


@pytest.mark.parametrize("workers", [1, 2])
def test_each_slice_has_its_own_exposure_total(workers):
    h = fx.build_static(COORDS, CHAIN, K=4)
    opts = dict(handle=h, clustersize=1, simcount=0, stattype="ORIGINAL")
    y = [[3, 1, 0, 0], [0, 0, 1, 3]]
    e = np.full((2, 4), 3e307)
    result = fx.scan_series(observed=y, expected=e, n_jobs_time=workers, **opts)
    for row, counts, exposure in zip(result["per_time"], y, e):
        single = fx.scan(observed=counts, expected=exposure, **opts)
        assert (row["area"], row["stats"]) == (single["area"], single["stats"])
    e[1] = 1e308
    with pytest.raises(ValueError, match="total overflows"):
        fx.scan_series(observed=y, expected=e, n_jobs_time=workers, **opts)


@pytest.fixture
def settings():
    return dict(handle=fx.build_static(COORDS, CHAIN, K=4), clustersize=1, stattype="ORIGINAL")


def _binomial_call(api, observed, population, settings):
    args = dict(observed=observed, population=population, model="BINOMIAL", **settings)
    if api == "native":
        return fx._core.ScanSlice(
            settings["handle"], observed, population, {"model": "BINOMIAL", "stattype": "ORIGINAL"}
        )["stats"]
    if api == "cv":
        return fx.cv_glm_gain(observed, population, [1, 0, 0, 0], model="BINOMIAL", k=2, seed=42)[
            "d_ll"
        ]
    if api == "calibrate":
        return fx.calibrate_llr_threshold(**args, K=4, n_sims=9, alpha=0.2, seed=42)["tau"]
    if api == "series":
        args.update(observed=[observed], population=[population])
        return fx.scan_series(**args, simcount=0)["per_time"][0]["stats"]
    return fx.scan(**args, simcount=0)["stats"]


@pytest.mark.parametrize("api", ["scan", "series", "native", "cv", "calibrate"])
def test_integer_trial_contract(api, settings):
    observed = [2, 1, 1, 0]
    assert math.isfinite(_binomial_call(api, observed, [4.0] * 4, settings))
    for invalid in [4 - 1e-10, 4 + 1e-10, 2**31]:
        with pytest.raises(ValueError, match="integer|int32|int range"):
            _binomial_call(api, observed, [invalid] * 4, settings)


@pytest.mark.parametrize("api", ["scan", "series", "native", "cv", "calibrate"])
@pytest.mark.parametrize("container", [list, np.array, lambda x: np.array(x, dtype=object)])
def test_reject_complex_before_conversion(api, container, settings):
    bad_counts = container([np.complex64(2 + 3j), 1, 1, 0])
    with pytest.raises(ValueError, match="real"):
        _binomial_call(api, bad_counts, [4] * 4, settings)
    bad_trials = container([np.complex128(4), 4, 4, 4])
    with pytest.raises(ValueError, match="real"):
        _binomial_call(api, [2, 1, 1, 0], bad_trials, settings)


def test_tuner_validates_slices_individually():
    y = np.array([[3, 1, 0, 0], [0, 0, 1, 3]])
    opts = dict(coords=np.array(COORDS), adjacency=CHAIN, stattype="ORIGINAL", K_start=4, S_start=1)
    e = np.full_like(y, 3e307, dtype=float)
    result = fx.find_stable_params_all_series(observed=y, expected=e, **opts)
    singles = [fx.find_stable_params_all(observed=c, expected=x, **opts) for c, x in zip(y, e)]
    assert [r["selection"]["best"] for r in result["per_time"]] == [s["best"] for s in singles]


def test_predictive_poisson_means_are_invariant_to_exposure_units():
    def gain(scale):
        return fx.cv_glm_gain([1000, 500, 1000, 500], [scale] * 4, [1, 0, 1, 0], k=2, seed=42)

    expected = 1000 * math.log(1000 / 750) + 500 * math.log(500 / 750)
    for scale in (1.0, 1e-306):
        result = gain(scale)
        for fold in result["folds"]:
            assert fold["d_ll"] == pytest.approx(expected, rel=1e-13)


def test_poisson_graph_diagnostics_preserve_finite_results():
    y = [1000, 999, 1000, 999]
    for e in (1e-306, 1.0, 1e307):
        result = fx.boundary_contrast(y, [e] * 4, *CHAIN, [1, 0, 1, 0])
        assert result["mean_delta"] == pytest.approx(1 / e, rel=1e-13, abs=0)
        assert result["mean_z"] == pytest.approx(1 / math.sqrt(e) / math.sqrt(2), rel=1e-13, abs=0)
        assert result["std_delta"] == result["std_z"] == 0
        assert fx.morans_I_within(y, [e] * 4, *CHAIN, [1] * 4) == pytest.approx(-1.0)


def test_condensed_distances_need_a_square_matrix_for_summary():
    with pytest.raises(ValueError, match="square matrix"):
        seq_dist_matrix_info(np.array([0.5, 1.0, 0.5]))


@pytest.mark.parametrize("backend", ["kdtree", "balltree"])
def test_graph_can_resolve_small_distances_in_a_wide_extent(backend):
    if backend == "balltree":
        pytest.importorskip("sklearn.neighbors")
    points = [[0, 0], [3e-200, 0], [1e-200, 0], [1e155, 0]]
    # The distant point is an island at this radius; the first three remain ordered.
    assert fx.csr_knn_from_coords(points, 1, backend=backend, radius=2.5e-200) == (
        [0, 1, 2, 4, 4],
        [2, 2, 0, 1],
    )


def test_boundary_contrast_graph_of_islands():
    result = fx.boundary_contrast([1, 1], [1, 1], [0, 0, 0], [], [1, 0])
    assert result == {
        "n_edges": 0,
        "mean_delta": 0.0,
        "std_delta": 0.0,
        "mean_z": 0.0,
        "std_z": 0.0,
    }


@pytest.mark.parametrize("api", ["scan", "series", "native", "cv", "calibrate"])
def test_exact_trials_before_float_conversion(api, settings):
    from fractions import Fraction

    counts = [2, 1, 1, 0]
    for value in (
        Decimal("4.0000000000000001"),
        Fraction(4 * 2**60 + 1, 2**60),
        np.nextafter(np.longdouble(4), np.longdouble(5)),
    ):
        with pytest.raises(ValueError, match="integer"):
            _binomial_call(api, counts, [value, 4, 4, 4], settings)
    assert _binomial_call(api, counts, [Decimal("4.0")] * 4, settings) == _binomial_call(
        api, counts, [4] * 4, settings
    )


def test_cv_identical_models_with_extreme_fold_likelihoods():
    result = fx.cv_glm_gain([1, 1], [1e-306, 1e100], [1, 1], k=2, seed=42)
    assert result["d_ll"] == result["d_dev"] == 0
    assert all(row["d_ll"] == row["d_dev"] == 0 for row in result["folds"])


def test_cv_retains_other_folds_gain_with_overflowing_shared_prediction():
    # The fold trained on rows 0/1 has identical rates. The other training fold
    # fits one positive rate, giving a finite, nonzero gain on the tiny exposures.
    result = fx.cv_glm_gain(
        [1, 1, 0, 1], [1e-306, 1e-306, 1e100, 1e-306], [0, 1, 0, 1], k=2, seed=42
    )
    gain = math.log1p(1 / 1e-12) - 1
    assert result["d_ll"] == pytest.approx(gain / 2, rel=1e-14)
    assert sorted(row["d_ll"] for row in result["folds"]) == pytest.approx([0, gain])


def test_tree_radius_queries_preserve_translation_work(monkeypatch):
    from scipy import spatial

    sizes = []

    class CountingTree(spatial.cKDTree):
        def query_ball_point(self, *args, **kwargs):
            result = super().query_ball_point(*args, **kwargs)
            sizes.append(len(result))
            return result

    monkeypatch.setattr(spatial, "cKDTree", CountingTree)
    n = 256
    pts = np.column_stack((np.arange(n), np.zeros(n)))
    reference = fx.csr_knn_from_coords(pts, 1, backend="kdtree")
    at_origin = sum(sizes)
    sizes.clear()
    assert fx.csr_knn_from_coords(pts + [0, 1e20], 1, backend="kdtree") == reference
    assert sum(sizes) == at_origin == 3 * n - 2
