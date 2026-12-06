import numpy as np
import pytest

scipy = pytest.importorskip("scipy")  # skip if SciPy not installed

from flexscanx import scan  # noqa: E402


def test_scan_geometry_knn_smoke():
    # 3x3 grid coords
    xs, ys = np.meshgrid(np.arange(3), np.arange(3))
    coords = np.column_stack([xs.ravel(), ys.ravel()])
    N = coords.shape[0]
    observed = [5] * N
    expected = [5.0] * N
    # Plant a small hot spot at center
    observed[4] = 12
    res = scan(
        coords=coords,
        adjacency=None,  # ignored in geometry mode
        observed=observed,
        expected=expected,
        model="POISSON",
        scanmethod="FLEXIBLE",
        stattype="RESTRICTED",
        clustertype="HOT",
        clustersize=4,
        clusterradius=float("inf"),
        ralpha=0.5,
        K=4,
        knn_method="geometry",
        knn_mode="K_FIXED",
        simcount=0,
    )
    # The planted centre (0-based 4, 1-based 5) is the cluster on its own: its
    # neighbours are at the overall mean.  (IA-35, tests A F10: the old check's two
    # clauses were the same condition, and any cluster containing 5 passed.)
    m = 5.0 * 52.0 / 45.0  # null mean of each area
    assert res["area"] == [5]
    assert res["stats"] == pytest.approx(12 * np.log(12 / m) + 40 * np.log(40 / (52 - m)))
