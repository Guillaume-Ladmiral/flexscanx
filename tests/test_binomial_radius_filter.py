import numpy as np

import flexscanx as p


def _line_graph_coords():
    # Three points on a line: 0 -- 1 -------- 2
    # Distances: d(0,1)=2, d(1,2)=8, d(0,2)=10
    coords = np.array([[0.0, 0.0], [2.0, 0.0], [10.0, 0.0]])
    row_ptr = [0, 1, 3, 4]
    col_idx = [1, 0, 2, 1]
    return coords, (row_ptr, col_idx)


def _kwargs(res: dict) -> dict:
    """Rebuild the scan call from the recorded settings of *res*."""
    coords, adjacency = _line_graph_coords()
    s = res["scan_settings"]
    return dict(
        coords=coords,
        adjacency=adjacency,
        observed=[2, 8, 7],
        population=[10.0, 10.0, 10.0],
        model="BINOMIAL",
        rantype="BINOMIAL",
        scanmethod="FLEXIBLE",
        stattype=s["stattype"],
        clustertype="HOT",
        K=3,
        clustersize=3,
        ralpha=s["ralpha"],
        simcount=0,
        knn_method="graph",
    )


def test_binomial_flexible_original_respects_radius():
    coords, adjacency = _line_graph_coords()
    observed = [2, 8, 7]  # without a radius the best cluster is {2, 3}
    population = [10.0, 10.0, 10.0]

    res = p.scan(
        coords=coords,
        adjacency=adjacency,
        observed=observed,
        population=population,
        model="BINOMIAL",
        rantype="BINOMIAL",
        scanmethod="FLEXIBLE",
        stattype="ORIGINAL",
        clustertype="HOT",
        K=3,
        clustersize=3,
        clusterradius=3.0,  # include neighbor at distance 2, exclude at distance 8
        simcount=0,
        knn_method="graph",
    )
    # The radius is what keeps area 3 out: without it the optimum is {2, 3}
    # (IA-35, tests A F2: on the old data area 3 never won, radius or not).
    assert res["area"] == [2]
    unlimited = p.scan(**{**_kwargs(res), "clusterradius": float("inf")})
    assert unlimited["area"] == [2, 3]
    assert unlimited["stats"] > res["stats"]


def test_binomial_flexible_restricted_respects_radius():
    coords, adjacency = _line_graph_coords()
    observed = [2, 8, 7]  # without a radius the best cluster is {2, 3}
    population = [10.0, 10.0, 10.0]

    res = p.scan(
        coords=coords,
        adjacency=adjacency,
        observed=observed,
        population=population,
        model="BINOMIAL",
        rantype="BINOMIAL",
        scanmethod="FLEXIBLE",
        stattype="RESTRICTED",
        clustertype="HOT",
        K=3,
        clustersize=3,
        clusterradius=3.0,
        ralpha=1.0,  # disable gating for this test
        simcount=0,
        knn_method="graph",
    )
    # The radius is what keeps area 3 out: without it the optimum is {2, 3}
    # (IA-35, tests A F2: on the old data area 3 never won, radius or not).
    assert res["area"] == [2]
    unlimited = p.scan(**{**_kwargs(res), "clusterradius": float("inf")})
    assert unlimited["area"] == [2, 3]
    assert unlimited["stats"] > res["stats"]
