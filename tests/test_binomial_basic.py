import numpy as np
import pytest

import flexscanx as p


def test_binomial_flexible_restricted_hot():
    # Small toy: populations are larger than observed
    x = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    row_ptr = [0, 1, 3, 4]
    col_idx = [1, 0, 2, 1]
    observed = [5, 2, 1]
    population = [20.0, 20.0, 20.0]
    res = p.scan(
        coords=x,
        adjacency=(row_ptr, col_idx),
        observed=observed,
        population=population,
        model="BINOMIAL",
        rantype="BINOMIAL",
        scanmethod="FLEXIBLE",
        stattype="RESTRICTED",
        clustertype="HOT",
        clustersize=3,
        ralpha=0.2,
        K=3,
    )

    # Exact answer (IA-35, tests A F10: "len(area) >= 1" accepted any cluster).
    # Binomial LLR of {1}: 5 of 20 inside, 3 of 40 outside, 8 of 60 overall.
    def xlogx(a, b):
        return a * np.log(a / b) if a > 0 else 0.0

    n, m, total_n, total_m = 5, 20, 8, 60
    llr = (
        xlogx(n, m)
        + xlogx(m - n, m)
        + xlogx(total_n - n, total_m - m)
        + xlogx(total_m - m - (total_n - n), total_m - m)
        - xlogx(total_n, total_m)
        - xlogx(total_m - total_n, total_m)
    )
    assert res["area"] == [1]
    assert res["stats"] == pytest.approx(llr, rel=1e-12)
