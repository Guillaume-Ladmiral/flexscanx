import numpy as np

import flexscanx as p


def test_scan_secondary_all_smoke():
    """secondary="ALL" enumerates every remaining disjoint cluster; a number caps it.

    IA-35 (FX-27): the old body checked only that a primary existed and never read
    ``secondaries`` (which, on its RESTRICTED fixture, was empty).
    """
    x = np.array([[float(i), 0.0] for i in range(6)])
    row_ptr = [0, 1, 3, 5, 7, 9, 10]
    col_idx = [1, 0, 2, 1, 3, 2, 4, 3, 5, 4]
    observed = [14, 3, 11, 3, 3, 12]  # three hot areas: 1, 6 and 3 (1-based)
    expected = [5.0] * 6

    def run(secondary):
        return p.scan(
            coords=x,
            adjacency=(row_ptr, col_idx),
            observed=observed,
            expected=expected,
            model="POISSON",
            scanmethod="FLEXIBLE",
            stattype="ORIGINAL",
            clustertype="HOT",
            clustersize=1,
            K=3,
            secondary=secondary,
            simcount=99,
            seed=1,
        )

    res_all = run("ALL")
    assert res_all["scan_settings"]["secondary"] == 6  # "ALL" resolves to N
    assert res_all["area"] == [1]
    secondaries = res_all["secondaries"]
    assert [s["area"] for s in secondaries] == [[6], [3]]
    stats = [res_all["stats"], *(s["stats"] for s in secondaries)]
    assert stats == sorted(stats, reverse=True)
    for s in secondaries:
        assert s["pval"] == s["rank"] / 100
    capped = run(1)
    assert [s["area"] for s in capped["secondaries"]] == [[6]]


def test_root_public_api_excludes_removed_wrappers():
    assert not hasattr(p, "scan_all")
    assert not hasattr(p, "select_scan_and_plot")
