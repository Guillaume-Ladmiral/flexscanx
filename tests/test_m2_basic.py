import numpy as np
import pytest

import flexscanx._core as core


def test_flexible_cold_restricted_toy():
    # 4-node chain, designed with low counts to allow cold gating
    x = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    row_ptr = [0, 1, 3, 5, 6]
    col_idx = [1, 0, 2, 1, 3, 2]
    observed = [0, 1, 2, 3]
    expected = [5.0, 5.0, 5.0, 5.0]

    h = core.BuildStatic(x, row_ptr, col_idx, 3, float("inf"))
    settings = {
        "ralpha": 0.2,
        "clustersize": 3,
        "scanmethod": "FLEXIBLE",
        "stattype": "RESTRICTED",
        "clustertype": "COLD",
    }
    res = core.ScanSlice(h, observed, expected, settings)
    # Exact answer (IA-35, tests A F10: only "stats >= 0" was checked).  Total 6
    # cases over expected 20, so each area's null mean is 1.5.  Area 1 (0 cases)
    # passes the cold gate (lower mid-p 0.5*exp(-1.5) = 0.11 < 0.2); area 2 does not
    # (exp(-1.5)*(1 + 0.75) = 0.39).  LLR({1}) = 6*ln(6/4.5).
    assert res["area"] == [1]
    assert res["stats"] == pytest.approx(6.0 * np.log(6.0 / 4.5), rel=1e-12)


def test_circular_hot_restricted_prefixes():
    x = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    row_ptr = [0, 1, 3, 4]
    col_idx = [1, 0, 2, 1]
    observed = [10, 6, 1]
    expected = [5.0, 5.0, 5.0]

    h = core.BuildStatic(x, row_ptr, col_idx, 3, float("inf"))
    settings = {
        "ralpha": 0.2,
        "clustersize": 3,
        "scanmethod": "CIRCULAR",
        "stattype": "RESTRICTED",
        "clustertype": "HOT",
    }
    res = core.ScanSlice(h, observed, expected, settings)
    assert "area" in res and len(res["area"]) >= 1
