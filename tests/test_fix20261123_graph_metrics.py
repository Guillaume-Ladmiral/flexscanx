"""Regression tests for graph-metric items of the 2026-11-22 integrated audit.

IA-06: ``boundary_contrast`` orients every cut edge inside minus outside.
"""

from __future__ import annotations

import pytest

import flexscanx._graph_metrics as gm
from flexscanx import boundary_contrast

# Path 0 - 1 - 2 as CSR.
PATH_ROW_PTR = [0, 1, 3, 4]
PATH_COL_IDX = [1, 0, 2, 1]


@pytest.fixture(params=["compiled_if_available", "pure_python"])
def implementation(request, monkeypatch):
    """Run each check through the numba kernel (when present) and the Python loop."""
    if request.param == "pure_python":
        monkeypatch.setattr(gm, "_bc_core", None)
    return request.param


def test_middle_cluster_with_rates_1_3_1_has_contrast_2(implementation):
    """IA-06: both edges are 3 - 1 = 2 inside minus outside; the old mean was 0."""
    out = boundary_contrast([1, 3, 1], [1.0, 1.0, 1.0], PATH_ROW_PTR, PATH_COL_IDX, [0, 1, 0])
    assert out["n_edges"] == 2
    assert out["mean_delta"] == pytest.approx(2.0)
    assert out["std_delta"] == pytest.approx(0.0)
    assert out["mean_z"] == pytest.approx(2.0 / 2.0**0.5)


@pytest.mark.parametrize(
    ("observed", "membership"),
    [
        ([3, 1, 1], [1, 0, 0]),  # cluster is the lowest-numbered area
        ([1, 1, 3], [0, 0, 1]),  # the same map, labels reversed
    ],
)
def test_contrast_is_invariant_to_relabelling_the_areas(implementation, observed, membership):
    """IA-06: an end-area cluster with the higher rate has contrast +2 whatever its label."""
    out = boundary_contrast(observed, [1.0, 1.0, 1.0], PATH_ROW_PTR, PATH_COL_IDX, membership)
    assert out["n_edges"] == 1
    assert out["mean_delta"] == pytest.approx(2.0)
    assert out["mean_z"] > 0.0


def test_a_low_rate_cluster_has_negative_contrast(implementation):
    out = boundary_contrast([3, 1, 3], [1.0, 1.0, 1.0], PATH_ROW_PTR, PATH_COL_IDX, [0, 1, 0])
    assert out["mean_delta"] == pytest.approx(-2.0)
