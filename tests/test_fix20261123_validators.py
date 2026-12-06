"""Regression tests for validator items of the 2026-11-22 integrated audit.

IA-19: the result validator rejects malformed BOTH payloads.
"""

from __future__ import annotations

import copy

import pytest

import flexscanx as flx
from flexscanx._contracts import validate_scan_result_contract

COORDS4 = [[0.0, 0.0], [1.0, 0.1], [2.0, 0.5], [4.0, 0.4]]
ADJ4 = ([0, 1, 3, 5, 6], [1, 0, 2, 1, 3, 2])


def _both_result():
    return flx.scan(
        coords=COORDS4,
        adjacency=ADJ4,
        observed=[1, 2, 8, 9],
        expected=[5.0] * 4,
        K=4,
        clustersize=2,
        stattype="ORIGINAL",
        clustertype="BOTH",
        simcount=19,
        seed=3,
    )


def test_genuine_both_result_is_valid():
    validate_scan_result_contract(_both_result(), require_scan_settings=True)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("hot", "stats"), float("nan"), "stats must be a finite"),
        (("primary", "stats"), -1.0, "stats must be a finite"),
        (("hot", "rank"), -5, "rank must be an integer >= 1"),
        (("cold", "rank"), 1.5, "rank must be an integer >= 1"),
        (("primary", "pval"), 1.5, "pval must be"),
        (("hot", "area"), [99], r"area IDs must be integers in \[1, 4\]"),
        (("cold", "area"), [0], r"area IDs must be integers in \[1, 4\]"),
    ],
)
def test_malformed_both_values_are_rejected(path, value, message):
    """IA-19: the audit's probe p06 cases (NaN stats, negative rank, area 99) and more."""
    result = copy.deepcopy(_both_result())
    result[path[0]][path[1]] = value
    with pytest.raises(ValueError, match=message):
        validate_scan_result_contract(result, require_scan_settings=True)


def test_missing_branch_scan_settings_is_rejected_when_settings_are_required():
    result = copy.deepcopy(_both_result())
    del result["hot"]["scan_settings"]
    with pytest.raises(ValueError, match=r"result\.hot must include 'scan_settings'"):
        validate_scan_result_contract(result, require_scan_settings=True)


# ---------------------------------------------------------------------------
# IA-18: cv_glm_gain validates membership before narrowing it to int8.
# IA-21: map helpers reject non-integral and non-finite area IDs clearly.
# ---------------------------------------------------------------------------
import numpy as np  # noqa: E402

OBS8 = [1, 2, 8, 9, 3, 2, 9, 8]
EXP8 = [5.0] * 8


@pytest.mark.parametrize("bad", [256, 257, 2, -1])
def test_cv_glm_gain_rejects_membership_outside_0_1_before_narrowing(bad):
    """256 and 257 used to wrap to 0 and 1 in int8 and give a valid-looking gain."""
    membership = [0, 0, 1, 1, 0, 0, 1, 1]
    membership[2] = bad
    with pytest.raises(ValueError, match="membership must contain only 0 or 1"):
        flx.cv_glm_gain(OBS8, EXP8, membership, k=2, seed=7)


def test_cv_glm_gain_accepts_boolean_and_integer_membership():
    as_int = flx.cv_glm_gain(OBS8, EXP8, [0, 0, 1, 1, 0, 0, 1, 1], k=2, seed=7)
    as_bool = flx.cv_glm_gain(OBS8, EXP8, np.array([0, 0, 1, 1, 0, 0, 1, 1], bool), k=2, seed=7)
    assert as_int["d_dev"] == as_bool["d_dev"]


def _gdf(ids):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    return gpd.GeoDataFrame(
        {"id": ids}, geometry=[box(i, 0, i + 1, 1) for i in range(len(ids))], crs="EPSG:32618"
    )


@pytest.mark.parametrize(
    ("ids", "message"),
    [
        ([1.5, 2.5], "row 0 has 1.5, which is not an integer"),
        ([1.0, float("inf")], "row 1 has inf, which is not finite"),
        ([1.0, float("nan")], "row 1 has nan, which is not finite"),
    ],
)
def test_map_helpers_reject_non_integral_and_non_finite_ids(ids, message):
    """IA-21: IDs 1.5 and 2.5 used to be truncated to 1 and 2."""
    gdf = _gdf(ids)
    with pytest.raises(ValueError, match=message):
        flx.pool_to_geodataframe(gdf, [frozenset([1])], "id")


def test_map_helpers_accept_integral_float_and_decimal_string_ids():
    gdf = _gdf([1.0, 2.0])
    out = flx.pool_to_geodataframe(gdf, [frozenset([2])], "id")
    assert out["PoolMember"].tolist() == [0, 1]
    out_s = flx.pool_to_geodataframe(_gdf(["1", "2"]), [frozenset([1])], "id")
    assert out_s["PoolMember"].tolist() == [1, 0]
