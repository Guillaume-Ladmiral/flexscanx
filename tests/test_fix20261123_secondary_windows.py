"""Regression tests for IA-03 (owner decision A, 2026-11-23).

Secondary clusters use only windows of the primary's own window family that
avoid the detected areas: for FLEXIBLE, connected sets inside the centre's
original K nearest areas; for CIRCULAR, distance-ordered prefixes of that list
that stop before the first detected area.  ``K_REFILL`` therefore no longer
changes any result.  Because both null modes draw identical seeded replicates,
the conditional null's maxima can never exceed the full-region maxima, so
conditional p <= full p for every secondary when early stopping is off.
"""

from __future__ import annotations

import numpy as np
import pytest

import flexscanx as flx
import flexscanx._core as core

COLLINEAR = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]
PATH4 = ([0, 1, 3, 5, 6], [1, 0, 2, 1, 3, 2])


@pytest.mark.parametrize("knn_mode", ["K_FIXED", "K_REFILL"])
def test_no_window_skips_a_nearer_detected_area(knn_mode):
    """The register's case: four collinear areas, K=3, centre 0, area 1 excluded.

    Before the fix the circular order was [0, 2] (K_FIXED, a "circle with a gap")
    or [0, 2, 3] (K_REFILL, beyond the original K).
    """
    handle = flx.build_static(COLLINEAR, PATH4, K=3, knn_mode=knn_mode, knn_refill_force=True)
    full = core.DescribeUniverse(handle, 0)
    assert full["circular_order"] == [0, 1, 2]
    masked = core.DescribeUniverse(handle, 0, excluded=[1])
    assert masked["circular_order"] == [0]
    assert masked["flexible"] == [0, 2]  # original K universe minus the detected area


def _random_problem(rng: np.random.Generator, n: int = 14):
    """Five raised areas among 14, degree-4 adjacency.

    Before the fix, 40 such problems (seed 20261123, K=6, S=4) produced a
    non-window secondary under FLEXIBLE+K_REFILL, CIRCULAR+K_FIXED and
    CIRCULAR+K_REFILL, and two conditional p-values above the full p-value per
    CIRCULAR mode (record folder, ``logs/search_ia03_*.log``).
    """
    coords = rng.uniform(0, 10, size=(n, 2))
    rp, ci = flx.csr_knn_from_coords(coords, 4)
    expected = rng.uniform(3, 8, size=n)
    rr = np.ones(n)
    rr[rng.choice(n, 5, replace=False)] = rng.uniform(1.8, 3.0, 5)
    observed = rng.poisson(expected * rr)
    return coords, (rp, ci), observed, expected


def _connected(members: set[int], csr) -> bool:
    rp, ci = csr
    start = next(iter(members))
    seen, stack = {start}, [start]
    while stack:
        v = stack.pop()
        for w in ci[rp[v] : rp[v + 1]]:
            if w in members and w not in seen:
                seen.add(w)
                stack.append(w)
    return seen == members


def _is_original_window(handle, area_ids: list[int], scanmethod: str, csr) -> bool:
    """Is this (sorted, 1-based) area list a window of the primary's own family?

    The result does not say which member was the centre, so every member is tried:
    CIRCULAR windows are prefixes of a centre's original distance order; FLEXIBLE
    windows are connected sets inside a centre's original K universe.
    """
    members = {a - 1 for a in area_ids}
    for centre in members:
        info = core.DescribeUniverse(handle, centre)
        if scanmethod == "CIRCULAR":
            if members == set(info["circular_order"][: len(members)]):
                return True
        elif members <= set(info["flexible"]) and _connected(members, csr):
            return True
    return False


@pytest.mark.parametrize("scanmethod", ["FLEXIBLE", "CIRCULAR"])
@pytest.mark.parametrize("knn_mode", ["K_FIXED", "K_REFILL"])
def test_every_secondary_is_a_window_of_the_primary_family(scanmethod, knn_mode):
    rng = np.random.default_rng(20261123)
    checked = 0
    for _ in range(40):
        coords, csr, observed, expected = _random_problem(rng)
        handle = flx.build_static(coords, csr, K=6, knn_mode=knn_mode, knn_refill_force=True)
        res = flx.scan(
            handle=handle,
            observed=observed,
            expected=expected,
            K=6,
            clustersize=4,
            scanmethod=scanmethod,
            simcount=0,
            secondary="ALL",
        )
        for cluster in [res, *res["secondaries"]]:
            if cluster["area"]:
                checked += 1
                assert _is_original_window(handle, cluster["area"], scanmethod, csr), cluster
    assert checked > 40


@pytest.mark.parametrize("scanmethod", ["FLEXIBLE", "CIRCULAR"])
def test_k_refill_and_k_fixed_give_identical_results(scanmethod):
    """Refill acted only after an exclusion; under option A it changes nothing."""
    rng = np.random.default_rng(20261123)
    for _ in range(40):
        coords, csr, observed, expected = _random_problem(rng)
        common = dict(
            coords=coords,
            adjacency=csr,
            observed=observed,
            expected=expected,
            K=6,
            clustersize=4,
            scanmethod=scanmethod,
            simcount=49,
            seed=4,
            secondary="ALL",
            knn_refill_force=True,
        )
        fixed = flx.scan(knn_mode="K_FIXED", **common)
        refill = flx.scan(knn_mode="K_REFILL", **common)
        assert refill["area"] == fixed["area"]
        assert [s["area"] for s in refill["secondaries"]] == [
            s["area"] for s in fixed["secondaries"]
        ]
        assert [s["pval"] for s in refill["secondaries"]] == [
            s["pval"] for s in fixed["secondaries"]
        ]


@pytest.mark.parametrize("scanmethod", ["FLEXIBLE", "CIRCULAR"])
@pytest.mark.parametrize("knn_mode", ["K_FIXED", "K_REFILL"])
def test_conditional_p_never_exceeds_full_p_over_random_problems(scanmethod, knn_mode):
    """Nesting makes conditional p <= full p a theorem on identical replicates."""
    rng = np.random.default_rng(20261123)
    compared = 0
    for _ in range(40):
        coords, csr, observed, expected = _random_problem(rng)
        common = dict(
            coords=coords,
            adjacency=csr,
            observed=observed,
            expected=expected,
            K=6,
            clustersize=4,
            scanmethod=scanmethod,
            knn_mode=knn_mode,
            knn_refill_force=True,
            simcount=99,
            seed=11,
            secondary="ALL",
        )
        full = flx.scan(secondary_null="full", **common)
        conditional = flx.scan(secondary_null="conditional", **common)
        assert [s["area"] for s in full["secondaries"]] == [
            s["area"] for s in conditional["secondaries"]
        ]
        for f, c in zip(full["secondaries"], conditional["secondaries"]):
            compared += 1
            assert c["pval"] <= f["pval"], (f["area"], c["pval"], f["pval"])
    assert compared > 40
