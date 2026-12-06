"""Regression tests for native numerical items of the 2026-11-22 integrated audit.

IA-27: Poisson mid-p for large means.  References: 60-digit direct summation from
the smaller tail (the audit's evidence/p07.json and the fix record's
scripts/ia27_references.py, which reproduces the stored strings to ~1e-20).
"""

from __future__ import annotations

import pytest

import flexscanx._core as core

# (k, mean, upper mid-p = P(X > k) + 0.5 P(X = k))
IA27_REFERENCES = [
    (49_999_646, 50_000_000.0, 0.51995460364729263786),  # audit R09: abs error 1.1e-8
    (29_999_726, 30_000_000.0, 0.51993680317266042342),  # worst sweep point: 4.1e-8
    (2_000_268_329, 2_000_000_000.0, 9.872658661798308729e-10),  # iteration cap: 8.9e-6 rel
]


@pytest.mark.parametrize(("k", "mean", "reference"), IA27_REFERENCES)
def test_poisson_mid_p_matches_60_digit_references(k, mean, reference):
    """IA-27: relative error at most 1e-10 in both tails."""
    upper = core.poisson_middle_p_upper(k, mean)
    assert upper == pytest.approx(reference, rel=1e-10, abs=0.0)
    lower = core.poisson_middle_p_lower(k, mean)
    assert lower == pytest.approx(1.0 - reference, rel=1e-10, abs=0.0)


# Points inside the asymptotic windows (|z| <= 0.05 for mean >= 1e6, blended over
# [1e6, 2e6]; |z| <= 6 for mean > 5e7).  (k, mean, upper mid-p, lower mid-p), both tails
# by 60-digit direct summation from the smaller tail (verification record
# archive/reports/2026/20261123_fix_verification/scripts/ia27_window_references.py).
# The two-term Edgeworth expression lacked the Euler-Maclaurin lattice term
# z*phi(z)/(12*mean) of a mid-p, so its absolute error was ~ z*phi(z)/(12*mean):
# 5.6e-10 at mean 1.5e6 (z = 0.05) and 2.0e-10 at mean 1e8 (z = 1).
IA27_WINDOW_REFERENCES = [
    (1_500_061, 1.5e6, 0.4800842913776338981863, 0.5199157086223661018137),
    (1_499_939, 1.5e6, 0.519807533907739450538, 0.480192466092260549462),
    (10_000_158, 1e7, 0.4800545962030149998348, 0.5199454037969850001652),
    (9_999_842, 1e7, 0.5199035088943745971788, 0.4800964911056254028212),
    (70_008_367, 7e7, 0.158643694216857196207, 0.841356305783142803793),
    (69_991_633, 7e7, 0.8413563067042734851843, 0.1586436932957265148157),
    (100_010_000, 1e8, 0.1586552541330908083035, 0.8413447458669091916965),
    (99_990_000, 1e8, 0.841344745866892164127, 0.158655254133107835873),
    (100_060_000, 1e8, 9.901372611299589021069e-10, 0.99999999900986273887),
    (99_940_000, 1e8, 0.9999999990169512774969, 9.830487225031265499482e-10),
    (2_000_268_328, 2e9, 9.874018210825335306497e-10, 0.9999999990125981789175),
]


@pytest.mark.parametrize(("k", "mean", "upper_ref", "lower_ref"), IA27_WINDOW_REFERENCES)
def test_poisson_mid_p_in_the_asymptotic_windows_matches_60_digit_references(
    k, mean, upper_ref, lower_ref
):
    """IA-27 (verification follow-up): relative error at most 1e-11 in both tails."""
    assert core.poisson_middle_p_upper(k, mean) == pytest.approx(upper_ref, rel=1e-11, abs=0.0)
    assert core.poisson_middle_p_lower(k, mean) == pytest.approx(lower_ref, rel=1e-11, abs=0.0)


def test_poisson_mid_p_in_the_asymptotic_window_keeps_its_accuracy():
    """The neighbour k = 2,000,268,328 (z just below 6 at mean 2e9) uses the asymptotic
    expansion.  With the two-term Edgeworth expression its relative error was 1.6e-9;
    with the lattice and third-order terms it is below 1e-11.  Pinned so that it cannot
    degrade."""
    reference = 9.8740182108253353065e-10
    upper = core.poisson_middle_p_upper(2_000_268_328, 2_000_000_000.0)
    assert upper == pytest.approx(reference, rel=1e-11, abs=0.0)


# ---------------------------------------------------------------------------
# IA-28 (native and exposure parts): extreme ranges give a correct result or a
# clear error.
# ---------------------------------------------------------------------------
import numpy as np  # noqa: E402

import flexscanx as flx  # noqa: E402

PATH3 = dict(coords=[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], adjacency=([0, 1, 3, 4], [1, 0, 2, 1]))


def _scan(scale: float, **kw):
    return flx.scan(
        **PATH3,
        observed=[5, 9, 4],
        expected=[scale] * 3,
        K=3,
        clustersize=1,
        stattype="ORIGINAL",
        simcount=0,
        **kw,
    )


def test_exposure_scale_1e300_keeps_the_llr():
    assert _scan(1e300)["stats"] == pytest.approx(_scan(1.0)["stats"], rel=1e-12)


def test_exposures_whose_total_overflows_are_rejected():
    """IA-28: expected [1e308] * N made the LLR 0."""
    with pytest.raises(ValueError, match="total overflows"):
        _scan(1e308)


def test_subnormal_exposures_are_rejected():
    """IA-28: expected [1e-320] * N made the LLR 0."""
    with pytest.raises(ValueError, match="subnormal"):
        _scan(1e-320)


def test_poisson_null_rejects_means_too_close_to_int_max():
    """IA-28: at mean = INT_MAX the generator truncated draws (sample mean 36 SE low)."""
    with pytest.raises(ValueError, match="Poisson mean exceeds"):
        _scan(2147483647.0, rantype="POISSON")
    largest = 2147483647.0 - 12.0 * np.sqrt(2147483647.0)
    assert np.isfinite(_scan(largest * 0.999, rantype="POISSON")["stats"])


# ---------------------------------------------------------------------------
# IA-30 native sub-items reachable through ScanSlice (direct callers).
# ---------------------------------------------------------------------------
import flexscanx._core as _core  # noqa: E402


def _slice_inputs():
    handle = flx.build_static(PATH3["coords"], PATH3["adjacency"], K=3)
    return handle, [5, 9, 4], [6.0, 6.0, 6.0]


def test_secondary_settings_are_validated_before_any_scan():
    """IA-30 (FX-21): invalid secondary controls used to burn the primary scan and MC."""
    handle, obs, exp = _slice_inputs()
    calls: list[dict] = []
    for bad in ({"secondary": -1}, {"secondary_p_stop": 1.5}, {"secondary_stats_stop": -1.0}):
        settings = {"simcount": 50, "mc_progress": calls.append, "mc_progress_every": 1, **bad}
        with pytest.raises(ValueError, match="secondary"):
            _core.ScanSlice(handle, obs, exp, settings)
    assert calls == []


@pytest.mark.parametrize("bad", [[0], [-2], [4], [1, 0]])
def test_priority_centers_outside_1_to_n_are_rejected(bad):
    """IA-30 (FX-22): 0 and negatives were silently dropped (a 0-based typo became a no-op)."""
    handle, obs, exp = _slice_inputs()
    with pytest.raises(ValueError, match="priority_centers"):
        _core.ScanSlice(handle, obs, exp, {"priority_centers": bad})


def test_valid_priority_centers_keep_the_result():
    handle, obs, exp = _slice_inputs()
    plain = _core.ScanSlice(handle, obs, exp, {})
    prioritised = _core.ScanSlice(handle, obs, exp, {"priority_centers": [3, 2]})
    assert prioritised["area"] == plain["area"]
    assert prioritised["stats"] == plain["stats"]
