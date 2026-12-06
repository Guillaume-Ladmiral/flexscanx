"""Regression tests for IA-04 (owner decision A, 2026-11-23).

The RESTRICTED gate tests each area against its mean under the selected null:
``expected[i] * sum(observed) / sum(expected)`` under the default MULTINOMIAL null
(conditional on the total, so only relative expected values matter) and
``expected[i]`` itself under ``rantype="POISSON"`` (the absolute scale is part of
that null hypothesis).  The BINOMIAL gate already uses the pooled rate.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import poisson

import flexscanx as flx

PATH3_COORDS = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]
PATH3_ADJ = ([0, 1, 3, 4], [1, 0, 2, 1])


def _mid_p_upper(count: int, mean: float) -> float:
    return float(poisson.sf(count, mean) + 0.5 * poisson.pmf(count, mean))


def _three_area_scan(scale: float, rantype: str | None):
    return flx.scan(
        coords=PATH3_COORDS,
        adjacency=PATH3_ADJ,
        observed=[4, 1, 1],
        expected=[scale, scale, scale],
        K=3,
        clustersize=1,
        stattype="RESTRICTED",
        ralpha=0.2,
        rantype=rantype,
        simcount=0,
    )


def test_hand_derived_gate_means_for_both_null_models():
    """Area 1 has 4 cases out of 6; expected counts are equal at scale c.

    MULTINOMIAL mean = c * 6 / (3c) = 2 at every scale: mid-p(4; 2) = 0.098 < 0.2.
    POISSON mean = c: mid-p(4; 1) = 0.011 passes, mid-p(4; 3) = 0.269 fails.
    """
    assert _mid_p_upper(4, 2.0) < 0.2
    assert _mid_p_upper(4, 1.0) < 0.2 < _mid_p_upper(4, 3.0)
    for scale in (0.5, 1.0, 3.0):
        assert _three_area_scan(scale, None)["area"] == [1], scale
        assert _three_area_scan(scale, "MULTINOMIAL")["area"] == [1], scale
    assert _three_area_scan(1.0, "POISSON")["area"] == [1]
    assert _three_area_scan(3.0, "POISSON")["area"] == []


def test_restricted_result_does_not_depend_on_the_scale_of_expected():
    """The audit's probe p09: same data and cluster, RESTRICTED p 0.03/0.025/0.005 before."""
    r = np.random.default_rng(31)
    n = 25
    coords = r.uniform(0, 10, size=(n, 2))
    rp, ci = flx.csr_knn_from_coords(coords, 4)
    expected = r.uniform(3, 9, size=n)
    observed = r.poisson(expected * np.where(np.arange(n) < 4, 2.2, 1.0))
    expected = expected * observed.sum() / expected.sum()
    results = {
        c: flx.scan(
            coords=coords,
            adjacency=(rp, ci),
            observed=observed,
            expected=expected * c,
            K=6,
            clustersize=4,
            stattype="RESTRICTED",
            simcount=199,
            seed=5,
        )
        for c in (0.5, 1.0, 2.0)
    }
    base = results[1.0]
    for c, res in results.items():
        assert res["area"] == base["area"], c
        assert res["stats"] == pytest.approx(base["stats"], rel=1e-12), c
        assert res["pval"] == base["pval"], c


def test_scan_series_gate_is_scale_invariant_per_slice():
    observed = np.array([[4, 1, 1], [1, 4, 1]])
    for scale in (0.5, 3.0):
        res = flx.scan_series(
            coords=PATH3_COORDS,
            adjacency=PATH3_ADJ,
            observed=observed,
            expected=np.full((2, 3), scale),
            K=3,
            clustersize=1,
            stattype="RESTRICTED",
            simcount=0,
        )
        assert [entry["area"] for entry in res["per_time"]] == [[1], [2]], scale


def test_calibration_passes_its_null_model_to_the_gate(monkeypatch):
    """calibrate_llr_threshold simulates in Python; each native call must know the null."""
    import flexscanx._core as core

    seen: list[str | None] = []
    original = core.ScanSlice

    def recording(handle, observed, expected, settings):
        seen.append(settings.get("rantype"))
        return original(handle, observed, expected, settings)

    monkeypatch.setattr(core, "ScanSlice", recording)
    for rantype, expected_name in ((None, "MULTINOMIAL"), ("POISSON", "POISSON")):
        seen.clear()
        flx.calibrate_llr_threshold(
            coords=PATH3_COORDS,
            adjacency=PATH3_ADJ,
            observed=[4, 1, 1],
            expected=[1.0, 1.0, 1.0],
            K=3,
            clustersize=1,
            n_sims=19,
            alpha=0.1,
            rantype=rantype,
            seed=None,
        )
        assert seen and set(seen) == {expected_name}


def test_calibrated_tau_does_not_depend_on_the_scale_under_multinomial():
    """Seeded multinomial draws use normalised weights, so only the gate could differ."""
    taus = [
        flx.calibrate_llr_threshold(
            coords=PATH3_COORDS,
            adjacency=PATH3_ADJ,
            observed=[4, 1, 1],
            expected=[scale] * 3,
            K=3,
            clustersize=1,
            n_sims=99,
            alpha=0.1,
            seed=17,
        )["tau"]
        for scale in (0.5, 1.0, 3.0)
    ]
    assert taus[0] == taus[1] == taus[2]


def test_consensus_sweep_gate_is_scale_invariant():
    common = dict(
        coords=PATH3_COORDS,
        adjacency=PATH3_ADJ,
        observed=[4, 1, 1],
        grid={"K": [2, 3], "ralpha": [0.2]},
        clustersize=1,
        stattype="RESTRICTED",
    )
    base = flx.consensus_sweep(expected=[1.0, 1.0, 1.0], **common)
    scaled = flx.consensus_sweep(expected=[3.0, 3.0, 3.0], **common)
    assert scaled["freq"] == base["freq"]
    assert base["freq"][0] == 1.0
