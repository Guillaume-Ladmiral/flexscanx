"""Regression tests for consensus and calibration items of the 2026-11-22 audit.

IA-24 effective cluster size; IA-30 (FX-13) stability_across_K without coords;
IA-31 trend_level_slope time labels and untested slices.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import flexscanx as flx

COORDS4 = [[0.0, 0.0], [1.0, 0.1], [2.0, 0.5], [4.0, 0.4]]
ADJ4 = ([0, 1, 3, 5, 6], [1, 0, 2, 1, 3, 2])


def _cap_warnings(caught) -> list[str]:
    return [str(w.message) for w in caught if "exceeds K" in str(w.message)]


def test_consensus_warns_once_and_records_the_effective_cluster_size():
    """IA-24: the cap warning used to repeat for every grid cell."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = flx.consensus_sweep(
            coords=COORDS4,
            adjacency=ADJ4,
            observed=[1, 2, 8, 9],
            expected=[5.0] * 4,
            clustersize=3,
            grid={"K": [2, 3, 4], "ralpha": [0.2, 0.3], "radius": [10.0, 20.0]},
        )
    assert len(_cap_warnings(caught)) == 1
    assert out["clustersize_effective"] == {2: 2, 3: 3, 4: 3}


def test_stability_across_k_names_missing_coords():
    """IA-30 (FX-13): coords=None gave a bare IndexError."""
    with pytest.raises(ValueError, match="coords"):
        flx.stability_across_K(
            coords=None,
            adjacency=ADJ4,
            observed=[1, 2, 8, 9],
            expected=[5.0] * 4,
            K_values=[2, 3],
            clustersize=2,
        )


def _series(simcount: int):
    return flx.scan_series(
        coords=COORDS4,
        adjacency=ADJ4,
        observed=[[1, 2, 8, 9], [1, 2, 9, 9], [1, 1, 9, 10]],
        expected=[[5.0] * 4] * 3,
        K=4,
        clustersize=2,
        simcount=simcount,
        seed=4,
        times=["2026-01", "2026-02", "2026-03"],
    )


def test_trend_level_slope_reports_time_labels():
    """IA-31: 'times' were slice positions; labels come from the series result."""
    series = _series(19)
    out = flx.trend_level_slope(series, use="LLR")
    assert out["times"] == ["2026-01", "2026-02", "2026-03"]
    assert out["positions"] == [0, 1, 2]
    from_list = flx.trend_level_slope(series["per_time"], use="LLR", times=series["times"])
    assert from_list["times"] == out["times"]
    positional = flx.trend_level_slope(series["per_time"], use="LLR")
    assert positional["times"] == [0, 1, 2]


def test_trend_level_slope_refuses_to_score_untested_slices():
    """IA-31: an untested slice (no p-value) was scored as p = 1."""
    with pytest.raises(ValueError, match="untested"):
        flx.trend_level_slope(_series(0), use="S")
    out = flx.trend_level_slope(_series(0), use="LLR")
    assert len(out["level"]) == 3


def test_trend_level_slope_rejects_mismatched_times():
    series = _series(19)
    with pytest.raises(ValueError, match="times"):
        flx.trend_level_slope(series["per_time"], times=["a", "b"])
    assert np.isfinite(flx.trend_level_slope(series, use="S")["slope"])


# ---------------------------------------------------------------------------
# Calibration: IA-24 (effective cluster size), IA-25 (alias switch in the cache
# key), IA-26 (malformed or inaccessible cache skipped with a warning).
# ---------------------------------------------------------------------------
import json  # noqa: E402
import os  # noqa: E402

import flexscanx._core as core  # noqa: E402
import flexscanx.validation as validation  # noqa: E402

CAL_KW = dict(
    coords=COORDS4,
    adjacency=ADJ4,
    observed=[1, 2, 8, 9],
    expected=[5.0] * 4,
    K=4,
    clustersize=2,
    n_sims=19,
    alpha=0.2,
    seed=11,
)


@pytest.fixture
def cache_file(tmp_path, monkeypatch):
    path = tmp_path / "cache" / "calibration_cache.json"
    monkeypatch.setattr(validation, "_CACHE_FILE", str(path))
    return path


@pytest.fixture
def scan_calls(monkeypatch):
    calls: list[int] = []
    original = core.ScanSlice

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(core, "ScanSlice", counting)
    return calls


def test_calibration_warns_and_records_effective_cluster_size(cache_file):
    """IA-24: calibration capped silently; scan warns."""
    with pytest.warns(UserWarning, match=r"clustersize \(3\) exceeds K \(2\)"):
        cal = flx.calibrate_llr_threshold(**dict(CAL_KW, K=2, clustersize=3))
    assert cal["clustersize_effective"] == 2
    assert flx.calibrate_llr_threshold(**CAL_KW)["clustersize_effective"] == 2


def test_cache_entry_from_one_alias_setting_is_not_reused_under_the_other(
    cache_file, scan_calls, monkeypatch
):
    """IA-25: FLEXSCANX_MC_ALIAS changes the draws, so it must change the key."""
    monkeypatch.setenv("FLEXSCANX_MC_ALIAS", "0")
    flx.calibrate_llr_threshold(**CAL_KW)
    assert len(scan_calls) == 19
    monkeypatch.setenv("FLEXSCANX_MC_ALIAS", "1")
    flx.calibrate_llr_threshold(**CAL_KW)
    assert len(scan_calls) == 38  # recomputed, not served from the alias-off entry
    monkeypatch.setenv("FLEXSCANX_MC_ALIAS", "0")
    flx.calibrate_llr_threshold(**CAL_KW)
    assert len(scan_calls) == 38  # each setting keeps its own entry


def _seed_cache(cache_file):
    flx.calibrate_llr_threshold(**CAL_KW)
    return json.loads(cache_file.read_text(encoding="utf-8"))


def test_entry_with_an_extra_nan_field_is_skipped_with_a_warning(cache_file):
    """IA-26: the integrity check raised ValueError and aborted calibration."""
    payload = _seed_cache(cache_file)
    (key,) = payload["entries"]
    payload["entries"][key]["value"]["extra"] = float("nan")
    cache_file.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.warns(UserWarning, match="could not be verified"):
        cal = flx.calibrate_llr_threshold(**CAL_KW)
    assert np.isfinite(cal["tau"])


def test_infinite_schema_version_is_treated_as_a_stale_cache(cache_file):
    """IA-26: int(inf) raised OverflowError."""
    payload = _seed_cache(cache_file)
    payload["__meta__"]["schema_version"] = float("inf")
    cache_file.write_text(json.dumps(payload), encoding="utf-8")
    cal = flx.calibrate_llr_threshold(**CAL_KW)
    assert np.isfinite(cal["tau"])


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs POSIX non-root")
def test_unreadable_cache_parent_disables_the_cache_with_a_warning(tmp_path, monkeypatch):
    """IA-26: os.stat raised PermissionError and aborted calibration."""
    locked = tmp_path / "locked"
    target = locked / "cache" / "calibration_cache.json"
    target.parent.mkdir(parents=True)
    monkeypatch.setattr(validation, "_CACHE_FILE", str(target))
    locked.chmod(0)
    try:
        with pytest.warns(UserWarning, match="calibration cache disabled"):
            cal = flx.calibrate_llr_threshold(**CAL_KW)
    finally:
        locked.chmod(0o700)
    assert np.isfinite(cal["tau"])


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory semantics")
@pytest.mark.parametrize("which", ["key", "cache"])
def test_directory_in_place_of_a_cache_file_is_skipped_not_fatal(cache_file, which):
    """IA-26 follow-up (final review): a directory where the key (or the cache
    file) belongs made calibration raise IsADirectoryError instead of going on
    without the cache."""
    first = _seed_cache(cache_file)
    assert first["entries"]
    target = cache_file.with_name(cache_file.name + ".key") if which == "key" else cache_file
    target.unlink()
    target.mkdir()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cal = flx.calibrate_llr_threshold(**CAL_KW)
    assert np.isfinite(cal["tau"])


# ---------------------------------------------------------------------------
# Verification V-02: consensus_sweep's grid is validated instead of failing with a
# bare AttributeError (a list), a generic TypeError (a scalar value) or silently
# ignoring a mistyped key (the default K was then used without notice).
# ---------------------------------------------------------------------------
_CONSENSUS_KW = dict(
    coords=COORDS4,
    adjacency=ADJ4,
    observed=[1, 2, 8, 9],
    expected=[5.0] * 4,
    clustersize=2,
)


@pytest.mark.parametrize("grid", [[3, 4], (3, 4), "K"])
def test_consensus_grid_must_be_a_mapping(grid):
    with pytest.raises(TypeError, match="grid must be a dict"):
        flx.consensus_sweep(**_CONSENSUS_KW, grid=grid)


@pytest.mark.parametrize("grid", [{"k": [2, 3]}, {"K": [2], "S": [1]}, {"radii": [10.0]}])
def test_consensus_grid_rejects_unknown_keys(grid):
    with pytest.raises(ValueError, match="unknown grid key"):
        flx.consensus_sweep(**_CONSENSUS_KW, grid=grid)


@pytest.mark.parametrize("grid", [{"K": 3}, {"ralpha": 0.2}, {"K": "23"}])
def test_consensus_grid_values_must_be_sequences(grid):
    with pytest.raises(TypeError, match=r"grid\['(K|ralpha)'\] must be a sequence"):
        flx.consensus_sweep(**_CONSENSUS_KW, grid=grid)


def test_consensus_grid_accepts_arrays_and_ranges():
    out = flx.consensus_sweep(**_CONSENSUS_KW, grid={"K": range(2, 4), "ralpha": np.array([0.2])})
    assert out["grid"]["K"] == [2, 3]
    assert out["grid"]["ralpha"] == [0.2]
