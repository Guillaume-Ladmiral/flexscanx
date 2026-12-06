"""Regression tests for IA-29 (report p-values and figure lifetime) and IA-32 (csr_from_pysal)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import flexscanx as flx

gpd = pytest.importorskip("geopandas")
plt = pytest.importorskip("matplotlib.pyplot")
from shapely.geometry import box  # noqa: E402


def _report_inputs(simcount: int):
    n = 9
    gdf = gpd.GeoDataFrame(
        {"id": list(range(1, n + 1))},
        geometry=[box(i % 3, i // 3, i % 3 + 1, i // 3 + 1) for i in range(n)],
        crs="EPSG:32618",
    )
    coords = np.array([[i % 3 + 0.5 + 1e-3 * i, i // 3 + 0.5] for i in range(n)])
    rp, ci = flx.rook_adjacency(gdf)
    res = flx.scan(
        coords=coords,
        adjacency=(rp, ci),
        observed=[1, 2, 9, 1, 2, 8, 1, 1, 2],
        expected=[3.0] * n,
        K=4,
        clustersize=2,
        simcount=simcount,
        seed=2,
    )
    return gdf, res


def test_report_labels_untested_p_values(monkeypatch, tmp_path):
    """IA-29: a simcount=0 result's P cell read "nan"."""
    import matplotlib.axes

    cells: list[list[str]] = []
    original = matplotlib.axes.Axes.table

    def recording(self, *args, **kwargs):
        cells.extend(kwargs.get("cellText", []))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "table", recording)
    gdf, res = _report_inputs(0)
    flx.export_cluster_report(gdf, res, "id", str(tmp_path / "r.png"))
    flat = [str(cell) for row in cells for cell in row]
    assert "untested" in flat
    assert "nan" not in flat


def test_report_closes_its_figure_when_saving_fails(tmp_path):
    """IA-29: a failed save left the report figure open."""
    gdf, res = _report_inputs(19)
    before = set(plt.get_fignums())
    with pytest.raises(OSError):
        flx.export_cluster_report(gdf, res, "id", str(tmp_path / "missing" / "r.png"))
    assert set(plt.get_fignums()) == before


class _FakeW:
    def __init__(self, weights):
        self.id_order = [10, 20, 30]
        self.neighbors = {10: [20], 20: [10, 30], 30: [20]}
        self.weights = weights


def test_csr_from_pysal_warns_when_it_discards_weights():
    """IA-32: weights were dropped silently."""
    with pytest.warns(UserWarning, match="discards the weights"):
        rp, ci = flx.csr_from_pysal(_FakeW({10: [0.5], 20: [0.5, 2.0], 30: [2.0]}))
    assert (rp, ci) == ([0, 1, 3, 4], [1, 0, 2, 1])


def test_csr_from_pysal_is_silent_for_binary_weights():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        flx.csr_from_pysal(_FakeW({10: [1.0], 20: [1.0, 1.0], 30: [1.0]}))


# ---------------------------------------------------------------------------
# FD-17: the two BOTH completed-count checks share one message.
# ---------------------------------------------------------------------------


def test_unequal_completed_counts_give_one_message_at_both_sites():
    from flexscanx._result_format import _build_both_result, _pop_result_simcount_actual

    entry = {
        "type": "BOTH",
        "primary": {"simcount_actual": 99},
        "hot": {"simcount_actual": 99},
        "cold": {"simcount_actual": 74},
    }
    with pytest.raises(RuntimeError) as series_error:
        _pop_result_simcount_actual(entry, requested_simcount=99)
    hot = {"area": [1], "stats": 2.0, "simcount_actual": 99}
    cold = {"area": [2], "stats": 1.0, "simcount_actual": 74}
    with pytest.raises(RuntimeError) as single_error:
        _build_both_result(hot, cold, provenance={})
    assert str(series_error.value) == (
        "BOTH result has unequal completed MC counts: primary=99, hot=99, cold=74"
    )
    assert str(single_error.value) == "BOTH result has unequal completed MC counts: hot=99, cold=74"


# ---------------------------------------------------------------------------
# FD-19: the plotting validators reject booleans, as the scan-side ones do.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [True, False])
def test_plotting_float_validators_reject_booleans(value):
    from flexscanx.plotting import (
        _validate_nonnegative_finite,
        _validate_optional_finite,
        _validate_probability,
    )

    for validator in (
        _validate_probability,
        _validate_nonnegative_finite,
        _validate_optional_finite,
    ):
        with pytest.raises(ValueError, match="must be a real number"):
            validator(value, "x")


def test_plot_consensus_frequency_rejects_boolean_controls():
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("matplotlib")
    from shapely.geometry import box

    import flexscanx as flx

    gdf = gpd.GeoDataFrame({"id": [1, 2]}, geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)])
    for name in ("linewidth", "vmin", "vmax"):
        with pytest.raises(ValueError, match=rf"{name} must be a real number"):
            flx.plot_consensus_frequency(gdf, [0.1, 0.9], id_col="id", **{name: True})
