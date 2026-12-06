import numpy as np
import pytest

from flexscanx.plotting import (
    plot_all_both_clusters,
    plot_all_clusters,
)
from tests.test_plotting import _make_grid

pytest.importorskip("geopandas")
pytest.importorskip("shapely")


def test_plot_all_clusters_grid_overlay_smoke():
    gdf = _make_grid(3)
    res = {"area": [1, 2, 3], "secondaries": [{"area": [4]}, {"area": [5, 6]}]}

    # The result carries no p-values, so the default significance filter shows
    # nothing; significance_alpha=None draws every cluster.  (IA-35, tests A F10:
    # the grid call had no assertion and the overlay check, hasattr(ax,
    # "set_axis_off"), held for any Axes, so neither noticed that nothing was drawn.)
    filtered = plot_all_clusters(gdf, res, id_col="id", overlay=True)
    assert [len(c.get_paths()) for c in filtered.collections] == [9]
    assert filtered.get_title() == "No clusters to display"
    # grid mode: one panel per cluster, base map (9 cells) plus the cluster's cells
    grid = plot_all_clusters(gdf, res, id_col="id", overlay=False, cols=2, significance_alpha=None)
    panels = list(np.ravel(grid))
    assert [a.get_title() for a in panels[:3]] == ["Cluster 1", "Cluster 2", "Cluster 3"]
    assert [[len(c.get_paths()) for c in a.collections] for a in panels[:3]] == [
        [9, 3],
        [9, 1],
        [9, 2],
    ]
    assert not panels[3].get_visible()
    # overlay mode
    ax = plot_all_clusters(gdf, res, id_col="id", overlay=True, significance_alpha=None)
    assert [len(c.get_paths()) for c in ax.collections] == [9, 3, 1, 2]
    assert ax.get_title() == "All clusters (n=3)"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"cmaps": []}, "cmaps must not be empty"),
        ({"palette": "not-a-palette"}, "palette must be one of"),
        ({"cols": 0}, "cols must be >= 1"),
        ({"cols": 1.5}, "cols must be an integer"),
        ({"max_clusters": 1.5}, "max_clusters must be an integer"),
        ({"significance_alpha": np.nan}, "significance_alpha must be finite"),
        ({"dpi": 72.5}, "dpi must be an integer"),
    ],
)
def test_plot_all_clusters_rejects_invalid_layout_and_palette_inputs(kwargs, message):
    gdf = _make_grid(2)
    result = {"area": [1], "secondaries": []}

    with pytest.raises(ValueError, match=message):
        plot_all_clusters(gdf, result, id_col="id", **kwargs)


def test_plot_all_clusters_optional_glasbey_palette_falls_back_when_unavailable(monkeypatch):
    """Without colorcet, "glasbey" falls back to Okabe-Ito colours.

    IA-35 (FX-27): colorcet is installed here, so the fallback branch was never
    run; it is now forced by making the colorcet import fail.
    """
    import sys

    from matplotlib.colors import to_rgba

    from flexscanx.plotting import _ensure_cmaps

    pytest.importorskip("geopandas")
    monkeypatch.setitem(sys.modules, "colorcet", None)  # import colorcet -> ImportError
    cmaps = _ensure_cmaps(3, palette="glasbey")
    okabe_ito = ["#E69F00", "#56B4E9", "#009E73"]
    assert [tuple(c(1.0)) for c in cmaps] == [to_rgba(h) for h in okabe_ito]

    gdf = _make_grid(2)
    result = {"area": [1], "secondaries": []}
    axes = plot_all_clusters(gdf, result, id_col="id", palette="glasbey")
    assert axes is not None


def test_plot_all_both_clusters_overlay_smoke():
    gdf = _make_grid(3)
    res_both = {
        "type": "BOTH",
        "hot": {"area": [1, 2], "secondaries": [{"area": [3]}]},
        "cold": {"area": [4], "secondaries": [{"area": [5, 6]}]},
    }
    # No envelope p-values: the default filter passes nothing (IA-05); with the
    # filter off, the HOT pool {1, 2, 3} and the COLD pool {4, 5, 6} are drawn over
    # the 9-cell base map (IA-35, tests A F10: hasattr held for any Axes).
    filtered = plot_all_both_clusters(gdf, res_both, id_col="id", overlay=True)
    assert [len(c.get_paths()) for c in filtered.collections] == [9]
    ax = plot_all_both_clusters(gdf, res_both, id_col="id", overlay=True, significance_alpha=None)
    assert [len(c.get_paths()) for c in ax.collections] == [9, 3, 3]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"significance_alpha": np.nan}, "significance_alpha must be finite"),
        ({"dpi": 72.5}, "dpi must be an integer"),
    ],
)
def test_plot_all_both_clusters_rejects_invalid_controls(kwargs, message):
    gdf = _make_grid(2)
    result = {
        "type": "BOTH",
        "hot": {"area": [1], "secondaries": []},
        "cold": {"area": [2], "secondaries": []},
    }

    with pytest.raises(ValueError, match=message):
        plot_all_both_clusters(gdf, result, id_col="id", **kwargs)
