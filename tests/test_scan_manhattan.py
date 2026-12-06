import os
import runpy
from pathlib import Path

import numpy as np
import pytest

from flexscanx.api import scan

# Require either pyogrio or fiona for GPKG IO
try:  # noqa: SIM105
    import pyogrio as _po  # type: ignore  # noqa: F401

    _HAS_GPKG_IO = True
except Exception:  # pragma: no cover - optional
    try:
        import fiona as _fi  # type: ignore  # noqa: F401

        _HAS_GPKG_IO = True
    except Exception:
        _HAS_GPKG_IO = False


pytestmark = pytest.mark.skipif(not _HAS_GPKG_IO, reason="geospatial IO deps not installed")

ROOT = Path(__file__).resolve().parents[1]
MANHATTAN_SMOKE_K = 8
MANHATTAN_SMOKE_SIMCOUNT = 19


def _load_manhattan():
    gpkg = ROOT / "vignettes" / "Manhattan_BreastCancer.gpkg"
    try:
        import pyogrio as po

        df = po.read_dataframe(str(gpkg), layer="manhattan_breast")
    except Exception:  # pragma: no cover - fallback
        import fiona
        import pandas as pd
        from shapely.geometry import shape

        records = []
        with fiona.open(str(gpkg), layer="manhattan_breast") as src:
            for feat in src:
                rec = dict(feat["properties"])
                rec["geometry"] = shape(feat["geometry"]) if feat.get("geometry") else None
                records.append(rec)
        df = pd.DataFrame.from_records(records)
    # Longitude/latitude in degrees (EPSG:4269); the scan's neighbour search is
    # Euclidean, so project to UTM zone 18N metres first (IA-36, R39).
    from pyproj import Transformer

    to_utm18n = Transformer.from_crs("EPSG:4269", "EPSG:32618", always_xy=True)
    x, y = to_utm18n.transform(
        np.asarray(df["LONGITUDE"], dtype=float), np.asarray(df["LATITUDE"], dtype=float)
    )
    coords = np.column_stack([x, y])
    observed = np.asarray(df["OBREAST"], dtype=int)
    expected = np.asarray(df["EBREAST"], dtype=float)
    # A zero expected count is a zero-exposure stratum, outside the package's
    # Poisson likelihood contract. The checked-in data contain one such row;
    # exclude it explicitly instead of silently asking scan() to divide by it.
    valid = np.isfinite(expected) & (expected > 0.0)
    return coords[valid], observed[valid], expected[valid]


def test_manhattan_coordinates_are_projected_metres_in_both_loaders():
    """IA-36 (R39): both loaders scanned raw degrees; they now agree in UTM 18N metres."""
    coords, _, _ = _load_manhattan()
    assert 5.7e5 < coords[:, 0].min() < coords[:, 0].max() < 6.0e5  # easting
    assert 4.50e6 < coords[:, 1].min() < coords[:, 1].max() < 4.53e6  # northing
    namespace = runpy.run_path(str(ROOT / "scripts" / "test_manhattan_scan.py"))
    driver_coords, _, _ = namespace["load_data"]()
    np.testing.assert_array_equal(driver_coords, coords)


def test_manhattan_smoke_preprocessing_enforces_positive_exposure():
    _, observed, expected = _load_manhattan()
    assert observed.size == expected.size
    assert expected.size == 981
    assert np.all(expected > 0.0)


def test_maintained_manhattan_driver_preprocesses_positive_exposure():
    namespace = runpy.run_path(str(ROOT / "scripts" / "test_manhattan_scan.py"))
    coords, observed, expected = namespace["load_data"]()
    assert coords.shape[0] == observed.size == expected.size == 981
    assert np.all(expected > 0.0)


@pytest.mark.parametrize("method", ["FLEXIBLE", "CIRCULAR"])
def test_mc_pvalues_present(method):
    coords, observed, expected = _load_manhattan()
    res = scan(
        coords=coords,
        observed=observed,
        expected=expected,
        model="POISSON",
        scanmethod=method,
        stattype="RESTRICTED",
        clustertype="HOT",
        # Keep the all-982-area integration smoke bounded: exact flexible
        # enumeration is exponential in K.  Higher-budget performance runs
        # belong in the opt-in benchmarks, not the default correctness suite.
        K=min(MANHATTAN_SMOKE_K, len(observed)),
        simcount=max(1, int(os.environ.get("SIMCOUNT", str(MANHATTAN_SMOKE_SIMCOUNT)))),
        seed=7,
        knn_method="geometry",
        n_jobs_centers=1,
    )
    assert isinstance(res, dict)
    # The result key is 'pval'; no 'pvalue' alias exists (IA-35, FX-27).
    p = res["pval"]
    assert "pvalue" not in res
    assert 0.0 < float(p) <= 1.0
    assert float(p) == pytest.approx(int(res["rank"]) / (int(res["scan_settings"]["simcount"]) + 1))


def test_both_parallel_structure():
    coords, observed, expected = _load_manhattan()
    res = scan(
        coords=coords,
        observed=observed,
        expected=expected,
        model="POISSON",
        scanmethod="FLEXIBLE",
        stattype="RESTRICTED",
        clustertype="BOTH",
        K=min(MANHATTAN_SMOKE_K, len(observed)),
        simcount=0,
        seed=123,
        knn_method="geometry",
        both_parallel=True,
        n_jobs_centers=max(2, min((os.cpu_count() or 2), 4)),
    )
    assert isinstance(res, dict)
    assert res.get("type") == "BOTH"
    assert "hot" in res and "cold" in res and "primary" in res


@pytest.mark.parametrize("method", ["FLEXIBLE", "CIRCULAR"])
def test_scheduler_backends_equal_results(method):
    coords, observed, expected = _load_manhattan()
    res_a = scan(
        coords=coords,
        observed=observed,
        expected=expected,
        model="POISSON",
        scanmethod=method,
        stattype="RESTRICTED",
        clustertype="HOT",
        K=min(MANHATTAN_SMOKE_K, len(observed)),
        simcount=0,
        seed=42,
        knn_method="geometry",
        n_jobs_centers=4,
        scheduler_backend="ATOMIC",
    )
    res_w = scan(
        coords=coords,
        observed=observed,
        expected=expected,
        model="POISSON",
        scanmethod=method,
        stattype="RESTRICTED",
        clustertype="HOT",
        K=min(MANHATTAN_SMOKE_K, len(observed)),
        simcount=0,
        seed=42,
        knn_method="geometry",
        n_jobs_centers=4,
        scheduler_backend="WORK_STEAL",
    )
    assert isinstance(res_a, dict) and isinstance(res_w, dict)
    assert res_a["stats"] == res_w["stats"]  # no `.get` defaults (IA-35, tests B F17)
    assert list(res_a["area"]) == list(res_w["area"])
