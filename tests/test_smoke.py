import flexscanx as p


def test_smoke_import():
    """The compiled core loads and matches the package version.

    IA-35 (FX-27): the old check accepted any string, including the
    "unavailable" fallback that core_version() returns when _core is missing.
    """
    v = p.core_version()
    assert v != "unavailable"
    assert v == f"{p.__version__}-core"
