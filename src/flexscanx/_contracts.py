from __future__ import annotations

import math
import numbers
from typing import Any, TypeGuard

DIRECTION_REQUIRED_KEYS = frozenset({"area", "n_case", "expected", "stats", "rank", "type"})
BOTH_REQUIRED_KEYS = frozenset({"type", "primary_type", "primary", "hot", "cold"})
SERIES_REQUIRED_KEYS = frozenset({"per_time", "times", "scan_settings"})
VALID_DIRECTIONS = frozenset({"HOT", "COLD"})


def _ensure_dict(obj: Any, *, where: str) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError(f"{where} must be a dict")
    return obj


def _ensure_required_keys(d: dict[str, Any], required: frozenset[str], *, where: str) -> None:
    missing = sorted(required - set(d))
    if missing:
        raise ValueError(f"{where} is missing required keys: {missing}")


def _is_int(value: Any) -> TypeGuard[numbers.Integral]:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _is_real(value: Any) -> TypeGuard[numbers.Real]:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _check_cluster_values(d: dict[str, Any], *, where: str, n_areas: int | None) -> None:
    """Reject values no scan can produce: the shape checks alone let them pass."""
    stats = d.get("stats")
    if not _is_real(stats) or not math.isfinite(float(stats)) or float(stats) < 0.0:
        raise ValueError(f"{where}.stats must be a finite number >= 0, got {stats!r}")
    rank = d.get("rank")
    if rank is not None and (not _is_int(rank) or int(rank) < 1):
        raise ValueError(f"{where}.rank must be an integer >= 1, got {rank!r}")
    pval = d.get("pval")
    if pval is not None and (
        not _is_real(pval) or not math.isfinite(float(pval)) or not 0.0 < float(pval) <= 1.0
    ):
        raise ValueError(f"{where}.pval must be a finite number in (0, 1] or None, got {pval!r}")
    for key in ("n_case", "expected"):
        value = d.get(key)
        if value is not None and (not _is_real(value) or not math.isfinite(float(value))):
            raise ValueError(f"{where}.{key} must be a finite number, got {value!r}")
    upper = "N" if n_areas is None else str(int(n_areas))
    for value in d.get("area") or []:
        if not _is_int(value) or int(value) < 1 or (n_areas is not None and int(value) > n_areas):
            raise ValueError(f"{where}.area IDs must be integers in [1, {upper}], got {value!r}")


def _n_areas_from_settings(d: dict[str, Any]) -> int | None:
    settings = d.get("scan_settings")
    if not isinstance(settings, dict):
        return None
    static = settings.get("static")
    for source in (static if isinstance(static, dict) else {}, settings):
        value = source.get("N")
        if _is_int(value) and int(value) >= 1:
            return int(value)
    return None


def validate_direction_result_contract(
    result: Any,
    *,
    require_scan_settings: bool = False,
    where: str = "result",
    n_areas: int | None = None,
) -> dict[str, Any]:
    """Validate single-direction result envelope."""
    d = _ensure_dict(result, where=where)
    _ensure_required_keys(d, DIRECTION_REQUIRED_KEYS, where=where)
    if n_areas is None:
        n_areas = _n_areas_from_settings(d)

    dtype = str(d.get("type", "")).upper()
    if dtype not in VALID_DIRECTIONS:
        raise ValueError(f"{where}.type must be HOT or COLD, got {d.get('type')!r}")

    if require_scan_settings and "scan_settings" not in d:
        raise ValueError(f"{where} must include 'scan_settings'")
    if "scan_settings" in d and not isinstance(d["scan_settings"], dict):
        raise ValueError(f"{where}.scan_settings must be a dict when present")

    if not isinstance(d.get("area"), list):
        raise ValueError(f"{where}.area must be a list")
    _check_cluster_values(d, where=where, n_areas=n_areas)
    if "secondaries" in d:
        secs = d["secondaries"]
        if not isinstance(secs, list):
            raise ValueError(f"{where}.secondaries must be a list when present")
        for i, sec in enumerate(secs):
            sec_d = _ensure_dict(sec, where=f"{where}.secondaries[{i}]")
            _ensure_required_keys(sec_d, DIRECTION_REQUIRED_KEYS, where=f"{where}.secondaries[{i}]")
            sec_type = str(sec_d.get("type", "")).upper()
            if sec_type not in VALID_DIRECTIONS:
                raise ValueError(
                    f"{where}.secondaries[{i}].type must be HOT or COLD, got {sec_d.get('type')!r}"
                )
            if not isinstance(sec_d.get("area"), list):
                raise ValueError(f"{where}.secondaries[{i}].area must be a list")
            _check_cluster_values(sec_d, where=f"{where}.secondaries[{i}]", n_areas=n_areas)
    return d


def validate_both_result_contract(
    result: Any,
    *,
    require_scan_settings: bool = False,
    where: str = "result",
    n_areas: int | None = None,
) -> dict[str, Any]:
    """Validate BOTH result envelope.

    With ``require_scan_settings`` (a ``scan()`` result) the directional ``hot``
    and ``cold`` branches must carry their own ``scan_settings`` as well.
    """
    d = _ensure_dict(result, where=where)
    _ensure_required_keys(d, BOTH_REQUIRED_KEYS, where=where)
    if n_areas is None:
        n_areas = _n_areas_from_settings(d)

    if str(d.get("type", "")).upper() != "BOTH":
        raise ValueError(f"{where}.type must be 'BOTH', got {d.get('type')!r}")

    primary_type = str(d.get("primary_type", "")).upper()
    if primary_type not in VALID_DIRECTIONS:
        raise ValueError(f"{where}.primary_type must be HOT or COLD, got {d.get('primary_type')!r}")

    for branch in ("hot", "cold"):
        validate_direction_result_contract(
            d[branch],
            require_scan_settings=require_scan_settings,
            where=f"{where}.{branch}",
            n_areas=n_areas,
        )
    primary = validate_direction_result_contract(
        d["primary"], require_scan_settings=False, where=f"{where}.primary", n_areas=n_areas
    )
    primary_dir = str(primary.get("type", "")).upper()
    if primary_dir != primary_type:
        raise ValueError(
            f"{where}.primary.type ({primary_dir}) must match {where}.primary_type ({primary_type})"
        )

    if require_scan_settings and "scan_settings" not in d:
        raise ValueError(f"{where} must include 'scan_settings'")
    if "scan_settings" in d and not isinstance(d["scan_settings"], dict):
        raise ValueError(f"{where}.scan_settings must be a dict when present")
    return d


def validate_scan_result_contract(
    result: Any,
    *,
    require_scan_settings: bool = False,
    where: str = "result",
    n_areas: int | None = None,
) -> dict[str, Any]:
    """Validate scan() envelope (single direction or BOTH).

    Values are checked as well as shape: statistics finite and non-negative,
    ranks integers >= 1, p-values in (0, 1] or None, and area IDs integers in
    ``[1, N]`` when N is known (from ``n_areas`` or the provenance).
    """
    d = _ensure_dict(result, where=where)
    if str(d.get("type", "")).upper() == "BOTH":
        return validate_both_result_contract(
            d, require_scan_settings=require_scan_settings, where=where, n_areas=n_areas
        )
    return validate_direction_result_contract(
        d, require_scan_settings=require_scan_settings, where=where, n_areas=n_areas
    )


def validate_series_entry_contract(
    result: Any, *, where: str = "result", n_areas: int | None = None
) -> dict[str, Any]:
    """Validate one entry from ``scan_series().per_time``.

    Per-time entries intentionally omit ``scan_settings``; the shared provenance lives on
    the series-level envelope.
    """
    return validate_scan_result_contract(
        result, require_scan_settings=False, where=where, n_areas=n_areas
    )


def validate_series_result_contract(result: Any, *, where: str = "result") -> dict[str, Any]:
    """Validate scan_series() envelope."""
    d = _ensure_dict(result, where=where)
    _ensure_required_keys(d, SERIES_REQUIRED_KEYS, where=where)

    per_time = d.get("per_time")
    if not isinstance(per_time, list):
        raise ValueError(f"{where}.per_time must be a list")
    times = d.get("times")
    if not isinstance(times, list):
        raise ValueError(f"{where}.times must be a list")
    if len(times) != len(per_time):
        raise ValueError(
            f"{where}.times length ({len(times)}) must equal "
            f"{where}.per_time length ({len(per_time)})"
        )
    if not isinstance(d.get("scan_settings"), dict):
        raise ValueError(f"{where}.scan_settings must be a dict")

    n_areas = _n_areas_from_settings(d)
    for i, entry in enumerate(per_time):
        validate_series_entry_contract(entry, where=f"{where}.per_time[{i}]", n_areas=n_areas)
    return d
