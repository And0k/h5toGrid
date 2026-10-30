"""Time-edge extraction for binary groups and legacy combined tables."""

from __future__ import annotations

import logging
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import devices, discovery, pytables_fallback, reader, timestamps
from ._backends import H5PY_AVAILABLE, h5py

logger = logging.getLogger(__name__)
_LEGACY_CONTAINERS = frozenset({".h5", ".hdf5", ".mat"})


def extract_time_range_from_binary_table(
    h5_file_path: Path, table_path: str
) -> Optional[Tuple[str, str, str, str]]:
    """Extract ``(start, end, burst_dt, bursts_t)`` from one binary table/group."""
    if edges := reader.extract_time_range_from_h5py_table(h5_file_path, table_path):
        start_time, end_time = edges
        return start_time, end_time, "-", "-"
    if Path(h5_file_path).suffix.lower() in _LEGACY_CONTAINERS:
        if legacy := pytables_fallback._extract_time_range_from_table_path(h5_file_path, table_path):
            start_time, end_time = legacy
            return start_time, end_time, "-", "-"
    return None


def add_device_result(
    device_results: Dict[str, Dict[str, Dict[Tuple[Path, PurePosixPath], Dict[str, Any]]]],
    device_id: str,
    h5_file_path: Path,
    table_path: PurePosixPath | str,
    time_range: Optional[Tuple[str, str, str, str]] = None,
    averaging_interval: Optional[int] = None,
) -> bool:
    """Add one binary source to *device_results*, preserving first time edges."""
    is_new = device_id not in device_results
    if is_new:
        device_results[device_id] = {"time_info": time_range, "data_paths": {}}
    metadata: Dict[str, Any] = {"devices": [device_id]}
    if averaging_interval is not None:
        metadata["averaging_interval"] = averaging_interval
    device_results[device_id]["data_paths"][(Path(h5_file_path), PurePosixPath(table_path))] = metadata
    return is_new


def _h5py_time_field(columns: List[str]) -> Optional[str]:
    """Preferred time-like compound field (exact match before substring match)."""
    for candidate in ("index", "time", "date", "timestamp"):
        exact = next((name for name in columns if name.lower() == candidate), None)
        if exact:
            return exact
    return next(
        (
            name
            for name in columns
            for candidate in ("index", "time", "date", "timestamp")
            if candidate in name.lower()
        ),
        None,
    )


def _has_device_values(values: Any) -> bool:
    """Whether first/last compound values contain usable (non-missing) data."""
    for value in np.ravel(values):
        if value is None:
            continue
        if isinstance(value, float) and np.isnan(value):
            continue
        if str(value).lower() in {"nan", "null", "nat", ""}:
            continue
        return True
    return False


def _h5py_combined_edges(
    h5_file_path: Path, table_path: str, dev_ids: List[str]
) -> Dict[str, Optional[Tuple[str, str, str, str]]]:
    """Extract shared time edges for device columns via h5py compound reads."""
    result = {dev_id: None for dev_id in dev_ids}
    if not H5PY_AVAILABLE:
        return result
    try:
        with h5py.File(str(h5_file_path), "r") as handle:
            name = reader._normalize_node_name(table_path)
            table = handle[name] if name and name in handle else None
            if not isinstance(table, h5py.Dataset) or not table.dtype.names:
                return result
            columns = list(table.dtype.names)
            time_field = _h5py_time_field(columns)
            if not time_field or not table.shape[0]:
                return result
            last = table.shape[0] - 1
            attrs = reader.node_attrs(table)
            start = timestamps.to_datetime_str(table[time_field][0], attrs=attrs, cf_units=attrs.get("units"))
            end = timestamps.to_datetime_str(
                table[time_field][last], attrs=attrs, cf_units=attrs.get("units")
            )
            if not start or not end:
                return result
            for column in columns:
                if column == time_field:
                    continue
                for device_id in devices._valid_device_ids([column]):
                    if device_id in result and _has_device_values(table[column][[0, last]]):
                        result[device_id] = (start, end, "-", "-")
    except Exception:
        logger.debug("h5py combined-table read failed for %s:%s", h5_file_path, table_path, exc_info=True)
    return result


def extract_time_ranges_from_binary_combined(
    h5_file_path: Path, table_path: str, dev_ids: List[str]
) -> Dict[str, Optional[Tuple[str, str, str, str]]]:
    """Extract device edges from a combined table (h5py primary for H5/NC)."""
    if combined := {
        dev_id: edges
        for dev_id, edges in _h5py_combined_edges(Path(h5_file_path), table_path, dev_ids).items()
        if edges
    }:
        return {**{dev_id: None for dev_id in dev_ids}, **combined}
    if Path(h5_file_path).suffix.lower() in _LEGACY_CONTAINERS:
        return pytables_fallback.extract_time_ranges_from_combined_table(
            Path(h5_file_path), table_path, dev_ids
        )
    return {dev_id: None for dev_id in dev_ids}


def _ordered_files(h5_files_by_type: Dict[str, List[Path]]) -> List[Tuple[str, Path]]:
    """Flatten category-grouped files in category priority, NC-first order."""
    return sorted(
        ((category, Path(path)) for category, paths in h5_files_by_type.items() for path in paths),
        key=lambda item: (
            discovery.category_priority(item[0]),
            discovery.format_rank(item[1]),
            item[1].name.lower(),
        ),
    )


def _merge_edges(current: Optional[Tuple[str, str]], candidate: Tuple[str, str]) -> Tuple[str, str]:
    """Widen *current* ISO edges with *candidate* edges."""
    if not current:
        return candidate
    return min(current[0], candidate[0]), max(current[1], candidate[1])


def extract_time_range_from_binary_index(
    h5_files_by_type: Dict[str, List[Path]], dev_ids: List[str]
) -> Dict[str, Tuple[str, str]]:
    """Extract raw time edges per device, first category/format source wins.

    All root groups for a device within that winning file are widened; lower
    priority files are ignored once a device has edges.
    """
    wanted, results, found = set(dev_ids), {}, set()
    for _, file_path in _ordered_files(h5_files_by_type):
        for device_id, group_paths in devices.extract_devices_from_binary_groups(file_path).items():
            if device_id not in wanted or device_id in found:
                continue
            edges = None
            for group_path in group_paths:
                if time_range := extract_time_range_from_binary_table(file_path, group_path):
                    edges = _merge_edges(edges, time_range[:2])
            if edges:
                results[device_id] = edges
                found.add(device_id)
    return results
