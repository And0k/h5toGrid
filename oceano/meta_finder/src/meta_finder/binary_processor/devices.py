"""Device discovery in binary files (h5py primary, PyTables legacy fallback)."""

from __future__ import annotations

import logging
from pathlib import Path, PurePosixPath
from typing import Dict, Iterable, List

from . import pytables_fallback, reader
from ._backends import H5PY_AVAILABLE, h5py
from ..data_proc_funcs import _extract_device_ids_from_column_name
from ..parse_data_file_name import extract_device_ids_from_prefixed_name

logger = logging.getLogger(__name__)

_GENERIC_DEVICE_IDS = frozenset({"*", "i", "w", "p"})


def _valid_device_ids(names: Iterable[str]) -> List[str]:
    """Parse group/table names and drop generic device placeholders."""
    device_ids = [
        device_id
        for name in names
        for device_id in extract_device_ids_from_prefixed_name(name, msg_what="group name ")
        if device_id not in _GENERIC_DEVICE_IDS
    ]
    return list(dict.fromkeys(device_ids))


def _root_group_names(path: Path) -> List[str]:
    """Root group names via h5py (the legacy fallback is applied by callers)."""
    return reader.list_root_groups(path)


def _root_group_names_tables(path: Path) -> List[str]:
    """Root group names through legacy PyTables."""
    try:
        with pytables_fallback.open_legacy_file(path) as h5file:
            return [
                node._v_pathname.strip("/")
                for node in h5file.walk_nodes(where="/", classname="Group")
                if node._v_pathname != "/" and "/" not in node._v_pathname.strip("/")
            ]
    except Exception:
        return []


def extract_devices_from_binary_groups(h5_file_path: Path) -> Dict[str, List[PurePosixPath]]:
    """Map normalized device IDs to their root-level binary group paths."""
    names = _root_group_names(Path(h5_file_path))
    if not names and Path(h5_file_path).suffix.lower() in {".h5", ".hdf5", ".mat"}:
        names = _root_group_names_tables(Path(h5_file_path))
    device_groups: Dict[str, List[PurePosixPath]] = {}
    for name in names:
        for device_id in _valid_device_ids([name]):
            device_groups.setdefault(device_id, []).append(PurePosixPath(f"/{name}"))
    if not device_groups:
        logger.debug("No device groups found in binary file %s", h5_file_path)
    return device_groups


def _h5py_column_names(h5_file_path: Path, table_path: str) -> List[str]:
    """Compound field names for one HDF5 table path (empty when unavailable)."""
    if not H5PY_AVAILABLE:
        return []
    try:
        with h5py.File(str(h5_file_path), "r") as handle:
            name = reader._normalize_node_name(table_path)
            node = handle[name] if name and name in handle else None
            if isinstance(node, h5py.Dataset) and node.dtype.names:
                return list(node.dtype.names)
    except Exception:
        logger.debug("h5py column read failed for %s:%s", h5_file_path, table_path, exc_info=True)
    return []


def _tables_column_names(h5_file_path: Path, table_path: str) -> List[str]:
    """PyTables column names for one legacy HDF5 table path."""
    try:
        with pytables_fallback.open_legacy_file(h5_file_path) as h5file:
            if table_path not in h5file:
                return []
            table = h5file.get_node(table_path)
            return list(getattr(table.cols, "_v_colnames", []) or [])
    except Exception:
        return []


def _is_time_column(name: str) -> bool:
    lowered = name.lower()
    return lowered in {"index", "time", "date", "timestamp"} or "time" in lowered or "date" in lowered


def extract_device_ids_from_binary_table_columns(h5_file_path: Path, table_path: str) -> List[str]:
    """Extract device IDs from combined-table column names (time column skipped)."""
    path = Path(h5_file_path)
    columns = _h5py_column_names(path, table_path)
    if not columns and path.suffix.lower() in {".h5", ".hdf5", ".mat"}:
        columns = _tables_column_names(path, table_path)
    device_ids = [
        device_id
        for column in columns
        if not _is_time_column(column)
        for device_id in _extract_device_ids_from_column_name(column)
    ]
    unique_ids = list(dict.fromkeys(device_ids))
    if columns and not unique_ids:
        logger.debug("No device columns found in %s:%s", h5_file_path, table_path)
    return unique_ids


def iter_table_paths(h5_file_path: Path) -> List[PurePosixPath]:
    """All compound-table paths, preferring h5py and falling back to PyTables."""
    path = Path(h5_file_path)
    if paths := list(reader.iter_compound_table_paths(path)):
        return paths
    if path.suffix.lower() not in {".h5", ".hdf5", ".mat"}:
        return []
    try:
        with pytables_fallback.open_legacy_file(path) as h5file:
            return [
                PurePosixPath(node._v_pathname) for node in h5file.walk_nodes(where="/", classname="Table")
            ]
    except Exception:
        return []
