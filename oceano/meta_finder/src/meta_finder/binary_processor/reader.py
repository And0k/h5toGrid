"""h5py primary reader for binary (HDF5/MAT/NC) time edges."""

from __future__ import annotations

import logging
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Optional, Tuple

import numpy as np

from . import timestamps
from ._backends import H5PY_AVAILABLE, h5py

logger = logging.getLogger(__name__)


def list_root_groups(path: Path | str) -> list[str]:
    """Return root-level HDF5 group names (``[]`` when unreadable)."""
    if not H5PY_AVAILABLE:
        return []
    try:
        with h5py.File(str(path), "r") as handle:
            return [name for name, obj in handle.items() if isinstance(obj, h5py.Group)]
    except Exception:
        logger.debug("Unable to list root groups in binary file %s", path, exc_info=True)
        return []


def _normalize_node_name(table_or_group: Any) -> str:
    """Normalize group/dataset selectors to slash-separated HDF5 paths."""
    text = table_or_group if isinstance(table_or_group, str) else str(table_or_group or "")
    return text.replace("\\", "/").strip("/")


def _get_node(handle: h5py.File, table_or_group: Any) -> h5py.HLObject | None:
    """Resolve a group/dataset selector; ``None`` selects the file root."""
    name = _normalize_node_name(table_or_group)
    if not name:
        return handle
    return handle[name] if name in handle else None


def _decode_scalar(value: Any) -> Any:
    """Decode HDF5 byte scalars/arrays to text without changing numbers."""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray) and value.dtype.kind in {"S", "U"}:
        return [_decode_scalar(item) for item in value.tolist()]
    return value


def node_attrs(node: h5py.HLObject) -> dict[str, Any]:
    """HDF5 attributes as a plain dict with byte values decoded."""
    try:
        attrs = dict(node.attrs)
    except Exception:
        return {}
    return {key: _decode_scalar(value) for key, value in attrs.items()}


def compound_time_field(dataset: h5py.Dataset) -> Optional[str]:
    """Preferred time-like field of a compound dataset (or its first field)."""
    field_names = list(dataset.dtype.names or [])
    for candidate in ("index", "time", "date", "timestamp"):
        exact = next((name for name in field_names if name.lower() == candidate), None)
        if exact:
            return exact
        partial = next((name for name in field_names if candidate in name.lower()), None)
        if partial:
            return partial
    return field_names[0] if field_names else None


def _time_dataset_in_group(group: h5py.Group) -> Tuple[Optional[h5py.Dataset], Optional[str]]:
    """Find the time-bearing dataset directly inside *group*."""
    candidates = []
    if "time" in group and isinstance(group["time"], h5py.Dataset):
        return group["time"], None
    if "table" in group and isinstance(group["table"], h5py.Dataset):
        dataset = group["table"]
        return dataset, compound_time_field(dataset) if dataset.dtype.names else None
    for name, obj in group.items():
        if isinstance(obj, h5py.Dataset) and ("time" in name.lower() or "index" in name.lower()):
            candidates.append(obj)
    if len(candidates) == 1:
        dataset = candidates[0]
        return dataset, compound_time_field(dataset) if dataset.dtype.names else None
    return None, None


def _first_last_values(dataset: h5py.Dataset, field: Optional[str]) -> Tuple[Any, Any]:
    """Read only the first/last values from *dataset* (plus optional *field*)."""
    values = dataset[field] if field else dataset
    try:
        count = values.shape[0] if values.shape else 0
    except Exception:
        count = 0
    if count:
        first = values[0]
        return first, values[count - 1] if count > 1 else first
    try:
        scalar = values[()]
        return scalar, scalar
    except Exception:
        logger.debug("Empty binary dataset has no scalar value", exc_info=True)
        return None, None


def extract_time_range_from_h5py_table(path: Path | str, table_or_group: Any) -> Optional[Tuple[str, str]]:
    """Return ``(start, end)`` wall-clock strings using h5py first/last reads."""
    if not H5PY_AVAILABLE:
        return None
    try:
        with h5py.File(str(path), "r") as handle:
            node = _get_node(handle, table_or_group)
            dataset, field = (None, None)
            if isinstance(node, h5py.Dataset):
                dataset = node
                field = compound_time_field(dataset) if dataset.dtype.names else None
            elif isinstance(node, h5py.Group):
                dataset, field = _time_dataset_in_group(node)
            elif node is handle and "time" in handle and isinstance(handle["time"], h5py.Dataset):
                dataset = handle["time"]
            if dataset is None:
                return None
            attrs = node_attrs(dataset)
            cf_units = attrs.get("units")
            first, last = _first_last_values(dataset, field)
            if first is None:
                return None
            start = timestamps.to_datetime_str(first, attrs=attrs, cf_units=cf_units)
            end = (
                timestamps.to_datetime_str(last, attrs=attrs, cf_units=cf_units)
                if last is not None
                else start
            )
            return (start, end) if start and end else None
    except Exception:
        logger.debug("h5py time-edge read failed for %s:%s", path, table_or_group, exc_info=True)
        return None


def iter_compound_table_paths(path: Path | str) -> Iterable[PurePosixPath]:
    """Yield HDF5 paths of compound datasets (PyTables tables included)."""
    if not H5PY_AVAILABLE:
        return []
    try:
        with h5py.File(str(path), "r") as handle:
            paths = []

            def _collect(name: str, obj: h5py.HLObject) -> None:
                if isinstance(obj, h5py.Dataset) and obj.dtype.names:
                    paths.append(PurePosixPath(f"/{name}"))

            handle.visititems(_collect)
            return paths
    except Exception:
        logger.debug("Unable to enumerate compound tables in %s", path, exc_info=True)
        return []
