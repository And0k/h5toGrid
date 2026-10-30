"""Coefficient-date extraction for binary groups (h5py primary)."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

from . import devices, pytables_fallback
from ._backends import H5PY_AVAILABLE, h5py
from .timestamps import _convert_matlab_serial_date, _validate_and_format_date

logger = logging.getLogger(__name__)
_LEGACY_CONTAINERS = frozenset({".h5", ".hdf5", ".mat"})


def _decode_text(value):
    """Decode HDF5 byte scalars without changing numeric values."""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    return value


def _datetime_from_value(value) -> Optional[datetime]:
    """Parse ISO text, datetime64/datetime, or legacy numeric timestamps."""
    value = _decode_text(value)
    if isinstance(value, datetime):
        return value
    if isinstance(value, np.datetime64):
        try:
            return np.datetime64(value, "s").item()
        except Exception:
            return None
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("T", " ").strip())
        except ValueError:
            return None
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        try:
            number = float(value)
            if not np.isfinite(number):
                return None
            seconds = number / 1e6 if number > 1e10 else number
            return datetime.fromtimestamp(seconds, tz=timezone.utc).replace(tzinfo=None)
        except (ValueError, OSError, OverflowError):
            return None
    return None


def _dataset_values(node) -> List:
    """Values from scalar/array datasets as a flat list."""
    try:
        values = node[()]
    except Exception:
        return []
    if isinstance(values, np.ndarray):
        return values.ravel().tolist()
    return [values]


def _max_datetime(values: Iterable) -> Optional[datetime]:
    """Latest parseable datetime from *values* (missing values ignored)."""
    moments = [moment for value in values if (moment := _datetime_from_value(value))]
    return max(moments) if moments else None


def _group_name(dev_group_name: str) -> str:
    return str(dev_group_name).strip().strip("/") or "/"


def _coef_date_h5py(handle: h5py.File, group_name: str) -> Optional[str | datetime]:
    """Preferred coef-date candidates from one h5py device group."""
    group_path, coef_path = f"/{group_name}", f"/{group_name}/coef"
    if group_path not in handle or coef_path not in handle:
        return None
    coef = handle[coef_path]
    if "date" in coef.attrs:
        # Group date attributes are authoritative TCM metadata: preserve the
        # stored spelling (ISO ``T`` included) instead of reformatting it.
        stored = _decode_text(coef.attrs["date"])
        return stored if _datetime_from_value(stored) else None
    if "date" in coef and isinstance(coef["date"], h5py.Dataset):
        if moment := _max_datetime(_dataset_values(coef["date"])):
            return moment
    if "TimeProcessed" in coef and isinstance(coef["TimeProcessed"], h5py.Dataset):
        serials = [
            float(value)
            for value in _dataset_values(coef["TimeProcessed"])
            if isinstance(value, (int, float, np.integer, np.floating))
        ]
        if serials:
            return max(_convert_matlab_serial_date(serial) for serial in serials)
    if "Vabs0" in coef and "timestamp" in coef["Vabs0"].attrs:
        return _datetime_from_value(_decode_text(coef["Vabs0"].attrs["timestamp"]))
    return None


def _coef_date_tables(h5_file_path: Path, group_name: str) -> Optional[str | datetime]:
    """Legacy PyTables equivalents of the h5py coef-date candidates."""
    try:
        with pytables_fallback.open_legacy_file(h5_file_path) as h5file:
            coef_path = f"/{group_name}/coef"
            if f"{coef_path}/date" in h5file:
                if moment := _max_datetime(_dataset_values(h5file.get_node(f"{coef_path}/date"))):
                    return moment
            if f"{coef_path}/TimeProcessed" in h5file:
                serials = [
                    float(value)
                    for value in _dataset_values(h5file.get_node(f"{coef_path}/TimeProcessed"))
                    if isinstance(value, (int, float, np.integer, np.floating))
                ]
                if serials:
                    return max(_convert_matlab_serial_date(serial) for serial in serials)
            if f"{coef_path}/Vabs0" in h5file:
                timestamp = getattr(h5file.get_node(f"{coef_path}/Vabs0")._v_attrs, "timestamp", None)
                if moment := _datetime_from_value(_decode_text(timestamp)):
                    return moment
    except Exception:
        logger.debug("Legacy coef-date fallback failed for %s:%s", h5_file_path, group_name, exc_info=True)
    return None


def extract_coef_date_from_binary(h5_file_path: Path, dev_group_name: str) -> Optional[str]:
    """Extract and validate the latest coef date for one binary device group."""
    path, group_name = Path(h5_file_path), _group_name(dev_group_name)
    stored = None
    if H5PY_AVAILABLE:
        try:
            with h5py.File(str(path), "r") as handle:
                stored = _coef_date_h5py(handle, group_name)
        except Exception:
            logger.debug("h5py coef-date read failed for %s:%s", path, group_name, exc_info=True)
    if stored is None and path.suffix.lower() in _LEGACY_CONTAINERS:
        stored = _coef_date_tables(path, group_name)
    if stored is None:
        logger.debug("No coef date found in %s/%s", path, group_name)
        return None
    if isinstance(stored, str):
        return stored
    return _validate_and_format_date(stored, path, group_name, "coef date")


def extract_coef_dates_from_raw_binary_files(h5_files: List[Path], dev_ids: List[str]) -> Dict[str, str]:
    """Extract coef dates for *dev_ids* from raw binary files in priority order."""
    wanted, results = set(dev_ids), {}
    for h5_file_path in h5_files:
        for normalized_id, group_names in devices.extract_devices_from_binary_groups(h5_file_path).items():
            if normalized_id not in wanted or normalized_id in results:
                continue
            for group_name in group_names:
                if coef_date := extract_coef_date_from_binary(h5_file_path, group_name.name):
                    results[normalized_id] = coef_date
                    break
    return results
