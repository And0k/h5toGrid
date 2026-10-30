"""Legacy PyTables reader for HDF5/MAT tables (never used for NC)."""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import tables as _tables
except ImportError:  # optional legacy backend
    _tables = None

from . import timestamps

logger = logging.getLogger(__name__)
TABLES_AVAILABLE = _tables is not None


def tables_available() -> bool:
    """Whether the optional legacy PyTables backend is installed."""
    return TABLES_AVAILABLE


def require_tables(path: Path):
    """Return the PyTables module or raise a debug-logged runtime error."""
    if _tables is None:
        logger.debug("PyTables unavailable; legacy HDF5/MAT fallback disabled for %s", path)
        raise RuntimeError(f"PyTables unavailable for legacy fallback: {path}")
    return _tables


def open_legacy_file(path: Path):
    """Open *path* with PyTables, raising a logged error when unavailable."""
    return require_tables(path).open_file(str(path), mode="r")


def _candidate_time_column(table) -> Optional[str]:
    """Preferred time-like column, else a datetime-typed first column."""
    columns = list(getattr(table.cols, "_v_colnames", []) or [])
    exact = next(
        (name for name in columns if name.lower() in {"index", "time", "date", "timestamp"}),
        None,
    )
    if exact:
        return exact
    partial = next((name for name in columns if "time" in name.lower() or "date" in name.lower()), None)
    if partial:
        return partial
    if columns and hasattr(getattr(table.cols, columns[0]), "dtype"):
        first_dtype = str(getattr(table.cols, columns[0]).dtype).lower()
        if "time" in first_dtype or "datetime64" in first_dtype:
            return columns[0]
    return None


def _read_table_edges(
    table, time_column: str, h5_file_path: Path, table_path: str
) -> Optional[Tuple[str, str]]:
    """Read first/last values of *time_column* and convert them."""
    if not table.nrows:
        logger.warning("No rows in HDF5 file %s, table: %s", h5_file_path, table_path)
        return None
    try:
        column = getattr(table.cols, time_column)
        first, last = column[0], column[table.nrows - 1]
    except Exception as exc:
        logger.warning(
            "Error reading time column from HDF5 file %s, table: %s: %s", h5_file_path, table_path, exc
        )
        return None
    return timestamps._convert_timestamps(
        [first, last] if table.nrows > 1 else [first], table._v_attrs, 0, -1 if table.nrows > 1 else 0
    )


def _extract_time_range_from_table_path(h5_file_path: Path, table_path: str) -> Optional[Tuple[str, str]]:
    """Extract ``(start, end)`` from one PyTables table path (legacy H5/MAT)."""
    try:
        with open_legacy_file(h5_file_path) as h5file:
            if table_path not in h5file:
                logger.debug("Table path '%s' does not exist in HDF5 file %s", table_path, h5_file_path)
                return None
            table = h5file.get_node(table_path)
            if not hasattr(table, "cols"):
                logger.warning("Not found any cols in HDF5 file %s, table: %s", h5_file_path, table_path)
                return None
            if not (time_column := _candidate_time_column(table)):
                logger.warning("Not found time col in HDF5 file %s, table: %s", h5_file_path, table_path)
                return None
            return _read_table_edges(table, time_column, Path(h5_file_path), table_path)
    except RuntimeError:
        return None
    except Exception as exc:
        logger.error(
            "Error extracting time range from HDF5 file %s, table %s: %s", h5_file_path, table_path, exc
        )
        return None


def extract_time_ranges_from_combined_table(
    h5_file_path: Path, table_path: str, dev_ids: List[str]
) -> Dict[str, Optional[Tuple[str, str, str, str]]]:
    """Legacy combined-table extractor: device columns share one time column."""
    from ..data_proc_funcs import _extract_device_ids_from_column_name

    result = {dev_id: None for dev_id in dev_ids}
    try:
        with open_legacy_file(h5_file_path) as h5file:
            if table_path not in h5file:
                logger.error("Table path '%s' does not exist in HDF5 file %s", table_path, h5_file_path)
                return {dev_id: None for dev_id in dev_ids}
            table = h5file.get_node(table_path)
            if hasattr(table, "cols") and hasattr(table.cols, "_v_colnames"):
                col_names = table.cols._v_colnames
                time_col = next(
                    (
                        name
                        for name in col_names
                        if "time" in name.lower() or "date" in name.lower() or name == "index"
                    ),
                    None,
                )
                if time_col and table.nrows:
                    try:
                        time_values = [getattr(table.cols, time_col)[0]]
                        if table.nrows > 1:
                            time_values.append(getattr(table.cols, time_col)[table.nrows - 1])
                    except Exception as exc:
                        logger.error(
                            "Error reading time column from HDF5 file %s, table: %s: %s",
                            h5_file_path,
                            table_path,
                            exc,
                        )
                        return {dev_id: None for dev_id in dev_ids}
                    for col_name in col_names:
                        if col_name == time_col:
                            continue
                        for device_id in _extract_device_ids_from_column_name(col_name):
                            if device_id in dev_ids:
                                try:
                                    column = getattr(table.cols, col_name)
                                    device_data = [column[0]]
                                    if table.nrows > 1:
                                        device_data.append(column[table.nrows - 1])
                                    has_data = any(
                                        (not np.issubdtype(val.dtype, np.number) or not np.isnan(val))
                                        if hasattr(val, "dtype")
                                        else val and str(val).lower() not in ["nan", "null", ""]
                                        for val in device_data
                                    )
                                    if has_data and time_values:
                                        start_time, end_time = timestamps._convert_timestamps(
                                            time_values, table._v_attrs, 0, -1
                                        )
                                        result[device_id] = (start_time, end_time, "-", "-")
                                except Exception as exc:
                                    logger.error(
                                        "Error reading device column %s from HDF5 file %s, table %s: %s",
                                        col_name,
                                        h5_file_path,
                                        table_path,
                                        exc,
                                    )
    except RuntimeError:
        pass
    except Exception as exc:
        logger.error(
            "Error extracting time ranges from combined HDF5 table %s:%s: %s",
            h5_file_path,
            table_path,
            exc,
        )
    return result
