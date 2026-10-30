"""Synthetic binary files shared by meta_finder tests.

The builders keep legacy HDF5/PyTables and TCM NC layouts in one place so tests
exercise real readers instead of duplicating mock hierarchies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np
import tables

EPOCH = datetime(1970, 1, 1)
DEFAULT_START = datetime(2024, 6, 13, 12, 0)
DEFAULT_END = datetime(2024, 6, 13, 12, 30)
CF_UNITS = "seconds since 1970-01-01 00:00:00"


def _split_dataset_path(dataset_path: str) -> tuple[str, str]:
    """Split a slash path into its parent group and dataset name."""
    parent, _, name = dataset_path.strip("/").rpartition("/")
    return parent, name


def _compound_data(columns: Mapping[str, Sequence]) -> np.ndarray:
    """Build a structured array from named column sequences."""
    named = {name: np.asarray(values) for name, values in columns.items()}
    dtype = np.dtype([(name, values.dtype) for name, values in named.items()])
    data = np.empty(len(next(iter(named.values()))), dtype=dtype)
    for name, values in named.items():
        data[name] = values
    return data


def write_h5_dataset(
    path: Path,
    dataset_path: str,
    data: Sequence,
    attrs: Mapping[str, object] | None = None,
    mode: str = "w",
) -> Path:
    """Write an h5py dataset, creating parent groups as needed."""
    parent, name = _split_dataset_path(dataset_path)
    with h5py.File(path, mode) as handle:
        group = handle.require_group(parent) if parent else handle
        if name in group:
            del group[name]
        dataset = group.create_dataset(name, data=np.asarray(data))
        for key, value in (attrs or {}).items():
            dataset.attrs[key] = value
    return path


def write_h5_table(
    path: Path,
    dataset_path: str,
    columns: Mapping[str, Sequence],
    attrs: Mapping[str, object] | None = None,
    mode: str = "w",
) -> Path:
    """Write an h5py compound table, creating parent groups as needed."""
    parent, name = _split_dataset_path(dataset_path)
    with h5py.File(path, mode) as handle:
        group = handle.require_group(parent) if parent else handle
        if name in group:
            del group[name]
        table = group.create_dataset(name, data=_compound_data(columns))
        for key, value in (attrs or {}).items():
            table.attrs[key] = value
    return path


def write_h5_time_group(
    path: Path,
    group: str,
    start: datetime = DEFAULT_START,
    end: datetime = DEFAULT_END,
    units: str = CF_UNITS,
    coef_date: str | None = None,
    mode: str = "a",
) -> Path:
    """Write a TCM-shaped NC/HDF5 time group with optional coef metadata."""
    origin = EPOCH.replace(tzinfo=UTC) if start.tzinfo or end.tzinfo else EPOCH
    seconds = np.array([(moment - origin).total_seconds() for moment in (start, end)], dtype="f8")
    write_h5_dataset(
        path,
        f"/{group}/time",
        seconds,
        attrs={"units": units, "calendar": "proleptic_gregorian"},
        mode=mode,
    )
    if coef_date is not None:
        write_coef_date(path, group, attr=coef_date)
    return path


def write_coef_date(
    path: Path,
    group: str,
    *,
    attr: str | None = None,
    dataset: Sequence | None = None,
    mode: str = "a",
) -> Path:
    """Write coef metadata as a group ``date`` attribute or dataset."""
    with h5py.File(path, mode) as handle:
        coef = handle.require_group(f"/{group}/coef")
        if attr is not None:
            coef.attrs["date"] = attr
        if dataset is not None:
            values = np.asarray(dataset)
            if "date" in coef:
                del coef["date"]
            if values.dtype.kind in {"S", "U"}:
                coef.create_dataset("date", data=values.tolist(), dtype=h5py.string_dtype())
            else:
                coef.create_dataset("date", data=values)
    return path


def write_legacy_table(
    path: Path,
    table_path: str,
    columns: Mapping[str, Sequence],
    attrs: Mapping[str, object] | None = None,
    mode: str = "w",
) -> Path:
    """Write a PyTables compound table used by the legacy fallback path."""
    parent, name = _split_dataset_path(table_path)
    description = {
        column: (
            tables.Float64Col(pos=position)
            if np.issubdtype(np.asarray(values).dtype, np.floating)
            else tables.Int64Col(pos=position)
        )
        for position, (column, values) in enumerate(columns.items())
    }
    named = {column: np.asarray(values) for column, values in columns.items()}
    with tables.open_file(path, mode=mode) as handle:
        group_path = f"/{parent}" if parent else "/"
        group = (
            handle.get_node(group_path)
            if group_path in handle
            else handle.create_group("/", parent)
            if parent
            else handle.root
        )
        table = handle.create_table(group, name, description=description)
        for index in range(len(next(iter(named.values())))):
            for column, values in named.items():
                table.row[column] = values[index]
            table.row.append()
        table.flush()
        for key, value in (attrs or {}).items():
            table.attrs[key] = value
    return path


_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)


def _utc_seconds(moment: datetime) -> float:
    """Seconds since the Unix epoch treating naive inputs as UTC."""
    aware = moment if moment.tzinfo else moment.replace(tzinfo=UTC)
    return (aware - _EPOCH_UTC).total_seconds()


def ns_since_epoch(moment: datetime) -> int:
    """Nanoseconds since the Unix epoch treating naive inputs as UTC."""
    return int(_utc_seconds(moment) * 1e9)


def seconds_since_epoch(moment: datetime) -> float:
    """Seconds since the Unix epoch treating naive inputs as UTC."""
    return _utc_seconds(moment)
