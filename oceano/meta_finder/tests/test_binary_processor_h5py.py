"""Focused regression tests for HDF5 coverage in meta_finder.binary_processor."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import h5py
import numpy as np
import pytest
import tables

from meta_finder import binary_processor as bp
from meta_finder.binary_processor import reader

_EPOCH = datetime(1970, 1, 1)
_START = datetime(2024, 6, 13, 12, 0)
_END = datetime(2024, 6, 13, 12, 30)
_START_NS = int((_START - _EPOCH).total_seconds() * 1e9)
_END_NS = int((_END - _EPOCH).total_seconds() * 1e9)


def _expected(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


_START_SEC = (_START - _EPOCH).total_seconds()
_END_SEC = (_END - _EPOCH).total_seconds()


def _write_compound_h5(path: Path, group: str = "i04") -> None:
    """Write a minimal compound H5 table with an ``index_kind`` datetime column."""
    dtype = np.dtype([("index", "<i8"), ("Vabs", "<f8")])
    with h5py.File(path, "w") as handle:
        grp = handle.create_group(group)
        table = grp.create_dataset(
            "table",
            data=np.array([(_START_NS, 1.0), (_END_NS, 2.0)], dtype=dtype),
        )
        table.attrs["index_kind"] = "datetime64[ns]"


def _write_legacy_table(path: Path, group: str = "i04") -> None:
    """Write a PyTables table with float64 epoch-second index values."""
    start = (_START - _EPOCH).total_seconds()
    end = (_END - _EPOCH).total_seconds()
    with tables.open_file(path, mode="w") as handle:
        grp = handle.create_group("/", group)
        description = {"index": tables.Float64Col(pos=0), "Vabs": tables.Float64Col(pos=1)}
        table = handle.create_table(grp, "table", description=description)
        row = table.row
        for moment, value in ((start, 1.0), (end, 2.0)):
            row["index"] = moment
            row["Vabs"] = value
            row.append()
        table.flush()


class TestHDF5Discovery:
    @pytest.mark.parametrize(
        "filename, category",
        [
            pytest.param("same.proc_noAvg.h5", "proc_noAvg", id="proc-noavg-h5"),
            pytest.param("same.proc_Avg.hdf5", "proc_Avg", id="proc-avg-hdf5-alias"),
            pytest.param("same.proc.h5", "proc", id="proc-h5"),
            pytest.param("same.raw.mat", "raw", id="raw-mat"),
            pytest.param("same.h5", "raw", id="plain-h5-is-raw"),
        ],
    )
    def test_hdf5_filenames_classify(self, tmp_path, filename, category):
        """HDF5/MAT containers classify into TCM categories without raising."""
        path = tmp_path / filename
        path.touch()
        assert bp.get_binary_type_and_priority(path)[0] == category, (
            f"{filename} should classify as {category}"
        )

    def test_binary_containers_are_one_set(self):
        """The binary set is exactly HDF5/MAT plus NC, with no duplicates."""
        from meta_finder import config

        assert set(config.extensions_binary) == set(config.extensions_hdf5) | set(config.extensions_nc), (
            "extensions_binary must be the union of HDF5 and NC extensions"
        )


class TestHDF5Reads:
    def test_primary_reader_extracts_compound_edges(self, tmp_path):
        """h5py reads first/last compound values for devices and time edges."""
        path = tmp_path / "same.proc_noAvg.h5"
        _write_compound_h5(path)

        assert bp.extract_devices_from_binary_groups(path) == {"i4": [PurePosixPath("/i04")]}, (
            "H5 root group i04 should normalize to i4"
        )
        assert bp.extract_time_range_from_binary_table(path, "/i04") == (
            _expected(_START_SEC),
            _expected(_END_SEC),
            "-",
            "-",
        ), "h5py must return first/last wall-clock edges"

    def test_combined_table_extracts_device_column_edges(self, tmp_path):
        """A combined H5 table shares its time column across device columns."""
        path = tmp_path / "same.proc.h5"
        dtype = np.dtype([("index", "<i8"), ("Vabs_i04", "<f8")])
        with h5py.File(path, "w") as handle:
            table = handle.create_dataset(
                "data",
                data=np.array([(_START_NS, 1.0), (_END_NS, 2.0)], dtype=dtype),
            )
            table.attrs["index_kind"] = "datetime64[ns]"

        combined = bp.extract_time_ranges_from_binary_combined(path, "/data", ["i4"])

        assert combined["i4"] == (_expected(_START_SEC), _expected(_END_SEC), "-", "-"), (
            "combined H5 columns must share the table time edges"
        )

    def test_legacy_fallback_used_only_when_primary_fails(self, tmp_path, monkeypatch):
        """PyTables remains available for legacy layouts when h5py finds no edges."""
        path = tmp_path / "same.proc_noAvg.h5"
        _write_legacy_table(path)
        monkeypatch.setattr(reader, "extract_time_range_from_h5py_table", lambda *_: None)

        assert bp.extract_time_range_from_binary_table(path, "/i04/table") == (
            _expected(_START_SEC),
            _expected(_END_SEC),
            "-",
            "-",
        ), "legacy PyTables fallback must preserve H5 time edges"
