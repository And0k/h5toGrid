"""Focused regression tests for NC support in meta_finder.binary_processor."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pytest

from meta_finder import binary_processor as bp
from meta_finder.data_processor import sort_data_paths

_START = datetime(2024, 6, 13, 12, 0, tzinfo=timezone.utc)
_END = datetime(2024, 6, 13, 12, 30, tzinfo=timezone.utc)
_START_CF = (_START - datetime(1970, 1, 1, tzinfo=timezone.utc)).total_seconds()
_END_CF = (_END - datetime(1970, 1, 1, tzinfo=timezone.utc)).total_seconds()
_UNITS = "seconds since 1970-01-01 00:00:00"


def _write_nc(path: Path, group: str, start: float = _START_CF, end: float = _END_CF) -> None:
    """Write a minimal TCM-shaped NC/HDF5 group with CF time and coef date."""
    with h5py.File(path, "w") as handle:
        grp = handle.create_group(group)
        time = grp.create_dataset("time", data=np.array([start, end], dtype="f8"))
        time.attrs["units"] = _UNITS
        time.attrs["calendar"] = "proleptic_gregorian"
        coef = grp.create_group("coef")
        coef.attrs["date"] = _START.strftime("%Y-%m-%dT%H:%M:%S")
        handle.create_group("logFiles")


def _expected_wall_clock(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%d %H:%M:%S")


class TestNCCategories:
    @pytest.mark.parametrize(
        "filename, category",
        [
            pytest.param("same.proc_noAvg.nc", "proc_noAvg", id="proc-noavg-nc"),
            pytest.param("same.proc_Avg.nc", "proc_Avg", id="proc-avg-nc"),
            pytest.param("same.proc.nc", "proc", id="proc-nc"),
            pytest.param("same.raw.nc", "raw", id="raw-nc"),
        ],
    )
    def test_nc_filenames_classify_like_hdf5(self, tmp_path, filename, category):
        """NC filenames use the same TCM categories as HDF5 filenames."""
        path = tmp_path / filename
        path.touch()
        assert bp.get_binary_type_and_priority(path)[0] == category, (
            f"{filename} should classify as {category}"
        )

    def test_find_binary_files_orders_nc_before_hdf5(self, tmp_path):
        """Same-category NC and H5 sources are both found, with NC ranked first."""
        h5_path = tmp_path / "same.proc_noAvg.h5"
        nc_path = tmp_path / "same.proc_noAvg.nc"
        h5_path.touch()
        nc_path.touch()

        found = bp.find_binary_files(tmp_path)

        assert [path.name for path in found["proc_noAvg"]] == [nc_path.name, h5_path.name], (
            "same-category NC must sort before H5"
        )


class TestNCTimeAndDevices:
    def test_raw_nc_time_devices_and_coef(self, tmp_path):
        """Raw NC exposes root devices, CF time edges, and the coef date."""
        nc_path = tmp_path / "same.raw.nc"
        _write_nc(nc_path, "incl04")

        devices = bp.extract_devices_from_binary_groups(nc_path)
        time_range = bp.extract_time_range_from_binary_table(nc_path, "/incl04")
        raw = bp.extract_raw_binary_metadata(tmp_path, ["i4"], {"coef_date", "raw_date_range"})

        assert "i4" in devices, "NC raw group incl04 should normalize to i4"
        assert "logFiles" not in devices, "NC metadata groups must not become devices"
        assert time_range[:2] == (
            _expected_wall_clock(_START),
            _expected_wall_clock(_END),
        ), "NC CF time must convert with the UTC basis"
        assert raw["i4"]["coef_date"] == "2024-06-13T12:00:00", (
            "raw NC must preserve the stored coef-date spelling"
        )
        assert raw["i4"]["time_raw_st"] == _expected_wall_clock(_START), (
            "raw NC must expose its raw start edge"
        )
        assert raw["i4"]["time_raw_en"] == _expected_wall_clock(_END), "raw NC must expose its raw end edge"

    def test_metadata_uses_nc_time_over_same_category_hdf5(self, tmp_path):
        """NC and H5 duplicates of one probe keep NC time edges but both paths."""
        from datetime import datetime as _datetime

        nc_path = tmp_path / "same.proc_noAvg.nc"
        h5_path = tmp_path / "same.proc_noAvg.h5"
        _write_nc(nc_path, "i04")
        h5_start = _datetime(2024, 1, 1)
        h5_end = _datetime(2024, 1, 1, 1)
        dtype = np.dtype([("index", "<i8"), ("Vabs", "<f8")])
        epoch = _datetime(1970, 1, 1)
        with h5py.File(h5_path, "w") as handle:
            group = handle.create_group("i04")
            table = group.create_dataset(
                "table",
                data=np.array(
                    [
                        (int((h5_start - epoch).total_seconds() * 1e9), 1.0),
                        (int((h5_end - epoch).total_seconds() * 1e9), 2.0),
                    ],
                    dtype=dtype,
                ),
            )
            table.attrs["index_kind"] = "datetime64[ns]"

        metadata = bp.extract_metadata_from_binary(tmp_path)

        assert metadata["i4"]["time_info"][:2] == (
            _expected_wall_clock(_START),
            _expected_wall_clock(_END),
        ), "same-category NC time must win over H5 time"
        assert {path.name for path, _ in metadata["i4"]["data_paths"]} == {
            nc_path.name,
            h5_path.name,
        }, "both same-category sources must remain discoverable"

    def test_sorted_binary_paths_rank_nc_first(self, tmp_path):
        """The downstream sort keeps processed NC ahead of processed H5."""
        paths = {
            (tmp_path / "same.proc_noAvg.h5", Path("/i04")): {"devices": ["i4"]},
            (tmp_path / "same.proc_noAvg.nc", Path("/i04")): {"devices": ["i4"]},
        }

        ordered = [parent.suffix for (parent, _), _ in sort_data_paths(paths, {"i4"})]

        assert ordered == [".nc", ".h5"], "binary sort must rank NC before H5"
