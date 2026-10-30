"""Integration test for raw binary column extraction through ``collect``."""

from __future__ import annotations

import numpy as np

from meta_finder import config
from meta_finder.collect import get_absent_meta


def test_collect_with_raw_binary_columns(tmp_path, binary_files, monkeypatch):
    """Raw coef and date-range columns flow into device metadata."""
    monkeypatch.setattr(config, "raw_hdf5_cols", {"coef_date", "raw_date_range"})
    raw_dir = tmp_path / "_raw"
    raw_dir.mkdir()
    path = raw_dir / "test.raw.h5"
    binary_files.write_h5_table(
        path,
        "/incl07/table",
        {
            "index": [
                binary_files.ns_since_epoch(binary_files.DEFAULT_START),
                binary_files.ns_since_epoch(binary_files.DEFAULT_END),
            ],
            "Vabs": [1.0, 2.0],
        },
        attrs={"index_kind": "datetime64[ns]"},
    )
    binary_files.write_coef_date(path, "incl07", dataset=[np.nan, 1575235040000000])

    result = get_absent_meta({"i7": {}}, tmp_path, extract_hdf5_coef_dates=True)

    metadata = result["i7"]
    assert metadata["coef_date"] == "2019-12-01 21:17:20", (
        "raw coef_date must be added for configured raw columns"
    )
    assert metadata["time_raw_st"] == "2024-06-13 12:00:00", (
        "raw_date_range must expose the first index value"
    )
    assert metadata["time_raw_en"] == "2024-06-13 12:30:00", "raw_date_range must expose the last index value"
