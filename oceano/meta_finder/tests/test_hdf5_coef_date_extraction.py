"""Regression tests for coefficient-date and raw-index extraction."""

from __future__ import annotations

import numpy as np
import pytest

from meta_finder.binary_processor import (
    extract_coef_date_from_binary,
    extract_coef_dates_from_raw_binary_files,
    extract_time_range_from_binary_index,
)


def test_extract_coef_date_skips_nan_dataset_value(tmp_path, binary_files):
    """The latest finite coef date is selected from a dataset."""
    path = tmp_path / "test.raw.h5"
    binary_files.write_coef_date(path, "i07", dataset=[np.nan, 1575235040000000])

    assert extract_coef_date_from_binary(path, "i07") == "2019-12-01 21:17:20", (
        "the finite microsecond timestamp must be converted to UTC wall clock"
    )


@pytest.mark.parametrize(
    "values, expected, comment",
    [
        pytest.param(
            [np.nan, 1575235040000000],
            "2019-12-01 21:17:20",
            "NaN mixed with one valid timestamp",
            id="with-nan",
        ),
        pytest.param(
            [15752350400000, 1579650490000000],
            "2020-01-21 23:48:10",
            "latest valid timestamp",
            id="max-timestamp",
        ),
        pytest.param([np.nan, np.nan], None, "all values NaN", id="all-nan"),
        pytest.param(
            ["2020-01-01", "2020-02-01"],
            "2020-02-01 00:00:00",
            "latest ISO string date",
            id="string-dates",
        ),
    ],
)
def test_extract_coef_date_dataset_scenarios(tmp_path, binary_files, values, expected, comment):
    """Coef dataset values normalize to the latest parseable date."""
    path = tmp_path / "test.raw.h5"
    binary_files.write_coef_date(path, "i07", dataset=values)

    assert extract_coef_date_from_binary(path, "i07") == expected, (
        f"coef date should be {expected!r} as per: {comment}"
    )


def test_extract_coef_dates_from_raw_binary_files(tmp_path, binary_files):
    """Raw-file scanning maps normalized devices to their coef dates."""
    raw_dir = tmp_path / "_raw"
    raw_dir.mkdir()
    path = raw_dir / "test.raw.h5"
    binary_files.write_coef_date(path, "i07", dataset=[np.nan, 1575235040000000])

    result = extract_coef_dates_from_raw_binary_files([path], ["i7"])

    assert result == {"i7": "2019-12-01 21:17:20"}, (
        f"raw coef scanning must normalize i07 to i7, got {result}"
    )


def test_extract_time_range_from_binary_index(tmp_path, binary_files):
    """The raw index uses the highest-priority source's first/last edges."""
    path = tmp_path / "test.proc_noAvg.h5"
    binary_files.write_h5_table(
        path,
        "/i07/table",
        {
            "index": [
                binary_files.ns_since_epoch(binary_files.DEFAULT_START),
                binary_files.ns_since_epoch(binary_files.DEFAULT_END),
            ],
            "Vabs": [1.0, 2.0],
        },
        attrs={"index_kind": "datetime64[ns]"},
    )

    result = extract_time_range_from_binary_index({"proc_noAvg": [path], "proc": [], "raw": []}, ["i7"])

    assert result == {"i7": ("2024-06-13 12:00:00", "2024-06-13 12:30:00")}, (
        f"proc_noAvg edges must normalize i07 to i7, got {result}"
    )
