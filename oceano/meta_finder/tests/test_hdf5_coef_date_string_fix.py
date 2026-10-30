"""Regression tests for coefficient dates stored as HDF5 strings."""

from __future__ import annotations

import pytest

from meta_finder.binary_processor import extract_coef_date_from_binary


@pytest.mark.parametrize(
    "values, expected, comment",
    [
        pytest.param(["2023-09-06 12:00:00"], "2023-09-06 12:00:00", "single date", id="single"),
        pytest.param(
            ["2023-09-05 10:00:00", "2023-09-07 14:30:00", "2023-09-06 12:00:00"],
            "2023-09-07 14:30:00",
            "latest of multiple dates",
            id="multiple",
        ),
        pytest.param(
            ["2023-09-05 10:0:00", "nan", "2023-09-07 14:30:00"],
            "2023-09-07 14:30:00",
            "invalid and missing strings ignored",
            id="with-invalid",
        ),
    ],
)
def test_string_coef_dates(tmp_path, binary_files, values, expected, comment):
    """String date datasets resolve to the latest parseable date."""
    path = tmp_path / "test.raw.h5"
    binary_files.write_coef_date(path, "incl03", dataset=values)

    assert extract_coef_date_from_binary(path, "incl03") == expected, (
        f"coef date should be {expected!r} as per: {comment}"
    )
