"""Generic column detection and reader-configuration tests for ``csv_io``."""

from __future__ import annotations

from pathlib import Path

import pytest

from csv_io.formats import ColumnFormats, config_text_params, init_input_cols

_VALUE_COLUMNS = [f"A{i:02d}" for i in range(7)]
_HEADER = "yyyy(text),mm(text),dd(text),HH(text),MM(text),SS(text)," + ",".join(_VALUE_COLUMNS)
FORMATS = ColumnFormats(
    parts={
        _HEADER: {
            "regex": rb"\d{4}(,\d{1,2}){5}" + rb"(,\-?\d+(\.\d+)?)" * len(_VALUE_COLUMNS),
            "dtype": "|S4 " + " ".join(["|S2"] * 5 + ["f8"] * len(_VALUE_COLUMNS)),
        },
    },
    default_skiprows=1,
)


@pytest.mark.parametrize(
    "header,expected_cols,test_description",
    [
        (_HEADER, list(_HEADER.replace("(text)", "").split(",")), "typed header strips format suffixes"),
    ],
    ids=["full-header"],
)
def test_init_input_cols_builds_dtype_out(header, expected_cols, test_description):
    cfg = init_input_cols({"header": header})
    assert list(cfg["dtype_out"].names) == [c for c in expected_cols if c.startswith("A")], (
        f"{test_description}: {expected_cols=!r}, {list(cfg['dtype_out'].names)=!r}"
    )


def test_config_text_params_detects_header_and_skiprows(tmp_path: Path):
    path = tmp_path / "sample.csv"
    path.write_text(
        "Preamble\n"
        + _HEADER.replace("(text)", "")
        + "\n"
        + "\n".join([",".join(["2024", "1", "1", "0", "0", "0"] + ["1"] * len(_VALUE_COLUMNS))] * 2)
        + "\n",
        encoding="utf-8",
    )
    params = config_text_params("", path, FORMATS)
    assert params["skiprows"] == 2, f"preamble+header must be skipped: {params!r}"
    assert params["header"] == _HEADER, f"detected header mismatch: {params!r}"


def test_config_text_params_defaults_for_known_type(tmp_path: Path):
    path = tmp_path / "no_header.csv"
    path.write_text("1,2\n3,4\n", encoding="utf-8")
    params = config_text_params("i", path, FORMATS)
    assert params["skiprows"] == FORMATS.default_skiprows, (
        f"fallback must use instrument skiprows: {params!r}"
    )
