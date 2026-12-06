"""Reader tests for ``csv_io`` using a minimal instrument spec."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from csv_io.formats import ColumnFormats
from csv_io.read import extract_csv_io, read_csv_io

_VALUE_COLUMNS = [f"A{i:02d}" for i in range(7)]
_COLUMNS_KEY = "yyyy(text),mm(text),dd(text),HH(text),MM(text),SS(text)," + ",".join(_VALUE_COLUMNS)
COLUMNS = ColumnFormats(
    {
        _COLUMNS_KEY: {
            "regex": rb"\d{4}(,\d{1,2}){5}" + rb"(,\-?\d+(\.\d+)?)" * len(_VALUE_COLUMNS),
            "dtype": "|S4 " + " ".join(["|S2"] * 5 + ["f8"] * len(_VALUE_COLUMNS)),
        }
    },
    default_skiprows=1,
)


class _Instrument:
    column_formats = COLUMNS

    @staticmethod
    def format_parts_select(text_type: str) -> list[str]:
        return [_COLUMNS_KEY]

    @staticmethod
    def loaded_row(df: pd.DataFrame, cfg_in):
        parts = df.iloc[:, :6].astype(str).agg("-".join, axis=1)
        return df.assign(Time=pd.to_datetime(parts, errors="coerce", format="%Y-%m-%d-%H-%M-%S"))


def _write(path: Path, n: int = 3) -> Path:
    path.write_text(
        _COLUMNS_KEY.replace("(text)", "")
        + "\n"
        + "\n".join(f"2024,1,1,0,0,{i:02d}," + ",".join(["1"] * len(_VALUE_COLUMNS)) for i in range(n))
        + "\n",
        encoding="utf-8",
    )
    return path


def test_extract_csv_io_keeps_first_and_last_rows(tmp_path: Path):
    path = _write(tmp_path / "edges.csv", 5)
    df = extract_csv_io(path, skiprows=1, header=None, names=_COLUMNS_KEY.split(","))
    assert len(df) == 2, f"edge reader must return first+last rows: {df!r}"
    assert df.iloc[0, 0] == 2024, f"first row mismatch: {df.iloc[0, 0]!r}"
    assert df.iloc[-1, 5] == 4, f"last row seconds mismatch: {df.iloc[-1, 5]!r}"


def test_read_csv_io_loads_loose_edges_with_instrument(tmp_path: Path):
    path = _write(tmp_path / "sample.csv")
    df = read_csv_io(path, cfg_in={"text_type": "i"}, instrument=_Instrument)
    assert df is not None and "Time" in df.columns, f"expected a Time column: {df!r}"
    assert list(df["Time"]) == [
        pd.Timestamp("2024-01-01 00:00:00"),
        pd.Timestamp("2024-01-01 00:00:02"),
    ], f"instrument Time normalization mismatch: {list(df['Time'])!r}"
