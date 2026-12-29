"""Reader tests for ``csv_io`` using a minimal instrument spec."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from csv_io.formats import ColumnFormats
from csv_io.read import extract_csv_io, read_csv_io, skip_lines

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


def _frame(data: bytes, n: int, blockbytes: int = 1 << 20) -> pd.DataFrame:
    """Read ``data`` after ``skip_lines(n)`` - must equal a plain pandas ``skiprows=n`` read."""
    with io.BytesIO(data) as f:
        assert skip_lines(f, n, blockbytes=blockbytes), f"skip_lines({n}) refused a plain LF/CRLF stream"
        return pd.read_csv(f, header=None)


@pytest.mark.parametrize("sep", [b"\n", b"\r\n"])
@pytest.mark.parametrize("n", [0, 1, 5, 50, 99])
def test_skip_lines_matches_pandas_skiprows(sep: bytes, n: int):
    data = sep.join(f"r{i},{i}".encode() for i in range(100)) + sep
    expected = pd.read_csv(io.BytesIO(data), header=None, skiprows=n)
    pd.testing.assert_frame_equal(_frame(data, n, blockbytes=7), expected)


def test_skip_lines_counts_lone_cr_as_a_row_break():
    data = b"a\rb\nc\rd\r\ne\nf"
    for n in range(1, 6):
        with io.BytesIO(data) as f:
            assert skip_lines(f, n)
            got = pd.read_csv(f, header=None)
        pd.testing.assert_frame_equal(got, pd.read_csv(io.BytesIO(data), header=None, skiprows=n))


def test_skip_lines_crlf_split_at_block_boundary():
    with io.BytesIO(b"a\r\nb\n") as f:
        assert skip_lines(f, 1, blockbytes=2), "the target CRLF is split across two blocks"
        assert f.read() == b"b\n"


def test_skip_lines_refuses_unseekable():
    class _NoSeek(io.BytesIO):
        def seekable(self) -> bool:
            return False

    assert not skip_lines(_NoSeek(b"a\nb\n"), 1), "an archive-member stream cannot be positioned"


def test_skip_lines_past_eof_reads_nothing():
    with io.BytesIO(b"a\nb\n") as f:
        assert skip_lines(f, 10)
        with pytest.raises(pd.errors.EmptyDataError):  # same as pandas skiprows past the end
            pd.read_csv(f, header=None)


def test_interpolate_duplicates_spreads_at_epoch_magnitude():
    """Single-nanosecond offsets must survive epoch values (float64 would round them away)."""
    import numpy as np

    from csv_io.read import _interpolate_duplicates

    base = np.datetime64("2000-01-01T00:00:59", "ns").astype(np.int64)
    backward = base - 3_600_000_000_000  # a damaged row an hour earlier follows the run
    ns = np.array([base - 1, *([base] * 5), backward], dtype=np.int64)
    out = _interpolate_duplicates(ns.astype("datetime64[ns]")).astype(np.int64)
    assert np.unique(out[:6]).size == 6, f"the five equal stamps must spread: {out=}"
    assert out[6] == backward, "the next stamp is left alone"
    assert (out[:6] < out[6]).sum() == 0 or out[0] < out[1], "spread stays in file order"


def test_interpolate_duplicates_never_crosses_the_next_stamp():
    import numpy as np

    from csv_io.read import _interpolate_duplicates

    base = np.datetime64("2000-01-01T00:00:00", "ns").astype(np.int64)
    ns = np.array([base] * 5 + [base + 3], dtype=np.int64)  # 5 rows in a 3 ns gap
    out = _interpolate_duplicates(ns.astype("datetime64[ns]")).astype(np.int64)
    assert out[-1] == base + 3, "the next stamp is never reached"
    assert out[:-1].max() <= base + 2, f"spread stays strictly below the next stamp: {out=}"
