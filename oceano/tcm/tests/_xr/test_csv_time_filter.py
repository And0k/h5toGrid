"""``raw.time_ranges`` handling across CSV chunks.

Two levels are covered:

- :func:`csv_load.csv_process` still refuses a chunk whose every row is outside
  the window (so a caller cannot silently mistake a misconfigured range for
  empty data);
- :func:`csv_load.csv_read_gen` / :func:`csv_load.load_from_csv_gen` treat such
  a chunk as *empty* and skip it — only a file where **no** chunk yields
  in-range data re-raises the refusal.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from csv_io import read as csv_read

from tcm import csv_load

# Data times — fixed fixture timeline, e.g. real device data (see dev log dump).
DATA = pd.date_range("2000-01-01 00:14:12", periods=3, freq="s")


def _df() -> pd.DataFrame:
    return pd.DataFrame({"Time": DATA})


def _cfg(tr: list[str] | None) -> dict:
    return {
        "fun_proc_loaded": lambda df, cfg: df.Time,
        "fs": None,
        "time_ranges": tr,
        "dtype_out": np.dtype({"names": ["Time"], "formats": ["datetime64[ns]"]}),
    }


@pytest.fixture()
def _time_corr_stub(mocker):
    """Fake :func:`csv_io.time_corr.time_corr` — parse ok, mask fed by the test.

    Hmm — the real ``time_corr`` parses the Time column itself; the fixture
    keeps the semantics (``(t_out, b_ok)``) stubbed at file level: the subject
    under test is *csv_process*'s verdict on the mask, not the mask math
    (covered by ``test_utils_time_corr.py``).
    """

    def _stub(mask: np.ndarray | None = None, nat=False):
        # time_corr returns ndarray tuples (not pd.Series) — match production types
        t = np.full(mask.size, np.datetime64("NaT", "ns")) if nat else DATA.values.astype("datetime64[ns]")
        return mocker.patch(
            "csv_io.time_corr.time_corr",
            return_value=(t, mask),
        )

    return _stub


class TestAllOutsideTimeRanges:
    def test_all_outside_refuses(self, _time_corr_stub):
        """100% outside a non-empty mask → ValueError naming time_ranges."""
        _time_corr_stub(mask=np.zeros(3, bool))
        with pytest.raises(ValueError, match="No time selected.*input.time_ranges"):
            csv_load.csv_process(_df(), _cfg(["2200-01-01", None]))

    def test_partial_outside_passes(self, _time_corr_stub):
        """Some rows inside → no error, filtered rows dropped."""
        _time_corr_stub(mask=np.array([True, False, True]))
        df_filt, _ = csv_load.csv_process(_df(), _cfg(["2200-01-01", None]))
        assert len(df_filt) == 2

    def test_all_nat_no_refusal(self, _time_corr_stub):
        """Parse-failure case (all NaT) keeps the downstream 'no data' path — not the time_ranges verdict."""
        _time_corr_stub(mask=np.zeros(3, bool), nat=True)
        df_filt, _ = csv_load.csv_process(_df(), _cfg(["2200-01-01", None]))
        assert len(df_filt) == 0

    def test_empty_ranges_never_refuse(self, mocker):
        """No time_ranges configured → mask all-True via real make_range_mask semantics (open window)."""
        mask = np.ones(3, bool)
        mocker.patch(
            "csv_io.time_corr.time_corr",
            return_value=(pd.Series(pd.to_datetime(DATA.values).tz_localize(None)), mask),
        )
        df_filt, _ = csv_load.csv_process(_df(), _cfg(None))
        assert len(df_filt) == 3

    @staticmethod
    def _capture_info(monkeypatch) -> list[str]:
        """Render ``csv_io.read.lf.info`` calls immediately (adapter reuses one Message)."""
        messages: list[str] = []
        monkeypatch.setattr(
            csv_read.lf, "info", lambda fmt, *args, **kwargs: messages.append(fmt.format(*args))
        )
        return messages

    def test_filtered_inside_range_not_reported_as_range(self, _time_corr_stub, monkeypatch):
        """Spike/backward filtering of in-range rows must not claim a time_ranges exclusion."""
        _time_corr_stub(mask=np.array([True, False, True]))
        messages = self._capture_info(monkeypatch)
        csv_load.csv_process(_df(), _cfg(["2000-01-01", None]))
        assert not [m for m in messages if "outside time range" in m]

    def test_outside_range_filter_reported(self, _time_corr_stub, monkeypatch):
        """A filtered row actually outside time_ranges is reported with its share."""
        _time_corr_stub(mask=np.array([True, False, True]))
        messages = self._capture_info(monkeypatch)
        csv_load.csv_process(_df(), _cfg(["2200-01-01", None]))
        assert any(m.startswith("outside time range 33.3%") for m in messages)


# --------------------------------------------------------------------------- #
# Chunk-level skipping
# --------------------------------------------------------------------------- #

_HEADER = "yyyy,mm,dd,HH,MM,SS,Ax,Ay,Az,Mx,My,Mz,Battery,Temp"


def _write_probe_csv(path: Path, start: str, n: int) -> Path:
    """Write a minimal inclinometer CSV with a detectable header."""
    times = pd.date_range(start, periods=n, freq="s")
    rows = [f"{t:%Y,%m,%d,%H,%M,%S},0,0,0,0,0,0,12.5,25.0" for t in times]
    path.write_text("\n".join([_HEADER, *rows]) + "\n", encoding="utf-8")
    return path


def _mask_per_chunk(*masks: bool) -> object:
    """Return a ``time_corr`` side effect yielding the given all-True/all-False masks in order."""
    calls = iter(masks)

    def _fake(date, cfg_in, process=None, **kwargs):
        n = len(date)
        mask = np.full(n, next(calls), bool)
        t = np.asarray(pd.to_datetime(date)).astype("datetime64[ns]")
        return t, mask

    return _fake


def _load_gen(path: Path | list[Path], *, blocksize: int = 2):
    paths = [path] if isinstance(path, Path) else list(path)
    return csv_load.load_from_csv_gen(
        {("i", 1): paths},
        {"path": paths[0], "blocksize": blocksize, "time_ranges": ["2200-01-01", None]},
    )


class TestEmptyChunkSkipping:
    def test_chunk_all_outside_is_skipped(self, tmp_path, mocker):
        """First chunk fully outside the window is skipped; later in-range chunk loads."""
        path = _write_probe_csv(tmp_path / "@i_01.txt", "2000-01-01 00:00:00", 4)
        mocker.patch("csv_io.time_corr.time_corr", side_effect=_mask_per_chunk(False, True))

        chunks = list(_load_gen(path))

        assert len(chunks) == 1
        df, _meta = chunks[0]
        assert len(df) == 2

    def test_whole_file_outside_raises(self, tmp_path, mocker):
        """No in-range chunk anywhere → the refusal survives for the whole file."""
        path = _write_probe_csv(tmp_path / "@i_01.txt", "2000-01-01 00:00:00", 4)
        mocker.patch("csv_io.time_corr.time_corr", side_effect=_mask_per_chunk(False, False))

        with pytest.raises(csv_read.NoTimeSelectedError, match="No time selected.*input.time_ranges"):
            list(_load_gen(path))

    def test_real_range_mask_skips_chunk(self, tmp_path):
        """End-to-end: real ``time_corr`` range mask skips the leading out-of-window chunk."""
        path = _write_probe_csv(tmp_path / "@i_01.txt", "2000-01-01 00:00:00", 30)
        cfg = {
            "path": path,
            "blocksize": 10,
            "time_ranges": ["2000-01-01 00:00:15", None],
            "time_correction": {"mode": "off"},
        }
        chunks = list(csv_load.load_from_csv_gen({("i", 1): [path]}, cfg))

        assert sum(len(df) for df, _meta in chunks) == 15  # rows 15..29

    def test_empty_file_does_not_fail_probe(self, tmp_path, mocker):
        """One file fully outside the window is skipped; another file of the same probe still loads."""
        empty = _write_probe_csv(tmp_path / "@i_01.txt", "2000-01-01 00:00:00", 4)
        data = _write_probe_csv(tmp_path / "@i_02.txt", "2000-01-01 00:00:00", 4)
        # 2 chunks per file (blocksize=2): file 1 both outside, file 2 both inside.
        mocker.patch("csv_io.time_corr.time_corr", side_effect=_mask_per_chunk(False, False, True, True))

        chunks = list(_load_gen([empty, data]))

        assert len(chunks) == 2
        assert sum(len(df) for df, _meta in chunks) == 4

    def test_read_stops_after_chunk_past_the_window(self, tmp_path, monkeypatch):
        """A chunk entirely after the last bound ends the read instead of scanning the file."""
        path = _write_probe_csv(tmp_path / "@i_01.txt", "2000-01-01 00:00:00", 30)
        cfg = {
            "path": path,
            "blocksize": 10,
            "time_ranges": [None, "2000-01-01 00:00:09"],
            "time_correction": {"mode": "off"},
        }
        real = csv_load.csv_process
        calls = []

        def counting(*args, **kwargs):
            calls.append(1)
            return real(*args, **kwargs)

        monkeypatch.setattr(csv_load, "csv_process", counting)
        chunks = list(csv_load.load_from_csv_gen({("i", 1): [path]}, cfg))
        assert sum(len(df) for df, _meta in chunks) == 10  # rows 0..9
        assert len(calls) == 2, f"chunk 1 is past the window ⇒ stop: {len(calls)} processed"

    def test_probe_chunks_share_grid_state(self, tmp_path, mocker):
        """All chunks/files of one probe receive the same grid-state object (frequency lock + origin)."""
        p1 = _write_probe_csv(tmp_path / "@i_01.txt", "2000-01-01 00:00:00", 5)
        p2 = _write_probe_csv(tmp_path / "@i_02.txt", "2000-01-02 00:00:00", 5)
        seen: list[dict | None] = []

        def fake(date, cfg_in, process=None, **kwargs):
            seen.append(cfg_in.get("_grid_state"))
            t = np.asarray(pd.to_datetime(date)).astype("datetime64[ns]")
            return t, np.ones(len(date), bool)

        mocker.patch("csv_io.time_corr.time_corr", side_effect=fake)
        list(
            csv_load.load_from_csv_gen(
                {("i", 1): [p1, p2]},
                {"path": p1, "blocksize": 2, "time_ranges": None},
            )
        )

        assert seen and seen[0] is not None
        assert all(s is seen[0] for s in seen), "grid state must persist across chunks and files"
        assert seen[0].get("align_chunks") is True
