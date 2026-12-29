"""Raw NC fast-path — _load_raw_nc_if_covered + _source_file_in_nc_log (tcm/processing.py).

Skips text parsing when ``*.raw.nc`` already covers ``raw.time_ranges``;
provenance-checked via ``/{tbl}/logFiles`` when the source file is absent.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from tcm import config, policy
from tcm._constants import H5_AVAILABLE
from tcm._xr import coefs as xr_coefs
from tcm._xr import storage
from tcm.processing import _load_raw_nc_if_covered, _source_file_in_nc_log


pytestmark = pytest.mark.skipif(not H5_AVAILABLE, reason="h5py/netCDF4 unavailable")

_TBL = "incl01"
_T0 = "2024-01-01T00:00:10"
_T1 = "2024-01-01T00:01:20"


def _raw_nc(tmp_path: Path, stem: str = "@i_01") -> tuple[Path, Path]:
    """Write *.raw.nc with 100 data rows + coefs + log entry for *stem*."""
    raw = tmp_path / "dev" / "_raw"
    raw.mkdir(parents=True)
    src = raw / f"{stem}.txt"
    src.write_text("x", encoding="utf-8")
    time = pd.date_range("2024-01-01", periods=100, freq="s")
    rng = np.random.default_rng(42)
    ds = xr.Dataset(
        {c: ("time", rng.normal(0, 1, 100)) for c in ("Ax", "Ay", "Az", "Mx", "My", "Mz")},
        coords={"time": time},
    )
    nc = raw / "240730.raw.nc"
    storage.nc_incremental_update(
        ds,
        nc,
        _TBL,
        {"fileName": f"{src.parent.name}/{src.stem}"[-255:], "fileChangeTime": datetime.now()},
    )
    xr_coefs.save_coefs_to_nc(
        nc, _TBL, {"Ag": np.eye(3), "Cg": np.zeros(3), "date": "2024-01-01T00:00:00"}, pcid="i01"
    )
    ds.close()
    return nc, src


class TestFastPath:
    def test_covered_loads(self, tmp_path):
        """Covered range + existing source → (ds, coefs), no text parsing."""
        nc, src = _raw_nc(tmp_path)
        out = _load_raw_nc_if_covered(nc, _TBL, {"time_ranges": [_T0, _T1]}, source_path=src)
        assert out is not None
        ds, coefs = out
        assert ds.sizes["time"] == 71  # sliced to [T0, T1] on load
        assert str(ds["time"].values[0])[:19] == _T0 and str(ds["time"].values[-1])[:19] == _T1
        assert coefs is not None and "Ag" in coefs

    def test_uncovered_returns_none(self, tmp_path):
        """Requested range outside NC extent → None (fall back to text)."""
        nc, src = _raw_nc(tmp_path)
        assert (
            _load_raw_nc_if_covered(
                nc,
                _TBL,
                {"time_ranges": ["2024-01-01T02:00:00", "2024-01-01T03:00:00"]},
                source_path=src,
            )
            is None
        )

    def test_missing_source_with_log_match_loads(self, tmp_path):
        """Absent text file + matching log entry → loads from NC."""
        nc, src = _raw_nc(tmp_path)
        src.unlink()
        out = _load_raw_nc_if_covered(nc, _TBL, {"time_ranges": [_T0, _T1]}, source_path=src)
        assert out is not None and out[0].sizes["time"] == 71

    def test_missing_source_log_mismatch_skips(self, tmp_path):
        """Absent text file + foreign log → None (different provenance)."""
        nc, _ = _raw_nc(tmp_path)
        other = tmp_path / "dev" / "_raw" / "other.txt"
        assert (
            _load_raw_nc_if_covered(nc, _TBL, {"time_ranges": [_T0, _T1]}, source_path=other)
            is None
        )

    def test_missing_nc_returns_none(self, tmp_path):
        assert (
            _load_raw_nc_if_covered(tmp_path / "ghost.nc", _TBL, {"time_ranges": [_T0, _T1]})
            is None
        )

    def test_policy_off_returns_none(self, tmp_path):
        """Binary I/O disabled → fast-path never taken."""
        from tcm.policy import IOPolicy

        nc, src = _raw_nc(tmp_path)
        token = policy._io.set(IOPolicy(config.UseH5.OFF, True))
        try:
            assert (
                _load_raw_nc_if_covered(nc, _TBL, {"time_ranges": [_T0, _T1]}, source_path=src)
                is None
            )
        finally:
            policy._io.reset(token)


class TestSourceFileInNcLog:
    def test_match(self, tmp_path):
        nc, src = _raw_nc(tmp_path)
        assert _source_file_in_nc_log(nc, _TBL, src) is True

    def test_mismatch(self, tmp_path):
        nc, _ = _raw_nc(tmp_path)
        assert _source_file_in_nc_log(nc, _TBL, tmp_path / "dev" / "_raw" / "other.txt") is False


class TestExportTsvFromNc:
    """_export_tsv_from_nc re-exports TSV from NC groups (trim fast-path)."""

    @staticmethod
    def _avg_nc(tmp_path: Path) -> tuple[Path, Path]:
        time = pd.date_range("2024-01-01", periods=120, freq="s")
        rng = np.random.default_rng(3)
        ds = xr.Dataset(
            {
                "v": ("time", rng.normal(0.1, 0.01, 120)),
                "u": ("time", rng.normal(0.0, 0.01, 120)),
                "inclination": ("time", np.full(120, 5.0)),
            },
            coords={"time": time},
        )
        avg = tmp_path / "proc_Avg.nc"
        storage.store_processed(ds, avg, group="i01bin60s", mode="a")
        ds.close()
        text = tmp_path / "text"
        text.mkdir()
        return avg, text

    def _cfg(self, avg: Path, text: Path | None, time_ranges=None):
        from datetime import timedelta

        cfg = {
            "processing": {"binning": {"dt_bins": [timedelta(seconds=60)]}},
            "write": {
                "nc": {"avg_db_path": str(avg)},
                "tsv": {"text_path": str(text) if text else ""},
            },
        }
        if time_ranges is not None:
            cfg["raw"] = {"time_ranges": time_ranges}
        return cfg

    def test_reexports_bin_tsv(self, tmp_path):
        from tcm.processing import _export_tsv_from_nc

        avg, text = self._avg_nc(tmp_path)
        _export_tsv_from_nc(self._cfg(avg, text), "i01")
        tsv = list(text.glob("*.tsv"))
        assert len(tsv) == 1 and "bin60s@i01" in tsv[0].name

    def test_no_text_path_noop(self, tmp_path):
        from tcm.processing import _export_tsv_from_nc

        avg, text = self._avg_nc(tmp_path)
        _export_tsv_from_nc(self._cfg(avg, None), "i01")  # must not crash
        assert list(text.glob("*.tsv")) == []

    def test_missing_group_skipped(self, tmp_path):
        from tcm.processing import _export_tsv_from_nc

        avg, text = self._avg_nc(tmp_path)
        _export_tsv_from_nc(self._cfg(avg, text), "i02")  # no i02bin60s group
        assert list(text.glob("*.tsv")) == []

    def test_group_outside_time_ranges_is_not_exported(self, tmp_path):
        """An old NC group cannot leak a stale TSV name into the current run."""
        from tcm.processing import _export_tsv_from_nc

        avg, text = self._avg_nc(tmp_path)
        _export_tsv_from_nc(
            self._cfg(avg, text, ["2023-08-11T16:22:33", "2023-08-11T17:00:00"]),
            "i01",
        )

        assert list(text.glob("*.tsv")) == [], "out-of-range NC data must not produce a TSV"

    def test_name_uses_first_sample_after_time_range_filter(self, tmp_path):
        """Range filtering runs before naming, so the label is the filtered first sample."""
        from tcm.processing import _export_tsv_from_nc

        avg, text = self._avg_nc(tmp_path)
        _export_tsv_from_nc(
            self._cfg(avg, text, ["2024-01-01T00:01:30", "2024-01-01T00:01:59"]),
            "i01",
        )

        assert [p.name for p in text.glob("*.tsv")] == ["240101_0001bin60s@i01.tsv"], (
            "TSV name must come from the filtered first sample, not the old group head"
        )
