"""Test ensure_dim_scales is truly idempotent (no file growth on re-call)."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from tcm._xr.storage import ensure_dim_scales


class TestEnsureDimScalesIdempotent:
    def test_no_growth_on_repeated_calls(self, tmp_path):
        """Calling ensure_dim_scales twice must not increase file size."""
        p = tmp_path / "test.nc"
        ds = xr.Dataset(
            {"u": ("time", np.arange(10, dtype=float))},
            coords={"time": pd.date_range("2024-01-01", periods=10, freq="s")},
        )
        ds.to_netcdf(p, engine="h5netcdf")
        ensure_dim_scales(p)  # first call — attach scales

        size_after_first = p.stat().st_size
        ensure_dim_scales(p)  # second call — must be no-op
        size_after_second = p.stat().st_size

        assert size_after_second == size_after_first, (
            f"File grew on second ensure_dim_scales call: "
            f"{size_after_first} -> {size_after_second} (+{size_after_second - size_after_first})"
        )

    def test_repair_preserves_data(self, tmp_path):
        """ensure_dim_scales on an already-valid file preserves data integrity (moved from test_storage.py)."""
        from tcm._xr.storage import store_processed

        p = tmp_path / "proc.nc"
        ds1 = xr.Dataset(
            {"u": ("time", np.arange(10, dtype=float))},
            coords={"time": pd.date_range("2024-01-01", periods=10, freq="s")},
        )
        store_processed(ds1, p, group="g", mode="a")
        ds2 = xr.Dataset(
            {"u": ("time", np.arange(20, dtype=float))},
            coords={"time": pd.date_range("2024-01-01 00:00:10", periods=20, freq="s")},
        )
        store_processed(ds2, p, group="g", mode="a")

        ensure_dim_scales(p)  # repair on already-valid file — must not corrupt anything

        with xr.open_dataset(p, group="g") as loaded:
            assert loaded.sizes["time"] == 30
            assert set(loaded.data_vars) == {"u"}

    def test_no_growth_on_real_file(self):
        """Verify on the actual run1 proc_Avg.nc (if available)."""
        src = Path(r"B:\Cruises\BalticSea\260711_Pionerskiy@i\run1\260711.proc_Avg.nc")
        if not src.exists():
            pytest.skip("Real data not available")
        tmp = Path(r"C:\Users\User\AppData\Local\Temp\kilo") / "test_real.nc"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, tmp)

        size_before = tmp.stat().st_size
        ensure_dim_scales(tmp)
        size_after = tmp.stat().st_size

        assert size_after == size_before, (
            f"ensure_dim_scales grew real file: {size_before} -> {size_after} (+{size_after - size_before})"
        )
