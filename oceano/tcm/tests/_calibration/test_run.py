"""run_calibration entry point — tables validation, channel extraction, full run (tcm/calibration/run.py).

The math layers (fit/reject/coverage) are covered by test_calibrate.py et al.;
these tests cover the entry-point wiring: Hydra compose via primary config
``run.yaml``, shared ``load_raw`` dispatch, missing-channel skip, coef
write-back with the ``ds.close()``-before-h5py guard.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from tcm import cli
from tcm._constants import H5_AVAILABLE, nc_engine
from tcm.calibration.run import _extract_channel, run_calibration

needs_h5 = pytest.mark.skipif(not H5_AVAILABLE, reason="h5py/netCDF4 unavailable")
needs_mpl = pytest.mark.skipif(
    __import__("importlib").util.find_spec("matplotlib") is None, reason="matplotlib unavailable"
)


def _ellipsoid_ds(n: int = 3000, seed: int = 7) -> xr.Dataset:
    """Synthetic M (gain/bias ellipsoid) + A (unit sphere) dataset."""
    rng = np.random.default_rng(seed)
    sph = rng.normal(size=(3, n))
    sph /= np.linalg.norm(sph, axis=0, keepdims=True)
    gain = np.diag([1.2, 0.9, 1.0])
    bias = np.array([2.0, -1.5, 0.5])
    m = np.linalg.inv(gain) @ sph + bias[:, None] + rng.normal(scale=0.01, size=(3, n))
    a = sph + rng.normal(scale=0.005, size=(3, n))
    return xr.Dataset(
        {
            "Mx": ("time", m[0]),
            "My": ("time", m[1]),
            "Mz": ("time", m[2]),
            "Ax": ("time", a[0]),
            "Ay": ("time", a[1]),
            "Az": ("time", a[2]),
        },
        coords={"time": pd.date_range("2024-01-01", periods=n, freq="100ms")},
    )


def _raw_nc(tmp_path: Path, ds: xr.Dataset, name: str = "cal.raw.nc") -> Path:
    raw = tmp_path / "d" / "_raw"
    raw.mkdir(parents=True, exist_ok=True)
    nc = raw / name
    ds.to_netcdf(nc, group="incl01", engine=nc_engine)
    ds.close()
    return nc


def _call(nc: Path, monkeypatch, **kw):
    """call_in_raw_dir(run_calibration) with GUI-worker-style isolation."""
    monkeypatch.chdir(nc.parent.parent.parent)
    monkeypatch.setattr(sys, "argv", ["prog"])
    return cli.call_in_raw_dir(run_calibration, config_name="run", exit_on_error=False, **kw)


class TestExtractChannel:
    def test_stacks_xyz(self):
        """Present columns stack to (3, N) in xyz order."""
        ds = _ellipsoid_ds(n=10)
        m = _extract_channel(ds, "M")
        assert m.shape == (3, 10)
        np.testing.assert_array_equal(m[0], ds["Mx"].values)
        np.testing.assert_array_equal(m[2], ds["Mz"].values)

    def test_missing_columns_returns_none(self):
        """Any missing axis → None (caller skips the channel)."""
        ds = _ellipsoid_ds(n=10).drop_vars(["My", "Ay"])
        assert _extract_channel(ds, "M") is None
        assert _extract_channel(ds, "A") is None


class TestTablesValidation:
    def test_empty_tables_raises(self, tmp_path, monkeypatch):
        """tables=[] fails fast before any loading."""
        nc = _raw_nc(tmp_path, _ellipsoid_ds(n=50))
        with pytest.raises(ValueError, match="tables must list at least one table name"):
            _call(
                nc,
                monkeypatch,
                raw={"path": str(nc), "tables": [], "save": {"db_paths": []}},
            )

    def test_unknown_table_raises(self, tmp_path, monkeypatch):
        """Table group absent from the file → load error surfaces (no silent skip)."""
        nc = _raw_nc(tmp_path, _ellipsoid_ds(n=50))
        with pytest.raises(OSError, match="group not found"):
            _call(
                nc,
                monkeypatch,
                raw={"path": str(nc), "tables": ["nope"], "save": {"db_paths": []}},
            )


class TestMissingChannel:
    def test_m_only_file_skips_a(self, tmp_path, monkeypatch):
        """File without Ax..Az → channel A skipped, M still calibrated."""
        nc = _raw_nc(tmp_path, _ellipsoid_ds(n=200).drop_vars(["Ax", "Ay", "Az"]))
        out = _call(
            nc,
            monkeypatch,
            raw={"path": str(nc), "tables": ["incl01"], "save": {"db_paths": []}},
            extensions={"calibration": {"channels": ["M", "A"]}},
        )
        assert "M" in out["incl01"] and "A" not in out["incl01"]


@needs_h5
@needs_mpl
class TestFullRun:
    def test_coefs_recovered_and_persisted(self, tmp_path, monkeypatch):
        """Synthetic ellipsoid → gain/bias recovery + /tbl/coef write-back."""
        nc = _raw_nc(tmp_path, _ellipsoid_ds())
        db = tmp_path / "calib.nc"
        out = _call(
            nc,
            monkeypatch,
            raw={"path": str(nc), "tables": ["incl01"], "save": {"db_paths": [str(db)]}},
            extensions={"calibration": {"channels": ["M", "A"]}},
        )
        assert set(out["incl01"]) == {"M", "A"}
        np.testing.assert_allclose(out["incl01"]["M"]["A"], np.diag([1.2, 0.9, 1.0]), atol=0.05)
        np.testing.assert_allclose(np.asarray(out["incl01"]["M"]["b"]).ravel(), [2.0, -1.5, 0.5], atol=0.05)
        import h5py

        with h5py.File(db, "r") as f:
            assert "coef" in f["incl01"], f"coef group missing: {list(f['incl01'])}"

    def test_source_handle_released(self, tmp_path, monkeypatch):
        """Post-run the source NC append-opens (ds.close() before h5py write)."""
        nc = _raw_nc(tmp_path, _ellipsoid_ds())
        _call(
            nc,
            monkeypatch,
            raw={"path": str(nc), "tables": ["incl01"], "save": {"db_paths": [str(tmp_path / "calib.nc")]}},
            extensions={"calibration": {"channels": ["M"]}},
        )
        import h5py

        with h5py.File(nc, "a"):
            pass  # Windows mandatory locking would raise on a lingering handle
