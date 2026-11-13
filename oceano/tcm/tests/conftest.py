"""Shared fixtures for tcm tests — coefficients, configs, and DataFrames."""

from __future__ import annotations

from datetime import timedelta
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

# Optional suites are ignored in lightweight (noh5) environments: their modules
# import h5py/scipy at collection time, but the distribution itself never needs
# either (HDF5 falls back to yaml_export/; calibration is a separate feature).
collect_ignore_glob: list[str] = []
_have_h5 = find_spec("h5py") is not None
_have_nc = _have_h5 and find_spec("h5netcdf") is not None
_have_scipy = find_spec("scipy") is not None

if not _have_h5:
    collect_ignore_glob += [
        "_xr/test_binary_config_time.py",
        "_xr/test_e2e_real_data.py",
        "_xr/test_overwrite_db.py",
        "_xr/test_pipeline_output.py",
        "_xr/test_storage_nc.py",
    ]
if not _have_nc:
    collect_ignore_glob += [
        "_xr/test_combine_probes.py",
        "_xr/test_combine_probes_outcome_logging.py",
        "_xr/test_ensure_dim_scales_idempotent.py",
        "_xr/test_roundtrip.py",
    ]
if not _have_scipy:
    collect_ignore_glob.append("_calibration")

# Directory ↔ suite marker — the single source of truth (per-file pytestmark for
# suite membership is forbidden; feature markers like comparison/clipboard stay per-test)
_SUITE_MARKERS = {"_xr": "xr", "_tcm_gui": "gui", "_calibration": "calibration"}


def pytest_collection_modifyitems(items):
    """Apply each test's suite marker from its directory under ``tests/``."""
    for item in items:
        item.add_marker(
            getattr(
                pytest.mark, _SUITE_MARKERS.get(item.path.relative_to(Path(__file__).parent).parts[0], "core")
            )
        )


# ---------------------------------------------------------------------------
# Coefficient fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def coefs_basic() -> Dict[str, Any]:
    """Minimal coefficient dict returned by incl_calc.coef_prepare."""
    return {
        "date": pd.Timestamp("2024-06-01"),
        "kx": 1.0,
        "ky": 1.0,
        "kz": 1.0,
    }


@pytest.fixture
def coef_zeroing_matrix_basic():
    """Minimal zeroing matrix (identity-like)."""
    return [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


# ---------------------------------------------------------------------------
# Calibration coefficients (used by _xr and _calibration)
# ---------------------------------------------------------------------------


@pytest.fixture
def identity_coefs() -> Dict[str, Any]:
    """Identity calibration (no rotation, no offset)."""
    return {
        "Ag": np.eye(3),
        "Cg": np.zeros((3, 1)),
        "Ah": np.eye(3),
        "Ch": np.zeros((3, 1)),
        "kVabs": np.array([1.0, 0.0, 0.5]),
        "azimuth_shift_deg": 0.0,
    }


@pytest.fixture
def simple_coefs() -> Dict[str, Any]:
    """Non-trivial but simple calibration for testing arithmetic."""
    return {
        "Ag": np.diag([1.1, 1.1, 1.0]),
        "Cg": np.array([[0.01], [0.02], [0.0]]),
        "Ah": np.eye(3),
        "Ch": np.zeros((3, 1)),
        "kVabs": np.array([1.0, 0.0, 0.5]),
        "azimuth_shift_deg": 0.0,
    }


# ---------------------------------------------------------------------------
# Config fragments
# ---------------------------------------------------------------------------


@pytest.fixture
def cfg_in_minimal() -> Dict[str, Any]:
    """Minimal ``cfg["in"]`` fragment required by :func:`cur_cfg`."""
    return {
        "path": None,
        "tables": ["incl*"],
        "coefs": {
            "path": None,
            "calc_version": "trigonometric(incl)",
            "kVabs_switch_to_linear": 5.0,
        },
        "dt_min_binning_proc": pd.Timedelta("2s"),
    }


@pytest.fixture
def cfg_out_minimal() -> Dict[str, Any]:
    """Minimal ``cfg["out"]`` fragment."""
    return {
        "dt_bins": [timedelta(0), timedelta(seconds=60)],
        "table": "",
        "db_path": None,
        "split_period": None,
    }


@pytest.fixture
def cfg_filter_minimal() -> Dict[str, Any]:
    """Minimal ``cfg["filter"]`` fragment."""
    return {"min": {"M": 0}, "max": {"M": 100}}


@pytest.fixture
def cfg_full(cfg_in_minimal, cfg_out_minimal, cfg_filter_minimal) -> Dict[str, Any]:
    """Top-level config dict combining in/out/filter."""
    return {
        "in": cfg_in_minimal,
        "out": cfg_out_minimal,
        "filter": cfg_filter_minimal,
        "program": {"return_after_saving_to_raw_db": False, "dask_scheduler": None},
    }


# ---------------------------------------------------------------------------
# DataFrame fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def df_simple() -> pd.DataFrame:
    """Small DataFrame with datetime index for testing."""
    return pd.DataFrame(
        {"v": [1.0, 2.0, 3.0], "u": [4.0, 5.0, 6.0]},
        index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
    )


@pytest.fixture
def df_two_probes() -> Dict[str, pd.DataFrame]:
    """Two DataFrames simulating different probes, keyed by pcid."""
    idx = pd.to_datetime(["2024-01-01", "2024-01-02"])
    return {
        "i_01": pd.DataFrame({"v": [1.0, 2.0], "u": [3.0, 4.0]}, index=idx),
        "i_02": pd.DataFrame({"v": [10.0, 20.0], "u": [30.0, 40.0]}, index=idx),
    }
