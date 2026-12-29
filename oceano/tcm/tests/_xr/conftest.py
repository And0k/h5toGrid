"""Shared fixtures for _xr tests — synthetic sensor data, calibration,
and pipeline integration infrastructure.
"""

from __future__ import annotations

from ast import literal_eval
from dataclasses import fields
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from omegaconf import DictConfig, OmegaConf

from tcm import _constants, config, policy
import tcm.cli as _cli
from tcm._xr import io as _xr_io
import tcm.processing as _processing


# Auto-configure use_h5 for all tests (mirrors policy._io.set(policy.IOPolicy.resolve(cfg)))
@pytest.fixture(autouse=True)
def _auto_use_h5_set():
    """Set use_h5 based on H5_AVAILABLE before each test.

    Restores the previous value after the test (ContextVar token), preventing
    state leakage into tests running after this suite (e.g. root tests' H5
    discovery must not inherit a forced ``use_h5=False``).
    """
    token = policy._io.set(policy.IOPolicy(config.UseH5.AUTO, _constants.H5_AVAILABLE))
    yield
    policy._io.reset(token)
    # NOTE: gc.collect() intentionally omitted — it dominated runtime (~3x
    # slower) and full suites stay green; HDF5 handles are released by their
    # owning context managers/fixture teardown.


# --------------------------------------------------------------------------- #
# Synthetic sensor data (10 samples, known geometry)
# --------------------------------------------------------------------------- #


def _make_sensor_data(n: int = 10, tilt_deg: float = 10.0, heading_deg: float = 45.0):
    """Build deterministic Ax,Ay,Az,Mx,My,Mz for a constant-tilt constant-heading instrument."""
    tilt, heading = np.radians(tilt_deg), np.radians(heading_deg)
    Ax = np.sin(tilt) * np.ones(n)
    Ay = np.zeros(n)
    Az = np.cos(tilt) * np.ones(n)
    Mx = np.cos(heading) * np.cos(tilt) * np.ones(n)
    My = np.sin(heading) * np.ones(n)
    Mz = -np.cos(heading) * np.sin(tilt) * np.ones(n)
    return Ax, Ay, Az, Mx, My, Mz


@pytest.fixture
def sensor_df() -> pd.DataFrame:
    """pandas DataFrame with synthetic sensor data."""
    Ax, Ay, Az, Mx, My, Mz = _make_sensor_data()
    idx = pd.date_range("2024-01-01", periods=len(Ax), freq="s", name="time")
    return pd.DataFrame({"Ax": Ax, "Ay": Ay, "Az": Az, "Mx": Mx, "My": My, "Mz": Mz}, index=idx)


@pytest.fixture
def sensor_ds() -> xr.Dataset:
    """xarray Dataset with same synthetic sensor data (_xr format)."""
    Ax, Ay, Az, Mx, My, Mz = _make_sensor_data()
    time = pd.date_range("2024-01-01", periods=len(Ax), freq="s")
    return xr.Dataset(
        {
            "Ax": ("time", Ax),
            "Ay": ("time", Ay),
            "Az": ("time", Az),
            "Mx": ("time", Mx),
            "My": ("time", My),
            "Mz": ("time", Mz),
        },
        coords={"time": time},
    )


@pytest.fixture
def sensor_df_with_pressure() -> pd.DataFrame:
    """pandas DataFrame with sensor + pressure data."""
    Ax, Ay, Az, Mx, My, Mz = _make_sensor_data()
    n = len(Ax)
    idx = pd.date_range("2024-01-01", periods=n, freq="s", name="time")
    return pd.DataFrame(
        {
            "Ax": Ax,
            "Ay": Ay,
            "Az": Az,
            "Mx": Mx,
            "My": My,
            "Mz": Mz,
            "P_counts": np.arange(n, dtype=float),
            "Temp": 20.0 + np.random.default_rng(42).normal(0, 0.1, n),
        },
        index=idx,
    )


@pytest.fixture
def sensor_ds_with_pressure() -> xr.Dataset:
    """xarray Dataset with sensor + pressure data."""
    Ax, Ay, Az, Mx, My, Mz = _make_sensor_data()
    n = len(Ax)
    time = pd.date_range("2024-01-01", periods=n, freq="s")
    rng = np.random.default_rng(42)
    return xr.Dataset(
        {
            "Ax": ("time", Ax),
            "Ay": ("time", Ay),
            "Az": ("time", Az),
            "Mx": ("time", Mx),
            "My": ("time", My),
            "Mz": ("time", Mz),
            "P_counts": ("time", np.arange(n, dtype=float)),
            "Temp": ("time", 20.0 + rng.normal(0, 0.1, n)),
        },
        coords={"time": time},
    )


# --------------------------------------------------------------------------- #
# Pipeline integration infrastructure
# --------------------------------------------------------------------------- #


def _default_config() -> config.Config:
    """Config with every stage group at its dataclass defaults.

    ``Config`` keeps its stage fields ``MISSING`` on purpose (Hydra fills them
    from the defaults list), so tests merge against explicitly built groups.
    """
    return config.Config(
        raw=config.ConfigRaw(),
        coefficients=config.ConfigCoefficients(),
        processing=config.ConfigProcessing(),
        write=config.ConfigWrite(),
        control=config.ConfigControl(),
    )


def _type_leaves(node, name=""):
    """In-place name-driven typing mirroring ``main_init``'s ``type_fix`` pass.

    ``dt_*`` → timedelta, ``*_path``/``path_*`` → Path, ``b_*`` → literal_eval.
    Deliberately not ``utils.init.ini2dict``: its ``time_`` prefix heuristic
    misreads the ``raw.time_correction`` section as a datetime value.
    """
    match node:
        case dict():
            return {key: _type_leaves(value, key) for key, value in node.items()}
        case list():
            return [_type_leaves(item, name) for item in node]
        case str() | int() | float() if name.startswith("dt_"):
            return timedelta(seconds=float(node))
        case str() if name.endswith("_path") or name.startswith("path_"):
            return None if node in ("None", "null") else Path(node)
        case str() if name.startswith("b_"):
            return literal_eval(node)
        case _:
            return node


def _typed_cfg(cfg) -> dict:
    """Typed plain dict of the unified model (what ``main_init`` returns).

    Fills every stage default into *cfg*, converts leaves by their type-indicator
    names (see :func:`_type_leaves`) and carries run-level extras (``files``,
    ``_yaml_path``…) over untouched.
    """
    model_keys = {f.name for f in fields(config.Config)} - {"defaults"}
    extras = {k: v for k, v in cfg.items() if k not in model_keys}
    full = OmegaConf.merge(
        OmegaConf.structured(_default_config()),
        {k: v for k, v in cfg.items() if k in model_keys},
    )
    cfg_t = _type_leaves(OmegaConf.to_container(full, resolve=True))
    cfg_t.update(extras)
    return cfg_t


def _mock_pipeline(cfg, env, mocker, pcid="i_01"):
    """Mock main_init + xr_io.load_raw for pipeline integration tests.

    ``run_processing`` calls ``cli.main_init(cfg)`` (which converts the composed
    DictConfig into a typed plain dict) and then ``xr_io.load_raw``.  This helper
    mocks both: it applies :class:`~tcm.paths.PathLayout` to the original
    DictConfig (so tests can assert the resolved model paths) and returns the
    typed dict ``main_init`` would produce via :func:`_typed_cfg`.
    """
    from tcm.paths import PathLayout

    # Resolve output paths on the original DictConfig (mimics main_init behaviour)
    try:
        PathLayout.from_cfg(cfg).apply_to_cfg(cfg)
    except ValueError, OSError:
        pass  # some test configs lack _raw/ ancestor

    cfg_t = _typed_cfg(cfg)

    mocker.patch.object(_cli, "main_init", return_value=cfg_t)
    mocker.patch.object(
        _xr_io,
        "load_raw",
        return_value=(env.synthetic_ds, None),
    )
    mocker.patch.object(_processing, "get_coefs_from_cfg", return_value=env.coefs)


@pytest.fixture()
def mock_pipeline():
    """Callable fixture: patches main_init + xr_io.load_raw + get_coefs_from_cfg."""
    return _mock_pipeline


@pytest.fixture()
def pipeline_env(tmp_path):
    """Standard project layout for pipeline integration tests.

    Directory: ``{tmp_path}/240730_inclinometer/{RAW_DIR_NAME}/@i_01.txt``
    PathLayout resolves::

        raw_db_path        → raw_dir / "240730.raw.nc"
        not_joined_db_path → proc_dir / "240730.proc_noAvg.nc"
        db_path            → proc_dir / "240730.proc.nc"
        text_path          → proc_dir / "text_output"

    Returns :class:`SimpleNamespace` with all paths, synthetic data, coefs,
    and a pre-built :class:`DictConfig` for :func:`run_processing`.
    """
    n = 100
    proc_dir = tmp_path / "240730_inclinometer"
    raw_dir = proc_dir / _constants.RAW_DIR_NAME
    raw_dir.mkdir(parents=True)

    # Synthetic CSV file (minimal inclinometer format)
    csv_file = raw_dir / "@i_01.txt"
    Ax, Ay, Az, Mx, My, Mz = _make_sensor_data(n=n)
    time = pd.date_range("2024-01-01", periods=n, freq="s")
    lines = ["yyyy,mm,dd,HH,MM,SS,Ax,Ay,Az,Mx,My,Mz,Battery,Temp"]
    for i in range(n):
        lines.append(
            f"2024,01,01,00,{i // 60:02d},{i % 60:02d},"
            f"{Ax[i]:.6f},{Ay[i]:.6f},{Az[i]:.6f},"
            f"{Mx[i]:.6f},{My[i]:.6f},{Mz[i]:.6f},12.5,25.0"
        )
    csv_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Synthetic Dataset (bypasses CSV parser in tests)
    synthetic_ds = xr.Dataset(
        {
            "Ax": ("time", Ax),
            "Ay": ("time", Ay),
            "Az": ("time", Az),
            "Mx": ("time", Mx),
            "My": ("time", My),
            "Mz": ("time", Mz),
            "Battery": ("time", np.full(n, 12.5)),
            "Temp": ("time", np.full(n, 25.0)),
        },
        coords={"time": time},
    )

    # Known coefs (constant-tilt constant-heading geometry)
    coefs = {
        "Ag": np.eye(3) * 0.00173,
        "Cg": np.zeros(3),
        "Ah": np.eye(3),
        "Ch": np.zeros(3),
        "kVabs": np.array([1.0, 0.0, 0.5]),
        "azimuth_shift_deg": 180.0,
    }

    return SimpleNamespace(
        proc_dir=proc_dir,
        raw_dir=raw_dir,
        csv_file=csv_file,
        synthetic_ds=synthetic_ds,
        coefs=coefs,
        cfg=DictConfig(
            {
                "raw": {
                    "path": str(csv_file),
                    "tables": ["incl*"],
                    "text_type": None,
                    "time_correction": {"dt_from_utc": 0},
                },
                "coefficients": {"corrections": {"zeroing": {}, "azimuth": {}}},
                "processing": {"binning": {"dt_bins": [0, 2, 600]}},
                "write": {},
                "control": {"execution": {"return_": config.Return.END}},
            }
        ),
        raw_db_path=raw_dir / "240730.raw.nc",
        noavg_path=proc_dir / "240730.proc_noAvg.nc",
        avg_path=proc_dir / "240730.proc_Avg.nc",
        text_path=proc_dir / "text_output",
    )
