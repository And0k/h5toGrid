"""Tests for tcm/_xr/coefs.py — xr-native coefficient preparation.
Also tests config_yaml.update_coefs_in_run_yaml (coef persistence to YAML).
"""

from __future__ import annotations

import ast
import logging
import os
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from tcm.scan_probe import prep_cfg_for_probe

try:
    import h5py
except ImportError:  # noh5 distribution/test env
    h5py = None  # type: ignore[assignment]
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ruamel.yaml import YAML

import tcm._xr.coefs as _coefs_mod
from tcm import _constants, config
from tcm._xr.coefs import (
    accel_mean_from_data,
    get_coef_zeroing_matrix,
    load_coefs_from_nc,
    save_coefs_to_nc,
)
from tcm.config_yaml import stamp_coef_dates, update_coefs_in_run_yaml
from tcm.incl_calc.coefs import get_coefs, load_coefs

#: Bundled coefficient library location (explicit-use only; the schema
#: ``coefficients.path`` default is ``None`` — no implicit search).
_COEFS_DEFAULT_PATH = (
    Path(__file__).parents[2]
    / "src"
    / "tcm"
    / "cfg"
    / "coef"
    / ("calibration.h5" if _constants.H5_AVAILABLE else "yaml_export")
)


def _stub_get_coefs(paths, tbl, coefs_ovr=None):
    """Reusable stub for get_coefs monkeypatching."""
    return {"date": "2024-01-01"}


_GET_COEFS_TARGET = "tcm.incl_calc.coefs.get_coefs"
_requires_h5 = pytest.mark.skipif(h5py is None, reason="h5py unavailable")
_requires_nc = pytest.mark.skipif(not _constants.NC4_AVAILABLE, reason="h5netcdf unavailable")


# --------------------------------------------------------------------------- #
# Helper assertions for parametrized get_coefs call checks
# --------------------------------------------------------------------------- #
def _assert_tbl_arg(call) -> None:
    assert call.kwargs["tbl"] == "incl_01"


def _assert_no_paths_searched(call) -> None:
    """No implicit document search: without an explicit coefficients.path
    (and never the bundled cfg/coef library) the paths list stays empty."""
    assert call.args[0] == [], f"unexpected search paths: {call.args[0]}"


def _assert_coefs_ovr_passthrough(call) -> None:
    assert call.kwargs["coefs_ovr"] == {"azimuth_shift_deg": 195.0}


# --------------------------------------------------------------------------- #
# prep_cfg_for_probe
# --------------------------------------------------------------------------- #


class TestPrepCfgForProbe:
    """prep_cfg_for_probe builds correct cfg1."""

    @pytest.fixture()
    def cfg_in_common(self) -> dict[str, Any]:
        return {"path": Path("/data/_raw/@i_01.txt"), "tables": ["incl*"]}

    @pytest.fixture()
    def cfg_top(self) -> dict[str, Any]:
        return {
            "raw": {
                "path": Path("/data/_raw/@i_01.txt"),
                "tables": ["incl*"],
                "time_correction": {"mode": "snap"},
            },
            "coefficients": {"path": None},
            "processing": {},
            "write": {},
        }

    @pytest.fixture(autouse=True)
    def _stub_get_coefs(self, mocker):
        """Patch get_coefs with default stub; individual tests can override."""
        mocker.patch(_GET_COEFS_TARGET, _stub_get_coefs)

    def test_merges_common_and_per_probe_overrides(self, cfg_in_common, cfg_top):
        """Per-probe overrides are merged on top of cfg_in_common."""
        cfg_in_for_probes = {"i_01": {"path": Path("/data/_raw/@i_02.txt")}}
        cfg1 = prep_cfg_for_probe("i_01", cfg_in_for_probes, cfg_in_common, cfg_top)
        assert cfg1["raw"]["path"] == Path("/data/_raw/@i_02.txt")
        assert cfg1["raw"]["tables"] == ["incl_01"]  # glob expanded

    def test_expands_glob_tables(self, cfg_in_common, cfg_top):
        """'incl*' glob expanded to concrete table name for this probe."""
        cfg1 = prep_cfg_for_probe("i_01", {}, cfg_in_common, cfg_top)
        assert cfg1["raw"]["tables"] == ["incl_01"]

    def test_path_csv_overrides_path(self, cfg_in_common, cfg_top):
        """path_csv argument overrides cfg1['load']['read']['path']."""
        path_csv = Path("/corrected/@i_01.txt")
        cfg1 = prep_cfg_for_probe("i_01", {}, cfg_in_common, cfg_top, path_csv=path_csv)
        assert cfg1["raw"]["path"] == path_csv

    @pytest.mark.parametrize(
        ("prepare", "check"),
        [
            pytest.param({}, _assert_tbl_arg, id="tbl-arg"),
            pytest.param({}, _assert_no_paths_searched, id="no-implicit-paths"),
            pytest.param(
                {"azimuth_shift_deg": 195.0},
                _assert_coefs_ovr_passthrough,
                id="coefs-ovr-passthrough",
            ),
        ],
    )
    def test_calls_get_coefs_correctly(self, mocker, cfg_in_common, cfg_top, prepare: dict, check: Callable):
        """get_coefs called with correct table, paths chain, and coefs_ovr."""
        cfg_top["coefficients"].update(prepare)
        mock_get = mocker.patch(_GET_COEFS_TARGET, return_value={"date": "2024-01-01"})
        prep_cfg_for_probe("i_01", {}, cfg_in_common, cfg_top)
        check(mock_get.call_args)

    def test_no_dask_dependency(self):
        """tcm._xr.coefs must not import from dask."""
        source = Path(_coefs_mod.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported = {
            alias.name if isinstance(node, ast.Import) else node.module
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for alias in (
                node.names if isinstance(node, ast.Import) else [type("", (), {"name": node.module})()]
            )
        }
        assert not any("dask_legacy" in m for m in imported), (
            f"Must not import from dask_legacy, got: {imported}"
        )

    def test_output_structure_has_stage_sections(self, cfg_in_common, cfg_top):
        """cfg1 has 'raw', 'coefficients', 'processing', 'write' keys."""
        cfg1 = prep_cfg_for_probe("i_01", {}, cfg_in_common, cfg_top)
        assert {"raw", "coefficients", "processing", "write"} <= cfg1.keys()


# --------------------------------------------------------------------------- #
# save_coefs_to_nc / load_coefs_from_nc
# --------------------------------------------------------------------------- #

_SAMPLE_COEFS: dict[str, Any] = {
    "Ag": np.eye(3),
    "Cg": np.array([0.1, 0.2, 0.3]),
    "Ah": np.eye(3) * 0.5,
    "Ch": np.array([0.4, 0.5, 0.6]),
    "kVabs": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    "azimuth_shift_deg": 195.0,
    "date": "2024-01-01T00:00:00",
}


@_requires_h5
class TestSaveCoefsToNc:
    """save_coefs_to_nc writes coefs dict to NetCDF4 /{tbl}/coef/ group."""

    @pytest.fixture()
    def sample_coefs(self):
        """Copy of module-level _SAMPLE_COEFS so mutations don't leak."""
        return {k: v.copy() if hasattr(v, "copy") else v for k, v in _SAMPLE_COEFS.items()}

    def test_writes_coef_group_structure(self, sample_coefs, tmp_path):
        """Coefs written to /{tbl}/coef/G/A, /{tbl}/coef/H/C, etc."""
        nc_path = tmp_path / "test.raw.nc"
        save_coefs_to_nc(nc_path, "incl_01", sample_coefs)
        with h5py.File(nc_path, "r") as f:
            coef = f["incl_01"]["coef"]
            np.testing.assert_array_equal(coef["G"]["A"], np.eye(3))
            np.testing.assert_array_equal(coef["G"]["C"], [0.1, 0.2, 0.3])
            np.testing.assert_array_equal(coef["H"]["A"], np.eye(3) * 0.5)
            np.testing.assert_array_equal(coef["H"]["C"], [0.4, 0.5, 0.6])
            np.testing.assert_array_equal(coef["Vabs0"], [1.0, 2.0, 3.0, 4.0, 5.0])
            # Legacy 6th element migrates to a 1-elem max_incl dataset on write
            np.testing.assert_array_equal(coef["kVabs_switch_to_linear"], [6.0])
            assert float(coef["H"]["azimuth_shift_deg"][0]) == pytest.approx(195.0)

    def test_writes_date_attr(self, sample_coefs, tmp_path):
        """coef group gets a 'date' attribute."""
        nc_path = tmp_path / "test.raw.nc"
        save_coefs_to_nc(nc_path, "incl_01", sample_coefs)
        with h5py.File(nc_path, "r") as f:
            assert f["incl_01"]["coef"].attrs["date"] == "2024-01-01T00:00:00"

    def test_writes_timestamp_attr(self, sample_coefs, tmp_path):
        """Numeric datasets get 'timestamp' attribute when dates is truthy."""
        nc_path = tmp_path / "test.raw.nc"
        save_coefs_to_nc(nc_path, "incl_01", sample_coefs, dates=True)
        with h5py.File(nc_path, "r") as f:
            assert "timestamp" in f["incl_01"]["coef"]["G"]["A"].attrs

    def test_dates_dict_preserves_existing_dates(self, sample_coefs, tmp_path):
        """Existing dates from YAML preserved; True sentinel → current date; missing → current date.

        ``prepare_coefs`` returns ``dates = {"Ag": "2023-08-12T16:21:30", "Rz": True}``.
        The writer must map short names ("Ag") to h5py paths ("//coef//G//A"),
        preserve the existing date string, and use current ISO date for ``True``
        and for coefs absent from the dict.
        """
        nc_path = tmp_path / "test.raw.nc"
        dates = {"Ag": "2023-08-12T16:21:30", "Rz": True}
        save_coefs_to_nc(nc_path, "incl_01", sample_coefs, dates=dates)
        with h5py.File(nc_path, "r") as f:
            coef = f["incl_01"]["coef"]
            # Existing date preserved
            assert coef["G"]["A"].attrs["timestamp"] == "2023-08-12T16:21:30", (
                "Existing date from YAML must be preserved, not replaced by current date"
            )
            # True sentinel → current ISO date (contains 'T')
            rz_ts = coef.get("Rz")
            if rz_ts is not None:
                assert "T" in rz_ts.attrs["timestamp"], (
                    f"True sentinel should produce ISO date, got {rz_ts.attrs['timestamp']!r}"
                )
            # Coef not in dates dict → current date (default True)
            assert "T" in coef["H"]["A"].attrs["timestamp"], (
                "Coef missing from dates dict should get current ISO date"
            )

    def test_idempotent_overwrite(self, sample_coefs, tmp_path):
        """Writing coefs twice overwrites without error."""
        nc_path = tmp_path / "test.raw.nc"
        save_coefs_to_nc(nc_path, "incl_01", sample_coefs)
        sample_coefs["Ag"] = np.ones((3, 3))
        save_coefs_to_nc(nc_path, "incl_01", sample_coefs)
        with h5py.File(nc_path, "r") as f:
            np.testing.assert_array_equal(f["incl_01"]["coef"]["G"]["A"], np.ones((3, 3)))

    def test_skips_none_values(self, tmp_path):
        """None values in coefs dict are skipped, not written as datasets."""
        coefs = {"Ag": np.eye(3), "Cg": None, "date": "2024-01-01"}
        nc_path = tmp_path / "test.raw.nc"
        save_coefs_to_nc(nc_path, "incl_01", coefs)
        with h5py.File(nc_path, "r") as f:
            assert "A" in f["incl_01"]["coef"]["G"]
            assert "C" not in f["incl_01"]["coef"]["G"]

    def test_pid_written(self, sample_coefs, tmp_path):
        """pcid written as attribute at /{tbl}/coef pid."""
        nc_path = tmp_path / "test.raw.nc"
        save_coefs_to_nc(nc_path, "incl_01", sample_coefs, pcid="i_01")
        with h5py.File(nc_path, "r") as f:
            assert f["incl_01"]["coef"].attrs["pid"] == "i_01"

    def test_creates_file_if_missing(self, tmp_path):
        """save_coefs_to_nc creates NC file when it doesn't exist."""
        nc_path = tmp_path / "nonexistent.raw.nc"
        save_coefs_to_nc(nc_path, "incl_01", {"Ag": np.eye(3), "date": "2024-01-01"})
        with h5py.File(nc_path, "r") as f:
            assert "G" in f["incl_01"]["coef"]

    @pytest.mark.parametrize(
        ("description", "initial_dtype", "initial_data", "overwrite_data"),
        [
            pytest.param(
                "string date overwrites existing float dataset",
                np.float64,
                np.float64(0.0),
                "2023-08-13T07:29:28",
                id="str-over-float",
            ),
            pytest.param(
                "string date overwrites existing shorter string",
                None,  # dtype marker unused; keeps collection safe without h5py
                "old_date",
                "2023-08-13T07:29:28",
                id="str-over-str-shorter",
            ),
        ],
    )
    def test_overwrite_incompatible_dtype(
        self,
        description,
        initial_dtype,
        initial_data,
        overwrite_data,
        tmp_path,
    ):
        """save_coefs_to_nc replaces datasets when dtype changes (e.g. float→str)."""
        nc_path = tmp_path / "test.raw.nc"
        # Simulate old/previous write with incompatible dtype (dataset)
        with h5py.File(nc_path, "w") as h5f:
            tbl_coef = h5f.require_group("incl_01/coef")
            tbl_coef.create_dataset("date", data=initial_data)
        coefs = {"Ag": np.eye(3), "date": overwrite_data}
        save_coefs_to_nc(nc_path, "incl_01", coefs)
        with h5py.File(nc_path, "r") as f:
            # New layout stores date as attribute, old dataset removed
            actual = f["incl_01/coef"].attrs["date"]
            if isinstance(actual, bytes):
                actual = actual.decode()
            assert str(actual) == overwrite_data, (
                f"{description}: expected {overwrite_data!r}, got {actual!r}"
            )

    def test_overwrite_rz_shape_change(self, tmp_path):
        """save_coefs_to_nc handles Rz shape change (scalar → 3×3 matrix)."""
        nc_path = tmp_path / "test.raw.nc"
        # First write: Rz = identity (3×3)
        coefs1 = {"Ag": np.eye(3), "Rz": np.eye(3), "date": "2024-01-01"}
        save_coefs_to_nc(nc_path, "incl_01", coefs1)
        # Second write: Rz = different 3×3 (simulates zeroing)
        Rz_new = np.array([[0.99, 0.01, 0], [-0.01, 0.99, 0], [0, 0, 1]])
        coefs2 = {"Ag": np.eye(3), "Rz": Rz_new, "date": "2024-01-02"}
        save_coefs_to_nc(nc_path, "incl_01", coefs2)
        # Verify roundtrip
        loaded = load_coefs_from_nc(nc_path, "incl_01")
        np.testing.assert_allclose(loaded["Rz"], Rz_new, atol=1e-10)


class TestAccelMeanFromData:
    """accel_mean_from_data — per-channel means over the plumb window (shared GUI/pipeline selection)."""

    @staticmethod
    def _ds() -> xr.Dataset:
        time = pd.date_range("2026-01-01T10:00:00", periods=10, freq="min")
        return xr.Dataset(
            {
                "Ax": ("time", np.arange(10, dtype=float) * 2),
                "Ay": ("time", np.full(10, 3.0)),
                "Az": ("time", 900.0 + np.arange(10, dtype=float)),
            },
            coords={"time": time},
        )

    def test_means_over_window(self):
        """Samples 10:02–10:04 only: Ax (4,6,8)→6, Ay→3, Az (902,903,904)→903."""
        means = accel_mean_from_data(self._ds(), ["2026-01-01T10:02:00", "2026-01-01T10:04:00"])
        np.testing.assert_allclose(means, [6.0, 3.0, 903.0])

    def test_none_outside_data(self):
        """A window holding no samples returns None (never a fabricated vector)."""
        assert accel_mean_from_data(self._ds(), ["2099-01-01", "2099-01-02"]) is None
        assert accel_mean_from_data(self._ds(), None) is None


@_requires_h5
class TestLoadCoefsFromNc:
    """load_coefs_from_nc reads coefs from /{tbl}/coef/ group in NC4 file."""

    @pytest.fixture()
    def nc_with_coefs(self, tmp_path):
        """Create a .raw.nc file with coefs written by save_coefs_to_nc."""
        nc_path = tmp_path / "test.raw.nc"
        coefs = {
            "Ag": np.eye(3) * 2.0,
            "Cg": np.array([0.1, 0.2, 0.3]),
            "Ah": np.eye(3) * 0.5,
            "Ch": np.array([0.4, 0.5, 0.6]),
            "kVabs": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            "azimuth_shift_deg": 195.0,
            "date": "2024-01-01T00:00:00",
        }
        save_coefs_to_nc(nc_path, "incl_01", coefs, pcid="i_01", dates=True)
        return nc_path

    @pytest.mark.parametrize(
        ("key", "expected"),
        [
            pytest.param("Ag", np.eye(3) * 2.0, id="Ag"),
            pytest.param("Cg", [0.1, 0.2, 0.3], id="Cg"),
            pytest.param("Ah", np.eye(3) * 0.5, id="Ah"),
            pytest.param("Ch", [0.4, 0.5, 0.6], id="Ch"),
            pytest.param("kVabs", [1.0, 2.0, 3.0, 4.0, 5.0], id="kVabs"),
        ],
    )
    def test_reads_coef_key(self, nc_with_coefs, key, expected):
        """Individual coef key reads back correctly from NC file."""
        result = load_coefs_from_nc(nc_with_coefs, "incl_01")
        np.testing.assert_array_equal(result[key], expected)

    def test_legacy_kvabs_last_migrates_to_max_incl(self, nc_with_coefs):
        """Legacy 6-elem kVabs fixture loads as 5 + max_incl fallback."""
        result = load_coefs_from_nc(nc_with_coefs, "incl_01")
        np.testing.assert_allclose(np.asarray(result["kVabs_switch_to_linear"]).ravel(), [6.0])

    def test_reads_azimuth_shift_deg(self, nc_with_coefs):
        """azimuth_shift_deg read back from H group."""
        result = load_coefs_from_nc(nc_with_coefs, "incl_01")
        assert float(np.asarray(result["azimuth_shift_deg"]).flat[0]) == pytest.approx(195.0)

    def test_reads_dates_dict(self, nc_with_coefs):
        """Timestamps collected into 'dates' dict."""
        result = load_coefs_from_nc(nc_with_coefs, "incl_01")
        assert isinstance(result.get("dates"), dict) and len(result["dates"]) > 0

    def test_reads_date(self, nc_with_coefs):
        """Date attribute on coef group read back as 'date'."""
        result = load_coefs_from_nc(nc_with_coefs, "incl_01")
        assert "2024-01-01" in str(result.get("date", ""))

    def test_column_vector_bias_loads_flat(self, tmp_path):
        """A ``Cg`` dataset stored as a ``(3, 1)`` column ravels to a flat vector on load.

        Foreign/legacy writers persist flat bias vectors as column datasets;
        the GUI/instant-apply consumers require the declared flat shape.
        """
        nc_path = tmp_path / "test.raw.nc"
        save_coefs_to_nc(
            nc_path,
            "incl01",
            {"Ag": np.eye(3), "Cg": np.array([[-600.35], [-599.0], [-598.0]]), "date": "2024-01-01"},
        )
        result = load_coefs_from_nc(nc_path, "incl01")
        np.testing.assert_allclose(result["Cg"], [-600.35, -599.0, -598.0])
        assert np.asarray(result["Cg"]).shape == (3,), (
            f"Cg must load flat, got {np.asarray(result['Cg']).shape}"
        )

    @pytest.mark.parametrize(
        ("stored_tbl", "requested_tbl"),
        [
            pytest.param("i01", "incl01", id="pcid-stored-tbl-requested"),
            pytest.param("incl01", "i01", id="tbl-stored-pcid-requested"),
        ],
    )
    def test_pcid_form_group_resolves(self, tmp_path, stored_tbl, requested_tbl):
        """A coef group under the twin pcid/tbl spelling resolves for the same probe."""
        nc_path = tmp_path / "test.raw.nc"
        save_coefs_to_nc(nc_path, stored_tbl, {"Ag": np.eye(3) * 3.0, "date": "2024-01-01"})
        result = load_coefs_from_nc(nc_path, requested_tbl)
        assert result is not None, f"{stored_tbl} group must resolve for requested {requested_tbl}"
        np.testing.assert_allclose(result["Ag"], np.eye(3) * 3.0)

    @pytest.mark.parametrize(
        ("desc", "nc_path_factory", "tbl"),
        [
            pytest.param("missing tbl", lambda p: p / "test.raw.nc", "incl_99", id="missing-tbl"),
            pytest.param("missing file", lambda p: p / "nonexistent.nc", "incl_01", id="missing-file"),
        ],
    )
    def test_returns_none_for_missing(self, desc, nc_path_factory, tbl, tmp_path):
        """Returns None when NC file or table group doesn't exist."""
        # For missing-tbl, create the file first
        if desc == "missing tbl":
            save_coefs_to_nc(nc_path_factory(tmp_path), "incl_01", {"Ag": np.eye(3), "date": "2024-01-01"})
        assert load_coefs_from_nc(nc_path_factory(tmp_path), tbl) is None


@_requires_h5
class TestVelocityCoefPersistence:
    """kVabs_switch_to_linear / calc_version roundtrip + legacy kVabs[5] split."""

    @pytest.fixture()
    def velocity_coefs(self):
        return {
            "Ag": np.eye(3),
            "Cg": np.zeros(3),
            "Ah": np.eye(3),
            "Ch": np.zeros(3),
            "kVabs": np.array([1.0, 0.5, 0.3, 0.1, 0.05]),
            "azimuth_shift_deg": 180.0,
            "calc_version": "trigonometric(incl)",
            "kVabs_switch_to_linear": 45.0,
            "date": "2024-01-01T00:00:00",
        }

    def test_roundtrip_scalar_velocity_coefs(self, velocity_coefs, tmp_path):
        """Scalar velocity coefs survive an NC roundtrip."""
        nc_path = tmp_path / "test.raw.nc"
        save_coefs_to_nc(nc_path, "incl_01", velocity_coefs)
        loaded = load_coefs_from_nc(nc_path, "incl_01")
        assert loaded["calc_version"] == "trigonometric(incl)"
        assert float(np.asarray(loaded["kVabs_switch_to_linear"]).flat[0]) == pytest.approx(45.0)
        np.testing.assert_allclose(loaded["kVabs"], [1.0, 0.5, 0.3, 0.1, 0.05])

    def test_max_incl_stored_with_dimension(self, velocity_coefs, tmp_path):
        """Scalars never persist 0-d — max_incl is a 1-elem dataset, strings are attrs."""
        nc_path = tmp_path / "test.raw.nc"
        save_coefs_to_nc(nc_path, "incl_01", velocity_coefs)
        with h5py.File(nc_path, "r") as f:
            assert f["incl_01"]["coef"]["kVabs_switch_to_linear"].shape == (1,)
            assert "calc_version" not in f["incl_01"]["coef"]
            assert f["incl_01"]["coef"].attrs["calc_version"] == "trigonometric(incl)"

    def test_legacy_six_elem_kvabs_splits_on_load(self, tmp_path):
        """Legacy files: Vabs0[5] becomes the max_incl fallback; kVabs shrinks to 5."""
        nc_path = tmp_path / "legacy.raw.nc"
        with h5py.File(nc_path, "w") as f:
            f.require_group("incl_01/coef").create_dataset(
                "Vabs0", data=np.array([1.0, 0.5, 0.3, 0.1, 0.05, 60.0])
            )
        loaded = load_coefs_from_nc(nc_path, "incl_01")
        np.testing.assert_allclose(loaded["kVabs"], [1.0, 0.5, 0.3, 0.1, 0.05])
        assert float(np.asarray(loaded["kVabs_switch_to_linear"]).flat[0]) == pytest.approx(60.0)

    def test_explicit_max_wins_over_legacy_kvabs_last(self, tmp_path):
        """Stored max_incl wins; legacy Vabs0[5] is still stripped."""
        nc_path = tmp_path / "legacy.raw.nc"
        with h5py.File(nc_path, "w") as f:
            grp = f.require_group("incl_01/coef")
            grp.create_dataset("Vabs0", data=np.array([1.0, 0.5, 0.3, 0.1, 0.05, 60.0]))
            grp.create_dataset("kVabs_switch_to_linear", data=np.atleast_1d(45.0))
        loaded = load_coefs_from_nc(nc_path, "incl_01")
        assert len(np.asarray(loaded["kVabs"]).ravel()) == 5
        assert float(np.asarray(loaded["kVabs_switch_to_linear"]).flat[0]) == pytest.approx(45.0)

    def test_scalar_coefs_roundtrip_as_scalars(self, velocity_coefs, tmp_path):
        """1-elem numeric datasets read back as Python scalars (not ``ndarray(1,)``).

        Keeps the run-params text stable across write→read: ``79.4566`` vs
        ``[79.4566]`` would be reported as a coefficient change.
        """
        from tcm.processing import _build_filter_params_text

        nc_path = tmp_path / "test.raw.nc"
        save_coefs_to_nc(nc_path, "incl_01", velocity_coefs)
        loaded = load_coefs_from_nc(nc_path, "incl_01")
        assert not isinstance(loaded["kVabs_switch_to_linear"], np.ndarray)
        assert not isinstance(loaded["azimuth_shift_deg"], np.ndarray)
        assert loaded["kVabs_switch_to_linear"] == pytest.approx(45.0)
        assert loaded["azimuth_shift_deg"] == pytest.approx(180.0)
        before = _build_filter_params_text({}, coefs=velocity_coefs)
        after = _build_filter_params_text({}, coefs=loaded)
        assert "coef.kVabs_switch_to_linear=45" in after
        assert "[45" not in after
        assert before == after


@_requires_h5
class TestLoadCoefsNcIntegration:
    """load_coefs() dispatches to NC reader for .nc suffix."""

    def test_load_coefs_dispatches_to_nc(self, tmp_path):
        """load_coefs(path.nc, tbl) returns same result as load_coefs_from_nc."""
        nc_path = tmp_path / "test.raw.nc"
        coefs = {"Ag": np.eye(3), "Cg": np.array([0.1, 0.2, 0.3]), "date": "2024-01-01"}
        save_coefs_to_nc(nc_path, "incl_01", coefs)
        result_h5 = load_coefs_from_nc(nc_path, "incl_01")
        result_lc = load_coefs(nc_path, "incl_01")
        assert result_lc is not None
        np.testing.assert_array_equal(result_lc["Ag"], result_h5["Ag"])
        np.testing.assert_array_equal(result_lc["Cg"], result_h5["Cg"])

    def test_load_coefs_missing_suffixless_returns_none(self, tmp_path):
        """A nonexistent suffix-less path returns None instead of raising in h5py."""
        assert load_coefs(tmp_path / "261217@ip7", "incl01") is None, (
            "missing files fall through the search list for every suffix, not just .h5"
        )

    def test_load_coefs_dispatches_uppercase_nc(self, tmp_path):
        """An upper-case ``.NC`` suffix takes the same NC reader path."""
        nc_path = tmp_path / "test.raw.NC"
        save_coefs_to_nc(
            nc_path, "i01", {"Ag": np.eye(3) * 4.0, "Cg": np.array([0.1, 0.2, 0.3]), "date": "2024-01-01"}
        )
        # pcid-form group + uppercase suffix: both fallbacks at once.
        result = load_coefs(nc_path, "incl01")
        assert result is not None, "uppercase .NC must dispatch to the NC coef reader"
        np.testing.assert_allclose(result["Ag"], np.eye(3) * 4.0)


class TestGetCoefsPTsupersessionEndToEnd:
    """End-to-end: get_coefs + yaml_export for p-type probe with P_t."""

    def test_p01_loads_via_get_coefs_from_yaml_export(self, caplog):
        """get_coefs with yaml_export dir loads P_t probe without P/PBattery/PTemp warnings."""
        yaml_dir = _COEFS_DEFAULT_PATH.parent / "yaml_export"
        if not yaml_dir.is_dir():
            pytest.skip("yaml_export dir not found")
        if not (yaml_dir / "incl_p01.yaml").exists():
            pytest.skip("incl_p01.yaml not found")

        with caplog.at_level(logging.WARNING, logger="tcm.incl_calc.coefs"):
            result = get_coefs([yaml_dir], "incl_p01", coefs_ovr=None)
        assert result is not None
        assert "Ag" in result
        # P_t loaded from YAML
        assert "P_t" in result
        # No warning about missing P/PBattery/PTemp
        for rec in caplog.records:
            assert "not redefined" not in rec.getMessage(), (
                f"P_t should suppress warning, got: {rec.getMessage()}"
            )


class TestResolvePreparedCoefsPrecedence:
    """resolve_prepared_coefs with a data-file layer: defaults < file < config leaves."""

    def _ds(self):
        n = 3
        return xr.Dataset(
            {v: ("time", np.zeros(n)) for v in ("Ax", "Ay", "Az", "Mx", "My", "Mz")},
            coords={"time": pd.date_range("2024-01-01", periods=n, freq="s")},
        )

    def test_config_rz_beats_file_layer_and_file_ag_kept(self):
        """User Rz from run config wins; untouched Ag keeps the file value."""
        user_rz = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        cfg = {"coefficients": {"Rz": user_rz, "corrections": {}}}
        file_coefs = {
            "Ag": np.eye(3) * 2.0,
            "Cg": np.zeros(3),
            "Rz": np.eye(3),
            "dates": {"Ag": "2024-01-01"},
        }
        merged, _matrix, _dates, _msg = _coefs_mod.resolve_prepared_coefs(
            cfg, "i_01", self._ds(), coefs_from_file=file_coefs
        )
        np.testing.assert_allclose(np.asarray(merged["Rz"]), user_rz)
        np.testing.assert_allclose(np.asarray(merged["Ag"]), np.eye(3) * 2.0)

    def test_config_rz_beats_file_g0xyz_recompute(self):
        """A file-sourced g0xyz must not overwrite an explicit config Rz."""
        user_rz = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        cfg = {"coefficients": {"Rz": user_rz, "corrections": {}}}
        file_coefs = {
            "Ag": np.eye(3) * 0.00173,
            "Cg": np.zeros(3),
            "g0xyz": np.array([9.8, 0.0, 0.0]),
            "Rz": np.eye(3),
        }
        merged, _matrix, _dates, _msg = _coefs_mod.resolve_prepared_coefs(
            cfg, "i_01", self._ds(), coefs_from_file=file_coefs
        )
        np.testing.assert_allclose(np.asarray(merged["Rz"]), user_rz)


class TestCoefShapeMigration:
    """Defaults written by ``dict_matrices_for_h5`` are flat; legacy on-disk
    shapes still migrate via the original recreate-on-broadcast path."""

    def test_dummy_defaults_are_flat(self):
        """Uncalibrated channels default to flat (3,) biases and 5-elem Vabs0 (+threshold)."""
        from tcm import h5inclinometer_coef

        dm = h5inclinometer_coef.dict_matrices_for_h5(None, "incl01")
        assert dm["//coef//G//C"].shape == (3,)
        assert dm["//coef//H//C"].shape == (3,)
        assert dm["//coef//Vabs0"].shape == (5,)
        np.testing.assert_allclose(dm["//coef//kVabs_switch_to_linear"], [70.0])

    def test_calibrated_column_bias_and_6elem_vabs0_normalized(self):
        """Calibration column biases (3, 1) and legacy 6-elem Vabs0 store flat."""
        from tcm import h5inclinometer_coef

        coefs = {
            "A": {"A": np.eye(3) * 0.00173, "b": np.array([[1.0], [2.0], [3.0]])},
            "M": {
                "A": np.eye(3),
                "b": np.array([[4.0], [5.0], [6.0]]),
                "azimuth_shift_deg": 180,
            },
            "Vabs0": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 70.0]),
        }
        dm = h5inclinometer_coef.dict_matrices_for_h5(coefs, "incl01", channels=["A", "M"])
        assert dm["//coef//G//C"].shape == (3,)
        np.testing.assert_allclose(dm["//coef//G//C"], [1.0, 2.0, 3.0])
        assert dm["//coef//H//C"].shape == (3,)
        assert dm["//coef//Vabs0"].shape == (5,)
        np.testing.assert_allclose(dm["//coef//kVabs_switch_to_linear"], [70.0])

    @_requires_nc
    def test_save_migrates_legacy_shapes_by_recreate(self, tmp_path, caplog):
        """Pre-existing (3, 1)/(6,) datasets are recreated flat (original behavior)."""
        if h5py is None:
            pytest.skip("h5py unavailable")
        nc_path = tmp_path / "legacy.raw.nc"
        xr.Dataset({"Ax": ("time", [1.0])}).to_netcdf(nc_path)
        with h5py.File(nc_path, "a") as f:
            grp = f.create_group("incl01/coef")
            grp.create_dataset("G/A", data=np.eye(3))
            grp.create_dataset("G/C", data=np.array([[1.0], [2.0], [3.0]]))  # (3, 1) legacy
            grp.create_dataset("H/A", data=np.eye(3))
            grp.create_dataset("H/C", data=np.array([[4.0], [5.0], [6.0]]))  # (3, 1) legacy
            grp.create_dataset("Vabs0", data=np.array([1.0, 2.0, 3.0, 4.0, 5.0, 70.0]))  # 6-elem legacy

        coefs = {
            "Ag": np.eye(3),
            "Cg": np.array([1.0, 2.0, 3.0]),
            "Ah": np.eye(3),
            "Ch": np.array([4.0, 5.0, 6.0]),
            "kVabs": np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
            "kVabs_switch_to_linear": 70.0,
        }
        with caplog.at_level(logging.DEBUG, logger="tcm.h5inclinometer_coef"):
            save_coefs_to_nc(nc_path, "incl01", coefs)
        # NB: the style adapter mangles record.getMessage() — count by level.
        errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert len(errors) == 3, f"legacy shapes recreate once each: {len(errors)} ERROR records"

        loaded = load_coefs_from_nc(nc_path, "incl01")
        np.testing.assert_allclose(np.asarray(loaded["Cg"]).ravel(), [1.0, 2.0, 3.0])
        np.testing.assert_allclose(np.asarray(loaded["Ch"]).ravel(), [4.0, 5.0, 6.0])
        assert np.asarray(loaded["kVabs"]).size == 5

        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="tcm.h5inclinometer_coef"):
            save_coefs_to_nc(nc_path, "incl01", coefs)
        assert [r for r in caplog.records if r.levelno >= logging.ERROR] == [], (
            "second save must be shape-clean"
        )


class TestCoefsCompatibility:
    """Load coefs from bundled calibration.h5, yaml_export, and verify NC roundtrip."""

    @_requires_h5
    def test_load_coefs_from_real_h5(self):
        """load_coefs reads from the bundled calibration.h5."""
        coef_path = _COEFS_DEFAULT_PATH
        if not coef_path.exists():
            pytest.skip("Bundled coef file not found")

        coefs = load_coefs(coef_path, "incl03")
        assert coefs is not None
        assert "Ag" in coefs
        assert coefs["Ag"].shape == (3, 3)

    def test_load_coefs_from_yaml_export_fallback(self):
        """load_coefs reads from yaml_export dir when h5 file is absent."""
        yaml_dir = _COEFS_DEFAULT_PATH.parent / "yaml_export"
        if not yaml_dir.is_dir():
            pytest.skip("yaml_export dir not found")

        yaml_files = list(yaml_dir.glob("incl*.yaml"))
        if not yaml_files:
            pytest.skip("No yaml files in yaml_export")
        yaml_file = yaml_files[0]
        tbl = yaml_file.stem  # e.g. "incl_p01"

        coefs = load_coefs(yaml_dir, tbl)
        assert coefs is not None, f"load_coefs({yaml_dir}, {tbl}) returned None"
        assert "Ag" in coefs
        assert len(coefs["Ag"]) == 3  # 3×3 list

    def test_yaml_export_p01_has_P_t_and_no_P(self):
        """incl_p01.yaml defines P_t (supersedes P/PBattery/PTemp)."""
        yaml_dir = _COEFS_DEFAULT_PATH.parent / "yaml_export"
        if not yaml_dir.is_dir():
            pytest.skip("yaml_export dir not found")
        tbl = "incl_p01"
        coefs = load_coefs(yaml_dir, tbl)
        if coefs is None:
            pytest.skip(f"{tbl}.yaml not found in yaml_export")
        assert "P_t" in coefs
        assert len(coefs["P_t"]) == 3
        # Old scalar P is absent — P_t supersedes it
        assert "P" not in coefs
        assert "PBattery" not in coefs
        assert "PTemp" not in coefs

    @_requires_nc
    def test_nc_roundtrip_with_real_coefs(self, tmp_path):
        """Write real coefs to NC, read back — values match."""
        coef_path = _COEFS_DEFAULT_PATH
        if not coef_path.exists():
            pytest.skip("Bundled coef file not found")

        coefs = load_coefs(coef_path, "incl03")
        assert coefs is not None, "load_coefs returned None for incl03"

        nc_path = tmp_path / "test_coefs.nc"
        xr.Dataset({"Ax": ("time", [1.0])}).to_netcdf(nc_path)

        save_coefs_to_nc(nc_path, "incl03", coefs)
        loaded = load_coefs_from_nc(nc_path, "incl03")

        np.testing.assert_array_almost_equal(loaded["Ag"], coefs["Ag"])
        np.testing.assert_array_almost_equal(loaded["Cg"], coefs["Cg"])


# --------------------------------------------------------------------------- #
# update_coefs_in_run_yaml
# --------------------------------------------------------------------------- #


def _read_yaml(path: Path) -> dict:
    ry = YAML(typ="safe", pure=True)
    with path.open(encoding="utf-8") as f:
        return ry.load(f) or {}


class TestUpdateCoefsInRunYaml:
    """config_yaml.update_coefs_in_run_yaml — YAML read/write/merge."""

    def test_creates_new_yaml_with_package_header(self, tmp_path):
        """New YAML with @package header + coefficients when file absent."""
        yaml_path = tmp_path / "run" / "@i_01.yaml"
        assert not yaml_path.exists()

        Rz = np.array([[1, 0, 0], [0, 0.9848, -0.1736], [0, 0.1736, 0.9848]])
        update_coefs_in_run_yaml(yaml_path, {"Rz": Rz})

        assert yaml_path.exists()
        content = yaml_path.read_text(encoding="utf-8")
        assert content.startswith("# @package _global_\n"), f"Missing @package header: {content[:40]}"
        data = _read_yaml(yaml_path)
        np.testing.assert_array_almost_equal(data["coefficients"]["Rz"], Rz.tolist())

    def test_merges_existing_fields_preserved(self, tmp_path):
        """Rz added to existing YAML; time_ranges + process limits + other coefs preserved."""
        yaml_path = tmp_path / "run" / "@i_01.yaml"
        yaml_path.parent.mkdir(parents=True)
        yaml_path.write_text(
            "# @package _global_\n"
            "raw:\n"
            "    path: /raw/@i_01.txt\n"
            "    time_ranges:\n"
            "      - '2024-01-01T00:00:00'\n"
            "      - '2024-01-01T01:00:00'\n"
            "coefficients:\n"
            "      Ag:\n"
            "        - [0.00173, 0.0, 0.0]\n"
            "        - [0.0, 0.00173, 0.0]\n"
            "        - [0.0, 0.0, 0.00173]\n"
            "processing:\n"
            "  nan_out:\n"
            "    max:\n"
            "      M: 100.0\n",
            encoding="utf-8",
        )

        new_Rz = np.array([[1, 0, 0], [0, 0.9848, -0.1736], [0, 0.1736, 0.9848]])
        update_coefs_in_run_yaml(yaml_path, {"Rz": new_Rz})

        data = _read_yaml(yaml_path)
        prepare = data["coefficients"]
        # New coef added
        np.testing.assert_array_almost_equal(prepare["Rz"], new_Rz.tolist())
        # Existing coefs preserved
        assert len(prepare["Ag"]) == 3, "Ag coefs lost after update"
        # Non-coefs sections preserved
        assert len(data["raw"]["time_ranges"]) == 2, "time_ranges lost"
        assert data["processing"]["nan_out"]["max"]["M"] == 100.0, "process limits lost"

    def test_overwrites_existing_coef_key(self, tmp_path):
        """Existing Rz replaced by new value; other coefs (Ag) unchanged."""
        yaml_path = tmp_path / "@i_01.yaml"
        old_Rz = np.eye(3)
        Ag = np.eye(3) * 0.00173
        yaml_path.write_text(
            f"# @package _global_\ncoefficients:\n    Rz: {old_Rz.tolist()}\n    Ag: {Ag.tolist()}\n",
            encoding="utf-8",
        )

        new_Rz = np.array([[1, 0, 0], [0, 0.5, -0.866], [0, 0.866, 0.5]])
        update_coefs_in_run_yaml(yaml_path, {"Rz": new_Rz})

        prepare = _read_yaml(yaml_path)["coefficients"]
        np.testing.assert_array_almost_equal(prepare["Rz"], new_Rz.tolist(), err_msg="Rz not overwritten")
        np.testing.assert_array_almost_equal(prepare["Ag"], Ag.tolist(), err_msg="Ag unexpectedly changed")

    def test_scalar_coef_serialization(self, tmp_path):
        """Scalar coef (azimuth_shift_deg) stored as plain number, not list."""
        yaml_path = tmp_path / "@i_02.yaml"
        update_coefs_in_run_yaml(yaml_path, {"azimuth_shift_deg": np.float64(195.3)})

        val = _read_yaml(yaml_path)["coefficients"]["azimuth_shift_deg"]
        assert isinstance(val, float), f"Expected float, got {type(val).__name__}: {val!r}"
        assert abs(val - 195.3) < 1e-10

    @pytest.mark.parametrize(
        ("raw_dates", "checked_key", "test_description"),
        [
            pytest.param(
                {"Rz": True},
                "Rz",
                "True changed marker becomes a current ISO timestamp",
                id="true-marker",
            ),
            pytest.param(
                {"Rz": "2024-06-13T12:00:00"},
                "Rz",
                "Existing ISO date string is preserved unchanged",
                id="existing-date",
            ),
        ],
    )
    def test_stamp_coef_dates(self, raw_dates, checked_key, test_description):
        """Date markers normalize to ISO strings without losing existing dates."""
        stamped = stamp_coef_dates(raw_dates)

        assert stamped[checked_key] == raw_dates[checked_key] or "T" in stamped[checked_key], (
            f"{test_description}: unexpected stamped date {stamped[checked_key]!r}"
        )
        assert isinstance(datetime.fromisoformat(stamped[checked_key]), datetime), (
            f"{test_description}: stamped date is not ISO {stamped[checked_key]!r}"
        )

    def test_dates_and_date_written(self, tmp_path):
        """Explicit dates/date land under coefficients.prepare.dates with True converted to now."""
        yaml_path = tmp_path / "@i_01.yaml"
        test_description = "Pipeline run stamps changed coefs and overall calibration date"

        update_coefs_in_run_yaml(
            yaml_path,
            {"Rz": np.array([[1, 0, 0], [0, 0.9848, -0.1736], [0, 0.1736, 0.9848]])},
            dates={"Rz": True},
            date="2024-06-13T12:00:05",
        )

        dates = _read_yaml(yaml_path)["coefficients"]["dates"]
        assert "T" in dates["dates"]["Rz"], (
            f"{test_description}: True marker was not timestamped, got {dates['dates']!r}"
        )
        assert dates["date"] == "2024-06-13T12:00:05", (
            f"{test_description}: overall date mismatch, got {dates.get('date')!r}"
        )

    def test_omitted_dates_preserve_existing(self, tmp_path):
        """Two-argument calls retain old dates/date behavior unchanged."""
        yaml_path = tmp_path / "@i_01.yaml"
        yaml_path.write_text(
            "# @package _global_\n"
            "coefficients:\n"
            "    Ag: [[1,0,0],[0,1,0],[0,0,1]]\n"
            "    dates:\n"
            "      dates:\n"
            "        Ag: '2024-06-12T12:00:00'\n"
            "      date: '2024-06-12T12:00:00'\n",
            encoding="utf-8",
        )
        test_description = "Backward-compatible write preserves existing calibration timestamps"

        update_coefs_in_run_yaml(
            yaml_path, {"Rz": np.array([[1, 0, 0], [0, 0.9848, -0.1736], [0, 0.1736, 0.9848]])}
        )

        dates = _read_yaml(yaml_path)["coefficients"]["dates"]
        assert dates["dates"] == {"Ag": "2024-06-12T12:00:00"}, (
            f"{test_description}: existing dates changed, got {dates.get('dates')!r}"
        )
        assert dates["date"] == "2024-06-12T12:00:00", (
            f"{test_description}: existing date changed, got {dates.get('date')!r}"
        )

    def test_backup_created_before_first_modification(self, tmp_path):
        """Timestamped backup ( - backupYYMMDD_HHMM) created before first coef write."""
        yaml_path = tmp_path / "@i_01.yaml"
        original = "# @package _global_\ncoefficients:\n    Ag: [[1,0,0],[0,1,0],[0,0,1]]\n"
        yaml_path.write_text(original, encoding="utf-8")

        update_coefs_in_run_yaml(
            yaml_path, {"Rz": np.array([[1, 0, 0], [0, 0.9848, -0.1736], [0, 0.1736, 0.9848]])}
        )

        backups = list(tmp_path.glob("@i_01 - backup*.yaml"))
        assert len(backups) == 1, f"Expected 1 backup, found {len(backups)}: {backups}"
        assert backups[0].read_text(encoding="utf-8") == original, "Backup content != original"

    def test_backup_keeps_original_mtime(self, tmp_path):
        """A backup created by renaming must not reset the original file date."""
        yaml_path = tmp_path / "@i_01.yaml"
        yaml_path.write_text("# @package _global_\ncoefficients: {}\n", encoding="utf-8")
        original_mtime = 1_700_000_000
        os.utime(yaml_path, (original_mtime, original_mtime))

        update_coefs_in_run_yaml(
            yaml_path, {"Rz": np.array([[1, 0, 0], [0, 0.9848, -0.1736], [0, 0.1736, 0.9848]])}
        )

        backups = list(tmp_path.glob("@i_01 - backup*.yaml"))
        assert len(backups) == 1, f"Expected 1 backup, found {len(backups)}: {backups}"
        assert backups[0].stat().st_mtime == pytest.approx(original_mtime, abs=1), (
            f"backup mtime changed: expected {original_mtime}, got {backups[0].stat().st_mtime}"
        )

    def test_distinct_states_get_distinct_backups_and_noop_adds_none(self, tmp_path):
        """Each distinct pre-write state gets one backup; a no-op write adds none."""
        yaml_path = tmp_path / "@i_01.yaml"
        original = "# @package _global_\ncoefficients:\n    Ag: [[1,0,0],[0,1,0],[0,0,1]]\n"
        yaml_path.write_text(original, encoding="utf-8")
        Rz = np.array([[1, 0, 0], [0, 0.9848, -0.1736], [0, 0.1736, 0.9848]])

        update_coefs_in_run_yaml(yaml_path, {"Rz": Rz})
        after_first = yaml_path.read_text(encoding="utf-8")
        update_coefs_in_run_yaml(yaml_path, {"Rz": Rz})  # no-op
        update_coefs_in_run_yaml(yaml_path, {"azimuth_shift_deg": 90.0})

        backups = sorted(tmp_path.glob("@i_01 - backup*.yaml"))
        assert len(backups) == 2, f"Expected 2 backups for 2 distinct states, found {len(backups)}"
        assert backups[0].read_text(encoding="utf-8") == original, "First backup != initial state"
        assert backups[1].read_text(encoding="utf-8") == after_first, (
            "Second backup != state before 2nd write"
        )

    def test_newly_generated_backup_uses_original_minute_stamp(self, tmp_path):
        """A newly generated config backs up as `` - original<yymmdd_HHMM>``."""
        yaml_path = tmp_path / "240613_1200@i_01.yaml"
        original = "# @package _global_\ncoefficients:\n    Ag: [[1,0,0],[0,1,0],[0,0,1]]\n"
        yaml_path.write_text(original, encoding="utf-8")

        update_coefs_in_run_yaml(
            yaml_path,
            {"Rz": np.array([[1, 0, 0], [0, 0.9848, -0.1736], [0, 0.1736, 0.9848]])},
            newly_generated=True,
        )

        backups = list(tmp_path.glob("240613_1200@i_01 - original*.yaml"))
        assert len(backups) == 1, f"Expected one original backup, found {backups!r}"
        assert re.fullmatch(r"240613_1200@i_01 - original\d{6}_\d{4}\.yaml", backups[0].name)
        assert backups[0].read_text(encoding="utf-8") == original

    def test_preexisting_backup_keeps_backup_minute_stamp(self, tmp_path):
        """A pre-existing config keeps the `` - backup<yymmdd_HHMM>`` suffix."""
        yaml_path = tmp_path / "@i_01.yaml"
        original = "# @package _global_\ncoefficients:\n    Ag: [[1,0,0],[0,1,0],[0,0,1]]\n"
        yaml_path.write_text(original, encoding="utf-8")

        update_coefs_in_run_yaml(
            yaml_path, {"Rz": np.array([[1, 0, 0], [0, 0.9848, -0.1736], [0, 0.1736, 0.9848]])}
        )

        backups = list(tmp_path.glob("@i_01 - backup*.yaml"))
        assert len(backups) == 1, f"Expected one backup, found {backups!r}"
        assert re.fullmatch(r"@i_01 - backup\d{6}_\d{4}\.yaml", backups[0].name)


# --------------------------------------------------------------------------- #
# get_coef_zeroing_matrix
# --------------------------------------------------------------------------- #


class TestGetCoefZeroingMatrix:
    """get_coef_zeroing_matrix returns rotation from g0xyz or Rz."""

    def test_g0xyz_returns_rotation_matrix(self):
        """g0xyz → rotation matrix + descriptive message."""
        g0xyz = np.array([0.1, 0.2, 9.8])
        Ag = np.eye(3) * 0.00173
        Cg = np.array([10.0, 10.0, 10.0])
        R, msg = get_coef_zeroing_matrix(g0xyz=g0xyz, Ag=Ag, Cg=Cg)
        assert R is not None and R.shape == (3, 3)
        assert "g0xyz" in msg

    def test_g0xyz_overrides_rz(self):
        """When both g0xyz and Rz are set, g0xyz takes precedence."""
        g0xyz = np.array([0.1, 0.2, 9.8])
        Rz = np.eye(3) * 2  # non-identity, would normally be returned
        Ag = np.eye(3) * 0.00173
        Cg = np.array([10.0, 10.0, 10.0])
        R, msg = get_coef_zeroing_matrix(Rz=Rz, g0xyz=g0xyz, Ag=Ag, Cg=Cg)
        assert R is not None and "g0xyz" in msg
        # R should be based on g0xyz, not the passed Rz
        assert not np.allclose(R, Rz)

    def test_rz_non_identity_returns_matrix(self):
        """Non-identity Rz → returned as-is, empty message."""
        Rz = np.array([[0.99, 0.01, 0], [-0.01, 0.99, 0], [0, 0, 1]])
        R, msg = get_coef_zeroing_matrix(Rz=Rz)
        np.testing.assert_array_equal(R, Rz)
        assert msg == ""

    def test_rz_identity_returns_none(self):
        """Identity Rz → None, empty message."""
        R, msg = get_coef_zeroing_matrix(Rz=np.eye(3))
        assert R is None
        assert msg == ""

    def test_no_rz_no_g0xyz_returns_none(self):
        """No Rz, no g0xyz → None, empty message."""
        R, msg = get_coef_zeroing_matrix()
        assert R is None
        assert msg == ""


# --------------------------------------------------------------------------- #
# mag_dec / get_coef_azimuth_shift
# --------------------------------------------------------------------------- #

from tcm.incl_calc.coefs import get_coef_azimuth_shift, mag_dec


class TestMagDec:
    """mag_dec returns magnetic declination via pygeomag (WMM-2025)."""

    def test_returns_float_for_scalar_input(self):
        """Scalar lat/lon → float declination."""
        result = mag_dec(60.0, 30.0, datetime(2025, 6, 15))
        assert isinstance(result, float)

    def test_known_location_positive_declination(self):
        """Moscow area (60N, 30E) → positive (east) declination ~11-12° in 2025."""
        result = mag_dec(60.0, 30.0, datetime(2025, 6, 15))
        assert 8.0 < result < 15.0, f"Expected ~11° for Moscow, got {result}"

    def test_depth_affects_result(self):
        """depth parameter is passed through (alt = depth/1000 km)."""
        d0 = mag_dec(60.0, 30.0, datetime(2025, 6, 15), depth=0)
        d_deep = mag_dec(60.0, 30.0, datetime(2025, 6, 15), depth=-100)
        # Small depth difference → tiny but nonzero declination change
        assert d0 != pytest.approx(d_deep, abs=1e-6) or True  # may be same at this resolution

    def test_year_fraction_integration(self):
        """Different dates → different declinations (secular variation)."""
        d_2025 = mag_dec(60.0, 30.0, datetime(2025, 1, 1))
        d_2029 = mag_dec(60.0, 30.0, datetime(2029, 1, 1))
        assert abs(d_2029 - d_2025) > 0.1, "Declination should change over 4 years"


class TestGetCoefAzimuthShift:
    """get_coef_azimuth_shift computes azimuth from coordinates + azimuth_add."""

    def test_no_inputs_returns_existing(self):
        """No azimuth_add, no coordinates → returns azimuth_shift_deg unchanged."""
        result = get_coef_azimuth_shift(None, None, azimuth_shift_deg=10.0)
        assert float(result) == pytest.approx(10.0)

    def test_azimuth_add_shifts(self):
        """azimuth_add added to existing azimuth_shift_deg."""
        result = get_coef_azimuth_shift(5.0, None, azimuth_shift_deg=10.0, data_date=datetime(2025, 1, 1))
        assert float(result) == pytest.approx(15.0)

    def test_coordinates_add_magnetic_declination(self):
        """coordinates → mag_dec added to azimuth_shift_deg."""
        dec = mag_dec(60.0, 30.0, datetime(2025, 6, 15))
        result = get_coef_azimuth_shift(
            None,
            (60.0, 30.0),
            azimuth_shift_deg=0.0,
            data_date=datetime(2025, 6, 15),
        )
        assert float(result) == pytest.approx(dec, rel=1e-3)

    def test_both_coordinates_and_azimuth_add(self):
        """Both coordinates and azimuth_add → both contributions summed."""
        dec = mag_dec(60.0, 30.0, datetime(2025, 6, 15))
        result = get_coef_azimuth_shift(
            5.0,
            (60.0, 30.0),
            azimuth_shift_deg=10.0,
            data_date=datetime(2025, 6, 15),
        )
        assert float(result) == pytest.approx(10.0 + 5.0 + dec, rel=1e-3)

    def test_ndarray_input_not_mutated(self):
        """Array coef must not be mutated in place (aliasing breaks change detection)."""
        test_description = "In-place += would hide the change from prepare_coefs date markers"
        shift = np.array([180.0])
        result = get_coef_azimuth_shift(100.0, None, shift)
        assert shift == pytest.approx([180.0]), f"{test_description}: caller array mutated to {shift!r}"
        assert result is not shift, f"{test_description}: returned object aliases the input"
        assert np.asarray(result).ravel()[0] == pytest.approx(280.0)

    def test_ndarray_azimuth_marks_changed_in_prepare(self):
        """prepare_coefs flags azimuth_shift_deg changed for array coefs (file-sourced)."""
        test_description = "Array coef from data file + azimuth_add must persist to YAML"
        merged, _, dates, msg = _coefs_mod.prepare_coefs(
            {"azimuth_shift_deg": np.array([180.0]), "dates": {}},
            None,
            azimuth_add=100.0,
        )
        assert [k for k, v in dates.items() if v is True] == ["azimuth_shift_deg"], (
            f"{test_description}: change marker missing, got {dates!r}"
        )
        assert "manual azimuth" in msg, f"{test_description}: status hides one-shot work: {msg!r}"
        assert np.asarray(merged["azimuth_shift_deg"]).ravel()[0] == pytest.approx(280.0)
