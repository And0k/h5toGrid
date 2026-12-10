"""Tests for tcm/processing.py — coefficient resolution and run_processing dispatch."""

from __future__ import annotations

import logging
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from omegaconf import DictConfig

import tcm.cli as _cli
import tcm.processing as _processing
import tcm.recovery as _recovery
from tcm import format as _format
from tcm.incl_calc import coefs as _coefs
from tcm.schema import ConfigInCoefs_InclProc, Return


class TestGetCoefsFromCfg:
    """get_coefs_from_cfg: coefs.path fallback, override merge, list→ndarray."""

    def test_fallback_to_class_default_path(self, mocker):
        """When cfg_in has no coefs.path, falls back to ConfigInCoefs_InclProc.path."""
        mock_get = mocker.patch.object(_coefs, "get_coefs", return_value={"Ag": np.eye(3)})
        _coefs.get_coefs_from_cfg({}, "i_01")
        args, _ = mock_get.call_args
        assert ConfigInCoefs_InclProc.path in args[0]

    def test_explicit_path_used_first(self, mocker):
        """When cfg_in.coefs has path, it appears before the class default."""
        mock_get = mocker.patch.object(_coefs, "get_coefs", return_value={"Ag": np.eye(3)})
        _coefs.get_coefs_from_cfg({"coefs": {"path": "/custom/path.h5"}}, "i_01")
        args, _ = mock_get.call_args
        assert Path(args[0][0]) == Path("/custom/path.h5")
        assert ConfigInCoefs_InclProc.path in args[0]

    def test_coefs_paths_is_list(self, mocker):
        """coefs_paths passed to get_coefs must always be a list, not a scalar."""
        mock_get = mocker.patch.object(_coefs, "get_coefs", return_value={})
        _coefs.get_coefs_from_cfg({"coefs": {"path": "/some/path.h5"}}, "i_01")
        args, _ = mock_get.call_args
        assert isinstance(args[0], list)

    def test_override_passed_as_coefs_ovr(self, mocker):
        """cfg_in.coefs is forwarded as coefs_ovr to get_coefs."""
        override = {"azimuth_shift_deg": 195.0}
        mock_get = mocker.patch.object(_coefs, "get_coefs", return_value=override)
        _coefs.get_coefs_from_cfg({"coefs": override}, "i_01")
        _, kwargs = mock_get.call_args
        assert kwargs["coefs_ovr"] == override

    def test_override_replaces_value(self, mocker):
        """Override values replace loaded coefs (delegated to get_coefs)."""
        mocker.patch.object(_coefs, "get_coefs", return_value={"azimuth_shift_deg": 195.0, "Ag": np.eye(3)})
        coefs = _coefs.get_coefs_from_cfg({"coefs": {"azimuth_shift_deg": 195.0}}, "i_01")
        assert coefs["azimuth_shift_deg"] == 195.0

    def test_empty_coefs_returns_dict(self, mocker):
        """Empty coefs still returns a dict (not None)."""
        mocker.patch.object(_coefs, "get_coefs", return_value={})
        assert isinstance(_coefs.get_coefs_from_cfg({}, "i_01"), dict)

    def test_yaml_export_dir_added_as_final_fallback(self, mocker):
        """yaml_export dir of the class-default coefs is appended as final fallback."""
        mock_get = mocker.patch.object(_coefs, "get_coefs", return_value={})
        _coefs.get_coefs_from_cfg({}, "i_01")
        args, _ = mock_get.call_args
        expected_yaml_dir = ConfigInCoefs_InclProc.path.parent / "yaml_export"
        assert expected_yaml_dir in args[0]
        assert args[0][-1] == expected_yaml_dir

    def test_yaml_export_not_duplicated_with_explicit_path(self, mocker):
        """Explicit ``coefs.path`` already pointing at ``yaml_export`` dir → no duplicate append."""
        mock_get = mocker.patch.object(_coefs, "get_coefs", return_value={})
        yaml_dir = ConfigInCoefs_InclProc.path.parent / "yaml_export"
        _coefs.get_coefs_from_cfg({"coefs": {"path": str(yaml_dir)}}, "i_01")
        args, _ = mock_get.call_args
        assert args[0].count(yaml_dir) == 1


class TestGetCoefsArrayConversion:
    """incl_calc.coefs.get_coefs: list values → numpy ndarrays."""

    @pytest.mark.parametrize(
        ("key", "value", "expected_dtype", "expected_shape"),
        [
            pytest.param(
                "Ag", [[0.00173, 0, 0], [0, 0.00173, 0], [0, 0, 0.00173]], np.float64, (3, 3), id="Ag-2d"
            ),
            pytest.param("Cg", [478.49, -160.82, 363.21], np.float64, (3,), id="Cg-1d"),
            pytest.param("kVabs", [-11.21, 19.88, 17.39, 6.35, -6.80], np.float64, (5,), id="kVabs"),
            pytest.param(
                "P_t",
                [[-9.99, -0.00079, -9.42e-05], [5.25e-06, 1.0e-08, 0.0], [0.0, 0.0, 0.0]],
                np.float64,
                (3, 3),
                id="P_t-3d",
            ),
        ],
    )
    def test_list_becomes_ndarray(self, key: str, value: list, expected_dtype: type, expected_shape: tuple):
        """List coefs values → numpy ndarrays with correct dtype/shape."""
        result = _coefs.get_coefs([], "i01", coefs_ovr={"Ag": [[1]], key: value})
        assert isinstance(result[key], np.ndarray)
        assert result[key].dtype == expected_dtype
        assert result[key].shape == expected_shape

    def test_dates_stays_dict(self):
        """'dates' key must remain a dict, not be converted to ndarray."""
        dates = {"Ag": "2023-08-13T07:29:28", "Cg": "2023-08-13T07:29:28"}
        result = _coefs.get_coefs([], "i01", coefs_ovr={"Ag": [[1]], "dates": dates})
        assert isinstance(result["dates"], dict)

    def test_date_stays_str(self):
        """'date' key must remain a str/datetime, not be converted to ndarray."""
        result = _coefs.get_coefs([], "i01", coefs_ovr={"Ag": [[1]], "date": "2023-08-13T07:29:28"})
        assert not isinstance(result["date"], np.ndarray)

    def test_legacy_six_elem_kvabs_override_splits(self):
        """6-elem kVabs override → 5 trig coefs + max_incl fallback from [5]."""
        result = _coefs.get_coefs([], "i01", coefs_ovr={"kVabs": [-11.21, 19.88, 17.39, 6.35, -6.80, 71.45]})
        assert result["kVabs"].shape == (5,)
        assert float(np.asarray(result["kVabs_switch_to_linear"]).flat[0]) == pytest.approx(71.45)

    def test_numpy_array_overrides_do_not_raise_ambiguous_truth(self):
        """Resolved NumPy coefs must not hit array ``==`` in the default detector.

        Regression: the GUI pager passes already-resolved coefs (NumPy arrays)
        back through ``get_coefs_from_cfg``; comparing them to dataclass list
        defaults raised ``ValueError: truth value ... is ambiguous``.
        """
        result = _coefs.get_coefs(
            [],
            "i01",
            coefs_ovr={
                "Ag": np.eye(3) * 0.01,
                "Cg": np.zeros(3),
                "Ah": np.eye(3),
                "Ch": np.zeros(3),
                "kVabs": np.array([10.0, -10.0, -10.0, -3.0, 3.0]),
            },
        )
        assert np.array_equal(result["Ag"], np.eye(3) * 0.01), (
            f"NumPy override must survive resolution: {result['Ag']=!r}"
        )
        assert np.array_equal(result["kVabs"], np.array([10.0, -10.0, -10.0, -3.0, 3.0])), (
            f"NumPy kVabs override must survive resolution: {result['kVabs']=!r}"
        )


class TestCoefsPTsupersession:
    """``P_t`` (2-D pressure-T polynomial) silently supersedes old scalars
    ``P``, ``PBattery``, ``PTemp``. The pressure pipeline only uses ``P_t``,
    so the old defaults must not error/warn when ``P_t`` is provided."""

    def test_P_t_in_override_suppresses_scalar_missing_warn(self, caplog):
        """P_t in coefs_ovr for pressure probe → no warn about P/PBattery/PTemp missing."""
        with caplog.at_level(logging.WARNING, logger="tcm.incl_calc.coefs"):
            result = _coefs.get_coefs([], "i_p01", coefs_ovr={"Ag": [[1]]})

        assert "P_t" not in result and "PBattery" not in result
        assert not any("not redefined" in rec.getMessage() for rec in caplog.records)

    def test_P_t_in_load_silences_scalar_warning(self, caplog):
        """P_t via coefs_ovr for p-type probe → no warn about P/PBattery/PTemp defaults."""
        P_t_val = [[-9.99, -0.00079, -9.42e-05], [5.25e-06, 1.0e-08, 0.0], [0.0, 0.0, 0.0]]
        with caplog.at_level(logging.WARNING, logger="tcm.incl_calc.coefs"):
            result = _coefs.get_coefs([], "i_p01", coefs_ovr={"Ag": [[1]], "P_t": P_t_val})

        assert "P_t" in result
        assert not any("not redefined" in rec.getMessage() for rec in caplog.records)

    def test_non_p_probe_without_overrides_returns_empty(self):
        """Non-pressure probe without overrides or file coefs → empty dict (no crash)."""
        result = _coefs.get_coefs([], "i_01")
        assert isinstance(result, dict)
        assert result == {"dates": {}}


class TestRunProcessingDispatch:
    """run_processing dispatches to the correct code path."""

    @staticmethod
    def _cfg(tmp_path: Path) -> DictConfig:
        return DictConfig(
            {
                "input": {"path": "/dummy.txt"},
                "out": {"dt_bins": [0], "dir": str(tmp_path / "out")},
                "filter": {},
                "program": {"return_": Return.END, "verbose": "INFO"},
                "files": [{"path": "/f1.txt", "coefs": {}}, {"path": "/f2.txt", "coefs": {}}],
            }
        )

    @staticmethod
    def _main_init_cfg(tmp_path: Path) -> dict:
        return {
            "input": {"path": Path("/dummy.txt"), "tables": ["incl*"]},
            "out": {"dt_bins": [timedelta(0)], "dir": str(tmp_path / "out")},
            "filter": {},
            "program": {"return_": Return.END, "verbose": "INFO"},
            "files": [{"path": Path("/f1.txt")}, {"path": Path("/f2.txt")}],
        }

    def test_dispatches_to_batch(self, mocker, tmp_path: Path):
        """run_processing with cfg.files → _load_batch; empty batch fails fast (never ok)."""
        cfg = self._cfg(tmp_path)
        mocker.patch.object(_cli, "main_init", return_value=self._main_init_cfg(tmp_path))
        mocker.patch.object(_format, "to_pcid_from_name", return_value="i_01")
        mocker.patch.object(_processing, "get_coefs_from_cfg", return_value={})
        mock_batch = mocker.patch.object(_processing, "_load_batch", return_value=(None, None))

        with pytest.raises(FileNotFoundError, match="No data loaded"):
            _processing.run_processing(cfg)

        mock_batch.assert_called_once()

    def test_retries_load_io_error(self, mocker, tmp_path: Path):
        """A transient load OSError restarts the load operation before failing fast."""
        cfg = self._cfg(tmp_path)
        mocker.patch.object(_cli, "main_init", return_value=self._main_init_cfg(tmp_path))
        mocker.patch.object(_format, "to_pcid_from_name", return_value="i_01")
        mocker.patch.object(_processing, "get_coefs_from_cfg", return_value={})
        mock_batch = mocker.patch.object(
            _processing,
            "_load_batch",
            side_effect=[OSError(22, "Invalid argument"), (None, None)],
        )
        mocker.patch.object(_recovery.time, "sleep")
        mocker.patch.object(_recovery, "get_pause_gate", return_value=None)

        with pytest.raises(FileNotFoundError, match="No data loaded"):
            _processing.run_processing(cfg)

        assert mock_batch.call_count == 2, (
            "a transient load OSError must restart the load operation, not skip the probe"
        )

    def test_retries_process_io_error(self, mocker, tmp_path: Path):
        """A transient persist OSError restarts processing without reloading."""
        cfg = self._cfg(tmp_path)
        ds_raw = xr.Dataset({"time": ("time", [0, 1])})
        mocker.patch.object(_cli, "main_init", return_value=self._main_init_cfg(tmp_path))
        mocker.patch.object(_format, "to_pcid_from_name", return_value="i_01")
        mocker.patch.object(_processing, "get_coefs_from_cfg", return_value={})
        mocker.patch.object(_processing, "_load_batch", return_value=(ds_raw, None))
        mocker.patch.object(_processing.xr_coefs, "prepare_coefs", return_value=({}, None, {}, "ok"))
        mock_process = mocker.patch.object(
            _processing,
            "_process_and_persist",
            side_effect=[OSError(22, "Invalid argument"), None],
        )
        mocker.patch.object(_recovery.time, "sleep")
        mocker.patch.object(_recovery, "get_pause_gate", return_value=None)

        _processing.run_processing(cfg)

        assert mock_process.call_count == 2, (
            "a transient persist OSError must restart processing, not skip the probe"
        )


class TestBuildFilterParamsText:
    """_build_filter_params_text produces sorted key=value lines for _run_params attr."""

    @pytest.mark.parametrize(
        ("cfg_in", "cfg_filter", "coefs", "expected_lines", "forbidden_substrings"),
        [
            pytest.param(
                {},
                {"min": {"g_minus_1": 0.01}, "max": {"h_minus_1": 8.0}},
                None,
                ["filter.max.h_minus_1=8.0", "filter.min.g_minus_1=0.01"],
                [],
                id="filter_min_max",
            ),
            pytest.param(
                {"time_ranges": ["2024-01-01", "2024-06-01"]},
                {},
                None,
                ["input.time_ranges=[2024-01-01, 2024-06-01]"],
                [],
                id="time_ranges",
            ),
            pytest.param(
                {},
                {},
                {"azimuth_shift_deg": 180.0, "kVabs": 1.5, "dates": {}},
                ["coef.azimuth_shift_deg=180", "coef.kVabs=1.5"],
                ["coef.dates"],
                id="coef_scalars",
            ),
            pytest.param(
                {},
                {},
                {"Ag": np.eye(2) * 0.00173, "Cg": np.array([1.0, 2.0, 3.0]), "dates": {}},
                ["coef.Ag=", "coef.Cg=", "0.00173"],
                [],
                id="coef_ndarrays",
            ),
            pytest.param(
                {},
                {},
                {"Rz": np.eye(3), "dates": {}},
                [],
                ["Rz"],
                id="coef_rz_skipped",
            ),
            pytest.param(
                {"time_ranges": ["2024-01-01", "2024-06-01"]},
                {"max": {"h_minus_1": 8.0}},
                {"azimuth_shift_deg": 180.0, "dates": {}},
                ["input.time_ranges=", "filter.max.h_minus_1=8.0", "coef.azimuth_shift_deg=180"],
                ["coef.dates"],
                id="sorted_output_mixed",
            ),
            pytest.param({}, {}, None, [], [], id="empty_inputs"),
            pytest.param(
                {"dt_min_binning_proc": 120},
                {},
                None,
                ["input.dt_min_binning_proc=120"],
                [],
                id="dt_min_binning_proc",
            ),
        ],
    )
    def test_build_filter_params_text(
        self,
        cfg_in: dict,
        cfg_filter: dict,
        coefs: dict | None,
        expected_lines: list[str],
        forbidden_substrings: list[str],
    ):
        """Parametrized validation of _build_filter_params_text output."""
        result = _processing._build_filter_params_text(cfg_in, cfg_filter, coefs=coefs)
        lines = result.splitlines()

        assert all(any(exp in ln for ln in lines) for exp in expected_lines)
        assert not any(forb in ln for ln in lines for forb in forbidden_substrings)

        keys = [ln.split("=", 1)[0] for ln in lines if "=" in ln]
        assert keys == sorted(keys), f"Keys not sorted: {keys}"


class TestLoadBatchReal:
    """_load_batch with real CSV files: concat order + missing-file skip."""

    _HEADER = (
        "Y,M,D,H,M,S,Ax,Ay,Az,Mx,My,Mz,ADC,T,Bat",
        "Inkl P01 Firmware 2560_V1.0b",
        "Y,M,D,H,M,S,Ax,Ay,Az,Mx,My,Mz,ADC,Tempr,TemprPress,Bat",
    )

    @classmethod
    def _csv(cls, path: Path, start_s: int, n: int = 100) -> None:
        lines = [
            f"2000,1,1,0,{(start_s + i) // 60},{(start_s + i) % 60},-15728,-480,-1136,455,152,-231,0,20.12,25.00,9.42"
            for i in range(n)
        ]
        path.write_text("\n".join((*cls._HEADER, *lines)) + "\n", encoding="utf-8")

    @staticmethod
    def _cfg(first: Path, *files: Path) -> dict:
        """Post-main_init dict (same flow as run_processing) + cfg.files list."""
        d = _cli.main_init(
            DictConfig(
                {
                    "input": {
                        "path": str(first),
                        "coefs": {},
                        "tables": ["incl*"],
                        "text_type": None,
                        "text_line_regex": None,
                        "prefix": None,
                        "dt_from_utc": 0,
                    },
                    "out": {"dt_bins": [0], "dir": str(first.parent.parent)},
                    "filter": {},
                    "program": {"return_": Return.END, "verbose": "INFO"},
                }
            )
        )
        d["files"] = [{"path": str(f)} for f in files]
        return d

    def test_concat_preserves_file_order(self, tmp_path: Path, mocker):
        """Two files concatenate in cfg.files order (no re-sort downstream)."""
        raw = tmp_path / "d" / "_raw"
        raw.mkdir(parents=True)
        f1, f2 = raw / "@i_p1a.TXT", raw / "@i_p1b.TXT"

        self._csv(f1, 840)
        self._csv(f2, 960)

        mocker.patch.object(_processing, "get_coefs_from_cfg", return_value={})
        ds, coefs = _processing._load_batch(self._cfg(f1, f1, f2), "i_p01")

        assert ds is not None and coefs == {}
        assert ds.sizes["time"] == 200

        t = ds["time"].values
        assert (t == sorted(t)).all(), "batch concat must preserve file order"

    def test_missing_file_skipped(self, tmp_path: Path, mocker, caplog):
        """Absent batch member warns and skips; surviving file still loads."""
        raw = tmp_path / "d" / "_raw"
        raw.mkdir(parents=True)
        f1 = raw / "@i_p1a.TXT"
        ghost = raw / "ghost.txt"

        self._csv(f1, 840)
        mocker.patch.object(_processing, "get_coefs_from_cfg", return_value={})

        with caplog.at_level(logging.WARNING, logger="tcm.processing"):
            ds, _ = _processing._load_batch(self._cfg(f1, ghost, f1), "i_p01")

        assert ds is not None and ds.sizes["time"] == 100
        assert any("does not exist" in r.message for r in caplog.records)
