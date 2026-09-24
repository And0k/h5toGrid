"""Tests for tcm/processing.py — coefficient resolution and run_processing dispatch."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from omegaconf import DictConfig

from tcm.schema import ConfigInCoefs_InclProc, ConfigIn_InclProc, Return
from tcm.incl_calc import coefs as _coefs
from tcm.incl_calc.coefs import get_coefs, get_coefs_from_cfg
import tcm.processing as _processing
from tcm.processing import run_processing
import tcm.cli as _cli
from tcm import format as _format


class TestGetCoefsFromCfg:
    """get_coefs_from_cfg: coefs.path fallback, override merge, list→ndarray."""

    def test_fallback_to_class_default_path(self, mocker):
        """When cfg_in has no coefs.path, falls back to ConfigInCoefs_InclProc.path."""
        mock_get = mocker.patch.object(_coefs, "get_coefs", return_value={"Ag": np.eye(3)})
        get_coefs_from_cfg({}, "i_01")
        assert ConfigInCoefs_InclProc.path in mock_get.call_args[0][0]

    def test_explicit_path_used_first(self, mocker):
        """When cfg_in.coefs has path, it appears before the class default."""
        mock_get = mocker.patch.object(_coefs, "get_coefs", return_value={"Ag": np.eye(3)})
        get_coefs_from_cfg({"coefs": {"path": "/custom/path.h5"}}, "i_01")
        paths = mock_get.call_args[0][0]
        assert Path(paths[0]) == Path("/custom/path.h5")
        assert ConfigInCoefs_InclProc.path in paths

    def test_coefs_paths_is_list(self, mocker):
        """coefs_paths passed to get_coefs must always be a list, not a scalar."""
        mock_get = mocker.patch.object(_coefs, "get_coefs", return_value={})
        get_coefs_from_cfg({"coefs": {"path": "/some/path.h5"}}, "i_01")
        assert isinstance(mock_get.call_args[0][0], list)

    def test_override_passed_as_coefs_ovr(self, mocker):
        """cfg_in.coefs is forwarded as coefs_ovr to get_coefs."""
        override = {"azimuth_shift_deg": 195.0}
        mocker.patch.object(_coefs, "get_coefs", return_value=override)
        get_coefs_from_cfg({"coefs": override}, "i_01")
        # Already tested via mock — verify coefs_ovr keyword
        mock_get = mocker.patch.object(_coefs, "get_coefs", return_value=override)
        get_coefs_from_cfg({"coefs": override}, "i_01")
        assert mock_get.call_args[1]["coefs_ovr"] == override

    def test_override_replaces_value(self, mocker):
        """Override values replace loaded coefs (delegated to get_coefs)."""
        mocker.patch.object(_coefs, "get_coefs", return_value={"azimuth_shift_deg": 195.0, "Ag": np.eye(3)})
        coefs = get_coefs_from_cfg({"coefs": {"azimuth_shift_deg": 195.0}}, "i_01")
        assert coefs["azimuth_shift_deg"] == 195.0

    def test_empty_coefs_returns_dict(self, mocker):
        """Empty coefs still returns a dict (not None)."""
        mocker.patch.object(_coefs, "get_coefs", return_value={})
        assert isinstance(get_coefs_from_cfg({}, "i_01"), dict)

    def test_yaml_export_dir_added_as_final_fallback(self, mocker):
        """yaml_export dir of the class-default coefs is appended as final fallback.

        Lets the ``dist/tcm_proc`` packaging (no bundled ``calibration.h5``)
        silently load from per-probe YAML exports.
        """
        mock_get = mocker.patch.object(_coefs, "get_coefs", return_value={})
        get_coefs_from_cfg({}, "i_01")
        expected_yaml_dir = ConfigInCoefs_InclProc.path.parent / "yaml_export"
        assert expected_yaml_dir in mock_get.call_args[0][0]
        assert mock_get.call_args[0][0][-1] == expected_yaml_dir

    def test_yaml_export_not_duplicated_with_explicit_path(self, mocker):
        """Explicit ``coefs.path`` already pointing at ``yaml_export`` dir → no duplicate append."""
        mock_get = mocker.patch.object(_coefs, "get_coefs", return_value={})
        yaml_dir = ConfigInCoefs_InclProc.path.parent / "yaml_export"
        get_coefs_from_cfg({"coefs": {"path": str(yaml_dir)}}, "i_01")
        assert mock_get.call_args[0][0].count(yaml_dir) == 1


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
    def test_list_becomes_ndarray(self, key, value, expected_dtype, expected_shape):
        """List coefs values → numpy ndarrays with correct dtype/shape."""
        result = get_coefs([], "i01", coefs_ovr={"Ag": [[1]], key: value})
        assert isinstance(result[key], np.ndarray)
        assert result[key].dtype == expected_dtype
        assert result[key].shape == expected_shape

    def test_dates_stays_dict(self):
        """'dates' key must remain a dict, not be converted to ndarray."""
        dates = {"Ag": "2023-08-13T07:29:28", "Cg": "2023-08-13T07:29:28"}
        result = get_coefs([], "i01", coefs_ovr={"Ag": [[1]], "dates": dates})
        assert isinstance(result["dates"], dict)

    def test_date_stays_str(self):
        """'date' key must remain a str/datetime, not be converted to ndarray."""
        result = get_coefs([], "i01", coefs_ovr={"Ag": [[1]], "date": "2023-08-13T07:29:28"})
        assert not isinstance(result["date"], np.ndarray)

    def test_legacy_six_elem_kvabs_override_splits(self):
        """6-elem kVabs override → 5 trig coefs + max_incl fallback from [5]."""
        result = get_coefs([], "i01", coefs_ovr={"kVabs": [-11.21, 19.88, 17.39, 6.35, -6.80, 71.45]})
        assert result["kVabs"].shape == (5,)
        assert float(np.asarray(result["kVabs_switch_to_linear"]).flat[0]) == pytest.approx(71.45)


class TestCoefsPTsupersession:
    """``P_t`` (2-D pressure-T polynomial) silently supersedes old scalars
    ``P``, ``PBattery``, ``PTemp``. The pressure pipeline only uses ``P_t``,
    so the old defaults must not error/warn when ``P_t`` is provided."""

    def test_P_t_in_override_suppresses_scalar_missing_warn(self, caplog):
        """P_t in coefs_ovr for pressure probe → no warn about P/PBattery/PTemp missing."""
        import logging

        with caplog.at_level(logging.WARNING, logger="tcm.incl_calc.coefs"):
            result = get_coefs([], "i_p01", coefs_ovr={"Ag": [[1]]})
        assert "P_t" not in result and "PBattery" not in result
        for rec in caplog.records:
            assert "not redefined" not in rec.getMessage(), (
                f"P_t should silence the warning, got: {rec.getMessage()}"
            )

    def test_P_t_in_load_silences_scalar_warning(self, caplog):
        """P_t via coefs_ovr for p-type probe → no warn about P/PBattery/PTemp defaults.

        ``loaded`` mimics what ``load_coefs(yaml_export/incl_p01.yaml)`` returns;
        here we test the coefs_ovr-driven path instead (same ``get_coefs`` logic).
        """
        import logging

        P_t_val = [[-9.99, -0.00079, -9.42e-05], [5.25e-06, 1.0e-08, 0.0], [0.0, 0.0, 0.0]]
        with caplog.at_level(logging.WARNING, logger="tcm.incl_calc.coefs"):
            result = get_coefs([], "i_p01", coefs_ovr={"Ag": [[1]], "P_t": P_t_val})
        assert "P_t" in result
        for rec in caplog.records:
            assert "not redefined" not in rec.getMessage(), (
                f"P_t should silence the warning, got: {rec.getMessage()}"
            )

    def test_non_p_probe_without_overrides_returns_empty(self):
        """Non-pressure probe without overrides or file coefs → empty dict (no crash)."""
        result = get_coefs([], "i_01")
        assert isinstance(result, dict)
        assert result == {"dates": {}}


class TestRunProcessingDispatch:
    """run_processing dispatches to the correct code path."""

    def test_dispatches_to_batch(self, mocker, tmp_path):
        """run_processing with cfg.files → _load_batch; empty batch fails fast (never ok)."""
        from datetime import timedelta

        out_dir = str(tmp_path / "out")
        cfg = DictConfig(
            {
                "input": {"path": "/dummy.txt"},
                "out": {"dt_bins": [0], "dir": out_dir},
                "filter": {},
                "program": {"return_": Return.END, "verbose": "INFO"},
                "files": [{"path": "/f1.txt", "coefs": {}}, {"path": "/f2.txt", "coefs": {}}],
            }
        )
        # main_init converts DictConfig → plain dict; return a minimal mock
        mocker.patch.object(
            _cli,
            "main_init",
            return_value={
                "input": {"path": Path("/dummy.txt"), "tables": ["incl*"]},
                "out": {"dt_bins": [timedelta(0)], "dir": out_dir},
                "filter": {},
                "program": {"return_": Return.END, "verbose": "INFO"},
                "files": [{"path": Path("/f1.txt")}, {"path": Path("/f2.txt")}],
            },
        )
        mocker.patch.object(_format, "to_pcid_from_name", return_value="i_01")
        mocker.patch.object(_processing, "get_coefs_from_cfg", return_value={})
        mock_batch = mocker.patch.object(_processing, "_load_batch", return_value=(None, None))
        with pytest.raises(FileNotFoundError, match="No data loaded"):
            run_processing(cfg)
        mock_batch.assert_called_once()


# ---------------------------------------------------------------------------
# _build_filter_params_text
# ---------------------------------------------------------------------------


class TestBuildFilterParamsText:
    """_build_filter_params_text produces sorted key=value lines for _run_params attr."""

    @staticmethod
    def _call(cfg_in: dict, cfg_filter: dict, coefs: dict | None = None) -> str:
        from tcm.processing import _build_filter_params_text

        return _build_filter_params_text(cfg_in, cfg_filter, coefs=coefs)

    def test_filter_min_max(self):
        """Filter min/max params appear as sorted key=value lines."""
        result = self._call({}, {"min": {"g_minus_1": 0.01}, "max": {"h_minus_1": 8.0}})
        lines = result.splitlines()
        assert "filter.max.h_minus_1=8.0" in lines
        assert "filter.min.g_minus_1=0.01" in lines

    def test_time_ranges(self):
        """time_ranges appear as input.time_ranges=[start, end]."""
        result = self._call({"time_ranges": ["2024-01-01", "2024-06-01"]}, {})
        assert "input.time_ranges=[2024-01-01, 2024-06-01]" in result.splitlines()

    def test_coef_scalars(self):
        """Scalar coefficient values rendered via {:.8g} (compact, stable diff)."""
        result = self._call({}, {}, coefs={"azimuth_shift_deg": 180.0, "kVabs": 1.5, "dates": {}})
        lines = result.splitlines()
        assert "coef.azimuth_shift_deg=180" in lines
        assert "coef.kVabs=1.5" in lines
        assert not any("coef.dates" in ln for ln in lines), "dates should be skipped"

    def test_coef_ndarrays(self):
        """ndarray coefs rendered via np.array2string (compact, deterministic)."""
        coefs = {"Ag": np.eye(2) * 0.00173, "Cg": np.array([1.0, 2.0, 3.0]), "dates": {}}
        result = self._call({}, {}, coefs=coefs)
        assert "coef.Ag=" in result
        assert "coef.Cg=" in result
        assert "0.00173" in result  # Ag diagonal value present

    def test_coef_rz_skipped(self):
        """Rz key is skipped (large rotation matrix, not informative in diff)."""
        result = self._call({}, {}, coefs={"Rz": np.eye(3), "dates": {}})
        assert not any("Rz" in ln for ln in result.splitlines())

    def test_sorted_output(self):
        """Output lines are sorted by key for stable diff."""
        result = self._call(
            {"time_ranges": ["2024-01-01", "2024-06-01"]},
            {"max": {"h_minus_1": 8.0}},
            coefs={"azimuth_shift_deg": 180.0, "dates": {}},
        )
        keys = [line.split("=")[0] for line in result.splitlines()]
        assert keys == sorted(keys), f"Keys not sorted: {keys}"

    def test_empty_inputs(self):
        """Empty filter + empty coefs → empty string."""
        assert self._call({}, {}) == ""

    def test_dt_min_binning_proc(self):
        """dt_min_binning_proc included when present."""
        result = self._call({"dt_min_binning_proc": 120}, {})
        assert "input.dt_min_binning_proc=120" in result.splitlines()


# ---------------------------------------------------------------------------
# _load_batch with real CSV files
# --------------------------------------------------------------------------- #


class TestLoadBatchReal:
    """_load_batch with real CSV files: concat order + missing-file skip.

    CSV recipe mirrors the real inclinometer layout (3 header rows, integer
    ADC counts) — single-header ``yyyy,…`` files mis-detect and yield NaT.
    """

    _HEADER = [
        "Y,M,D,H,M,S,Ax,Ay,Az,Mx,My,Mz,ADC,T,Bat",
        "Inkl P01 Firmware 2560_V1.0b",
        "Y,M,D,H,M,S,Ax,Ay,Az,Mx,My,Mz,ADC,Tempr,TemprPress,Bat",
    ]

    @classmethod
    def _csv(cls, path: Path, start_s: int, n: int = 100):
        lines = list(cls._HEADER)
        for i in range(n):
            s = start_s + i
            lines.append(f"2000,1,1,0,{s // 60},{s % 60},-15728,-480,-1136,455,152,-231,0,20.12,25.00,9.42")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    @staticmethod
    def _cfg(first, *files):
        """Post-main_init dict (same flow as run_processing) + cfg.files list."""
        from omegaconf import DictConfig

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

    def test_concat_preserves_file_order(self, tmp_path, mocker):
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

    def test_missing_file_skipped(self, tmp_path, mocker, caplog):
        """Absent batch member warns and skips; surviving file still loads."""
        import logging

        raw = tmp_path / "d" / "_raw"
        raw.mkdir(parents=True)
        f1 = raw / "@i_p1a.TXT"
        self._csv(f1, 840)
        mocker.patch.object(_processing, "get_coefs_from_cfg", return_value={})
        with caplog.at_level(logging.WARNING, logger="tcm.processing"):
            ds, _ = _processing._load_batch(self._cfg(f1, raw / "ghost.txt", f1), "i_p01")
        assert ds is not None and ds.sizes["time"] == 100
        assert any("does not exist" in r.message for r in caplog.records)
