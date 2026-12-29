"""Tests for the unified stage config model (tcm/config) — ownership and defaults.

Covers: stage order, field ownership between the ``raw`` group / ``raw.time_correction``
and ``processing.nan_out``, removed legacy sections, the default table pattern,
and ``gen_metadata`` tolerating a partially populated config.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from omegaconf import DictConfig

from tcm import _constants, config
from tcm.config_yaml import gen_metadata


class TestStageOrder:
    def test_config_fields_follow_pipeline_order(self):
        """Config sections follow Raw → Coefficients → Processing → Write → Control."""
        names = [f.name for f in config.Config.__dataclass_fields__.values() if f.name != "defaults"]
        assert names == ["raw", "coefficients", "processing", "write", "control"], (
            f"stage spine must follow pipeline order, got {names}"
        )

    @pytest.mark.parametrize(
        "name",
        [
            pytest.param("input", id="input"),
            pytest.param("out", id="out"),
            pytest.param("filter", id="filter"),
            pytest.param("program", id="program"),
            pytest.param("proc", id="proc"),
        ],
    )
    def test_legacy_sections_removed(self, name):
        """The flat pre-unification sections leave the model entirely."""
        assert name not in config.Config.__dataclass_fields__, f"legacy section {name!r} must be removed"


class TestFieldOwnership:
    @pytest.mark.parametrize(
        ("owner", "field_name"),
        [
            pytest.param("raw", "min", id="raw-drop-min"),
            pytest.param("raw", "max", id="raw-drop-max"),
            pytest.param("time_correction", "dt_from_utc", id="dt-from-utc"),
            pytest.param("time_correction", "mode", id="corr-time-mode"),
            pytest.param("time_correction", "outlier_threshold_s", id="outlier-threshold"),
            pytest.param("time_correction", "dt_interp_between", id="dt-interp-between"),
            pytest.param("time_correction", "fs_rounding", id="fs-rounding"),
        ],
    )
    def test_raw_owner_is_unique(self, owner, field_name):
        """Each raw-stage field belongs to exactly one of the raw group / time_correction."""
        raw = config.ConfigRaw()
        sections = {"raw": raw, "time_correction": raw.time_correction}
        assert hasattr(sections[owner], field_name), f"raw.{owner} must own {field_name!r}"
        for name, section in sections.items():
            if name != owner:
                assert not hasattr(section, field_name), f"{field_name!r} duplicated in raw.{name}"

    def test_min_max_owned_by_both_stages(self):
        """Raw DROP and process NaN-out are distinct owners of the min/max pairs."""
        assert config.ConfigRaw().min == {} and config.ConfigRaw().max == {}
        assert config.NanOutConfig().min == {} and config.NanOutConfig().max


class TestDefaultTablesPattern:
    """Verify that the default ``raw.tables`` pattern matches common table naming conventions.

    Both HDF5 (``incl.05``) and NC (``incl_p05``) naming must be discoverable
    by the default pattern.  Patterns use glob semantics via
    :func:`csv_load._glob_to_regex` (same rules as text-file search).
    """

    def test_default_tables_pattern(self):
        """Default tables pattern is incl* (glob — matches both dot and underscore)."""
        cfg = config.ConfigRaw()
        assert cfg.tables == ["incl*"], f"Default tables pattern should be ['incl*'], got {cfg.tables}"

    @pytest.mark.parametrize(
        ("table_name", "should_match"),
        [
            pytest.param("incl.05", True, id="hdf5-dot"),
            pytest.param("incl.06", True, id="hdf5-dot-06"),
            pytest.param("incl_p05", True, id="nc-underscore"),
            pytest.param("incl_p06", True, id="nc-underscore-06"),
            pytest.param("pressure.01", False, id="other-table"),
        ],
    )
    def test_default_pattern_matches_both_conventions(self, table_name, should_match):
        """Default incl* matches both HDF5 (dot) and NC (underscore) via _glob_to_regex."""
        import re

        from tcm.csv_load import _glob_to_regex

        pattern = config.ConfigRaw().tables[0]
        regex = re.compile(_glob_to_regex(pattern))
        matches = regex.fullmatch(table_name) is not None
        if should_match:
            assert matches, f"Pattern {pattern!r} (regex {regex.pattern!r}) should match {table_name!r}"
        else:
            assert not matches, f"Pattern {pattern!r} should NOT match {table_name!r}"


class TestGenMetadataPartialConfig:
    """gen_metadata reads only the new model paths and tolerates absent sections."""

    def test_partial_config_raises_no_config_key_error(self, tmp_path):
        """A config with only raw.path present must not crash on a missing section."""
        cfg = DictConfig({"raw": {"path": str(tmp_path / "ghost")}})
        try:
            list(gen_metadata(cfg, []))
        except FileNotFoundError:
            pass  # expected — no files; the important thing is no config-key error
        except Exception as exc:
            pytest.fail(f"gen_metadata crashed on a partially populated config: {exc!r}")

    @pytest.mark.skipif(not _constants.NC4_AVAILABLE, reason="h5netcdf unavailable")
    def test_gen_metadata_survives_missing_binning(self, tmp_path):
        """gen_metadata yields a probe config even when processing.binning is empty."""

        # Create a minimal NC file with an incl table group so discovery succeeds
        nc_path = tmp_path / "test.nc"
        time = pd.date_range("2024-01-01", periods=10, freq="s")
        ds = xr.Dataset(
            {"Ax": ("time", np.zeros(10)), "Ay": ("time", np.ones(10))},
            coords={"time": time},
        )
        ds.to_netcdf(nc_path, group="incl_p05", engine=_constants.nc_engine)

        cfg = DictConfig(
            {
                "raw": {"path": str(nc_path), "tables": ["incl*"]},
                "processing": {"binning": {}},  # no dt_bins pinned
            }
        )
        results = list(gen_metadata(cfg, [nc_path]))
        assert results, "gen_metadata should yield at least one probe config"
