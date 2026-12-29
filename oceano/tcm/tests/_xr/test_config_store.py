"""Tests for tcm/config/__init__.py — ConfigStore registration and Config dataclass."""

from __future__ import annotations

import os

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig

import tcm.config  # noqa: F401 — triggers ConfigStore registration
from tcm.config import Config, ConfigRaw

_CONFIG_YAML = (
    "defaults:\n"
    "  - raw: base\n"
    "  - coefficients: base\n"
    "  - processing: base\n"
    "  - write: base\n"
    "  - control: base\n"
    "  - _self_\n"
)


@pytest.fixture()
def cfg_dir(tmp_path):
    """Temp dir with cfg_proc/config.yaml ready for Hydra compose."""
    d = tmp_path / "cfg_proc"
    d.mkdir()
    (d / "config.yaml").write_text(_CONFIG_YAML)
    return d


def _compose_with(cfg_dir, overrides=None):
    """Compose config from cfg_dir, restoring CWD after."""
    old_cwd = os.getcwd()
    try:
        os.chdir(str(cfg_dir.parent))
        with initialize_config_dir(config_dir=str(cfg_dir), version_base="1.3"):
            return compose(config_name="config", overrides=overrides or [])
    finally:
        os.chdir(old_cwd)


class TestConfigStore:
    """ConfigStore has all required groups registered."""

    @pytest.mark.parametrize(
        "group",
        [
            pytest.param("raw", id="raw"),
            pytest.param("coefficients", id="coefficients"),
            pytest.param("processing", id="processing"),
            pytest.param("write", id="write"),
            pytest.param("control", id="control"),
            pytest.param("extensions/calibration", id="extensions-calibration"),
            pytest.param("extensions/spectrum", id="extensions-spectrum"),
        ],
    )
    def test_config_store_registers_group(self, group):
        """Every stage group (and the linked documents) has a ConfigStore entry."""
        node = ConfigStore.instance().repo
        for part in group.split("/"):
            assert part in node, f"ConfigStore missing group '{group}' at part '{part}'"
            node = node[part]

    def test_config_defaults_compose(self, cfg_dir):
        """compose(config_name='config') produces valid DictConfig with all groups."""
        cfg = _compose_with(cfg_dir)
        assert isinstance(cfg, DictConfig)
        assert {"raw", "coefficients", "processing", "write", "control"} <= cfg.keys()

    def test_config_override_dt_bins(self, cfg_dir):
        """CLI override processing.binning.dt_bins=[0,600] is reflected in composed config."""
        cfg = _compose_with(cfg_dir, overrides=["processing.binning.dt_bins=[0,600]"])
        assert cfg.processing.binning.dt_bins == [0, 600], (
            f"Override not reflected: expected [0, 600], got {cfg.processing.binning.dt_bins}"
        )


class TestConfigDataclass:
    """Config dataclass has correct field types and defaults."""

    @pytest.mark.parametrize(
        "cls,required_fields",
        [
            pytest.param(
                Config,
                ("raw", "coefficients", "processing", "write", "control", "defaults"),
                id="Config",
            ),
            pytest.param(ConfigRaw, ("path", "tables", "time_ranges", "time_correction", "save"), id="ConfigRaw"),
        ],
    )
    def test_has_required_fields(self, cls, required_fields):
        """Dataclass has all required fields."""
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        assert set(required_fields) <= field_names
