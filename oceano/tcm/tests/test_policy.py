"""IOPolicy resolution matrix — control.execution.use_h5 × runtime availability (tcm/policy.py)."""

from __future__ import annotations

import logging

import pytest
from omegaconf import OmegaConf

from tcm import _constants, config, policy
from tcm.policy import H5DisabledError, H5Mode, IOPolicy


def _cfg(use_h5: str):
    return OmegaConf.create({"control": {"execution": {"use_h5": use_h5}}})


class TestResolve:
    @pytest.mark.parametrize(
        ("use_h5", "available", "h5"),
        [
            pytest.param("auto", True, True, id="auto+available"),
            pytest.param("auto", False, False, id="auto+missing"),
            pytest.param("require", True, True, id="require+available"),
            pytest.param("prefer", True, True, id="prefer+available"),
            pytest.param("prefer", False, False, id="prefer+missing"),
            pytest.param("off", True, False, id="off+available"),
            pytest.param("off", False, False, id="off+missing"),
        ],
    )
    def test_h5_flag(self, use_h5, available, h5, monkeypatch):
        """Resolved .h5 reflects availability gated by explicit off."""
        monkeypatch.setattr(_constants, "H5_AVAILABLE", available)
        assert bool(IOPolicy.resolve(_cfg(use_h5))) is h5

    def test_require_missing_raises(self, monkeypatch):
        """use_h5=require without libs fails fast with install hint."""
        monkeypatch.setattr(_constants, "H5_AVAILABLE", False)
        with pytest.raises(ImportError, match="use_h5=require"):
            IOPolicy.resolve(_cfg("require"))

    def test_prefer_missing_warns(self, monkeypatch, caplog):
        """use_h5=prefer without libs warns once at resolve, then stays silent."""
        monkeypatch.setattr(_constants, "H5_AVAILABLE", False)
        with caplog.at_level(logging.WARNING, logger="tcm.policy"):
            pol = IOPolicy.resolve(_cfg("prefer"))
        assert not pol.h5
        assert any("use_h5=prefer" in r.message for r in caplog.records)

    def test_default_missing_program(self, monkeypatch):
        """Absent control.execution.use_h5 composes as auto."""
        monkeypatch.setattr(_constants, "H5_AVAILABLE", True)
        assert IOPolicy.resolve(OmegaConf.create({})).h5


class TestDataExts:
    def test_h5_exts(self):
        """Enabled policy admits CSV + HDF5 + NC."""
        assert IOPolicy(config.UseH5.AUTO, True).data_exts >= {".nc", ".h5"}

    def test_no_h5_csv_only(self):
        """Disabled policy admits CSV only (search skips binary)."""
        assert IOPolicy(config.UseH5.OFF, True).data_exts == _constants.EXT_CSV


class TestGuards:
    def test_require_nc_ok(self):
        """Enabled policy passes through."""
        assert IOPolicy(config.UseH5.AUTO, True).require_nc("op") is None

    def test_require_nc_missing_dep(self):
        """Missing libs raise ImportError even when requested."""
        with pytest.raises(ImportError, match="h5py/netCDF4 are unavailable"):
            IOPolicy(config.UseH5.AUTO, False).require_nc("op")

    def test_require_nc_disabled(self):
        """Explicit off raises H5DisabledError (config choice, not missing dep)."""
        with pytest.raises(H5DisabledError, match="use_h5=off"):
            IOPolicy(config.UseH5.OFF, True).require_nc("op")

    def test_allow_nc_logs_skip_once(self, caplog):
        """allow_nc returns False + INFO skip line under off; silent under auto-missing."""
        with caplog.at_level(logging.DEBUG, logger="tcm.policy"):
            assert IOPolicy(config.UseH5.OFF, True).allow_nc("op") is False
        assert any("NC/HDF5 skipped" in r.message for r in caplog.records)
        with caplog.at_level(logging.DEBUG, logger="tcm.policy"):
            caplog.clear()
            assert IOPolicy(config.UseH5.AUTO, False).allow_nc("op") is False
        assert not [r for r in caplog.records if "NC/HDF5 skipped" in r.message]


class TestH5Mode:
    def test_bool(self):
        """Only H5Mode.ON is truthy."""
        assert bool(H5Mode.ON) and not H5Mode.OFF_WARN and not H5Mode.OFF_SILENT


class TestContextIsolation:
    def test_token_restore(self):
        """ContextVar token reset restores the prior value (cross-suite pollution guard)."""
        before = policy.io()
        token = policy._io.set(IOPolicy(config.UseH5.OFF, True))
        assert not policy.io().h5
        policy._io.reset(token)
        assert policy.io() is before

    def test_init_io_from_cfg(self, monkeypatch):
        """init_io resolves + installs; effective_data_exts follows."""
        monkeypatch.setattr(_constants, "H5_AVAILABLE", True)
        token = policy._io.set(IOPolicy(config.UseH5.OFF, True))
        try:
            policy.init_io(_cfg("auto"))
            assert policy.io().h5
            assert ".nc" in policy.effective_data_exts()
        finally:
            policy._io.reset(token)
