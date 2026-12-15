"""sync_yamls_devmeta_and_hydra — written/kept/broader/no-meta matrix (tcm/scan_probe.py).

Status contract (docs/project_developer_guide/CLI.md §Device-metadata sync):
written = time_ranges filled from info_devices; kept = YAML already covers;
broader = YAML range exceeds metadata (WARNING); None = no metadata / no records.
"""

from __future__ import annotations

import logging

from tcm import config_yaml
import tcm.scan_probe

_STEM = "000101_0014@i_p01"
_CFGS = {"i_p01": [_STEM]}
_META_TR = ["2024-06-13T12:00:00", "2024-06-13T12:00:01"]
_META_ARR = [
    "st1",
    10.0,
    2.0,
    "i_p",
    60.0,
    30.0,
    "2024-06-13 12:00:00",
    "2024-06-13 12:00:01",
    "-",
    "-",
    "note",
]


def _setup(tmp_path, run_input, meta_arr=_META_ARR):
    """(dev_dir, dir_cfgs): info_devices.yaml + one run YAML with *run_input*."""
    import yaml

    (tmp_path / "info_devices.yaml").write_text(yaml.safe_dump({"ip01": meta_arr}), encoding="utf-8")
    dir_cfgs = tmp_path / "cfg_proc" / "run"
    dir_cfgs.mkdir(parents=True)
    yp = dir_cfgs / f"{_STEM}.yaml"
    config_yaml._ry().dump({"input": run_input}, stream=yp)
    return tmp_path, dir_cfgs, yp


def _read_tr(yp):
    with yp.open(encoding="utf-8") as f:
        return (config_yaml._ry(write=False).load(f) or {}).get("input", {}).get("time_ranges")


class TestSyncResult:
    def test_written(self, tmp_path):
        """Missing time_ranges → filled from metadata, status written."""
        dev, dir_cfgs, yp = _setup(tmp_path, {})
        assert tcm.scan_probe.sync_yamls_devmeta_and_hydra(dev, dir_cfgs, _CFGS) == {
            _STEM: {"status": "written", "meta_tr": _META_TR}
        }
        assert _read_tr(yp) == _META_TR

    def test_kept(self, tmp_path):
        """Identical range → kept, YAML untouched."""
        dev, dir_cfgs, yp = _setup(tmp_path, {"time_ranges": list(_META_TR)})
        before = yp.read_bytes()
        assert tcm.scan_probe.sync_yamls_devmeta_and_hydra(dev, dir_cfgs, _CFGS)[_STEM]["status"] == "kept"
        assert yp.read_bytes() == before

    def test_broader_warns(self, tmp_path, caplog):
        """Wider YAML range → broader + WARNING (needs manual review)."""
        wide = ["2024-06-13T11:00:00", "2024-06-13T13:00:00"]
        dev, dir_cfgs, _ = _setup(tmp_path, {"time_ranges": wide})
        with caplog.at_level(logging.WARNING, logger="tcm.scan_probe"):
            res = tcm.scan_probe.sync_yamls_devmeta_and_hydra(dev, dir_cfgs, _CFGS)
        assert res[_STEM]["status"] == "broader"
        assert res[_STEM]["existing_tr"] == wide
        assert any("broader than in metadata" in r.message for r in caplog.records)

    def test_partial_end_filled(self, tmp_path):
        """Half-open YAML ([start] only) → end filled from metadata."""
        dev, dir_cfgs, yp = _setup(tmp_path, {"time_ranges": [_META_TR[0]]})
        assert tcm.scan_probe.sync_yamls_devmeta_and_hydra(dev, dir_cfgs, _CFGS)[_STEM]["status"] == "written"
        assert _read_tr(yp) == _META_TR

    def test_unknown_pcid_skipped(self, tmp_path):
        """Probe absent from metadata → no entry, no crash."""
        dev, dir_cfgs, _ = _setup(tmp_path, {})
        assert tcm.scan_probe.sync_yamls_devmeta_and_hydra(dev, dir_cfgs, {"i_p02": ["x@i_p02"]}) is None


class TestSyncNoMeta:
    def test_missing_file_returns_none(self, tmp_path):
        """No info_devices in parents → None (EAFP DEBUG, never hidden)."""
        dir_cfgs = tmp_path / "cfg_proc" / "run"
        dir_cfgs.mkdir(parents=True)
        assert tcm.scan_probe.sync_yamls_devmeta_and_hydra(tmp_path, dir_cfgs, _CFGS) is None

    def test_malformed_yaml_returns_none(self, tmp_path, mocker, caplog):
        """Unparseable metadata → WARNING + None (sync skipped, pipeline continues)."""
        from tcm import metadata as _metadata

        dev, dir_cfgs, _ = _setup(tmp_path, {})
        mocker.patch.object(_metadata, "load_file_meta", side_effect=ValueError("tab character"))
        with caplog.at_level(logging.WARNING, logger="tcm.scan_probe"):
            assert tcm.scan_probe.sync_yamls_devmeta_and_hydra(dev, dir_cfgs, _CFGS) is None
        assert any("skipping time_ranges sync" in r.message for r in caplog.records)
