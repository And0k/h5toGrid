"""Binary config generation and shared NC metadata regression tests."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import tcm.scan_probe

import h5py
import numpy as np
import yaml

from meta_finder import binary_processor as _binary_processor
from tcm import _constants, config_yaml
from tcm._xr import coefs as _xr_coefs
from tcm.csv_load import search_csv_files

_START = datetime(2024, 6, 13, 12, 0, tzinfo=timezone.utc)
_END = datetime(2024, 6, 13, 12, 30, tzinfo=timezone.utc)
_START_CF = (_START - datetime(1970, 1, 1, tzinfo=timezone.utc)).total_seconds()
_END_CF = (_END - datetime(1970, 1, 1, tzinfo=timezone.utc)).total_seconds()
_UNITS = "seconds since 1970-01-01 00:00:00"


def _write_nc(path: Path, group: str, coef_date: str = "2024-06-13T12:00:00") -> None:
    """Write a minimal TCM-shaped NC group with CF time and a coef date."""
    with h5py.File(path, "w") as handle:
        grp = handle.create_group(group)
        time = grp.create_dataset("time", data=np.array([_START_CF, _END_CF], dtype="f8"))
        time.attrs["units"] = _UNITS
        coef = grp.create_group("coef")
        coef.attrs["date"] = coef_date


def _binary_cfg(path: Path) -> dict:
    """Minimal top-level config accepted by direct binary generation."""
    return {
        "input": {
            "path": path,
            "tables": ["incl*"],
            "coefs": {"path": None},
            "corr_time_mode": True,
        },
        "out": {"dt_bins": [0], "table": ""},
        "filter": {},
    }


def test_binary_generation_supplies_time_ranges_and_stable_sync(tmp_path, monkeypatch):
    """Direct NC generation supplies date-prefixed configs that sync leaves alone."""
    raw_dir = tmp_path / _constants.RAW_DIR_NAME
    raw_dir.mkdir()
    nc_path = raw_dir / "260624.proc_noAvg.nc"
    _write_nc(nc_path, "incl_p01")
    monkeypatch.setattr(
        config_yaml, "get_coefs_from_cfg", lambda _cfg_in, _pcid: {"date": "2024-06-13T12:00:00"}
    )

    generated = list(config_yaml.gen_metadata(_binary_cfg(nc_path), [nc_path]))
    assert generated, "direct NC generation should yield one probe config"
    cfg1, (_, pcid, _) = generated[0]
    assert cfg1["input"]["time_ranges"] == ["2024-06-13T12:00:00", "2024-06-13T12:30:00"], (
        "shared binary edges must populate input.time_ranges"
    )

    config_yaml.save_config_to_yaml(_binary_cfg(nc_path), [nc_path])
    run_dir = raw_dir / "cfg_proc" / "run"
    yaml_files = list(run_dir.glob("*.yaml"))
    assert len(yaml_files) == 1, "one NC source must generate one dated run config"
    assert yaml_files[0].name == "240613_1200@i_p01.yaml", "time_ranges must supply the date prefix"
    before = yaml_files[0].read_bytes()

    metadata_row = [
        "st1",
        10.0,
        2.0,
        "i_p",
        60.0,
        30.0,
        "2024-06-13 12:00:00",
        "2024-06-13 12:30:00",
        "-",
        "-",
        "note",
    ]
    (raw_dir / "info_devices.yaml").write_text(yaml.safe_dump({"ip01": metadata_row}))
    result = tcm.scan_probe.sync_yamls_devmeta_and_hydra(raw_dir, run_dir, {pcid: [yaml_files[0].stem]})
    assert result[yaml_files[0].stem]["status"] == "kept", (
        "generated configs with both edges must not be rewritten"
    )
    assert yaml_files[0].read_bytes() == before, "kept sync must leave the generated YAML byte-identical"
    assert list(run_dir.glob("*.bak")) == [], "kept sync must not create a backup"


def test_nc_coef_date_uses_shared_binary_reader(tmp_path, monkeypatch):
    """NC coef loading delegates date resolution to the shared binary reader."""
    nc_path = tmp_path / "same.raw.nc"
    _write_nc(nc_path, "incl_p01", coef_date="2024-06-13T12:00:00")
    seen = {}

    def _fake_date(path, table):
        seen["path"], seen["table"] = Path(path), table
        return "2024-06-13T12:00:00"

    monkeypatch.setattr(_binary_processor, "extract_coef_date_from_binary", _fake_date)

    coefs = _xr_coefs.load_coefs_from_nc(nc_path, "incl_p01")

    assert coefs is not None and coefs["date"] == "2024-06-13T12:00:00", (
        "shared NC date resolution must populate coefs['date']"
    )
    assert (seen["path"], seen["table"]) == (nc_path, "incl_p01"), (
        "NC coef loading must call the shared reader with the source path and table"
    )


def test_recursive_scan_returns_nc_sources(tmp_path):
    """The default recursive TCM pattern matches NC files through the .txt retry."""
    raw_dir = tmp_path / _constants.RAW_DIR_NAME
    raw_dir.mkdir()
    nc_path = raw_dir / "@i_01.nc"
    nc_path.touch()

    found = search_csv_files(raw_dir)

    assert ("i", 1) in found, "recursive scan must return NC sources"
    assert nc_path in found[("i", 1)], "the discovered NC source must preserve its .nc suffix"
