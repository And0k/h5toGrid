"""Smoke tests for the normally imported Veusz drawer modules.

These modules execute Veusz commands at import time, so they cannot be imported in a
plain interpreter unless ``vsz_ctx`` has been bridged and the loader inputs published.
The tests below reproduce that minimal environment and assert that the import (and the
configuration module's top-level run) completes without ``NameError``.
"""

import importlib
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import veusz_helpers.common.vsz_ctx as vsz_ctx


COMMON = Path(vsz_ctx.__file__).parent


def _mocks_for(*paths: Path) -> dict[str, Mock]:
    names: set[str] = set(vsz_ctx.BUILTINS)
    for path in paths:
        names.update(re.findall(r"\b([A-Z][A-Za-z0-9_]*)\s*\(", path.read_text(encoding="utf-8")))
    return {name: Mock(name=name) for name in names}


@pytest.fixture
def bridged_inputs(monkeypatch):
    paths = [
        COMMON / "vsz_drawer_cfg.py",
        COMMON / "vsz_drawer.py",
        COMMON / "vsz_drawer_2d.py",
    ]
    mocks = _mocks_for(*paths)
    vsz_ctx.veusz_bridge(mocks, warn_missing=False)

    cfg = SimpleNamespace(
        bins={"": 2, "bin_": 600},
        bins_w={"": 2},
        b_one_table=False,
        fpix=lambda x: x,
        fpix_is_identity=True,
        disp_time_range=np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[s]"),
        db=Path("x.proc.nc"),
        bin0name="",
        bin_burst_name="",
        t_name="t_s",
        t_orig_name="time",
        t_orig_units="s",
        t_mul="",
        group_data="/",
    )
    ids = SimpleNamespace(i=["_i01"], ip=[], p=[], w=[], order=["_i01"])
    cus = vsz_ctx.Custom()
    cus.DISPdevices_info = {}
    cus.USE_bursts = set()
    stats = {"wind": {"max_abs": 5, "mean_uv": 1 + 2j}}
    for name in ("vsz_drawer_cfg", "vsz_drawer", "vsz_drawer_2d"):
        monkeypatch.delitem(__import__("sys").modules, f"veusz_helpers.common.{name}", raising=False)

    vsz_ctx.cfg = cfg
    vsz_ctx.ids = ids
    vsz_ctx.cus = cus
    vsz_ctx.stats = stats
    vsz_ctx.device_wind = None
    vsz_ctx.probes = {"devices": {"i01": {"type": "i", "model": "", "number": 1}}}
    vsz_ctx.time_range = np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[s]")
    vsz_ctx.disp_time_range = cfg.disp_time_range
    vsz_ctx.drawer_cfg_module = "vsz_drawer_cfg"
    yield
    vsz_ctx.veusz_bridge({}, warn_missing=False)


def test_drawer_cfg_imports(bridged_inputs):
    mod = importlib.import_module("veusz_helpers.common.vsz_drawer_cfg")
    assert "colors" in mod.__dict__


def test_drawer_imports(bridged_inputs):
    importlib.import_module("veusz_helpers.common.vsz_drawer_cfg")
    mod = importlib.import_module("veusz_helpers.common.vsz_drawer")
    assert "colors" in mod.__dict__


def test_drawer_cfg_with_extracted_device_dicts(bridged_inputs, monkeypatch):
    """`DISPdevices_info` dict values flow through drawer_cfg without positional unpacks."""
    infos = {
        "i03": {
            "p": "station_007",
            "b": 18.0,
            "d": 18.0,
            "s": "A",
            "c": (54.9, 20.3),
            "r": ("t0", "t1"),
        },
        "i_p06": {
            "p": "station_003",
            "b": 10.0,
            "d": 8.0,
            "s": "C",
            "c": (55.0, 21.0),
            "r": ("t0", "t1"),
        },
    }
    vsz_ctx.cus.DISPdevices_info = infos
    vsz_ctx.ids = SimpleNamespace(
        i=["_i03", "_i_p06"], ip=["_i_p06"], p=["_p06"], w=[], order=["_i03", "_i_p06"]
    )
    monkeypatch.delitem(sys.modules, "veusz_helpers.common.vsz_drawer_cfg", raising=False)
    mod = importlib.import_module("veusz_helpers.common.vsz_drawer_cfg")

    assert [tuple(row) for row in mod.zip_k_p_b_bd_s] == [
        ("i03", "i_p06"),
        ("station_007", "station_003"),
        (18.0, 10.0),
        (0.0, 2.0),
        ("A", "C"),
    ], f"label rows keep (k, p, b, bd, s) order - got {mod.zip_k_p_b_bd_s!r}"
    label = mod.disp_devices_info_key("i03", infos["i03"])
    assert "station_007" in label.lower() and "18" in label, (
        f"device key carries point+depth - got {label!r}"
    )


def test_run_pages_dispatches_drawing_entry_points(bridged_inputs, monkeypatch):
    """Import must not draw by itself (``__main__`` guard), but ``run_pages()`` must."""
    import veusz_helpers.common.vsz_drawer as drawer

    calls: list = []
    monkeypatch.setattr(drawer, "pg_vectors", lambda *a, **k: calls.append("pg_vectors"))
    monkeypatch.setattr(drawer, "pg_1d", lambda *a, **k: calls.append("pg_1d"))
    monkeypatch.setattr(drawer, "pg_progress", lambda *a, **k: calls.append("pg_progress"))
    drawer.run_pages()
    assert "pg_vectors" in calls and "pg_1d" in calls, f"run_pages drew nothing: {calls}"
