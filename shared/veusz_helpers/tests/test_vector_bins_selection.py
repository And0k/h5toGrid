"""Vector-page bin selection follows the graph width scale.

``pg_vectors`` must draw the coarsest bin that still yields enough main vectors plus
the next finer bin as background, at any (arbitrary, ascending) ``cfg.bins``: with
``[2, 600, 3600, 7200]`` s a ~1-day range uses 600 s (background) + 3600 s (main),
while a ~0.5-day range shifts finer so the 2 s data are the background vectors.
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
DAY_S = 86400
DEFAULT_SCALE = 4e-06


def _mocks_for(*paths: Path) -> dict[str, Mock]:
    names: set[str] = set(vsz_ctx.BUILTINS)
    for path in paths:
        names.update(re.findall(r"\b([A-Z][A-Za-z0-9_]*)\s*\(", path.read_text(encoding="utf-8")))
    return {name: Mock(name=name) for name in names}


def _load_cfg(bins, dtime_s=DAY_S, device_wind=None):
    """Bridge Veusz builtins and import ``vsz_drawer_cfg`` for the given bins/range."""
    paths = [
        COMMON / "vsz_drawer_cfg.py",
        COMMON / "vsz_drawer.py",
        COMMON / "vsz_drawer_2d.py",
    ]
    mocks = _mocks_for(*paths)
    vsz_ctx.veusz_bridge(mocks, warn_missing=False)

    t0 = np.datetime64("2024-01-01")
    disp_time_range = np.array([t0, t0 + np.timedelta64(dtime_s, "s")], dtype="datetime64[s]")
    cfg = SimpleNamespace(
        bins=dict(bins),
        bins_w={},
        b_one_table=False,
        fpix=lambda x: x,
        fpix_is_identity=True,
        disp_time_range=disp_time_range,
        db=Path("x.proc.nc"),
        bin0name=next(iter(dict(bins))),
        bin_burst_name=list(dict(bins))[-1],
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
        sys.modules.pop(f"veusz_helpers.common.{name}", None)
        # drawer resolves its config through flat (unaliased) module names: drop those caches too
        sys.modules.pop(name, None)

    vsz_ctx.cfg = cfg
    vsz_ctx.ids = ids
    vsz_ctx.cus = cus
    vsz_ctx.stats = stats
    vsz_ctx.device_wind = device_wind
    vsz_ctx.probes = {"devices": {"i01": {"type": "i", "model": "", "number": 1}}}
    vsz_ctx.time_range = cfg.disp_time_range
    vsz_ctx.disp_time_range = cfg.disp_time_range
    vsz_ctx.drawer_cfg_module = "vsz_drawer_cfg"
    return mocks, importlib.import_module("veusz_helpers.common.vsz_drawer_cfg")


@pytest.mark.parametrize(
    ("bins", "scale", "dtime_s", "expected", "test_description"),
    [
        pytest.param(
            {"": 2, "bin_": 600, "bin2_": 3600, "bin3_": 7200},
            DEFAULT_SCALE,
            DAY_S,
            ("bin2_", "bin_"),
            "1-day range uses 3600 s main + 600 s background, not 7200 s",
            id="one-day-four-bins",
        ),
        pytest.param(
            {"": 2, "bin_": 600, "bin2_": 3600, "bin3_": 7200},
            DEFAULT_SCALE,
            DAY_S // 2,
            ("bin_", ""),
            "0.5-day range shifts finer so 2 s data are the background vectors",
            id="half-day-four-bins",
        ),
        pytest.param(
            {"": 2, "bin_": 600, "bin2_": 3600},
            DEFAULT_SCALE,
            DAY_S,
            ("bin2_", "bin_"),
            "three bins keep 3600 s main + 600 s background",
            id="one-day-three-bins",
        ),
        pytest.param(
            {"": 2, "bin_": 600},
            DEFAULT_SCALE,
            DAY_S,
            ("bin_", ""),
            "two bins use 600 s main + raw background",
            id="one-day-two-bins",
        ),
        pytest.param(
            {"bin_": 600, "bin2_": 3600, "bin3_": 7200},
            DEFAULT_SCALE,
            DAY_S,
            ("bin2_", "bin_"),
            "no empty prefix: finest available bin still draws the detail layer",
            id="no-empty-prefix",
        ),
        pytest.param(
            {"": 2, "bin_": 600, "bin2_": 3600, "bin3_": 7200},
            0.0004547230807488721,
            56300,
            ("bin_", ""),
            "wide 15.6 h graph uses 600 s main + raw background, not raw-only",
            id="reported-wide-graph",
        ),
        pytest.param(
            {"": 2, "bin_": 600, "bin2_": 3600, "bin3_": 7200},
            25.6 / DAY_S,
            DAY_S,
            ("bin2_", "bin_"),
            "capped wide 1-day graph keeps 3600 s main + 600 s background",
            id="wide-one-day",
        ),
        pytest.param(
            {"": 2, "bin_": 600, "bin2_": 3600, "bin3_": 7200},
            25.6 / 200000,
            200000,
            ("bin3_", "bin2_"),
            "wide multi-day graph uses coarsest 7200 s main",
            id="wide-multi-day",
        ),
        pytest.param(
            {"": 2, "bin_": 600, "bin2_": 3600, "bin3_": 7200},
            0,
            DAY_S,
            ("bin2_", "bin_"),
            "non-positive scale falls back to the count-based pair",
            id="zero-scale",
        ),
        pytest.param(
            {"": 2, "bin_": 600, "bin2_": 3600, "bin3_": 7200},
            DEFAULT_SCALE,
            float("nan"),
            ("bin3_", "bin2_"),
            "non-finite range falls back to the coarsest overview pair",
            id="nan-range",
        ),
        pytest.param(
            {"a": 5, "b": 30, "c": 120, "d": 900, "e": 5400},
            DEFAULT_SCALE,
            DAY_S,
            ("d", "c"),
            "arbitrary bins snap to the coarsest bin with enough vectors",
            id="arbitrary-bins",
        ),
        pytest.param(
            {"": 0},
            DEFAULT_SCALE,
            DAY_S,
            ("", None),
            "single raw bin draws alone without background",
            id="single-raw-bin",
        ),
        pytest.param(
            {},
            DEFAULT_SCALE,
            DAY_S,
            (None, None),
            "no bins select nothing instead of crashing",
            id="no-bins",
        ),
    ],
)
def test_pick_vector_bins(bins, scale, dtime_s, expected, test_description):
    _, cfg_mod = _load_cfg({"": 2, "bin_": 600, "bin2_": 3600, "bin3_": 7200})
    try:
        actual = cfg_mod.pick_vector_bins(bins, scale, dtime_s)
        assert actual == expected, f"{test_description}: picked {actual!r} != expected {expected!r}"
    finally:
        vsz_ctx.veusz_bridge({}, warn_missing=False)


def test_vector_bin_globals_one_day(test_description="1-day globals expose 3600 s main + 600 s background"):
    _, cfg_mod = _load_cfg({"": 2, "bin_": 600, "bin2_": 3600, "bin3_": 7200})
    try:
        assert (cfg_mod.bin_main_vec, cfg_mod.bin_lite) == ("bin2_", "bin_"), (
            f"{test_description}: got {(cfg_mod.bin_main_vec, cfg_mod.bin_lite)!r}"
        )
    finally:
        vsz_ctx.veusz_bridge({}, warn_missing=False)


def test_pg_vectors_draws_middle_bins_not_coarsest(test_description="vectors use 600/3600 s, not 7200 s"):
    _, cfg_mod = _load_cfg({"": 2, "bin_": 600, "bin2_": 3600, "bin3_": 7200})
    try:
        drawer = importlib.import_module("veusz_helpers.common.vsz_drawer")
        drawer.pg_vectors(["_i01"], scale_height={}, cfg_plot=cfg_mod.cfg_plot)

        set_calls = " ".join(str(call) for call in drawer.Set.call_args_list)
        assert "bin2_t0st" in set_calls, f"{test_description}: no 3600 s main vectors drawn"
        assert "bin_t0st" in set_calls, f"{test_description}: no 600 s background vectors drawn"
        assert "bin3_" not in set_calls, f"{test_description}: coarsest 7200 s bin must not be drawn"
    finally:
        vsz_ctx.veusz_bridge({}, warn_missing=False)


def test_pg_vectors_wind_without_empty_bin(
    test_description="wind rows draw without an empty-prefix bin (no KeyError)",
):
    _, cfg_mod = _load_cfg({"bin_": 600, "bin2_": 3600, "bin3_": 7200}, device_wind="ECMWF")
    try:
        drawer = importlib.import_module("veusz_helpers.common.vsz_drawer")
        drawer.pg_vectors(["_i01"], scale_height={}, cfg_plot=cfg_mod.cfg_plot)

        set_calls = " ".join(str(call) for call in drawer.Set.call_args_list)
        assert "bin2_t0st_Wind" in set_calls, f"{test_description}: no wind vectors drawn"
        assert "bin2_t0st_i01" in set_calls, f"{test_description}: no 3600 s main vectors drawn"
        assert "bin3_" not in set_calls, f"{test_description}: coarsest 7200 s bin must not be drawn"
    finally:
        vsz_ctx.veusz_bridge({}, warn_missing=False)


def test_pg_vectors_half_day_uses_raw_background(
    test_description="0.5-day vectors use 600 s main + raw background",
):
    _, cfg_mod = _load_cfg({"": 2, "bin_": 600, "bin2_": 3600, "bin3_": 7200}, DAY_S // 2)
    try:
        drawer = importlib.import_module("veusz_helpers.common.vsz_drawer")
        drawer.pg_vectors(["_i01"], scale_height={}, cfg_plot=cfg_mod.cfg_plot)

        set_calls = " ".join(str(call) for call in drawer.Set.call_args_list)
        assert "bin_t0st" in set_calls, f"{test_description}: no 600 s main vectors drawn"
        assert "bin2_" not in set_calls, f"{test_description}: 3600 s bin must not be drawn"
        assert "bin3_" not in set_calls, f"{test_description}: 7200 s bin must not be drawn"
    finally:
        vsz_ctx.veusz_bridge({}, warn_missing=False)
