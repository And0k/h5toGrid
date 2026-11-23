"""Name-syntax parsing, metadata and loader helper tests.

Consolidates the former duplicate ``common/test_vsz_loader.py`` (sys.path hack, wrong
module attrs) into this suite; expected values are ground-truth from the current
``vsz_names.get_info_from_filename`` implementation.
"""

from pathlib import Path

import numpy as np
import pytest

from veusz_helpers.common import metadata, vsz_func, vsz_loader, vsz_load, vsz_names
from veusz_helpers.common.vsz_names import add_months


@pytest.mark.parametrize(
    ("basename", "t0", "t1", "devices", "info"),
    [
        ("231229_2201@i91.vsz", "2023-12-29T22:01:00", "2023-12-29T22:01:00", {"i91": ("i", "", 91)}, {}),
        ("230830_0000-10_1200.vsz", "2023-08-30T00:00:00", "2023-09-10T12:00:00", {}, {}),
        ("230830_0000dt=1h.vsz", "2023-08-30T00:00:00", "2023-08-30T01:00:00", {}, {}),
        (
            "231229_2201@i3,4,15.vsz",
            "2023-12-29T22:01:00",
            "2023-12-29T22:01:00",
            {"i03": ("i", "", 3), "i04": ("i", "", 4), "i15": ("i", "", 15)},
            {},
        ),
        (
            "260711_1346d8@i67.vsz",
            "2026-07-11T13:46:00",
            "2026-07-11T13:46:00",
            {"i67": ("i", "", 67)},
            {"decimation": 8},
        ),
        (
            "260711_0000-20_2359@i67,90.vsz",
            "2026-07-11T00:00:00",
            "2026-07-20T23:59:00",
            {"i67": ("i", "", 67), "i90": ("i", "", 90)},
            {},
        ),
        (
            "260711_1200@i67-diag.vsz",
            "2026-07-11T12:00:00",
            "2026-07-11T12:00:00",
            {"i67": ("i", "", 67)},
            {"descr": "diag"},
        ),
        ("st_Kulikovo@i91.vsz", None, None, {"i91": ("i", "", 91)}, {}),
    ],
    ids=[
        "device",
        "range_days",
        "dt_1h",
        "multi_devices_zeros",
        "decim_d8",
        "range_multi",
        "descr",
        "st_only",
    ],
)
def test_get_info_from_filename(basename, t0, t1, devices, info):
    time_range, out_info = vsz_names.get_info_from_filename(basename)
    assert time_range == ([np.datetime64(t0), np.datetime64(t1)] if t0 else [])
    if devices:
        assert out_info["devices"] == {
            pid: {"type": t, "model": m, "number": n} for pid, (t, m, n) in devices.items()
        }
    else:
        assert set(out_info["devices"]) == {None}  # no-devices quirk: single all-None placeholder
    for key, expected in info.items():
        assert out_info[key] == expected


def test_get_info_from_filename_to_last():
    time_range, out_info = vsz_names.get_info_from_filename("3h_to_last@i91.vsz")
    assert time_range[0] == time_range[1]
    assert time_range[0].astype("m8[s]") == np.timedelta64(-3, "h")
    assert out_info["devices"] == {"i91": {"type": "i", "model": "", "number": 91}}


@pytest.mark.parametrize(
    ("dt", "months", "expected"),
    [("2023-01-15T12:00:00", 3, "2023-04-15T12:00:00"), ("2023-01-31T12:00:00", 1, "2023-02-28T12:00:00")],
    ids=["plain", "month_overflow"],
)
def test_add_months(dt, months, expected):
    assert add_months(np.datetime64(dt), months) == np.datetime64(expected)


@pytest.mark.parametrize(
    ("time_range", "expected"),
    [
        (
            [np.datetime64("1970-01-01T00:00:00.000000150"), np.datetime64("1970-01-01T00:00:00.000000450")],
            [1, 4],
        ),
    ],
    ids=["basic"],
)
def test_search_time_range_indexes(time_range, expected):
    index = np.array([100, 200, 300, 400, 500])
    assert vsz_load.search_time_range_indexes(index, time_range, raw_time_shift_s=0) == expected


@pytest.mark.parametrize(("zone", "expected_s"), [("UTC", 0), ("UTC+2", 7200), ("UTC-5", -18000)])
def test_zone_to_seconds_offset(zone, expected_s):
    assert vsz_loader.zone_to_seconds_offset(zone) == expected_s


@pytest.mark.parametrize("text_type", [None, "i", "p", "b", "d", "w"])
def test_config_text_header_dtype(text_type):
    cfg = vsz_load._config_text_header_dtype(text_type)
    assert isinstance(cfg, dict)
    if text_type == "i":
        assert "Ax" in cfg.get("header", ""), "inclinometer header must contain Ax"


def test_get_path_in_parents(tmp_path):
    target = tmp_path / "target.txt"
    target.write_text("x", encoding="utf-8")
    child = tmp_path / "child"
    child.mkdir()
    assert metadata.get_path_in_parents(child, "target.txt") == target
    assert metadata.get_path_in_parents(child, "missing.txt", "target.txt") == target
    with pytest.raises(FileNotFoundError):
        metadata.get_path_in_parents(child, "missing.txt")


def test_bool2ranges_basic():
    b_ok = np.array([True, True, False, False, True, True, True])
    assert np.array_equal(vsz_func.bool2ranges(b_ok, min_range=1), np.array([0, 2, 4, 7]))


class TestParseParentTolerance:
    @pytest.mark.parametrize(
        "folder",
        [
            "vsz(range=full)",
            "vsz(dir=text_output)",
            "vsz(range=full,dir=text_output)",
        ],
    )
    def test_unparseable_folder_info_ignored(self, tmp_path, folder):
        parent = tmp_path / "260711_1200@i67" / "_raw" / folder
        tr, dt, probes = vsz_names.parse_parent(parent)
        assert tr == [] or tr is None or tr == []
        assert int(dt.astype("m8[s]").astype(int)) == 0 if hasattr(dt, "astype") else dt == 0
        assert probes in ({}, None) or not probes.get("devices")

    def test_parse_parent_returns_tuple(self, tmp_path):
        parent = tmp_path / "vsz(range=1D)"
        tr, dt, probes = vsz_names.parse_parent(parent)
        assert isinstance(tr, list)
        assert hasattr(dt, "astype")
        assert isinstance(probes, dict)
