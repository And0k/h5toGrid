"""``DISPdevices_info`` stores the extracted device-info dicts natively.

Pins the ``meta_devices_all`` removal in :func:`vsz_draw_init_tcm`: drawer-facing
``DISPdevices_info`` built by
:func:`veusz_helpers.common.vsz_draw_init_tcm.build_disp_devices_info` holds the same
extracted dicts as ``cus.DISPdevice_info`` (``p, b, d, s, c, r, t, T``) — no conversion
back to raw ``info_devices`` arrays.
"""

import pytest

from veusz_helpers.common import metadata
from veusz_helpers.common.metadata import device_height_above_bottom
from veusz_helpers.common.vsz_draw_init_tcm import build_disp_devices_info

T0, T1 = "2023-06-16T13:30:23", "2023-07-24T09:43:31"


def _probes(*specs):
    """``{"devices": ...}`` from ``(key, type, model, number)`` specs."""
    return {"devices": {key: {"type": t, "model": m, "number": n} for key, t, m, n in specs}}


def _device_info(raw, devices):
    device_info = {"zone": "UTC"}
    device_info.update(metadata.extract_devices_info(raw, devices))
    return device_info


@pytest.mark.parametrize(
    "raw, devices, ids_all, expected, comment",
    [
        (
            {"i03": ["7", 18.0, 0.0, "A", 54.5, 20.1, T0, T1]},
            ["i03"],
            ["_i03"],
            {
                "i03": {
                    "p": "7",
                    "b": 18.0,
                    "d": 18.0,
                    "s": "A",
                    "c": (54.5, 20.1),
                    "r": (T0, T1),
                }
            },
            "plain device stores its extracted dict",
        ),
        (
            {"i04": ["6", 16.0, 1.0, "B", 54.5, 20.1, T0, T1, 3600.0, 5]},
            ["i04"],
            ["_i04"],
            {
                "i04": {
                    "p": "6",
                    "b": 16.0,
                    "d": 15.0,
                    "s": "B",
                    "c": (54.5, 20.1),
                    "r": (T0, T1),
                    "t": 3600.0,
                    "T": 5,
                }
            },
            "bursts device keeps burst_dt/bursts_t as t/T",
        ),
        (
            {"ip06": ["3", 10.0, 2.0, "C", 55.0, 21.0, T0, T1]},
            ["ip06"],
            ["_i_p06"],
            {
                "i_p06": {
                    "p": "3",
                    "b": 10.0,
                    "d": 8.0,
                    "s": "C",
                    "c": (55.0, 21.0),
                    "r": (T0, T1),
                }
            },
            "pressure-model probe maps by probe key where substring match fails",
        ),
        (
            {"i03": ["?", "?", "?", "?", "?", "?", T0, T1]},
            ["i03"],
            ["_i03"],
            {"i03": {"p": "?", "b": None, "d": None, "s": "?", "c": None, "r": (T0, T1)}},
            "unknown depths/coords map NaN-like ? to None",
        ),
    ],
    ids=["plain", "bursts", "pressure_model", "unknown"],
)
def test_build_disp_devices_info_stores_dicts(raw, devices, ids_all, expected, comment):
    probes = _probes(*[(pid, "i", ("p" if pid == "ip06" else ""), int(pid[-2:])) for pid in devices])
    meta_devices, order = build_disp_devices_info(probes, ids_all, _device_info(raw, devices))
    assert meta_devices == expected, f"{comment}: {meta_devices!r} != {expected!r}"
    assert list(order) == ids_all, f"{comment}: order {list(order)!r} != {ids_all!r}"


@pytest.mark.parametrize(
    "device_info, ids_all, expected_meta, expected_order, comment",
    [
        (
            {"zone": "UTC", "i03": {"p": "7", "b": 18.0, "d": 18.0, "s": "A"}},
            ["_i03", "_i99"],
            {"i03": {"p": "7", "b": 18.0, "d": 18.0, "s": "A"}},
            ["_i03"],
            "devices without info are skipped, order keeps only known",
        ),
        (
            {"zone": "UTC"},
            ["_i03"],
            {},
            [],
            "empty device info yields empty meta and order",
        ),
    ],
    ids=["missing_skipped", "empty"],
)
def test_build_disp_devices_info_filtering(device_info, ids_all, expected_meta, expected_order, comment):
    probes = _probes(("i03", "i", "", 3), ("i99", "i", "", 99))
    meta_devices, order = build_disp_devices_info(probes, ids_all, device_info)
    assert meta_devices == expected_meta, f"{comment}: {meta_devices!r} != {expected_meta!r}"
    assert list(order) == expected_order, f"{comment}: order {list(order)!r} != {expected_order!r}"


@pytest.mark.parametrize(
    "info, expected, comment",
    [
        ({"b": 18.0, "d": 18.0}, 0.0, "bottom device has zero height"),
        ({"b": 16.0, "d": 15.0}, 1.0, "height is bottom minus device depth"),
        ({"b": None, "d": None}, None, "unknown depths stay None"),
        ({"b": 16.0, "d": None}, None, "unknown depth stays None"),
    ],
    ids=["on_bottom", "above_bottom", "unknown", "half_unknown"],
)
def test_device_height_above_bottom(info, expected, comment):
    assert device_height_above_bottom(info) == expected, (
        f"{comment}: {device_height_above_bottom(info)!r} != {expected!r}"
    )
