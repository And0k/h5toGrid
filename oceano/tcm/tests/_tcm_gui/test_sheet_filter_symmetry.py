"""Symmetric limit rows expose the same editable keys on both min and max."""

from __future__ import annotations

import pytest

from tcm import config
from tcm_gui.sheet import ConfigSheet


@pytest.fixture()
def sheet(_session_tk_root):
    if _session_tk_root is None:
        pytest.skip("Tk not available")
    cs = ConfigSheet(_session_tk_root)
    cs._nv = 5
    cs._full = True  # processing rows are advanced (full mode)
    cs._config_root = config.Config
    try:
        yield cs
    finally:
        cs.sh.destroy()


def test_filter_min_max_share_editable_keys(sheet: ConfigSheet):
    sheet._build_tree(
        {
            "processing": {
                "nan_out": {
                    "min": {"g_minus_1": 0.1},
                    "max": {"g_minus_1": 1, "h_minus_1": 8},
                }
            }
        }
    )
    paths = {m.get("path") for m in sheet._meta.values() if m.get("path")}

    test_description = "processing.nan_out.min and .max must expose the same keys"
    for key in ("g_minus_1", "h_minus_1"):
        assert f"processing.nan_out.min.{key}" in paths, f"{test_description}: missing min.{key}"
        assert f"processing.nan_out.max.{key}" in paths, f"{test_description}: missing max.{key}"


def test_filter_has_no_lazy_placeholder(sheet: ConfigSheet):
    sheet._build_tree({"processing": {"nan_out": {"min": {}, "max": {}}}})
    placeholders = [iid for iid, m in sheet._meta.items() if m.get("lazy_placeholder")]

    assert placeholders == [], f"limit rows must not create synthetic '...' placeholders: {placeholders!r}"
