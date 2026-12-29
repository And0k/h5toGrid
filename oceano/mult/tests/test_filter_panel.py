"""Tests for mult.filter_panel — widget mapping, despike window, YAML promote.

Threshold/despike values are plain mappings so the mapping layer is tested
headless; the widget builder is covered under ``-e mult`` where panel exists.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from mult.filter_panel import (
    despike_cfg,
    despike_window,
    fragment,
    patch,
    thresholds_from_values,
    widget_values,
)


class TestThresholdMapping:
    def test_numeric_values_become_max_dict(self):
        assert thresholds_from_values({"g_minus_1": 1, "h_minus_1": 8.0}) == {
            "max": {"g_minus_1": 1.0, "h_minus_1": 8.0}
        }

    def test_cleared_widget_drops_threshold(self):
        """Widget cleared ⇔ threshold off — absent key is the schema default."""
        assert thresholds_from_values({"g_minus_1": "", "h_minus_1": None}) == {}

    def test_unknown_keys_ignored(self):
        assert thresholds_from_values({"blocks": 21}) == {}  # despike keys live elsewhere


class TestDespikeCfg:
    def test_scalar_blocks_become_tuple(self):
        assert despike_cfg({"blocks": 21}) == {"blocks": (21,)}

    def test_full_values(self):
        cfg = despike_cfg({"blocks": [21, 7], "offsets": [1.5, 2], "std_smooth_sigma": 4})
        assert cfg == {"blocks": (21, 7), "offsets": (1.5, 2.0), "std_smooth_sigma": 4.0}

    def test_empty_values_yield_no_kwargs(self):
        """Empty widget state → schema defaults inside despike_channels."""
        assert despike_cfg({"blocks": None, "offsets": "", "std_smooth_sigma": None}) == {}


class TestDespikeWindow:
    @pytest.fixture
    def spiky(self) -> xr.Dataset:
        """50 clean samples + one 100× spike on Ax — a detectable outlier."""
        rng = np.random.default_rng(0)
        n = 50
        time = np.datetime64("2024-01-01") + np.arange(n) * np.timedelta64(1, "s")
        ax = rng.normal(0, 0.01, n)
        ax[25] = 100.0
        return xr.Dataset(
            {ax_n: ("time", ax if ax_n == "Ax" else rng.normal(0, 0.01, n)) for ax_n in ("Ax", "Ay", "Az")},
            coords={"time": time},
        )

    def test_spike_dropped(self, spiky):
        """Schema-default apex (offsets 1.5/2) removes the spike sample.

        A lone huge spike inflates its own rolling σ, so a single 3σ pass
        misses it — the two-stage apex is what catches it (kernel behavior,
        hence the test pins the schema defaults, not ad-hoc offsets).
        """
        out = despike_window(spiky, blocks=(21, 7), offsets=(1.5, 2.0), std_smooth_sigma=4.0)
        assert out.sizes["time"] < spiky.sizes["time"], "spike sample must be removed"
        assert np.abs(out["Ax"].values).max() < 1.0, "100× spike must not survive"

    def test_no_kwargs_is_identity(self, spiky):
        assert despike_window(spiky) is spiky

    def test_time_axis_always_aligned(self, spiky):
        out = despike_window(spiky, blocks=(7,), offsets=(3.0,))
        assert set(out.data_vars) == set(spiky.data_vars)
        assert out.sizes["time"] == out["Ax"].sizes["time"]


class TestPromoteToYaml:
    def test_patch_wraps_the_processing_nan_out_section(self):
        nan_out = {"max": {"g_minus_1": 1}}
        assert patch(nan_out) == {"processing": {"nan_out": {"max": {"g_minus_1": 1}}}}

    def test_despike_is_not_run_yaml_state(self):
        """The apex belongs to the calibration document, so the run patch drops it."""
        p = patch({"max": {"g_minus_1": 1}}, despike={"blocks": (21, 7)})
        assert p == {"processing": {"nan_out": {"max": {"g_minus_1": 1}}}}

    def test_empty_state_promotes_nothing(self):
        """No edits → no write (update_run_yaml never sees an empty patch)."""
        assert patch({}) == {}

    def test_promote_writes_run_yaml(self, tmp_path, mocker):
        """End-to-end: patch flows through tcm.config_yaml.update_run_yaml."""
        from tcm.config_yaml import update_run_yaml

        from mult.filter_panel import patch as fp_patch

        yp = tmp_path / "run" / "@i_p01.yaml"
        update_run_yaml(yp, fp_patch({"max": {"g_minus_1": 2.5}}, despike={"blocks": (21, 7)}))
        text = yp.read_text(encoding="utf-8")
        assert "# @package _global_" in text and "g_minus_1: 2.5" in text
        assert "blocks:" not in text, "the apex is not written into the run YAML"


class TestWidgetValues:
    """The pane seeds itself from a config's ``nan_out`` block and writes it back."""

    def test_thresholds_seed_from_filter_max(self):
        assert widget_values({"max": {"g_minus_1": 1, "h_minus_1": 8}}) == {
            "g_minus_1": 1,
            "h_minus_1": 8,
        }

    def test_an_absent_threshold_reads_as_off_not_zero(self):
        """Empty means "no threshold", and a 0 there would null every sample."""
        assert widget_values({}) == {"g_minus_1": "", "h_minus_1": ""}

    def test_despike_lists_expand_to_indexed_leaves(self):
        """The config sheet already renders ``blocks[0]``; the pane must agree.

        The two thresholds are always present, as ``""`` when unset — the pane has
        a fixed shape, so a field cannot appear and vanish with the config.
        """
        assert widget_values({"apex": {"blocks": [21, 7], "offsets": [1.5, 2]}}) == {
            "g_minus_1": "",
            "h_minus_1": "",
            "blocks[0]": 21,
            "blocks[1]": 7,
            "offsets[0]": 1.5,
            "offsets[1]": 2,
        }


class TestFragment:
    def test_thresholds_become_a_filter_max_block(self):
        assert fragment({"g_minus_1": 1.5})["max"] == {"g_minus_1": 1.5}

    def test_apex_keys_are_dropped_from_the_run_yaml_fragment(self):
        assert fragment({"blocks[0]": 21, "blocks[1]": 7, "std_smooth_sigma": 4}) == {}

    def test_a_cleared_widget_drops_its_key_rather_than_writing_zero(self):
        """Writing 0 would be a real threshold; writing nothing is the schema default."""
        assert "max" not in fragment({"g_minus_1": ""})

    def test_the_round_trip_preserves_the_config_shape(self):
        cfg = {"max": {"g_minus_1": 1, "h_minus_1": 8}}
        assert fragment(widget_values(cfg)) == cfg

    def test_no_widgets_set_is_an_empty_fragment_not_a_crumb(self):
        assert fragment({}) == {}


class TestBuildFilterPane:
    """Widget construction - Panel only, skipped per test in a headless env."""

    def test_one_widget_per_editable_leaf(self):
        pytest.importorskip("panel", reason="panel is not in this environment")
        from mult.filter_panel import build_filter_pane

        pane, widgets = build_filter_pane({"max": {"g_minus_1": 1}, "apex": {"blocks": [21, 7]}})
        assert set(widgets) >= {"g_minus_1", "blocks[0]", "blocks[1]"}
        assert pane.objects

    def test_a_threshold_change_reports_the_filter_fragment(self):
        pytest.importorskip("panel", reason="panel is not in this environment")
        from mult.filter_panel import build_filter_pane

        seen: list = []
        _pane, widgets = build_filter_pane({}, on_change=seen.append)
        widgets["g_minus_1"].value = 2.0
        assert seen and seen[-1] == {"max": {"g_minus_1": 2.0}}

    def test_seeding_from_a_config_shows_the_current_values(self):
        pytest.importorskip("panel", reason="panel is not in this environment")
        from mult.filter_panel import build_filter_pane

        _pane, widgets = build_filter_pane({"max": {"h_minus_1": 8}})
        assert widgets["h_minus_1"].value == 8
