"""Tests for mult.selector — channel regions, table sync, config patches.

CDS millisecond ↔ ISO conversion and the one-setter funnel are pure; the
Panel builder tests are skipped when ``panel`` is absent (headless CI), and
run in the ``mult`` pixi environment.
"""

from __future__ import annotations

import pytest

from mult.selector import (
    CHANNELS,
    COLORS,
    CONFIG_PATHS,
    Region,
    Regions,
    from_ms,
    rows_from_cds,
    table_rows,
    to_ms,
)

T0, T1 = "2000-01-01T00:00:10", "2000-01-01T00:00:40"
T2, T3 = "2000-01-01T00:01:00", "2000-01-01T00:02:00"


class TestChannelFieldTable:
    """The selector's three channels, with the row a user must see for each value.

    The channel name is the row's identity, its windows the fields: a table that lost a
    channel, or wrote a window into the wrong config path, would still "work" until a Run.
    """

    @pytest.mark.parametrize(
        ("channel", "config_path", "color"),
        [
            pytest.param("main", "raw.time_ranges", "blue", id="main"),
            pytest.param(
                "zeroing",
                "coefficients.corrections.zeroing.time_ranges",
                "green",
                id="zeroing",
            ),
            pytest.param(
                "azimuth",
                "coefficients.corrections.azimuth.time_ranges",
                "orange",
                id="azimuth",
            ),
        ],
    )
    def test_every_channel_owns_one_config_path_and_a_colour(self, channel, config_path, color) -> None:
        assert channel in CHANNELS
        assert CONFIG_PATHS[channel] == config_path
        assert COLORS[channel] == color

    @pytest.mark.parametrize(
        ("windows", "expected"),
        [
            pytest.param([], [], id="no-regions"),
            pytest.param([(T0, T1)], [{"channel": "main", "start": T0, "stop": T1}], id="one-window"),
            pytest.param(
                [(T0, T1), (T2, T3)],
                [
                    {"channel": "main", "start": T0, "stop": T1},
                    {"channel": "main", "start": T2, "stop": T3},
                ],
                id="two-windows",
            ),
        ],
    )
    def test_the_table_shows_each_window_verbatim(self, windows, expected) -> None:
        """ISO text in, the same ISO text out — no epoch leaking into the field."""
        regions = Regions()
        regions.set("main", [(to_ms(a), to_ms(b)) for a, b in windows])
        assert table_rows(regions) == expected

    @pytest.mark.parametrize("channel", CHANNELS)
    def test_only_a_drawn_channel_produces_rows(self, channel: str) -> None:
        """Three channels exist, but the table lists only the one the user drew on."""
        regions = Regions()
        regions.set(channel, [(to_ms(T0), to_ms(T1))])
        assert [r["channel"] for r in table_rows(regions)] == [channel]


class TestMsConversion:
    def test_round_trip(self):
        assert from_ms(to_ms(T0)) == T0

    def test_none_stays_open(self):
        assert to_ms(None) is None and from_ms(None) is None

    def test_nan_stays_open(self):
        assert from_ms(float("nan")) is None

    def test_reversed_pair_rejected(self):
        """start > end must never become a Region — it filters 100% of data."""
        assert Region.from_ms_pair(to_ms(T1), to_ms(T0)) is None

    def test_zero_width_rejected(self):
        assert Region.from_ms_pair(to_ms(T0), to_ms(T0)) is None


class TestRegionsState:
    def test_unknown_channel_raises(self):
        with pytest.raises(KeyError, match="nope"):
            Regions().get("nope")

    def test_set_drops_invalid_pairs_keeps_valid(self):
        """One bad row never aborts the surrounding update (EAFP for tables)."""
        r = Regions()
        r.set("main", [(to_ms(T0), to_ms(T1)), (to_ms(T3), to_ms(T2)), Region(T2, T3)])
        assert r.get("main") == [Region(T0, T1), Region(T2, T3)]

    def test_get_returns_copy(self):
        r = Regions()
        r.get("main").append(Region(T0, T1))
        assert r.get("main") == [], "mutating the returned list must not leak into state"

    def test_time_ranges_sanitized_as_run(self):
        r = Regions()
        r.set("main", [Region(T1, T0)])  # inverted
        assert r.time_ranges("main") == []


class TestCdsSync:
    def test_rows_from_cds_filters_inverted_and_zero_width(self):
        rows = rows_from_cds(
            {
                "channel": ["main", "main", "main"],
                "x0": [to_ms(T0), to_ms(T3), to_ms(T1)],
                "x1": [to_ms(T1), to_ms(T2), to_ms(T1)],
            }
        )
        assert rows == [{"channel": "main", "start": to_ms(T0), "stop": to_ms(T1)}]

    def test_commit_source_updates_channels(self):
        r = Regions()
        rows = r.commit_source({"channel": ["zeroing"], "x0": [to_ms(T0)], "x1": [to_ms(T1)]})
        assert r.get("zeroing") == [Region(T0, T1)]
        assert len(rows) == 1

    def test_debounce_defers_table_refresh_only(self):
        """State commits synchronously; only the table refresh is deferred."""
        r, queued = Regions(), []
        r.bind(queued.append)  # scheduler receives the refresh callback
        r.commit_source({"channel": ["main"], "x0": [to_ms(T0)], "x1": [to_ms(T1)]})
        assert r.get("main") == [Region(T0, T1)], "state must be current before flush"
        assert queued[0]() == [{"channel": "main", "start": to_ms(T0), "stop": to_ms(T1)}]
        assert r.flush() == [], "second flush delivers nothing (single pending)"

    def test_flush_without_pending_is_empty(self):
        assert Regions().flush() == []


class TestConfigPatch:
    def test_empty_channels_omitted(self):
        """Never write an untouched empty correction window (would consume it)."""
        r = Regions()
        r.set("main", [Region(T0, T1)])
        assert r.patch() == {"raw.time_ranges": [T0, T1]}

    def test_all_channels_map_to_config_paths(self):
        r = Regions()
        for ch in COLORS:
            r.set(ch, [Region(T0, T1)])
        assert set(r.patch()) == set(CONFIG_PATHS.values())

    def test_skip_drops_channel(self):
        r = Regions()
        for ch in COLORS:
            r.set(ch, [Region(T0, T1)])
        assert "coefficients.corrections.azimuth.time_ranges" not in r.patch(skip={"azimuth"})


class TestBuildSelector:
    """Panel/Bokeh construction — runs only where ``panel`` is installed."""

    @pytest.fixture(autouse=True)
    def _panel(self):
        pytest.importorskip("panel")
        pytest.importorskip("bokeh")

    @pytest.fixture
    def built(self):
        from mult.selector import build_selector

        r = Regions({"main": [Region(T0, T1)]})
        return build_selector(T0, T3, r)

    def test_three_color_layers(self, built):
        _, table, _, cds, _picker = built
        assert set(cds) == set(COLORS)
        assert len(cds["main"].data["x0"]) == 1
        assert table.value.shape == (1, 3)

    def test_active_channel_points_tool(self, built):
        """Draw tool points at the active channel's layer (risk fallback)."""
        _, _, tool, cds, _picker = built
        assert tool.renderers[0].data_source is cds["main"]
        assert tool.dimensions == "width"

    def test_the_channel_picker_is_returned_so_the_host_can_show_it(self, built):
        """It used to be built and dropped, so the draw tool could never be re-pointed."""
        _, _, tool, cds, picker = built
        assert picker.options == list(COLORS)
        picker.value = "azimuth"
        assert tool.renderers[0].data_source is cds["azimuth"]

    def test_rows_match_regions(self, built):
        r = Regions({"main": [Region(T0, T1)], "azimuth": [Region(T2, T3)]})
        assert {"channel": "azimuth", "start": T2, "stop": T3} in table_rows(r)


class TestAxisSpansTheWindow:
    """``t0``/``t1`` were accepted and ignored, so the axis sat at the epoch.

    The strips carry epoch-millisecond values, but with no explicit range the
    figure opened over its data — which for a first, undrawn session is nothing,
    i.e. 1970.  These pin that the arguments are load-bearing.
    """

    def test_the_window_bounds_the_axis(self):
        pytest.importorskip("bokeh")
        from mult.selector import build_selector, to_ms

        fig, *_ = build_selector(T0, T3, Regions())
        assert fig.x_range.start == to_ms(T0)
        assert fig.x_range.end == to_ms(T3)

    def test_an_open_bound_defers_to_the_data(self):
        """A window with an open end must not pin the axis to 1970."""
        pytest.importorskip("bokeh")
        from mult.selector import build_selector, to_ms

        fig, *_ = build_selector(T0, None, Regions())
        assert fig.x_range.start == to_ms(T0)
        assert fig.x_range.end != 0

    def test_set_extent_retargets_a_built_figure(self):
        """A new preview window moves the axis without rebuilding the pane."""
        pytest.importorskip("bokeh")
        from mult.selector import build_selector, set_extent, to_ms

        fig, *_ = build_selector(T0, T1, Regions())
        set_extent(fig, T2, T3)
        assert (fig.x_range.start, fig.x_range.end) == (to_ms(T2), to_ms(T3))

    def test_set_extent_on_an_open_bound_leaves_the_data_in_charge(self):
        pytest.importorskip("bokeh")
        from mult.selector import build_selector, set_extent

        fig, *_ = build_selector(T0, T1, Regions())
        set_extent(fig, None, None)  # must not raise, must not clamp to 1970
        assert fig.x_range.start != 0 or fig.x_range.end != 0


class TestChangeHook:
    def test_a_drawn_region_reports_the_change(self):
        """The app turns a commit into a new preview; without a hook it cannot."""
        pytest.importorskip("bokeh")
        from mult.selector import build_selector

        seen: list = []
        _fig, _table, _tool, cds, _picker = build_selector(
            T0, T3, Regions(), on_change=lambda rows: seen.append(rows)
        )
        cds["main"].data = {"x0": [1000.0], "x1": [2000.0], "channel": ["main"]}
        assert seen, "the hook must fire on a commit"

    def test_no_hook_is_fine(self):
        """The builder is usable on its own — the hook is optional, not required."""
        pytest.importorskip("bokeh")
        from mult.selector import build_selector

        _fig, _table, _tool, cds, _picker = build_selector(T0, T3, Regions())
        cds["main"].data = {"x0": [1000.0], "x1": [2000.0], "channel": ["main"]}
