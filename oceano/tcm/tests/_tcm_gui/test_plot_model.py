"""Unit tests for the sheet plot adapter, page loader and legend helpers."""

from __future__ import annotations

import re
from pathlib import Path as FsPath
from types import SimpleNamespace

import numpy as np
import pytest

xr = pytest.importorskip("xarray")

from tcm._xr.plot import PlotWindow, clear_cache, load_plot_page, prepare_plot_coefs
from tcm_gui.app.plot import AppPlotMixin
from tcm_gui.app.run import AppRunMixin
from tcm_gui.plot.data import (
    PlotData,
    add_res_span,
    channel_names,
    default_selection,
    merge_pages,
    plot_data_from_bundle,
    plot_data_from_dataset,
    plot_data_from_page,
    traces_for,
    unresolved_parts,
)
from tcm_gui.plot.model import encode_cell, inside_columns, place_value, windows_from_values
from tcm_gui.plot.raster import nice_ticks, place_labels, thin_pairs


@pytest.mark.parametrize(
    ("lo", "hi", "n"),
    [
        pytest.param(0.0, 1.0, 2, id="wide-span-two-ticks"),
        pytest.param(0.0, 0.11, 2, id="round-up-would-leave-one"),
        pytest.param(-1e-9, 1e-9, 2, id="tiny-symmetric-span"),
        pytest.param(1e9, 1e9 + 1e-6, 2, id="strong-zoom"),
    ],
)
def test_nice_ticks_keeps_at_least_two_distinct_ticks(lo, hi, n):
    pos, labels = nice_ticks(lo, hi, n)
    assert pos.size >= 2, f"tick step must fit at least two ticks for {lo=} {hi=}: {pos=}"
    assert labels == list(dict.fromkeys(labels)), f"tick labels must be distinct: {labels=}"


def test_place_labels_keeps_half_width_gap_between_neighbours():
    placed = place_labels([0, 5, 10], ["aaaa", "bbbb", "cccc"], measure=len, lo=0, hi=100, gap_factor=0.5)
    assert [s for _, s in placed] == ["aaaa", "cccc"], f"crowded middle label kept: {placed=}"


def test_thin_pairs_drops_labels_closer_than_a_line():
    kept = thin_pairs([0, 5, 20], ["a", "b", "c"], min_gap=10)
    assert [s for _, s in kept] == ["a", "c"], f"overlapping Y label kept: {kept=}"


def _data(x, values, channel="u"):
    x = np.asarray(x, float)
    return PlotData(
        path=FsPath("p.txt"), time=x, raw={}, computed={channel: np.asarray(values, float)}, row_count=x.size
    )


def test_merge_pages_keeps_samples_of_an_overlapping_sparse_page():
    """Approximate paging: a chunk holding 2 samples of the view must not erase the drawn page."""
    old = _data(np.arange(10.0), np.arange(10.0))
    new = _data([4.0, 5.0], [40.0, 50.0])
    merged = merge_pages(old, new, keep=(0.0, 9.0), cap=100)
    assert merged.time.size == 10, f"the sparse page erased samples: {merged.time=}"
    assert merged.computed["u"][merged.time.tolist().index(4.0)] == 40.0, "the newer page wins on duplicate X"


def test_merge_pages_keeps_a_disjoint_page_as_a_background():
    merged = merge_pages(_data(np.arange(10.0), np.arange(10.0)), _data([100.0], [1.0]), keep=(100.0, 101.0))
    assert merged.time.tolist() == [*range(10), 100.0], (
        f"the old page must stay as a background: {merged.time=}"
    )


def test_merge_pages_prunes_around_the_view_and_caps():
    merged = merge_pages(
        _data(np.arange(1000.0), np.arange(1000.0)), _data([500.0], [0.0]), keep=(500.0, 501.0), cap=3
    )
    assert merged.time.size <= 3, f"cap must bound the merged page: {merged.time=}"
    assert merged.time[0] == 0.0 and merged.time[-1] == 999.0, (
        f"the background keeps the whole span, not only the samples nearest the view: {merged.time=}"
    )


_SAMPLE = """# tcm sample
Y,M,D,H,M,S,Ax,Ay,Az,Mx,My,Mz,ADC,Tempr,Bat
2026,1,1,0,0,0,1,2,3,4,5,6,1000,20.5,3.7
2026,1,1,0,0,1,1,2,3,4,5,6,1001,20.6,3.7
2026,1,1,0,0,2,1,2,3,4,5,6,1002,20.7,3.7
"""


@pytest.mark.parametrize(
    ("entries", "value", "slots", "expected"),
    [
        pytest.param([(1, "a"), None, (3, "c")], 2, None, ([1, 2, 3], 1), id="row-insert-free-cell"),
        pytest.param([(1, "a"), (2, "b"), (3, "c")], 2.5, None, ([1, 2, 2.5, 3], 2), id="row-full-append"),
        pytest.param([(1, "a"), (2, "b")], 1.5, [0], ([1.5, 2], 0), id="selection-replace-nearest"),
    ],
)
def test_place_value_keeps_values_sorted(entries, value, slots, expected):
    placed = place_value(entries, value, "x", slots=slots)
    assert placed is not None, f"place_value rejected {value=} with {entries=}"
    result, index = placed
    assert [e[0] for e in result if e] == expected[0], (
        f"place_value order mismatch for {value=} slots={slots}: {result=}"
    )
    assert index == expected[1], f"place_value index mismatch for {value=} slots={slots}: {index=}"


@pytest.mark.parametrize(
    ("entries", "value", "prefer", "expected"),
    [
        # Direct replacement wins over the nearest-slot trial (20 is nearer to
        # slot 0's 0 than to slot 1's 100, yet slot 1 is the fill target).
        pytest.param([(0, "a"), (100, "b")], 20, 1, ([0, 20], 1), id="prefer-beats-nearest"),
        # A target placement that would invert the order falls back to sorted trials.
        pytest.param(
            [(10, "a"), (20, "b"), (30, "c")], 25, 0, ([10, 25, 30], 1), id="prefer-fallback-sorted"
        ),
    ],
)
def test_place_value_prefer_fills_target_slot(entries, value, prefer, expected):
    placed = place_value(entries, value, "x", slots=[0, 1], prefer=prefer)
    assert placed is not None, f"place_value rejected {value=} with {entries=} {prefer=}"
    result, index = placed
    assert [e[0] for e in result if e] == expected[0], (
        f"place_value prefer mismatch for {value=} {prefer=}: {result=}"
    )
    assert index == expected[1], f"place_value prefer index mismatch for {value=} {prefer=}: {index=}"


@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
@pytest.mark.parametrize("like_kind", ["none", "datetime64", "str"])
def test_encode_cell_datetime64_has_no_unit_fraction(unit, like_kind):
    """Regression: a raw/cast ``datetime64[ms|us|ns]`` cell showed ``.000…`` in the editor.

    The full sample time is preserved end-to-end: exact seconds stay plain (no
    spurious unit fraction), a real sub-second fraction stays with trailing
    zeros trimmed (``.500``/``.600000`` → ``.5``/``.6``) — never truncated.
    """
    xo = np.datetime64("2026-12-17T08:48:28", unit)
    like = {
        "none": None,
        "datetime64": np.datetime64("2026-01-01T00:00:00", unit),
        "str": "2026-01-01 00:00:00",
    }[like_kind]
    assert encode_cell(xo, like) == "2026-12-17 08:48:28", f"unit fraction leaked for {unit=} {like_kind=}"
    assert encode_cell(np.datetime64("2026-12-17T08:48:28.500", unit), like) == "2026-12-17 08:48:28.5", (
        f"sub-second fraction must be preserved trimmed for {unit=} {like_kind=}"
    )
    dt_like = np.datetime64("2026-01-01T00:00:00", "us").item()
    assert encode_cell(xo, dt_like) == np.datetime64("2026-12-17T08:48:28", "us").item()
    assert (
        encode_cell(np.datetime64("2026-12-17T08:48:28.500", unit), dt_like)
        == np.datetime64("2026-12-17T08:48:28.500", "us").item()
    ), "datetime fraction must be preserved, not truncated"


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        pytest.param([1, 3, 5, None], [(1, 3), (5, 10)], id="complete-and-open-end"),
        pytest.param([None, 3], [(0, 3)], id="open-start"),
        pytest.param([], [], id="empty-row"),
    ],
)
def test_windows_from_values(values, expected):
    assert windows_from_values(values, lo=0, hi=10) == expected, (
        f"window derivation mismatch for {values=}: {windows_from_values(values, lo=0, hi=10)=}"
    )


def test_inside_columns_marks_inclusive_window():
    mask = inside_columns([(1, 3)], w=10, x0=0, sx=1)
    assert mask.tolist() == [False, True, True, True, False, False, False, False, False, False], (
        f"inside_columns mismatch: {mask=}"
    )


def _cfg(coefs: bool = True) -> dict:
    cfg: dict = {"raw": {"text_type": "i"}}
    if coefs:
        cfg["coefficients"] = {
            "Ag": np.eye(3).tolist(),
            "Cg": [0, 0, 0],
            "Ah": np.eye(3).tolist(),
            "Ch": [0, 0, 0],
            "Vabs": {"k": [10, -10, -10, -3, 3], "switch_to_linear": 80, "version": "trigonometric(incl)"},
        }
    return cfg


def _page(path, cfg, *, max_points=0, row_offset=None, row_count=None):
    prepared, matrix = prepare_plot_coefs(path, cfg, pcid="i_01", text_type="i")
    return load_plot_page(
        path,
        cfg,
        PlotWindow(
            max_points=max_points,
            page_rows=100,
            row_offset=row_offset,
            row_count=row_count,
        ),
        pcid="i_01",
        text_type="i",
        prepared_coefs=prepared,
        coef_zeroing_matrix=matrix,
        use_cache=False,
    )


def test_page_exposes_computed_and_raw_channels(tmp_path):
    clear_cache()
    path = tmp_path / "sample.txt"
    path.write_text(_SAMPLE, encoding="utf-8")
    cfg = _cfg()
    page = _page(path, cfg)
    data = plot_data_from_page(page, path)
    assert data is not None, "sample TCM page must convert to plot data"
    assert data.time.size == 3, f"unexpected row count: {data.time.size=}"
    assert {"Ve", "Vn", "Vabs", "Direction", "GsumMinus1", "Inclination", "Az - 1"} <= set(
        channel_names(data)
    ), f"missing computed channels: {channel_names(data)=}"
    assert {"Ax", "Ay", "Az", "Temp", "Battery"} <= set(channel_names(data, raw=True)), (
        f"missing raw channels: {channel_names(data, raw=True)=}"
    )
    assert np.isfinite(data.computed["GsumMinus1"]).all(), f"magnitude must be finite: {data.computed}"
    assert "GsumMinus1" not in channel_names(data, raw=True), "raw mode must not expose magnitude"


def test_azimuth_shift_array_is_scalarised(tmp_path):
    clear_cache()
    path = tmp_path / "sample.txt"
    path.write_text(_SAMPLE, encoding="utf-8")
    cfg = _cfg()
    cfg["coefficients"]["azimuth_shift_deg"] = np.array([12.0])
    data = plot_data_from_page(_page(path, cfg), path)
    assert data is not None and "Ve" in data.computed, (
        f"array-valued azimuth_shift_deg must not break velocity: {data.computed.keys() if data else None}"
    )


def test_run_dataset_reuses_bundle_channels():
    time = np.array(["2026-01-01T00:00:00", "2026-01-01T00:00:01"], dtype="datetime64[s]")
    ds = xr.Dataset(
        {name: ("time", np.array([1.0, 1.0])) for name in ("Ax", "Ay", "Az", "Mx", "My", "Mz")},
        coords={"time": time},
    )
    data = plot_data_from_dataset(ds, _cfg())
    assert data is not None, "Run dataset must convert to plot data without re-reading"
    assert set(channel_names(data)) >= {"Ve", "Vn", "GsumMinus1", "Az - 1"}, (
        f"Run dataset computed channels missing: {channel_names(data)=}"
    )
    assert np.array_equal(data.time, time), "Run dataset time must be reused"


def test_default_selection_and_raw_mode_traces(tmp_path):
    clear_cache()
    path = tmp_path / "sample.txt"
    path.write_text(_SAMPLE, encoding="utf-8")
    data = plot_data_from_page(_page(path, _cfg()), path)
    assert data is not None
    assert default_selection(data, raw=False) == {"Ve", "Vn"}, (
        f"computed default must be its first two channels: {default_selection(data, raw=False)=}"
    )
    assert default_selection(data, raw=True) == {"Ax", "Ay"}, (
        f"raw default must be its first two channels: {default_selection(data, raw=True)=}"
    )
    selected = traces_for(data, {"Temp"}, raw=True)
    assert [t.label for t in selected] == ["Temp"], f"raw selected trace mismatch: {selected=}"


@pytest.mark.parametrize(
    ("token", "description"),
    [
        ("csv_load", "GUI adapter must not parse CSV directly"),
        ("incl_calc", "GUI adapter must not import physics"),
        ("polyval2d", "GUI adapter must not recompute pressure"),
        ("pd.read_csv", "GUI adapter must not read frames"),
    ],
)
def test_gui_adapter_has_no_loader_or_physics_duplication(token, description):
    source = FsPath(__import__("tcm_gui.plot.data", fromlist=["data"]).__file__).read_text(encoding="utf-8")
    assert token not in source, f"{description}: found {token!r} in tcm_gui/plot/data.py"


def test_plot_loader_has_no_direct_physics_calls():
    source = FsPath(__import__("tcm._xr.plot", fromlist=["plot"]).__file__).read_text(encoding="utf-8")
    assert "polyval2d" not in source and not re.search(r"(?<!incl_)calc\.", source), (
        "tcm/_xr/plot.py must delegate physics to physical.* only"
    )


def test_bundle_adapter_keeps_arrays_unchanged():
    time = np.array(["2026-01-01T00:00:00", "2026-01-01T00:00:01"], dtype="datetime64[ns]")
    bundle = {"time": time, "raw": {"Ax": np.array([1.0, 2.0])}, "computed": {"Ve": np.array([3.0, 4.0])}}
    data = plot_data_from_bundle(bundle)
    assert data is not None and np.shares_memory(data.time, time), (
        "plot_data_from_bundle must not remap or copy aligned arrays"
    )


def test_bundle_adapter_decimates_in_worker_path():
    n = 20_000
    time = np.datetime64("2026-01-01T00:00:00", "ms") + np.arange(n).astype("timedelta64[ms]")
    bundle = {
        "time": time,
        "raw": {"Ax": np.sin(np.linspace(0, 10, n)), "Ay": np.cos(np.linspace(0, 10, n))},
        "computed": {"Ve": np.linspace(-1, 1, n), "Vn": np.linspace(1, -1, n)},
    }
    data = plot_data_from_bundle(bundle, max_points=1_000)
    assert data is not None and data.time.size <= 1_000, (
        f"worker-side Run decimation must bound arrays: {data.time.size=}"
    )
    assert all(v.size == data.time.size for v in {**data.raw, **data.computed}.values()), (
        "all Run channels must share the decimated index"
    )


def test_log_plot_click_uses_color_tag():
    class _Log:
        def __init__(self):
            self.tags: dict[str, dict] = {}
            self.lines: list[tuple[str, tuple]] = []

        def tag_configure(self, tag, **kwargs):
            self.tags[tag] = kwargs

        def config(self, **_kwargs):
            pass

        def insert(self, _index, text, tags):
            self.lines.append((text, tags))

        def see(self, _index):
            pass

    host = SimpleNamespace(_log=_Log(), _log_autoscroll=True)
    AppPlotMixin.log_plot_click(host, "time, Temp=1", "#ff0000")
    assert host._log.tags["plot_ff0000"]["foreground"] == "#ff0000", (
        f"colored tag mismatch: {host._log.tags=}"
    )
    assert host._log.lines == [("time, Temp=1\n", ("plot_ff0000",))], (
        f"log line missing color tag: {host._log.lines=}"
    )


def test_plot_hover_bindtag_runs_before_canvas_break():
    class _Canvas:
        def __init__(self):
            self.class_binds: list[tuple[str, str]] = []
            self.tags = ("canvas", "root", "all")

        def bind_class(self, tag, sequence, _func, **_kwargs):
            self.class_binds.append((tag, sequence))

        def bindtags(self, tags=None):
            if tags is not None:
                self.tags = tuple(tags)
            return self.tags

    canvas = _Canvas()
    host = SimpleNamespace(
        _plot_hover_tag_ready=False,
        _on_plot_legend_motion=lambda _event: None,
        _on_stage_tree_motion=lambda _event=None: None,
        _on_plot_legend_leave=lambda _event=None: None,
    )
    cs = SimpleNamespace(_time_plot=SimpleNamespace(cv=canvas))
    AppPlotMixin._bind_plot_hover(host, cs)
    assert canvas.tags[0] == "PlotLegendHover", f"hover tag must precede the widget: {canvas.tags=}"
    assert [seq for _tag, seq in canvas.class_binds].count("<Motion>") == 2, (
        f"legend and stage-tree motion must both precede the canvas: {canvas.class_binds=}"
    )
    AppPlotMixin._bind_plot_hover(host, cs)  # idempotent per canvas
    assert canvas.tags.count("PlotLegendHover") == 1, f"tag added twice: {canvas.tags=}"


def test_run_overlay_drop_starts_below_plot_area():
    class _Button:
        def winfo_reqheight(self):
            return 28

    class _XScroll:
        def winfo_y(self):
            return 200

        def winfo_ismapped(self):
            return True

    class _MainTable:
        def winfo_y(self):
            return 0

        def winfo_height(self):
            return 300

    class _Sheet:
        xscroll, MT = _XScroll(), _MainTable()

        def winfo_rooty(self):
            return 100

    class _Log:
        def winfo_rooty(self):
            return 310

    class _Host(AppRunMixin):
        pass

    host = _Host()
    host._run_btn, host._log = _Button(), _Log()
    host._pages = {"p": SimpleNamespace(sh=_Sheet())}
    host._current = "p"
    assert host._run_overlay_top() == -9, "Run's top must sit 1 px below the plot area"
    assert host._run_overlay_drop() == 10, "both overlays shift by the same drop"


def test_res_spans_keep_the_best_resolution():
    """A later page never downgrades a region: on overlap the finer seconds-per-sample wins."""
    spans = add_res_span([], (0.0, 100.0), 10.0)
    spans = add_res_span(spans, (50.0, 150.0), 1.0)
    assert spans == [(0.0, 50.0, 10.0), (50.0, 150.0, 1.0)], f"{spans=}"


def test_a_coarse_page_never_downgrades_a_detailed_region():
    spans = add_res_span([], (50.0, 60.0), 0.1)  # a detailed page first
    spans = add_res_span(spans, (0.0, 100.0), 10.0)  # then a wide overview
    assert unresolved_parts(spans, (0.0, 100.0), needed=1.0) == ((0.0, 50.0), (60.0, 100.0)), f"{spans=}"


def test_res_spans_boundaries_are_exact():
    """Only the recorded bounds resolve: no margin at either edge."""
    spans = add_res_span([], (10.0, 20.0), 1.0)
    assert unresolved_parts(spans, (0.0, 30.0), needed=1.0) == ((0.0, 10.0), (20.0, 30.0)), f"{spans=}"
