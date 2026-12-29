"""Windowed plotting: row/time window derivation, coalescing and retry limits."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import tcm_gui.sheet.plot as sheet_plot
from tcm._xr.plot import PlotPage, PlotWindow, clear_cache, get_row_time_map
from tcm_gui.plot.data import (
    PlotData,
    PlotSource,
    count_within,
    epoch_pair,
    merge_pages,
    unresolved_parts,
)
from tcm_gui.plot.sources import OutputSource, source_time_bounds
from tcm_gui.sheet.plot import SheetPlotMixin


class _FakeSh:
    def __init__(self) -> None:
        self.jobs: dict[str, object] = {}
        self._next = 0

    def winfo_exists(self) -> bool:
        return True

    def _add(self, fn) -> str:
        self._next += 1
        job = f"job{self._next}"
        self.jobs[job] = fn
        return job

    def after(self, _ms, fn):
        return self._add(fn)

    def after_idle(self, fn):
        return self._add(fn)

    def after_cancel(self, job) -> None:
        self.jobs.pop(job, None)

    def run(self, job) -> None:
        self.jobs.pop(job)()


class _FakeSheet(SheetPlotMixin):
    def __init__(self, path) -> None:
        self._cfg = {"raw": {"path": str(path)}}
        self.sh = _FakeSh()
        self._init_plot()

    def _notify_plot_ready(self) -> None:
        self.ready = True


def _epoch(iso: str) -> float:
    return np.datetime64(iso, "ns").astype("int64") / 1e9


def _page(*, t0: str, t1: str, row_offset=0, row_count=100, anchors=()) -> PlotPage:
    time = np.array([t0], dtype="datetime64[ns]")
    return PlotPage(
        time=time,
        raw={},
        computed={},
        time_bounds=(t0, t1),
        decimated=False,
        has_prev=row_offset is not None and row_offset > 0,
        has_next=True,
        row_offset=row_offset,
        row_count=row_count,
        filled_rows=row_count,
        anchors=anchors,
    )


@pytest.fixture
def csv_path(tmp_path):
    path = tmp_path / "probe.txt"
    path.write_text("x", encoding="utf-8")
    clear_cache()
    yield path
    clear_cache()


def test_csv_pan_keeps_visible_rows_and_bounded_preroll(csv_path):
    sheet = _FakeSheet(csv_path)
    t0, t1 = "2024-01-01T00:00:00", "2024-01-01T00:01:40"
    row_map = get_row_time_map(csv_path)
    row_map.seed(t0, t1, 1000)
    x0, x1 = _epoch(t0) + 50, _epoch(t0) + 60
    win = sheet._window_for_view((x0, x1))
    assert win is not None and win.row_offset is not None, f"CSV pan must stay row-addressed: {win=}"
    visible = row_map.rows_for_span(x0, x1)
    assert visible is not None and win.row_count == visible[1] - visible[0], (
        f"row_count must be the visible span; preroll is separate: {win=} {visible=}"
    )
    assert win.preroll_rows <= win.max_points, f"preroll bounded by the display budget: {win=}"
    assert win.time_start == "2024-01-01T00:00:50", f"requested time kept as soft target: {win.time_start=}"


def test_csv_wide_zoom_out_uses_time_overview(csv_path):
    sheet = _FakeSheet(csv_path)
    t0, t1 = "2024-01-01T00:00:00", "2024-01-01T00:01:40"
    row_map = get_row_time_map(csv_path)
    row_map.seed(t0, t1, 10_000_000)
    win = sheet._window_for_view((_epoch(t0), _epoch(t1)))
    assert win is not None and win.row_offset is None, f"wide zoom-out must fall back to time mode: {win=}"
    assert win.time_start and win.time_end, f"time overview must keep the requested span: {win=}"


def test_csv_degenerate_row_span_uses_time_overview(csv_path):
    sheet = _FakeSheet(csv_path)
    t0, t_tail = "2022-11-03T07:52:32", "2020-07-16T16:45:29"
    row_map = get_row_time_map(csv_path)
    row_map.seed(t0, t_tail, 10_000_000)  # stale inverted scan edge
    row_map.update(0, 1, t0, t0)  # the one-row page it caused
    win = sheet._window_for_view((_epoch(t0) + 36_000, _epoch(t0) + 40_000))
    assert win is not None and win.row_offset is None, (
        f"a degenerate row span must stream by time, not request a 1-row page: {win=}"
    )
    assert win.time_start and win.time_end, f"time overview must keep the requested span: {win=}"


def test_narrow_row_limited_page_streams_exact_time_range(csv_path, monkeypatch):
    sheet = _FakeSheet(csv_path)
    requested = PlotWindow(
        time_start="2022-11-03T10:44:31",
        time_end="2022-11-03T11:18:31",
        max_points=4000,
        page_rows=200_000,
        row_offset=0,
        row_count=2,
    )
    page = PlotPage(
        time=np.array(["2022-11-03T10:50:00", "2022-11-03T10:50:01"], dtype="datetime64[ns]"),
        raw={},
        computed={},
        time_bounds=("2022-11-03T10:50:00", "2022-11-03T10:50:01"),
        decimated=False,
        has_prev=True,
        has_next=True,
        row_offset=10_000,
        row_count=2,
        filled_rows=2,
    )
    clamps = []
    monkeypatch.setattr(sheet, "_clamp_view_to_page", lambda p: clamps.append(p))
    corrective = sheet._corrective_window(page, requested, move=False)
    assert corrective is not None and corrective.row_offset is None, (
        f"a narrow row-limited page must stream the exact time range: {corrective=}"
    )
    assert corrective.time_start == requested.time_start and corrective.time_end == requested.time_end
    assert not clamps, "a page inside the view must never clamp it"

    sheet._plot_retry_used = False
    early = replace(page, time_bounds=("2022-11-03T07:00:00", "2022-11-03T07:10:00"))
    fresh = sheet._corrective_window(early, requested, move=False)
    assert fresh is not None and fresh.row_offset is None, (
        f"a fresh gesture view must stream its exact range, never shift: {fresh=}"
    )
    assert (fresh.time_start, fresh.time_end) == (requested.time_start, requested.time_end)
    assert not clamps, "a fresh gesture view must never be clamped"
    assert sheet._corrective_window(early, requested, move=False) is None, "one corrective retry only"
    sheet._plot_retry_used = False
    assert sheet._corrective_window(early, requested) is not None, "a settled view may move to the data"


def test_short_duration_uses_unit_abbreviations():
    from tcm_gui.sheet.plot import _fmt_dur

    assert _fmt_dur(np.timedelta64(400, "ms")) == "400ms"
    assert _fmt_dur(np.timedelta64(40, "s")) == "40.0s"
    assert _fmt_dur(np.timedelta64(25, "m")) == "25.0m"
    assert _fmt_dur(np.timedelta64(2, "h")) == "2.0h"
    assert _fmt_dur(np.timedelta64(3, "D")) == "3.0D"


@pytest.mark.parametrize(
    "bounds",
    [("", ""), ("2022-11-03T10:50:00", "2022-11-03T10:50:01")],
    ids=["no-samples", "valid"],
)
def test_bounds_epoch_maps_page_bounds(bounds):
    expected = (
        None
        if not all(bounds)
        else tuple(datetime.fromisoformat(v).replace(tzinfo=timezone.utc).timestamp() for v in bounds)
    )
    actual = sheet_plot._bounds_epoch(bounds)
    assert actual == expected, f"{bounds=}: {expected=!r}, {actual=!r}"


def test_row_map_records_time_streamed_anchors(csv_path):
    sheet = _FakeSheet(csv_path)
    t_a, t_b = "2022-11-03T10:44:31", "2022-11-03T11:18:31"
    page = PlotPage(
        time=np.array([t_a, t_b], dtype="datetime64[ns]"),
        raw={},
        computed={},
        time_bounds=(t_a, t_b),
        decimated=False,
        has_prev=True,
        has_next=True,
        anchors=((100, np.datetime64(t_a, "ns")), (200, np.datetime64(t_b, "ns"))),
    )
    sheet._update_row_map(page)
    row_map = get_row_time_map(csv_path)
    assert row_map.time_to_row(t_a) == 100 and row_map.time_to_row(t_b) == 200, (
        "streamed anchors must refine the row map"
    )


def test_chunk_progress_uses_the_row_map_plan(csv_path):
    """Time-streamed progress has the same sampled-line denominator as the stage tree."""
    sheet = _FakeSheet(csv_path)
    row_map = get_row_time_map(csv_path)
    row_map.seed("2024-01-01T00:00:00", "2024-01-01T01:00:00", 12_000)
    window = PlotWindow(time_start="2024-01-01T00:10:00", time_end="2024-01-01T00:20:00", page_rows=1000)
    page = _page(
        t0="2024-01-01T00:10:00",
        t1="2024-01-01T00:11:00",
        row_offset=None,
        anchors=(
            (1000, np.datetime64("2024-01-01T00:10:00")),
            (1500, np.datetime64("2024-01-01T00:11:00")),
        ),
    )
    assert sheet._plot_chunk_progress(page, window) == (2, 4), (
        f"rows up to the window end are the plan: {sheet._plot_chunk_progress(page, window)=}"
    )


def test_poll_forwards_chunk_progress(csv_path, mocker):
    sheet = _FakeSheet(csv_path)
    get_row_time_map(csv_path).seed("2024-01-01T00:00:00", "2024-01-01T01:00:00", 12_000)
    seen = []
    sheet.on_plot_progress = lambda done, total: seen.append((done, total))
    mocker.patch.object(sheet, "_apply_partial")
    requested = PlotWindow(time_start="2024-01-01T00:10:00", time_end="2024-01-01T00:20:00", page_rows=1000)
    page = _page(
        t0="2024-01-01T00:10:00",
        t1="2024-01-01T00:11:00",
        row_offset=None,
        anchors=(
            (1000, np.datetime64("2024-01-01T00:10:00")),
            (1500, np.datetime64("2024-01-01T00:11:00")),
        ),
    )
    sheet._plot_token = 5
    sheet._plot_loading = True
    sheet._plot_queue.put((5, requested, False, page, None, True))
    sheet._poll_plot_load()
    assert seen == [(2, 4)], f"the chunk plan must reach the stage bar: {seen=}"


def test_burst_density_comes_from_metadata(csv_path):
    """burst_dt/bursts_t metadata turn row interpolation into active-time interpolation."""
    sheet = _FakeSheet(csv_path)
    sheet._metadata = ["p", "b", "bd", "s", 0, 0, "t0", "t1", 60, 600, ""]
    row_map = get_row_time_map(csv_path)
    row_map.seed("2024-01-01T00:00:00", "2024-01-01T01:00:00", 12_000)
    plain = row_map.rows_for_span("2024-01-01T00:20:00", "2024-01-01T00:20:10")
    sheet._apply_burst_density(row_map)
    burst = row_map.rows_for_span("2024-01-01T00:20:00", "2024-01-01T00:20:10")
    assert plain is not None and burst is not None
    assert burst[0] == plain[0] == 4000, f"both agree at a period-aligned point: {plain=} {burst=}"
    assert burst[1] - burst[0] >= 9 * (plain[1] - plain[0]), (
        f"60/600 duty is ~10x denser than wall time: {plain=} {burst=}"
    )


def test_nc_pan_uses_time_window_even_with_row_map(tmp_path):
    sheet = _FakeSheet(tmp_path / "probe.nc")
    win = sheet._window_for_view((100.0, 200.0))
    assert win is not None and win.row_offset is None and win.time_start, (
        f"NC paging is time-addressed: {win=}"
    )


def test_source_switch_keeps_first_two_default_per_source(csv_path):
    sheet = _FakeSheet(csv_path)
    sheet._plot_data = PlotData(
        path=csv_path,
        time=np.array([0.0]),
        raw={"Ax": np.array([1.0]), "Ay": np.array([2.0]), "Az": np.array([3.0])},
        computed={"Ve": np.array([0.1]), "Vn": np.array([0.2]), "Vabs": np.array([0.3])},
        row_count=1,
    )
    sheet._plot_source = PlotSource.RAW
    sheet._sync_plot_selection(reset=True)
    assert sheet._plot_selected == {"Ax", "Ay"}, f"raw default mismatch: {sheet._plot_selected=}"
    sheet._plot_selected = {"Az"}
    sheet._remember_plot_selection()
    sheet._plot_source = PlotSource.LIVE_CALC
    sheet._sync_plot_selection(reset=True)
    assert sheet._plot_selected == {"Ve", "Vn"}, f"computed default mismatch: {sheet._plot_selected=}"
    sheet._plot_source = PlotSource.RAW
    sheet._sync_plot_selection(reset=True)
    assert sheet._plot_selected == {"Az"}, f"per-source choice must survive: {sheet._plot_selected=}"


def test_corrective_retry_moves_once_and_never_loops(csv_path):
    sheet = _FakeSheet(csv_path)
    requested = PlotWindow(
        time_start="2024-01-01T01:00:00",
        time_end="2024-01-01T01:01:00",
        row_offset=0,
        row_count=50,
        page_rows=200_000,
    )
    page = _page(t0="2024-01-01T00:00:00", t1="2024-01-01T00:10:00", row_offset=0, row_count=100)
    corrective = sheet._corrective_window(page, requested)
    assert corrective is not None and corrective.row_offset == 100, (
        f"left-of-view page must retry forward by its filled rows: {corrective=}"
    )
    assert sheet._plot_retry_used is True, "one corrective request must mark the gesture"
    assert sheet._corrective_window(page, requested) is None, "a gesture must not loop retries"


def test_poll_applies_page_and_discards_stale_token(csv_path, mocker):
    sheet = _FakeSheet(csv_path)
    applied = mocker.patch.object(sheet, "_apply_page")
    requested = PlotWindow(row_offset=5, row_count=100, page_rows=200_000)
    page = _page(t0="2024-01-01T00:00:00", t1="2024-01-01T00:10:00", row_offset=5)
    sheet._plot_loading = True
    sheet._plot_token = 7
    sheet._plot_queue.put((6, requested, False, page, None, False))
    sheet._poll_plot_load()
    applied.assert_not_called()
    assert sheet._plot_loading is True, "stale result must leave the newer load in flight"

    sheet._plot_queue.put((7, requested, False, page, "sig", False))
    sheet._poll_plot_load()
    applied.assert_called_once()
    assert sheet._plot_loading is False and sheet._plot_page is page, (
        f"fresh result must be applied: {sheet._plot_loading=} {sheet._plot_page=}"
    )


def test_poll_logs_worker_failure(csv_path, caplog):
    """A failed page load surfaces as an ERROR on the Tk thread, not as a silently blank plot."""
    sheet = _FakeSheet(csv_path)
    requested = PlotWindow(row_offset=5, row_count=100, page_rows=200_000)
    sheet._plot_token = 7
    sheet._plot_loading = True
    sheet._plot_errors[7] = "plot page failed for probe.txt: AssertionError: boom"
    sheet._plot_queue.put((7, requested, False, None, None, False))
    with caplog.at_level(logging.ERROR):
        sheet._poll_plot_load()
    assert "plot page failed for probe.txt: AssertionError: boom" in caplog.text
    assert sheet._plot_loading is False and 7 not in sheet._plot_errors


def test_partial_preview_keeps_load_busy(csv_path, mocker):
    """A chunk preview updates the view without settling the in-flight request."""
    sheet = _FakeSheet(csv_path)
    applied = mocker.patch.object(sheet, "_apply_page")
    partial = mocker.patch.object(sheet, "_apply_partial")
    requested = PlotWindow(row_offset=0, row_count=100, page_rows=200_000)
    page = _page(t0="2024-01-01T00:00:00", t1="2024-01-01T00:00:05")
    sheet._plot_token = 9
    sheet._plot_loading = True
    sheet._plot_queue.put((9, requested, False, page, None, True))

    sheet._poll_plot_load()

    partial.assert_called_once_with(page, requested)
    applied.assert_not_called()
    assert sheet._plot_loading is True, "a preview must not settle the in-flight load"


def test_stale_page_is_discarded_for_latest_target(csv_path, mocker):
    sheet = _FakeSheet(csv_path)
    apply = mocker.patch.object(sheet, "_apply_page")
    requested = PlotWindow(row_offset=5, row_count=100, page_rows=200_000)
    target = PlotWindow(row_offset=200, row_count=100, page_rows=200_000)
    sheet._plot_token = 1
    sheet._plot_loading = True
    sheet._plot_target_window = target
    request = mocker.patch.object(sheet, "_request_page")
    sheet._plot_queue.put(
        (
            1,
            requested,
            False,
            _page(t0="2024-01-01T00:00:00", t1="2024-01-01T00:10:00", row_offset=5),
            None,
            False,
        )
    )
    sheet._poll_plot_load()
    apply.assert_not_called()
    assert request.call_args_list == [mocker.call(target, reset_view=False)], (
        f"latest target must replace the stale page: {request.call_args_list=}"
    )


def test_rapid_gestures_debounce_to_latest(csv_path, mocker):
    sheet = _FakeSheet(csv_path)
    t0, t1 = "2024-01-01T00:00:00", "2024-01-01T00:10:00"
    get_row_time_map(csv_path).seed(t0, t1, 10_000)
    request = mocker.patch.object(sheet, "_request_page")
    sheet._on_view_changed((_epoch(t0) + 10, _epoch(t0) + 20))
    first = sheet._plot_target_window
    sheet._on_view_changed((_epoch(t0) + 30, _epoch(t0) + 40))
    latest = sheet._plot_target_window
    assert latest != first and len(sheet.sh.jobs) == 1, "a burst must keep one debounce job"
    sheet.sh.run(next(iter(sheet.sh.jobs)))
    assert request.call_args_list == [mocker.call(latest, reset_view=False)], (
        f"only the latest gesture may load: {request.call_args_list=}"
    )


def test_missing_span_skips_a_fully_loaded_view():
    assert SheetPlotMixin._plot_missing_span((10.0, 20.0), (0.0, 30.0)) is None


def test_missing_span_pans_from_the_loaded_edge_with_lookahead():
    lo, hi = SheetPlotMixin._plot_missing_span((15.0, 25.0), (0.0, 20.0))  # pan right past 20
    assert lo == 20.0, f"only the unloaded side is fetched: {(lo, hi)=}"
    assert (lo, hi) == (20.0, 35.0), f"half a view ahead, ≥ 1.5 views from the edge: {(lo, hi)=}"
    assert SheetPlotMixin._plot_missing_span((5.0, 15.0), (10.0, 30.0)) == (-5.0, 10.0), (
        "pan left is symmetric"
    )


def test_missing_span_ignores_an_edge_sliver():
    """The source extent is a hair wider than its data: a few pixels must not trigger a read."""
    assert SheetPlotMixin._plot_missing_span((0.0, 1000.0), (2.0, 998.0)) is None
    assert SheetPlotMixin._plot_missing_span((10.0, 1030.0), (0.0, 1000.0)) == (1000.0, 2530.0), (
        "a real gap still loads from the edge"
    )


def test_missing_span_zoom_out_loads_around_the_view():
    assert SheetPlotMixin._plot_missing_span((0.0, 100.0), (40.0, 60.0)) == (-50.0, 150.0)


def test_missing_span_fast_pan_covers_the_whole_view():
    lo, hi = SheetPlotMixin._plot_missing_span((90.0, 190.0), (0.0, 100.0))
    assert lo == 100.0 and hi == 250.0, f"a fast pan still reaches the view plus look-ahead: {(lo, hi)=}"


def test_missing_window_loads_only_past_the_loaded_edge(csv_path):
    sheet = _FakeSheet(csv_path)
    t0, t1 = _epoch("2024-01-01T00:00:00"), _epoch("2024-01-01T00:10:00")
    sheet._plot_data = PlotData(
        path=csv_path,
        time=np.array(["2024-01-01T00:00:00", "2024-01-01T00:10:00"], dtype="datetime64[ns]"),
        raw={},
        computed={},
        row_count=2,
    )
    sheet._plot_page = _page(t0="2024-01-01T00:00:00", t1="2024-01-01T00:10:00")
    assert sheet._plot_missing_window((t0 + 60, t1 - 60)) is None, "a loaded view must not reload"
    window = sheet._plot_missing_window((t1 - 60, t1 + 40))
    assert window is not None and window.row_offset is None, f"{window=}"
    assert (window.time_start, window.time_end) == ("2024-01-01T00:10:00", "2024-01-01T00:12:30"), (
        f"load starts at the loaded edge with half a view of margin: {window=}"
    )


def test_pan_back_inside_loaded_data_drops_the_pending_target(csv_path):
    sheet = _FakeSheet(csv_path)
    sheet._plot_data = PlotData(path=csv_path, time=np.array([0.0, 100.0]), raw={}, computed={})
    sheet._plot_page = _page(t0="1970-01-01T00:00:00", t1="1970-01-01T00:01:40")
    sheet._on_view_changed((110.0, 130.0))  # past the loaded edge: a target is scheduled
    assert sheet._plot_target_window is not None and sheet.sh.jobs, f"{sheet._plot_target_window=}"
    sheet._on_view_changed((10.0, 30.0))  # back inside: nothing left to load
    assert sheet._plot_target_window is None and not sheet.sh.jobs, (
        f"a stale target must not load after the view returned: {sheet._plot_target_window=}"
    )


def test_zoom_in_inside_loaded_data_reloads_the_view_finer(csv_path):
    """A loaded range may be decimated to max_points: zooming in must fetch its rows again."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_data = PlotData(path=csv_path, time=np.array([0.0, 100.0]), raw={}, computed={})
    sheet._plot_page = replace(_page(t0="1970-01-01T00:00:00", t1="1970-01-01T00:01:40"), decimated=True)
    sheet._on_view_changed((10.0, 90.0))  # first notify
    sheet._on_view_changed((30.0, 50.0))  # zoom in, inside the wide decimated range
    window = sheet._plot_target_window
    assert window is not None, "a zoom-in must reload the view at a finer resolution"
    assert (window.time_start, window.time_end) == (sheet._epoch_to_iso(30.0), sheet._epoch_to_iso(50.0))


def test_zoom_in_after_a_rebuild_reloads_a_decimated_page(csv_path):
    """The user's case: the first gesture after a tab show has no previous view to compare."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_data = PlotData(path=csv_path, time=np.array([0.0, 100.0]), raw={}, computed={})
    sheet._plot_last_xlim = None  # a rebuild dropped the view history
    sheet._plot_page = replace(_page(t0="2024-01-01T00:00:00", t1="2024-01-01T01:40:00"), decimated=True)
    sheet._on_view_changed((10.0, 20.0))  # a 10 s view inside a 100 min decimated page
    assert sheet._plot_target_window is not None, "a decimated page cannot show the zoomed view"


def test_zoom_in_inside_a_full_page_requests_nothing(csv_path):
    sheet = _FakeSheet(csv_path)
    sheet._plot_data = PlotData(path=csv_path, time=np.array([0.0, 100.0]), raw={}, computed={})
    sheet._plot_last_xlim = None
    sheet._plot_page = _page(t0="1970-01-01T00:00:00", t1="1970-01-01T00:03:20")  # not decimated
    sheet._on_view_changed((10.0, 20.0))
    assert sheet._plot_target_window is None, "a full-resolution page already holds the view"


def test_pan_at_the_same_zoom_inside_loaded_data_requests_nothing(csv_path):
    sheet = _FakeSheet(csv_path)
    sheet._plot_data = PlotData(path=csv_path, time=np.array([0.0, 100.0]), raw={}, computed={})
    sheet._plot_page = _page(t0="1970-01-01T00:00:00", t1="1970-01-01T00:03:20")
    sheet._on_view_changed((10.0, 90.0))
    sheet._on_view_changed((20.0, 100.0))  # same width, still inside the loaded extent
    assert sheet._plot_target_window is None and not sheet.sh.jobs, "a loaded pan must not reload"


def test_output_window_requests_only_the_missing_part(csv_path):
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    sheet._time_plot = SimpleNamespace(xlim=(10.0, 20.0))
    sheet._plot_output_page = _page(t0="1970-01-01T00:00:10", t1="1970-01-01T00:00:15")
    sheet._plot_output_data = PlotData(
        path=csv_path,
        time=np.array([10.0, 15.0]),
        raw={},
        computed={},
        row_count=2,
    )
    window = sheet._output_window()
    assert window is not None, f"{window=}"
    assert (window.time_start, window.time_end) == (sheet._epoch_to_iso(15.0), sheet._epoch_to_iso(30.0)), (
        f"output loads from its own loaded edge too: {window=}"
    )


def test_pan_into_the_merged_halo_requests_and_tints(csv_path, mocker):
    """The display halo may be old resolution: a pan into it must load and tint, not look loaded."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    requested = mocker.patch.object(sheet, "_request_output_page")
    t0 = _epoch("2024-01-01T00:00:00")
    # The merged data reaches far past the view (a halo from earlier pages) ...
    sheet._plot_output_data = PlotData(
        path=csv_path, time=np.array([t0, t0 + 20_000.0]), raw={}, computed={"Vabs": np.zeros(2)}
    )
    # ... but the page that actually settled only covered the first 1000 s.
    sheet._plot_output_page = _page(t0="2024-01-01T00:00:00", t1="2024-01-01T00:16:40")
    stale: list = []
    view = (t0 + 5000, t0 + 15_000)
    sheet._time_plot = SimpleNamespace(xlim=view, set_stale=stale.append)
    sheet._on_view_changed(view)
    assert requested.called, "the pan must ask for the uncovered part"
    assert sheet._output_window() is not None, "a pan into the halo must still request"
    assert stale and stale[-1] is not None, f"the uncovered part must be tinted: {stale=}"


def test_output_pan_loads_the_revealed_side_end_to_end(csv_path, tmp_path, mocker):
    """The real chain after a pan: request, worker read, poll, extent grows past the view.

    The merged halo already reaches past the view, but the settled page does not:
    only the page counts as loaded, so the revealed side must still be read.
    """
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    sheet._plot_active = True
    tsv = tmp_path / "probe_bin0s@i01.tsv"
    header = "Time\tv\tu\tinclination\tPressure\tP_counts\tTemp"
    rows = [f"2024-01-01T00:{i // 60:02d}:{i % 60:02d}\t1\t2\t3\t4\t5\t6" for i in range(3600)]
    tsv.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="ascii")
    sheet._plot_output_source = OutputSource(kind="tsv", paths=(tsv,), tbl="", bin_s=0)
    sheet._plot_output_available = True
    mocker.patch.object(sheet_plot.gui_threads, "spawn", side_effect=lambda fn: fn())
    mocker.patch.object(sheet, "_render_traces")
    t0 = _epoch("2024-01-01T00:00:00")
    # a settled page over the first 20 min, and a merged halo far past the view
    sheet._plot_output_page = _page(t0="2024-01-01T00:00:00", t1="2024-01-01T00:20:00")
    sheet._plot_output_data = PlotData(
        path=tsv,
        time=np.array(["2024-01-01T00:00:00", "2024-01-01T01:00:00"], dtype="datetime64[ns]"),
        raw={},
        computed={"Vabs": np.zeros(2)},
    )
    view = (t0 + 1200, t0 + 2400)  # pan: [00:20, 00:40]
    sheet._time_plot = SimpleNamespace(xlim=view, set_stale=lambda spans: None)
    sheet._on_view_changed(view)
    sheet._poll_output_page()  # the inline worker queued its page
    assert sheet._plot_output_page.time_bounds[0] == "2024-01-01T00:20:00", (
        f"the revealed side must be read, not trusted from the halo: {sheet._plot_output_page.time_bounds=}"
    )
    assert epoch_pair(sheet._plot_output_data.time)[1] >= view[1], (
        f"the loaded extent must reach the view: {sheet._plot_output_data.time=}"
    )


def test_detailed_drawn_data_is_not_reloaded_or_tinted(csv_path):
    """A view already drawn in detail must not gray or reload, whatever the last page was."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    t0 = _epoch("2024-01-01T00:00:00")
    n = 4000
    sheet._plot_output_data = PlotData(
        path=csv_path, time=np.linspace(t0, t0 + 3600.0, n), raw={}, computed={"Vabs": np.zeros(n)}
    )
    # The last page is the month-wide overview, but the merged data is detailed.
    sheet._plot_output_page = replace(
        _page(t0="2023-12-01T00:00:00", t1="2024-02-01T00:00:00"), decimated=True
    )
    view = (t0 + 600, t0 + 3000)
    fine = replace(
        _page(t0=sheet._epoch_to_iso(view[0]), t1=sheet._epoch_to_iso(view[1])),
        time=np.linspace(view[0], view[1], n),
    )
    sheet._note_res_span(fine)  # 0.6 s per sample: adequate for the view
    stale: list = []
    sheet._time_plot = SimpleNamespace(xlim=view, set_stale=stale.append)
    sheet._on_view_changed(view)
    assert sheet._output_window() is None, "the drawn data already shows the view in detail"
    assert stale[-1] is None, f"nothing is missing: no tint: {stale=}"


def test_pan_inside_a_coarse_page_reloads_the_view(csv_path):
    """A pan at the same width inside a month-wide decimated page must reload and tint it."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    t0 = _epoch("2024-01-01T00:00:00")
    sheet._plot_output_page = replace(
        _page(t0="2024-01-01T00:00:00", t1="2024-01-31T00:00:00"), decimated=True
    )
    stale: list = []
    sheet._time_plot = SimpleNamespace(xlim=(t0 + 3600, t0 + 39600), set_stale=stale.append)
    sheet._on_view_changed((t0, t0 + 36000))  # a wide view: the month page is fine
    sheet._on_view_changed((t0 + 3600, t0 + 39600))  # pan at the same width: a 10 h view
    assert sheet._output_window() is not None, "a month-wide decimated page cannot show a 10 h view"
    assert tuple(map(tuple, stale[-1])) == ((t0 + 3600, t0 + 39600),), (
        f"no adequate span is known: the view is tinted while it reloads: {stale=}"
    )


def test_settle_tops_up_the_rest_of_the_output_view(csv_path, mocker):
    """A page that settles short must ask for the rest of the view, not wait for a gesture."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    requested = mocker.patch.object(sheet, "_request_output_page")
    sheet._time_plot = SimpleNamespace(xlim=(0.0, 100.0), set_stale=lambda spans: None)
    sheet._plot_output_page = _page(t0="1970-01-01T00:00:00", t1="1970-01-01T00:00:10")
    settled = replace(
        _page(t0="1970-01-01T00:00:30", t1="1970-01-01T00:01:10"), computed={"Vabs": np.ones(1)}
    )
    sheet._plot_output_token = 3
    sheet._plot_output_loading = True
    sheet._plot_output_queue.put((3, PlotWindow(), settled, False))
    mocker.patch.object(sheet, "_render_traces")
    sheet._poll_output_page()
    requested.assert_called_once()


def test_tint_spans_follow_the_recorded_resolution(csv_path):
    """Only parts without data at the needed resolution are tinted."""
    sheet = _FakeSheet(csv_path)
    t0 = _epoch("2024-01-01T00:00:00")
    fine = replace(
        _page(t0="2024-01-01T00:00:00", t1="2024-01-01T00:00:10"), time=np.linspace(t0, t0 + 10.0, 1000)
    )
    coarse = replace(
        _page(t0="2024-01-01T00:00:10", t1="2024-01-01T00:01:40"), time=np.linspace(t0 + 10.0, t0 + 100.0, 2)
    )
    sheet._note_res_span(fine)  # 0.01 s per sample
    sheet._note_res_span(coarse)  # 45 s per sample
    stale: list = []
    sheet._time_plot = SimpleNamespace(xlim=(t0, t0 + 100), set_stale=stale.append)
    sheet._tint_unresolved((t0, t0 + 100))
    assert tuple(map(tuple, stale[-1])) == ((t0 + 10, t0 + 100),), (
        f"only the coarse span may be tinted: {stale=}"
    )


def test_settle_does_not_ping_pong_between_two_pages(csv_path, mocker):
    """Two cached pages that together cover the view must stop the top-up chain."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    sheet._time_plot = SimpleNamespace(xlim=(30.0, 70.0), set_stale=lambda spans: None)
    requested = mocker.patch.object(sheet, "_request_output_page")
    mocker.patch.object(sheet, "_render_traces")
    # dense pages: 0.125 s per sample is adequate for the 40 s view at the display budget
    left = replace(
        _page(t0="1970-01-01T00:00:00", t1="1970-01-01T00:00:50"),
        time=(np.linspace(0.0, 50.0, 400) * 1e9).astype("datetime64[ns]"),
        computed={"Vabs": np.ones(400)},
    )
    right = replace(
        _page(t0="1970-01-01T00:00:50", t1="1970-01-01T00:01:40"),
        time=(np.linspace(50.0, 100.0, 400) * 1e9).astype("datetime64[ns]"),
        computed={"Vabs": np.ones(400)},
    )
    sheet._plot_output_data = PlotData(
        path=csv_path,
        time=np.array(["1970-01-01T00:00:00", "1970-01-01T00:00:50"], dtype="datetime64[ns]"),
        raw={},
        computed={"Vabs": np.ones(2)},
    )
    sheet._plot_output_page = _page(t0="1970-01-01T00:00:00", t1="1970-01-01T00:00:50")
    sheet._note_res_span(left)  # the left page was applied earlier
    sheet._plot_output_token = 1
    sheet._plot_output_loading = True
    sheet._plot_output_queue.put((1, sheet._output_window(), right, False))
    sheet._poll_output_page()
    requested.assert_not_called()  # the view is covered by left ∪ right: nothing is missing


def test_a_settled_page_never_erases_the_previous_drawn_part(csv_path, mocker):
    """Two consecutive pages must keep the earlier drawn data: a pan never loses it."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    t0 = _epoch("2024-01-01T00:00:00")
    sheet._time_plot = SimpleNamespace(xlim=(t0 + 10, t0 + 90), set_stale=lambda spans: None)
    mocker.patch.object(sheet, "_render_traces")

    def settle(token, page):
        sheet._plot_output_token = token
        sheet._plot_output_loading = True
        sheet._plot_output_queue.put((token, sheet._output_window(), page, False))
        sheet._poll_output_page()

    first = replace(_page(t0="2024-01-01T00:00:00", t1="2024-01-01T00:00:50"), computed={"Vabs": np.ones(1)})
    settle(1, first)
    second = replace(_page(t0="2024-01-01T00:00:50", t1="2024-01-01T00:01:40"), computed={"Vabs": np.ones(1)})
    settle(2, second)
    assert epoch_pair(sheet._plot_output_data.time)[0] <= _epoch("2024-01-01T00:00:50"), (
        f"the first page must stay drawn: {sheet._plot_output_data.time=}"
    )


def test_five_pans_after_a_zoom_keep_the_left_part(csv_path, tmp_path, mocker):
    """After a zoom, five pans right must never drop the left part of the view.

    The real chain: inline worker, real TSV, poll - each pan asserts that the
    merged data still reaches the view's left edge, so a lost page shows up as
    the exact pan that lost it.
    """
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    sheet._plot_active = True
    tsv = tmp_path / "probe_bin0s@i01.tsv"
    header = "Time\tv\tu\tinclination\tPressure\tP_counts\tTemp"
    rows = [
        f"2024-01-01T{i // 3600:02d}:{i // 60 % 60:02d}:{i % 60:02d}\t1\t2\t3\t4\t5\t6" for i in range(3600)
    ]
    tsv.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="ascii")
    sheet._plot_output_source = OutputSource(kind="tsv", paths=(tsv,), tbl="", bin_s=0)
    sheet._plot_output_available = True
    mocker.patch.object(sheet_plot.gui_threads, "spawn", side_effect=lambda fn: fn())
    mocker.patch.object(sheet, "_render_traces")
    sheet._time_plot = SimpleNamespace(
        xlim=None, set_stale=lambda spans: None, width=1000, _reset_y=False, _user_x_moved=False
    )
    t0 = _epoch("2024-01-01T00:00:00")

    def show(view) -> None:
        sheet._time_plot.xlim = view
        sheet._on_view_changed(view)
        for _ in range(300):
            if not sheet._plot_output_loading and not sheet._plot_output_queue.qsize():
                break
            sheet._poll_output_page()
        left = (view[0], view[0] + 0.2 * (view[1] - view[0]))
        assert count_within(sheet._plot_output_data, left) > 0, (
            f"the left part was dropped at view {sheet._fmt_span(view)}: "
            f"drawn={sheet._fmt_span(epoch_pair(sheet._plot_output_data.time))}"
        )

    show((t0, t0 + 3600))  # the whole file
    show((t0 + 1200, t0 + 2400))  # zoom in
    for step in range(1, 6):
        show((t0 + 1200 + 120 * step, t0 + 2400 + 120 * step))  # five pans right


def test_output_window_zoomed_in_reloads_the_covered_view(csv_path):
    """The user's case: a zoom-in on an output covered by a decimated page must load again."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    sheet._time_plot = SimpleNamespace(xlim=(30.0, 50.0))
    sheet._plot_output_page = _page(t0="1970-01-01T00:00:00", t1="1970-01-01T00:01:40")
    sheet._plot_output_data = PlotData(path=csv_path, time=np.array([0.0, 100.0]), raw={}, computed={})
    assert sheet._output_window() is None, "a covered view needs no reload on its own"
    window = sheet._output_window(fine=True)
    assert window is not None, "a zoom-in needs the same view at a finer resolution"
    assert (window.time_start, window.time_end) == (sheet._epoch_to_iso(30.0), sheet._epoch_to_iso(50.0))


def test_output_view_reloads_only_when_holes_appear(csv_path, mocker):
    """A view drawn without holes is not reloaded; a big hole inside it is."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    request = mocker.patch.object(sheet, "_request_output_page")
    t = np.linspace(0.0, 100.0, 4000)
    sheet._plot_output_data = PlotData(path=csv_path, time=t, raw={}, computed={"Vabs": np.zeros(4000)})
    sheet._plot_output_page = replace(
        _page(t0="1970-01-01T00:00:00", t1="1970-01-01T00:01:40"), decimated=True
    )
    sheet._on_view_changed((0.0, 100.0))
    sheet._on_view_changed((10.0, 20.0))  # dense enough: no hole, no reload
    assert request.call_args_list == [], f"{request.call_args_list=}"
    sheet._plot_output_data = PlotData(
        path=csv_path, time=np.array([10.0, 20.0]), raw={}, computed={"Vabs": np.zeros(2)}
    )
    sheet._on_view_changed((10.0, 20.0))  # one 1000 px hole between two samples: reload
    assert request.call_args_list[-1].kwargs.get("fine") is True, f"{request.call_args_list=}"


def test_a_page_held_during_a_drag_applies_after_release(csv_path, mocker):
    """Held for the drag, then released: the page applies and the busy state clears."""
    sheet = _FakeSheet(csv_path)
    applied = mocker.patch.object(sheet, "_apply_page")
    mocker.patch.object(sheet, "_request_missing_after_page")  # the top-up chain has its own tests
    sheet._plot_data = PlotData(path=csv_path, time=np.array([0.0, 100.0]), raw={}, computed={})
    sheet._time_plot = SimpleNamespace(interacting=True, xlim=(10.0, 90.0))
    sheet._plot_token, sheet._plot_loading = 2, True
    sheet._plot_queue.put(
        (2, PlotWindow(), False, _page(t0="1970-01-01T00:00:00", t1="1970-01-01T00:01:40"), None, False)
    )
    sheet._poll_plot_load()
    assert sheet._plot_held_item is not None and not applied.called, "a drag holds the page"
    sheet._time_plot.interacting = False  # button released
    sheet._poll_plot_load()
    applied.assert_called_once()
    assert sheet._plot_held_item is None and sheet._plot_loading is False, "release must settle it"


def test_a_superseded_held_page_still_polls_the_newer_result(csv_path, mocker):
    """The 01:00 stall: a stale held page must not stop the poll loop before the newest page."""
    sheet = _FakeSheet(csv_path)
    applied = mocker.patch.object(sheet, "_apply_page")
    page = _page(t0="2024-01-01T00:00:00", t1="2024-01-01T00:00:05")
    sheet._time_plot = SimpleNamespace(interacting=True)
    sheet._plot_token, sheet._plot_loading = 2, True
    sheet._plot_queue.put((2, PlotWindow(row_offset=0, row_count=10), False, page, None, False))
    sheet._poll_plot_load()  # held: a drag is in flight
    assert sheet._plot_held_item is not None
    # A newer request superseded it while the drag was still on.
    newer = PlotWindow(row_offset=20, row_count=10)
    sheet._plot_token = 4
    sheet._plot_target_window = newer
    sheet._plot_requested_window = newer
    sheet._plot_queue.put((4, newer, False, page, None, False))
    sheet._time_plot.interacting = False  # released
    sheet.sh.jobs.clear()
    sheet._poll_plot_load()  # the stale held page: the flush is a no-op...
    assert sheet.sh.jobs, "polling must continue for the newer queued page"
    sheet.sh.run(next(iter(sheet.sh.jobs)))
    applied.assert_called_once()
    assert sheet._plot_loading is False, "the newest page settles the busy state"


def test_a_stalled_page_load_stops_claiming_to_draw(csv_path):
    """A worker that never reports back must not pin the indicator forever."""
    sheet = _FakeSheet(csv_path)
    shown: list[tuple[bool, str]] = []
    sheet.on_plot_loading = lambda active, text: shown.append((active, text))
    sheet._plot_loading = True
    sheet._plot_touch = time.monotonic() - 3600.0
    sheet._sync_plot_busy()
    sheet._poll_plot_load()
    assert sheet._plot_loading is False, "a stalled load must release the busy state"
    assert shown[-1] == (False, ""), f"the indicator must be switched off: {shown=}"


def test_a_settled_page_tops_up_the_rest_of_the_view(csv_path, mocker):
    """Any part of the view still not loaded after a page is requested once more."""
    sheet = _FakeSheet(csv_path)
    sheet._time_plot = SimpleNamespace(xlim=(0.0, 100.0))
    sheet._plot_data = PlotData(path=csv_path, time=np.array([30.0, 40.0]), raw={}, computed={})
    request = mocker.patch.object(sheet, "_request_page")
    mocker.patch.object(sheet, "_apply_page")
    requested = PlotWindow(row_offset=0, row_count=10, page_rows=200_000)
    sheet._plot_token, sheet._plot_loading = 2, True
    sheet._plot_queue.put(
        (
            2,
            requested,
            False,
            _page(t0="2024-01-01T00:00:30", t1="2024-01-01T00:00:40", row_offset=0),
            None,
            False,
        )
    )
    sheet._poll_plot_load()
    request.assert_called_once()
    (window,), _ = request.call_args
    assert (window.time_start, window.time_end) == (sheet._epoch_to_iso(-50.0), sheet._epoch_to_iso(150.0)), (
        f"the whole visible span is topped up: {window=}"
    )
    request.reset_mock()
    sheet._plot_token, sheet._plot_loading = 3, True  # the same page again: no progress
    sheet._plot_queue.put(
        (
            3,
            requested,
            False,
            _page(t0="2024-01-01T00:00:30", t1="2024-01-01T00:00:40", row_offset=0),
            None,
            False,
        )
    )
    sheet._poll_plot_load()
    request.assert_not_called()
    sheet._on_view_changed((0.0, 100.0))  # a gesture restarts the chain
    assert sheet._plot_verified_at is None


def test_poll_holds_pages_while_the_mouse_is_down(csv_path, mocker):
    """A page must not repaint (or move) the view under a rubber-band drag."""
    sheet = _FakeSheet(csv_path)
    applied = mocker.patch.object(sheet, "_apply_page")
    requested = PlotWindow(row_offset=0, row_count=100, page_rows=200_000)
    sheet._plot_token = 7
    sheet._plot_loading = True
    sheet._time_plot = SimpleNamespace(interacting=True)
    sheet._plot_queue.put(
        (7, requested, False, _page(t0="2024-01-01T00:00:00", t1="2024-01-01T00:10:00"), None, False)
    )
    sheet._poll_plot_load()
    applied.assert_not_called()
    assert sheet._plot_held_item is not None, "the page must wait for the release"
    sheet._time_plot.interacting = False  # button released
    sheet._poll_plot_load()
    applied.assert_called_once()


def test_poll_skips_previews_while_the_mouse_is_down(csv_path, mocker):
    sheet = _FakeSheet(csv_path)
    partial = mocker.patch.object(sheet, "_apply_partial")
    sheet._plot_token = 8
    sheet._plot_loading = True
    sheet._time_plot = SimpleNamespace(interacting=True)
    sheet._plot_queue.put(
        (8, PlotWindow(), False, _page(t0="2024-01-01T00:00:00", t1="2024-01-01T00:10:00"), None, True)
    )
    sheet._poll_plot_load()
    partial.assert_not_called()


def test_tint_marks_only_parts_without_adequate_data(csv_path):
    """Inside the recorded span nothing is grayed; past it only the revealed side is."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    page = replace(_page(t0="1970-01-01T00:00:00", t1="1970-01-01T00:01:40"), decimated=True)
    sheet._plot_output_page = page
    sheet._note_res_span(replace(page, time=np.linspace(0.0, 100.0, 10_000)))  # 0.01 s per sample
    sheet._plot_output_data = PlotData(
        path=csv_path, time=np.array([0.0, 100.0]), raw={}, computed={"Vabs": np.zeros(2)}
    )
    stale: list = []
    sheet._time_plot = SimpleNamespace(xlim=(10.0, 90.0), set_stale=stale.append)
    sheet._on_view_changed((10.0, 90.0))  # inside the recorded span
    assert stale[-1] is None, f"loaded data must not be grayed: {stale=}"
    sheet._time_plot.xlim = (90.0, 110.0)
    sheet._on_view_changed((90.0, 110.0))  # past it: only the revealed side is tinted
    assert tuple(map(tuple, stale[-1])) == ((100.0, 110.0),), f"{stale=}"


def test_stale_fill_recedes_as_the_finer_page_covers_it(csv_path, mocker):
    """The tint shrinks with the preview's coverage instead of hiding the old samples."""
    sheet = _FakeSheet(csv_path)
    t0 = _epoch("2024-01-01T00:00:00")
    sheet._plot_data = PlotData(
        path=csv_path,
        time=np.array(["2024-01-01T00:00:00", "2024-01-01T00:01:40"], dtype="datetime64[ns]"),
        raw={},
        computed={},
    )
    sheet._plot_follow_data = False
    spans: list = []
    sheet._time_plot = SimpleNamespace(xlim=(t0 + 30, t0 + 50), set_stale=spans.append)
    mocker.patch.object(sheet, "_render_traces")
    sheet._on_view_changed((t0 + 10, t0 + 90))
    sheet._on_view_changed((t0 + 30, t0 + 50))  # zoom in: the coarse span is tinted
    assert tuple(map(tuple, spans[-1])) == ((t0 + 30, t0 + 50),)
    preview = replace(
        _page(t0="2024-01-01T00:00:10", t1="2024-01-01T00:00:35"),
        time=np.array(["2024-01-01T00:00:35"], dtype="datetime64[ns]"),
    )
    sheet._apply_partial(preview, PlotWindow())
    assert tuple(map(tuple, spans[-1])) == ((t0 + 35, t0 + 50),), (
        f"the tint must recede with the loaded part: {spans=}"
    )


def test_zoom_in_keeps_the_loaded_samples_drawn(csv_path):
    """A finer reload never grays the visible data first: it is replaced when it arrives."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_data = PlotData(path=csv_path, time=np.array([0.0, 100.0]), raw={}, computed={})
    sheet._time_plot = SimpleNamespace(xlim=(10.0, 90.0))
    sheet._on_view_changed((10.0, 90.0))
    sheet._on_view_changed((30.0, 50.0))  # zoom in: a finer page is requested in the background
    assert sheet._plot_target_window is not None, "the finer page must load"
    assert sheet._plot_data.time.tolist() == [0.0, 100.0], "the drawn samples stay until replaced"


def test_missing_window_ignores_the_configured_time_range(csv_path):
    """``time_ranges`` is a Run window: the plot still loads the file past it."""
    sheet = _FakeSheet(csv_path)
    t0, t1 = _epoch("2024-01-01T00:00:00"), _epoch("2024-01-01T00:10:00")
    sheet._cfg = {
        "raw": {
            "path": str(csv_path),
            "time_ranges": ["2024-01-01T00:00:00", "2024-01-01T00:10:00"],
        }
    }
    sheet._plot_data = PlotData(path=csv_path, time=np.array([t0, t1]), raw={}, computed={})
    sheet._plot_page = _page(t0="2024-01-01T00:00:00", t1="2024-01-01T00:10:00")
    window = sheet._plot_missing_window((t1 - 30, t1 + 30))
    assert window is not None and window.time_start == sheet._epoch_to_iso(t1), (
        f"the area past time_ranges must still load: {window=}"
    )


def test_request_page_cancels_older_inflight_window(csv_path, mocker):
    sheet = _FakeSheet(csv_path)
    old_cancel = threading.Event()
    sheet._plot_loading = True
    sheet._plot_requested_window = PlotWindow(row_offset=1, row_count=10)
    sheet._plot_cancel = old_cancel
    spawn = mocker.patch.object(sheet_plot.gui_threads, "spawn")
    target = PlotWindow(row_offset=50, row_count=10)
    sheet._request_page(target, reset_view=False)
    assert old_cancel.is_set(), "a newer request must cancel the older worker"
    assert sheet._plot_requested_window == target, f"{sheet._plot_requested_window=}"
    spawn.assert_called_once()


def test_same_time_range_with_another_row_slice_does_not_restart_loader(csv_path, mocker):
    """A rebuild may re-ask the very same range with a different row slice: no second read."""
    sheet = _FakeSheet(csv_path)
    old_cancel = threading.Event()
    sheet._plot_loading = True
    sheet._plot_requested_window = PlotWindow(
        time_start="2025-12-08T18:46:29", time_end="2025-12-19T16:41:02", row_offset=0, row_count=500_000
    )
    sheet._plot_cancel = old_cancel
    spawn = mocker.patch.object(sheet_plot.gui_threads, "spawn")
    sheet._request_page(
        PlotWindow(time_start="2025-12-08T18:46:29", time_end="2025-12-19T16:41:02"), reset_view=False
    )
    assert not old_cancel.is_set(), "the running read already covers the requested range"
    spawn.assert_not_called()


def test_refresh_keeps_the_same_range_load(csv_path, mocker):
    """A rebuild's refresh must not cancel and repeat a load of the same time range."""
    sheet = _FakeSheet(csv_path)
    old_cancel = threading.Event()
    view = (_epoch("2024-01-01T00:00:00"), _epoch("2024-01-01T01:00:00"))
    sheet._plot_pending_view = (view, None)
    sheet._plot_loading = True
    sheet._plot_cancel = old_cancel
    sheet._plot_requested_window = sheet._window_for_view(view)
    spawn = mocker.patch.object(sheet_plot.gui_threads, "spawn")
    sheet._refresh_time_plot()
    assert not old_cancel.is_set(), "the in-flight read of the same range must be kept"
    spawn.assert_not_called()


def test_same_view_with_new_display_budget_does_not_restart_loader(csv_path, mocker):
    sheet = _FakeSheet(csv_path)
    old_cancel = threading.Event()
    requested = PlotWindow(row_offset=1, row_count=10, max_points=4000)
    sheet._plot_loading = True
    sheet._plot_requested_window = requested
    sheet._plot_cancel = old_cancel
    spawn = mocker.patch.object(sheet_plot.gui_threads, "spawn")
    sheet._request_page(PlotWindow(row_offset=1, row_count=10, max_points=4108), reset_view=False)
    assert not old_cancel.is_set(), "a width-only budget change must not interrupt the same page"
    spawn.assert_not_called()


def test_empty_page_retries_once_then_stops(csv_path, mocker):
    sheet = _FakeSheet(csv_path)
    requested = PlotWindow(time_start="2024-01-01T00:00:00", time_end="2024-01-01T00:10:00")
    empty = PlotPage(
        time=np.empty(0, dtype="datetime64[ns]"),
        raw={},
        computed={},
        time_bounds=("", ""),
        decimated=False,
        has_prev=True,
        has_next=True,
    )
    request = mocker.patch.object(sheet, "_request_page")
    sheet._plot_loading, sheet._plot_token = True, 1
    sheet._plot_queue.put((1, requested, False, empty, None, False))
    sheet._poll_plot_load()
    request.assert_called_once_with(requested, reset_view=False)
    assert sheet._plot_retry_used is True, "one empty read must be retried"

    sheet._plot_loading, sheet._plot_token = True, 2
    sheet._plot_queue.put((2, requested, False, empty, None, False))
    sheet._poll_plot_load()
    assert request.call_count == 1, "the retry must be bounded"
    assert sheet._plot_target_window is None and sheet._plot_requested_window is None


def test_poll_keeps_zoomed_view_when_initial_page_arrives_late(csv_path, mocker):
    sheet = _FakeSheet(csv_path)
    applied = mocker.patch.object(sheet, "_apply_page")
    requested = PlotWindow(row_offset=0, row_count=100, page_rows=200_000)
    sheet._plot_token = 3
    sheet._plot_loading = True
    sheet._plot_view_dirty = True  # user zoomed while the first page was in flight
    sheet._plot_queue.put(
        (
            3,
            requested,
            True,
            _page(t0="2024-01-01T00:00:00", t1="2024-01-01T00:10:00"),
            None,
            False,
        )
    )
    sheet._poll_plot_load()
    applied.assert_called_once()
    assert applied.call_args.kwargs["reset_view"] is False, (
        f"late initial page must not reset the user's zoom: {applied.call_args=}"
    )


def test_poll_holds_a_page_while_a_gesture_is_in_flight(csv_path, mocker):
    """A page landing mid-drag must not repaint or reset the view being framed."""
    sheet = _FakeSheet(csv_path)
    applied = mocker.patch.object(sheet, "_apply_page")
    requested = PlotWindow(row_offset=0, row_count=100, page_rows=200_000)
    sheet._plot_token = 4
    sheet._plot_loading = True
    sheet._time_plot = SimpleNamespace(interacting=True)
    sheet._plot_queue.put(
        (4, requested, True, _page(t0="2024-01-01T00:00:00", t1="2024-01-01T00:10:00"), None, False)
    )
    sheet._poll_plot_load()
    applied.assert_not_called()
    assert sheet._plot_held_item is not None, "the page waits until the button is released"
    sheet._time_plot.interacting = False
    sheet._plot_view_dirty = True  # the release notified a new view
    sheet._poll_plot_load()
    applied.assert_called_once()
    assert applied.call_args.kwargs["reset_view"] is False, (
        f"a held page must not reset the view the gesture set: {applied.call_args=}"
    )


def test_poll_streams_a_fresh_view_when_the_row_estimate_was_wrong(csv_path, mocker):
    """The user's case: a zoom requested rows that landed left of the view - retry the exact range."""
    sheet = _FakeSheet(csv_path)
    applied = mocker.patch.object(sheet, "_apply_page")
    request = mocker.patch.object(sheet, "_request_page")
    requested = PlotWindow(
        time_start="2023-10-14T01:05:20",
        time_end="2023-10-14T01:06:20",
        max_points=4000,
        page_rows=200_000,
        row_offset=592_663,
        row_count=290,
    )
    sheet._plot_token = 5
    sheet._plot_loading = True
    sheet._plot_view_dirty = True  # the page answers the latest gesture
    sheet._plot_queue.put(
        (
            5,
            requested,
            False,
            _page(t0="2023-10-14T00:37:56", t1="2023-10-14T00:52:38", row_offset=588_555, row_count=4408),
            None,
            False,
        )
    )
    sheet._poll_plot_load()
    applied.assert_called_once()
    (corrective,), kwargs = request.call_args
    assert corrective.row_offset is None, f"the exact time range must be streamed: {corrective=}"
    assert (corrective.time_start, corrective.time_end) == (requested.time_start, requested.time_end)
    assert kwargs == {"reset_view": False}, "a corrective page must never reset the view"


def test_apply_page_keeps_covered_samples_when_a_sparse_page_lands(csv_path):
    """Approximate paging over bursts: a 2-sample page must not erase the drawn page."""
    sheet = _FakeSheet(csv_path)
    t0 = np.datetime64("2024-01-01T00:00:00", "ns")
    sheet._plot_data = PlotData(
        path=csv_path,
        time=t0 + np.arange(10) * np.timedelta64(1, "s"),
        raw={},
        computed={"Ve": np.arange(10.0)},
        row_count=10,
    )
    sheet._apply_page(_page(t0="2024-01-01T00:00:04", t1="2024-01-01T00:00:05"))
    assert sheet._plot_data.time.size >= 10, (
        f"a sparse page must not erase drawn data: {sheet._plot_data.time=}"
    )


def _saved(path, xlim, ylim, *, home=False):
    return {"xlim": xlim, "ylim": ylim, "home": home, "full_x": None, "path": str(path)}


def test_tab_switch_syncs_x_but_keeps_the_target_y(csv_path):
    """Same source: the target adopts the leaving X window and keeps its own Y."""
    dst = _FakeSheet(csv_path)
    dst._plot_saved_view = _saved(csv_path, (10.0, 20.0), (0.0, 1.0))
    dst._plot_adopt(_saved(csv_path, (100.0, 200.0), (5.0, 6.0)))
    assert dst._plot_pending_view == ((100.0, 200.0), (0.0, 1.0)), (
        f"X must follow the leaving tab, Y must stay the target's own: {dst._plot_pending_view=}"
    )


def test_tab_switch_does_not_sync_from_a_home_view(csv_path):
    """A tab at its initial/reset view must not impose it on the target tab."""
    dst = _FakeSheet(csv_path)
    dst._plot_saved_view = _saved(csv_path, (10.0, 20.0), (0.0, 1.0))
    dst._plot_adopt(_saved(csv_path, (0.0, 50.0), (0.0, 2.0), home=True))
    assert dst._plot_pending_view == ((10.0, 20.0), (0.0, 1.0)), (
        f"a home-range leaving tab must not move the target: {dst._plot_pending_view=}"
    )


def test_tab_switch_in_linked_mode_carries_the_active_x(csv_path, tmp_path):
    """Combined by time: every tab follows the active X, even across different sources."""
    dst = _FakeSheet(csv_path)
    dst._plot_linked = True
    dst._plot_adopt(_saved(tmp_path / "other.txt", (100.0, 200.0), (5.0, 6.0), home=True))
    assert dst._plot_pending_view == ((100.0, 200.0), None), (
        f"linked X must carry over regardless of source or home state: {dst._plot_pending_view=}"
    )


def test_tab_switch_does_not_sync_across_different_sources(csv_path, tmp_path):
    dst = _FakeSheet(csv_path)
    assert dst._plot_adopt(_saved(tmp_path / "other.txt", (100.0, 200.0), (5.0, 6.0))) is None, (
        "different X sources must keep their own views"
    )
    assert dst._plot_pending_view is None, f"{dst._plot_pending_view=}"


def test_plot_edge_window_advances_chunk_by_page_metadata(csv_path):
    sheet = _FakeSheet(csv_path)
    sheet._plot_total_rows = 600
    sheet._plot_page = _page(
        t0="2024-01-01T00:00:00",
        t1="2024-01-01T00:01:00",
        row_offset=0,
        row_count=100,
    )
    first = _epoch("2024-01-01T00:00:00")
    last = _epoch("2024-01-01T00:01:00")
    window = sheet._plot_edge_window((first, last), (first - 1, last - 1))
    assert window is not None and window.row_offset == 100, (
        f"right-edge gesture must load the next row chunk: {window=}"
    )
    assert window.row_count < 200_000, f"edge paging must not force a full chunk: {window=}"


def test_plot_edge_window_does_not_ping_pong_on_a_static_boundary(csv_path):
    sheet = _FakeSheet(csv_path)
    sheet._plot_total_rows = 600
    sheet._plot_page = _page(
        t0="2024-01-01T00:01:00",
        t1="2024-01-01T00:02:00",
        row_offset=100,
        row_count=100,
    )
    boundary = (_epoch("2024-01-01T00:00:00"), _epoch("2024-01-01T00:01:00"))
    assert sheet._plot_edge_window(boundary, boundary) is None, (
        "a static view at a chunk boundary must not request the previous chunk"
    )


def test_output_view_reset_requests_output_not_source(csv_path, mocker):
    sheet = _FakeSheet(csv_path)
    sheet._plot_data = PlotData(
        path=csv_path,
        time=np.array(["2024-01-01T00:00:00"], dtype="datetime64[ns]"),
        raw={},
        computed={"Ve": np.array([1.0])},
        row_count=1,
    )
    sheet._plot_source = sheet_plot.PlotSource.OUTPUT
    sheet._plot_output_available = True
    sheet._time_plot = type("P", (), {"xlim": (0.0, 100.0)})()
    output = mocker.patch.object(sheet, "_request_output_page")
    source = mocker.patch.object(sheet, "_request_page")
    sheet._on_view_changed((0.0, 100.0))
    output.assert_called_once()
    source.assert_not_called()


def test_output_same_range_is_not_reloaded_when_budget_changes(csv_path, mocker):
    sheet = _FakeSheet(csv_path)
    sheet._plot_active = True
    sheet._plot_source = PlotSource.OUTPUT
    sheet._plot_output_available = True
    sheet._plot_output_path = csv_path
    sheet._run_plot_meta = SimpleNamespace(tbl="i76")
    sheet._time_plot = SimpleNamespace(xlim=(0.0, 100.0), width=100)
    spawn = mocker.patch.object(sheet_plot.gui_threads, "spawn")
    sheet._request_output_page()
    assert spawn.call_count == 1, "the first output page must start"
    cancel = sheet._plot_output_cancel
    sheet._time_plot.width = 200  # canvas grew: max_points changes, content does not
    sheet._request_output_page()
    assert spawn.call_count == 1 and not cancel.is_set(), (
        f"same output range must not restart: {spawn.call_count=} {cancel.is_set()=}"
    )
    sheet._plot_output_loading = False
    sheet._plot_output_data = PlotData(path=csv_path, time=np.array([0.0, 100.0]), raw={}, computed={})
    sheet._request_output_page()
    assert spawn.call_count == 1, "an already loaded output range must be reused"


def test_base_load_prefers_raw_nc_with_current_probe(csv_path, tmp_path, mocker):
    raw_nc = tmp_path / "probe.raw.nc"
    raw_nc.write_bytes(b"x")
    sheet = _FakeSheet(csv_path)
    mocker.patch.object(sheet_plot.config_yaml, "raw_nc_for_probe", return_value=raw_nc)
    assert sheet._base_load_path() == str(raw_nc), "covered raw NC must replace the text source"
    sheet._invalidate_base_cache()
    mocker.patch.object(sheet_plot.config_yaml, "raw_nc_for_probe", return_value=None)
    assert sheet._base_load_path() == str(csv_path), "without matching raw data the source stays text"


def test_source_labels_name_each_source_file(csv_path, tmp_path, mocker):
    sheet = _FakeSheet(csv_path)
    mocker.patch.object(sheet, "_base_load_path", return_value=str(csv_path))
    options = sheet._plot_source_options()
    assert options[sheet_plot.PlotSource.RAW].startswith(sheet_plot._S["plot.source.raw"]), f"{options=}"
    assert options[sheet_plot.PlotSource.RAW].endswith("probe.txt"), f"{options=}"
    assert sheet_plot.PlotSource.RAW_NC not in options, "no covering raw NC: no second raw entry"
    assert sheet_plot.PlotSource.LIVE_TXT not in options, "no split pair without a covering raw NC"
    raw_nc = tmp_path / "probe.raw.nc"
    mocker.patch.object(sheet, "_base_load_path", return_value=str(raw_nc))
    mocker.patch.object(sheet, "_plot_pcid", return_value="i01")
    options = sheet._plot_source_options()
    assert list(options)[:4] == [
        sheet_plot.PlotSource.RAW,
        sheet_plot.PlotSource.LIVE_TXT,
        sheet_plot.PlotSource.RAW_NC,
        sheet_plot.PlotSource.LIVE_CALC,
    ], "raw + live-calc pairs per file, text pair first"
    assert options[sheet_plot.PlotSource.LIVE_TXT].startswith(sheet_plot._S["plot.source.live_calc"]), (
        f"{options=}"
    )
    assert options[sheet_plot.PlotSource.LIVE_TXT].endswith("probe.txt"), f"{options=}"
    assert options[sheet_plot.PlotSource.RAW_NC].startswith(sheet_plot._S["plot.source.raw"]), f"{options=}"
    assert options[sheet_plot.PlotSource.RAW_NC].endswith("probe.raw.nc/incl01"), f"{options=}"
    assert options[sheet_plot.PlotSource.LIVE_CALC].startswith(sheet_plot._S["plot.source.live_calc"]), (
        f"{options=}"
    )
    assert options[sheet_plot.PlotSource.LIVE_CALC].endswith("probe.raw.nc"), f"{options=}"
    sheet._plot_live_bad = "plot.source.live_bad_no_coefs"
    options = sheet._plot_source_options()
    suffix = f"({sheet_plot._S['plot.source.live_bad_short_no_coefs']})"
    assert options[sheet_plot.PlotSource.LIVE_TXT].endswith(suffix), f"txt live entry: {options=}"
    assert options[sheet_plot.PlotSource.LIVE_CALC].endswith(suffix), f"NC live entry: {options=}"


def test_raw_nc_option_absent_for_nc_input(tmp_path, mocker):
    """A binary original is its own raw entry: no text/raw-NC twin is offered."""
    nc_path = tmp_path / "probe.raw.nc"
    nc_path.write_bytes(b"x")
    sheet = _FakeSheet(nc_path)
    mocker.patch.object(sheet, "_base_load_path", return_value=str(nc_path))
    options = sheet._plot_source_options()
    assert sheet_plot.PlotSource.RAW_NC not in options, f"{options=}"
    assert sheet_plot.PlotSource.LIVE_TXT not in options, f"{options=}"
    assert options[sheet_plot.PlotSource.RAW].endswith("probe.raw.nc"), f"{options=}"
    assert options[sheet_plot.PlotSource.LIVE_CALC].endswith("probe.raw.nc"), f"{options=}"
    assert sheet._raw_fallback_source() is sheet_plot.PlotSource.RAW


@pytest.mark.parametrize(
    ("source", "expected_name"),
    [
        pytest.param(PlotSource.RAW, "probe.txt", id="raw-reads-the-text-original"),
        pytest.param(PlotSource.LIVE_TXT, "probe.txt", id="live-txt-reads-the-text-original"),
        pytest.param(PlotSource.RAW_NC, "probe.raw.nc", id="raw-nc-reads-the-archive"),
        pytest.param(PlotSource.LIVE_CALC, "probe.raw.nc", id="live-calc-reads-the-archive"),
    ],
)
def test_base_sources_read_their_labelled_file(csv_path, tmp_path, mocker, source, expected_name):
    """Each base entry loads exactly the file its label names (NC auto-choice stays NC)."""
    sheet = _FakeSheet(csv_path)
    raw_nc = tmp_path / "probe.raw.nc"
    mocker.patch.object(sheet, "_base_load_path", return_value=str(raw_nc))
    sheet._plot_source = source
    loaded: list[str] = []
    mocker.patch.object(sheet_plot.gui_threads, "spawn", side_effect=lambda fn: fn())
    mocker.patch.object(sheet, "_schedule_plot_poll")
    mocker.patch.object(sheet_plot, "prepare_plot_coefs", return_value=({}, None))
    mocker.patch.object(sheet_plot, "processing_signature", return_value="sig")
    mocker.patch.object(
        sheet_plot, "load_plot_page", side_effect=lambda path, *_a, **_k: loaded.append(str(path))
    )
    sheet._request_page(PlotWindow(page_rows=100), reset_view=True)
    assert [Path(p).name for p in loaded] == [expected_name], f"{loaded=}"


def test_window_addressing_follows_the_active_file(csv_path, tmp_path, mocker):
    """Text entry stays row-addressed, raw-NC entry time-addressed, on the same sheet."""
    sheet = _FakeSheet(csv_path)
    raw_nc = tmp_path / "probe.raw.nc"
    mocker.patch.object(sheet, "_base_load_path", return_value=str(raw_nc))
    t0, t1 = "2024-01-01T00:00:00", "2024-01-01T00:01:40"
    get_row_time_map(csv_path).seed(t0, t1, 1000)
    view = (_epoch(t0) + 50, _epoch(t0) + 60)
    sheet._plot_source = PlotSource.RAW
    win = sheet._window_for_view(view)
    assert win is not None and win.row_offset is not None, f"text entry must row-address: {win=}"
    sheet._plot_source = PlotSource.LIVE_TXT
    win = sheet._window_for_view(view)
    assert win is not None and win.row_offset is not None, f"text live entry must row-address: {win=}"
    sheet._plot_source = PlotSource.RAW_NC
    win = sheet._window_for_view(view)
    assert win is not None and win.row_offset is None, f"raw NC entry must time-address: {win=}"


def test_adopting_a_base_source_requires_its_own_file(csv_path, tmp_path, mocker):
    """A held NC page adopts as raw NC/live, never relabelled as the text original."""
    sheet = _FakeSheet(csv_path)
    raw_nc = tmp_path / "probe.raw.nc"
    mocker.patch.object(sheet, "_base_load_path", return_value=str(raw_nc))
    sheet._plot_data = PlotData(
        path=raw_nc, time=np.array([0.0, 1.0]), raw={"Ax": np.zeros(2)}, computed={"Vabs": np.zeros(2)}
    )
    assert sheet._adopt_plot_source(PlotSource.RAW) is False, "an NC page must not pass for the text file"
    assert sheet._adopt_plot_source(PlotSource.LIVE_TXT) is False, "nor for text live calc"
    assert sheet._adopt_plot_source(PlotSource.RAW_NC) is True
    assert sheet._adopt_plot_source(PlotSource.LIVE_CALC) is True


def test_plot_busy_mirrors_paging_to_stage_indicator(csv_path):
    """The caption change must neither leak a claim nor reset the stage progress."""
    sheet = _FakeSheet(csv_path)
    events: list[tuple[bool, str]] = []
    sheet.on_plot_loading = lambda active, text: events.append((active, text))
    drawing = sheet_plot._S["plot.drawing_by"].format
    sheet._plot_loading = True
    sheet._sync_plot_busy()
    assert events == [(True, drawing(kind="TXT"))], f"{events=}"
    # The selector (source of truth) now points at a TSV output.
    sheet._plot_source = PlotSource.OUTPUT
    sheet._plot_output_source = OutputSource(
        kind="tsv", paths=(csv_path.with_suffix(".tsv"),), tbl="i01", bin_s=None
    )
    sheet._plot_output_loading = True
    sheet._sync_plot_busy()
    assert len(events) == 1, "the base read still owns the caption"
    sheet._plot_loading = False
    sheet._sync_plot_busy()
    assert len(events) == 1, (
        f"a caption switch must not release the claim (it would reset the progress): {events=}"
    )
    sheet._plot_output_loading = False
    sheet._sync_plot_busy()
    assert events[-1] == (False, ""), f"{events=}"
    claims = [a for a, _ in events]
    assert claims.count(True) == claims.count(False) == 1, f"every claim is released once: {events=}"


def test_rebuild_keeps_the_output_source_without_a_base_read(csv_path, mocker):
    """A full refresh while the output owns the plot must not start a CSV read."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    sheet._plot_output_available = True
    base = mocker.patch.object(sheet, "_request_page")
    outp = mocker.patch.object(sheet, "_request_output_page")
    sheet._refresh_time_plot()
    base.assert_not_called()
    outp.assert_called_once()


@pytest.mark.parametrize(
    ("source", "available", "starts"),
    [
        pytest.param(PlotSource.LIVE_CALC, True, True, id="base-source-starts"),
        pytest.param(PlotSource.OUTPUT, True, False, id="output-owns-the-plot"),
        pytest.param(PlotSource.OUTPUT, False, True, id="unavailable-output-falls-back"),
    ],
)
def test_base_read_start_respects_the_owning_source(csv_path, mocker, source, available, starts):
    """A corrective retry or flushed target must not bypass a source switch."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = source
    sheet._plot_output_available = available
    spawn = mocker.patch.object(sheet_plot.gui_threads, "spawn")
    mocker.patch.object(sheet, "_schedule_plot_poll")
    sheet._request_page(PlotWindow(time_start="2024-01-01T00:00:00", time_end="2024-01-01T01:00:00"))
    assert (spawn.call_count == 1) is starts, (
        f"base read must start only when no available output owns the plot: "
        f"{source=} {available=} {spawn.call_count=}"
    )


class _StageBar:
    """Stage progress double: snapshot/set + the indeterminate sweep flag."""

    def __init__(self) -> None:
        self.value = (0, 0, "")
        self.sweeping = False

    def snapshot(self):
        return self.value

    def set(self, cur, total, desc=""):
        self.value = (cur, total, desc)

    def start_indeterminate(self):
        self.sweeping = True

    def stop_indeterminate(self):
        self.sweeping = False


class _Label:
    """Status-text double with the ``cget``/``config`` surface the app uses."""

    def __init__(self) -> None:
        self.text = ""

    def cget(self, _key):
        return self.text

    def config(self, **kw):
        self.text = kw.get("text", self.text)


def _stage_app(**attrs) -> object:
    """``App`` fragment owning only the stage-bar wiring."""
    from tcm_gui.app import App

    app = App.__new__(App)
    app.rt = SimpleNamespace(progress_stage=_StageBar())
    app._plot_stage_count = 0
    app._plot_stage_owned = False
    app._plot_stage_texts = set()
    app._plot_stage_watch = None
    app._prog_stage_text = _Label()
    app._prog_stage = _StageBar()
    app._translate_desc = lambda desc: desc
    for name, value in attrs.items():
        setattr(app, name, value)
    return app


def test_stage_indicator_shows_and_clears_plot_loading():
    from tcm_gui.app import App

    app = _stage_app()
    App._on_plot_loading(app, True, "Рисую…")
    assert app.rt.progress_stage.value == (0, 1, "Рисую…")
    assert app._prog_stage_text.text == "Рисую…", "the drawing caption must sit right of the bar"
    assert app._prog_stage.sweeping is True, "an unknown-duration load must animate the bar"
    App._on_plot_progress(app, 2, 4)
    assert app._prog_stage.sweeping is False, "a real chunk plan must replace the sweep"
    assert app.rt.progress_stage.value == (2, 4, "Рисую…"), "the chunk plan must drive the bar"
    App._on_plot_loading(app, False)
    assert app.rt.progress_stage.value == (0, 0, ""), "finished plot load must release the stage bar"
    assert app._prog_stage_text.text == "", "the drawing caption must be cleared with the bar"


def test_two_claims_then_release_clears_the_first_caption():
    """A second sheet's claim must not orphan the caption the bar actually shows.

    The bar keeps the FIRST claim's text, so the final release has to clear by
    what was ever shown - comparing against the newest claim's text left both
    the caption and the sweep on forever, and the 300 ms poll re-printed the
    leftover caption from the bar.
    """
    from tcm_gui.app import App

    app = _stage_app()
    App._on_plot_loading(app, True, "Рисую по TXT…")
    App._on_plot_loading(app, True, "Рисую по TSV…")  # another sheet claims while owned
    app._prog_stage_text.text = "stale poll caption"  # the poll may have rewritten the label
    App._on_plot_loading(app, False)
    App._on_plot_loading(app, False)
    assert app.rt.progress_stage.value == (0, 0, ""), "the shown caption must be cleared"
    assert app._prog_stage_text.text == "", "the label is re-synced from the bar, not matched"
    assert app._prog_stage.sweeping is False, "the sweep must stop with the last claim"


def test_release_keeps_a_pipeline_owned_bar_and_resyncs_the_label():
    """The pipeline's caption on the bar is never cleared, and the label follows it."""
    from tcm_gui.app import App

    app = _stage_app()
    App._on_plot_loading(app, True, "Рисую по TXT…")
    app.rt.progress_stage.set(3, 10, "Velocity")
    App._on_plot_loading(app, False)
    assert app.rt.progress_stage.value == (3, 10, "Velocity"), "the pipeline's bar is not ours"
    assert app._prog_stage_text.text == "Velocity", "the label shows what the bar shows"


def test_release_clears_a_sweep_bar_even_with_an_unknown_caption():
    """A sweep bar (total=1) is the plot's own state whatever text it shows by release time."""
    from tcm_gui.app import App

    app = _stage_app()
    App._on_plot_loading(app, True, "Рисую по TSV…")
    app.rt.progress_stage.set(0, 1, "renewed elsewhere")  # the caption was overwritten meanwhile
    App._on_plot_loading(app, False)
    assert app.rt.progress_stage.value == (0, 0, ""), "the sweep state must be released by its owner"


def test_stranded_plot_stage_bar_self_releases():
    """A plot-owned bar with no load behind it (a lost release) must not sweep forever."""
    from tcm_gui.app import App

    app = _stage_app(_plot_stage_count=1, _plot_stage_owned=True, _plot_stage_text="Рисую…", _pages={})
    app._plot_stage_shown = "Рисую…"  # a real claim had written the bar
    app._prog_stage_text.text = "Рисую…"
    app._prog_stage.sweeping = True
    App._watch_plot_stage(app)
    assert (app._plot_stage_owned, app._plot_stage_count) == (False, 0), "the stranded claim is dropped"
    assert app.rt.progress_stage.value == (0, 0, ""), "the stage bar is restored"
    assert app._prog_stage.sweeping is False and app._prog_stage_text.text == ""


def test_plot_stage_watch_keeps_a_running_load():
    """The watchdog never releases the bar while a sheet is really loading."""

    class _Root:
        def after(self, _ms, _fn):
            return "watch"

        def after_cancel(self, _job):
            pass

    from tcm_gui.app import App

    pages = {"s": SimpleNamespace(_plot_loading=True, _plot_output_loading=False)}
    app = _stage_app(_plot_stage_count=1, _plot_stage_owned=True, _plot_stage_text="Рисую…", _pages=pages)
    app._plot_stage_shown = "Рисую…"
    app.root = _Root()
    App._watch_plot_stage(app)
    assert app._plot_stage_owned is True, "a real load keeps the bar"
    assert app._plot_stage_watch == "watch", "the watchdog reschedules itself"


def test_plot_source_kind_follows_selector(csv_path):
    sheet = _FakeSheet(csv_path)
    assert sheet._kind_of(csv_path) == "TXT", "a text source must read as TXT"
    assert sheet._kind_of(csv_path.with_suffix(".tsv")) == "TSV", "a persisted TSV output"
    assert sheet._kind_of(csv_path.with_suffix(".nc")) == "NC", "a NetCDF output"


def test_partial_grows_initial_view_until_a_user_view(csv_path, mocker):
    """The initial view keeps growing over every chunk; only a user X choice stops it."""
    sheet = _FakeSheet(csv_path)

    class _Plot:
        def __init__(self):
            self.xlim = (_epoch("2024-01-01T00:00:00"), _epoch("2024-01-01T01:00:00"))
            self.limits = []
            self.widened_at = []

        def set_limits(self, xlim=None, ylim=None):
            self.limits.append(xlim)
            self.xlim = xlim

        def widen_y_to_visible(self):
            self.widened_at.append(self.xlim)
            return False

    tp = _Plot()
    sheet._time_plot = tp
    mocker.patch.object(sheet, "_render_traces")

    def two_sample(page):
        """A realistic preview: samples reach both page bounds."""
        return replace(page, time=np.array(page.time_bounds, dtype="datetime64[ns]"))

    sheet._apply_partial(two_sample(_page(t0="2024-01-01T00:10:00", t1="2024-01-01T01:30:00")), PlotWindow())
    sheet._apply_partial(two_sample(_page(t0="2024-01-01T00:20:00", t1="2024-01-01T02:30:00")), PlotWindow())
    assert tp.limits[-1] == (_epoch("2024-01-01T00:00:00"), _epoch("2024-01-01T02:30:00")), (
        f"the initial view must follow every chunk, not freeze after the first: {tp.limits=}"
    )
    assert tp.widened_at[-1] == tp.xlim, (
        f"Y must widen over the already grown view, not one chunk behind it: {tp.widened_at=} {tp.xlim=}"
    )

    sheet._plot_follow_data = False  # a user zoom/pan
    n_limits = len(tp.limits)
    sheet._apply_partial(two_sample(_page(t0="2024-01-01T00:30:00", t1="2024-01-01T05:00:00")), PlotWindow())
    assert len(tp.limits) == n_limits, f"a user view must never move during loading: {tp.limits=}"


def test_partial_outside_the_view_is_not_rendered(csv_path, mocker):
    """Streamed chunks that add nothing inside the view must not repaint the canvas."""
    sheet = _FakeSheet(csv_path)

    class _Plot:
        xlim = (_epoch("2024-01-01T00:00:10"), _epoch("2024-01-01T00:00:20"))

        def set_limits(self, xlim=None, ylim=None):
            self.xlim = xlim

        def widen_y_to_visible(self):
            return False

    sheet._time_plot = _Plot()
    sheet._plot_follow_data = False  # a user view: it never moves during loading
    render = mocker.patch.object(sheet, "_render_traces")
    sheet._plot_data = PlotData(
        path=csv_path,
        time=np.array(["2024-01-01T00:00:11", "2024-01-01T00:00:19"], dtype="datetime64[ns]"),
        raw={},
        computed={},
    )
    sheet._apply_partial(_page(t0="2024-01-01T00:00:00", t1="2024-01-01T00:00:05"), PlotWindow())
    render.assert_not_called()
    assert sheet._plot_data.time.size == 2, "a skipped preview keeps the denser drawn data"
    inside = replace(
        _page(t0="2024-01-01T00:00:12", t1="2024-01-01T00:00:18"),
        time=np.array(
            ["2024-01-01T00:00:12", "2024-01-01T00:00:15", "2024-01-01T00:00:18"], dtype="datetime64[ns]"
        ),
    )
    sheet._apply_partial(inside, PlotWindow())
    render.assert_called_once()


def test_preview_never_shrinks_the_drawn_span(csv_path, mocker):
    """A new request's first preview starts at its first chunk: it must not erase the drawn span."""
    sheet = _FakeSheet(csv_path)

    class _Plot:
        xlim = (_epoch("2024-01-01T00:00:00"), _epoch("2024-01-21T00:00:00"))

        def set_limits(self, xlim=None, ylim=None):
            self.xlim = xlim

        def widen_y_to_visible(self):
            return False

    sheet._time_plot = _Plot()
    mocker.patch.object(sheet, "_render_traces")
    sheet._plot_data = PlotData(
        path=csv_path,
        time=np.array(["2024-01-01T00:00:00", "2024-01-10T00:00:00"], dtype="datetime64[ns]"),
        raw={},
        computed={},
    )
    sheet._apply_partial(_page(t0="2024-01-01T00:00:00", t1="2024-01-01T00:10:00"), PlotWindow())
    assert sheet._plot_data.time[-1] == np.datetime64("2024-01-10T00:00:00", "ns"), (
        f"a streamed preview must only extend the drawn data: {sheet._plot_data.time=}"
    )


def test_user_view_flag_comes_from_plot_gesture_state(csv_path):
    """Follow survives a reset (even a clamped one) and stops on any real X gesture."""
    sheet = _FakeSheet(csv_path)

    class _Plot:
        xlim = (_epoch("2024-01-01T00:00:00"), _epoch("2024-01-01T00:10:00"))
        _reset_y = False
        _user_x_moved = False

    sheet._time_plot = _Plot()
    sheet._plot_follow_data = False  # an earlier gesture
    sheet._on_view_changed(sheet._time_plot.xlim)
    assert sheet._plot_follow_data is False, "a plain view notify must not re-enable following"
    sheet._time_plot._reset_y = True  # reset view: xlim may be widened/clamped, never exactly home
    sheet._on_view_changed(sheet._time_plot.xlim)
    assert sheet._plot_follow_data is True, "a reset must follow the data again"
    assert sheet._plot_source_user is False, "a reset is not a source choice"
    sheet._time_plot._reset_y = False
    sheet._time_plot._user_x_moved = True  # pan/zoom
    sheet._on_view_changed(sheet._time_plot.xlim)
    assert sheet._plot_follow_data is False, "a pan/zoom must stop following the data"
    assert sheet._plot_source_user is True, "the user now drives this view: no auto source switch"


def test_sticky_follow_survives_auto_plot_state_change(csv_path):
    """fit_y / a fresh trace set clear ``_reset_y`` without a gesture: follow must stay."""
    sheet = _FakeSheet(csv_path)

    class _Plot:
        xlim = (_epoch("2024-01-01T00:00:00"), _epoch("2024-01-01T00:10:00"))
        _reset_y = False  # cleared by the automatic fit_y after a page
        _user_x_moved = False

    sheet._time_plot = _Plot()
    sheet._plot_follow_data = True
    sheet._on_view_changed(sheet._time_plot.xlim)
    assert sheet._plot_follow_data is True, "an automatic state change must not stop following"


def _seed_covered(sheet, spans, resolution=5.0):
    """Record spans as loaded at a good resolution, as `_note_res_span` does per settled page."""
    sheet._sync_res_spans()
    for a, b in spans:
        sheet._plot_res_spans = sheet_plot.add_res_span(
            sheet._plot_res_spans, (_epoch(a), _epoch(b)), resolution
        )


def test_top_up_ends_when_recorded_spans_cover_the_view(csv_path, mocker):
    """Two adjacent pages covering both sides of the view must end the top-up, not ping-pong.

    Each page alone leaves the other side "missing", so judging coverage by the last
    page alone asked for the two same spans alternately forever.
    """
    sheet = _FakeSheet(csv_path)
    sheet._time_plot = SimpleNamespace(
        xlim=(_epoch("2025-12-08T18:46:29"), _epoch("2025-12-09T02:59:13")), width=1000
    )
    _seed_covered(
        sheet,
        [("2025-12-08T08:01:45", "2025-12-08T20:20:52"), ("2025-12-08T20:20:52", "2025-12-09T08:39:58")],
    )
    sheet._plot_page = _page(t0="2025-12-08T20:20:52", t1="2025-12-09T08:39:58")  # last page: right side only
    request = mocker.patch.object(sheet, "_request_page")
    sheet._request_missing_after_page()
    request.assert_not_called()


def test_top_up_asks_a_hole_once(csv_path, mocker):
    """A hole that produced no usable data is not asked again until the next gesture."""
    sheet = _FakeSheet(csv_path)
    sheet._time_plot = SimpleNamespace(
        xlim=(_epoch("2025-12-08T18:46:29"), _epoch("2025-12-09T02:59:13")), width=1000
    )
    _seed_covered(sheet, [("2025-12-08T20:20:52", "2025-12-09T08:39:58")])  # left half still a hole
    sheet._plot_page = _page(t0="2025-12-08T20:20:52", t1="2025-12-09T08:39:58")
    request = mocker.patch.object(sheet, "_request_page")
    sheet._request_missing_after_page()
    assert request.call_count == 1, "the first hole is requested"
    sheet._request_missing_after_page()
    assert request.call_count == 1, "the same hole must not be requested twice"


def test_poll_coalesces_chunk_previews(csv_path, mocker):
    """Cumulative previews: one poll renders only the newest queued preview."""
    sheet = _FakeSheet(csv_path)
    partial = mocker.patch.object(sheet, "_apply_partial")
    requested = PlotWindow(row_offset=0, row_count=100, page_rows=200_000)
    pages = [_page(t0=f"2024-01-01T00:00:0{i}", t1=f"2024-01-01T00:00:0{i}", row_offset=0) for i in (1, 2, 3)]
    sheet._plot_token = 9
    sheet._plot_loading = True
    for page in pages:
        sheet._plot_queue.put((9, requested, False, page, None, True))
    sheet._poll_plot_load()
    assert partial.call_args_list == [mocker.call(pages[-1], requested)], (
        f"only the newest cumulative preview is worth a render: {partial.call_args_list=}"
    )


def _empty_page() -> PlotPage:
    return PlotPage(
        time=np.array([], dtype="datetime64[ns]"),
        raw={},
        computed={},
        time_bounds=("", ""),
        decimated=False,
        has_prev=False,
        has_next=False,
    )


def _bad_output_sheet(csv_path, tmp_path):
    """A sheet showing an output source, with a real TSV path for its cache key."""
    tsv = tmp_path / "out.tsv"
    tsv.write_text("Time\tv\n", encoding="utf-8")
    sheet = _FakeSheet(csv_path)
    source = OutputSource(kind="tsv", paths=(tsv,), tbl="", bin_s=0)
    sheet._plot_output_sources = (source,)
    sheet._plot_output_source = source
    sheet._plot_output_path = tsv
    sheet._plot_output_available = True
    sheet._plot_source = PlotSource.OUTPUT
    sheet._plot_output_loading = True
    return sheet, source


def test_empty_output_page_falls_back_to_base(csv_path, tmp_path, caplog, mocker):
    """A TSV that yields nothing is dropped with a warning and the base plot takes over."""
    sheet, source = _bad_output_sheet(csv_path, tmp_path)
    sheet._plot_output_token = 3
    request = mocker.patch.object(sheet, "_request_page")
    window = PlotWindow(time_start="2024-01-01T00:00:00", time_end="2024-01-01T01:00:00")
    sheet._plot_output_queue.put((3, window, _empty_page(), False))

    sheet._poll_output_page()

    assert sheet._plot_source is PlotSource.LIVE_CALC, "a dead output must not own the plot"
    assert sheet._plot_output_bad[str(source.cache_key)], "the source is remembered as bad"
    assert (str(source.cache_key), window.time_start, window.time_end) in sheet._plot_output_done, (
        "the empty window must not be asked again"
    )
    assert "Output plot" in caplog.text, "the fallback must be visible in the log"
    request.assert_called_once()
    assert sheet._plot_legend_reason().endswith(
        "no processed data in 2024-01-01T00:00:00..2024-01-01T01:00:00"
    ), "the reason still names the window"
    assert "out.tsv" in sheet._plot_legend_reason(), "the reason names the bad source"


def test_empty_output_page_keeps_a_user_chosen_source(csv_path, tmp_path, mocker):
    """An explicit pick is not overruled: the user sees the reason and the menu instead."""
    sheet, source = _bad_output_sheet(csv_path, tmp_path)
    sheet._plot_source_user = True
    sheet._plot_output_token = 3
    mocker.patch.object(sheet, "_request_page")
    window = PlotWindow(time_start="2024-01-01T00:00:00", time_end="2024-01-01T01:00:00")
    sheet._plot_output_queue.put((3, window, _empty_page(), False))

    sheet._poll_output_page()

    assert sheet._plot_source is PlotSource.OUTPUT, "the user's choice stays"
    assert sheet._plot_output_bad[str(source.cache_key)], "but the source is still marked bad"
    reason = sheet._plot_legend_reason()
    assert "out.tsv" in reason, f"the reason must name the source: {reason!r}"
    assert "no processed data in 2024-01-01T00:00:00..2024-01-01T01:00:00" in reason


def test_bad_output_is_listed_with_a_marker(csv_path, tmp_path):
    """The selector always offers the sources, the bad one marked instead of hidden."""
    from tcm_gui._i18n import STRINGS as _S

    sheet, source = _bad_output_sheet(csv_path, tmp_path)
    sheet._plot_output_bad[str(source.cache_key)] = "no processed data in 2024-01-01..2024-01-02 - widen"
    options = sheet._plot_source_options()
    assert PlotSource.RAW in options and PlotSource.LIVE_CALC in options, "raw is always reachable"
    assert options[source].endswith(f"({_S.get('plot.source.bad_short_no_data', 'no data')})"), (
        f"the bad output stays visible, marked with its short cause: {options=}"
    )


def _live_page(computed: dict) -> PlotPage:
    return PlotPage(
        time=np.array(["2024-01-01T00:00:00", "2024-01-01T00:01:00"], dtype="datetime64[ns]"),
        raw={"Ax": np.array([1.0, 2.0])},
        computed=computed,
        time_bounds=("2024-01-01T00:00:00", "2024-01-01T00:01:00"),
        decimated=False,
        has_prev=False,
        has_next=False,
        row_offset=0,
        row_count=2,
    )


def test_live_without_computed_channels_is_bad_and_falls_back_to_raw(csv_path, mocker, caplog):
    """Defaults-only coefs: live calc yields nothing — marked bad, auto-fallback to raw channels."""
    from tcm_gui._i18n import STRINGS as _S

    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.LIVE_CALC
    calls: list = []

    def fake_set(source, *, auto=False, **_kw):
        calls.append((source, auto))
        sheet._plot_source = source

    mocker.patch.object(sheet, "_set_plot_source", fake_set)
    with caplog.at_level("WARNING", logger="tcm_gui.sheet.plot"):
        sheet._apply_page(_live_page({}))
    assert "no calibration coefficients (defaults only)" in caplog.text, (
        f"the journal warning must stay English under any locale: {caplog.text!r}"
    )

    assert sheet._live_is_bad() == "plot.source.live_bad_no_coefs", (
        f"defaults-only live calc must be marked bad: {sheet._live_is_bad()=}"
    )
    assert calls == [(PlotSource.RAW, True)], f"auto fallback must leave live for raw: {calls=}"
    options = sheet._plot_source_options()
    assert options[PlotSource.LIVE_CALC].endswith(f"({_S.get('plot.source.live_bad_short_no_coefs')})"), (
        f"the bad live source stays visible, marked with its short cause: {options=}"
    )
    detail = sheet._output_bad_details()[PlotSource.LIVE_CALC]
    head = _S.get("plot.source.live_bad_detail", "").split("{name}")[0]
    assert detail.startswith(head) and _S.get("plot.source.live_bad_no_coefs") in detail, (
        f"the hover reason must explain live calc: {detail!r}"
    )
    assert detail in sheet._plot_legend_reason(), "the blank-panel hover must carry the same explanation"


def test_live_txt_without_computed_is_bad_and_falls_back_to_its_raw_twin(csv_path, tmp_path, mocker):
    """The text live entry is marked exactly like the NC one — and falls back to text raw."""
    from tcm_gui._i18n import STRINGS as _S

    sheet = _FakeSheet(csv_path)
    mocker.patch.object(sheet, "_base_load_path", return_value=str(tmp_path / "probe.raw.nc"))
    sheet._plot_source = PlotSource.LIVE_TXT
    calls: list = []

    def fake_set(source, *, auto=False, **_kw):
        calls.append((source, auto))
        sheet._plot_source = source

    mocker.patch.object(sheet, "_set_plot_source", fake_set)
    sheet._apply_page(_live_page({}))

    assert sheet._live_is_bad() == "plot.source.live_bad_no_coefs", f"{sheet._live_is_bad()=}"
    assert calls == [(PlotSource.RAW, True)], f"txt live must fall back to its own raw twin: {calls=}"
    options = sheet._plot_source_options()
    suffix = f"({_S.get('plot.source.live_bad_short_no_coefs')})"
    assert options[PlotSource.LIVE_TXT].endswith(f"probe.txt {suffix}"), f"{options=}"
    assert options[PlotSource.LIVE_CALC].endswith(suffix), f"{options=}"
    detail = sheet._output_bad_details()[PlotSource.LIVE_TXT]
    assert "probe.txt" in detail and "probe.raw.nc" not in detail, f"detail names its own file: {detail!r}"


def test_user_picked_live_txt_stays_and_manual_repick_clears_the_mark(csv_path, tmp_path, mocker):
    """A manual text-live pick is obeyed (marked, not switched); re-picking clears for a retry."""
    sheet = _FakeSheet(csv_path)
    mocker.patch.object(sheet, "_base_load_path", return_value=str(tmp_path / "probe.raw.nc"))
    sheet._plot_source = PlotSource.LIVE_TXT
    sheet._plot_source_user = True
    mocker.patch.object(sheet, "_set_plot_source", lambda *a, **k: None)
    sheet._apply_page(_live_page({}))

    assert sheet._plot_source is PlotSource.LIVE_TXT, "a user pick must not be auto-switched away"
    assert sheet._live_is_bad(), "the bad mark must land on the text live entry too"
    sheet._set_plot_source = sheet_plot.SheetPlotMixin._set_plot_source.__get__(sheet)  # real method
    sheet._set_plot_source(PlotSource.LIVE_TXT)
    assert sheet._live_is_bad() == "", "a manual re-pick clears the mark so the next page can re-judge"


def test_adopting_live_txt_respects_the_bad_mark(csv_path):
    """A tab that knows live calc yields nothing adopts neither live entry from a copy."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_data = PlotData(
        path=csv_path, time=np.array([0.0, 1.0]), raw={"Ax": np.zeros(2)}, computed={"Vabs": np.zeros(2)}
    )
    sheet._plot_live_bad = "plot.source.live_bad_no_coefs"
    assert sheet._adopt_plot_source(PlotSource.LIVE_TXT) is False
    sheet._plot_live_bad = ""
    assert sheet._adopt_plot_source(PlotSource.LIVE_TXT) is True


def test_user_picked_live_calc_stays_and_manual_repick_clears_the_mark(csv_path, mocker):
    """A manual live pick is obeyed (marked, not switched away); re-picking clears for a retry."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.LIVE_CALC
    sheet._plot_source_user = True
    mocker.patch.object(sheet, "_set_plot_source", lambda *a, **k: None)
    sheet._apply_page(_live_page({}))

    assert sheet._plot_source is PlotSource.LIVE_CALC, "a user pick must not be auto-switched away"
    assert sheet._live_is_bad(), "the bad mark must still explain itself"
    sheet._set_plot_source = sheet_plot.SheetPlotMixin._set_plot_source.__get__(sheet)  # real method
    sheet._set_plot_source(PlotSource.LIVE_CALC)
    assert sheet._live_is_bad() == "", "a manual re-pick clears the mark so the next page can re-judge"


def test_live_with_finite_computed_channels_stays_healthy(csv_path):
    """Finite computed channels: live calc is neither bad nor switched."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.LIVE_CALC
    sheet._apply_page(_live_page({"Ve": np.array([1.0, 2.0])}))
    assert sheet._live_is_bad() == "", f"finite computed channels must stay healthy: {sheet._live_is_bad()=}"
    assert sheet._plot_source is PlotSource.LIVE_CALC, "healthy live calc must not be switched away"


def test_edited_coefficients_overlay_the_baseline(csv_path):
    """Live sheet coef edits (values, dates, corrections) overlay the loaded baseline for paging."""
    import dataclasses

    from tcm import config

    sheet = _FakeSheet(csv_path)
    sheet._cfg = {"coefficients": dataclasses.asdict(config.ConfigCoefficients())}
    sheet.get_edited_coefs = lambda: {
        "Ag": [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
        "kVabs": [1.0, 2.0, 3.0],
    }
    sheet.get_edited_dates = lambda: {"Ag": "2026-01-01T00:00:00"}
    sheet.get_edited_full = lambda: {
        "coefficients": {"corrections": {"zeroing": {"time_ranges": ["2026-01-01T00:00:00"]}}}
    }

    edited = sheet._edited_coefficients()

    assert edited is not None, "edited coefs must overlay the baseline"
    assert edited["Ag"][0][0] == 2.0, f"edited Ag must win: {edited['Ag']=}"
    assert edited["Vabs"]["k"] == [1.0, 2.0, 3.0], f"edited Vabs.k must nest: {edited['Vabs']=}"
    assert edited["Vabs"]["switch_to_linear"] == 70.0, "untouched Vabs leaves must survive the overlay"
    assert edited["dates"]["dates"]["Ag"] == "2026-01-01T00:00:00", (
        f"edited dates must nest: {edited['dates']=}"
    )
    assert edited["corrections"]["zeroing"]["time_ranges"] == ["2026-01-01T00:00:00"], (
        f"edited corrections must overlay: {edited['corrections']=}"
    )
    assert edited["Cg"] == [10, 10, 10], "untouched baseline leaves must survive"


def test_live_heals_in_raw_mode_and_returns(csv_path, mocker):
    """Finite computed on a later page clears the bad mark; an auto-fallback returns to live."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.RAW
    sheet._plot_live_bad = "plot.source.live_bad_no_coefs"
    calls: list = []

    def fake_set(source, *, auto=False, **_kw):
        calls.append((source, auto))
        sheet._plot_source = source

    mocker.patch.object(sheet, "_set_plot_source", fake_set)
    sheet._apply_page(_live_page({"Ve": np.array([1.0, 2.0])}))

    assert sheet._live_is_bad() == "", f"a healthy page must clear the mark: {sheet._live_is_bad()=}"
    assert calls == [(PlotSource.LIVE_CALC, True)], f"auto-fallback must return to live: {calls=}"


def test_healed_text_raw_returns_to_its_live_twin(csv_path, tmp_path, mocker):
    """Split pairs heal per file: text raw returns to text live, not to the NC entry."""
    sheet = _FakeSheet(csv_path)
    mocker.patch.object(sheet, "_base_load_path", return_value=str(tmp_path / "probe.raw.nc"))
    sheet._plot_source = PlotSource.RAW
    sheet._plot_live_bad = "plot.source.live_bad_no_coefs"
    calls: list = []

    def fake_set(source, *, auto=False, **_kw):
        calls.append((source, auto))
        sheet._plot_source = source

    mocker.patch.object(sheet, "_set_plot_source", fake_set)
    sheet._apply_page(_live_page({"Ve": np.array([1.0, 2.0])}))
    assert calls == [(PlotSource.LIVE_TXT, True)], f"healing must return to the raw entry's twin: {calls=}"


def test_known_bad_live_calc_is_never_the_auto_default(csv_path):
    """``_ensure_plot_source`` picks raw, not a live source already known to yield nothing."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_live_bad = "plot.source.live_bad_no_coefs"
    sheet._plot_source = None
    sheet._ensure_plot_source()
    assert sheet._plot_source is PlotSource.RAW, (
        f"bad live calc must not be auto-picked: {sheet._plot_source=}"
    )


def test_late_lazy_edges_unpin_pan_and_reset(csv_path):
    """Log scenario: first page renders inside the crop, file edges land later via lazy fill.

    Pan-left must stop clamping at the crop start once the edges arrive, the
    missing-span top-up must see the unloaded left part, and reset must land
    on the file edges — not on the first page.
    """
    from tcm_gui.app.pages import AppPagesMixin
    from tcm_gui.plot import SheetTimePlot, Trace

    full = ("2024-01-01T00:00:00", "2024-01-02T00:00:00")
    crop = ("2024-01-01T12:00:00", "2024-01-01T13:00:00")
    sheet = _FakeSheet(csv_path)
    sheet._cfg = {"raw": {"path": str(csv_path), "time_ranges": [crop[0], crop[1]]}}
    sheet._plot_source = PlotSource.RAW
    sheet._plot_active = True
    plot = object.__new__(SheetTimePlot)
    plot.xlim = plot.ylim = None
    plot._xfull = plot._yfull = (0.0, 1.0)
    plot._is_time = True
    plot._lines = []
    plot._ver = 0
    plot._home_x = None
    plot._initial_x = None
    plot._reset_y = False
    plot._back = []
    plot._fwd = []
    plot.blocked = False
    plot.on_view_changed = None
    plot._request = lambda: None
    sheet._time_plot = plot

    page = replace(
        _live_page({"Ve": np.array([1.0, 2.0])}),
        time=np.array([crop[0], crop[1]], dtype="datetime64[ns]"),
        time_bounds=crop,
    )
    sheet._apply_page(page)
    crop_x = (_epoch(crop[0]), _epoch(crop[1]))
    assert plot.xlim == pytest.approx(crop_x), f"premise: first page pins the view: {plot.xlim=}"
    plot._apply_limits(xlim=(_epoch(full[0]), crop_x[0]), clamp=True)
    assert plot.xlim[0] == pytest.approx(crop_x[0]), "premise: pan-left clamps at the crop before edges land"

    app = object.__new__(AppPagesMixin)
    app._pages = {"probe": sheet}
    app._yaml_paths = {}
    app._full_mode = False
    app._apply_lazy_fill("probe", [full[0], full[1]], None, None)

    full_x = (_epoch(full[0]), _epoch(full[1]))
    assert plot._xfull == pytest.approx(full_x), f"late edges must widen the extent: {plot._xfull=}"
    assert plot._home_x == pytest.approx(full_x), f"reset target must follow the file edges: {plot._home_x=}"
    assert plot.xlim == pytest.approx(full_x), f"the untouched view must widen to the file: {plot.xlim=}"
    plot._apply_limits(xlim=(full_x[0], crop_x[0]), clamp=True)
    assert plot.xlim[0] == pytest.approx(full_x[0]), (
        f"pan-left must no longer clamp at the crop: {plot.xlim=}"
    )
    assert sheet._plot_missing_view_span(plot.xlim) is not None, "the unloaded left part must be requested"
    plot.reset_view()
    assert plot.xlim == pytest.approx(full_x), f"reset must land on the file edges: {plot.xlim=}"


def test_empty_output_reason_names_the_window_and_the_source_range(csv_path, tmp_path):
    """The reason says which window is empty and whether widening can help."""
    tsv = tmp_path / "out.tsv"
    tsv.write_text("Time\tv\n2024-01-01 00:10:00\t1\n2024-01-01 00:20:00\t2\n", encoding="utf-8")
    sheet = _FakeSheet(csv_path)
    sheet._plot_output_source = OutputSource(kind="tsv", paths=(tsv,), tbl="", bin_s=0)
    reason = lambda a, b: sheet._output_empty_reason(PlotWindow(time_start=a, time_end=b))
    after = reason("2024-01-01T01:00:00", "2024-01-01T02:00:00")
    assert "2024-01-01T01:00:00..2024-01-01T02:00:00" in after, "the empty window is named"
    assert "widen the window" in after and "2024-01-01T00:10:00..2024-01-01T00:20:00" in after, (
        f"the source's own range and the way back must be explicit: {after=}"
    )
    inside = reason("2024-01-01T00:12:00", "2024-01-01T00:18:00")
    assert "pick another source or widen" in inside, (
        f"an empty window inside the range offers both ways: {inside=}"
    )
    whole = reason("2024-01-01T00:00:00", "2024-01-01T00:30:00")
    assert "pick another source" in whole, (
        f"a window wider than the source cannot be helped by zoom: {whole=}"
    )


def test_settled_empty_output_window_is_not_requested_again(csv_path, tmp_path, mocker):
    """The same window is not re-dispatched after it settled empty (the request loop)."""
    sheet, source = _bad_output_sheet(csv_path, tmp_path)
    window = PlotWindow(time_start="2024-01-01T00:00:00", time_end="2024-01-01T01:00:00")
    sheet._plot_output_key = (source.cache_key, window.time_start, window.time_end)
    sheet._plot_output_loading = False
    sheet._plot_output_done.add(sheet._plot_output_key)
    mocker.patch.object(sheet, "_output_window", lambda fine=False: window)
    spawn = mocker.patch.object(sheet_plot.gui_threads, "spawn")

    sheet._request_output_page()

    spawn.assert_not_called()


def test_legend_keeps_the_source_menu_without_data(mocker):
    """No loaded data must not remove the source selector - the way back to raw."""
    from tcm_gui.app import App

    app = App.__new__(App)
    app._plot_legend = mocker.Mock()
    app._bind_legend_events = lambda _w: None
    app._bind_plot_hover = lambda _cs: None
    app._sync_plot_legend_width = lambda: None
    cs = SimpleNamespace(
        _plot_has_data=False,
        _plot_visible_data=lambda: None,
        _plot_selected=set(),
        _active_plot_source=lambda: PlotSource.LIVE_CALC,
        _set_plot_selection=lambda *a, **k: None,
        _set_plot_source=lambda *a, **k: None,
        _plot_source_options=lambda: {PlotSource.RAW: "raw"},
        _plot_legend_reason=lambda: "",
        _output_bad_details=lambda: {},
    )

    App._update_plot_legend(app, cs)

    app._plot_legend.place_forget.assert_not_called()
    app._plot_legend.clear.assert_not_called()
    app._plot_legend.update_legend.assert_called_once()


def test_legend_places_without_data(mocker):
    """Hovering must place the selector frame even when nothing can be drawn."""
    from tcm_gui.app import App

    app = App.__new__(App)
    app._current = "i90"
    app._plot_legend_show_job = "job"
    app._plot_legend = mocker.Mock()
    app._log = mocker.Mock()
    app._plot_legend_width = lambda: 300
    app._bind_legend_events = lambda _w: None

    App._show_plot_legend(app)

    app._plot_legend.place.assert_called_once()
    app._plot_legend.set_collapsed.assert_called_with(True)


def test_legend_hover_hides_only_without_a_page(mocker):
    """The hover handler keys on the active page, not on loaded data."""
    from tcm_gui.app import App

    app = App.__new__(App)
    app._current = None
    app._hide_plot_legend = mocker.Mock()

    App._on_plot_legend_motion(app, SimpleNamespace(x_root=0, y_root=0))

    app._hide_plot_legend.assert_called_once()


def test_preview_renders_are_throttled(csv_path, mocker):
    """Back-to-back previews render at most once per interval; the next preview carries the data."""
    sheet = _FakeSheet(csv_path)
    partial = mocker.patch.object(sheet, "_apply_partial")
    requested = PlotWindow(row_offset=0, row_count=100, page_rows=200_000)
    first = _page(t0="2024-01-01T00:00:01", t1="2024-01-01T00:00:01", row_offset=0)
    second = _page(t0="2024-01-01T00:00:02", t1="2024-01-01T00:00:02", row_offset=0)
    sheet._plot_token = 9
    sheet._plot_loading = True
    sheet._plot_queue.put((9, requested, False, first, None, True))
    sheet._poll_plot_load()
    sheet._plot_queue.put((9, requested, False, second, None, True))
    sheet._poll_plot_load()
    assert partial.call_args_list == [mocker.call(first, requested)], (
        f"the second preview must wait for the interval: {partial.call_args_list=}"
    )
    sheet._plot_preview_last = 0.0  # as if the interval elapsed
    sheet._plot_queue.put((9, requested, False, second, None, True))
    sheet._poll_plot_load()
    assert partial.call_args_list[-1] == mocker.call(second, requested), "an overdue preview renders"


def test_output_preview_renders_are_throttled(csv_path, mocker):
    """The TSV output previews obey the same render throttle as the base previews."""
    sheet = _FakeSheet(csv_path)
    partial = mocker.patch.object(sheet, "_apply_partial")
    requested = PlotWindow(row_offset=0, row_count=100, page_rows=200_000)
    first = _page(t0="2024-01-01T00:00:01", t1="2024-01-01T00:00:01", row_offset=0)
    second = _page(t0="2024-01-01T00:00:02", t1="2024-01-01T00:00:02", row_offset=0)
    sheet._plot_source = PlotSource.OUTPUT
    sheet._plot_output_token = 4
    sheet._plot_output_loading = True
    sheet._plot_output_queue.put((4, requested, first, True))
    sheet._poll_output_page()
    sheet._plot_output_queue.put((4, requested, second, True))
    sheet._poll_output_page()
    assert partial.call_args_list == [mocker.call(first, requested, output=True)], (
        f"the second output preview must wait for the interval: {partial.call_args_list=}"
    )


def test_fine_reload_settle_keeps_the_coarse_halo(csv_path, mocker):
    """A settled zoom-in reload never discards drawn data: the old span stays as a background."""
    sheet = _FakeSheet(csv_path)
    view = (_epoch("2024-01-01T00:00:00"), _epoch("2024-01-01T00:20:00"))
    sheet._plot_source = PlotSource.OUTPUT
    t = np.array(["2024-01-01T00:10:00", "2024-01-01T10:00:00"], dtype="datetime64[ns]")
    sheet._plot_output_data = PlotData(path=csv_path, time=t, raw={}, computed={"Vabs": np.zeros(2)})
    sheet._time_plot = SimpleNamespace(xlim=view)
    fine = PlotPage(
        time=np.array(["2024-01-01T00:00:00", "2024-01-01T00:20:00"], dtype="datetime64[ns]"),
        raw={},
        computed={"Vabs": np.ones(2)},
        time_bounds=("2024-01-01T00:00:00", "2024-01-01T00:20:00"),
        decimated=True,
        has_prev=True,
        has_next=True,
    )
    sheet._plot_output_token = 4
    sheet._plot_output_loading = True
    sheet._plot_output_queue.put((4, PlotWindow(), fine, False))
    mocker.patch.object(sheet, "_render_traces")
    mocker.patch.object(sheet, "_output_window", return_value=PlotWindow())  # the queued request is current
    sheet._poll_output_page()
    kept = set(np.datetime_as_string(sheet._plot_output_data.time, unit="m"))
    labels = np.datetime_as_string(sheet._plot_output_data.time, unit="m")
    vals = dict(zip(labels, sheet._plot_output_data.computed["Vabs"]))
    assert vals.get("2024-01-01T10:00") == 0.0, f"the old sample must survive with its value: {vals=}"
    assert {"2024-01-01T00:00", "2024-01-01T00:20", "2024-01-01T10:00"} <= kept, (
        f"the old span must stay as a background: {kept=}"
    )


def test_poll_keeps_settled_page_behind_previews(csv_path, mocker):
    """A settled page in the queue must not be dropped with the older previews."""
    sheet = _FakeSheet(csv_path)
    applied = mocker.patch.object(sheet, "_apply_page")
    mocker.patch.object(sheet, "_apply_partial")
    requested = PlotWindow(row_offset=0, row_count=100, page_rows=200_000)
    preview = _page(t0="2024-01-01T00:00:01", t1="2024-01-01T00:00:02", row_offset=0)
    final = _page(t0="2024-01-01T00:00:00", t1="2024-01-01T00:00:10", row_offset=0)
    sheet._plot_token = 9
    sheet._plot_loading = True
    sheet._plot_queue.put((9, requested, False, preview, None, True))
    sheet._plot_queue.put((9, requested, False, final, "sig", False))
    sheet._poll_plot_load()
    applied.assert_called_once()
    assert applied.call_args.args[0] is final, f"the settled page must win: {applied.call_args=}"


def test_out_of_view_page_never_blanks_the_plot():
    """A wrong row estimate loads a far chunk: the drawn view must survive it."""
    old = PlotData(
        path=Path("x"),
        time=np.array(["2024-01-01T00:00:00", "2024-01-01T00:10:00"], dtype="datetime64[ns]"),
        raw={},
        computed={},
    )
    far = PlotData(
        path=Path("x"),
        time=np.array(["2024-02-01T00:00:00", "2024-02-01T00:10:00"], dtype="datetime64[ns]"),
        raw={},
        computed={},
    )
    view = (_epoch("2024-01-01T00:00:00"), _epoch("2024-01-01T00:10:00"))
    assert merge_pages(old, far, keep=view) is old, "an out-of-view page must not erase drawn data"
    elsewhere = (_epoch("2024-03-01T00:00:00"), _epoch("2024-03-02T00:00:00"))
    moved = merge_pages(old, far, keep=elsewhere)
    assert moved.time[-1] == far.time[-1] and moved.time.size > far.time.size, (
        f"a genuine move keeps the old page as a background: {moved.time=}"
    )


def test_base_preview_never_touches_an_output_view(csv_path, mocker):
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    render = mocker.patch.object(sheet, "_render_traces")
    sheet._apply_partial(_page(t0="2024-01-01T00:00:00", t1="2024-01-01T00:00:05"), PlotWindow())
    render.assert_not_called()
    assert sheet._plot_data is None, "a base preview must not repaint the output view"


def test_unchanged_preview_is_not_rendered(csv_path, mocker):
    """A cumulative preview that adds no sample must not trigger a full canvas redraw."""
    sheet = _FakeSheet(csv_path)
    render = mocker.patch.object(sheet, "_render_traces")
    page = _page(t0="2024-01-01T00:00:00", t1="2024-01-01T00:00:05")
    sheet._apply_partial(page, PlotWindow())
    sheet._apply_partial(page, PlotWindow())
    assert render.call_count == 1, f"identical previews render once: {render.call_count=}"


def test_cumulative_preview_replaces_instead_of_unions(csv_path, mocker):
    """Each preview already covers everything loaded: unioning them blew past the cap."""
    sheet = _FakeSheet(csv_path)
    mocker.patch.object(sheet, "_render_traces")

    def preview(t0: str, t1: str) -> PlotPage:
        time = np.arange(
            np.datetime64(t0, "ns"), np.datetime64(t1, "ns"), np.timedelta64(1, "h"), dtype="datetime64[ns]"
        )
        return PlotPage(
            time=time,
            raw={},
            computed={},
            time_bounds=(t0, t1),
            decimated=False,
            has_prev=False,
            has_next=False,
        )

    first = preview("2024-01-01T00:00:00", "2024-01-01T03:00:00")
    second = preview("2024-01-01T00:00:00", "2024-01-01T05:00:00")
    sheet._apply_partial(first, PlotWindow())
    sheet._apply_partial(second, PlotWindow())
    assert sheet._plot_data.time.size == second.time.size, (
        f"the newest cumulative preview supersedes the older one: {sheet._plot_data.time.size=}"
    )
    assert np.array_equal(sheet._plot_data.time, second.time), "the drawn page must be the newest preview"


def _tsv_source(tmp_path, name: str, rows: list[str]) -> OutputSource:
    path = tmp_path / name
    path.write_text("Time\tv\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return OutputSource(kind="tsv", paths=(path,), tbl="i01", bin_s=None)


def test_source_time_bounds_reads_tsv_head_and_tail(tmp_path):
    """Bounds come from the head (time + step) and the tail, not a full file read."""
    source = _tsv_source(
        tmp_path, "c.tsv", ["2024-01-01 00:00:00\t1", "2024-01-01 00:00:05\t2", "2024-01-01 00:10:00\t3"]
    )
    bounds = source_time_bounds(source)
    assert bounds.start == np.datetime64("2024-01-01T00:00:00", "ns"), f"{bounds=}"
    assert bounds.end == np.datetime64("2024-01-01T00:10:00", "ns"), f"{bounds=}"
    assert bounds.step_s == 5.0, f"{bounds=}"
    assert bounds.covers("2024-01-01T00:00:05", "2024-01-01T00:09:55", tol_s=5.0), "one step short is fine"
    assert not bounds.covers("2024-01-01T00:00:00", "2024-01-01T00:20:00", tol_s=5.0), "a missing tail"


def test_auto_source_switch_requires_full_time_range_coverage(csv_path, tmp_path):
    """Auto pick only a source spanning raw.time_ranges (within its step)."""
    source = _tsv_source(
        tmp_path, "a.tsv", ["2024-01-01 00:00:01\t1", "2024-01-01 00:00:02\t2", "2024-01-01 00:59:59\t3"]
    )
    sheet = _FakeSheet(csv_path)
    sheet._plot_output_sources = (source,)
    sheet._plot_output_available = True
    sheet._cfg["raw"]["time_ranges"] = ["2024-01-01T00:00:00", "2024-01-01T01:00:00"]
    sheet._ensure_plot_source()
    assert sheet._plot_source is PlotSource.OUTPUT, "a full-covering output must be picked"
    assert sheet._plot_output_source is source, "the picked source must be the covering one"


def test_auto_source_switch_skips_a_partial_source(csv_path, tmp_path):
    """A source covering only one edge must not replace the base plot."""
    source = _tsv_source(
        tmp_path, "b.tsv", ["2024-01-01 00:30:00\t1", "2024-01-01 00:30:01\t2", "2024-01-01 01:00:00\t3"]
    )
    sheet = _FakeSheet(csv_path)
    sheet._plot_output_sources = (source,)
    sheet._plot_output_available = True
    sheet._cfg["raw"]["time_ranges"] = ["2024-01-01T00:00:00", "2024-01-01T01:00:00"]
    sheet._ensure_plot_source()
    assert sheet._plot_source is PlotSource.LIVE_CALC, "only a fully covering source may auto-win"


def test_rebuild_selects_a_covering_output_before_the_first_base_read(csv_path, tmp_path, mocker):
    """No base TXT read is started only to be cancelled: the source is picked first."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_active = True
    source = _tsv_source(tmp_path, "a.tsv", ["2024-01-01 00:00:00\t1", "2024-01-01 00:01:00\t2"])

    def _discover() -> None:
        sheet._plot_output_sources = (source,)
        sheet._plot_output_available = True

    mocker.patch.object(sheet, "_recompute_output_state", side_effect=_discover)
    base = mocker.patch.object(sheet, "_request_page")
    outp = mocker.patch.object(sheet, "_request_output_page")
    sheet._refresh_time_plot()
    base.assert_not_called()
    outp.assert_called_once()
    assert sheet._plot_source is PlotSource.OUTPUT, "the covering output owns the first read"


def test_rebuild_keeps_a_user_chosen_base_source(csv_path, mocker):
    """An explicit source pick must survive a rebuild without a discovery round."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.RAW
    sheet._plot_source_user = True
    recompute = mocker.patch.object(sheet, "_recompute_output_state")
    base = mocker.patch.object(sheet, "_request_page")
    mocker.patch.object(sheet, "_request_output_page")
    sheet._refresh_time_plot()
    recompute.assert_not_called()
    base.assert_called_once()


def test_rebuild_loads_the_output_page_without_a_base_read(csv_path, tmp_path, mocker):
    """No view exists yet: the output page must still start, and only as TSV.

    The first base page used to establish the viewport the output request needed;
    picking the output before the read must not leave it with no window at all.
    """
    sheet = _FakeSheet(csv_path)
    sheet._plot_active = True
    source = _tsv_source(
        tmp_path, "a.tsv", [f"2024-01-01 00:{i // 60:02d}:{i % 60:02d}\t{i}" for i in range(120)]
    )

    def _discover() -> None:
        sheet._plot_output_sources = (source,)
        sheet._plot_output_available = True

    mocker.patch.object(sheet, "_recompute_output_state", side_effect=_discover)
    mocker.patch.object(sheet_plot.gui_threads, "spawn", side_effect=lambda fn: fn())
    mocker.patch.object(sheet, "_render_traces")
    events: list[tuple[bool, str]] = []
    sheet.on_plot_loading = lambda active, text: events.append((active, text))
    sheet._refresh_time_plot()
    sheet._poll_output_page()
    assert sheet._plot_output_data is not None, "the output page must load without a base page"
    assert sheet._plot_has_data, "the loaded output must count as plot data"
    captions = [text for active, text in events if active]
    assert captions == [sheet_plot._S["plot.drawing_by"].format(kind="TSV")], (
        f"only the output load may claim the caption, never TXT: {events=}"
    )


def _legend_app(root, pages: dict, current: str):
    """App fragment with a real PlotLegend over one log, for frame-level tests."""
    import tkinter as tk

    from tcm_gui.app import App

    app = App.__new__(App)
    app.root = root
    app._log = tk.Text(root)
    app._log.pack()
    app._set_status = lambda *_a, **_k: None
    app._cancel_dwell = lambda *_a, **_k: None
    app._init_plot_ui()
    app._pages = dict(pages)
    app._current = current
    return app


def test_legend_controls_exist_for_an_output_only_plot(csv_path, _session_tk_root):
    """The source selector and channel checkboxes must appear with only output data drawn."""
    if _session_tk_root is None:
        pytest.skip("Tk not available")
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    sheet._plot_output_source = OutputSource(kind="tsv", paths=(csv_path,), tbl="i01", bin_s=None)
    sheet._plot_output_data = PlotData(
        path=csv_path, time=np.array([0.0, 1.0]), raw={}, computed={"Vabs": np.zeros(2)}
    )
    app = _legend_app(_session_tk_root, {"probe": sheet}, "probe")
    app._update_plot_legend(sheet)
    assert app._plot_legend._source_box is not None, "the source selector must be built"
    assert set(app._plot_legend._checks) == {"Vabs"}, f"channel checkbox missing: {app._plot_legend._checks=}"


def test_the_frame_shows_a_channel_checked_in_another_tab(csv_path, _session_tk_root):
    """End to end: checking P_counts in tab A leaves it checked in tab B's legend."""
    if _session_tk_root is None:
        pytest.skip("Tk not available")
    from tcm_gui.app import App

    def _page() -> PlotData:
        return PlotData(
            path=csv_path,
            time=np.array([0.0, 1.0]),
            raw={"Ax": np.zeros(2), "P_counts": np.zeros(2)},
            computed={},
        )

    origin, other = _FakeSheet(csv_path), _FakeSheet(csv_path)
    for sheet in (origin, other):
        sheet._plot_source = PlotSource.RAW
        sheet._plot_data = _page()
    app = _legend_app(_session_tk_root, {"a": origin, "b": other}, "a")
    origin.on_plot_source = lambda source, selected: App._on_plot_source(app, source, selected)
    origin._set_plot_selection({"Ax", "P_counts"})
    app._current = "b"
    app._update_plot_legend(other)
    assert app._plot_legend._vars["P_counts"].get() is True, "the frame must mirror the copied state"


def test_output_only_plot_counts_as_data(csv_path):
    """The legend and render gates must accept an output page: no base page is read."""
    sheet = _FakeSheet(csv_path)
    assert not sheet._plot_has_data
    sheet._plot_output_data = PlotData(path=csv_path, time=np.array([0.0, 1.0]), raw={}, computed={})
    assert sheet._plot_has_data, "a persisted output page is plot data too"


def test_preserve_refresh_with_output_only_data_keeps_the_view(csv_path, mocker):
    """A Run-end preserve refresh must not destroy an output-only plot and its view."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    sheet._plot_output_available = True
    sheet._plot_output_data = PlotData(path=csv_path, time=np.array([0.0, 1.0]), raw={}, computed={})
    sheet._time_plot = SimpleNamespace(xlim=(0.0, 1.0))
    mocker.patch.object(sheet, "_request_output_page")
    destroy = mocker.patch.object(sheet, "_destroy_time_plot")
    sheet._refresh_time_plot(preserve=True)
    destroy.assert_not_called()


def test_adopting_a_base_source_copies_the_channels_without_a_read(csv_path, mocker):
    """Another tab's raw/live switch applies from the loaded base page: no page request."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.LIVE_CALC
    sheet._plot_data = PlotData(
        path=csv_path,
        time=np.array([0.0, 1.0]),
        raw={"Ax": np.zeros(2), "Ay": np.zeros(2)},
        computed={"Vabs": np.zeros(2)},
    )
    request = mocker.patch.object(sheet, "_request_page")
    sheet._adopt_plot_state(PlotSource.RAW, {"Ax"})
    assert sheet._plot_source is PlotSource.RAW
    assert sheet._plot_selected == {"Ax"}
    request.assert_not_called()


def test_adopting_without_base_data_keeps_the_source_and_copies_the_boxes(csv_path):
    """No base page in memory: the source is not switched (no read), the boxes still copy."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.LIVE_CALC
    sheet._adopt_plot_state(PlotSource.RAW, {"Ax"})
    assert sheet._plot_source is PlotSource.LIVE_CALC, "adopting without data would read the file"
    assert sheet._plot_selected == {"Ax"}, "checkbox state needs no page: it must still copy"


def test_adopting_the_same_output_copies_the_channels_without_a_read(csv_path, tmp_path, mocker):
    """The very output already shown is re-selected from memory with the shared channels."""
    sheet = _FakeSheet(csv_path)
    source = _tsv_source(tmp_path, "a.tsv", ["2024-01-01 00:00:00\t1", "2024-01-01 00:01:00\t2"])
    sheet._plot_source = PlotSource.OUTPUT
    sheet._plot_output_source = source
    sheet._plot_output_sources = (source,)
    sheet._plot_output_data = PlotData(
        path=source.paths[0],
        time=np.array([0.0, 1.0]),
        raw={},
        computed={"Ve": np.zeros(2), "Vabs": np.zeros(2)},
    )
    request = mocker.patch.object(sheet, "_request_output_page")
    sheet._adopt_plot_state(source, {"Vabs"})
    assert sheet._plot_selected == {"Vabs"}
    request.assert_not_called()


def test_adopting_another_output_keeps_the_file_and_takes_compatible_channels(csv_path, tmp_path, mocker):
    """A tab on a different result file is never re-read: only the shared channel boxes change."""
    sheet = _FakeSheet(csv_path)
    mine = _tsv_source(tmp_path, "mine.tsv", ["2024-01-01 00:00:00\t1", "2024-01-01 00:01:00\t2"])
    other = _tsv_source(tmp_path, "other.tsv", ["2024-01-01 00:00:00\t1", "2024-01-01 00:01:00\t2"])
    sheet._plot_source = PlotSource.OUTPUT
    sheet._plot_output_source = mine
    sheet._plot_output_data = PlotData(
        path=mine.paths[0],
        time=np.array([0.0, 1.0]),
        raw={},
        computed={"Ve": np.zeros(2), "Vabs": np.zeros(2)},
    )
    sheet._plot_selected = {"Ve"}
    request = mocker.patch.object(sheet, "_request_output_page")
    sheet._adopt_plot_state(other, {"Vabs", "Temp"})
    assert sheet._plot_output_source is mine, "another result file is not switched in"
    assert sheet._plot_selected == {"Vabs"}, "only the channels both sources have are copied"
    request.assert_not_called()


def test_a_legend_change_reaches_every_other_tab(csv_path, mocker):
    """The app forwards one legend change to all open configurations except its origin."""
    from tcm_gui.app import App

    app = App.__new__(App)
    origin, other = _FakeSheet(csv_path), _FakeSheet(csv_path)
    app._pages = {"a": origin, "b": other}
    app._current = "a"
    adopt = mocker.patch.object(other, "_adopt_plot_state")
    origin_adopt = mocker.patch.object(origin, "_adopt_plot_state")
    App._on_plot_source(app, PlotSource.RAW, {"Ax"})
    adopt.assert_called_once_with(PlotSource.RAW, {"Ax"})
    origin_adopt.assert_not_called()


def test_a_channel_toggle_is_copied_to_another_tab_with_loaded_data(csv_path):
    """Checking P_counts in one tab must check it in every tab that holds the same page."""
    from tcm_gui.app import App

    app = App.__new__(App)
    origin, other = _FakeSheet(csv_path), _FakeSheet(csv_path)
    for sheet in (origin, other):
        sheet._plot_source = PlotSource.RAW
        sheet._plot_data = PlotData(
            path=csv_path,
            time=np.array([0.0, 1.0]),
            raw={"Ax": np.zeros(2), "P_counts": np.zeros(2)},
            computed={},
        )
    origin.on_plot_source = lambda source, selected: App._on_plot_source(app, source, selected)
    app._pages = {"a": origin, "b": other}
    app._current = "a"
    origin._set_plot_selection({"Ax", "P_counts"})
    assert other._plot_selected == {"Ax", "P_counts"}, (
        f"the checkbox states must mirror: {other._plot_selected=}"
    )


def test_a_channel_toggle_survives_a_tab_switch_that_unloaded_the_plot(csv_path):
    """Leaving a tab releases its plot data: the copied boxes must survive to the next page."""
    from tcm_gui.app import App

    def _page() -> PlotData:
        return PlotData(
            path=csv_path,
            time=np.array([0.0, 1.0]),
            raw={"Ax": np.zeros(2), "Ay": np.zeros(2), "P_counts": np.zeros(2)},
            computed={},
        )

    app = App.__new__(App)
    origin, other = _FakeSheet(csv_path), _FakeSheet(csv_path)
    origin._plot_source = other._plot_source = PlotSource.RAW
    origin._plot_data = _page()
    other._plot_data = None  # the tab was left: pages.py drops the plot data of an inactive tab
    origin.on_plot_source = lambda source, selected: App._on_plot_source(app, source, selected)
    app._pages = {"a": origin, "b": other}
    app._current = "a"
    origin._set_plot_selection({"Ax", "P_counts"})
    other._plot_data = _page()  # the next page arrives after switching back
    other._sync_plot_selection()
    assert other._plot_selected == {"Ax", "P_counts"}, (
        f"a box checked in one tab must be checked in the other: {other._plot_selected=}"
    )


def test_adopting_copies_compatible_channels_when_the_source_cannot_be_adopted(csv_path, tmp_path):
    """An output-only tab keeps its source but still takes the channel boxes it shares."""
    sheet = _FakeSheet(csv_path)
    source = _tsv_source(tmp_path, "a.tsv", ["2024-01-01 00:00:00\t1", "2024-01-01 00:01:00\t2"])
    sheet._plot_source = PlotSource.OUTPUT
    sheet._plot_output_source = source
    sheet._plot_output_data = PlotData(
        path=source.paths[0],
        time=np.array([0.0, 1.0]),
        raw={},
        computed={"Ve": np.zeros(2), "Vabs": np.zeros(2)},
    )
    sheet._adopt_plot_state(PlotSource.RAW, {"Vabs", "Ax"})
    assert sheet._plot_source is PlotSource.OUTPUT, "no base page: the source must stay"
    assert sheet._plot_selected == {"Vabs"}, f"only the shared boxes may change: {sheet._plot_selected=}"


def test_hover_hint_joins_coordinates_and_clears_after_load(csv_path, mocker):
    """The waiting hint follows the coordinates and disappears when the page settles."""
    sheet = _FakeSheet(csv_path)
    seen: list[str] = []
    sheet.on_plot_hover = seen.append
    mocker.patch.object(sheet, "_schedule_plot_hover_refresh")
    sheet._plot_loading = True

    sheet._on_plot_hover("2024-01-01 00:00; Ax=1")
    assert seen[-1] == f"2024-01-01 00:00; Ax=1; {sheet_plot._S['plot.loading_hint']}", (
        f"coordinates must precede the hint: {seen[-1]!r}"
    )

    sheet._plot_loading = False  # page arrived; the pointer never moved
    mocker.patch.object(sheet, "_pointer_over_plot", return_value=True)
    sheet._refresh_plot_hover()
    assert seen[-1] == "2024-01-01 00:00; Ax=1", "a finished load must drop the hint without mouse motion"


def test_full_plot_xlim_uses_scan_edges(csv_path):
    sheet = _FakeSheet(csv_path)
    sheet._edge_time_range = ["2024-01-01T00:00:00", "2024-01-02T00:00:00"]
    assert sheet._full_plot_xlim() == (
        _epoch("2024-01-01T00:00:00"),
        _epoch("2024-01-02T00:00:00"),
    ), f"full extent must come from scan edges: {sheet._full_plot_xlim()=}"


def test_full_plot_xlim_unions_generated_window_with_file_edges(csv_path):
    """A generated-config crop in ``edge_tr`` must not pin the extent inside the file."""
    sheet = _FakeSheet(csv_path)
    sheet._edge_time_range = ["2024-01-01T12:00:00", "2024-01-01T13:00:00"]  # generated crop window
    sheet._data_time_ranges = ["2024-01-01T00:00:00", "2024-01-02T00:00:00"]  # scan snapshot file edges
    assert sheet._full_plot_xlim() == (
        _epoch("2024-01-01T00:00:00"),
        _epoch("2024-01-02T00:00:00"),
    ), f"extent must union to the file edges, not the crop: {sheet._full_plot_xlim()=}"


def test_cfg_time_ranges_epoch_reads_live_cells(csv_path):
    """Menu jump targets the live ranges cells (just-picked), not the committed ``_cfg`` window."""
    sheet = _FakeSheet(csv_path)
    sheet._cfg = {
        "raw": {"path": str(csv_path), "time_ranges": ["2024-01-01T09:05:49", "2024-01-01T09:23:01"]}
    }
    sheet._sheet_time_ranges = lambda: ["2024-01-01 08:48:02.200000", "2024-01-01 09:04:21.600000"]  # type: ignore[method-assign]
    got = sheet._cfg_time_ranges_epoch()
    assert got == pytest.approx((_epoch("2024-01-01T08:48:02"), _epoch("2024-01-01T09:04:21"))), (
        f"live cells must win over the committed cfg window: {got=}"
    )


def test_late_seeded_edges_widen_the_plot_extent(csv_path):
    """Edges landing after the first page (lazy fill) must still widen home/limits."""
    from tcm_gui.plot import SheetTimePlot, Trace

    sheet = _FakeSheet(csv_path)
    page_lo, page_hi = _epoch("2024-01-01T12:00:00"), _epoch("2024-01-01T13:00:00")
    plot = object.__new__(SheetTimePlot)
    plot.xlim = plot.ylim = None
    plot._xfull = plot._yfull = (0.0, 1.0)
    plot._is_time = True
    plot._lines = []
    plot._ver = 0
    plot._home_x = None
    plot._initial_x = None
    plot._reset_y = False
    plot._back = []
    plot._fwd = []
    plot.blocked = False
    plot.on_view_changed = None
    plot._request = lambda: None
    time = np.array(["2024-01-01T12:00:00", "2024-01-01T13:00:00"], dtype="datetime64[ns]")
    plot.set_series([Trace(time, np.array([1.0, 2.0]), "Ax")])
    sheet._time_plot = plot
    sheet._apply_plot_extent()  # no edges known yet: first page stands
    assert plot._xfull == pytest.approx((page_lo, page_hi)), f"premise: page extent: {plot._xfull=}"

    sheet._data_time_ranges = ["2024-01-01T00:00:00", "2024-01-02T00:00:00"]  # lazy fill lands late
    sheet._apply_plot_extent()
    full = (_epoch("2024-01-01T00:00:00"), _epoch("2024-01-02T00:00:00"))
    assert plot._xfull == pytest.approx(full), f"late edges must widen the extent: {plot._xfull=}"
    assert plot._home_x == pytest.approx(full), f"reset target must follow the source edges: {plot._home_x=}"
    assert plot.xlim == pytest.approx(full), f"the untouched view must widen to the file edges: {plot.xlim=}"


def test_partial_preview_skips_legend_refresh(csv_path, mocker):
    """Chunk previews re-render the traces but must not refresh the legend."""
    sheet = _FakeSheet(csv_path)
    render = mocker.patch.object(sheet_plot.SheetPlotMixin, "_render_traces")
    sheet._apply_partial(
        _page(t0="2024-01-01T00:00:00", t1="2024-01-01T00:00:05"),
        PlotWindow(row_offset=0, row_count=100),
    )
    assert render.call_args.kwargs["notify"] is False, f"preview must not notify: {render.call_args=}"


def test_render_traces_keeps_pan_view(csv_path):
    sheet = _FakeSheet(csv_path)
    calls: list[bool] = []

    class _Plot:
        def set_series(self, _traces, *, reset_view=True):
            calls.append(reset_view)

    sheet._time_plot = _Plot()
    sheet._plot_active = True
    sheet._plot_data = PlotData(
        path=csv_path,
        time=np.array(["2024-01-01T00:00:00"], dtype="datetime64[ns]"),
        raw={"Ax": np.array([1.0])},
        computed={"Ve": np.array([1.0])},
        row_count=1,
    )
    sheet._plot_selected = {"Ve"}
    sheet._render_traces(reset_view=False)
    assert calls == [False], f"pan must keep the user view: {calls=}"


def test_run_begin_cancels_inflight_plot_worker(csv_path, mocker):
    sheet = _FakeSheet(csv_path)
    started, release, loaded = threading.Event(), threading.Event(), threading.Event()

    def _prepare(*_args, **_kwargs):
        started.set()
        release.wait(2.0)
        return {}, None

    def _load(*_args, **_kwargs):
        loaded.set()

    mocker.patch.object(sheet_plot, "prepare_plot_coefs", _prepare)
    mocker.patch.object(sheet_plot, "load_plot_page", _load)
    sheet._request_page(PlotWindow(page_rows=100), reset_view=True)
    assert started.wait(1.0), "plot worker must start"
    assert sheet._plot_loading is True, "a request must mark the loader busy"

    sheet._begin_run_plot()
    release.set()
    time.sleep(0.25)
    assert loaded.is_set() is False, "Run begin must cancel the page before load_plot_page"
    assert sheet._plot_loading is False, "cancellation must clear the loader busy flag"


def test_a_loaded_span_is_not_tinted_while_loading(csv_path):
    """Spans are the truth: a region they cover is not grayed while another span loads."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    page = replace(_page(t0="1970-01-01T00:00:00", t1="1970-01-01T00:01:40"), decimated=True)
    sheet._plot_output_page = replace(
        page, time_bounds=("1970-01-01T00:01:40", "1970-01-01T00:11:40")
    )  # [100, 700]
    sheet._note_res_span(
        replace(
            page,
            time_bounds=("1970-01-01T00:00:00", "1970-01-01T00:03:20"),
            time=np.linspace(0.0, 200.0, 20_000),
        )
    )  # an old span claims [0, 200]
    sheet._plot_output_data = PlotData(
        path=csv_path, time=np.array([0.0, 200.0]), raw={}, computed={"Vabs": np.zeros(2)}
    )
    stale: list = []
    sheet._time_plot = SimpleNamespace(xlim=(0.0, 200.0), set_stale=stale.append)
    sheet._on_view_changed((0.0, 200.0))
    assert stale[-1] is None, f"loaded data must not be grayed: {stale=}"


def test_a_settled_page_asks_for_the_unresolved_sliver(csv_path, mocker):
    """A hole between two loaded spans is requested exactly, not left gray forever."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    view = (0.0, 200.0)
    sheet._time_plot = SimpleNamespace(xlim=view, set_stale=lambda spans: None)
    page = replace(_page(t0="1970-01-01T00:01:40", t1="1970-01-01T00:03:20"), decimated=True)  # [100, 200]
    sheet._plot_output_page = page
    sheet._note_res_span(
        replace(
            _page(t0="1970-01-01T00:00:00", t1="1970-01-01T00:01:40"), time=np.linspace(0.0, 100.0, 1_000)
        )
    )  # [0, 100] @ 0.1 s
    sheet._note_res_span(
        replace(
            _page(t0="1970-01-01T00:03:10", t1="1970-01-01T00:03:20"), time=np.linspace(190.0, 200.0, 100)
        )
    )  # [190, 200] @ 0.1 s
    sheet._plot_output_data = PlotData(
        path=csv_path,
        time=np.array(["1970-01-01T00:00:00", "1970-01-01T00:03:20"], dtype="datetime64[ns]"),
        raw={},
        computed={"Vabs": np.zeros(2)},
    )
    fine = PlotPage(
        time=np.array(["1970-01-01T00:01:40", "1970-01-01T00:03:20"], dtype="datetime64[ns]"),
        raw={},
        computed={"Vabs": np.ones(2)},
        time_bounds=("1970-01-01T00:01:40", "1970-01-01T00:03:20"),
        decimated=True,
        has_prev=True,
        has_next=True,
    )
    sheet._plot_output_token = 4
    sheet._plot_output_loading = True
    sheet._plot_output_queue.put((4, PlotWindow(), fine, False))
    mocker.patch.object(sheet, "_render_traces")
    mocker.patch.object(sheet, "_output_window", return_value=PlotWindow())
    request = mocker.patch.object(sheet, "_request_output_page")
    sheet._poll_output_page()
    assert request.call_args_list[-1].kwargs.get("span") == (100.0, 190.0), f"{request.call_args_list=}"
    assert sheet._plot_stale_parts == ((100.0, 190.0),), (
        f"only the hole is tinted: {sheet._plot_stale_parts=}"
    )
    assert sheet._plot_verified_at is not None, "the top-up guard must be armed"


def test_a_probe_that_finds_no_data_stops_asking(csv_path):
    """A hole no page ever fills must not stay tinted (nor be re-requested) forever."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_output_probe = (100.0, 190.0)
    elsewhere = PlotData(path=csv_path, time=np.array([200.0, 210.0]), raw={}, computed={})
    sheet._resolve_output_probe(elsewhere)
    assert sheet._plot_output_probe is None
    assert sheet._plot_res_spans == [(100.0, 190.0, 0.0)], f"{sheet._plot_res_spans=}"
    needed = 1.0  # a view needing seconds per sample
    assert unresolved_parts(sheet._plot_res_spans, (100.0, 190.0), needed=needed) == (), (
        f"the probe span must be recorded at its best possible resolution: {sheet._plot_res_spans=}"
    )


def test_a_probe_page_is_applied_even_when_the_view_needs_more(csv_path, mocker):
    """The exact-hole page must not be discarded by the settled-short check."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    sheet._time_plot = SimpleNamespace(xlim=(0.0, 200.0), set_stale=lambda spans: None)
    sheet._plot_output_page = _page(t0="1970-01-01T00:00:00", t1="1970-01-01T00:01:40")  # [0, 100]
    sheet._plot_output_data = PlotData(
        path=csv_path,
        time=np.array(["1970-01-01T00:00:00", "1970-01-01T00:01:40"], dtype="datetime64[ns]"),
        raw={},
        computed={"Vabs": np.zeros(2)},
    )
    probe = PlotPage(
        time=np.array(["1970-01-01T00:01:40", "1970-01-01T00:02:00"], dtype="datetime64[ns]"),  # [100, 120]
        raw={},
        computed={"Vabs": np.ones(2)},
        time_bounds=("1970-01-01T00:01:40", "1970-01-01T00:02:00"),
        decimated=False,
        has_prev=True,
        has_next=True,
    )
    window = PlotWindow(time_start="1970-01-01T00:01:40", time_end="1970-01-01T00:02:00")
    sheet._plot_output_token = 5
    sheet._plot_output_loading = True
    sheet._plot_output_probe = (100.0, 120.0)
    sheet._plot_output_queue.put((5, window, probe, False))
    mocker.patch.object(sheet, "_render_traces")
    sheet._poll_output_page()
    kept = set(np.datetime_as_string(sheet._plot_output_data.time, unit="s"))
    assert {"1970-01-01T00:01:40", "1970-01-01T00:02:00"} <= kept, f"the probe page was lost: {kept=}"
    assert sheet._plot_output_probe is None, "the probe must be answered"
    needed = 4 * (200.0 / max(sheet._max_points() // 4, 1))
    assert unresolved_parts(sheet._plot_res_spans, (100.0, 120.0), needed=needed) == (), (
        f"a sparse probe means the source is exhausted there: {sheet._plot_res_spans=}"
    )
    assert not any(a < 120.0 and b > 100.0 for a, b in sheet._plot_stale_parts), (
        f"the answered hole must not stay tinted: {sheet._plot_stale_parts=}"
    )


def test_reset_view_already_in_memory_requests_nothing(csv_path, mocker):
    """A view the retained data already shows at usable resolution is restored instantly."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    view = (0.0, 200.0)
    stale: list = []
    sheet._time_plot = SimpleNamespace(xlim=view, set_stale=stale.append)
    sheet._plot_output_page = replace(
        _page(t0="1970-01-01T00:00:00", t1="1970-01-01T00:01:40"), decimated=True
    )  # loaded page: [0, 100] only
    sheet._note_res_span(
        replace(
            _page(t0="1970-01-01T00:00:00", t1="1970-01-01T00:03:20"), time=np.linspace(0.0, 200.0, 2_000)
        )
    )  # the retained data covers the whole view at 0.1 s
    sheet._plot_output_data = PlotData(
        path=csv_path,
        time=np.linspace(0.0, 200.0, 2_000),  # the retained data covers the view densely: 0.1 s
        raw={},
        computed={"Vabs": np.zeros(2_000)},
    )
    sheet._plot_output_loading = True
    sheet._plot_output_cancel = threading.Event()
    request = mocker.patch.object(sheet, "_request_output_page")
    sheet._on_view_changed(view)
    request.assert_not_called()
    assert stale[-1] is None, f"nothing is missing: {stale=}"
    assert sheet._plot_output_loading is False and sheet._plot_output_cancel.is_set(), (
        "a late preview must not recede the tint chunk by chunk"
    )


def test_zoom_in_into_a_sparse_background_still_loads(csv_path, mocker):
    """A tiny page must not make a holey view look loaded: zoom-in reloads it."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    request = mocker.patch.object(sheet, "_request_output_page")
    sheet._time_plot = SimpleNamespace(xlim=(0.0, 3600.0), set_stale=lambda spans: None)
    sheet._plot_output_page = replace(
        _page(t0="1970-01-01T00:00:00", t1="1970-01-01T00:00:12"), decimated=True
    )  # a tiny page
    sheet._plot_output_data = PlotData(
        path=csv_path, time=np.linspace(0.0, 3600.0, 50), raw={}, computed={"Vabs": np.zeros(50)}
    )  # the retained background: sparse in the view
    sheet._on_view_changed((0.0, 3600.0))
    request.assert_called()  # the drawn data has holes: a finer page is needed


def test_an_empty_probe_keeps_the_drawn_data(csv_path, mocker):
    """A hole probe that finds no rows must not blank the plot."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    sheet._time_plot = SimpleNamespace(xlim=(0.0, 200.0), set_stale=lambda spans: None)
    drawn = PlotData(
        path=csv_path,
        time=np.array(["1970-01-01T00:00:00", "1970-01-01T00:03:20"], dtype="datetime64[ns]"),
        raw={},
        computed={"Vabs": np.zeros(2)},
    )
    sheet._plot_output_data = drawn
    sheet._plot_output_probe = (100.0, 190.0)
    sheet._plot_output_token = 6
    sheet._plot_output_loading = True
    empty = PlotPage(
        time=np.array([], dtype="datetime64[ns]"),
        raw={},
        computed={},
        time_bounds=("", ""),
        decimated=False,
        has_prev=False,
        has_next=False,
    )
    sheet._plot_output_queue.put((6, PlotWindow(), empty, False))
    mocker.patch.object(sheet, "_render_traces")
    mocker.patch.object(sheet, "_output_window", return_value=PlotWindow())
    request = mocker.patch.object(sheet, "_request_output_page")
    sheet._poll_output_page()
    assert sheet._plot_output_data is drawn, "the probe must not clear the drawn data"
    assert sheet._plot_output_probe is None
    assert unresolved_parts(sheet._plot_res_spans, (100.0, 190.0), needed=1.0) == ()
    assert request.call_args_list[-1].kwargs.get("span") == (0.0, 100.0), (
        f"the next hole must be asked after an exhausted probe: {request.call_args_list=}"
    )


def test_an_exhausted_span_is_not_a_hole(csv_path):
    """A gap the source cannot fill must not force a reload of a drawn view."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    sheet._plot_output_data = PlotData(
        path=csv_path, time=np.array([0.0, 100.0]), raw={}, computed={"Vabs": np.zeros(2)}
    )
    assert sheet._view_has_holes((0.0, 100.0)), "without a probe the gap reads as missing"
    sheet._plot_res_spans = [(0.0, 100.0, 0.0)]  # a probe established nothing better exists there
    assert not sheet._view_has_holes((0.0, 100.0)), "an exhausted gap reads as loaded"


def test_a_top_up_page_never_moves_a_user_zoom(csv_path, mocker):
    """After a user zoom, a late top-up page must neither clamp nor reset the view."""
    sheet = _FakeSheet(csv_path)
    clamp = mocker.patch.object(sheet, "_clamp_view_to_page")
    applied = mocker.patch.object(sheet, "_apply_page")
    sheet._plot_data = PlotData(path=csv_path, time=np.array([0.0, 100.0]), raw={}, computed={})
    sheet._time_plot = SimpleNamespace(interacting=False, xlim=(10.0, 90.0))
    sheet._plot_follow_data = False  # the user set this view
    sheet._plot_token, sheet._plot_loading = 2, True
    window = PlotWindow(time_start="1970-01-01T00:01:00", time_end="1970-01-01T00:03:00")
    page = _page(t0="1970-01-01T00:00:00", t1="1970-01-01T00:01:40")  # partially overlaps it
    sheet._plot_queue.put((2, window, False, page, None, False))
    sheet._poll_plot_load()
    clamp.assert_not_called()
    assert applied.called and applied.call_args.kwargs.get("reset_view") is False


def test_an_edge_region_is_tinted_until_loaded(csv_path):
    """A not-loaded region is gray until its data arrives - even at the view edge."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    stale: list = []
    sheet._time_plot = SimpleNamespace(xlim=(0.0, 200.0), set_stale=stale.append)
    sheet._plot_output_data = PlotData(
        path=csv_path, time=np.linspace(0.0, 200.0, 2_000), raw={}, computed={"Vabs": np.zeros(2_000)}
    )
    sheet._plot_res_spans = [(100.0, 120.0, 0.01)]  # loaded in the middle only
    sheet._tint_unresolved((0.0, 200.0))
    assert stale[-1] is not None, f"an unloaded edge region must stay gray: {stale=}"


def test_a_sub_pixel_hole_is_not_unresolved(csv_path):
    """The extent margin past the data is less than a pixel: it is not a hole to load."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_res_spans = [(0.0, 99_900.0, 0.01)]
    assert sheet._unresolved_at_view((0.0, 100_000.0)) == (), "a sub-pixel sliver must not be read"
    assert sheet._unresolved_at_view((99_000.0, 100_000.0)) != (), "zoomed in, the same gap is many px"


def test_the_tint_union_is_normalized(csv_path):
    """One fill span, not overlapping copies, when the missing span contains a recorded hole."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.OUTPUT
    stale: list = []
    sheet._time_plot = SimpleNamespace(xlim=(0.0, 200.0), set_stale=stale.append)
    sheet._plot_output_page = replace(_page(t0="1970-01-01T00:01:40", t1="1970-01-01T00:02:00"))
    sheet._plot_output_data = PlotData(
        path=csv_path, time=np.linspace(0.0, 200.0, 2_000), raw={}, computed={"Vabs": np.zeros(2_000)}
    )
    sheet._plot_res_spans = []  # nothing recorded yet: the missing side is the only evidence
    sheet._tint_unresolved((0.0, 200.0), loading=True)
    assert tuple(map(tuple, stale[-1])) == ((0.0, 200.0),), f"the fill must be one span: {stale=}"


def test_base_spans_never_answer_for_output(csv_path):
    """A base page must not make the output look loaded: it would request nothing."""
    sheet = _FakeSheet(csv_path)
    sheet._plot_source = PlotSource.RAW
    sheet._note_res_span(
        replace(
            _page(t0="1970-01-01T00:00:00", t1="1970-01-01T00:03:20"), time=np.linspace(0.0, 200.0, 2_000)
        )
    )  # the base loaded the whole view finely
    sheet._plot_source = PlotSource.OUTPUT
    assert sheet._unresolved_at_view((0.0, 200.0)) == ((0.0, 200.0),), (
        "base spans must not resolve the output"
    )
    sheet._plot_source = PlotSource.RAW
    assert sheet._unresolved_at_view((0.0, 200.0)) == (), "the base keeps its own history"
