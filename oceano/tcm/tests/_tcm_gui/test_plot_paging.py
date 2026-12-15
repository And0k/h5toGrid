"""Windowed plotting: row/time window derivation, coalescing and retry limits."""

from __future__ import annotations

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
from tcm_gui.plot.data import PlotData, PlotSource, merge_pages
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
        self._cfg = {"input": {"path": str(path)}}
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
    assert sheet._corrective_window(early, requested, move=False) is None, (
        "a fresh gesture view must not be shifted by a late page"
    )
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


def test_poll_keeps_view_while_a_gesture_is_in_flight(csv_path, mocker):
    """A page landing mid-drag must not reset or clamp the view being framed."""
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
    applied.assert_called_once()
    assert applied.call_args.kwargs["reset_view"] is False, (
        f"a page must not reset the view under an active gesture: {applied.call_args=}"
    )
    assert applied.call_args.kwargs["consume_fit"] is True, "no corrective retry may start mid-gesture"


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
    sheet._plot_output_data = object()  # the completed page for the same range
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
    raw_nc = tmp_path / "probe.raw.nc"
    mocker.patch.object(sheet, "_base_load_path", return_value=str(raw_nc))
    options = sheet._plot_source_options()
    assert options[sheet_plot.PlotSource.LIVE_CALC].startswith(sheet_plot._S["plot.source.live_calc"]), (
        f"{options=}"
    )
    assert options[sheet_plot.PlotSource.LIVE_CALC].endswith("probe.raw.nc"), f"{options=}"


def test_plot_busy_mirrors_paging_to_stage_indicator(csv_path):
    """The caption names the running load, read from the same source as the selector."""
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
    assert events[-1] == (True, drawing(kind="TSV")), (
        f"the caption must name the remaining load, not the settled one: {events=}"
    )
    sheet._plot_output_loading = False
    sheet._sync_plot_busy()
    assert events[-1] == (False, ""), f"{events=}"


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


def test_stage_indicator_shows_and_clears_plot_loading():
    class _Stage:
        def __init__(self) -> None:
            self.value = (0, 0, "")

        def snapshot(self):
            return self.value

        def set(self, cur, total, desc=""):
            self.value = (cur, total, desc)

    class _Label:
        def __init__(self) -> None:
            self.text = ""

        def cget(self, _key):
            return self.text

        def config(self, **kw):
            self.text = kw.get("text", self.text)

    class _Bar:
        active = False

        def start_indeterminate(self):
            _Bar.active = True

        def stop_indeterminate(self):
            _Bar.active = False

    from tcm_gui.app import App

    app = App.__new__(App)
    app.rt = SimpleNamespace(progress_stage=_Stage())
    app._plot_stage_count = 0
    app._plot_stage_owned = False
    app._prog_stage_text = _Label()
    app._prog_stage = _Bar()
    App._on_plot_loading(app, True, "Рисую…")
    assert app.rt.progress_stage.value == (0, 1, "Рисую…")
    assert app._prog_stage_text.text == "Рисую…", "the drawing caption must sit right of the bar"
    assert _Bar.active is True, "an unknown-duration load must animate the bar instead of a frozen 0 %"
    App._on_plot_progress(app, 2, 4)
    assert _Bar.active is False, "a real chunk plan must replace the sweep"
    assert app.rt.progress_stage.value == (2, 4, "Рисую…"), "the chunk plan must drive the bar"
    App._on_plot_loading(app, False)
    assert app.rt.progress_stage.value == (0, 0, ""), "finished plot load must release the stage bar"
    assert app._prog_stage_text.text == "", "the drawing caption must be cleared with the bar"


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
            self.partials = []
            self.limits = []
            self.widened_at = []

        def set_partial(self, value):
            self.partials.append(value)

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
    assert merge_pages(old, far, keep=elsewhere) is far, "a genuine move still replaces"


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
    """Auto pick only a source spanning input.time_ranges (within its step)."""
    source = _tsv_source(
        tmp_path, "a.tsv", ["2024-01-01 00:00:01\t1", "2024-01-01 00:00:02\t2", "2024-01-01 00:59:59\t3"]
    )
    sheet = _FakeSheet(csv_path)
    sheet._plot_output_sources = (source,)
    sheet._plot_output_available = True
    sheet._cfg["input"]["time_ranges"] = ["2024-01-01T00:00:00", "2024-01-01T01:00:00"]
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
    sheet._cfg["input"]["time_ranges"] = ["2024-01-01T00:00:00", "2024-01-01T01:00:00"]
    sheet._ensure_plot_source()
    assert sheet._plot_source is PlotSource.LIVE_CALC, "only a fully covering source may auto-win"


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
