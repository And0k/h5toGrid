"""Unit tests for the non-Tk plot gesture/state paths and ConfigSheet MRO wiring."""

from __future__ import annotations

import logging
from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest

from tcm_gui._i18n import STRINGS as _S
from tcm_gui.plot import SheetTimePlot, Trace
from tcm_gui.plot import core as plot_core
from tcm_gui.plot.core import _MIN_X_SPAN_S, _Drag
from tcm_gui.plot.model import prepare
from tcm_gui.sheet import ConfigSheet
from tcm_gui.sheet.metadata_node import MetadataNodeMixin
from tcm_gui.sheet.plot import SheetPlotMixin


def _bare_plot(**attrs) -> SheetTimePlot:
    """``SheetTimePlot`` without Tk construction, wired for pure state tests."""
    plot = object.__new__(SheetTimePlot)
    for name, value in attrs.items():
        setattr(plot, name, value)
    return plot


def test_fill_columns_follow_the_data_not_the_extent():
    """Only columns without a sample are filled: holes inside the extent included."""
    covered = np.zeros(10, dtype=bool)
    covered[3] = covered[7] = True
    assert plot_core._unfilled_columns(covered, 2, 9).tolist() == [2, 4, 5, 6, 8], (
        "sampled columns stay clear, the holes between them are filled"
    )
    assert plot_core._unfilled_columns(np.zeros(10, dtype=bool), 0, 4).tolist() == [0, 1, 2, 3], (
        "no traces: all filled"
    )


def test_the_fill_is_independent_of_y():
    """A sample outside the Y view still covers its column: coverage is X only."""
    line = SimpleNamespace(xf=np.array([1.0, 3.0]))
    covered = plot_core._x_coverage([line], x0=0.0, sx=1.0, w=5)
    assert covered.tolist() == [False, True, True, True, False], (
        "the samples and the segment between them cover the columns, whatever Y"
    )


def test_config_sheet_resolves_plot_edge_window():
    assert ConfigSheet._plot_edge_window is SheetPlotMixin._plot_edge_window, (
        "another mixin must not shadow the plot paging edge handler: "
        f"{ConfigSheet._plot_edge_window.__qualname__=}"
    )


def test_axis_pan_moves_view_and_notifies_page_owner():
    events: list[tuple[float, float]] = []
    plot = _bare_plot(
        xlim=(1000.0, 2000.0),
        ylim=(-1.0, 1.0),
        _xfull=(0.0, 3000.0),
        _yfull=(-2.0, 2.0),
        _is_time=True,
        _geom=(0, 0, 100, 100),
        _drag=_Drag("pan", (50, 50), ((1000.0, 2000.0), (-1.0, 1.0)), axes="x"),
        blocked=False,
        on_view_changed=events.append,
        _request=lambda: None,
        _set_cursor=lambda _name: None,
    )
    plot._motion(SimpleNamespace(x=60, y=50, state=0))
    assert plot.xlim != (1000.0, 2000.0), f"horizontal pan must move X: {plot.xlim=}"
    assert events and events[-1] == plot.xlim, f"pan must request a matching page: {events=}"


def test_a_lost_release_is_cleared_by_the_next_plain_motion():
    """A drag whose release went elsewhere must not keep the plot 'interacting' forever.

    While it does, the sheet holds every settled page back and the busy indicator
    never clears.
    """
    plot = _bare_plot(
        xlim=(0.0, 10.0),
        ylim=(-1.0, 1.0),
        _geom=(0, 0, 100, 100),
        _drag=_Drag("pan", (50, 50), ((0.0, 10.0), (-1.0, 1.0)), axes="x"),
        blocked=False,
        _rubber_id=None,
        _cursor="",
        _lines=(),
        _vpx=(),
        on_hover=None,
        hover_var=SimpleNamespace(set=lambda _text: None),
        _set_cursor=lambda _name: None,
    )
    assert plot.interacting is True
    plot._hover(SimpleNamespace(x=50, y=50, state=0))  # a plain Motion: no button is held
    assert plot.interacting is False, "the lost release must be recovered from the plain motion"


class _Canvas:
    """Minimal canvas recorder for rubber-band geometry."""

    def __init__(self):
        self.box = None
        self.cursor = ""

    def create_rectangle(self, *args, **_kwargs):
        self.box = args
        return 1

    def coords(self, *args):
        self.box = args

    def configure(self, **kwargs):
        self.cursor = kwargs.get("cursor", self.cursor)

    def delete(self, *_args):
        self.box = None


def test_pan_impossible_at_x_edge_starts_an_x_zoom_box():
    """A drag that starts where X cannot pan is a zoom from its first motion: the box is drawn."""
    cv = _Canvas()
    plot = _bare_plot(
        xlim=(2000.0, 3000.0),
        ylim=(0.0, 10.0),
        _xfull=(0.0, 3000.0),
        _yfull=(0.0, 10.0),
        _is_time=False,
        _geom=(0, 0, 100, 100),
        _drag=_Drag("pan", (50, 50), ((2000.0, 3000.0), (0.0, 10.0))),
        _rubber_id=None,
        _colors=SimpleNamespace(rubber="#000000"),
        cv=cv,
        blocked=False,
        on_view_changed=None,
        _request=lambda: None,
        _set_cursor=lambda _name: None,
    )
    plot._motion(SimpleNamespace(x=40, y=50, state=0))
    assert (plot._drag.kind, plot._drag.axes) == ("zoom", "x"), f"{plot._drag.kind=} {plot._drag.axes=}"
    # X-only ⇒ the box spans the full axes height (2 px border), not the pointer span.
    assert cv.box[-4:] == (50, 1, 40, 98), f"X-only box must be full height: {cv.box=}"


def test_middle_button_pan_never_becomes_a_zoom_box():
    """MMB is pan only: at the X edge it clamps instead of starting an automatic zoom."""
    cv = _Canvas()
    plot = _bare_plot(
        xlim=(2000.0, 3000.0),
        ylim=(0.0, 10.0),
        _xfull=(0.0, 3000.0),
        _yfull=(0.0, 10.0),
        _is_time=False,
        _geom=(0, 0, 100, 100),
        _drag=_Drag("pan", (50, 50), ((2000.0, 3000.0), (0.0, 10.0)), button=2),
        _rubber_id=None,
        _colors=SimpleNamespace(rubber="#000000"),
        cv=cv,
        blocked=False,
        on_view_changed=None,
        _request=lambda: None,
        _set_cursor=lambda _name: None,
    )
    plot._motion(SimpleNamespace(x=40, y=50, state=0))
    assert plot._drag.kind == "pan", f"MMB must stay a pan: {plot._drag.kind=}"
    assert plot.xlim == (2000.0, 3000.0), f"the MMB pan must stop at the boundary: {plot.xlim=}"
    assert cv.box is None, f"MMB must never draw a zoom box: {cv.box=}"


def test_pan_reaching_the_x_edge_mid_drag_stays_pan():
    """Once the pan has moved, the edge clamps it: no late switch to a zoom box."""
    cv = _Canvas()
    plot = _bare_plot(
        xlim=(1000.0, 2000.0),
        ylim=(0.0, 10.0),
        _xfull=(0.0, 3000.0),
        _yfull=(0.0, 10.0),
        _is_time=False,
        _geom=(0, 0, 100, 100),
        _drag=_Drag("pan", (50, 50), ((1000.0, 2000.0), (0.0, 10.0))),
        _rubber_id=None,
        _colors=SimpleNamespace(rubber="#000000"),
        cv=cv,
        blocked=False,
        on_view_changed=None,
        _request=lambda: None,
        _set_cursor=lambda _name: None,
    )
    plot._motion(SimpleNamespace(x=60, y=50, state=0))  # pans left: allowed
    assert plot._drag.kind == "pan" and plot._drag.panned, f"{plot._drag.kind=} {plot._drag.panned=}"
    plot._motion(SimpleNamespace(x=150, y=50, state=0))  # now past the left edge
    assert plot._drag.kind == "pan", f"a moved pan must not switch: {plot._drag.kind=}"
    assert plot.xlim == (0.0, 1000.0), f"the pan must stop at the boundary: {plot.xlim=}"
    assert cv.box is None, f"no zoom box may appear: {cv.box=}"


def test_shift_press_starts_the_box_on_the_first_motion():
    """A Shift press makes the drag a zoom, and the very first motion draws the rectangle."""
    cv = _Canvas()
    plot = _bare_plot(
        xlim=(0.0, 10.0),
        ylim=(0.0, 10.0),
        _xfull=(0.0, 10.0),
        _yfull=(0.0, 10.0),
        _is_time=False,
        _geom=(0, 0, 300, 300),
        _lines=[],
        blocked=False,
        _mods=0,
        _pointer=None,
        _reset_y=False,
        _focus=lambda: None,
        _rubber_id=None,
        _colors=SimpleNamespace(rubber="#000000"),
        cv=cv,
        _set_cursor=lambda _name: None,
        _request=lambda: None,
    )
    plot._press_left(SimpleNamespace(x=50, y=50, state=0x0001))
    assert plot._drag.kind == "zoom", f"Shift at press must start a box: {plot._drag.kind=}"
    assert cv.box is None, f"no rectangle before any motion: {cv.box=}"
    plot._motion(SimpleNamespace(x=150, y=120, state=0x0001))
    assert cv.box is not None, "the first motion must draw the rectangle immediately"


def test_y_only_zoom_box_spans_the_full_width():
    cv = _Canvas()
    plot = _bare_plot(
        xlim=(0.0, 10.0),
        ylim=(0.0, 10.0),
        _xfull=(0.0, 10.0),
        _yfull=(0.0, 10.0),
        _is_time=False,
        _geom=(0, 0, 100, 100),
        _drag=_Drag("zoom", (50, 50), ((0.0, 10.0), (0.0, 10.0))),
        _rubber_id=None,
        _colors=SimpleNamespace(rubber="#000000"),
        cv=cv,
        blocked=False,
        _set_cursor=lambda _name: None,
    )
    plot._show_box(plot._drag, 58, 90)  # 8 px wide: a slab ⇒ Y only
    assert cv.box[-4:] == (1, 50, 98, 90), f"Y-only box must be full width: {cv.box=}"


def test_pan_inside_x_extent_stays_pan():
    plot = _bare_plot(
        xlim=(1000.0, 2000.0),
        ylim=(0.0, 10.0),
        _xfull=(0.0, 3000.0),
        _yfull=(0.0, 10.0),
        _is_time=False,
        _geom=(0, 0, 100, 100),
        _drag=_Drag("pan", (50, 50), ((1000.0, 2000.0), (0.0, 10.0)), axes="x"),
        blocked=False,
        on_view_changed=None,
        _request=lambda: None,
        _set_cursor=lambda _name: None,
    )
    plot._motion(SimpleNamespace(x=60, y=50, state=0))
    assert plot._drag.kind == "pan", f"in-extent pan must not turn into zoom: {plot._drag.kind=}"
    assert plot.xlim[0] < 1000.0, f"pan must move the view: {plot.xlim=}"


def test_zoom_box_narrows_view_and_notifies_page_owner():
    events: list[tuple[float, float]] = []
    plot = _bare_plot(
        xlim=(1000.0, 2000.0),
        ylim=(-1.0, 1.0),
        _xfull=(0.0, 3000.0),
        _yfull=(-2.0, 2.0),
        _is_time=True,
        _geom=(0, 0, 100, 100),
        _rubber_id=None,
        _back=[],
        _fwd=[],
        blocked=False,
        on_view_changed=events.append,
        _request=lambda: None,
        _set_cursor=lambda _name: None,
    )
    drag = _Drag("zoom", (10, 10), ((1000.0, 2000.0), (-1.0, 1.0)))
    plot._end_zoom(drag, SimpleNamespace(x=90, y=90, state=0))
    assert plot.xlim[1] - plot.xlim[0] < 1000.0, f"zoom box must narrow X: {plot.xlim=}"
    assert events and events[-1] == plot.xlim, f"zoom must request a matching page: {events=}"


def test_zoom_box_logs_the_controlling_decision(caplog):
    """The box decision (px sides, axes, modifiers, applied axes) is one Zoom section."""
    plot = _bare_plot(
        xlim=(1000.0, 2000.0),
        ylim=(-1.0, 1.0),
        _xfull=(0.0, 3000.0),
        _yfull=(-2.0, 2.0),
        _is_time=True,
        _geom=(0, 0, 100, 100),
        _rubber_id=None,
        _back=[],
        _fwd=[],
        blocked=False,
        on_view_changed=None,
        _request=lambda: None,
        _set_cursor=lambda _name: None,
    )
    with caplog.at_level(logging.INFO):
        plot._end_zoom(
            _Drag("zoom", (10, 10), ((1000.0, 2000.0), (-1.0, 1.0))), SimpleNamespace(x=90, y=90, state=0)
        )
    assert "box 80x80 px: zoom X+Y" in caplog.text


def test_zoom_box_applies_thin_y_side(caplog):
    """An 8 px high box must apply Y (no slab sparing on Y), alongside X."""
    plot = _bare_plot(
        xlim=(1000.0, 2000.0),
        ylim=(0.0, 10.0),
        _xfull=(0.0, 3000.0),
        _yfull=(0.0, 10.0),
        _is_time=False,
        _lines=[],
        _geom=(0, 0, 100, 100),
        _rubber_id=None,
        _back=[],
        _fwd=[],
        blocked=False,
        on_view_changed=None,
        _request=lambda: None,
        _set_cursor=lambda _name: None,
    )
    with caplog.at_level(logging.INFO):
        plot._end_zoom(
            _Drag("zoom", (10, 10), ((1000.0, 2000.0), (0.0, 10.0))), SimpleNamespace(x=90, y=18, state=0)
        )
    assert "box 80x8 px: zoom X+Y" in caplog.text
    assert plot.ylim == pytest.approx((10 * 81 / 99, 10 * 89 / 99)), f"thin box must apply Y: {plot.ylim=}"
    assert plot.xlim == pytest.approx((1000 + 1000 * 10 / 99, 1000 + 1000 * 90 / 99)), (
        f"thin box must apply X: {plot.xlim=}"
    )


@pytest.mark.parametrize("dy", [1, 2, 3, 8, 11])
def test_box_axes_applies_any_nonzero_y_height(dy):
    """No click/slab sparing on Y: every nonzero height applies Y on a plain box drag."""
    drag = _Drag("zoom", (0, 0), ((0.0, 1.0), (0.0, 1.0)))
    assert _bare_plot()._box_axes(drag, 80, dy) == (True, True), f"dy={dy}"


def test_box_axes_spares_y_only_for_x_drag_or_zero_height():
    """Ctrl/X-axis drags and zero-height boxes spare Y; the X slab rule is retained."""
    plot = _bare_plot()
    view = ((0.0, 1.0), (0.0, 1.0))
    assert plot._box_axes(_Drag("zoom", (0, 0), view, axes="x"), 80, 8) == (True, False)
    assert plot._box_axes(_Drag("zoom", (0, 0), view), 80, 0) == (True, False)
    assert plot._box_axes(_Drag("zoom", (0, 0), view), 8, 80) == (False, True)


def test_zoom_factor_logs_its_axes(caplog):
    """The wheel/menu/key zoom logs its factor, axes and anchor as a Zoom section."""
    plot = _wheel_plot()
    with caplog.at_level(logging.INFO):
        plot._zoom(0.8, "y", (2.0, 50.0), note="zoom in")
    assert "zoom in Y ×0.80 about (2, 50)" in caplog.text


def test_x_only_zoom_ignores_vertical_box_side():
    plot = _bare_plot(
        xlim=(1000.0, 2000.0),
        ylim=(0.0, 10.0),
        _xfull=(0.0, 3000.0),
        _yfull=(0.0, 10.0),
        _is_time=False,
        _lines=[],
        _geom=(0, 0, 100, 100),
        _rubber_id=None,
        _back=[],
        _fwd=[],
        blocked=False,
        on_view_changed=None,
        _request=lambda: None,
        _set_cursor=lambda _name: None,
    )
    drag = _Drag("zoom", (10, 10), ((1000.0, 2000.0), (0.0, 10.0)), axes="x")
    plot._end_zoom(drag, SimpleNamespace(x=90, y=99, state=0))
    assert plot.ylim == (0.0, 10.0), f"X-only zoom must not change Y: {plot.ylim=}"
    assert plot.xlim[1] - plot.xlim[0] < 1000.0, f"X-only zoom must narrow X: {plot.xlim=}"


def _wheel_plot(*, xlim=(0.0, 4.0), ylim=(-1000.0, 1000.0)) -> SheetTimePlot:
    """Bare plot with one line whose Y band is far narrower than the view."""
    x = np.arange(5.0)
    line = prepare(Trace(x, np.array([0.0, 100.0, 10.0, 90.0, 20.0]), "test"))
    return _bare_plot(
        xlim=xlim,
        ylim=ylim,
        _xfull=xlim,
        _yfull=ylim,
        _is_time=False,
        _geom=(0, 0, 100, 100),
        _lines=[line],
        _back=[],
        _fwd=[],
        _wheel_t=0.0,
        blocked=False,
        on_view_changed=None,
        on_action=None,
        _request=lambda: None,
    )


def _wheel(plot: SheetTimePlot, state: int = 0, *, delta: int = 120) -> None:
    plot._wheel(SimpleNamespace(x=50, y=50, state=state, delta=delta, num=0))


def test_wheel_zoom_refits_y_to_visible_samples():
    plot = _wheel_plot()
    _wheel(plot)
    y0, y1 = plot.ylim
    assert plot.xlim[1] - plot.xlim[0] < 4.0, f"wheel must narrow X: {plot.xlim=}"
    assert y0 <= 10.0 and y1 >= 100.0, f"Y must cover the samples visible after the zoom: {plot.ylim=}"
    assert y1 - y0 < 200.0, f"Y must re-fit instead of keeping the page-wide span: {plot.ylim=}"


def test_ctrl_wheel_zoom_keeps_y():
    plot = _wheel_plot()
    _wheel(plot, state=0x0004)
    assert plot.ylim == (-1000.0, 1000.0), f"X-only zoom must not touch Y: {plot.ylim=}"


def test_shift_wheel_zoom_keeps_explicit_y():
    plot = _wheel_plot()
    _wheel(plot, state=0x0001)
    assert plot.xlim == (0.0, 4.0), f"Y-only zoom must not touch X: {plot.xlim=}"
    assert plot.ylim[1] - plot.ylim[0] == pytest.approx(1600.0), (
        f"an explicit Y zoom must scale exactly, not re-fit: {plot.ylim=}"
    )


def _series_plot(**attrs) -> SheetTimePlot:
    """Bare plot ready for ``set_series`` (no Tk, no view yet)."""
    plot = _bare_plot(
        xlim=None,
        ylim=None,
        _xfull=(0.0, 1.0),
        _yfull=(0.0, 1.0),
        _is_time=False,
        _lines=[],
        _ver=0,
        _home_x=None,
        _back=[],
        _fwd=[],
        blocked=False,
        on_view_changed=None,
        _request=lambda: None,
    )
    for name, value in attrs.items():
        setattr(plot, name, value)
    return plot


def test_paged_loads_union_the_extent_and_reset_returns_home():
    """A page-sized extent must not trap zoom-out; reset restores the source view."""
    plot = _series_plot()
    plot.set_series([Trace(np.arange(11.0), np.linspace(0.0, 1.0, 11), "u")])
    home_x = plot._home_x
    assert home_x == pytest.approx((0.0, 10.0)), f"{home_x=}"
    plot.set_series([Trace(np.arange(20.0, 31.0), np.linspace(5.0, 6.0, 11), "u")], reset_view=False)
    assert plot._xfull == pytest.approx((0.0, 30.0)), f"page loads must union the X extent: {plot._xfull=}"
    assert plot._yfull[1] >= 6.0, f"page loads must union the Y extent: {plot._yfull=}"
    plot.set_limits(xlim=(20.0, 30.0))
    plot.reset_view()
    assert plot.xlim == pytest.approx(home_x), f"reset X must be the source extent: {plot.xlim=}"
    assert plot.ylim == pytest.approx(plot._yfull), (
        f"reset Y must cover all known data, not the first page: {plot.ylim=} {plot._yfull=}"
    )


def test_source_extent_replaces_a_stale_home():
    """A later authoritative extent must fix reset, not union with a corrupt first page."""
    plot = _series_plot()
    plot.set_series([Trace(np.arange(11.0), np.linspace(0.0, 1.0, 11), "u")])
    plot.set_series([Trace(np.arange(20.0, 31.0), np.linspace(5.0, 6.0, 11), "u")], reset_view=False)
    assert plot._home_x == pytest.approx((0.0, 10.0)), f"premise: home from the first page: {plot._home_x=}"
    plot.set_data_extent(xlim=(5.0, 15.0))  # authoritative source extent
    assert plot._home_x == pytest.approx((5.0, 15.0)), (
        f"source extent must replace a home derived from the first page: {plot._home_x=}"
    )
    plot.set_limits(xlim=(20.0, 30.0))
    plot.reset_view()
    assert plot.xlim == pytest.approx((5.0, 15.0)), f"reset must use the source extent: {plot.xlim=}"


def test_source_extent_widens_the_untouched_initial_view():
    """The first page is not the source: the automatic load must reach the whole extent."""
    plot = _series_plot()
    plot.set_series([Trace(np.arange(11.0), np.linspace(0.0, 1.0, 11), "u")])
    assert plot.xlim == pytest.approx((0.0, 10.0)), f"premise: the first page sets the view: {plot.xlim=}"
    plot.set_data_extent(xlim=(0.0, 100.0))
    assert plot.xlim == pytest.approx((0.0, 100.0)), (
        f"the untouched initial view must follow the source extent: {plot.xlim=}"
    )


def test_empty_first_series_never_pins_the_epoch_view():
    """Creation before any page must not strand the view on the (0, 1) fallback extent."""
    plot = _series_plot()
    plot.set_series([], reset_view=True)
    assert plot.xlim is None and plot._home_x is None, (
        f"an empty first series must leave the view unset: xlim={plot.xlim=} home={plot._home_x=}"
    )
    plot.set_series([Trace(np.linspace(100.0, 200.0, 11), np.linspace(0.0, 1.0, 11), "u")], reset_view=False)
    assert plot.xlim == pytest.approx((100.0, 200.0)), (
        f"the first real page must set the view even without a reset: {plot.xlim=}"
    )
    plot.set_data_extent(xlim=(0.0, 1000.0))
    assert plot.xlim == pytest.approx((0.0, 1000.0)), (
        f"the untouched view must widen to the source extent: {plot.xlim=}"
    )
    plot.reset_view()
    assert plot.xlim == pytest.approx((0.0, 1000.0)), f"reset must land on the source extent: {plot.xlim=}"


@pytest.mark.parametrize(
    "traces",
    [
        pytest.param([], id="no-traces"),
        pytest.param([Trace(np.empty(0), np.empty(0), "u")], id="empty-arrays"),
    ],
)
def test_empty_page_never_rehomes_the_view(traces):
    """An empty page after the extent is known must not reset home/limits to the fallback."""
    plot = _series_plot()
    plot.set_series([Trace(np.linspace(100.0, 200.0, 11), np.linspace(0.0, 1.0, 11), "u")])
    plot.set_data_extent(xlim=(0.0, 1000.0))
    plot.set_series(traces, reset_view=False)
    assert plot._home_x == pytest.approx((0.0, 1000.0)), (
        f"an empty page must not re-home the view: {plot._home_x=}"
    )
    assert plot._xfull == pytest.approx((0.0, 1000.0)), (
        f"an empty page must not shrink the extent: {plot._xfull=}"
    )
    assert plot.xlim == pytest.approx((0.0, 1000.0)), f"an empty page must not move the limits: {plot.xlim=}"
    plot.reset_view()
    assert plot.xlim == pytest.approx((0.0, 1000.0)), f"reset must stay on the source extent: {plot.xlim=}"


def test_all_nan_y_traces_still_set_x_limits():
    """A channel of NaNs bounds the time axis even though it draws nothing."""
    plot = _series_plot()
    plot.set_series([Trace(np.linspace(100.0, 200.0, 11), np.full(11, np.nan), "u")])
    assert plot.xlim == pytest.approx((100.0, 200.0)), (
        f"all-NaN Y must still set X limits/home: xlim={plot.xlim=} home={plot._home_x=}"
    )
    assert plot._home_x == pytest.approx((100.0, 200.0)), f"home must follow the X extent: {plot._home_x=}"


def test_render_without_limits_is_a_noop():
    """A plot created before its first page renders nothing instead of crashing on None limits."""
    plot = _bare_plot(xlim=None, ylim=None)
    assert plot._render() is None, "render without limits must be a silent no-op"
    assert plot._draw() == [], "draw without limits must return no stats"


def test_source_extent_never_moves_a_user_view():
    plot = _series_plot()
    plot.set_series([Trace(np.arange(11.0), np.linspace(0.0, 1.0, 11), "u")])
    plot.set_limits(xlim=(2.0, 8.0))  # a user zoom
    plot.set_data_extent(xlim=(0.0, 100.0))
    assert plot.xlim == pytest.approx((2.0, 8.0)), f"a chosen view must stay: {plot.xlim=}"


def test_reset_keeps_following_pages_for_the_full_y_extent():
    """A reset only knows loaded pages: later pages must still settle its Y."""
    plot = _series_plot()
    plot.set_series([Trace(np.arange(11.0), np.linspace(0.0, 1.0, 11), "u")])
    plot.reset_view()
    assert plot.ylim == pytest.approx(plot._yfull), f"reset starts at the known full Y: {plot.ylim=}"
    plot.set_series([Trace(np.arange(11.0), np.linspace(5.0, 6.0, 11), "u")], reset_view=False)
    assert plot.ylim == pytest.approx(plot._yfull) and plot.ylim[1] >= 6.0, (
        f"a reset must follow the full-source page for Y: {plot.ylim=} {plot._yfull=}"
    )


def test_limit_bands_are_stored_normalized():
    """set_limit_bands coerces to (label, float|None, float|None) and replaces wholesale."""
    plot = _series_plot()
    plot.set_limit_bands([("u", 0.2, 1), ("v", None, 5)])
    assert plot._bands == (("u", 0.2, 1.0), ("v", None, 5.0)), f"bands mismatch: {plot._bands!r}"
    plot.set_limit_bands([])
    assert plot._bands == (), f"bands must clear on empty input: {plot._bands!r}"


def test_wheel_after_reset_stops_following_the_full_y_extent():
    plot = _wheel_plot()
    plot._reset_y = True
    _wheel(plot)
    assert plot._reset_y is False, "a user gesture must take over from a pending reset"


def test_wheel_zoom_out_works_over_a_short_page_with_a_wide_source_extent():
    """Scan edges widen the extent, so the one-minute rule can zoom out past the page."""
    t0 = 1_765_389_000.0
    x = (t0 + np.arange(0.0, 20.0, 2.0)) * 1e9
    x = x.astype("int64").astype("datetime64[ns]")
    plot = _bare_plot(
        xlim=None,
        ylim=None,
        _xfull=(0.0, 1.0),
        _yfull=(0.0, 1.0),
        _is_time=True,
        _lines=[],
        _ver=0,
        _home_x=None,
        _back=[],
        _fwd=[],
        _wheel_t=0.0,
        _geom=(0, 0, 100, 100),
        _cursor="",
        blocked=False,
        on_view_changed=None,
        on_action=None,
        _request=lambda: None,
    )
    plot.set_series([Trace(x, np.linspace(0.0, 1.0, x.size), "u")])
    plot.set_data_extent(xlim=(t0, t0 + 1260.0))  # scan edges: the source is 21 minutes long
    plot.set_limits(xlim=(t0 + 100.0, t0 + 200.0))  # a user view inside the source
    _wheel(plot, delta=-120)  # zoom out
    span = plot.xlim[1] - plot.xlim[0]
    assert _MIN_X_SPAN_S <= span < 1260.0, (
        f"zoom-out must widen past the page but stay in the source: {span=}"
    )


def test_time_zoom_never_narrows_below_one_minute():
    plot = _bare_plot(
        xlim=(1000.0, 2000.0),
        ylim=(0.0, 1.0),
        _xfull=(0.0, 3000.0),
        _yfull=(0.0, 1.0),
        _is_time=True,
        _lines=[],
        _request=lambda: None,
        on_view_changed=None,
    )
    plot._apply_limits((1000.0, 1010.0), None)
    assert plot.xlim[1] - plot.xlim[0] >= 60.0, f"minute floor violated: {plot.xlim=}"


def test_y_zoom_keeps_leading_edge_when_outside_sample_is_farther(caplog):
    """Zoom applies the requested Y edges exactly — no snap to a far outside sample (0 vs inside 5)."""
    line = prepare(Trace(np.arange(3.0), np.array([0.0, 5.0, 9.0]), "test"))
    plot = _bare_plot(
        xlim=(0.0, 2.0),
        ylim=(0.0, 10.0),
        _xfull=(0.0, 2.0),
        _yfull=(0.0, 10.0),
        _is_time=False,
        _lines=[line],
        _request=lambda: None,
        on_view_changed=None,
    )
    with caplog.at_level(logging.INFO):
        plot._zoom(0.5, "y", (1.0, 8.0))  # requested Y (4, 9), centre moves up ⇒ the lower edge leads
    assert plot.ylim == pytest.approx((4.0, 9.0)), f"gesture edge must stand: {plot.ylim=}"
    assert "Snap Y" not in caplog.text, "no snap section: the drawn Y is the requested Y"


def test_y_zoom_applies_requested_edge_even_with_nearby_outside_sample(caplog):
    """A sample just beyond the edge (3.9) must not move the requested edge either."""
    line = prepare(Trace(np.arange(3.0), np.array([3.9, 5.0, 9.0]), "test"))
    plot = _bare_plot(
        xlim=(0.0, 2.0),
        ylim=(0.0, 10.0),
        _xfull=(0.0, 2.0),
        _yfull=(0.0, 10.0),
        _is_time=False,
        _lines=[line],
        _request=lambda: None,
        on_view_changed=None,
    )
    with caplog.at_level(logging.INFO):
        plot._zoom(0.5, "y", (1.0, 8.0))  # requested Y (4, 9); near outside sample at 3.9
    assert plot.ylim == pytest.approx((4.0, 9.0)), f"requested edges must stand exactly: {plot.ylim=}"
    assert "Snap Y" not in caplog.text, "no snap section: the drawn Y is the requested Y"


def test_repeated_y_zoom_keeps_shrinking_past_the_global_floor():
    """Repeated wheel zoom-in must not reach a snap+floor fixed point (dense local band)."""
    line = prepare(Trace(np.arange(21.0), 100.0 + np.arange(21.0), "test"))  # local range 20
    plot = _bare_plot(
        xlim=(0.0, 20.0),
        ylim=(50.0, 250.0),
        _xfull=(0.0, 20.0),
        _yfull=(0.0, 10000.0),  # old global floor: 200 — the reported fixed point sat there
        _is_time=False,
        _lines=[line],
        _request=lambda: None,
        on_view_changed=None,
    )
    spans = []
    for _ in range(15):
        plot._zoom(0.8, "y", (10.0, 160.0))
        spans.append(plot.ylim[1] - plot.ylim[0])
    assert all(b < a for a, b in pairwise(spans)), f"span must shrink every tick: {spans=}"
    assert spans[-1] < 0.02 * 10000.0, f"span must pass under the old global floor: {spans=}"


def test_y_zoom_in_ignores_lone_far_sample_past_leading_edge():
    """Report replica: dense band + lone top sample; zoom-in must scale ×0.8, not pin (log 20:37)."""
    y = np.concatenate([2_400_000.0 + 1000.0 * np.arange(44.0), [2_478_000.0]])  # ..2443000, lone top
    line = prepare(Trace(np.arange(y.size, dtype=float), y, "test"))
    plot = _bare_plot(
        xlim=(0.0, 44.0),
        ylim=(2369140.0, 2451610.0),  # post-pan view from the report; span 82470
        _xfull=(0.0, 44.0),
        _yfull=(0.0, 7810000.0),
        _is_time=False,
        _lines=[line],
        _request=lambda: None,
        on_view_changed=None,
    )
    spans = []
    for _ in range(10):
        plot._zoom(0.8, "y", (22.0, 2409090.0))  # report anchor; requested hi 2443106, lone gap 34894
        spans.append(plot.ylim[1] - plot.ylim[0])
    assert spans[0] == pytest.approx(82470.0 * 0.8), f"first tick must be exact ×0.8: {spans=}"
    assert all(b < a for a, b in pairwise(spans)), f"span must shrink every tick: {spans=}"
    assert spans[-1] < 0.3 * spans[0], f"span must keep collapsing toward the anchor: {spans=}"


def test_repeated_y_zoom_scales_exactly_below_wide_local_floor():
    """Report replica (log 21:26): local range 2367000 would floor the span at 47340; ticks stay ×0.8."""
    band = 2_400_000.0 + 1000.0 * np.arange(44.0)
    y = np.concatenate([[0.0], band, [2367000.0]])  # window range 2367000 ⇒ old local floor 47340
    line = prepare(Trace(np.arange(y.size, dtype=float), y, "test"))
    plot = _bare_plot(
        xlim=(0.0, 45.0),
        ylim=(2369140.0, 2451610.0),
        _xfull=(0.0, 45.0),
        _yfull=(0.0, 7810000.0),
        _is_time=False,
        _lines=[line],
        _request=lambda: None,
        on_view_changed=None,
    )
    spans = []
    for _ in range(15):
        plot._zoom(0.8, "y", (22.0, 2409090.0))
        spans.append(plot.ylim[1] - plot.ylim[0])
    assert spans == pytest.approx([82470.0 * 0.8**k for k in range(1, 16)]), (
        f"every tick exact ×0.8: {spans=}"
    )
    assert spans[-1] < 47340.0, f"span must pass under the old local floor: {spans=}"


def test_y_view_recentres_on_nearest_sample_when_empty():
    x = np.arange(3.0)
    line = prepare(Trace(x, np.array([10.0, 20.0, 30.0]), "test"))
    plot = _bare_plot(
        xlim=(0.0, 2.0),
        ylim=(0.0, 1.0),
        _xfull=(0.0, 2.0),
        _yfull=(0.0, 100.0),
        _is_time=False,
        _lines=[line],
        _request=lambda: None,
        on_view_changed=None,
    )
    plot._apply_limits(None, (100.0, 110.0))
    y0, y1 = plot.ylim
    assert y0 <= 30.0 <= y1, f"nearest sample must become visible: {plot.ylim=}"
    assert y1 - y0 == pytest.approx(10.0), f"Y span must be preserved: {plot.ylim=}"


def test_fit_y_expands_for_the_selected_lines():
    x = np.arange(3.0)
    line = prepare(Trace(x, np.array([10.0, 20.0, 30.0]), "test"))
    plot = _bare_plot(
        xlim=(0.0, 2.0),
        ylim=(0.0, 1.0),
        _xfull=(0.0, 2.0),
        _yfull=(0.0, 100.0),
        _is_time=False,
        _lines=[line],
        _back=[],
        _fwd=[],
        _request=lambda: None,
        on_view_changed=None,
    )
    plot.fit_y()
    y0, y1 = plot.ylim
    assert y0 <= 10.0 and y1 >= 30.0, f"fit Y must cover every selected sample: {plot.ylim=}"


def test_widen_y_to_visible_grows_but_never_shrinks():
    x = np.arange(3.0)
    line = prepare(Trace(x, np.array([10.0, 20.0, 30.0]), "test"))
    plot = _bare_plot(
        xlim=(0.0, 2.0),
        ylim=(0.0, 1.0),
        _xfull=(0.0, 2.0),
        _yfull=(0.0, 100.0),
        _is_time=False,
        _lines=[line],
        _request=lambda: None,
        on_view_changed=None,
    )
    assert plot.widen_y_to_visible() is True
    y0, y1 = plot.ylim
    assert y0 <= 10.0 and y1 >= 30.0, f"new samples must widen Y: {plot.ylim=}"
    span = y1 - y0
    plot.ylim = (y0 - 5.0, y1 + 5.0)
    assert plot.widen_y_to_visible() is False, "an already wider Y window must not shrink"
    assert plot.ylim[1] - plot.ylim[0] == pytest.approx(span + 10.0)


@pytest.mark.parametrize(
    ("py0", "py1", "edge"),
    [
        pytest.param(99, 85, "bottom", id="strip-below-data"),
        pytest.param(1, 15, "top", id="strip-above-data"),
    ],
)
def test_off_data_box_anchors_the_nearest_sample_at_the_far_edge(py0, py1, edge):
    """A box outside the data keeps its span and reaches toward the nearest sample.

    The box X window (0.1…0.9) holds only the x=1 sample, so the nearest Y is 60.
    """
    x = np.arange(3.0)
    line = prepare(Trace(x, np.array([50.0, 60.0, 70.0]), "test"))
    plot = _bare_plot(
        xlim=(0.0, 2.0),
        ylim=(0.0, 100.0),
        _xfull=(0.0, 2.0),
        _yfull=(0.0, 100.0),
        _is_time=False,
        _geom=(0, 0, 100, 100),
        _rubber_id=None,
        _back=[],
        _fwd=[],
        blocked=False,
        on_view_changed=None,
        _request=lambda: None,
        _set_cursor=lambda _name: None,
        _lines=[line],
    )
    drag = _Drag("zoom", (10, py0), ((0.0, 2.0), (0.0, 100.0)), geom=plot._geom)
    plot._end_zoom(drag, SimpleNamespace(x=90, y=py1, state=0))
    y0, y1 = plot.ylim
    assert y1 - y0 < 20.0, f"the box span must be kept, not the old view: {plot.ylim=}"
    if edge == "bottom":  # empty region below the data: window reaches up from the sample
        assert y0 == pytest.approx(60.0) and y1 > 60.0, f"{plot.ylim=}"
    else:  # empty region above the data: window reaches down from the sample
        assert y1 == pytest.approx(60.0) and y0 < 60.0, f"{plot.ylim=}"


def test_zoom_box_uses_the_press_time_view_when_a_page_lands_mid_drag():
    """A late page that moves limits/resizes axes must not skew the framed box."""
    x = np.arange(3.0)
    line = prepare(Trace(x, np.array([50.0, 60.0, 70.0]), "test"))

    def _plot():
        return _bare_plot(
            xlim=(0.0, 2.0),
            ylim=(0.0, 100.0),
            _xfull=(0.0, 2.0),
            _yfull=(0.0, 100.0),
            _is_time=False,
            _geom=(0, 0, 100, 100),
            _rubber_id=None,
            _back=[],
            _fwd=[],
            blocked=False,
            on_view_changed=None,
            _request=lambda: None,
            _set_cursor=lambda _name: None,
            _lines=[line],
        )

    box = (_Drag("zoom", (10, 20), ((0.0, 2.0), (0.0, 100.0)), geom=(0, 0, 100, 100)), (90, 80))
    clean = _plot()
    clean._end_zoom(box[0], SimpleNamespace(x=box[1][0], y=box[1][1], state=0))

    drifted = _plot()
    drifted.ylim = (-500.0, 500.0)  # page replaced the view mid-drag
    drifted._geom = (60, 0, 70, 40)  # metadata collapsed: axes shrank
    drifted._end_zoom(box[0], SimpleNamespace(x=box[1][0], y=box[1][1], state=0))

    assert drifted.ylim == pytest.approx(clean.ylim), (
        f"box must map onto the press-time view, not the reloaded one: {drifted.ylim=} {clean.ylim=}"
    )


@pytest.mark.parametrize(
    ("release", "cursor"),
    [
        pytest.param((250, 56), "crosshair", id="thin-y-applies-both"),
        pytest.param((56, 250), "sb_v_double_arrow", id="thin-x-axis-y"),
        pytest.param((250, 250), "crosshair", id="both-axes"),
    ],
)
def test_zoom_box_cursor_names_the_axis_it_will_apply(release, cursor):
    """While dragging, the cursor already shows a one-axis (or free) zoom."""
    cv = _Canvas()
    plot = _bare_plot(
        xlim=(0.0, 10.0),
        ylim=(0.0, 10.0),
        _xfull=(0.0, 10.0),
        _yfull=(0.0, 10.0),
        _is_time=False,
        _geom=(0, 0, 300, 300),
        _drag=_Drag("zoom", (50, 50), ((0.0, 10.0), (0.0, 10.0)), geom=(0, 0, 300, 300)),
        _rubber_id=None,
        _colors=SimpleNamespace(rubber="#000000"),
        cv=cv,
        blocked=False,
        on_action=None,
        on_view_changed=None,
        _request=lambda: None,
        _set_cursor=lambda _name: None,
        _cursor="",
    )
    plot._set_cursor = lambda name: cv.configure(cursor=name)
    plot._motion(SimpleNamespace(x=release[0], y=release[1], state=0x0001))
    assert cv.cursor == cursor, f"dragging to {release} must pick {cursor}: {cv.cursor=}"


def _drag_plot(**attrs) -> SheetTimePlot:
    """Bare plot with a pan drag started at (50, 50) in a 300×300 axes."""
    cv = _Canvas()
    plot = _bare_plot(
        xlim=(0.0, 10.0),
        ylim=(0.0, 10.0),
        _xfull=(-100.0, 100.0),
        _yfull=(-100.0, 100.0),
        _is_time=False,
        _lines=[],
        _geom=(0, 0, 300, 300),
        _drag=_Drag("pan", (50, 50), ((0.0, 10.0), (0.0, 10.0))),
        _rubber_id=None,
        _colors=SimpleNamespace(rubber="#000000"),
        cv=cv,
        blocked=False,
        on_action=None,
        on_view_changed=None,
        _request=lambda: None,
        _cursor="",
        _back=[],
        _fwd=[],
        _mods=0,
    )
    plot._set_cursor = lambda name: cv.configure(cursor=name)
    for name, value in attrs.items():
        setattr(plot, name, value)
    return plot


def test_shift_pressed_mid_drag_turns_pan_into_a_lasting_zoom_box():
    plot = _drag_plot(_mods=0)
    plot._motion(SimpleNamespace(x=150, y=60, state=0))
    assert plot._drag.kind == "pan", f"no Shift yet ⇒ pan: {plot._drag.kind=}"
    plot._key(SimpleNamespace(keysym="Shift_L", state=0))  # Shift pressed mid-drag
    assert plot._drag.kind == "zoom", f"live Shift must start the box: {plot._drag.kind=}"
    assert plot.cv.box is not None, "the rubber band must appear without a new press"
    assert plot.cv.cursor == "crosshair", f"{plot.cv.cursor=}"
    plot._key_release(SimpleNamespace(keysym="Shift_L", state=0))  # Shift released mid-drag
    assert plot._drag.kind == "zoom", f"releasing Shift must not cancel the framed box: {plot._drag.kind=}"
    assert plot.cv.box is not None, "the rubber band must survive the Shift release"


def test_ctrl_pressed_mid_drag_limits_zoom_to_x():
    plot = _drag_plot(_drag=_Drag("zoom", (50, 50), ((0.0, 10.0), (0.0, 10.0))))
    plot._motion(SimpleNamespace(x=250, y=250, state=0x0004))  # Ctrl pressed mid-box
    assert plot._drag.axes == "x", f"live Ctrl must confine the box to X: {plot._drag.axes=}"
    assert plot.cv.cursor == "sb_h_double_arrow", f"{plot.cv.cursor=}"


def test_shift_mid_drag_widens_an_automatic_x_box_to_both_axes():
    """A pan impossible at the X edge starts an X-only box; Shift must add Y before release."""
    plot = _drag_plot(
        xlim=(2000.0, 3000.0),
        _xfull=(0.0, 3000.0),
        _drag=_Drag("pan", (50, 50), ((2000.0, 3000.0), (0.0, 10.0))),
    )
    plot._motion(SimpleNamespace(x=40, y=50, state=0))
    assert (plot._drag.kind, plot._drag.axes) == ("zoom", "x"), f"{plot._drag.kind=} {plot._drag.axes=}"
    plot._key(SimpleNamespace(keysym="Shift_L", state=0))  # Shift pressed before the release
    assert plot._drag.axes == "xy", f"Shift must add Y to the automatic box: {plot._drag.axes=}"
    plot._key_release(SimpleNamespace(keysym="Shift_L", state=0))
    assert plot._drag.axes == "x", f"a released Shift returns to the X-only box: {plot._drag.axes=}"


def test_box_started_mid_drag_still_zooms_on_release():
    """The box must fire even though Shift was not held at press or at release."""
    plot = _drag_plot(_mods=0)
    plot._motion(SimpleNamespace(x=150, y=60, state=0))
    plot._key(SimpleNamespace(keysym="Shift_L", state=0))
    plot._motion(SimpleNamespace(x=250, y=250, state=0x0001))
    plot._release(SimpleNamespace(x=250, y=250, state=0))
    assert plot.xlim[1] - plot.xlim[0] < 10.0 and plot.ylim[1] - plot.ylim[0] < 10.0, (
        f"the mid-drag box must zoom instead of being cancelled: {(plot.xlim, plot.ylim)=}"
    )


def test_modifier_key_switches_drag_without_motion():
    """Shift pressed as a key event starts the box without any mouse motion."""
    plot = _drag_plot(_mods=0, _pointer=(150, 60))
    plot._key(SimpleNamespace(keysym="Shift_L", state=0))
    assert plot._drag.kind == "zoom", f"Shift keypress must start the box: {plot._drag.kind=}"
    assert plot.cv.box is not None and plot.cv.cursor == "crosshair", f"{plot.cv.box=} {plot.cv.cursor=}"
    plot._key_release(SimpleNamespace(keysym="Shift_L", state=0))
    assert plot._drag.kind == "zoom", f"the box outlives a Shift release: {plot._drag.kind=}"


def test_escape_cancels_drag_without_button_release():
    view = ((0.0, 10.0), (0.0, 10.0))
    plot = _drag_plot(
        _drag=_Drag("pan", (50, 50), view),
        xlim=(3.0, 7.0),  # the pan already moved the view
        ylim=(2.0, 6.0),
    )
    plot._key(SimpleNamespace(keysym="Escape", state=0))
    assert plot._drag is None, "Escape must drop the active drag"
    assert (plot.xlim, plot.ylim) == view, f"Escape must restore the start view: {(plot.xlim, plot.ylim)=}"


def test_escape_drops_the_zoom_box():
    plot = _drag_plot(_drag=_Drag("zoom", (50, 50), ((0.0, 10.0), (0.0, 10.0))), _rubber_id=1)
    plot._key(SimpleNamespace(keysym="Escape", state=0))
    assert plot._drag is None and plot.cv.box is None, f"{plot._drag=} {plot.cv.box=}"


class _Menu:
    """Minimal menu recorder (a real tk.Menu needs a display)."""

    def __init__(self):
        self.items = []

    def delete(self, *_args):
        self.items.clear()

    def add_command(self, **kw):
        self.items.append(("command", kw))

    def add_separator(self):
        self.items.append(("separator", {}))

    def add_checkbutton(self, **kw):
        self.items.append(("checkbutton", kw))

    def tk_popup(self, *_args):
        pass


@pytest.mark.parametrize(
    "available",
    [
        pytest.param(None, id="no-availability-hook"),
        pytest.param(True, id="several-configs"),
        pytest.param(False, id="one-config"),
    ],
)
def test_plot_menu_offers_one_link_checkbutton(monkeypatch, available):
    """The combine-by-time switch is a checkbutton with one label, not two menu entries.

    It is hidden while only one configuration exists (``link_available`` False):
    there is nothing to combine, and the menu is rebuilt on every right click.
    """
    monkeypatch.setattr(
        plot_core.tk,
        "BooleanVar",
        lambda master=None, value=False: SimpleNamespace(get=lambda: value),
    )
    toggled: list = []
    menu = _Menu()
    attrs = dict(
        xlim=(0.0, 10.0),
        ylim=(0.0, 10.0),
        _is_time=True,
        _geom=(0, 0, 100, 100),
        _menu=menu,
        _menu_at=None,
        _markers=[],
        cv=SimpleNamespace(focus_set=lambda: None, focus_get=lambda: None),
        blocked=False,
        on_action=None,
        on_link=toggled.append,
        link_state=lambda: True,
    )
    if available is not None:
        attrs["link_available"] = lambda: available
    plot = _bare_plot(**attrs)
    plot._right_click(SimpleNamespace(x=50, y=50, x_root=0, y_root=0))
    checks = [kw for kind, kw in menu.items if kind == "checkbutton"]
    if available is False:
        assert not checks, f"one configuration must hide the switch: {menu.items=}"
        return
    assert len(checks) == 1, f"exactly one switch entry: {menu.items=}"
    assert checks[0]["label"] == str(_S["plot.menu.link_plots"]), f"{checks[0]['label']=}"
    assert checks[0]["variable"].get() is True, "the check mark must show the current state"
    checks[0]["command"]()
    assert toggled == [True], f"the checkbutton must report its state: {toggled=}"


def test_ranges_row_resolves_current_iid_after_rebuild():
    """A captured ranges iid goes stale on sheet rebuild; the callable form must not.

    Regression: the shade/window lines read cells by the iid captured at plot
    creation — after a lazy-fill reload (fresh iids) that lookup always missed
    and the processing-window shade silently vanished.
    """
    current = ["iid_old"]

    def itemrow(iid):
        if iid != current[0]:
            raise KeyError(iid)
        return 3

    plot = _bare_plot(
        sheet=SimpleNamespace(
            itemrow=itemrow,
            get_row_data=lambda _d: ["2026-12-17 09:05:49", "2026-12-17 09:23:01"],
            total_columns=lambda: 4,
        ),
        ranges_iid=lambda: current[0],
    )
    _d, cells = plot._ranges_row()
    assert cells[:2] == ["2026-12-17 09:05:49", "2026-12-17 09:23:01"], f"cells before rebuild: {cells=}"
    current[0] = "iid_new"  # sheet rebuild mints fresh iids
    _d, cells = plot._ranges_row()
    assert cells[:2] == ["2026-12-17 09:05:49", "2026-12-17 09:23:01"], (
        f"cells must survive the rebuild via the resolver: {cells=}"
    )


def test_pick_fills_selected_non_raw_row_shade_stays_raw():
    """Selected corrections row wins the click; shade stays raw; marker+journal line in marker colour."""
    rows = {
        0: ["2026-12-17 00:00:00", "2026-12-17 23:59:58", "", ""],
        5: ["", "", "", ""],
    }

    class _Sheet:
        def set_cell_data(self, r, c, v, redraw=False):
            rows[r][c] = v

        def redraw(self):
            pass

    def ranges_row(iid=None):
        row = 5 if iid == "calib" else 0
        return row, list(rows[row])

    logged: list[tuple[str, str]] = []
    plot = _bare_plot(
        sheet=_Sheet(),
        _is_time=True,
        cell_to_x=None,
        x_to_cell=None,
        on_change=None,
        log_line=lambda text, color: logged.append((text, color)),
        _fill_state=None,
        _cells=list(rows[0]),
        _override={},
        _markers=[],
        _n_marks=0,
        _dark=False,
        _lines=[],
        _request=lambda: None,
        pick_iid=lambda: "calib",
        _ranges_row=ranges_row,
        _selection=lambda _d: ("cells", [0, 1]),
    )
    raw_before = list(rows[0])
    for iso in ("2026-12-17T08:48:28", "2026-12-17T09:04:28"):
        xo = np.datetime64(iso, "ms")
        plot._pick(float(xo.astype("datetime64[s]").astype(np.int64)), xo)
    assert rows[5][:2] == ["2026-12-17 08:48:28", "2026-12-17 09:04:28"], (
        f"clicks must fill the selected corrections row: {rows[5]=}"
    )
    assert rows[0] == raw_before, f"raw.time_ranges cells must stay untouched: {rows[0]=}"
    assert plot._values() == [plot._to_x(c) for c in raw_before], (
        "the shade values must remain the raw window after retargeted clicks"
    )
    assert [idx for _xf, idx in plot._markers] == [0, 1], (
        f"each corrections fill must retain a coloured marker like an unselected click: {plot._markers=}"
    )
    assert [color for _text, color in logged] == [
        plot_core.model.window_color(0, dark=False),
        plot_core.model.window_color(1, dark=False),
    ], f"journal lines must carry the marker colours: {logged=}"
    assert [text for text, _color in logged] == ["2026-12-17 08:48:28", "2026-12-17 09:04:28"], (
        f"journal lines must hold the clicked values: {logged=}"
    )


def test_selected_time_ranges_iid_prefers_non_raw_selection():
    """Sheet resolver: a selected corrections row wins; raw-only selection keeps the shade target."""
    from tcm_gui.sheet.tint import SheetTintMixin

    meta = {
        "raw": {"path": "raw.time_ranges"},
        "calib": {"path": "coefficients.corrections.zeroing.time_ranges"},
        "azim": {"path": "coefficients.corrections.azimuth.time_ranges"},
        "meta": {"path": "metadata.time_range"},
    }
    by_row = {2: "raw", 4: "calib", 6: "azim", 8: "meta"}
    fake = SimpleNamespace(
        _meta=meta,
        _iid_at_row=lambda r: by_row.get(r),
        sh=SimpleNamespace(
            get_selected_rows=lambda: {2, 4},
            get_selected_cells=lambda: [(6, 0)],
        ),
    )
    assert SheetTintMixin._selected_time_ranges_iid(fake) == "calib", (
        "the first selected non-raw time_ranges row (display order) must win the click target"
    )
    fake.sh = SimpleNamespace(get_selected_rows=lambda: {2}, get_selected_cells=lambda: [])
    assert SheetTintMixin._selected_time_ranges_iid(fake) is None, (
        "raw-only selection must fall back to the shade row (no retarget)"
    )
    fake.sh = SimpleNamespace(get_selected_rows=lambda: {8}, get_selected_cells=lambda: [])
    assert SheetTintMixin._selected_time_ranges_iid(fake) is None, (
        "metadata time_range (singular) is not a click-fill target"
    )


def test_plot_menu_x_limits_entries():
    """The menu names its X targets: original (full) limits and the configured time_ranges window."""
    menu = _Menu()
    plot = _bare_plot(
        xlim=(0.0, 10.0),
        ylim=(0.0, 10.0),
        _xfull=(0.0, 10.0),
        _yfull=(0.0, 10.0),
        _is_time=False,
        _geom=(0, 0, 100, 100),
        _menu=menu,
        _menu_at=None,
        _markers=[],
        _back=[],
        _fwd=[],
        _ver=0,
        cv=SimpleNamespace(focus_set=lambda: None, focus_get=lambda: None),
        blocked=False,
        on_action=None,
        on_link=None,
        link_state=None,
        on_view_changed=None,
        _request=lambda: None,
        _lines=[],
    )
    plot.time_ranges_x = lambda: (2.0, 8.0)
    plot._right_click(SimpleNamespace(x=50, y=50, x_root=0, y_root=0))
    commands = {kw["label"]: kw for kind, kw in menu.items if kind == "command"}
    original = str(_S["plot.menu.x_original_limits"])
    to_ranges = str(_S["plot.menu.x_to_time_ranges"])
    assert original in commands, f"renamed original-limits entry missing: {list(commands)}"
    assert to_ranges in commands, f"time_ranges entry missing: {list(commands)}"
    assert commands[to_ranges].get("state") == "normal", "a configured window must enable the entry"
    commands[to_ranges]["command"]()
    assert plot.xlim == pytest.approx((2.0, 8.0)), (
        f"the entry must jump X to the configured window: {plot.xlim=}"
    )
    # No configured window: the entry disables instead of jumping nowhere.
    plot.time_ranges_x = lambda: None
    menu.items.clear()
    plot._right_click(SimpleNamespace(x=50, y=50, x_root=0, y_root=0))
    commands = {kw["label"]: kw for kind, kw in menu.items if kind == "command"}
    assert commands[to_ranges].get("state") == "disabled", "no window configured: entry must disable"


@pytest.mark.parametrize("slots", [[0, 1], [1, 0]], ids=["select-left-to-right", "select-right-to-left"])
@pytest.mark.parametrize(
    "initial",
    [
        pytest.param(["2026-12-17 00:00:00", "2026-12-17 23:59:58"], id="filled-defaults"),
        pytest.param(["YYYY-MM-DD HH:MM:SS", "YYYY-MM-DD HH:MM:SS"], id="empty-placeholders"),
    ],
)
def test_selected_cells_fill_left_to_right(slots, initial):
    """Regression: successive plot clicks fill the selected cells L→R in click order.

    The selection direction (slots order) must not matter, and a ``datetime64[ms]``
    sample must land as plain seconds text (no ``.000`` unit fraction).
    """
    stored = [*initial, "", ""]

    class _Sheet:
        def set_cell_data(self, _r, c, v, redraw=False):
            stored[c] = v

        def redraw(self):
            pass

    plot = _bare_plot(
        sheet=_Sheet(),
        _is_time=True,
        cell_to_x=None,
        x_to_cell=None,
        on_change=None,
        _fill_state=None,
        _ranges_row=lambda: (0, list(stored)),
        _selection=lambda _d, s=slots: ("cells", s),
    )

    def pick(iso):
        xo = np.datetime64(iso, "ms")
        plot._pick(float(xo.astype("datetime64[s]").astype(np.int64)), xo)

    pick("2026-12-17T08:48:28")
    assert stored[0] == "2026-12-17 08:48:28", f"first click must fill the leftmost cell: {stored=}"
    pick("2026-12-17T09:04:28")
    assert stored[1] == "2026-12-17 09:04:28", (
        f"second click must fill the next cell, not overwrite: {stored=}"
    )
    assert all(".000" not in str(v) for v in stored[:2]), f"unit fraction leaked into a cell: {stored=}"
    pick("2026-12-17T10:00:28")  # wraps to the leftmost cell; direct would invert → sorted fallback
    assert stored[:2] == ["2026-12-17 08:48:28", "2026-12-17 10:00:28"], f"wrap mismatch: {stored=}"


def test_selected_cells_adjust_same_edge_or_fill_next_by_edge_distance():
    """Same-vs-next decision: near an already-set visible value ⇒ adjust that cell;
    nearer to the closest visible x-limit than to any set value ⇒ fill the next cell."""
    stored = ["2026-12-17 00:00:00", "2026-12-17 23:59:58", "", ""]

    class _Sheet:
        def set_cell_data(self, _r, c, v, redraw=False):
            stored[c] = v

        def redraw(self):
            pass

    epoch = lambda iso: float(np.datetime64(iso, "s").astype(np.int64))  # noqa: E731
    plot = _bare_plot(
        sheet=_Sheet(),
        _is_time=True,
        cell_to_x=None,
        x_to_cell=None,
        on_change=None,
        _fill_state=None,
        xlim=(epoch("2026-12-17T08:30:00"), epoch("2026-12-17T09:15:00")),
        _ranges_row=lambda: (0, list(stored)),
        _selection=lambda _d: ("cells", [1, 0]),
    )

    def pick(iso):
        xo = np.datetime64(iso, "ms")
        plot._pick(epoch(iso), xo)

    pick("2026-12-17T08:48:28")
    assert stored[0] == "2026-12-17 08:48:28", f"first click must fill the leftmost cell: {stored=}"
    pick("2026-12-17T08:50:28")  # 120 s from the set value, 20 min from the nearest limit
    assert stored[:2] == ["2026-12-17 08:50:28", "2026-12-17 23:59:58"], (
        f"near the set value must adjust the same cell: {stored=}"
    )
    pick("2026-12-17T09:04:28")  # opposite side: 11 min from the right limit < 14 min to the set value
    assert stored[:2] == ["2026-12-17 08:50:28", "2026-12-17 09:04:28"], (
        f"nearer the plot edge than any set value must fill the next cell: {stored=}"
    )


@pytest.mark.parametrize(
    ("active_col", "after_first", "after_second"),
    [
        pytest.param(
            0,
            ["2026-12-17 08:48:28", "2026-12-17 23:59:58", "", ""],
            ["2026-12-17 08:48:28", "2026-12-17 09:04:28", "", ""],
            id="active-first-cell",
        ),
        pytest.param(
            1,
            ["2026-12-17 00:00:00", "2026-12-17 08:48:28", "", ""],
            ["2026-12-17 00:00:00", "2026-12-17 08:48:28", "2026-12-17 09:04:28", ""],
            id="active-second-cell",
        ),
    ],
)
def test_row_selection_replaces_from_active_cell(active_col, after_first, after_second):
    """Regression: whole-row selection must *replace* starting at tksheet's active
    cell (the first cell, highlighted with the row) — not append/shift after the
    existing values."""
    stored = ["2026-12-17 00:00:00", "2026-12-17 23:59:58", "", ""]

    class _Sheet:
        def set_cell_data(self, _r, c, v, redraw=False):
            stored[c] = v

        def redraw(self):
            pass

        def get_currently_selected(self):
            return SimpleNamespace(column=active_col)

        def data_c(self, c):
            return c

    plot = _bare_plot(
        sheet=_Sheet(),
        _is_time=True,
        cell_to_x=None,
        x_to_cell=None,
        on_change=None,
        _fill_state=None,
        _ranges_row=lambda: (0, list(stored)),
        _selection=lambda _d: ("row", None),
    )

    def pick(iso):
        xo = np.datetime64(iso, "ms")
        plot._pick(float(xo.astype("datetime64[s]").astype(np.int64)), xo)

    pick("2026-12-17T08:48:28")
    assert stored == after_first, f"first click must replace from the active cell: {stored=}"
    pick("2026-12-17T09:04:28")
    assert stored == after_second, f"second click must replace the next cell in sequence: {stored=}"


def test_row_drag_then_opposite_click_fills_next_cell():
    """Regression (logged scenario): pick near the left plot edge, drag that boundary,
    then click near the right edge — the click must fill the *next* cell, not restart
    at the active first cell and overwrite the dragged one.  Sub-second samples keep
    their full time in the cell, trailing zeros trimmed (``.600`` → ``.6``)."""
    stored = ["2026-12-17 00:00:00", "2026-12-17 23:59:58", "", "", ""]

    class _Sheet:
        def set_cell_data(self, _r, c, v, redraw=False):
            stored[c] = v

        def redraw(self):
            pass

        def get_currently_selected(self):
            return SimpleNamespace(column=0)

        def data_c(self, c):
            return c

    def xf_of(xo):
        return float(xo.astype("datetime64[ns]").astype(np.int64) / 1e9)

    plot = _bare_plot(
        sheet=_Sheet(),
        _is_time=True,
        cell_to_x=None,
        x_to_cell=None,
        on_change=None,
        _fill_state=None,
        _override={},
        _request=lambda: None,
        xlim=(
            xf_of(np.datetime64("2026-12-17T08:30:26", "ms")),
            xf_of(np.datetime64("2026-12-17T08:45:50", "ms")),
        ),
        _ranges_row=lambda: (0, list(stored)),
        _selection=lambda _d: ("row", None),
    )

    def pick(iso):
        xo = np.datetime64(iso, "ms")
        plot._pick(xf_of(xo), xo)

    pick("2026-12-17T08:30:50.600")
    assert stored[0] == "2026-12-17 08:30:50.6", f"full time must be kept, zeros trimmed: {stored=}"
    drag_xo = np.datetime64("2026-12-17T08:30:44.200", "ms")
    plot._override = {0: (xf_of(drag_xo), drag_xo)}
    plot._drop_line(0)
    assert stored[0] == "2026-12-17 08:30:44.2", f"dragged boundary must land in its cell: {stored=}"
    pick("2026-12-17T08:45:03.400")
    assert stored == ["2026-12-17 08:30:44.2", "2026-12-17 08:45:03.4", "", "", ""], (
        f"opposite-side click after a drag must fill the next cell, not overwrite: {stored=}"
    )


def test_unselected_click_retains_marker_until_cleared():
    x = np.datetime64("2026-01-01T00:00:00", "ms") + np.arange(10).astype("timedelta64[ms]")
    plot = _bare_plot(
        _markers=[],
        _n_marks=0,
        _dark=False,
        _is_time=True,
        _lines=[prepare(Trace(x, np.arange(10), "sin"))],
        _ranges_row=lambda: (None, []),
        _selection=lambda _d: (None, None),
        _request=lambda: None,
        log_line=lambda _text, _color: None,
    )
    plot._click(0.0)
    assert len(plot._markers) == 1, f"unselected click must retain one mark: {plot._markers=}"
    plot.clear_markers()
    assert plot._markers == [], f"clear_markers must drop every retained mark: {plot._markers=}"


@pytest.mark.parametrize(
    ("reset", "kept"),
    [pytest.param(False, True, id="paged-reload"), pytest.param(True, False, id="reset-view")],
)
def test_set_series_clears_history_only_on_view_reset(reset, kept):
    """A paged reload (reset_view=False) must keep the Backspace view history."""
    view = ((50.0, 150.0), (0.0, 1.0))
    plot = _bare_plot(
        xlim=(100.0, 200.0),
        ylim=(0.0, 1.0),
        _xfull=(0.0, 300.0),
        _yfull=(0.0, 1.0),
        _is_time=False,
        _back=[view],
        _fwd=[view],
        _ver=0,
        _request=lambda: None,
    )
    plot.set_series([], reset_view=reset)
    assert bool(plot._back) is kept and bool(plot._fwd) is kept, (
        f"reset={reset}: history kept={bool(plot._back)}/{bool(plot._fwd)} - expected {kept}"
    )


@pytest.mark.parametrize(
    ("variable", "expected"),
    [
        pytest.param("plain", True, id="plain-click-fits-y"),
        pytest.param("shift", False, id="shift-click-keeps-y"),
    ],
)
def test_legend_shift_state_reaches_selection_callback(variable, expected):
    # The real Tk legend is covered in test_plot_legend; this pins the callback contract.
    calls: list[bool] = []

    def on_toggle(_selected, *, fit_y):
        calls.append(fit_y)

    from tcm_gui.plot.legend import PlotLegend

    legend = object.__new__(PlotLegend)
    legend._vars = {"Ve": SimpleNamespace(get=lambda: True)}
    legend._checks = {}
    legend._selected = set()
    legend._on_toggle = on_toggle
    legend._toggle_shift = variable == "shift"
    legend._toggled()
    assert calls == [expected], f"legend must pass fit_y={expected} for a {variable} click: {calls=}"


@pytest.mark.parametrize(("opened", "expected"), [(True, 1), (False, 0)])
def test_plot_action_collapses_only_expanded_metadata_root(opened, expected):
    calls = []
    sheet = SimpleNamespace(
        _meta={"root": {"is_metadata_root": True}},
        _is_open=lambda _iid: opened,
        sh=SimpleNamespace(item=lambda *args, **kwargs: calls.append((args, kwargs))),
    )
    MetadataNodeMixin._collapse_metadata_node(sheet)
    assert len(calls) == expected, f"collapse must be conditional on open state: {calls=}"
    if expected:
        assert calls[0] == (("root",), {"open_": False, "undo": False}), f"{calls[0]=}"


def _key_plot(**attrs) -> SheetTimePlot:
    """Bare plot wired for keyboard-navigation state tests."""
    base = dict(
        xlim=(100.0, 200.0),
        ylim=(0.0, 1.0),
        _xfull=(0.0, 1000.0),
        _yfull=(0.0, 1.0),
        _is_time=False,
        _lines=[],
        _back=[],
        _fwd=[],
        blocked=False,
        _geom=(0, 0, 100, 100),
        on_action=None,
        on_view_changed=None,
        _request=lambda: None,
    )
    return _bare_plot(**{**base, **attrs})


def test_keyboard_page_keys_step_x_and_back():
    plot = _key_plot()
    plot._key(SimpleNamespace(keysym="Next", state=0))
    assert plot.xlim == (200.0, 300.0), f"PgDn must move X one screen later: {plot.xlim=}"
    plot._key(SimpleNamespace(keysym="Prior", state=0))
    assert plot.xlim == (100.0, 200.0), f"PgUp must move X one screen earlier: {plot.xlim=}"


@pytest.mark.parametrize(
    ("keysym", "keycode", "fits"),
    [
        pytest.param("f", 0x46, True, id="latin-lower"),
        pytest.param("F", 0x46, True, id="latin-upper"),
        pytest.param("Cyrillic_a", 0x46, True, id="russian-physical-F"),
        pytest.param("Cyrillic_ef", 0x41, False, id="russian-physical-A"),
    ],
)
def test_fit_key_works_on_any_layout(keysym, keycode, fits):
    """F = fit Y must match the physical key, not the layout's keysym."""
    fitted = []
    plot = _key_plot(_ws="win32", fit_y=lambda: fitted.append(keysym))
    plot._key(SimpleNamespace(keysym=keysym, keycode=keycode, state=0))
    assert bool(fitted) is fits, f"{keysym=} {keycode=:#x} must{'' if fits else ' not'} fit Y"


def test_backspace_steps_view_history():
    plot = _key_plot(_back=[((50.0, 150.0), (0.0, 1.0))])
    plot._key(SimpleNamespace(keysym="BackSpace", state=0))
    assert plot.xlim == (50.0, 150.0), f"Backspace must restore the previous view: {plot.xlim=}"
    assert plot._fwd == [((100.0, 200.0), (0.0, 1.0))], f"restored view must go forward: {plot._fwd=}"


@pytest.mark.parametrize(("stolen", "calls"), [(False, 1), (True, 2)], ids=["kept", "stolen"])
def test_plot_focus_reasserts_once_when_stolen(stolen, calls):
    """A closing tksheet dropdown focuses MT during our first focus_set - re-assert."""
    cv = SimpleNamespace()
    made = []
    cv.focus_set = lambda: made.append(1)
    cv.focus_get = lambda: "mt" if stolen else cv
    _bare_plot(cv=cv)._focus()
    assert len(made) == calls, f"focus_set calls={len(made)} - expected {calls} (stolen={stolen})"
