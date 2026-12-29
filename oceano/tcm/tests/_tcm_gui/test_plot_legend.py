"""Tk legend behavior for the sheet plot."""

from __future__ import annotations

import tkinter as tk
from types import SimpleNamespace
from tkinter import font as tkfont

import numpy as np
import pytest

from tcm_gui.plot.data import PlotData, PlotSource
from tcm_gui.plot.legend import PlotLegend, _indicator_gap


def _data() -> PlotData:
    return PlotData(
        path=None,
        time=np.array(["2026-01-01T00:00:00"], dtype="datetime64[s]"),
        raw={"Ax": np.array([1.0])},
        computed={
            "Ve": np.array([0.1]),
            "Vn": np.array([0.2]),
            "Vabs": np.array([0.3]),
            "Direction": np.array([90.0]),
            "Inclination": np.array([5.0]),
            "GsumMinus1": np.array([0.01]),
        },
        row_count=1,
    )


def test_legend_source_selector_and_channel_toggle(_session_tk_root):
    if _session_tk_root is None:
        pytest.skip("Tk display unavailable")
    legend = PlotLegend(_session_tk_root, background="#ffffff")
    selected: list[set[str]] = []
    sources: list[PlotSource] = []
    legend.update_legend(
        _data(),
        {"Ve", "Vn"},
        PlotSource.LIVE_CALC,
        selected.append,
        sources.append,
        sources={PlotSource.RAW: "raw", PlotSource.LIVE_CALC: "live calc"},
    )
    assert set(legend._vars) == {"Ve", "Vn", "Vabs", "Direction", "Inclination", "GsumMinus1"}, (
        f"computed legend mismatch: {legend._vars=}"
    )
    assert legend._source_var.get() == "live calc", "the selector must show the current source"
    legend._vars["Ve"].set(False)
    legend._toggled()
    assert selected[-1] == {"Vn"}, f"checkbox toggle mismatch: {selected=}"
    legend._source_var.set("raw")
    legend._source_changed()
    assert sources[-1] is PlotSource.RAW, f"source selector must call back: {sources=}"
    legend.clear()
    _session_tk_root.update_idletasks()  # stale idle layout must not touch destroyed children
    assert legend.items == [], f"clear must drop every legend item: {legend.items=}"


def test_legend_same_structure_keeps_widgets_on_update(_session_tk_root):
    """A repeated update (chunk preview) re-syncs states without rebuilding the frame."""
    if _session_tk_root is None:
        pytest.skip("Tk display unavailable")
    legend = PlotLegend(_session_tk_root, background="#ffffff")
    args = (_data(), {"Ve", "Vn"}, PlotSource.LIVE_CALC, lambda _s: None, lambda _s: None)
    legend.update_legend(*args)
    box, ve = legend._source_box, legend._checks["Ve"]
    legend.update_legend(_data(), {"Vabs"}, PlotSource.LIVE_CALC, lambda _s: None, lambda _s: None)
    assert legend._source_box is box and legend._checks["Ve"] is ve, "same structure must keep widgets"
    assert legend._vars["Vabs"].get() and not legend._vars["Ve"].get(), "checked states must re-sync"
    legend.update_legend(_data(), {"Vabs"}, PlotSource.RAW, lambda _s: None, lambda _s: None)
    assert set(legend._vars) == {"Ax"}, f"a source change with other channels rebuilds: {legend._vars=}"
    legend.update_legend(_data(), {"Ax"}, PlotSource.RAW_NC, lambda _s: None, lambda _s: None)
    assert set(legend._vars) == {"Ax"}, f"the raw NC entry shows raw channels: {legend._vars=}"
    legend.update_legend(_data(), {"Ve"}, PlotSource.LIVE_TXT, lambda _s: None, lambda _s: None)
    assert set(legend._vars) == {"Ve", "Vn", "Vabs", "Direction", "Inclination", "GsumMinus1"}, (
        f"the text live entry shows computed channels: {legend._vars=}"
    )


def test_legend_computed_labels_use_math_notation(_session_tk_root):
    if _session_tk_root is None:
        pytest.skip("Tk display unavailable")
    legend = PlotLegend(_session_tk_root, background="#ffffff")
    legend.update_legend(
        _data(),
        {"Ve", "Vn"},
        PlotSource.LIVE_CALC,
        lambda _selected: None,
        lambda _source: None,
    )
    labels = {
        child.cget("text")
        for row in legend.items
        if isinstance(row, tk.Frame)
        for child in row.winfo_children()
        if isinstance(child, tk.Label)
    }
    assert {"u", "v", "|V|", "Ψ°", "θ°", "|G| - 1"} <= labels, f"math labels missing: {labels=}"


def test_legend_output_entry_uses_file_name_and_reason(_session_tk_root):
    """The reason is not printed in the frame: only the blank panel hover carries it."""
    if _session_tk_root is None:
        pytest.skip("Tk display unavailable")
    statuses: list[str] = []
    legend = PlotLegend(
        _session_tk_root,
        background="#ffffff",
        source_status="SOURCE HINT",
        on_status=statuses.append,
    )
    sources: list[PlotSource] = []
    detail = "Output plot probe.proc_noAvg.nc: no processed data in this window"
    legend.update_legend(
        _data(),
        {"Ve"},
        PlotSource.OUTPUT,
        lambda _selected: None,
        sources.append,
        sources={
            PlotSource.RAW: "raw",
            PlotSource.LIVE_CALC: "live calc",
            PlotSource.OUTPUT: "probe.proc_noAvg.nc",
        },
        reason="no processed data in this window",
        source_reasons={PlotSource.OUTPUT: detail},
    )
    assert "probe.proc_noAvg.nc" in legend._source_box.cget("values")
    labels = [w.cget("text") for w in legend.items if isinstance(w, tk.Label)]
    assert "no processed data in this window" not in labels, (
        f"the reason must not sit inside the frame as a label: {labels=}"
    )
    legend._status_enter(SimpleNamespace(widget=legend))
    assert statuses[-1] == "SOURCE HINT\n\n{#warning}no processed data in this window{/}", (
        f"the blank panel hover must carry the warning on its own line: {statuses=}"
    )
    legend._status_leave()
    legend.update_legend(
        _data(),
        {"Ve"},
        PlotSource.OUTPUT,
        lambda _selected: None,
        sources.append,
        sources={
            PlotSource.RAW: "raw",
            PlotSource.LIVE_CALC: "live calc",
            PlotSource.OUTPUT: "probe.proc_noAvg.nc",
        },
        reason="first bad source\n\nsecond bad source",
        source_reasons={PlotSource.OUTPUT: detail},
    )
    legend._status_enter(SimpleNamespace(widget=legend))
    assert statuses[-1] == "SOURCE HINT\n\n{#warning}first bad source{/}\n\n{#warning}second bad source{/}", (
        f"each bad detail must start on its own line, wrapped separately: {statuses[-1]!r}"
    )
    legend._status_leave()
    legend._status_enter(SimpleNamespace(widget=legend._source_box))
    assert statuses[-1] == "SOURCE HINT", f"the closed selector stays plain: {statuses=}"
    legend._status_leave()
    check = next(w for w in legend._checks["Ve"].winfo_children() if isinstance(w, tk.Checkbutton))
    legend._status_enter(SimpleNamespace(widget=check))
    assert "{#warning}" not in statuses[-1] and "no processed data" not in statuses[-1], (
        f"the channel hover must not carry the output reason: {statuses[-1]!r}"
    )
    legend._status_leave()

    # While the selector list is open, the bad row's detail shows only over that row.
    top = tk.Toplevel(_session_tk_root)
    pop = PlotLegend(top, background="#ffffff", source_status="SOURCE HINT", on_status=statuses.append)
    pop.update_legend(
        _data(),
        {"Ve"},
        PlotSource.OUTPUT,
        lambda _selected: None,
        sources.append,
        sources={
            PlotSource.RAW: "raw",
            PlotSource.LIVE_CALC: "live calc",
            PlotSource.OUTPUT: "probe.proc_noAvg.nc",
        },
        reason="no processed data in this window",
        source_reasons={PlotSource.OUTPUT: detail},
    )
    box = pop._source_box
    pop._expand_source_width()  # arms the popdown listbox bindings, as the postcommand does
    box.event_generate("<Button-1>")  # post the list
    top.update()
    listbox = pop._source_popdown_listbox
    assert listbox and box.tk.call("bind", listbox, "<Motion>"), "the listbox motion hover must be bound"
    assert box.tk.call("bind", listbox, "<Leave>"), "the listbox leave must drop the hover hint"

    def point(index: int) -> tuple[str, str]:
        x, y, _w, h = box.tk.call(listbox, "bbox", index)
        return str(x + 1), str(y + h // 2)

    try:
        statuses.clear()
        pop._on_source_popdown_motion(*point(2))  # the bad (output) row
        assert statuses == [f"{{#warning}}{detail}{{/}}"], f"bad-row hover must show its detail: {statuses=}"
        pop._on_source_popdown_motion(*point(2))  # same row again: no re-publish
        assert statuses == [f"{{#warning}}{detail}{{/}}"], f"unchanged hover must not spam: {statuses=}"
        pop._on_source_popdown_motion(*point(0))  # a good row clears it
        assert statuses[-1] == "", f"a good row must clear the hint: {statuses=}"
        pop._on_source_popdown_motion(*point(2))
        _x, _y, _w, h = box.tk.call(listbox, "bbox", 2)
        pop._on_source_popdown_motion("1", str(h * 6))  # below the rows: nearest-row fallback, no hint
        assert statuses[-1] == "", f"below the rows must show nothing: {statuses=}"
        pop._on_source_popdown_motion(*point(2))
        pop._on_source_popdown_motion()  # <Leave> on the listbox
        assert statuses[-1] == "", f"leaving the list must clear the hint: {statuses=}"
        pop._on_source_popdown_motion(*point(2))
        pop._source_popdown_closed()  # <Unmap> after a pick
        assert statuses[-1] == "", f"closing the list must clear the hint: {statuses=}"
        assert int(box.cget("width")) == pop._source_char_width("probe.proc_noAvg.nc"), (
            "closing the list narrows the field back to the pick"
        )
    finally:
        top.destroy()


def test_legend_collapses_unchecked_boxes_until_hovered(_session_tk_root):
    if _session_tk_root is None:
        pytest.skip("Tk display unavailable")
    legend = PlotLegend(_session_tk_root, background="#ffffff")
    legend.update_legend(
        _data(),
        {"Ve"},
        PlotSource.LIVE_CALC,
        lambda _selected: None,
        lambda _source: None,
    )
    legend.set_collapsed(False)
    full_width = legend.content_width()
    legend.set_collapsed(True)
    assert legend._checks["Ve"]._flow_visible, "checked boxes stay visible while collapsed"
    assert not legend._checks["Vn"]._flow_visible, "unchecked boxes hide while collapsed"
    assert legend.content_width() < full_width, "collapsed frame must shrink to its visible text"
    legend.set_collapsed(False)
    assert all(w._flow_visible for w in legend._checks.values()), "hover must restore every box"


def test_legend_shift_click_keeps_y_scale(_session_tk_root):
    if _session_tk_root is None:
        pytest.skip("Tk display unavailable")
    legend = PlotLegend(_session_tk_root, background="#ffffff")
    calls: list[tuple[set[str], bool]] = []
    legend.update_legend(
        _data(),
        {"Ve"},
        PlotSource.LIVE_CALC,
        lambda selected, *, fit_y: calls.append((selected, fit_y)),
        lambda _source: None,
    )
    legend._vars["Vn"].set(True)
    legend._toggled()
    assert calls[-1][1] is True, f"plain checkbox click must fit Y: {calls=}"
    legend._toggle_shift = True
    legend._vars["Vn"].set(False)
    legend._toggled()
    assert calls[-1][1] is False, f"Shift-click must keep the current Y scale: {calls=}"


def test_legend_source_separator_between_selector_and_channels(_session_tk_root):
    if _session_tk_root is None:
        pytest.skip("Tk display unavailable")
    legend = PlotLegend(_session_tk_root, background="#ffffff")
    legend.update_legend(
        _data(),
        {"Ve"},
        PlotSource.LIVE_CALC,
        lambda _selected: None,
        lambda _source: None,
        sources={PlotSource.RAW: "raw", PlotSource.LIVE_CALC: "from source"},
    )
    assert legend.items[0] is legend._source_box, "the source selector must open the legend"
    sep = legend.items[1]
    assert isinstance(sep, tk.Label) and sep.cget("text") == ": ", (
        f"a ': ' separator must sit between the selector and the channels: {sep=}"
    )
    assert all(isinstance(w, tk.Frame) for w in legend.items[2:]), "channel rows follow the separator"


def test_legend_source_width_tracks_selection_and_popdown(_session_tk_root):
    if _session_tk_root is None:
        pytest.skip("Tk display unavailable")
    legend = PlotLegend(_session_tk_root, background="#ffffff")
    long_label = "result: probe.proc_noAvg.nc"
    sources = {PlotSource.RAW: "raw", PlotSource.LIVE_CALC: "from source", PlotSource.OUTPUT: long_label}
    legend.update_legend(
        _data(),
        {"Ve"},
        PlotSource.RAW,
        lambda _selected: None,
        lambda _source: None,
        sources=sources,
    )
    box = legend._source_box
    font = tkfont.Font(font=box.cget("font"))
    char_px = font.measure("0")

    def fits(label: str) -> bool:
        """The field's text area must be at least as wide as *label*."""
        return font.measure(label) <= int(box.cget("width")) * char_px

    assert int(box.cget("width")) == legend._source_char_width("raw"), "closed field shows only the pick"
    assert fits("raw"), "the selected entry must be fully visible"
    assert int(box.cget("width")) < legend._source_char_width(long_label), "longest entry needs more room"
    legend._expand_source_width()  # postcommand runs before ttk places the popdown
    assert int(box.cget("width")) == max(legend._source_char_width(s) for s in sources.values()), (
        "the open list must be as wide as its longest entry"
    )
    assert fits(long_label), "every entry must be fully visible while the list is open"
    legend._source_var.set("raw")
    legend._source_changed()
    assert int(box.cget("width")) == legend._source_char_width("raw"), "a re-pick narrows the field again"


def test_legend_checkbox_text_hugs_indicator_with_right_gap(_session_tk_root):
    if _session_tk_root is None:
        pytest.skip("Tk display unavailable")
    top = tk.Toplevel(_session_tk_root)  # the session root is withdrawn; events need a mapped window
    legend = PlotLegend(top, background="#ffffff")
    legend.update_legend(_data(), {"Ve"}, PlotSource.LIVE_CALC, lambda _s: None, lambda _s: None)
    row = legend._checks["Ve"]
    check = next(w for w in row.winfo_children() if isinstance(w, tk.Checkbutton))
    label = next(w for w in row.winfo_children() if isinstance(w, tk.Label))
    gap = _indicator_gap(check.cget("font"))
    inset = int(check.cget("highlightthickness")) + int(check.cget("borderwidth")) + 1
    box_right = check.winfo_reqwidth() - gap - 2 * inset  # indicator's drawn right edge
    assert int(label.place_info()["x"]) == box_right, "text must hug the indicator"
    right = int(row.cget("width")) - box_right - label.winfo_reqwidth()
    assert right == gap, f"the indicator gap must move to the right edge: {right=} {gap=}"
    legend.place(width=400)
    top.update()
    try:
        legend._vars["Ve"].set(False)
        label.event_generate("<ButtonRelease-1>")
        assert legend._vars["Ve"].get(), "clicking the text must toggle the checkbutton"
    finally:
        top.destroy()


def test_legend_checkbox_hover_arms_plot_help(_session_tk_root, monkeypatch):
    """Hovering a channel checkbox (or the frame) arms the shared plot help."""
    if _session_tk_root is None:
        pytest.skip("Tk display unavailable")
    monkeypatch.setattr("tcm_gui.plot.legend.channel_help", lambda label: f"DEF({label})")
    helped: list[str] = []
    left: list[bool] = []
    statuses: list[str] = []
    legend = PlotLegend(
        _session_tk_root,
        background="#ffffff",
        help_text="PLOT HELP",
        channel_status="CHANNEL HINT",
        source_status="SOURCE HINT",
        on_help=helped.append,
        on_help_leave=lambda: left.append(True),
        on_status=statuses.append,
    )
    legend.update_legend(_data(), {"Ve"}, PlotSource.LIVE_CALC, lambda _selected: None, lambda _s: None)

    check = next(w for w in legend._checks["Ve"].winfo_children() if isinstance(w, tk.Checkbutton))
    assert check.bind("<Enter>"), "checkbox must be wired to the shared help"
    legend._help()
    legend._help_leave()
    legend._status_enter(SimpleNamespace(widget=check))
    legend._status_leave()
    legend._status_enter(SimpleNamespace(widget=legend._source_box))

    assert helped == ["PLOT HELP"], f"checkbox hover must arm the plot help - {helped=}"
    assert left, "leaving the checkbox must cancel the dwell"
    assert statuses == ["DEF(u)\n\nCHANNEL HINT", "", "SOURCE HINT"], (
        f"each legend control must publish its own status hint; the channel shows "
        f"its definition with the shared hint below it - {statuses=}"
    )
