"""Wrapping checkbox legend used as both trace legend and on/off switch."""

from __future__ import annotations

import tkinter as tk
from contextlib import suppress
from math import ceil
from tkinter import font as tkfont
from tkinter import ttk

from .. import theme as _th
from .._help import channel_help
from .._i18n import STRINGS as _S, fmt_status
from .data import CHANNEL_COLORS, PlotSource, channel_label, channel_names

# Tk sizes the indicator-to-text gap as 3 hDLUs (tkWinButton.c), an hDLU being a
# quarter of the font's average character width over this exact alphabet.
_AVG_CHARS = "abcdefghijklmnopqurstuvwzyABCDEFGHIJKLMNOPQURSTUVWZY"


def _indicator_gap(font) -> int:
    """Pixel gap Tk leaves between a check indicator and its text."""
    metrics = tkfont.Font(font=font or "TkDefaultFont")
    avg = (metrics.measure(_AVG_CHARS) + 26) // 52
    return int(0.5 + 3.0 * avg / 4.0)


class CheckBoxFlow(tk.Frame):
    """A wrapping horizontal layout for checkbuttons and labels.

    Children are placed by an idle layout pass, so no caller supplies
    coordinates and a resize reflows the items into rows automatically.
    """

    def __init__(
        self,
        master,
        *,
        help_text: str = "",
        on_help=None,
        on_help_leave=None,
        on_status=None,
        **kwargs,
    ):
        super().__init__(master, **kwargs)
        self.items: list[tk.Widget] = []
        self._after_id: str | None = None
        self._toggle_shift = False  # Shift held when the checkbox was pressed (plain click = fit Y)
        self._help_text = help_text
        self._on_help = on_help
        self._on_help_leave = on_help_leave
        self._on_status = on_status
        self._status_text: dict[tk.Widget, str] = {}  # per-item immediate status hint
        self._status_bound: set[tk.Widget] = set()  # widgets whose status enter/leave is bound
        self.bind("<Configure>", self._schedule_layout)
        self._bind_help(self)

    def _bind_help(self, widget: tk.Widget, status: str = "") -> None:
        """Arm the shared dwell text and/or an immediate status hint on *widget*."""
        if self._help_text and self._on_help is not None:
            widget.bind("<Enter>", self._help, add="+")
            if self._on_help_leave is not None:
                widget.bind("<Leave>", self._help_leave, add="+")
        self.set_status_hint(widget, status)

    def set_status_hint(self, widget: tk.Widget, status: str) -> None:
        """Set/update *widget*'s immediate status hint; enter/leave bindings are added once."""
        if not status or self._on_status is None:
            self._status_text.pop(widget, None)
            return
        self._status_text[widget] = status
        if widget not in self._status_bound:
            self._status_bound.add(widget)
            widget.bind("<Enter>", self._status_enter, add="+")
            widget.bind("<Leave>", self._status_leave, add="+")

    def _help(self, _event=None) -> None:
        """Forward the shared help text to the host (dwell arming)."""
        if self._on_help is not None:
            self._on_help(self._help_text)

    def _help_leave(self, _event=None) -> None:
        """Tell the host the pointer left the legend hierarchy."""
        if self._on_help_leave is not None:
            self._on_help_leave()

    def _status_enter(self, event) -> None:
        """Publish this item's immediate status hint."""
        if (text := self._status_text.get(event.widget)) and self._on_status is not None:
            self._on_status(text)

    def _status_leave(self, _event=None) -> None:
        """Clear the item status when the pointer moves off it."""
        if self._on_status is not None:
            self._on_status("")

    def add(
        self,
        text: str,
        variable: tk.BooleanVar | None = None,
        color: str | None = None,
        *,
        track_shift: bool = False,
        status: str = "",
        **kwargs,
    ):
        """Add a labeled checkbutton row and return its BooleanVar.

        Tk reserves the indicator plus a font-derived gap before the text.  The
        label is laid over that gap so it hugs the box, and the same distance is
        kept between the text and the row's right edge instead.
        """
        variable = variable or tk.BooleanVar(self)
        bg = kwargs.get("background", self.cget("background"))
        row = tk.Frame(self, background=bg, borderwidth=0, highlightthickness=0)
        check = tk.Checkbutton(row, variable=variable, text="", padx=0, pady=0, anchor="w", **kwargs)
        label = tk.Label(row, text=text, fg=color, background=bg, font=check.cget("font"), padx=0, pady=0)
        gap = _indicator_gap(check.cget("font"))
        inset = int(check.cget("highlightthickness")) + int(check.cget("borderwidth")) + 1
        check.update_idletasks()
        label.update_idletasks()
        box_right = check.winfo_reqwidth() - gap - 2 * inset  # drawn indicator's right edge
        label_w, label_h = label.winfo_reqwidth(), label.winfo_reqheight()
        height = max(check.winfo_reqheight(), label_h)
        row.configure(width=box_right + label_w + gap, height=height)
        check.place(x=0, y=0)
        label.place(x=box_right, y=(height - label_h) // 2)
        if (active_bg := kwargs.get("activebackground")) is not None:  # keep the hover face on the text too
            label.bind("<Enter>", lambda _event: label.configure(background=active_bg), add="+")
            label.bind("<Leave>", lambda _event: label.configure(background=bg), add="+")
        if track_shift:
            for widget in (check, label):
                widget.bind("<ButtonPress-1>", self._note_toggle_modifier, add="+")
        label.bind("<ButtonRelease-1>", lambda _event: check.invoke(), add="+")
        for widget in (check, label):
            self._bind_help(widget, status)
        self.items.append(row)
        self._schedule_layout()
        return variable

    def _note_toggle_modifier(self, event: tk.Event) -> None:
        """Remember Shift for the command that fires on release (Tk commands get no event)."""
        self._toggle_shift = bool(event.state & 0x0001)

    def add_label(self, text: str, color: str | None = None, *, status: str = "", **kwargs) -> tk.Label:
        """Add a non-interactive legend label."""
        label = tk.Label(self, text=text, fg=color, padx=0, pady=0, anchor="w", **kwargs)
        self._bind_help(label, status)
        self.items.append(label)
        self._schedule_layout()
        return label

    def add_widget(self, widget: tk.Widget, *, status: str = "") -> tk.Widget:
        """Add an arbitrary control (source selector) to the wrapping flow."""
        self._bind_help(widget, status)
        self.items.append(widget)
        self._schedule_layout()
        return widget

    def clear(self) -> None:
        """Remove every item and cancel a pending layout."""
        if self._after_id is not None:
            with suppress(tk.TclError):
                self.after_cancel(self._after_id)
            self._after_id = None
        items, self.items = self.items, []
        for widget in items:
            with suppress(tk.TclError):
                for child in (widget, *widget.winfo_children()):
                    self._status_text.pop(child, None)
                    self._status_bound.discard(child)
                widget.destroy()

    def set_visible(self, widget: tk.Widget, visible: bool) -> None:
        """Show/hide one item and reflow."""
        widget._flow_visible = visible  # type: ignore[attr-defined]
        self._schedule_layout()

    def content_width(self) -> int:
        """Natural one-row width of the currently visible items."""
        total = 0
        for widget in self.items:
            if getattr(widget, "_flow_visible", True):
                with suppress(tk.TclError):
                    total += widget.winfo_reqwidth()
        return total

    def _schedule_layout(self, _event=None) -> None:
        if self._after_id is not None:
            self.after_cancel(self._after_id)
        self._after_id = self.after_idle(self._layout)

    def _layout(self) -> None:
        self._after_id = None
        if not self.winfo_exists():
            return
        width = max(self.winfo_width(), 1)
        x = y = row_height = 0
        for widget in tuple(self.items):
            if not getattr(widget, "_flow_visible", True):
                with suppress(tk.TclError):
                    widget.place_forget()
                continue
            try:
                widget.update_idletasks()
                w, h = widget.winfo_reqwidth(), widget.winfo_reqheight()
                if x and x + w > width:
                    x = 0
                    y += row_height
                    row_height = 0
                widget.place(x=x, y=y)
            except tk.TclError:
                continue  # item destroyed by a concurrent legend rebuild
            x += w
            row_height = max(row_height, h)
        with suppress(tk.TclError):
            self.configure(height=y + row_height)


class PlotLegend(CheckBoxFlow):
    """Channel legend: source selector plus colored channel checkbuttons."""

    def __init__(self, master, **kwargs):
        channel_status = kwargs.pop("channel_status", "")
        source_status = kwargs.pop("source_status", "")
        super().__init__(master, **kwargs)
        self._pal = _th.strip_palette(self)  # same faces as the tab rail
        self.configure(background=self._pal["base"])
        self._vars: dict[str, tk.BooleanVar] = {}
        self._checks: dict[str, tk.Frame] = {}
        self._collapsed = False
        self._source_var: tk.StringVar | None = None
        self._source_box: ttk.Combobox | None = None
        self._source_labels: dict[str, object] = {}
        # Popdown callbacks: <Unmap> narrows the field and drops the bad-row
        # hint; the listbox <Motion>/<Leave> publish that hint over a bad row.
        self._popdown_cmd: str | None = self.register(self._source_popdown_closed)
        self._popdown_motion_cmd: str | None = self.register(self._on_source_popdown_motion)
        self._source_popdown_listbox: str | None = None  # Tcl path of the popdown listbox
        self._source_popdown_shown = ""  # warning status the listbox hover currently shows
        self._source: object = PlotSource.LIVE_CALC
        self._on_toggle = None
        self._on_source_change = None
        self._selected: set[str] = set()
        self._channel_status = channel_status
        self._source_status = source_status
        self._reason = ""  # output explanation paragraphs, shown as warning lines under the blank-panel hover
        self._source_reasons: list[str] = []  # per-selector-row bad-source detail, aligned with the labels
        # Structure of the last build: an identical update only re-syncs states,
        # so chunk previews never tear down and recreate the frame and selector.
        self._legend_key: tuple | None = None

    def _warn(self, reason: str) -> str:
        """Each paragraph of *reason* as its own warning fragment ("" when empty).

        The Markdown color grammar cannot span a paragraph break, so every
        detail paragraph gets its own ``{#warning}…{/}`` and the paragraphs
        stack on separate lines.
        """
        template = _S.get("plot.legend.reason_suffix", "{#warning}{reason}{/}")
        return "\n\n".join(fmt_status(template, reason=part) for part in reason.split("\n\n") if part)

    def _with_reason(self, status: str) -> str:
        """*status* with the output explanation as warning paragraphs below it."""
        return "\n\n".join(part for part in (status, self._warn(self._reason)) if part)

    def update_legend(
        self,
        data,
        selected: set[str],
        source: object,
        on_toggle,
        on_source_change,
        *,
        sources: dict[object, str] | None = None,
        reason: str = "",
        source_reasons: dict[object, str] | None = None,
    ) -> None:
        """Rebuild the legend for *data* and the selected *source*.

        ``sources`` maps each available source to its dropdown label; the output
        entry uses the persisted file name.  ``reason`` explains a blocked or
        empty output source; it is never printed inside the frame (the line
        does not fit) but rides as warning-colored paragraphs below the hover
        status of the frame's blank area only - channel and selector hovers
        keep their plain hints.  ``source_reasons`` maps each selector row to
        its own bad-source detail, shown while the open list sits over it.
        An update with the same channels, labels and reason only re-syncs the
        checkbox states and the selected entry, so repeated chunk previews keep
        the same widgets.
        """
        labels = dict(sources or {PlotSource.RAW: "raw", PlotSource.LIVE_CALC: "live calc"})
        fallback = source.value if isinstance(source, PlotSource) else str(source)
        raw = isinstance(source, PlotSource) and source.is_raw
        names = tuple(channel_names(data, raw=raw))
        key = (
            names,
            tuple(labels.items()),
            reason,
            tuple((source_reasons or {}).get(src, "") for src in labels),
        )
        if key == self._legend_key and self._source_box is not None and self._source_box.winfo_exists():
            # Same source set and channels: only the checked states change
            # (a chunk preview must not blink the frame or the selector away).
            self._on_toggle, self._on_source_change = on_toggle, on_source_change
            self._selected, self._source = set(selected), source
            for name, var in self._vars.items():
                var.set(name in self._selected)
            self._source_var.set(labels.get(source, fallback))
            self._shrink_source_width()
            self._apply_collapsed()
            return
        self._legend_key = key
        self._reason = reason
        self._source_reasons = [(source_reasons or {}).get(src, "") for src in labels]
        self._set_source_popdown_hint("")  # any popdown hint belonged to the old build
        self.clear()
        self._vars.clear()
        self._checks.clear()
        self._on_toggle = on_toggle
        self._on_source_change = on_source_change
        self._selected = set(selected)
        self._source = source
        self._source_labels = {label: src for src, label in labels.items()}
        self.set_status_hint(self, self._with_reason(self._source_status))
        pal = self._pal
        cell, hover = pal["track"], pal["hover"]
        self._source_var = tk.StringVar(self, value=labels.get(source, fallback))
        style = ttk.Style(self)
        style.configure(
            "PlotSource.TCombobox",
            fieldbackground=cell,
            background=pal["base"],
            foreground=pal["text"],
            arrowcolor=pal["dim"],
        )
        style.map(
            "PlotSource.TCombobox",
            fieldbackground=[("readonly", cell)],
            foreground=[("readonly", pal["text"])],
            selectbackground=[("readonly", pal["sel"])],
            selectforeground=[("readonly", pal["base"])],
        )
        self._source_box = ttk.Combobox(
            self,
            textvariable=self._source_var,
            values=list(self._source_labels),
            state="readonly",
            width=1,
            style="PlotSource.TCombobox",
            postcommand=self._expand_source_width,  # runs before ttk sizes the popdown
        )
        # The popdown is a plain Listbox created by ttk; theme it through the
        # option database to match the sheet's dropdown surfaces.
        for pattern, value in (
            ("*TCombobox*Listbox.background", cell),
            ("*TCombobox*Listbox.foreground", pal["text"]),
            ("*TCombobox*Listbox.selectBackground", pal["sel"]),
            ("*TCombobox*Listbox.selectForeground", pal["base"]),
        ):
            self._source_box.option_add(pattern, value)
        self._source_box.bind("<<ComboboxSelected>>", self._source_changed)
        self._shrink_source_width()  # start at the selected entry, not the longest one
        self.add_widget(self._source_box, status=self._source_status)
        self.add_label(": ", color=pal["text"], background=pal["base"])
        for name in names:
            var = self.add(
                channel_label(name, raw=raw),
                color=CHANNEL_COLORS.get(name) or pal["text"],
                background=cell,
                activebackground=hover,
                activeforeground=pal["text"],
                selectcolor=pal["base"],
                highlightthickness=0,
                bd=0,
                command=self._toggled,
                track_shift=True,
                status=self._channel_hint(name, raw=raw),
            )
            var.set(name in self._selected)
            self._vars[name] = var
            self._checks[name] = self.items[-1]
        self._apply_collapsed()

    def _channel_hint(self, name: str, *, raw: bool) -> str:
        """This channel's definition with the shared legend hint below it.

        The definition comes from ``parameters_reference`` keyed by the
        displayed label (raw and computed sources name the same key
        differently), so an undocumented channel keeps only the shared hint.
        Joined by a blank line: the status renders as Markdown, where a single
        newline is a soft break collapsed to a space - the paragraph break is
        the visible line break.
        """
        definition = channel_help(channel_label(name, raw=raw))
        return "\n\n".join(part for part in (definition, self._channel_status) if part)

    def set_collapsed(self, collapsed: bool) -> None:
        """Hide unchecked boxes while collapsed; hover expands the frame again."""
        self._collapsed = bool(collapsed)
        self._apply_collapsed()

    def _apply_collapsed(self) -> None:
        """Reflow checkboxes for the current collapse state (source stays visible)."""
        for name, widget in self._checks.items():
            self.set_visible(widget, not self._collapsed or bool(self._vars[name].get()))

    def _toggled(self) -> None:
        self._selected = {name for name, var in self._vars.items() if var.get()}
        self._apply_collapsed()  # a collapsed frame drops the box just unchecked
        fit_y, self._toggle_shift = not self._toggle_shift, False
        if self._on_toggle is None:
            return
        try:  # sheet callback accepts fit_y; simple callbacks (tests/third parties) need only the set
            self._on_toggle(set(self._selected), fit_y=fit_y)
        except TypeError:
            self._on_toggle(set(self._selected))

    def _source_char_width(self, text: str) -> int:
        """Field width in average font characters that fully shows *text*."""
        font = tkfont.Font(font=self._source_box.cget("font"))
        return max(4, ceil(font.measure(text) / max(font.measure("0"), 1)) + 1)

    def _expand_source_width(self) -> None:
        """Widen the field to the longest entry before ttk posts the popdown."""
        if self._source_box is None:
            return
        self._source_box.configure(width=max(map(self._source_char_width, self._source_labels), default=4))
        popdown = self._source_box.tk.call("ttk::combobox::PopdownWindow", self._source_box)
        if not getattr(self._source_box, "_popdown_bound", False):
            self._source_box._popdown_bound = True  # type: ignore[attr-defined]
            self._source_box.tk.call("bind", popdown, "<Unmap>", f"+{self._popdown_cmd}")
            # The popdown listbox (popdown.f.l) reports the bad row under the pointer.
            self._source_popdown_listbox = listbox = f"{popdown}.f.l"
            self._source_box.tk.call("bind", listbox, "<Motion>", f"+{self._popdown_motion_cmd} %x %y")
            self._source_box.tk.call("bind", listbox, "<Leave>", f"+{self._popdown_motion_cmd}")

    def _source_popdown_closed(self) -> None:
        """Popdown closed: drop the bad-row hint and narrow the field again."""
        self._set_source_popdown_hint("")
        self._shrink_source_width()

    def _set_source_popdown_hint(self, text: str) -> None:
        """Publish the popdown hover status *text*, only when it changed."""
        if text == self._source_popdown_shown:
            return
        self._source_popdown_shown = text
        if self._on_status is not None:
            self._on_status(text)

    def _on_source_popdown_motion(self, x: str = "", y: str = "") -> None:
        """Show the bad-row detail under the pointer in the open selector list.

        Tk calls this with the listbox-relative ``%x %y`` on ``<Motion>`` and
        with no arguments on ``<Leave>``; anything but a bad row clears it.
        """
        self._set_source_popdown_hint(self._source_popdown_reason_at(x, y))

    def _source_popdown_reason_at(self, x: str, y: str) -> str:
        """Warning text for the selector row under listbox point (*x*, *y*), else "".

        ``index @x,y`` returns the nearest row even outside the rows, so the
        row's ``bbox`` vertical span decides whether the pointer truly sits
        on it; a row without a bad-source detail publishes nothing.
        """
        if not x or not y or self._source_popdown_listbox is None or self._source_box is None:
            return ""
        try:
            xi, yi = int(x), int(y)
            index = int(self._source_box.tk.call(self._source_popdown_listbox, "index", f"@{xi},{yi}"))
            bbox = self._source_box.tk.call(self._source_popdown_listbox, "bbox", index)
            _bx, by, _bw, bh = (int(v) for v in bbox)
            detail = self._source_reasons[index] if 0 <= index < len(self._source_reasons) else ""
        except (tk.TclError, ValueError):
            return ""
        return self._warn(detail) if detail and by <= yi < by + bh else ""

    def _shrink_source_width(self) -> None:
        """Narrow the field to the selected entry after a pick or popdown close."""
        if self._source_box is not None and self._source_var is not None:
            self._source_box.configure(width=self._source_char_width(self._source_var.get()))

    def _source_changed(self, _event=None) -> None:
        self._shrink_source_width()  # a re-pick still narrows after the wide popdown
        if self._on_source_change is None or self._source_var is None:
            return
        source = self._source_labels.get(self._source_var.get())
        if source is not None and source is not self._source:
            self._source = source
            self._on_source_change(source)

    def destroy(self) -> None:
        """Release the popdown callbacks registered for this legend."""
        for cmd in (self._popdown_cmd, self._popdown_motion_cmd):
            if cmd is not None:
                with suppress(tk.TclError):
                    self.deletecommand(cmd)
        self._popdown_cmd = self._popdown_motion_cmd = None
        super().destroy()
