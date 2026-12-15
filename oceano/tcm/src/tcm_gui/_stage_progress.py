"""Two-tone stage progress bar.

The remaining (planned but not done) part uses the warning colour, the completed
part a green fill.  A plain ``tk.Frame`` pair is used instead of
``ttk.Progressbar`` because the native Windows ``vista`` progressbar elements
expose no ``troughcolor`` option at all.
"""

from __future__ import annotations

import tkinter as tk
from contextlib import suppress

from . import theme


class StageProgress(tk.Frame):
    """Bar with ``maximum``/``value`` options like a ttk Progressbar.

    Determinate by default; :meth:`start_indeterminate` sweeps a block while an
    operation of unknown duration runs (a load with no meaningful denominator).
    """

    def __init__(self, master, *, length: int = 73, height: int = 10, **kwargs):
        kwargs.setdefault("takefocus", False)
        self._height_px = theme.scaled(height)
        super().__init__(
            master,
            width=theme.scaled(length),
            height=self._height_px,
            **kwargs,
        )
        self._maximum = 1.0
        self._value = 0.0
        self._indet_job = None
        self._indet_phase = 0.0
        self._planned = tk.Frame(self, background=theme.TAG_COLORS["warning"])
        self._planned.place(x=0, y=0, relwidth=1.0, relheight=1.0)
        self._fill = tk.Frame(self._planned, background=theme.DONE_FG)
        self._fill.place(x=0, y=0, relwidth=0.0, relheight=1.0)

    def start_indeterminate(self, period_ms: int = 40) -> None:
        """Animate an unknown-duration operation: a block sweeps the trough."""
        if self._indet_job is not None:
            return
        self._indet_phase = 0.0
        self._indet_tick(period_ms)

    def _indet_tick(self, period_ms: int) -> None:
        self._indet_phase = (self._indet_phase + 0.04) % 1.0
        try:
            self._fill.place_configure(relx=-0.25 + 1.25 * self._indet_phase, relwidth=0.25)
            self._indet_job = self.after(period_ms, self._indet_tick, period_ms)
        except tk.TclError:
            self._indet_job = None  # widget is being torn down

    def stop_indeterminate(self) -> None:
        """Stop the sweep and restore the determinate fill."""
        if self._indet_job is not None:
            with suppress(tk.TclError):
                self.after_cancel(self._indet_job)
            self._indet_job = None
        with suppress(tk.TclError):
            self._fill.place_configure(relx=0.0)
        self._paint()

    def config(self, **kwargs) -> None:
        """Accept ``maximum``/``value`` plus ordinary Frame options."""
        changed = False
        if "maximum" in kwargs:
            self._maximum = max(float(kwargs.pop("maximum")), 1e-12)
            changed = True
        if "value" in kwargs:
            self._value = float(kwargs.pop("value"))
            changed = True
        if kwargs:
            super().config(**kwargs)
        if changed:
            self._paint()

    configure = config

    def fit_height(self, max_height: int) -> None:
        """Clamp the bar to *max_height* px.

        The bar is a pair of flat coloured rectangles: clipping it vertically
        loses no information, so it must never enlarge the status row.
        """
        self.configure(height=min(self._height_px, int(max_height)))

    def cget(self, key: str):
        """Read the virtual progress options like a ttk Progressbar."""
        if key == "maximum":
            return self._maximum
        if key == "value":
            return self._value
        return super().cget(key)

    def _paint(self) -> None:
        if self._indet_job is not None:  # the sweep owns the fill while it runs
            return
        fraction = min(max(self._value / self._maximum, 0.0), 1.0)
        try:
            self._fill.place_configure(relx=0.0, relwidth=fraction)
        except tk.TclError:
            pass  # widget is being torn down
