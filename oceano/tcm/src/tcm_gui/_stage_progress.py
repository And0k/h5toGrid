"""Two-tone stage progress bar.

The remaining (planned but not done) part uses the warning colour, the completed
part a green fill.  A plain ``tk.Frame`` pair is used instead of
``ttk.Progressbar`` because the native Windows ``vista`` progressbar elements
expose no ``troughcolor`` option at all.
"""

from __future__ import annotations

import tkinter as tk

from . import theme


class StageProgress(tk.Frame):
    """Determinate bar with ``maximum``/``value`` options like a ttk Progressbar."""

    def __init__(self, master, *, length: int = 73, height: int = 10, **kwargs):
        kwargs.setdefault("takefocus", False)
        super().__init__(
            master,
            width=theme.scaled(length),
            height=theme.scaled(height),
            **kwargs,
        )
        self._maximum = 1.0
        self._value = 0.0
        self._planned = tk.Frame(self, background=theme.TAG_COLORS["warning"])
        self._planned.place(x=0, y=0, relwidth=1.0, relheight=1.0)
        self._fill = tk.Frame(self._planned, background=theme.DONE_FG)
        self._fill.place(x=0, y=0, relwidth=0.0, relheight=1.0)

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

    def cget(self, key: str):
        """Read the virtual progress options like a ttk Progressbar."""
        if key == "maximum":
            return self._maximum
        if key == "value":
            return self._value
        return super().cget(key)

    def _paint(self) -> None:
        fraction = min(max(self._value / self._maximum, 0.0), 1.0)
        try:
            self._fill.place_configure(relwidth=fraction)
        except tk.TclError:
            pass  # widget is being torn down
