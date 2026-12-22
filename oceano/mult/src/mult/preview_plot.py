"""The preview plot — the first thing a user actually sees react to an edit.

Draws the `after`/`before` pair `preview.recompute` returns: the *filtered* result over
its *unfiltered* baseline.  A row the filter rejected shows as a gap in the solid
line with the baseline still visible under it, which is the whole point of the
pair — the rejection has to be visible, not merely absent.

**Datashader rasterises; Bokeh keeps the canvas.**  These are two different
questions and the module used to answer them with one number: a
:data:`~mult.preview.POINT_BUDGET` on the *compute*, which refused the very window
the user had selected (3.8 M samples over 8 variables — the report was "it hangs")
and left a *display* resolution that had to be chosen by hand.  Now the compute
runs the selected window in full and `hd.datashade` aggregates it **to the pixels
the canvas actually has**, re-aggregating whenever the range changes — which is
the whole point of the arrangement, and Bokeh's own `decimation` cannot do it: it
is a scatter-glyph property, and a time series is a line
(measured on bokeh 3.9.2: `Line` has no `decimation`).

Three choices worth stating:

- **`ds.any()`, not a count.** A density aggregate would put "how many samples
  landed in this pixel" on the y axis, which is not the variable the user is
  reading. `any()` keeps *one sample's value* per pixel, so the axis stays the
  quantity; a flat two-stop `cmap` then paints every drawn pixel one colour.
- **The column list is derived, not declared.**  `columns()` reads the data vars the
  result actually carries, in reading order, and appends anything it does not know.
  A new kernel output is therefore plottable without editing this file.  The
  processed dataset carries **no unit attributes**, so the axis is labelled with the
  column name only.
- **One variable at a time.**  `Vabs` is metres per second and `inclination` is
  degrees; sharing an axis would invent a relationship.  A selector switches the
  variable, and the two passes share an axis because they *are* the same quantity.
- **No legend.** BokehJS resolves every `LegendItem.label` as a *column name*, so a
  translated caption never matches and the legend renders "Invalid field" — twice,
  in whatever language. The caption line under the plot names both passes instead,
  which is also the only place the mapping is stated once, in prose.

The module is compute-free: it takes a result and draws it.  It never loads, never
fits and never writes.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import pandas as pd
from utils import log_init

lf = log_init.LoggingStyleAdapter(__name__)

#: Reading order — speed first, then its components, then direction and tilt.
#: Not alphabetical: this is the order an oceanographer scans a record in.
COLUMN_ORDER: tuple[str, ...] = ("Vabs", "v", "u", "Vdir", "inclination")

#: The filtered pass is solid, the unfiltered baseline recedes behind it.
FILTERED_COLOR = "#1f77b4"
BASELINE_COLOR = "#9aa7b5"

#: Canvas geometry, and the raster resolution behind it. ``pixel_ratio`` is the
#: supersampling factor Datashader rasterises at: a 3.8 M-sample series in a 260 px
#: band is ~15 000 samples per pixel column, so antialiasing is what keeps the line
#: from looking like a bar chart of where samples happened to fall.
PLOT_HEIGHT = 260
PIXEL_RATIO = 2
#: One sample per pixel column is all a line can show; ``any()`` then decides which
#: sample that is. This is the *display* budget the compute-side one used to be.
SAMPLES_PER_PIXEL = 1
#: The canvas tools Bokeh owns: drag/zoom change the range, and that is what makes
#: Datashader re-aggregate — the same set the pane had before Datashader took over.
TOOLS = ["pan", "wheel_zoom", "box_zoom", "reset", "save"]

#: Nothing to draw yet — the pane's first state, so no empty Bokeh rectangle.
#: The idle message is `workbench.preview_placeholder` in str.yaml — one English source per
#: string, and a bound header rather than a frozen constant, so it follows the flag.


def columns(result: Any) -> tuple[str, ...]:
    """The variables *result* carries, in reading order, unknown ones appended.

    Read from ``after`` so a variable the filter emptied entirely is still offered
    — the user may want to look at exactly that.
    """
    present = set(result.after.data_vars)
    return (*(c for c in COLUMN_ORDER if c in present), *sorted(present - set(COLUMN_ORDER)))


def overlay(result: Any, name: str) -> pd.DataFrame:
    """``time`` / ``after`` / ``before`` for one variable, joined on time.

    An **outer** join is deliberate: the two passes are separate computations, and
    an inner join would drop exactly the rows the filter removed — the rejection
    would become invisible.  A variable present on only one side becomes ``NaN``
    rather than an error, so a baseline lacking the column still draws.
    """
    frame = (
        result.after[[name]]
        .rename({name: "after"})
        .to_dataframe()
        .join(result.before[[name]].rename({name: "before"}).to_dataframe(), how="outer")
    )
    return frame.reset_index()


#: Whether the Bokeh backend is loaded. ``hv.extension`` is process-global and the notebook's
#: first cell loads it with ``pn.extension``, but the pane must also work when it is built
#: headless — and ``hv.output`` raises "No plotting extension is currently loaded" without it.
_BACKEND_READY = False


def _bokeh_backend() -> None:
    """Load (once) the HoloViews Bokeh backend, which is what re-aggregates on pan/zoom."""
    global _BACKEND_READY
    import holoviews as hv

    if not _BACKEND_READY:
        hv.extension("bokeh")
        _BACKEND_READY = True
    hv.output(backend="bokeh")  # a cell re-run elsewhere can reset this


def shade(frame: pd.DataFrame, name: str, color: str, title: str) -> Any:
    """One pass as a datashaded curve: *color* wherever a sample falls, background where none does.

    ``hv.Curve(frame, kdims=[time, name])`` puts the **value** on the y axis, and
    ``aggregator=ds.any()`` keeps one sample's value per pixel rather than a count —
    the two together are what make the axis the quantity instead of the density.
    A flat two-stop ``cmap`` is how one pass gets one colour: every value maps to the
    same pair of stops, so no value range is invented by the colour scale.

    ``NaN`` is the gap, and it survives: a filtered row contributes no sample, so its
    pixel keeps the background and the baseline shows through — which is the entire
    reason this module draws the pair.
    """
    import datashader as ds
    import holoviews as hv
    import holoviews.operation.datashader as hd

    # The axis options go on the **element**, not on the shaded result: `hd.datashade` returns a
    # DynamicMap, whose options are a Layout's, and `xlabel` is not one of those
    # (measured: "Unexpected option 'xlabel' for Layout type").
    curve = hv.Curve(frame, kdims=["time", name]).opts(xlabel="", ylabel=name, tools=TOOLS)
    return hd.datashade(
        curve,
        aggregator=ds.any(),
        cmap=[color, color],
        line_width=SAMPLES_PER_PIXEL,
        pixel_ratio=PIXEL_RATIO,
    ).opts(title=title)


class PreviewPlot:
    """One variable's plot plus the message line; the app holds the instance."""

    def __init__(self, loc: Any = None) -> None:
        import panel as pn

        from mult import i18n

        self._loc = loc = loc or i18n.Loc()
        self._result: Any = None
        self.view: Any = None  # the shaded HoloViews object, once there is a result
        self.chooser = loc.widget(
            partial(pn.widgets.Select, options=list(COLUMN_ORDER[:1]), value=COLUMN_ORDER[0]),
            "workbench.variable",
        )
        self._caption = loc.md("workbench.preview_placeholder")
        self.message = str(self._caption.object)
        self.chooser.param.watch(lambda _e: self._redraw(), "value")
        # The plot is the column's third row and is **swapped in place** (`objects[i] = …`), never
        # rebuilt: the Column is a child of the workbench layout, and replacing it would remount
        # the whole page around it on every result.
        self._slot = 2
        self.pane = pn.Column(
            self._caption,
            self.chooser,
            pn.pane.HTML("", sizing_mode="stretch_width"),
            sizing_mode="stretch_width",
        )

    # ── public surface, one method per state ──────────────────────────────────

    def show_result(self, result: Any) -> None:
        """Draw a new result; re-targets the variable list at what it actually has."""
        self._result = result
        self.chooser.options = list(columns(result))
        self.chooser.value = self.chooser.options[0]
        self._redraw()
        self._set_message(
            f"*{result.after.sizes.get('time', 0)} {self._loc.caption('workbench.points_legend')}*"
        )

    def show_error(self, exc: BaseException) -> None:
        """Report *exc* and keep the last good plot on screen.

        An empty window, a vanished file or a filter that rejected everything must
        not blank the pane: the previous result is still the best thing to show, and
        the message is what says the newest pass failed.
        """
        lf.warning("preview plot: {}", exc)
        self._set_message(f"**Preview failed** — {exc}")

    def show_placeholder(self) -> None:
        """Reset to the state a freshly composed workbench is in."""
        import panel as pn

        self._result = None
        self.view = None
        self.pane.objects[self._slot] = pn.pane.HTML("", sizing_mode="stretch_width")
        self._set_message(str(self._caption.object))  # the bound header already holds this language

    # ── internals ─────────────────────────────────────────────────────────────

    def _redraw(self) -> None:
        """(Re)build the shaded plot for the chosen variable.

        The raster is produced **server-side by Datashader** and delivered as one
        image, so what crosses the bridge is bounded by the canvas rather than by the
        sample count — a 3.8 M-sample window and a 2 000-sample one cost the same to
        draw. Zooming and panning re-aggregate, because the object is a HoloViews
        ``DynamicMap``: that is the half Bokeh keeps.
        """
        if self._result is None or not self.chooser.value:
            return
        import panel as pn

        _bokeh_backend()
        name = self.chooser.value
        frame = overlay(self._result, name)
        loc = self._loc
        plot = (
            shade(frame, "before", BASELINE_COLOR, loc.caption("workbench.baseline"))
            + shade(frame, "after", FILTERED_COLOR, loc.caption("workbench.filtered"))
        ).opts(width=700, height=PLOT_HEIGHT)
        self.view = plot
        self.pane.objects[self._slot] = pn.panel(plot, sizing_mode="stretch_width")
        lf.debug("preview shaded: {} — {} rows to the aggregator", name, len(frame))

    def _set_message(self, text: str) -> None:
        self.message = text
        self._caption.object = text


def build_preview_plot(loc: Any = None) -> tuple[Any, PreviewPlot]:
    """``(pane, plot)`` — the composed column and the object that drives it."""
    plot = PreviewPlot(loc)
    return plot.pane, plot