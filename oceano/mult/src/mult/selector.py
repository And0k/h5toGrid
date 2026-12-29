"""Region state — the three time-window channels and their table sync.

The selector is **multi-channel**: each time-window parameter gets its own
color-coded layer on **one shared time axis**, and one table carries a
``channel`` column instead of one table per channel.  Design and rationale:
``docs/project_developer_guide/selector.md`` and
``docs/reference/decisions.md`` (multi-channel regions, epoch-milliseconds,
the single-channel draw tool).

============  ===========================================================  =======
Channel       Config field                                               Color
============  ===========================================================  =======
``main``      ``raw.time_ranges``                                  blue
``zeroing``   ``coefficients.corrections.zeroing.time_ranges``        green
``azimuth``   ``coefficients.corrections.azimuth.time_ranges``        orange
============  ===========================================================  =======

Single source of truth per channel is its ``ColumnDataSource`` (CDS): table edits funnel through
:meth:`Regions.set`, the one setter, so the two-way sync cannot loop.

Region values are stored as **float epoch milliseconds** because Bokeh's
``BoxEditTool`` speaks millisecond floats; conversion to and from the ISO
strings the YAML needs happens only in :meth:`Regions.time_ranges`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Final

import pandas as pd
from utils import log_init

from csv_io import time_corr

lf = log_init.LoggingStyleAdapter(__name__)

CHANNELS: Final[tuple[str, ...]] = ("main", "zeroing", "azimuth")
COLORS: Final[dict[str, str]] = {"main": "blue", "zeroing": "green", "azimuth": "orange"}
#: Config path each channel writes — the lab's only channel→YAML mapping.
CONFIG_PATHS: Final[dict[str, str]] = {
    "main": "raw.time_ranges",
    "zeroing": "coefficients.corrections.zeroing.time_ranges",
    "azimuth": "coefficients.corrections.azimuth.time_ranges",
}
EPOCH = pd.Timestamp("1970-01-01")  # naive — matches tz-naive ISO windows


def to_ms(value: str | None) -> float | None:
    """ISO string → epoch milliseconds (Bokeh's unit); ``None`` stays open."""
    return None if value in (None, "") else float((pd.Timestamp(value) - EPOCH).total_seconds() * 1000)


def from_ms(value: float | None) -> str | None:
    """Epoch milliseconds → ISO string; ``None``/``NaN`` stay open-ended."""
    if value is None or pd.isna(value):
        return None
    return (EPOCH + pd.Timedelta(float(value), unit="ms")).isoformat()  # 'T' separator, YAML-shaped


def rows_from_cds(data: Mapping[str, Any]) -> list[dict[str, Any]]:
    """CDS columns → table rows (``channel``, ``start``, ``stop``).

    Zero-width and inverted strip edits are dropped here: ``VStrip`` accepts a
    reversed width, and an inverted pair filters out the whole probe.
    """
    x0, x1 = data.get("x0", []), data.get("x1", [])
    return [
        {"channel": ch, "start": a, "stop": b}
        for ch, a, b in zip(data.get("channel", []), x0, x1)
        if a is not None and b is not None and b > a
    ]


@dataclass(frozen=True, slots=True)
class Region:
    """One ``[start, stop]`` window in the flat list a config field expects."""

    start: str
    stop: str

    @classmethod
    def from_ms_pair(cls, x0: float | None, x1: float | None) -> Region | None:
        """Build from Bokeh millisecond floats; ``None`` when open or reversed."""
        start, stop = from_ms(x0), from_ms(x1)
        if start is None or stop is None or pd.Timestamp(stop) <= pd.Timestamp(start):
            return None
        return cls(start, stop)

    @property
    def ms_pair(self) -> tuple[float, float]:
        """``(x0, x1)`` in epoch milliseconds for the CDS."""
        return to_ms(self.start), to_ms(self.stop)


class Regions:
    """Per-channel region state with one two-way sync funnel.

    CDS is the source of truth per channel (see ``docs/reference/decisions.md``).
    Browser edits arrive on the source's ``data`` change; table edits arrive
    through :meth:`set`.  Both write the same state, so no feedback loop can
    form, and a Run triggered in any tick always reads the current windows.
    """

    def __init__(self, initial: Mapping[str, Sequence[Region]] | None = None) -> None:
        initial = initial or {}
        self._regions: dict[str, list[Region]] = {ch: list(initial.get(ch, [])) for ch in CHANNELS}
        self._debounce: Any = None
        self._pending: list[dict[str, Any]] | None = None

    def bind(self, debounce) -> None:
        """Register the caller's table-refresh scheduler (``pn.state.curdoc``).

        A callable keeps this class headless-testable: tests pass a
        synchronous stub and observe the same deferred-refresh behavior.
        """
        self._debounce = debounce

    def get(self, channel: str) -> list[Region]:
        """Regions of one channel — always a copy, never the live list."""
        if channel not in self._regions:
            raise KeyError(f"Unknown channel {channel!r} — expected one of {CHANNELS}")
        return list(self._regions[channel])

    def set(self, channel: str, regions: Iterable[Region | Sequence[float]]) -> list[Region]:
        """Replace one channel's regions; invalid pairs are dropped, not raised.

        Table edits land here, so one invalid row must never abort the
        surrounding update — it is dropped and the last valid state stands.
        """
        if channel not in self._regions:
            raise KeyError(f"Unknown channel {channel!r} — expected one of {CHANNELS}")
        kept = (
            r if isinstance(r, Region) else Region.from_ms_pair(*r)  # rows arrive as ms pairs
            for r in regions
        )
        self._regions[channel] = [r for r in kept if r is not None]
        return self.get(channel)

    def commit_source(self, data: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Commit a whole CDS ``data`` payload, then queue the table refresh.

        One payload may carry regions of every channel (a single merged CDS);
        the ``channel`` column routes each strip to its own list.  Rows are
        returned immediately for the preview; only the *table* refresh is
        deferred through the debounced scheduler.
        """
        by_ch: dict[str, list[Region]] = {}
        for ch, x0, x1 in zip(data.get("channel", []), data.get("x0", []), data.get("x1", [])):
            if (r := Region.from_ms_pair(x0, x1)) is not None:
                by_ch.setdefault(ch, []).append(r)
        for ch, rs in by_ch.items():
            if ch in self._regions:
                self.set(ch, rs)
        rows = rows_from_cds(data)
        if self._debounce is not None:
            self._pending = rows
            self._debounce(self.flush)
        return rows

    def flush(self) -> list[dict[str, Any]]:
        """Deliver the deferred table rows; ``[]`` when nothing is queued."""
        if self._pending is None:
            return []
        rows, self._pending = self._pending, None
        return rows

    def time_ranges(self, channel: str) -> list[str]:
        """Flat ``time_ranges`` list for one channel, sanitized as Run would.

        Delegates pair validation to :func:`csv_io.time_corr.sanitize_time_ranges`
        so the lab and the pipeline drop the same inverted pairs.
        """
        flat = [v for r in self.get(channel) for v in (r.start, r.stop)]
        valid, dropped = time_corr.drop_inverted_pairs(flat)
        if dropped:
            lf.warning("Dropped inverted region(s) {} in {}", dropped, channel)
        return valid

    def patch(self, *, skip: Iterable[str] = ()) -> dict[str, list[str]]:
        """Config patch of every non-empty channel → ``update_run_yaml`` shape.

        Empty channels are omitted so a patch never clears a window the user
        did not touch (the correction windows default to ``[]``, and
        writing them would wrongly mark the one-shot corrections consumed).
        """
        skip = set(skip)
        return {CONFIG_PATHS[ch]: self.time_ranges(ch) for ch in CHANNELS if ch not in skip and self.get(ch)}


# --------------------------------------------------------------------------- #
# Panel/Bokeh construction — lazy imports keep this module headless-importable
# --------------------------------------------------------------------------- #


def table_rows(regions: Regions) -> list[dict[str, Any]]:
    """All channels → Tabulator rows (``channel``, ``start``, ``stop``)."""
    return [{"channel": ch, "start": r.start, "stop": r.stop} for ch in CHANNELS for r in regions.get(ch)]


def set_extent(fig: Any, t0: str | None, t1: str | None) -> None:
    """Point the figure's time axis at the window ``[t0, t1]``.

    The strips hold epoch-millisecond values, so without an explicit range the
    axis opens over whatever the glyphs cover — nothing at all on a first session,
    which renders as 1970.  An open bound is *left alone* rather than clamped, so
    Bokeh falls back to the data instead of being told the window ends at the epoch.
    """
    from bokeh.models import Range1d

    start, end = to_ms(t0), to_ms(t1)
    fig.x_range = Range1d(
        start=start if start is not None else fig.x_range.start,
        end=end if end is not None else (fig.x_range.end or 1),
    )


def build_selector(
    t0: str,
    t1: str,
    regions: Regions,
    *,
    active: str = "main",
    on_change: Callable[[list[dict[str, Any]]], Any] | None = None,
    loc: Any = None,
):
    """One shared time axis: 3 color-coded VStrip layers, a channel table and a channel picker.

    ``BoxEditTool(dimensions="width")`` writes to the **active channel's**
    renderer only — the recorded fallback for multi-renderer gesture
    contention (the single-channel draw tool in ``docs/reference/decisions.md``):
    switching *active* re-points the tool's renderer list instead of letting one drag race three layers.

    *t0*/*t1* bound the axis (see :func:`set_extent`); they were accepted and
    ignored until the pane was actually composed, so a live figure opened at the
    epoch.  *on_change* receives the committed table rows after every edit — the
    app's route from a drawn region to a fresh preview.

    Returns ``(figure, table, tool, cds_by_channel, channel_picker)``.  The picker is
    returned because it used to be built and dropped: the tool was bound to the *active*
    channel's renderer and nothing in the pane could ever change that channel, so the
    single-channel draw tool had no way to be pointed at another layer.
    """
    import pandas as pd
    import panel as pn
    from bokeh.models import BoxEditTool, ColumnDataSource
    from bokeh.plotting import figure

    def _cds(ch: str) -> ColumnDataSource:
        pairs = [r.ms_pair for r in regions.get(ch)]
        return ColumnDataSource(
            {"x0": [p[0] for p in pairs], "x1": [p[1] for p in pairs], "channel": [ch] * len(pairs)}
        )

    cds = {ch: _cds(ch) for ch in CHANNELS}
    from mult import i18n

    loc = loc or i18n.Loc()
    fig = figure(x_axis_type="datetime", height=320, width=1100, title=loc.caption("workbench.time_windows"))
    loc.apply(fig.title, "text", "workbench.time_windows")  # a Bokeh Title is a model, so it is watchable
    set_extent(fig, t0, t1)  # the window is the axis, not the drawn regions
    strips = {  # field names resolve against the CDS — no literal arrays alongside source
        ch: fig.vstrip(x0="x0", x1="x1", color=COLORS[ch], alpha=0.3, source=cds[ch]) for ch in CHANNELS
    }
    tool = BoxEditTool(renderers=[strips[active]], dimensions="width")
    fig.add_tools(tool)

    table = pn.widgets.Tabulator(pd.DataFrame(table_rows(regions)), height=160, sizing_mode="fixed")
    active_select = loc.widget(
        partial(pn.widgets.Select, options=list(CHANNELS), value=active), "workbench.draw_channel"
    )
    active_select.param.watch(lambda ev: setattr(tool, "renderers", [strips[ev.new]]), "value")

    # CDS → state (debounced table refresh), state is the Run-time source
    regions.bind(lambda fn: fn())  # synchronous refresh outside a live doc

    def _commit(ch: str) -> None:
        rows = regions.commit_source(cds[ch].data)
        table.value = pd.DataFrame(rows, columns=["channel", "start", "stop"])
        if on_change is not None:
            on_change(rows)

    for ch in CHANNELS:
        cds[ch].on_change("data", lambda attr, old, new, ch=ch: _commit(ch))

    return fig, table, tool, cds, active_select
