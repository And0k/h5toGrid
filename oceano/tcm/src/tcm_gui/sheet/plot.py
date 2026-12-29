"""Per-ConfigSheet lifecycle for the interactive time plot.

Paging loads one bounded ``tcm._xr.plot.load_plot_page`` window at a time.
CSV sources are row-addressed (``row_offset``/``row_count``) so bursts do not
distort navigation; NC/HDF5 use time windows.  The loaded rows are always shown
at their own true time axis — never remapped.  Navigation is approximate and
iterative: :class:`tcm._xr.plot.RowTimeMap` anchors are refined after every page
and at most one corrective retry follows a gesture.

The legend's source selector chooses the displayed data: raw and computed
(live-calc) channels per source file — of the original file always, and of the
covering raw NC additionally when the original is text — or the persisted
processed output.  Output pages are loaded lazily for the visible window and
cached separately, so they never evict the base page.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from queue import Empty, Queue
from tkinter import filedialog
from typing import Final

import numpy as np
from meta_finder import data_proc_funcs as dpf
from utils import log_init

from tcm import _constants, config, config_yaml, paths, recovery, stage_ctx
from tcm import format as tcm_format
from tcm.to_omegaconf import select_path
from tcm._xr.plot import (
    PlotPage,
    PlotWindow,
    estimate_total_rows,
    get_row_time_map,
    load_plot_page,
    load_processed_plot_page,
    load_processed_tsv_page,
    prepare_plot_coefs,
    processing_signature,
)
from tcm_gui import _threads as gui_threads
from tcm_gui import memory as gui_memory
from tcm_gui._cell_spec import parse_float
from tcm_gui._i18n import STRINGS as _S
from tcm_gui.plot import (
    COMPUTED_CHANNEL_ORDER,
    RAW_CHANNEL_ORDER,
    OutputSource,
    PlotSource,
    SheetTimePlot,
    add_res_span,
    channel_label,
    channel_names,
    count_within,
    default_selection,
    discover_output_sources,
    epoch_pair,
    merge_pages,
    plot_data_from_page,
    replace_span,
    source_from_path,
    source_time_bounds,
    traces_for,
    unresolved_parts,
)

_lf = log_init.LoggingStyleAdapter(__name__)
# Full-range page on @i_b28.txt (455 MB, 7.7 M rows): 32 s at 200k, 22 s at 500k, 17 s at 1M - per-chunk
# overhead dominates, so 500k (the Run's proven default) halves the renders without its memory risk.
_PAGE_ROWS = 500_000
_MIN_POINTS = 2000
_PREROLL_FRACTION = 0.1
_VIEW_POLL_MS = 200
_PLOT_DEBOUNCE_MS = 150
_PREVIEW_MIN_INTERVAL_S = 0.5  # one preview render per interval: the next preview carries the same data
_PLOT_STALL_S = 120.0  # no page/preview for this long: stop claiming the plot is loading
_MISSING_MIN_FRACTION = 0.01  # an unloaded edge sliver below this share of the view is ignored
_PLOT_IO_RETRY_DELAYS_S = (1.0, 2.0, 5.0)  # transient drive/handle IO (Errno 22, sharing violation)
_PLOT_IO_RETRIES = 3
#: Live-bad reason key → short selector-suffix key (the explanatory cause, not a generic "bad").
_LIVE_BAD_SHORT: Final[dict[str, str]] = {
    "plot.source.live_bad_no_coefs": "plot.source.live_bad_short_no_coefs",
    "plot.source.live_bad_empty": "plot.source.live_bad_short_empty",
}


def _deep_overlay(base: Mapping, patch: Mapping) -> dict:
    """Recursive plain-dict overlay (patch wins per leaf; dicts merge key-wise)."""
    out = dict(base or {})
    for key, value in (patch or {}).items():
        out[key] = (
            _deep_overlay(out[key], value)
            if isinstance(value, Mapping) and isinstance(out.get(key), Mapping)
            else value
        )
    return out


#: Journal copy of the live-bad reasons: English literals only (GUI/i18n.md — logs are never localized).
_LIVE_BAD_LOG: Final[dict[str, str]] = {
    "plot.source.live_bad_no_coefs": (
        "no calibration coefficients (defaults only) - live calculation yields nothing; showing raw channels"
    ),
    "plot.source.live_bad_empty": "live calculation produced no finite computed channels - showing raw channels",
}


def _ordered_edge(edge: list[str] | None) -> tuple[str, str] | None:
    """Chronological ``(start, end)`` edge pair, or ``None`` when inverted/unparsable.

    Scan edges may predate a repaired file and stay inverted: seeding a linear
    time↔row map with them inflates the duration and collapses every zoom to
    one row.
    """
    if not edge:
        return None
    try:
        first, last = np.datetime64(edge[0], "ns"), np.datetime64(edge[-1], "ns")
    except (TypeError, ValueError):
        return None
    return (edge[0], edge[-1]) if first < last else None


def _fmt_dur(td: np.timedelta64) -> str:
    """Compact duration with an abbreviated unit: ``400ms``, ``40.0s``, ``25.0m``, ``2.0h``, ``3.0D``."""
    s = float(td / np.timedelta64(1, "s"))
    for unit, size in (("D", 86400.0), ("h", 3600.0), ("m", 60.0)):
        if s >= size:
            return f"{s / size:.1f}{unit}"
    return f"{s:.1f}s" if s >= 1 else f"{s * 1e3:.0f}ms"


def _bounds_epoch(bounds: tuple[str, str]) -> tuple[float, float] | None:
    """Page time bounds as epoch seconds (the canvas X axis); ``None`` when the page has no samples.

    ``PlotPage.time_bounds`` is ISO-8601 seconds, so ``datetime64[s]`` is an exact
    ``int64`` view: no float division and no precision loss before the canvas.
    """
    if not all(bounds):
        return None
    lo, hi = (np.datetime64(v, "s").astype(np.int64) for v in bounds)
    return float(lo), float(hi)


class SheetPlotMixin:
    """Owns the plot widget, its paged loader and the active trace set."""

    def _init_plot(self) -> None:
        """Initialise plot state; called once from ``ConfigSheet.__init__``."""
        self._time_plot: SheetTimePlot | None = None
        self._plot_data = None
        self._plot_page = None
        self._plot_window: PlotWindow | None = None
        self._plot_target_window: PlotWindow | None = None
        self._plot_requested_window: PlotWindow | None = None
        self._plot_request_path: str | None = None  # file the in-flight/last base load reads
        self._plot_request_job = None
        self._plot_held_item = None  # a settled page kept back while a drag is in flight
        self._plot_stale_parts: tuple = ()  # view parts being reloaded (tinted under the data)
        self._plot_res_spans: list = []  # (start, end, s per sample) of what was loaded at which detail
        self._plot_res_spans_by: dict = {}  # per source: base spans never answer for output
        self._plot_res_owner: PlotSource | None = None  # the source _plot_res_spans belongs to
        self._plot_selected: set[str] = set()
        self._plot_selected_by_source: dict[PlotSource, set[str]] = {}
        self._plot_fit_y_pending = False
        self._plot_source: PlotSource | None = None
        self._plot_source_user = False
        self._plot_active = False
        self._plot_loading = False
        self._plot_retry_used = False
        self._plot_verified_at = None  # loaded extent at the last view top-up (no-progress guard)
        self._plot_applying_view = False
        self._plot_view_dirty = False
        self._plot_follow_data = True  # X may follow loaded chunks until the user moves the view
        self._plot_last_xlim: tuple[float, float] | None = None
        self._plot_cancel = threading.Event()
        self._plot_token = 0
        self._plot_touch = time.monotonic()  # last page/preview activity of the base load
        self._plot_queue: Queue = Queue()
        self._plot_errors: dict[
            int, str
        ] = {}  # token → worker failure line, logged by the poll on the Tk thread
        self._plot_poll_job = None
        self._plot_refresh_job = None
        self._plot_pending_view = None  # view applied to the next created plot (tab switch)
        self._plot_saved_view = None  # this tab's last view, restored when coming back
        self._plot_linked = False  # X window shared across plots (app switch)
        self.on_plot_view = None  # app hook: (xlim) after every user X change
        self.on_plot_link = None  # app hook: (bool) combine/split all plots by time
        self.plot_link_state = None  # app hook: () → the current combine state
        self.plot_link_available = None  # app hook: () → False hides the switch (one tab)
        self._plot_page_signature: str | None = None
        self._plot_total_rows: int | None = None
        self._plot_base_cache: tuple[str, str] | None = None
        self._plot_busy_shown = False
        self._plot_busy_text = ""
        self._plot_preview_last = 0.0  # monotonic stamp of the last applied preview render
        self._plot_run_active = False
        self._run_plot_meta = None
        self.plot_extra_files = None  # app hook: processed files already shown in the stage tree
        self.on_plot_loading = None
        self.on_plot_source = None  # app hook: (source, selected) after a user legend change
        self.on_plot_progress = None  # app hook: (chunks done, chunks planned) while a page loads
        # Persisted-output sources: one bounded page, its own worker/token/cancel.
        self._plot_output_sources: tuple[OutputSource, ...] = ()
        self._plot_custom_sources: tuple[OutputSource, ...] = ()
        self._plot_output_source: OutputSource | None = None
        self._plot_output_path: Path | None = None
        self._plot_output_available = False
        self._plot_output_reason = ""
        self._plot_output_page = None
        self._plot_output_data = None
        self._plot_output_loading = False
        self._plot_output_requested: PlotWindow | None = None
        self._plot_output_key: tuple | None = None
        self._plot_output_bad: dict[str, str] = {}  # source cache key -> why it yields nothing
        self._plot_live_bad: str = ""  # i18n reason key: live calc yields no computed channels
        self._plot_output_done: set[tuple] = set()  # (cache key, span) fully asked without data
        self._plot_output_probe: tuple[float, float] | None = None  # a hole requested exactly
        self._plot_output_cancel = threading.Event()
        self._plot_output_token = 0
        self._plot_output_queue: Queue = Queue()
        self._plot_output_poll_job = None
        self._plot_output_warned = False
        self._plot_output_rows_key: tuple | None = None  # source version of the row estimate
        self._plot_output_total_rows: int | None = None
        self.on_plot_hover = None
        self._plot_hover_last: str | None = None  # coordinates under the pointer (None = never hovered)
        self._plot_hover_job = None  # periodic status refresh while a page loads
        self.on_plot_log = None
        self.on_plot_ready = None
        self.on_hover_dwell = None

    @property
    def _plot_has_data(self) -> bool:
        """Something to draw: a base page or a persisted output page."""
        return any(data is not None and data.has_data for data in (self._plot_data, self._plot_output_data))

    def _destroy_time_plot(self) -> None:
        """Remove the canvas plot before rows change or the tab is hidden."""
        if self._time_plot is not None:
            with suppress(Exception):
                self._time_plot.destroy()
            self._time_plot = None

    def _plot_view_snapshot(self):
        """Current plot view for tab switching | ``None``."""
        tp = self._time_plot
        if tp is None or tp.xlim is None:
            return None
        (xfull, yfull) = tp.full_extent
        return {
            "xlim": tuple(tp.xlim),
            "ylim": tuple(tp.ylim),
            "home": tp.at_home() and not self._plot_linked,
            "xfull": xfull,
            "yfull": yfull,
            "full_x": self._full_plot_xlim(),
            "path": self._plot_path(),
        }

    def _plot_adopt(self, leaving) -> None:
        """Queue the view for this tab's next refresh after a tab-rail switch.

        While plots are combined by time the active X window always carries over
        (every tab shows the same bounds, whatever its source); Y comes from this
        tab's own saved view and is never synchronized.  Otherwise X follows
        *leaving* only when that tab left its initial/reset view and both plots
        show the same X data; this tab's own last view is restored else.
        """
        saved = self._plot_saved_view
        x = None
        if self._plot_linked and leaving is not None:
            x = leaving["xlim"]
        elif leaving is not None and not leaving["home"] and self._same_x_data(leaving):
            x = leaving["xlim"]
        elif saved is not None:
            x = saved["xlim"]
        y = saved.get("ylim") if saved is not None else None
        self._plot_pending_view = None if x is None else (tuple(x), None if y is None else tuple(y))

    def _same_x_data(self, leaving) -> bool:
        """True when the leaving tab plots the same X data family as this one."""
        own = self._full_plot_xlim()
        if own is not None and leaving["full_x"] is not None:
            return tuple(own) == tuple(leaving["full_x"])
        return bool(leaving["path"]) and leaving["path"] == self._plot_path()

    def _cancel_plot_refresh(self) -> None:
        """Drop a pending idle refresh so a rebuild cannot destroy a frozen image."""
        job, self._plot_refresh_job = self._plot_refresh_job, None
        if job is not None:
            with suppress(Exception):
                self.sh.after_cancel(job)

    def _schedule_time_plot(self, *, preserve: bool = False) -> None:
        """Refresh the plot after tksheet has settled a rebuild.

        ``preserve`` keeps the current canvas/bitmap/viewport and only reloads
        the window in the background; the default rebuilds from scratch.
        """
        self._cancel_plot_refresh()
        with suppress(Exception):
            self._plot_refresh_job = self.sh.after_idle(lambda: self._refresh_time_plot(preserve=preserve))

    def _refresh_time_plot(self, *, preserve: bool = False) -> None:
        """Restart paged mode; ``preserve`` reloads without destroying the view."""
        self._plot_refresh_job = None
        if self._plot_run_active:
            if self._time_plot is not None:
                self._time_plot.set_blocked(True)
            return
        if preserve and self._time_plot is not None and self._plot_has_data:
            self._cancel_plot_worker()
            self._plot_retry_used = False
            if self._plot_source is PlotSource.OUTPUT and self._plot_output_available:
                self._request_output_page()  # output selected: never reload the source file
            elif (xlim := self._time_plot.xlim) is not None and (
                window := self._window_for_view(xlim)
            ) is not None:
                self._request_page(window, reset_view=False)
            return
        view, path = self._plot_pending_view, self._plot_path()
        if path and self._plot_loading and not self._plot_source_user:
            # A rebuild often follows a load it did not know about: asking for the
            # same time range again would cancel a running read and re-read the file.
            window = (self._window_for_view(view[0]) if view is not None else None) or self._initial_window(
                path
            )
            if self._same_plot_time(window, self._plot_requested_window):
                _lf.debug(
                    "plot refresh: {}..{} kept (the same range is already loading)",
                    window.time_start,
                    window.time_end,
                )
                return
        self._plot_cancel.set()
        self._cancel_output_worker()
        self._destroy_time_plot()
        self._plot_data = None
        self._plot_request_path = None
        self._plot_page = None
        self._plot_window = None
        self._plot_target_window = None
        self._plot_requested_window = None
        self._plot_held_item = None
        self._plot_retry_used = False
        self._plot_loading = False
        self._plot_view_dirty = view is not None  # a queued view must survive its first page
        self._plot_last_xlim = None if view is None else view[0]
        self._plot_page_signature = None
        self._plot_fit_y_pending = False
        self._plot_token += 1
        self._sync_plot_busy()
        if getattr(self, "_loading", False):
            return
        if not path:
            return
        if not self._plot_source_user and self._plot_source is not PlotSource.OUTPUT:
            # Pick the best source before the first read: discovering the output only
            # after the base page settled started a TXT read that was cancelled at once
            # ("Drawing TXT…" flashing before "Drawing TSV…").
            self._recompute_output_state()
            self._ensure_plot_source()
        if self._plot_source is PlotSource.OUTPUT and self._plot_output_available:
            # The output owns the plot: a rebuild must not start a parallel base read.
            self._request_output_page()
            return
        window = (self._window_for_view(view[0]) if view is not None else None) or self._initial_window(path)
        self._request_page(window, reset_view=view is None)

    # ---- paged mode ------------------------------------------------------------------------------------
    def _plot_path(self):
        return select_path(getattr(self, "_cfg", {}) or {}, "raw.path")

    def _base_load_path(self):
        """Prefer the raw NC when it already holds this probe's data.

        Raw/live-calc pages then read the persisted raw dataset instead of
        re-parsing and time-correcting the source text.  The check is cached per
        input path and invalidated by Run/path changes.
        """
        path = self._plot_path()
        if not path:
            return path
        key = str(path)
        if self._plot_base_cache is not None and self._plot_base_cache[0] == key:
            return self._plot_base_cache[1]
        load_path = path
        try:
            cfg = getattr(self, "_cfg", {}) or {}
            layout = paths.PathLayout.from_cfg(cfg)
            save = (cfg.get("raw") or {}).get("save") or {}
            raw_path = (
                None if "raw_db_path" in save and not save.get("raw_db_path") else layout.resolve("raw_db")
            )
            pcid = self._plot_pcid(Path(key))
            if (
                pcid
                and raw_path
                and (raw_nc := config_yaml.raw_nc_for_probe(Path(raw_path), pcid)) is not None
            ):
                load_path = str(raw_nc)
        except Exception:  # noqa: BLE001 - raw NC is an optimisation, not a requirement
            _lf.debug("raw NC probe failed for {}", path, exc_info=True)
        self._plot_base_cache = (key, load_path)
        return load_path

    def _has_raw_nc(self) -> bool:
        """A covering raw NC distinct from a text original exists for this probe.

        Only then are there two files to offer: the original text and the raw NC
        the fast path reads.  A binary (NC/HDF5) original or no covering raw NC
        leaves the single ``raw`` entry reading its own file.
        """
        path, best = self._plot_path(), self._base_load_path()
        return bool(
            path
            and best
            and str(best) != str(path)
            and Path(str(path)).suffix.lower() in _constants.EXT_CSV
            and Path(str(best)).suffix.lower() in _constants.EXT_BINARY
        )

    def _raw_nc_group(self) -> str:
        """NC group (table) of this probe in the raw archive, ``""`` when unknown."""
        pcid = self._plot_pcid(self._plot_path())
        return tcm_format.pcid_to_raw_name(pcid) if pcid else ""

    def _load_path_for(self, source: object):
        """File a base source reads: the original file for the text pair, else the best raw source.

        Entries come in raw + live-calc pairs per source file.  ``raw`` and
        ``live txt`` always read exactly the labelled original (``raw.path``),
        so a text source is parsed as text (raw channels, or computed ones)
        even when a covering raw NC exists; the raw-NC and live-calc entries
        read the resolved best file (raw NC when it holds this probe, else the
        original).
        """
        if isinstance(source, PlotSource) and source.is_original:
            return self._plot_path()
        return self._base_load_path() or self._plot_path()

    def _active_load_path(self):
        """File the active base source reads (see :meth:`_load_path_for`)."""
        return self._load_path_for(self._plot_source)

    def _requested_load_path(self):
        """File of the load whose page is being applied (its request already stamped it)."""
        return self._plot_request_path or self._active_load_path() or self._plot_path()

    def _raw_fallback_source(self) -> PlotSource:
        """Raw-channel twin of the live-calc file: raw NC when present, else the original."""
        return PlotSource.RAW_NC if self._has_raw_nc() else PlotSource.RAW

    def _live_twin_of(self, source: object) -> PlotSource:
        """Live entry paired with a raw entry's file (``RAW`` → text live when split)."""
        return (
            PlotSource.LIVE_TXT if source is PlotSource.RAW and self._has_raw_nc() else PlotSource.LIVE_CALC
        )

    def _raw_twin_of(self, source: object) -> PlotSource:
        """Raw entry paired with a live entry's file (``live txt`` → ``raw``)."""
        return (
            PlotSource.RAW
            if isinstance(source, PlotSource) and source.is_original
            else self._raw_fallback_source()
        )

    def _invalidate_base_cache(self) -> None:
        self._plot_base_cache = None
        self._plot_request_path = None

    def _active_kind(self, *, output: bool) -> str:
        """File kind of the running load, read from the source the selector shows."""
        if output:
            source = self._plot_output_source or self._legacy_output_source()
            return self._kind_of(source.paths[0]) if source is not None and source.paths else "TSV"
        return self._kind_of(self._active_load_path() or self._plot_path())

    def _sync_plot_busy(self) -> None:
        """Mirror paging activity to the stage-progress indicator.

        Only real transitions are emitted: the app counts each ``active=True``
        as one claim on the stage bar and releases it on ``active=False``, so a
        caption change while still busy (one load handing the plot to the other)
        is not emitted at all - a second claim would leak, and a release first
        would reset the determinate progress.  The caption is kept for the next
        transition.
        """
        # Only the load whose data the plot shows counts as busy: a base read behind a
        # selected output must not flash "Drawing TXT…" while the output owns the plot.
        shown_output = self._plot_source is PlotSource.OUTPUT
        active = bool(self._plot_output_loading or (self._plot_loading and not shown_output))
        text = (
            _S.get("plot.drawing_by", "Drawing {kind}…").format(
                kind=self._active_kind(output=shown_output or not self._plot_loading)
            )
            if active
            else ""
        )
        if active == self._plot_busy_shown:
            self._plot_busy_text = text  # caption only: the claim is already counted
            return
        self._plot_busy_shown, self._plot_busy_text = active, text
        if self.on_plot_loading is not None:
            with suppress(Exception):
                self.on_plot_loading(active, text)

    @staticmethod
    def _kind_of(path) -> str:
        """File kind of a source path: TXT / NC / TSV."""
        suffix = Path(str(path)).suffix.lower() if path else ""
        if suffix in _constants.EXT_BINARY:
            return "NC"
        return "TSV" if suffix == ".tsv" else "TXT"

    def _plot_chunk_progress(self, page, window: PlotWindow) -> tuple[int, int] | None:
        """Chunks done / planned for a time-streamed page, like the stage-tree Load plan.

        Reading is sequential from the file start, so the plan is the chunks up to
        the requested window end (``RowTimeMap`` estimate, the same 1 MB-sample
        scale as ``estimate_n_chunks``).  A one-chunk plan has nothing to show and
        an absurd estimate is not trusted: both fall back to the sweeping bar.
        """
        page_rows = int(window.page_rows or 0)
        rows = [r for r, _ in getattr(page, "anchors", ())]
        if window.row_offset is not None or not page_rows or not rows:
            return None
        row_map = get_row_time_map(self._plot_path())
        end = (row_map.time_to_row(window.time_end) if window.time_end else None) or self._plot_total_rows
        total = -(-int(end or 0) // page_rows)
        if not 2 <= total <= 10_000:
            return None
        return min(total, max(rows) // page_rows + 1), total

    def _output_chunk_progress(self, page) -> tuple[int, int] | None:
        """Chunks done / planned for a streamed TSV output read.

        A preview carries the raw rows scanned so far (``row_offset``) and the
        read chunk size (``row_count``); the plan is the shared line estimate of
        the source files over that chunk size, computed once per source version.
        One chunk or an absurd estimate falls back to the sweeping bar.
        """
        rows = int(getattr(page, "row_offset", 0) or 0)
        chunk_rows = int(getattr(page, "row_count", 0) or 0)
        source = self._plot_output_source or self._legacy_output_source()
        if not rows or not chunk_rows or source is None or not source.paths:
            return None
        if source.cache_key != self._plot_output_rows_key:
            self._plot_output_rows_key = source.cache_key
            self._plot_output_total_rows = sum(estimate_total_rows(path) for path in source.paths)
        total = -(-(self._plot_output_total_rows or 0) // chunk_rows)
        if not 2 <= total <= 10_000:
            return None
        return min(total, -(-rows // chunk_rows)), total

    def _cancel_plot_request(self) -> None:
        """Drop the debounced target without touching the in-flight worker."""
        job, self._plot_request_job = self._plot_request_job, None
        if job is not None:
            with suppress(Exception):
                self.sh.after_cancel(job)

    def _cancel_plot_worker(self) -> None:
        """Invalidate the in-flight page worker without waiting for it.

        Run/Pause must not leave a plot loader reading the same file and
        logging through the paused handler.  The worker checks its captured
        event between preparation and loading; the poll token still discards
        any result that races the cancellation.
        """
        self._cancel_plot_request()
        if (job := self._plot_poll_job) is not None:
            self._plot_poll_job = None
            with suppress(Exception):
                self.sh.after_cancel(job)
        self._plot_cancel.set()
        self._plot_loading = False
        self._plot_held_item = None
        self._plot_target_window = None
        self._plot_requested_window = None
        self._plot_request_path = None
        self._plot_token += 1
        self._sync_plot_busy()

    def _cfg_input(self) -> dict:
        return dict(select_path(getattr(self, "_cfg", {}) or {}, "raw") or {})

    # ---- persisted-output source -----------------------------------------------------------------------
    def _output_cfg(self) -> dict:
        plot = select_path(getattr(self, "_cfg", {}) or {}, "control.plot")
        return dict(plot) if isinstance(plot, Mapping) else {}

    def _output_mode(self) -> str:
        return str(self._output_cfg().get("run_overlay") or config.RunOverlay.AUTO)

    def _output_min_free_mb(self) -> int:
        value = self._output_cfg().get("run_overlay_min_free_mb")
        default = config.PlotOutputControl().run_overlay_min_free_mb
        return int(value if value is not None else default)

    def _output_missing_reason(self) -> str:
        """One-line reason when no persisted output source is discoverable."""
        meta = self._run_plot_meta
        if meta is not None and getattr(meta, "reason", ""):
            return str(meta.reason)
        if not paths.nc_enabled_for_cfg(getattr(self, "_cfg", {}) or {}):
            return "no processed output file (use_h5=off / HDF5 unavailable)"
        if meta is not None and (meta_path := getattr(meta, "path", None)) is not None:
            path = Path(meta_path)
            if path.is_file():
                tbl = getattr(meta, "tbl", "") or self._plot_pcid(self._plot_path())
                return f"no {tbl} data in {path.name}"
        return "no processed output file"

    def _output_guard(self) -> tuple[bool, str]:
        """Apply the configured RAM reserve before offering the output source."""
        mode = self._output_mode()
        if mode == config.RunOverlay.OFF:
            return False, "disabled by control.plot.run_overlay"
        n_channels = max(len(COMPUTED_CHANNEL_ORDER), len(RAW_CHANNEL_ORDER))
        required = gui_memory.estimate_output_bytes(_PAGE_ROWS, n_channels)
        min_free = gui_memory.mb_to_bytes(self._output_min_free_mb())
        force = mode == config.RunOverlay.ON
        ok, reason = gui_memory.check_budget(required, min_free, force=force)
        if ok and force and not self._plot_output_warned:
            _lf.warning("Output plot forced for {} despite the RAM guard ({})", self._plot_path(), reason)
            self._plot_output_warned = True
        elif not ok and not self._plot_output_warned:
            _lf.warning("Output plot skipped for {}: {}", self._plot_path(), reason)
            self._plot_output_warned = True
        return ok, reason

    def _recompute_output_state(self) -> None:
        """Refresh every discovered output source and the active selection."""
        path = self._plot_path()
        pcid = self._plot_pcid(path) if path else ""
        lookup_pcid = getattr(self._run_plot_meta, "tbl", "") or pcid
        extra_paths = [getattr(self._run_plot_meta, "path", None)]
        if callable(provider := getattr(self, "plot_extra_files", None)):
            try:
                extra_paths.extend(provider() or ())
            except Exception:  # noqa: BLE001 - stage-tree lookup is an optional source
                _lf.debug("Stage-tree plot files unavailable for {}", path, exc_info=True)
        discovered = (
            discover_output_sources(
                getattr(self, "_cfg", {}) or {},
                lookup_pcid,
                extra_paths=tuple(extra_paths),
                extra_tbl=getattr(self._run_plot_meta, "tbl", ""),
            )
            if lookup_pcid
            else ()
        )
        # Explicitly opened files stay selectable until the tab is rebuilt.
        self._plot_custom_sources = tuple(
            source for source in self._plot_custom_sources if source.paths and source.paths[0].is_file()
        )
        sources = tuple(dict.fromkeys((*discovered, *self._plot_custom_sources)))
        self._plot_output_sources = sources
        keys = {str(source.cache_key) for source in sources}
        self._plot_output_bad = {k: v for k, v in self._plot_output_bad.items() if k in keys}
        self._plot_output_done = {d for d in self._plot_output_done if d[0] in keys}
        if not sources:
            self._plot_output_source = None
            self._plot_output_path = None
            self._plot_output_available = False
            self._plot_output_reason = self._output_missing_reason()
            return
        if self._plot_output_source not in sources:
            meta_path = getattr(self._run_plot_meta, "path", None)
            self._plot_output_source = next(
                (source for source in sources if meta_path and source.paths[0] == meta_path),
                sources[0],
            )
        self._plot_output_path = self._plot_output_source.paths[0]
        ok, guard_reason = self._output_guard()
        self._plot_output_available = ok
        self._plot_output_reason = "" if ok else guard_reason

    def _source_label(self, key: str, name: str) -> str:
        """Localized ``kind: file name`` selector label."""
        return f"{_S.get(key, key)}: {name}"

    def _base_source_label(self) -> str:
        """Original input file name for the raw-channel option."""
        return Path(str(self._plot_path() or "")).name

    def _live_source_label(self) -> str:
        """Best raw file name used by live calculation (raw NC when present)."""
        return Path(str(self._base_load_path() or self._plot_path() or "")).name

    def _live_label_name(self, source: object) -> str:
        """File name a live entry reads: the original for ``live txt``, else the best file."""
        return (
            self._base_source_label()
            if isinstance(source, PlotSource) and source.is_live and source.is_original
            else self._live_source_label()
        )

    def _live_option_label(self, name: str) -> str:
        """Live-entry selector label: ``from source: <name>`` plus the shared bad suffix."""
        suffix = (
            f" ({_S.get(_LIVE_BAD_SHORT.get(key, ''), _S.get('plot.source.bad', 'bad'))})"
            if (key := self._live_is_bad())
            else ""
        )
        return self._source_label("plot.source.live_calc", name) + suffix

    def _raw_nc_source_label(self) -> str:
        """Raw archive name with this probe's group: ``<name>.raw.nc/<group>``."""
        name = Path(str(self._base_load_path() or "")).name
        return f"{name}/{group}" if (group := self._raw_nc_group()) else name

    def _plot_source_options(self) -> dict[object, str]:
        """All discovered sources with localized ``kind: file name`` labels.

        The output entries stay listed even when a source is blocked or known
        bad: the selector is the user's escape hatch, a bad TSV must never hide
        the raw options or itself (the bad one carries a marker instead).
        """
        # Bad entries carry the short cause ("no coefficients", "no data"), never a generic mark.
        # The live-bad suffix lands on both live entries alike: one mark, both pairs.
        live_label = self._live_option_label(self._live_source_label())
        # Raw + live-calc pairs per source file, added simultaneously: the text
        # pair reads the original, the NC pair the covering archive (only when
        # both files exist); a binary original has just its own pair.
        options: dict[object, str] = {
            PlotSource.RAW: self._source_label("plot.source.raw", self._base_source_label()),
        }
        if self._has_raw_nc():
            options[PlotSource.LIVE_TXT] = self._live_option_label(self._base_source_label())
            options[PlotSource.RAW_NC] = self._source_label("plot.source.raw", self._raw_nc_source_label())
        options[PlotSource.LIVE_CALC] = live_label
        options.update(
            {
                source: self._source_label("plot.source.result", source.name)
                + (f" ({self._bad_short(reason)})" if (reason := self._output_is_bad(source)) else "")
                for source in self._plot_output_sources
            }
        )
        options[PlotSource.CUSTOM] = _S.get("plot.source.custom", "other processed file…")
        return options

    def _active_plot_source(self) -> object:
        """Source key passed to the legend (output source object or enum)."""
        if (
            self._plot_source is PlotSource.OUTPUT
            and (source := self._plot_output_source or self._legacy_output_source()) is not None
        ):
            return source
        return self._plot_source or PlotSource.LIVE_CALC

    def _plot_legend_reason(self) -> str:
        """Paragraph-per-source explanation when a source failed or is unavailable."""
        bad = "\n\n".join(d for d in (self._live_bad_detail(), self._output_bad_detail()) if d)
        if bad:
            return bad  # a source that yielded nothing explains itself, naming the source
        if self._plot_output_available:
            return ""
        if (
            self._plot_source is PlotSource.OUTPUT
            or self._plot_output_sources
            or self._run_plot_meta is not None
        ):
            return self._plot_output_reason
        return ""

    def _output_bad_details(self) -> dict[object, str]:
        """Bad sources as ``<kind> plot <name>: <reason>`` keyed by source.

        The wording is the log's, so the message names the source it belongs
        to: the legend shows it over the blank panel area and over that source's
        row in the open selector list.  A fallback to live calculation clears
        the active output but not the bad mark, so the active source joins
        the list even when it is not among the offered outputs.  A live source
        that yields no computed channels joins under its own key the same way.
        """
        sources = list(self._plot_output_sources)
        if (active := self._plot_output_source or self._legacy_output_source()) is not None:
            if active not in sources:
                sources.insert(0, active)
        template = _S.get("plot.source.bad_detail", "Output plot {name}: {reason}")
        details = {
            source: template.format(name=source.name, reason=bad)
            for source in sources
            if (bad := self._output_is_bad(source))
        }
        # Both live entries carry the one mark, each naming its own file.
        details.update(
            {live: detail for live in PlotSource if live.is_live and (detail := self._live_bad_detail(live))}
        )
        return details

    def _output_bad_detail(self) -> str:
        """Every bad output source (see ``_output_bad_details``), one paragraph each."""
        return "\n\n".join(
            detail
            for source, detail in self._output_bad_details().items()
            if not (isinstance(source, PlotSource) and source.is_live)
        )

    # ---- live-calc source that yields nothing (bad like a dead output) --------------------------------

    def _live_is_bad(self) -> str:
        """Why live calculation cannot be plotted | ``""`` (an i18n reason key)."""
        return getattr(self, "_plot_live_bad", "") or ""

    def _live_bad_detail(self, source: object = None) -> str:
        """``Live calculation <name>: <reason>`` for the legend, ``""`` when healthy.

        ``source`` picks the file named (default: the active source — the text
        original for ``live txt``, the best file otherwise).
        """
        if not (key := self._live_is_bad()):
            return ""
        template = _S.get("plot.source.live_bad_detail", "Live calculation {name}: {reason}")
        return template.format(
            name=self._live_label_name(self._plot_source if source is None else source),
            reason=_S.get(key, key),
        )

    def _edited_coefficients(self) -> dict | None:
        """Loaded coefficients overlaid with live sheet edits | ``None`` when nothing changed.

        Cell edits live ahead of the ``_cfg`` baseline until Run write-back;
        the preview calculation must see them (changed leaves + dates +
        corrections triggers), exactly as Run will.
        """
        try:
            base = select_path(getattr(self, "_cfg", {}) or {}, "coefficients") or {}
            flat = self.get_edited_coefs()
            if dates := self.get_edited_dates():  # assign first: a walrus in the value would read unbound
                flat = {**flat, "dates": dates}
            edited = _deep_overlay(base, config.nest_prepare(flat))
            if corrections := ((self.get_edited_full().get("coefficients") or {}).get("corrections")):
                edited = _deep_overlay(edited, {"corrections": corrections})
        except Exception:  # noqa: BLE001 - a failed overlay falls back to the baseline, never breaks paging
            _lf.debug("coef edit overlay failed", exc_info=True)
            return None
        return edited if edited != base else None

    def _live_bad_reason_key(self, data) -> str:
        """i18n reason: defaults-only coefs, or computed channels without finite samples."""
        if channel_names(data, raw=False):
            return "plot.source.live_bad_empty"
        flat = config.flatten_prepare(select_path(getattr(self, "_cfg", {}) or {}, "coefficients") or {})
        return (
            "plot.source.live_bad_no_coefs"
            if config.coefs_are_defaults(flat)
            else "plot.source.live_bad_empty"
        )

    def _note_live_page(self, data) -> None:
        """Mark live calc bad when a preview/settled page yields no computed channels.

        Analogous to ``_mark_output_bad``: warn once, keep the mark (suffix +
        hover reason), and unless the user picked live calc, fall back to the
        raw channels already in the same page.  A healthy page clears the mark
        from any base source — values edited into the sheet since the fallback
        make live calc usable again, and an auto-fallback returns to it.
        """
        if self._plot_source is PlotSource.OUTPUT or data is None or not data.time.size:
            return
        if not channel_names(data, raw=True):
            return  # no raw channels either: not a live-calc verdict
        finite = False
        with suppress(Exception):
            finite = any(
                bool(np.isfinite(np.asarray(data.computed[n], dtype=float)).any())
                for n in channel_names(data, raw=False)
                if n in data.computed
            )
        if finite:
            was_bad = bool(self._plot_live_bad)
            self._plot_live_bad = ""
            if (
                was_bad
                and self._plot_source is not None
                and self._plot_source.is_raw
                and not self._plot_source_user
            ):
                # coefficients arrived: back to this raw entry's own live twin
                self._set_plot_source(self._live_twin_of(self._plot_source), auto=True)
            return
        if self._plot_source is None or not self._plot_source.is_live:
            return  # raw chosen on purpose: empty computed is expected, keep any mark
        reason = self._live_bad_reason_key(data)
        if self._plot_live_bad != reason:
            self._plot_live_bad = reason
            _lf.warning(
                "Live plot {}: {}",
                self._live_label_name(self._plot_source),
                _LIVE_BAD_LOG.get(reason, reason),
            )
        if not self._plot_source_user:
            self._set_plot_source(self._raw_twin_of(self._plot_source), auto=True)

    def _ensure_plot_source(self) -> None:
        """Pick output by default; fall back to live calculation when unavailable.

        Only an untouched view auto-switches, and only to the best source that
        spans this sheet's ``raw.time_ranges`` (within its period/bin): a source
        covering just one edge would replace the base plot with a misleading
        partial one.
        """
        if self._plot_source is PlotSource.RAW_NC and not self._has_raw_nc():
            self._plot_source = PlotSource.RAW  # the raw NC is gone: its twin is the original file
        if self._plot_source is PlotSource.LIVE_TXT and not self._has_raw_nc():
            self._plot_source = PlotSource.LIVE_CALC  # no split pair: live calc is the original itself
        if not self._plot_source_user and self._plot_output_available and self._plot_output_sources:
            covering = next(
                (
                    source
                    for source in self._plot_output_sources
                    if not self._output_is_bad(source) and self._source_covers_cfg(source)
                ),
                None,
            )
            if covering is not None:
                if self._plot_source is not PlotSource.OUTPUT:
                    self._cancel_plot_worker()  # the base read no longer owns the plot
                    self._plot_source = PlotSource.OUTPUT
                if covering is not self._plot_output_source:
                    self._plot_output_source = covering
                    self._plot_output_path = covering.paths[0]
        if self._plot_source is None:
            # A live source already known to yield nothing is never auto-picked.
            self._plot_source = self._raw_fallback_source() if self._live_is_bad() else PlotSource.LIVE_CALC
        if self._plot_source is PlotSource.OUTPUT and not self._plot_source_user and self._output_is_bad():
            self._leave_bad_output()  # a source that yields nothing loses to the base plot
        if (
            self._plot_source is not None
            and self._plot_source.is_live
            and not self._plot_source_user
            and self._live_is_bad()
        ):
            self._set_plot_source(self._raw_twin_of(self._plot_source), auto=True)
        if self._plot_source is PlotSource.OUTPUT:
            if not self._plot_output_available or not self._plot_output_sources:
                self._cancel_output_worker()
                self._clear_output_data()
                self._plot_source = PlotSource.LIVE_CALC
                self._sync_plot_selection(reset=True)
                self._plot_fit_y_pending = True
            elif self._plot_output_source not in self._plot_output_sources:
                self._plot_output_source = self._plot_output_sources[0]
                self._plot_output_path = self._plot_output_source.paths[0]

    def _plot_source_raw(self) -> bool:
        return self._plot_source is not None and self._plot_source.is_raw

    def _plot_visible_data(self):
        """Data backing the selected source (base page until output has channels)."""
        if (
            self._plot_source is PlotSource.OUTPUT
            and self._plot_output_data is not None
            and channel_names(self._plot_output_data, raw=False)
        ):
            return self._plot_output_data
        return self._plot_data

    def _plot_visible_names(self) -> tuple[str, ...]:
        return channel_names(self._plot_visible_data(), raw=self._plot_source_raw())

    def _remember_plot_selection(self) -> None:
        """Keep the checked set under its source so switching back restores it."""
        if self._plot_source is not None:
            self._plot_selected_by_source[self._plot_source] = set(self._plot_selected)

    def _sync_plot_selection(self, names: set[str] | None = None, *, reset: bool = False) -> None:
        """Restore this source's saved set, else its first-two default.

        ``reset`` ignores the current boxes (source switch); otherwise a still
        valid current set wins so a paged reload never changes the user's choice.
        """
        names = set(self._plot_visible_names() if names is None else names)
        valid = self._plot_selected & names
        if valid and not reset:
            self._plot_selected = valid
        else:
            saved = self._plot_selected_by_source.get(self._plot_source, set()) & names
            self._plot_selected = saved or default_selection(
                self._plot_visible_data(), raw=self._plot_source_raw()
            )
        self._remember_plot_selection()

    def _output_window(self, *, fine: bool = False) -> PlotWindow | None:
        """Missing part of the visible window, expressed for the processed-NC loader.

        Only the not-yet-loaded side(s) of the view are requested, with the same
        look-ahead margin as the base plot - panning must not reload the range
        already in memory.  ``fine`` reloads a covered view anyway: a zoom-in
        needs a page at finer resolution than one decimated to ``max_points``.
        ``None`` when the view is fully loaded and no finer page is wanted.
        """
        if self._time_plot is not None and self._time_plot.xlim is not None:
            x0, x1 = (float(v) for v in sorted(self._time_plot.xlim))
            if self._plot_res_spans:
                # The spans know what is loaded and how finely: request only what is
                # really not there - the page-missing side would also re-read regions
                # whose spans are adequate (they are already drawn).
                holes = self._unresolved_at_view((x0, x1))
                span = holes[0] if holes else None
            else:
                span = self._plot_missing_span((x0, x1), self._plot_loaded_xlim())
            if span is None:
                if not (fine or self._view_needs_detail((x0, x1))):
                    return None
                span = (x0, x1)  # the view is covered but drawn too coarsely: reload it finer
            x0, x1 = span
            return PlotWindow(
                time_start=self._epoch_to_iso(x0),
                time_end=self._epoch_to_iso(x1),
                max_points=self._max_points(),
                page_rows=_PAGE_ROWS,
            )
        if self._plot_page is not None and all(self._plot_page.time_bounds):
            return PlotWindow(
                time_start=self._plot_page.time_bounds[0],
                time_end=self._plot_page.time_bounds[-1],
                max_points=self._max_points(),
                page_rows=_PAGE_ROWS,
            )
        if (tr := self._cfg_time_ranges()) is not None:  # nothing drawn yet: the configured view
            return PlotWindow(
                time_start=tr[0], time_end=tr[1], max_points=self._max_points(), page_rows=_PAGE_ROWS
            )
        if (
            (source := self._plot_output_source or self._legacy_output_source()) is not None
            and (bounds := source_time_bounds(source)) is not None
            and bounds.start is not None
        ):
            # Nothing drawn yet and no configured window: start at the source head with
            # one page worth of time (the base pager's first-page analogue) instead of
            # the whole file.  The view then grows as the output pages settle.
            start = float(np.datetime64(bounds.start, "ns").astype("int64") / 1e9)
            stop = start + _PAGE_ROWS * bounds.step_s if bounds.step_s > 0 else None
            if bounds.end is not None:
                end = float(np.datetime64(bounds.end, "ns").astype("int64") / 1e9)
                stop = end if stop is None else min(stop, end)
            return PlotWindow(
                time_start=self._epoch_to_iso(start),
                time_end=None if stop is None else self._epoch_to_iso(stop),
                max_points=self._max_points(),
                page_rows=_PAGE_ROWS,
            )
        return None

    def _clear_output_data(self, reason: str = "") -> None:
        """Drop the persisted output page and its drawn data (logged: it explains a gray view)."""
        if self._plot_output_data is not None or self._plot_output_page is not None:
            _lf.debug("output data cleared: {}", reason or "unspecified")
        self._plot_output_page = None
        self._plot_output_data = None
        self._plot_res_spans = []  # the resolution history described that data
        self._plot_res_spans_by.pop(PlotSource.OUTPUT, None)

    def _cancel_output_worker(self) -> None:
        """Cancel the output page worker and drop its pending request."""
        if (job := self._plot_output_poll_job) is not None:
            self._plot_output_poll_job = None
            with suppress(Exception):
                self.sh.after_cancel(job)
        self._plot_output_cancel.set()
        self._plot_output_loading = False
        self._plot_output_requested = None
        self._plot_output_key = None  # a cancelled load must not suppress the next one
        self._plot_output_token += 1
        self._sync_plot_busy()

    def _legacy_output_source(self) -> OutputSource | None:
        """Synthetic source for old callers/tests that set only ``_plot_output_path``."""
        if self._plot_output_path is None:
            return None
        return OutputSource(
            kind="nc",
            paths=(self._plot_output_path,),
            tbl=(getattr(self._run_plot_meta, "tbl", "") or self._plot_pcid(self._plot_path())),
            bin_s=0,
        )

    def _request_output_page(self, *, fine: bool = False, span=None) -> None:
        """Load one bounded page for the active persisted output source.

        ``fine`` forces a reload of an already covered view (a zoom-in); *span*
        requests an exact hole instead of the missing side of the view.
        """
        if not self._plot_active or self._plot_source is not PlotSource.OUTPUT:
            return
        source = self._plot_output_source or self._legacy_output_source()
        if not self._plot_output_available or source is None or not source.paths:
            return
        window = self._window_for_view(span) if span is not None else self._output_window(fine=fine)
        if window is None:
            _lf.debug("output page: covered, no request (fine={})", fine)
            return
        key = (source.cache_key, window.time_start, window.time_end)
        if key == self._plot_output_key and (
            self._plot_output_loading or self._plot_output_data is not None or key in self._plot_output_done
        ):
            _lf.debug("output page: same window already requested {}..{}", window.time_start, window.time_end)
            return
        if self._plot_output_loading:
            self._plot_output_cancel.set()
            self._plot_output_loading = False
            self._plot_output_token += 1
        self._plot_output_key = key
        self._plot_output_probe = tuple(span) if span is not None else None
        self._plot_output_loading = True
        self._plot_output_requested = window
        self._plot_output_token += 1
        _lf.debug(
            "output page request {}..{} (fine={}, view={}, loaded={})",
            window.time_start,
            window.time_end,
            fine,
            self._fmt_span(self._time_plot.xlim if self._time_plot is not None else None),
            self._fmt_span(self._plot_loaded_xlim()),
        )
        self._sync_plot_busy()
        token = self._plot_output_token
        cancel = threading.Event()
        self._plot_output_cancel = cancel

        def _work() -> None:
            try:
                if cancel.is_set():
                    return

                def _preview(part: PlotPage) -> None:
                    """Hand one cumulative chunk preview to the Tk poll (dropped if stale)."""
                    if not cancel.is_set():
                        self._plot_output_queue.put((token, window, part, True))

                if source.kind == "nc":
                    page = load_processed_plot_page(
                        source.paths[0],
                        source.tbl,
                        window,
                        max_points=window.max_points,
                        cancel=cancel,
                    )
                else:
                    page = load_processed_tsv_page(
                        source.paths,
                        window,
                        max_points=window.max_points,
                        cancel=cancel,
                        on_partial=_preview,
                    )
            except Exception:  # noqa: BLE001 - output failure never hides the base plot
                _lf.exception("Output plot load failed for {}", source.name)
                page = None
            if cancel.is_set():
                return
            self._plot_output_queue.put((token, window, page, False))

        gui_threads.spawn(_work)
        self._schedule_output_poll()

    def _schedule_output_poll(self) -> None:
        if self._plot_output_poll_job is None:
            with suppress(Exception):
                self._plot_output_poll_job = self.sh.after(_VIEW_POLL_MS, self._poll_output_page)

    def _poll_output_page(self) -> None:
        """Apply one output page without ever resetting the base viewport."""
        self._plot_output_poll_job = None
        if not self.sh.winfo_exists():
            return
        try:
            item = self._plot_output_queue.get_nowait()
        except Empty:
            if self._plot_output_loading:
                self._schedule_output_poll()
            return
        while item[3]:  # cumulative previews: the newest supersedes the older ones
            try:
                nxt = self._plot_output_queue.get_nowait()
            except Empty:
                break
            item = nxt
        token, window, page, partial = item
        if token != self._plot_output_token or self._plot_source is not PlotSource.OUTPUT:
            if self._plot_output_loading:
                self._schedule_output_poll()
            return
        if partial:
            # A preview never settles the load: only the visible part grows,
            # throttled like the base previews (the newest one is cumulative).
            if page is not None and page.time.size and self._preview_ready():
                self._apply_partial(page, window, output=True)
                self._plot_preview_last = time.monotonic()
                if self.on_plot_progress is not None and (plan := self._output_chunk_progress(page)):
                    with suppress(Exception):
                        self.on_plot_progress(*plan)
            if self._plot_output_loading:
                self._schedule_output_poll()
            return
        self._plot_output_loading = False
        self._plot_output_requested = None
        self._sync_plot_busy()
        current = self._output_window()
        if current is not None and current != window and self._plot_output_probe is None:
            # A probe answers an exact hole: apply it even though the view still
            # misses more - discarding it loses the only page that ever covered it.
            _lf.debug(
                "output page {}..{} settled short: next {}..{}",
                window.time_start,
                window.time_end,
                current.time_start,
                current.time_end,
            )
            self._request_output_page()
            return
        if page is None:
            self._clear_output_data()
            self._plot_output_reason = (
                f"load failed for {window.time_start}..{window.time_end} - see the traceback"
            )
            self._plot_output_done.add((self._output_source_key(), window.time_start, window.time_end))
            self._render_traces(reset_view=False)
            self._consume_pending_fit_y()
        elif not page.time.size:
            if self._plot_output_probe is not None and self._plot_output_data is not None:
                # A hole probe found nothing: keep what is drawn and stop asking for it
                self._resolve_output_probe(None)
                self._refresh_plot_tint()
                self._plot_output_reason = self._output_empty_reason(window)
                self._consume_pending_fit_y()
                self._top_up_output()  # another hole may still be open
                return
            self._clear_output_data()
            self._mark_output_bad(window, self._output_empty_reason(window))
            self._render_traces(reset_view=False)
            self._consume_pending_fit_y()
        else:
            data = plot_data_from_page(page, self._plot_output_path)
            if data is None or not channel_names(data, raw=False):
                self._clear_output_data()
                self._mark_output_bad(
                    window, "no plottable channels - a wider window will not help, pick another source"
                )
                self._consume_pending_fit_y()
                self._notify_plot_ready()
                return
            self._plot_output_page = page
            old = self._plot_output_data
            merged = merge_pages(
                replace_span(old, data), data, keep=self._plot_keep_xlim(), cap=4 * self._max_points()
            )
            changed = self._plot_data_changed(old, merged)
            self._plot_output_data = merged
            self._note_res_span(page)  # where this page loaded, and how finely
            self._resolve_output_probe(data)
            _lf.debug(
                "output page settled {}: old {} drawn {}",
                self._fmt_span(epoch_pair(data.time)),
                self._fmt_span(epoch_pair(old.time) if old is not None and old.time.size else None),
                self._fmt_span(epoch_pair(merged.time)),
            )
            self._plot_output_reason = ""
            selection = set(self._plot_selected)
            self._sync_plot_selection()
            self._refresh_plot_tint()  # the finer page settled: re-tint only what is still missing
            if changed or self._plot_selected != selection:
                self._render_traces(reset_view=False)
            self._consume_pending_fit_y()
            # The rest of the view still has no data: ask for it now.  Coverage comes
            # from every recorded span (a single side-loaded page makes the other side
            # look missing forever: the ping-pong), and the same hole is asked only
            # once until the next gesture.
            self._top_up_output()

    def _output_source_key(self) -> str:
        """Cache key of the active output source (``""`` when none)."""
        source = self._plot_output_source or self._legacy_output_source()
        return "" if source is None or not source.paths else str(source.cache_key)

    def _bad_short(self, reason: str) -> str:
        """Short selector suffix for a bad source: the cause, not a generic mark."""
        if reason.startswith("no processed data"):
            return _S.get("plot.source.bad_short_no_data", "no data")
        if reason.startswith("no plottable channels"):
            return _S.get("plot.source.bad_short_no_channels", "no channels")
        return reason.partition(" - ")[0].strip() or _S.get("plot.source.bad", "bad")

    def _output_is_bad(self, source: OutputSource | None = None) -> str:
        """Why *source* (default: the active output) cannot be plotted | ``""``."""
        source = source or self._plot_output_source or self._legacy_output_source()
        if source is None or not source.paths:
            return ""
        return self._plot_output_bad.get(str(source.cache_key), "")

    def _output_empty_reason(self, window: PlotWindow) -> str:
        """Why an output page is empty: the window, the source's range, and what can be done.

        The facts only - the window yielded no rows and the source's head/tail
        span is what it is; naming a "hole" or promising that panning helps
        would guess about rows nobody has seen.
        """
        span = f"{window.time_start}..{window.time_end}"
        source = self._plot_output_source or self._legacy_output_source()
        bounds = source_time_bounds(source) if source is not None and source.paths else None
        if bounds is None or bounds.start is None or bounds.end is None:
            return f"no processed data in {span}"
        d0, d1 = (np.datetime_as_string(v, unit="s") for v in (bounds.start, bounds.end))
        w0, w1 = (np.datetime64(v, "ns") for v in (window.time_start, window.time_end))
        if w1 < bounds.start or w0 > bounds.end:
            return (
                f"no processed data in {span} - source holds {d0}..{d1}: widen the window or reset the view"
            )
        if bounds.covers(window.time_start, window.time_end):
            return f"no processed data in {span} - source holds {d0}..{d1}: pick another source or widen"
        return f"no processed data in {span} - that spans all of {d0}..{d1}: pick another source"

    def _mark_output_bad(self, window: PlotWindow, reason: str) -> None:
        """Remember that the active output yields nothing: warn once and leave it for a better source.

        The empty span is recorded too, so the same window is not asked again in a
        loop until the next gesture or a manual source pick.
        """
        self._plot_output_reason = reason
        key = self._output_source_key()
        self._plot_output_done.add((key, window.time_start, window.time_end))
        source = self._plot_output_source or self._legacy_output_source()
        if key and self._plot_output_bad.get(key) != reason:
            self._plot_output_bad[key] = reason
            _lf.warning("Output plot {}: {}", source.name, reason)
        self._leave_bad_output()

    def _leave_bad_output(self) -> None:
        """Switch away from an output that yields nothing, unless the user picked it."""
        if self._plot_source_user or self._plot_source is not PlotSource.OUTPUT:
            return
        better = next((s for s in self._plot_output_sources if not self._output_is_bad(s)), None)
        if better is not None and better is not self._plot_output_source:
            self._plot_output_source, self._plot_output_path = better, better.paths[0]
            self._request_output_page()
            return
        # No usable output left: the base plot is the best available source.
        self._set_plot_source(PlotSource.LIVE_CALC, auto=True)

    def _top_up_output(self) -> None:
        """Ask for the first hole of the view at the needed resolution, once per hole.

        The hole is requested exactly: a page whose row estimate starts late
        leaves a sliver no side request would ever ask for again.  The same hole
        is not asked twice - a probe that finds nothing marks it exhausted.
        """
        view = getattr(self._time_plot, "xlim", None)
        if view is None or not (holes := self._unresolved_at_view(tuple(sorted(view)))):
            return
        if holes[0] == self._plot_verified_at:
            return
        self._plot_verified_at = holes[0]
        _lf.debug("output top-up: hole {} after {}", self._fmt_span(holes[0]), self._fmt_span(view))
        self._request_output_page(span=holes[0])

    def _sync_output_after_base(self) -> None:
        """Refresh output traces for the newly applied base window."""
        self._recompute_output_state()
        self._ensure_plot_source()
        if self._plot_source is PlotSource.OUTPUT:
            self._request_output_page()
        self._notify_plot_ready()

    def _open_custom_plot_source(self) -> None:
        """Pick one processed NC/TSV file; NC is restricted to the current probe."""
        path = filedialog.askopenfilename(
            parent=getattr(self._time_plot, "cv", None),
            title=_S.get("plot.source.custom_title", "Open processed source"),
            filetypes=[
                (
                    _S.get("plot.source.custom_filter", "Processed NC/TSV"),
                    "*.nc *.h5 *.hdf5 *.tsv",
                )
            ],
        )
        if not path:
            self._notify_plot_ready()
            return
        pcid = getattr(self._run_plot_meta, "tbl", "") or self._plot_pcid(self._plot_path())
        source = source_from_path(Path(path), pcid)
        if source is None:
            _lf.warning("No group for probe {} in custom plot source {}", pcid, path)
            self._notify_plot_ready()
            return
        self._plot_custom_sources = tuple(dict.fromkeys((*self._plot_custom_sources, source)))
        self._recompute_output_state()
        self._cancel_plot_worker()  # the base read no longer owns the plot
        self._plot_source = PlotSource.OUTPUT
        self._plot_output_source = source
        self._plot_output_path = source.paths[0]
        self._plot_source_user = True
        self._ensure_plot_source()
        self._sync_plot_selection(reset=True)
        if self._plot_source is PlotSource.OUTPUT:
            self._request_output_page()
            self._plot_fit_y_pending = self._plot_output_loading
        self._ensure_time_plot(fit_y=not self._plot_fit_y_pending)
        self._notify_plot_ready()

    def _set_plot_source(
        self, source: PlotSource | OutputSource, *, propagate: bool = True, auto: bool = False
    ) -> None:
        """Switch raw / live-calc / any persisted output while keeping the view.

        ``propagate`` announces the final state to the app, which copies it to
        the other tabs where showing it needs no read (``_adopt_plot_state``).
        ``auto`` is the fallback from an output that yields nothing: it never
        marks the choice as the user's and never collapses the metadata.
        """
        if not auto:
            self._plot_action()
        if source is PlotSource.CUSTOM:
            self._open_custom_plot_source()
            return
        active_output = source if isinstance(source, OutputSource) else self._plot_output_source
        mode = PlotSource.OUTPUT if isinstance(source, OutputSource) else PlotSource(source)
        if not auto and mode.is_live:
            self._plot_live_bad = ""  # a manual pick retries live calc (re-marked if still empty)
        if mode is PlotSource.OUTPUT:
            if not self._plot_output_available:
                return
            if active_output is None:
                active_output = (
                    self._plot_output_sources[0]
                    if self._plot_output_sources
                    else self._legacy_output_source()
                )
            if active_output is None:
                return
            if self._plot_source is PlotSource.OUTPUT and active_output is self._plot_output_source:
                return
        elif mode is self._plot_source:
            return
        self._remember_plot_selection()
        if self._plot_source is PlotSource.OUTPUT:
            self._cancel_output_worker()
            self._clear_output_data()
        elif mode is PlotSource.OUTPUT:
            self._cancel_plot_worker()  # the base read no longer owns the plot
        elif (
            self._plot_loading
            and self._plot_request_path
            and str(self._load_path_for(mode)) != self._plot_request_path
        ):
            # Raw (text) <-> raw NC switch mid-load: the in-flight page is the other
            # file and must never land under the new label (same-window dedup below
            # would otherwise keep it).
            self._cancel_plot_worker()
        self._plot_source = mode
        self._plot_output_source = active_output if mode is PlotSource.OUTPUT else None
        self._plot_output_path = self._plot_output_source.paths[0] if self._plot_output_source else None
        if not auto:
            self._plot_source_user = True
            self._plot_output_done.clear()  # a manual pick retries what settled empty
            if active_output is not None:
                self._plot_output_bad.pop(str(active_output.cache_key), None)
        self._sync_plot_selection(reset=True)  # each source has its own first-two default
        if mode is PlotSource.OUTPUT:
            self._request_output_page()
            pending = self._plot_output_loading
        elif (
            self._time_plot is not None
            and self._time_plot.xlim is not None
            and (window := self._window_for_view(self._time_plot.xlim)) is not None
        ):
            self._request_page(window, reset_view=False)
            pending = self._plot_loading
        elif auto and self._plot_path() and (window := self._initial_window(self._plot_path())) is not None:
            # Auto fallback with no canvas yet (the dead output never drew): load the base page.
            self._request_page(window, reset_view=True)
            pending = self._plot_loading
        else:
            pending = False
        # Defer the fit to the page that will settle X/clamp; fit now only when no load runs.
        self._plot_fit_y_pending = pending
        self._ensure_time_plot(fit_y=not pending)
        self._notify_plot_ready()
        if propagate:
            self._notify_plot_source()

    def _notify_plot_source(self) -> None:
        """Announce the legend state so the app can copy it to tabs that need no read."""
        if self.on_plot_source is not None:
            with suppress(Exception):
                self.on_plot_source(self._plot_source, set(self._plot_selected))

    def _adopt_plot_state(self, source, selected: set[str]) -> None:
        """Copy another tab's legend state where showing it needs no file read here.

        Base sources over the same file share the loaded base page (raw and
        computed channels come from one ``PlotPage``), so a tab holding that
        file's page can switch among them instantly; the text original and the
        raw NC are different files, so neither adopts the other's page.  An
        output is adopted only when this tab already shows that very source.
        The channel boxes are plain state and always copied: with no page loaded
        they are intersected when the next page arrives, so a box checked in one
        tab is still checked after a tab switch that unloaded that plot.
        """
        if self._adopt_plot_source(source):
            self._plot_selected = set(selected)
            self._sync_plot_selection()  # names the adopted source does not offer are dropped
        else:
            names = set(self._plot_visible_names())
            if names:
                compatible = set(selected) & names
                if not compatible:
                    return
                self._plot_selected = compatible
            else:
                # Nothing loaded to filter against: keep the full set, the next
                # applied page intersects it with the channels it offers.
                self._plot_selected = set(selected)
            self._remember_plot_selection()
        self._ensure_time_plot(fit_y=True)
        self._notify_plot_ready()

    def _adopt_plot_source(self, source) -> bool:
        """Switch to *source* when its data is already here; the copy never reads."""
        if isinstance(source, OutputSource):
            if self._plot_output_data is None:
                return False  # no output page in memory: adopting would read the file
            if self._plot_output_source != source:
                return False  # another result file: never switch it in from a copy
            self._plot_source = PlotSource.OUTPUT
        elif isinstance(source, PlotSource) and (source.is_raw or source.is_live):
            if self._plot_data is None:
                return False  # no base page in memory: adopting would read the file
            loaded = Path(str(getattr(self._plot_data, "path", "") or ""))
            wanted = self._load_path_for(source)
            if wanted and loaded.name and loaded != Path(str(wanted)):
                return False  # the held page is the other file (text vs raw NC): never relabel it
            if isinstance(source, PlotSource) and source.is_live and self._live_is_bad():
                return False  # this tab knows live calc yields nothing here
            self._plot_source = source
        else:
            return False
        self._plot_source_user = True
        return True

    def _plot_pcid(self, path: str | Path) -> str:
        stem = getattr(self, "_page_stem", "") or Path(str(path)).stem
        try:
            return str(tcm_format.to_pcid_from_name(tcm_format.stem_to_pcid(stem)))
        except Exception as exc:  # noqa: BLE001 - unparsable stem: coefs resolve may still work
            _lf.debug("cannot derive pcid from {}: {}", stem, exc)
            return ""

    def _max_points(self) -> int:
        width = int(getattr(getattr(self, "_time_plot", None), "width", 0) or 1000)
        return max(_MIN_POINTS, width * 4)

    def _cfg_time_ranges(self) -> tuple[str, str] | None:
        ranges = [str(v) for v in (self._cfg_input().get("time_ranges") or []) if v]
        return (ranges[0], ranges[-1]) if len(ranges) >= 2 else None

    def _cfg_time_ranges_epoch(self) -> tuple[float, float] | None:
        """Configured ``raw.time_ranges`` window as canvas epoch seconds, or ``None``.

        Reads the **live** sheet cells (``_sheet_time_ranges``), not the
        committed ``_cfg``: picks/cell edits land in the cells first, so the
        menu jump must target what the user just set, not the on-disk window.
        """
        ranges = [str(v) for v in self._sheet_time_ranges() if v and str(v).strip()]
        if len(ranges) < 2:
            return None
        try:
            lo, hi = (float(np.datetime64(v, "ns").astype("int64") / 1e9) for v in (ranges[0], ranges[-1]))
        except (TypeError, ValueError):
            return None
        return (min(lo, hi), max(lo, hi)) if np.isfinite(lo + hi) and lo != hi else None

    def _source_covers_cfg(self, source: OutputSource) -> bool:
        """True when *source* spans ``raw.time_ranges`` within its period/bin.

        A missing bound or a partial overlap is not coverage: the automatic
        switch must never replace a fuller base plot with a narrower output.
        """
        tr = self._cfg_time_ranges()
        if tr is None:
            return source_time_bounds(source) is not None  # nothing to cover, but it must be readable
        bounds = source_time_bounds(source)
        return bounds is not None and bounds.covers(
            tr[0], tr[1], tol_s=max(bounds.step_s, float(source.bin_s or 0))
        )

    @staticmethod
    def _is_text(path: str | Path) -> bool:
        src = Path(str(path))
        # Row addressing is per file; globs/directories use the time-streamed path.
        return src.is_file() and src.suffix.lower() in _constants.EXT_CSV

    @staticmethod
    def _epoch_to_iso(seconds: float) -> str:
        """Canvas epoch seconds → ISO-8601 seconds text (plain ``str``, never ``np.str_``)."""
        return np.datetime_as_string(np.datetime64(int(float(seconds) * 1e9), "ns"), unit="s").tolist()

    def _fmt_span(self, span) -> str:
        """Epoch span for logs as ``start..end`` calendar time, ``none`` when empty."""
        return "none" if span is None else "..".join(self._epoch_to_iso(v) for v in span)

    def _apply_burst_density(self, row_map) -> None:
        """Burst mode: rows live only in ``burst_dt`` of every ``bursts_t`` ⇒ use active time.

        Metadata carries ``burst_dt``/``bursts_t`` (11-array positions 8/9).  The
        map then interpolates in active seconds (gaps of ``bursts_t - burst_dt``
        subtracted), so a zoom inside a burst is not estimated as a couple of rows.
        """
        md = getattr(self, "_metadata", None)
        bursts = None
        if isinstance(md, (list, tuple)) and len(md) >= 10:
            try:
                burst_dt, bursts_t = float(md[8]), float(md[9])
            except (TypeError, ValueError):
                pass  # placeholder ("?") or absent
            else:
                if bursts_t > 0 and 0 < burst_dt < bursts_t:
                    bursts = (bursts_t, burst_dt)
        row_map.set_active_time(
            (lambda seconds: dpf.burst_active_seconds(seconds, *bursts)) if bursts else None
        )

    def _initial_window(self, path: str | Path) -> PlotWindow:
        """First page (CSV) or configured/full lazy range (NC/HDF5)."""
        cfg_in = self._cfg_input()
        tr = self._cfg_time_ranges()
        max_points = self._max_points()
        if not self._is_text(self._active_load_path() or path):
            return PlotWindow(
                time_start=tr[0] if tr else None,
                time_end=tr[1] if tr else None,
                max_points=max_points,
                page_rows=_PAGE_ROWS,
            )

        # Seed from the widest known edges (union), not the generated-config window.
        pair = tuple(self._epoch_to_iso(v) for v in ext) if (ext := self._full_plot_xlim()) else None
        row_map = get_row_time_map(path)
        self._apply_burst_density(row_map)
        total = estimate_total_rows(path, cfg_in.get("skiprows", 0))
        self._plot_total_rows = total
        if row_map.is_empty and pair and _ordered_edge(pair):
            row_map.seed(*pair, total)  # a stale/inverted scan edge must not poison the map
        row_offset, row_count = 0, min(_PAGE_ROWS, max(max_points, total))
        if tr and (span := row_map.rows_for_span(tr[0], tr[1])) and span[1] - span[0] >= 2:
            row_offset = span[0]
            row_count = min(_PAGE_ROWS, max(max_points, span[1] - span[0]))
        preroll = min(int(_PAGE_ROWS * _PREROLL_FRACTION), row_offset)
        row_count = max(1, min(row_count, _PAGE_ROWS - preroll))
        return PlotWindow(
            time_start=tr[0] if tr else None,
            time_end=tr[1] if tr else None,
            max_points=max_points,
            page_rows=_PAGE_ROWS,
            row_offset=row_offset,
            row_count=row_count,
            preroll_rows=preroll,
        )

    @staticmethod
    def _same_plot_view(a: PlotWindow | None, b: PlotWindow | None) -> bool:
        """Same content request; the display budget may differ with canvas width."""
        fields = ("time_start", "time_end", "page_rows", "anchor", "row_offset", "row_count", "preroll_rows")
        return a is not None and b is not None and all(getattr(a, f) == getattr(b, f) for f in fields)

    @staticmethod
    def _same_plot_time(a: PlotWindow | None, b: PlotWindow | None) -> bool:
        """Same time range requested: row addressing and budget are read optimizations, not content.

        A rebuild or a second entry point can ask for the very same range with a
        different row slice; restarting the read for it only re-reads the file.
        Row-only windows (no time range) are not the same request.
        """
        return (
            a is not None
            and b is not None
            and a.time_start is not None
            and a.time_end is not None
            and (a.time_start, a.time_end) == (b.time_start, b.time_end)
        )

    def _request_page(self, window: PlotWindow, *, reset_view: bool = False) -> None:
        """Start one paged load, cancelling any older in-flight window."""
        if self._plot_run_active or window is None:
            return
        if self._plot_source is PlotSource.OUTPUT and self._plot_output_available:
            # The output owns the plot: a corrective retry or a flushed target must
            # never resurrect a parallel base read after the automatic switch.
            return
        if self._plot_loading:
            if self._same_plot_view(window, self._plot_requested_window) or self._same_plot_time(
                window, self._plot_requested_window
            ):
                return
            self._plot_cancel.set()
            self._plot_loading = False
            self._plot_token += 1
        path = self._plot_path()
        if not path:
            self._sync_plot_busy()
            return
        load_path = self._active_load_path() or path
        self._plot_request_path = str(load_path)
        # A GUI preview must never snap timestamps or write diagnostics/@-files:
        # the read overrides ride on the unified config's raw section.
        raw_cfg = self._cfg_input()
        tc = {**(raw_cfg.get("time_correction") or {}), "mode": config.TimeCorrectionMode.OFF}
        read = {**raw_cfg, "b_correct_raw": False, "time_correction": tc}
        cfg_run = {
            **(getattr(self, "_cfg", {}) or {}),
            "raw": read,
        }
        # Uncommitted coefficient edits (tksheet cells ahead of the baseline)
        # drive the preview calculation, exactly as they will on Run write-back.
        if (edited := self._edited_coefficients()) is not None:
            cfg_run = {**cfg_run, "coefficients": edited}
        pcid = self._plot_pcid(path)
        text_type = pcid[:1] or read.get("text_type") or "i"
        tbl = tcm_format.pcid_to_raw_name(pcid) if pcid else ""
        self._plot_loading = True
        self._plot_touch = time.monotonic()  # a fresh request restarts the stall window
        self._plot_requested_window = window
        self._plot_token += 1
        token = self._plot_token
        cancel = threading.Event()
        self._plot_cancel = cancel
        self._sync_plot_busy()

        def _work() -> None:
            def _preview(part: PlotPage) -> None:
                """Hand one cumulative chunk preview to the Tk poll (dropped if stale)."""
                if not cancel.is_set():
                    self._plot_queue.put((token, window, False, part, None, True))

            try:
                if cancel.is_set():
                    return
                where = (
                    f"row {window.row_offset}"
                    if window.row_offset is not None
                    else f"{window.time_start}..{window.time_end}"
                )
                # A page read is a consequence, not a section: the controlling
                # gesture/decision is the section, this is its plain detail line.
                _lf.info("load page at {}", where)
                prepared, matrix = prepare_plot_coefs(
                    load_path, cfg_run, pcid=pcid, text_type=text_type, tbl=tbl
                )
                if cancel.is_set():
                    return
                signature = processing_signature(prepared, matrix, cfg_run)
                page = self._load_page_with_io_retry(
                    load_path,
                    cfg_run,
                    window,
                    pcid=pcid,
                    text_type=text_type,
                    tbl=tbl,
                    prepared_coefs=prepared,
                    coef_zeroing_matrix=matrix,
                    cancel=cancel,
                    on_partial=_preview,
                )
            except MemoryError:  # a real OOM: pandas internals in a traceback add nothing
                self._plot_errors[token] = (
                    f"plot page failed for {Path(str(load_path)).name}: not enough memory - reduce the page rows"
                )
                page, signature = None, None
            except Exception as exc:  # noqa: BLE001 - a bad page hides the plot, never the sheet
                # The traceback goes to the file log here; the poll re-logs a one-line ERROR on the
                # Tk thread so the failure is visible in App._log even if this thread dies after.
                _lf.exception("plot page failed for {}", Path(str(load_path)).name)
                self._plot_errors[token] = (
                    f"plot page failed for {Path(str(load_path)).name}: {type(exc).__name__}: {exc}"
                )
                page, signature = None, None
            if cancel.is_set():
                return
            self._plot_queue.put((token, window, reset_view, page, signature, False))

        gui_threads.spawn(_work)
        self._schedule_plot_poll()

    def _load_page_with_io_retry(self, load_path, cfg, window, *, cancel: threading.Event, **kwargs):
        """Load one plot page, retrying transient drive/handle IO failures (Errno 22, sharing violation).

        Concurrent loads of one big CSV can contend on the drive or its staging file; a blip must
        not blank the plot.  A user gesture (``cancel`` set) ends the retries immediately.
        """
        for attempt in range(_PLOT_IO_RETRIES + 1):
            try:
                return load_plot_page(load_path, cfg, window, **kwargs)
            except OSError as exc:
                if not recovery.is_recoverable_io(exc) or cancel.is_set() or attempt == _PLOT_IO_RETRIES:
                    raise
                delay = _PLOT_IO_RETRY_DELAYS_S[min(attempt, len(_PLOT_IO_RETRY_DELAYS_S) - 1)]
                _lf.warning("plot page IO retry {}/{} in {} s: {}", attempt + 1, _PLOT_IO_RETRIES, delay, exc)
                if cancel.wait(delay):
                    raise

    def _schedule_plot_poll(self) -> None:
        if self._plot_poll_job is None:
            with suppress(Exception):
                self._plot_poll_job = self.sh.after(_VIEW_POLL_MS, self._poll_plot_load)

    def _preview_ready(self) -> bool:
        """Time throttle for preview renders: one per `_PREVIEW_MIN_INTERVAL_S`.

        Previews are cumulative, so a skipped one is not lost - the next carries
        its data - while each render blocks the Tk thread for the whole canvas.
        The stamp is set after the render, so a slow render also spaces the next.
        """
        return time.monotonic() - self._plot_preview_last >= _PREVIEW_MIN_INTERVAL_S

    def _poll_plot_load(self) -> None:
        """Apply only the latest completed page; stale results are discarded.

        Chunk previews are cumulative, so a poll drains the queue and keeps only
        the newest preview (or the first settled page behind them): one render
        per poll instead of one per queued chunk.
        """
        self._plot_poll_job = None
        if not self.sh.winfo_exists():
            return
        if self._plot_loading and time.monotonic() - self._plot_touch > _PLOT_STALL_S:
            # A worker that never reports back must not pin the indicator forever.
            _lf.error(
                "plot page: no result for {} s for {} - clearing the busy state"
                " (the load may still be running in the background)",
                int(_PLOT_STALL_S),
                Path(str(self._plot_path() or "?")).name,
            )
            self._plot_loading = False
            self._plot_held_item = None
            self._sync_plot_busy()
        if (held := self._plot_held_item) is not None:
            if self._plot_interacting():  # the drag still frames the view: keep the page back
                self._schedule_plot_poll()
                return
            self._plot_held_item = None
            item = held
        else:
            try:
                item = self._plot_queue.get_nowait()
            except Empty:
                if self._plot_loading:
                    self._schedule_plot_poll()
                return
            while item[5]:  # a preview: a newer one supersedes it
                try:
                    nxt = self._plot_queue.get_nowait()
                except Empty:
                    break
                item = nxt
        token, requested, reset_view, page, signature, partial = item
        self._plot_touch = time.monotonic()  # the load is alive: a result just arrived
        if not partial and self._plot_interacting():
            # Never repaint (or follow data) under a drag: the box maps onto its press-time view.
            _lf.debug("plot page: held until the drag ends")
            self._plot_held_item = item
            self._schedule_plot_poll()
            return
        if partial:
            # A chunk preview never settles the load: keep busy state and the
            # final page pending; only the visible part grows.  Renders are
            # throttled: the newest preview supersedes what a skip would show.
            if token == self._plot_token and not self._plot_run_active and page is not None:
                self._update_row_map(page)  # anchors refine the plan for the next zoom
                if not self._plot_interacting() and self._preview_ready():
                    self._apply_partial(page, requested)
                    self._plot_preview_last = time.monotonic()
                    if self.on_plot_progress is not None and (
                        plan := self._plot_chunk_progress(page, requested)
                    ):
                        with suppress(Exception):
                            self.on_plot_progress(*plan)
            if self._plot_loading:
                self._schedule_plot_poll()
            return
        if self._plot_run_active:
            self._plot_errors.pop(token, None)  # superseded by the run ⇒ its failure is not news
            self._plot_loading = False
            self._sync_plot_busy()
            return
        if token != self._plot_token:
            self._plot_errors.pop(token, None)  # a newer request superseded this load (and its failure)
            if self._plot_target_window is not None:
                self._flush_plot_request()
            if self._plot_loading:
                # The newest request's result may already be queued: keep polling even
                # when the flush above was a no-op (its window was already in flight).
                self._schedule_plot_poll()
            return
        self._plot_loading = False
        self._sync_plot_busy()
        if page is None or not page.time.size:
            if (err := self._plot_errors.pop(token, None)) is not None:
                _lf.error("{}", err)  # the worker's failure, surfaced on the Tk thread (App._log)
            if self._plot_target_window is not None and not self._same_plot_view(
                self._plot_target_window, requested
            ):
                self._flush_plot_request()
            elif page is not None and not self._plot_retry_used:
                # A transient empty read (file still being written) must not leave
                # the plot blank forever: retry the same window exactly once.
                self._plot_retry_used = True
                self._request_page(requested, reset_view=reset_view)
            else:
                self._plot_target_window = None
                self._plot_requested_window = None
            return
        if self._plot_target_window is not None and not self._same_plot_view(
            requested, self._plot_target_window
        ):
            # The user moved again while this page loaded: never show it.
            self._flush_plot_request()
            return
        self._plot_window = requested
        self._plot_requested_window = None
        self._plot_target_window = None
        self._plot_page = page
        self._update_row_map(page)
        # A late page must not clamp or reset a view the user moved, or is still
        # framing with a gesture: the drag maps its box onto the press-time view.
        # A view the user set (follow-data off) is never clamped or reset by a late page.
        busy = self._plot_view_dirty or self._plot_interacting() or not self._plot_follow_data
        # A view-preserving correction (stream the exact time range) may follow a
        # gesture; only row moves/clamps are suppressed while the view is fresh.
        corrective = self._corrective_window(page, requested, move=not busy)
        keep_view = busy
        self._plot_view_dirty = False
        self._apply_page(
            page,
            reset_view=(reset_view or (corrective is not None and corrective.row_offset is not None))
            and not keep_view,
            signature=signature,
            consume_fit=corrective is None,
        )
        if corrective is not None:
            self._request_page(corrective, reset_view=corrective.row_offset is not None)
        else:
            self._request_missing_after_page()  # the rest of the view still shows gray

    def _update_row_map(self, page) -> None:
        row_map = get_row_time_map(self._plot_path())
        if page.row_offset is not None:
            rows = page.filled_rows or page.row_count
            t0, t1 = (t or None for t in page.time_bounds)  # the ("", "") sentinel is "unknown"
            row_map.update(page.row_offset, rows, t0, t1)
        for row, t in getattr(page, "anchors", ()):
            row_map.anchor(row, t)

    @staticmethod
    def _requested_ns(window: PlotWindow) -> tuple[np.datetime64, np.datetime64] | None:
        if not (window.time_start and window.time_end):
            return None
        return np.datetime64(window.time_start, "ns"), np.datetime64(window.time_end, "ns")

    def _corrective_window(self, page, requested: PlotWindow, *, move: bool = True) -> PlotWindow | None:
        """One bounded retry when the row estimate was wrong for the view.

        - loaded slice entirely on one side: move the row window there (only
          with *move*: a fresh gesture view must not be shifted);
        - page inside the view but far too narrow and row-limited: the map
          underestimated the density, so stream the exact time range instead
          (a time-streamed page also refines the map for the next zoom);
        - genuine partial overlap: clamp the view, no retry.

        :param move: allow view-changing corrections (row moves and clamps).
        """
        if page.row_offset is None or self._plot_retry_used:
            return None
        span = self._requested_ns(requested)
        if span is None or not (page.time_bounds[0] and page.time_bounds[-1]):
            return None
        want0, want1 = span
        got0, got1 = (np.datetime64(v, "ns") for v in page.time_bounds)
        loaded_rows = page.filled_rows or page.row_count or _PAGE_ROWS
        if got1 < want0 or got0 > want1:  # loaded entirely on one side of the view
            if not move:
                # Never shift a fresh gesture view - but stream its exact range instead:
                # the row estimate was wrong and the page refined the map for this retry.
                self._plot_retry_used = True
                return replace(requested, row_offset=None, row_count=None, preroll_rows=0)
            new_offset = (
                page.row_offset + loaded_rows
                if got1 < want0  # loaded too early → move forward
                else max(0, page.row_offset - (page.row_count or _PAGE_ROWS))  # too late → move back
            )
        else:
            if want0 <= got0 and got1 <= want1:
                # The page is inside the view: never clamp it.
                row_limited = (page.filled_rows or 0) >= (page.row_count or 0) > 0
                if row_limited and (got1 - got0) * 2 < (want1 - want0):
                    _lf.info(
                        "plot page: loading requested ({} of {})",
                        _fmt_dur(got1 - got0),
                        _fmt_dur(want1 - want0),
                    )
                    self._plot_retry_used = True
                    return replace(requested, row_offset=None, row_count=None, preroll_rows=0)
                return None
            if not move:
                return None
            self._clamp_view_to_page(page)  # genuine partial overlap: clamp, no retry
            return None
        self._clamp_view_to_page(page)
        self._plot_retry_used = True
        return replace(
            requested,
            row_offset=new_offset,
            row_count=requested.row_count or _PAGE_ROWS,
        )

    def _clamp_view_to_page(self, page) -> None:
        if self._time_plot is None or (db := _bounds_epoch(page.time_bounds)) is None:
            return
        self._plot_applying_view = True
        try:
            with suppress(Exception):
                self._time_plot.set_limits(xlim=db)
        finally:
            self._plot_applying_view = False

    def _request_missing_after_page(self) -> None:
        """Top up whatever the view still shows as not loaded after a page settled.

        Coverage comes from every span recorded since the last gesture
        (``_unresolved_at_view``), never from the last page alone: two adjacent
        pages that each cover one side of the view made the other side look
        missing forever (the ping-pong).  The same hole is asked once - a span
        that produced no data must not be asked again - until a gesture
        restarts the chain.
        """
        tp = self._time_plot
        if getattr(tp, "xlim", None) is None or self._plot_loading or self._plot_interacting():
            return
        if self._plot_source is PlotSource.OUTPUT:
            self._request_output_page()
            return
        view = tuple(sorted(tp.xlim))
        if not (holes := self._unresolved_at_view(view)):
            return
        hole = holes[0]
        if hole == self._plot_verified_at:
            _lf.debug("plot top-up: no progress at {}", self._fmt_span(hole))
            return
        x0, x1 = view
        w = x1 - x0
        if holes[0][0] <= x0 + 1e-6 * w and holes[-1][1] >= x1 - 1e-6 * w:
            # Both sides missing (a jump or zoom-out): one page around the whole
            # view instead of two side reads.
            span = x0 - 0.5 * w, x1 + 0.5 * w
        else:  # one side: pad by a quarter view each way so a small drag is not a sliver read
            pad = 0.25 * w
            span = hole[0] - pad, hole[1] + pad
        if (loadable := self._plot_loadable_span(span)) is None:
            return
        if (window := self._window_for_view(loadable)) is None:
            return
        self._plot_verified_at = hole
        _lf.debug("plot page: topping up the not-loaded spans of the view")
        self._request_page(window, reset_view=False)

    @staticmethod
    def _plot_data_changed(old, new) -> bool:
        """True when *new* would visibly change the drawn page.

        Paging previews and the settled page they lead to share ends and size;
        a full canvas redraw of identical lines is pure latency.
        """
        return (
            old is None
            or not old.time.size
            or new.time.size != old.time.size
            or new.time[0] != old.time[0]
            or new.time[-1] != old.time[-1]
        )

    def _apply_partial(self, page, window: PlotWindow, *, output: bool = False) -> None:
        """Show a cumulative chunk preview: grow X with the data, shade only a wider view.

        One path for base CSV and persisted-output previews (*output*): the same
        merge, follow and render rules, only the data holder and its file differ.
        """
        data = plot_data_from_page(page, self._plot_output_path if output else self._requested_load_path())
        if data is None or not data.time.size:
            return
        if not output and self._plot_source is PlotSource.OUTPUT:
            # The output page owns the display: a base preview must never move its
            # view or repaint it with base data (the output poll handles its own).
            return
        # A preview is cumulative for this request: it supersedes the older preview
        # instead of being unioned with it (merging differently-decimated copies used
        # to blow past the cap and blank the middle of the view).  Settled pages
        # still merge in _apply_page/_poll_output_page so a sparse page never erases
        # drawn data.
        old = self._plot_output_data if output else self._plot_data
        if old is not None and Path(str(old.path)) != Path(str(data.path)):
            old = None  # a different file (text <-> raw NC): its preview replaces, never merges
        if not self._plot_data_changed(old, data):
            return  # the preview added nothing new: a render would redraw identical lines
        tp = self._time_plot
        xlim = getattr(tp, "xlim", None) if tp is not None else None
        if (
            xlim is not None
            and not self._plot_follow_data
            and count_within(data, xlim) <= count_within(old, xlim)
        ):
            # The streamed chunk adds no sample inside the view (it may even be a new
            # request starting sparser): repainting would only lose detail on screen.
            return
        # A new request's previews start from its first chunk: never let them erase the
        # span already drawn.  The bounded merge keeps the union (pruned to the view,
        # extrema-preserving cap), so each chunk only refines and extends the picture.
        merged = merge_pages(old, data, keep=xlim, cap=4 * self._max_points())
        self._recede_plot_stale(page)  # the reload tint follows the covered part
        if output:
            self._plot_output_data = merged
        else:
            self._plot_data = merged
            self._recompute_output_state()  # output sources may appear with the base page
        self._ensure_plot_source()
        self._sync_plot_selection()
        self._note_live_page(merged)
        if xlim is not None and self._plot_follow_data:  # initial/reset view: follow the data
            x0, x1 = (float(v) for v in sorted(xlim))
            with suppress(Exception):
                # Grow with the *merged* data, never with the raw page bounds: a
                # page-bound union leaves an empty strip whenever the loaded data
                # starts later than the old view (and outruns the drawn line).
                if merged.time.dtype.kind == "M":
                    k0, k1 = (
                        float(np.datetime64(v, "ns").astype("int64") / 1e9)
                        for v in (merged.time[0], merged.time[-1])
                    )
                else:
                    k0, k1 = float(merged.time[0]), float(merged.time[-1])
                tp.set_limits(xlim=(min(x0, k0), max(x1, k1)))
        _lf.debug(
            "plot preview {}: merged {} pts bounds={}, view {}..{}, follow={}",
            "output" if output else "base",
            merged.time.size,
            page.time_bounds,
            self._epoch_to_iso(xlim[0]) if xlim else None,
            self._epoch_to_iso(xlim[1]) if xlim else None,
            self._plot_follow_data,
        )
        self._render_traces(reset_view=False, notify=False)  # the legend cannot change mid-request
        if tp is not None:
            with suppress(Exception):
                # After the X update: widen Y over the whole grown view, never a step behind
                # it (a lagging Y window clips the newest part of the line away).
                tp.widen_y_to_visible()

    def _apply_page(
        self,
        page,
        *,
        reset_view: bool = False,
        signature: str | None = None,
        consume_fit: bool = True,
    ) -> None:
        """Wrap the page, update selection and render the active source.

        ``consume_fit=False`` keeps a source-switch Y fit pending while a
        corrective page is still queued.
        """
        data = plot_data_from_page(page, self._requested_load_path())
        if data is None:
            return
        self._plot_page_signature = signature
        # A sparse page (approximate paging over bursts) must not erase samples the
        # previous page already drew inside the view; overlap merges, a real move replaces.
        # A finer page first drops the coarser samples under it: never mix resolutions.
        # A page of another file (text <-> raw NC switch) replaces wholesale: merging
        # would keep samples of the file the selector no longer names.
        old = self._plot_data
        if old is not None and Path(str(old.path)) != Path(str(data.path)):
            old = None
        self._plot_data = merge_pages(
            replace_span(old, data),
            data,
            keep=self._plot_keep_xlim(),
            cap=4 * self._max_points(),
        )
        self._note_res_span(page)  # where this page loaded, and how finely
        self._recompute_output_state()
        self._ensure_plot_source()
        self._sync_plot_selection()
        self._note_live_page(self._plot_data)
        self._refresh_plot_tint()  # the finer page settled: re-tint only what is still missing
        self._render_traces(reset_view=reset_view)
        if consume_fit and self._plot_source is not PlotSource.OUTPUT:
            self._consume_pending_fit_y()
        self._sync_output_after_base()

    def _plot_interacting(self) -> bool:
        """True while a canvas gesture (drag/box) is in flight."""
        tp = self._time_plot
        return bool(tp is not None and getattr(tp, "interacting", False))

    def _clear_plot_stale(self) -> None:
        """Drop the stale-region fill: a settled page or a new gesture supersedes it."""
        if self._plot_stale_parts:
            _lf.debug("tint cleared (was {})", self._fmt_fill(self._plot_stale_parts))
        self._plot_stale_parts = ()
        if (tp := self._time_plot) is not None:
            with suppress(Exception):
                tp.set_stale(None)

    def _fmt_fill(self, parts) -> str:
        """Compact ISO interval list for the fill logs."""
        return " ".join(self._fmt_span(p) for p in parts or ()) or "-"

    def _sync_res_spans(self) -> list:
        """The span list of the active source, swapped in when the shown source changes.

        Resolution history is per source: a base page must never make the
        output look loaded (it would then request nothing while the view is blank).
        """
        if self._plot_res_owner is not self._plot_source:
            if self._plot_res_owner is not None:
                self._plot_res_spans_by[self._plot_res_owner] = self._plot_res_spans
            self._plot_res_spans = self._plot_res_spans_by.get(self._plot_source, [])
            self._plot_res_owner = self._plot_source
        return self._plot_res_spans

    def _note_res_span(self, page) -> None:
        """Remember at which resolution a settled page loaded its span.

        The tint then only covers parts with no data at the needed resolution -
        a region loaded in detail is never grayed just because some later page
        was a wide overview, and a good region behind the view still counts.
        """
        self._sync_res_spans()
        time = getattr(page, "time", None)
        if (bounds := _bounds_epoch(page.time_bounds)) is None or time is None or not time.size:
            return
        span = bounds[1] - bounds[0]
        self._plot_res_spans = add_res_span(self._plot_res_spans, bounds, span / time.size if span else 0.0)

    def _unresolved_at_view(self, view) -> tuple[tuple[float, float], ...]:
        """Parts of *view* with no data at the resolution the view needs (4 px per sample).

        Sub-pixel slivers are dropped: the source extent usually exceeds its data a
        hair, and a read for it costs seconds while it cannot be seen.
        """
        pixel = (view[1] - view[0]) / max(self._max_points() // 4, 1)  # max_points = 4 per pixel
        return tuple(
            p for p in unresolved_parts(self._sync_res_spans(), view, needed=4 * pixel) if p[1] - p[0] > pixel
        )

    def _plot_view_in_memory(self, view) -> bool:
        """True when *view* shows everything drawn (a reset) at a usable resolution.

        Nothing was discarded since it was loaded (the merge keeps every span),
        so a reset back to the source extent can be restored from memory instead
        of being re-read chunk by chunk.  Only for a view that contains all the
        drawn data: a pan or zoom into a part must still load its missing side,
        however dense the background happens to be.
        """
        data = self._plot_output_data if self._plot_source is PlotSource.OUTPUT else self._plot_data
        if data is None or not data.time.size or (db := epoch_pair(data.time)) is None:
            return False
        tol = (view[1] - view[0]) / 1000  # one pixel: the source extent may exceed its data a hair
        if db[0] < view[0] - tol or db[1] > view[1] + tol:
            return False  # some drawn data is outside the view: this is a pan/zoom, load it
        return not self._view_has_holes(view)  # the page span does not matter here: the drawn data does

    def _resolve_output_probe(self, data) -> None:
        """A hole probe settled: keep tinting and asking only if the hole was really filled.

        The probe is requested at the display budget, so a page that covers the
        span with budget-limited density answers it (its span was recorded by
        :meth:`_note_res_span`).  A page that misses the span, or is sparser than
        the display could use, means the source has nothing better there: the
        span is recorded as exhausted (resolution 0, which always counts as
        covered), so an empty or sparse region is neither tinted nor asked
        forever without ever hiding data that a later page could bring.
        """
        if (probe := self._plot_output_probe) is None:
            return
        self._sync_res_spans()  # the history of the active source, never another one
        self._plot_output_probe = None
        db = epoch_pair(data.time) if data is not None and data.time.size else None
        budget = (probe[1] - probe[0]) / max(self._max_points(), 1)
        got = (probe[1] - probe[0]) / data.time.size if db is not None else float("inf")
        if db is not None and db[0] <= probe[0] and db[1] >= probe[1] and got <= 2 * budget:
            return  # the page filled the hole at display resolution
        self._plot_res_spans = add_res_span(self._plot_res_spans, probe, 0.0)
        _lf.debug(
            "output probe {} exhausted ({} over {} pts)",
            self._fmt_span(probe),
            self._fmt_span(db),
            0 if db is None else data.time.size,
        )

    def _tint_unresolved(self, view, *, loading: bool = False) -> None:
        """Tint the parts of *view* with no data at the resolution the view needs.

        The criterion is the recorded span boundaries, not the current load
        window (that is only a special case): a region drawn in detail is
        covered by its own span, the newly revealed or zoom-refined parts are
        not, whatever is being loaded at the moment.  While *loading*, the span
        being fetched is tinted too: an older recorded span must not hide the
        fill before the requested data actually arrives.
        """
        parts = self._unresolved_at_view(view)
        if (
            loading
            and not self._plot_res_spans
            and (missing := self._plot_missing_view_span(view)) is not None
        ):
            a, b = max(missing[0], view[0]), min(missing[1], view[1])
            if a < b:
                merged: list[tuple[float, float]] = []
                for p0, p1 in sorted((*parts, (a, b))):  # one fill per region, not overlapping copies
                    if merged and p0 <= merged[-1][1]:
                        merged[-1] = (merged[-1][0], max(merged[-1][1], p1))
                    else:
                        merged.append((p0, p1))
                parts = tuple(merged)
        if parts != self._plot_stale_parts:
            _lf.debug(
                "tint {} -> {} (view {}, loading={})",
                self._fmt_fill(self._plot_stale_parts),
                self._fmt_fill(parts),
                self._fmt_span(view),
                loading,
            )
        self._plot_stale_parts = parts
        if (tp := self._time_plot) is not None:
            with suppress(Exception):
                tp.set_stale(parts or None)

    def _refresh_plot_tint(self) -> None:
        """Re-tint from the recorded spans (cleared when the view is resolved)."""
        tp = self._time_plot
        if tp is not None and getattr(tp, "xlim", None) is not None:
            self._tint_unresolved(tuple(float(v) for v in sorted(tp.xlim)))
        else:
            self._clear_plot_stale()

    def _recede_plot_stale(self, page) -> None:
        """Shrink the tint to what the finer page has not covered yet."""
        if not self._plot_stale_parts or (db := _bounds_epoch(page.time_bounds)) is None:
            return
        d0, d1 = db
        before = self._plot_stale_parts
        self._plot_stale_parts = tuple(
            p
            for s in self._plot_stale_parts
            for p in ((s[0], min(d0, s[1])), (max(d1, s[0]), s[1]))
            if p[0] < p[1]
        )
        if self._plot_stale_parts != before:
            _lf.debug(
                "tint receded {} -> {} (page {})",
                self._fmt_fill(before),
                self._fmt_fill(self._plot_stale_parts),
                self._fmt_span(db),
            )
        if (tp := self._time_plot) is not None:
            with suppress(Exception):
                tp.set_stale(self._plot_stale_parts or None)

    def _plot_keep_xlim(self) -> tuple[float, float] | None:
        """Current X view, the anchor for merging overlapping pages | ``None``."""
        tp = self._time_plot
        return None if tp is None or tp.xlim is None else tuple(tp.xlim)

    def _consume_pending_fit_y(self) -> None:
        """Fit Y once the source page has settled X (including a corrective clamp)."""
        pending, self._plot_fit_y_pending = self._plot_fit_y_pending, False
        if not pending:
            return
        if self._plot_interacting():  # a page must not rescale Y under a drag
            self._plot_fit_y_pending = True
            return
        if self._time_plot is not None:
            with suppress(Exception):
                self._time_plot.fit_y()

    def _plot_limit_bands(self, data) -> tuple[tuple[str, float | None, float | None], ...]:
        """Live ``(label, min, max)`` bands for selected channels from sheet cells.

        Raw mode reads the ``raw.min``/``raw.max`` cells; computed mode reads
        ``processing.nan_out`` (``M`` expands to Mx/My/Mz, ``g_minus_1``/
        ``h_minus_1`` alias to ``GsumMinus1``/``HsumMinus1``).  Cells are the
        live source — bands follow tksheet edits without a reload.
        """
        raw_mode = self._plot_source_raw()
        groups = ("raw.min", "raw.max") if raw_mode else ("processing.nan_out.min", "processing.nan_out.max")
        limits: dict[str, dict[str, float]] = {"min": {}, "max": {}}
        for iid, m in self._meta.items():
            path = str(m.get("path") or "")
            for group, side in ((groups[0], "min"), (groups[1], "max")):
                if path.startswith(group + ".") and (val := parse_float(self._cell_str(iid, 0))) is not None:
                    limits[side][path[len(group) + 1 :]] = val
        for side in limits.values():
            if "M" in side:
                for axis in ("Mx", "My", "Mz"):
                    side.setdefault(axis, side["M"])
        aliases = {"GsumMinus1": "g_minus_1", "HsumMinus1": "h_minus_1"}
        bands = []
        for name in channel_names(data, raw=raw_mode):
            if name not in self._plot_selected:
                continue
            key = aliases.get(name, name)
            lo, hi = limits["min"].get(key), limits["max"].get(key)
            if lo is not None or hi is not None:
                bands.append((channel_label(name, raw=raw_mode), lo, hi))
        return tuple(bands)

    def _render_traces(self, *, reset_view: bool = False, fit_y: bool = False, notify: bool = True) -> None:
        """Re-apply the active traces; ``notify=False`` skips the legend/ready refresh.

        Chunk previews pass ``notify=False``: they cannot change channels or the
        source, so the legend would only be rebuilt for the same content.
        """
        if not self._plot_active or (data := self._plot_visible_data()) is None:
            if notify:
                self._notify_plot_ready()
            return
        traces = traces_for(
            data,
            self._plot_selected,
            raw=self._plot_source_raw(),
        )
        reset_view = reset_view and not self._plot_interacting()
        if self._time_plot is None:
            self._create_time_plot(traces, reset_view=reset_view)
        else:
            with suppress(Exception):
                self._time_plot.set_series(traces, reset_view=reset_view)
        self._apply_plot_extent()
        if self._time_plot is not None:
            with suppress(Exception):
                self._time_plot.set_expected_x(self._plot_expected_xlim())  # fill ends where loading ends
            with suppress(Exception):
                self._time_plot.set_limit_bands(self._plot_limit_bands(data))
        if fit_y and not self._plot_interacting() and self._time_plot is not None:
            with suppress(Exception):
                self._time_plot.fit_y()
        if notify:
            self._notify_plot_ready()

    def _apply_plot_extent(self) -> None:
        """Push the widest known source edges onto the canvas navigation extent.

        Called on every render and when a late lazy fill seeds the file edges
        (``_apply_lazy_fill``): edges landing after the first page must still
        widen home/limits, or navigation stays pinned to the first page.
        """
        if self._time_plot is not None and (extent := self._full_plot_xlim()) is not None:
            with suppress(Exception):
                self._time_plot.set_data_extent(xlim=extent)

    def _full_plot_xlim(self) -> tuple[float, float] | None:
        """Full source time extent: the union of every known edge pair.

        ``_edge_time_range`` is the generated config's window (possibly a user
        crop, narrower than the file) and ``_data_time_ranges`` the scan
        snapshot's file edges; taking the first hit would pin navigation to
        the crop.  The union is the widest known source span either way.
        """
        spans: list[tuple[float, float]] = []
        for values in (
            getattr(self, "_edge_time_range", None),
            getattr(self, "_data_time_ranges", None),
        ):
            values = [values] if isinstance(values, str) else values
            parts = [str(v) for v in (values or []) if v is not None and str(v).strip()]
            if len(parts) >= 2:
                try:
                    x0, x1 = (
                        float(np.datetime64(v, "ns").astype("int64") / 1e9) for v in (parts[0], parts[-1])
                    )
                except (TypeError, ValueError):
                    continue
                if np.isfinite(x0 + x1) and x0 < x1:
                    spans.append((min(x0, x1), max(x0, x1)))
        if not spans:
            return None
        return min(s[0] for s in spans), max(s[1] for s in spans)

    def _create_time_plot(self, traces, *, reset_view: bool = True) -> None:
        try:
            self._time_plot = SheetTimePlot(
                self.sh,
                traces,
                ranges_iid=self._time_ranges_iid,  # resolved per sync: rebuilds mint fresh iids
                pick_iid=self._selected_time_ranges_iid,  # selected corrections row wins the click
                on_change=self._on_plot_change,
                on_hover=self._on_plot_hover,
                log_line=self._on_plot_log,
                on_view_changed=self._on_view_changed,
                on_action=self._plot_action,
                on_link=self.on_plot_link,
                link_state=self.plot_link_state,
                link_available=self.plot_link_available,
                time_ranges_x=self._cfg_time_ranges_epoch,
            )
            self._time_plot.set_blocked(self._plot_run_active)
            if (view := self._plot_pending_view) is not None:  # tab-switch restore, before any page reset
                self._plot_pending_view = None
                self._time_plot.set_limits(*view)
                if self._plot_linked and view[0] is not None:
                    self._time_plot.set_linked_x(view[0])  # shared X stays the clamp bound
            if not reset_view:
                self._time_plot.set_series(traces, reset_view=False)
        except Exception:  # noqa: BLE001 - plot failure must not break the sheet
            _lf.exception("time plot creation failed for {}", self._plot_path())

    def _view_needs_detail(self, view) -> bool:
        """True when *view* is inside a decimated page that cannot show its detail.

        The page decides whether more detail can exist (only a decimated page
        hides rows), its span whether reloading the view would help (a page
        already focused on the view is as fine as the source gets), and the
        drawn samples' widest hole measures the local resolution: a gap wider
        than a few pixels reads as missing data, however many points sit
        elsewhere in the view.
        """
        page = self._plot_output_page if self._plot_source is PlotSource.OUTPUT else self._plot_page
        if page is None or not getattr(page, "decimated", False):
            return False
        bounds = _bounds_epoch(page.time_bounds)
        if bounds is None or (view[1] - view[0]) >= 0.5 * (bounds[1] - bounds[0]):
            return False  # the page is already focused on the view
        return self._view_has_holes(view)

    def _visible_epochs(self, view) -> np.ndarray:
        """Sorted epoch seconds of the drawn samples inside *view*."""
        data = self._plot_visible_data()
        if data is None or not data.time.size:
            return np.empty(0)
        t = data.time
        t = t.astype("datetime64[ns]").astype("int64") / 1e9 if t.dtype.kind == "M" else t.astype(float)
        return np.sort(t[(t >= view[0]) & (t <= view[1])])

    def _view_has_holes(self, view) -> bool:
        """True when the drawn samples leave a gap wider than 4 px inside *view*."""
        t = self._visible_epochs(view)
        if t.size < 2:
            return True
        pixel = (view[1] - view[0]) / max(self._max_points() // 4, 1)  # max_points = 4 per pixel
        gaps = np.diff(t)
        for a, b in ((a, b) for a, b, r in self._sync_res_spans() if r <= 0.0):
            gaps[(t[:-1] >= a) & (t[1:] <= b)] = 0.0  # exhausted: nothing can load there
        return bool(gaps.max() > 4 * pixel)  # a hole wider than 4 px reads as missing

    def _on_view_changed(self, xlim) -> None:
        """Record the latest pan/zoom target; a debounce starts one load."""
        if self._plot_applying_view or self._plot_run_active or xlim is None:
            return
        tp = self._time_plot
        # Follow-data is sticky: a reset re-enables it, a real X gesture stops it.
        # ``_reset_y`` is the plot-owned reset state; it is not a follow source by
        # itself (fit_y and a fresh trace set clear it without any gesture).
        if getattr(tp, "_reset_y", False):
            tp._user_x_moved = False
            self._plot_follow_data = True
        elif getattr(tp, "_user_x_moved", False):
            tp._user_x_moved = False
            self._plot_follow_data = False
            self._plot_source_user = True  # the user now drives this view: no auto source switch
        if self.on_plot_view is not None:  # linked plots mirror this X window to every tab
            with suppress(Exception):
                self.on_plot_view(tuple(float(v) for v in sorted(xlim)))
        self._plot_fit_y_pending = False  # a new user gesture wins over a deferred source fit
        self._plot_retry_used = False
        self._plot_verified_at = None  # a new gesture restarts the view top-up chain
        self._plot_output_done.clear()  # and re-asks spans that settled empty
        self._plot_view_dirty = True
        current = tuple(float(v) for v in sorted(xlim))
        previous, self._plot_last_xlim = self._plot_last_xlim, current
        self._clear_plot_stale()  # a new gesture supersedes the previous reload fill
        span = self._plot_missing_view_span(current)
        if span is not None and self._plot_view_in_memory(current):
            _lf.debug("plot gesture: view already in memory {}: no request", self._fmt_span(current))
            span = None  # a reset back into retained data is restored instantly
        _lf.debug(
            "plot gesture {}: source={} page={} expected={} missing={}",
            self._fmt_span(current),
            self._plot_source,
            self._fmt_span(self._plot_loaded_xlim()),
            self._fmt_span(self._plot_expected_xlim()),
            self._fmt_span(span),
        )
        if self._plot_source is PlotSource.OUTPUT:
            # Output is time-addressed by the same viewport: no base-file page
            # is needed (reset view included).
            need = self._view_needs_detail(current)
            missing = self._plot_missing_view_span(current) is not None
            in_memory = self._plot_view_in_memory(current)
            if need or (missing and not in_memory):
                self._tint_unresolved(current, loading=True)
                self._request_output_page(fine=need)
            else:  # a reset back into retained data needs no read
                self._clear_plot_stale()
                if self._plot_output_loading:
                    self._cancel_output_worker()  # a late preview must not recede it chunk by chunk
            return
        window = self._plot_edge_window(current, previous) or (
            self._window_for_view(span) if span is not None else None
        )
        if window is None and self._view_needs_detail(current):
            # Zoom-in inside loaded data: the range is covered, its resolution may not be
            # (a page decimated to max_points over a wide span): reload the view finer.
            if (loadable := self._plot_loadable_span(current)) is not None:
                window = self._window_for_view(loadable)
        self._tint_unresolved(current, loading=window is not None)
        if window is None:  # the view is fully loaded: drop any older debounced target
            self._cancel_plot_request()
            self._plot_target_window = None
            self._clear_plot_stale()  # nothing will load: the view is already in memory
            return
        if self._same_plot_view(window, self._plot_target_window):
            return
        self._plot_target_window = window
        self._schedule_plot_request()

    def _schedule_plot_request(self) -> None:
        """Restart the short idle debounce; a gesture burst costs one load."""
        self._cancel_plot_request()
        with suppress(Exception):
            self._plot_request_job = self.sh.after(_PLOT_DEBOUNCE_MS, self._flush_plot_request)

    def _flush_plot_request(self) -> None:
        """Start the one pending target; older in-flight work is cancelled."""
        self._plot_request_job = None
        if self._plot_run_active or (window := self._plot_target_window) is None:
            return
        if self._plot_loading and self._same_plot_view(window, self._plot_requested_window):
            return
        self._request_page(window, reset_view=False)

    def _plot_edge_window(
        self, xlim: tuple[float, float], previous: tuple[float, float] | None
    ) -> PlotWindow | None:
        """Load the adjacent row chunk when a paged view is dragged past the loaded edge.

        The page carries ``has_prev``/``has_next`` plus its row offset and filled
        row count, so the next chunk index is exact without scanning the file.
        Direction comes from the previous view; without it an edge gesture would
        ping-pong between two neighbouring chunks.  Wide views keep the
        time-streamed overview path instead.
        """
        page = self._plot_page
        if (
            page is None
            or previous is None
            or page.row_offset is None
            or (bb := _bounds_epoch(page.time_bounds)) is None
        ):
            return None
        x0, x1 = xlim
        b0, b1 = bb
        if x1 - x0 > max(b1 - b0, 1e-9) * 1.2:  # a multi-chunk view: let the row map decide
            return None
        tol = max((b1 - b0) * 1e-6, 1e-6)
        rows = int(page.filled_rows or page.row_count or _PAGE_ROWS)
        if x1 > previous[1] and x1 >= b1 - tol and page.has_next:
            row_offset = int(page.row_offset) + rows
        elif x0 < previous[0] and x0 <= b0 + tol and page.has_prev:
            row_offset = max(0, int(page.row_offset) - _PAGE_ROWS)
        else:
            return None
        n_chunks = max(1, -(-int(self._plot_total_rows) // _PAGE_ROWS)) if self._plot_total_rows else None
        span = get_row_time_map(self._plot_path()).rows_for_span(x0, x1)
        visible = span[1] - span[0] if span else 0
        if visible < 2:  # a degenerate map estimate: scale the current page instead
            visible = int((x1 - x0) / max(b1 - b0, 1e-9) * rows)
        visible = min(max(2, visible), _PAGE_ROWS)
        max_points = self._max_points()
        preroll = min(int(_PAGE_ROWS * _PREROLL_FRACTION), max_points, row_offset, _PAGE_ROWS - visible)
        _lf.debug(
            "plot loads chunk {} rows={}..{} visible={} ({})",
            f"{row_offset // _PAGE_ROWS + 1}/{n_chunks}" if n_chunks else row_offset // _PAGE_ROWS + 1,
            row_offset,
            row_offset + visible,
            visible,
            Path(str(self._plot_path())).name,
        )
        return PlotWindow(
            time_start=self._epoch_to_iso(x0),
            time_end=self._epoch_to_iso(x1),
            max_points=max_points,
            page_rows=_PAGE_ROWS,
            row_offset=row_offset,
            row_count=visible,
            preroll_rows=preroll,
        )

    def _plot_loaded_xlim(self) -> tuple[float, float] | None:
        """Time extent covered at the current resolution (the last page) | ``None``.

        The merged data keeps a display halo outside it, but that halo may be
        older and coarser: counting it as loaded made a pan into it request
        nothing and show no fill while only the old resolution was drawn.
        """
        page = self._plot_output_page if self._plot_source is PlotSource.OUTPUT else self._plot_page
        return None if page is None else _bounds_epoch(page.time_bounds)

    def _plot_missing_view_span(self, view) -> tuple[float, float] | None:
        """The not-loaded part of *view* at the current resolution | ``None`` when covered."""
        if (loadable := self._plot_loadable_span(view)) is None:
            return None  # the view lies outside what the source can load
        return self._plot_missing_span(loadable, self._plot_loaded_xlim())

    @staticmethod
    def _plot_missing_span(
        view: tuple[float, float], loaded: tuple[float, float] | None
    ) -> tuple[float, float] | None:
        """The not-yet-loaded part of *view*, widened so one load covers ≥ 1.5 views.

        Nothing is fetched for a view inside the loaded extent; crossing its edge
        loads from that edge outward in the pan direction, with a half-view of
        look-ahead beyond the view, so a small drag never refetches the whole
        visible range.  ``None`` means everything is already loaded.
        """
        if loaded is None:
            return view
        x0, x1 = view
        l0, l1 = loaded
        if x0 >= l0 and x1 <= l1:
            return None
        w = max(x1 - x0, 1e-9)
        if x1 < l0 or x0 > l1:  # a jump: no part of the view is loaded
            return x0 - 0.5 * w, x1 + 0.5 * w
        # The source extent is usually a hair wider than its data: an edge sliver
        # of a few pixels must not trigger a read of the whole range.
        left, right = x0 < l0 - _MISSING_MIN_FRACTION * w, x1 > l1 + _MISSING_MIN_FRACTION * w
        if not (left or right):
            return None
        if left and right:  # a zoom-out: one page around the view
            return x0 - 0.5 * w, x1 + 0.5 * w
        if right:  # pan right: from the loaded edge outward
            return l1, max(x1 + 0.5 * w, l1 + 1.5 * w)
        return min(x0 - 0.5 * w, l0 - 1.5 * w), l0  # pan left

    def _plot_missing_window(self, xlim) -> PlotWindow | None:
        """Request only the not-yet-loaded rows of the view (see `_plot_missing_span`)."""
        span = self._plot_missing_view_span(xlim)
        return None if span is None else self._window_for_view(span)

    def _plot_expected_xlim(self) -> tuple[float, float] | None:
        """Where the active source can still load, or ``None`` for no limit.

        An output source has its own bounds.  The base source has none: the plot
        reads the whole file, not ``raw.time_ranges`` (that window is for Run
        only), and the source extent already bounds the pending fill.
        """
        if self._plot_source is not PlotSource.OUTPUT:
            return None
        source = self._plot_output_source or self._legacy_output_source()
        if source is None or (bounds := source_time_bounds(source)) is None:
            return None
        if bounds.start is None or bounds.end is None:
            return None
        return tuple(float(np.datetime64(v, "ns").astype("int64") / 1e9) for v in (bounds.start, bounds.end))

    def _plot_loadable_span(self, xlim) -> tuple[float, float] | None:
        """*xlim* limited to what the active source can load (``None``: entirely outside)."""
        x0, x1 = (float(v) for v in sorted(xlim))
        if (expected := self._plot_expected_xlim()) is not None:
            x0, x1 = max(x0, expected[0]), min(x1, expected[1])
        return (x0, x1) if x0 < x1 else None

    def _window_for_view(self, xlim) -> PlotWindow | None:
        path = self._plot_path()
        if not path:
            return None
        x0, x1 = (float(v) for v in sorted(xlim))
        max_points = self._max_points()
        if not self._is_text(self._active_load_path() or path):
            return PlotWindow(
                time_start=self._epoch_to_iso(x0),
                time_end=self._epoch_to_iso(x1),
                max_points=max_points,
                page_rows=_PAGE_ROWS,
            )
        row_map = get_row_time_map(path)
        self._apply_burst_density(row_map)
        span = row_map.rows_for_span(x0, x1)
        r0, r1 = span if span else (0, 0)
        visible = r1 - r0
        if visible < 2 or visible > _PAGE_ROWS:
            # Unknown/degenerate map (stale edge, inverted anchors) or a wide
            # zoom-out: stream the time range instead of a useless 1-row page.
            return PlotWindow(
                time_start=self._epoch_to_iso(x0),
                time_end=self._epoch_to_iso(x1),
                max_points=max_points,
                page_rows=_PAGE_ROWS,
            )
        # Preroll is pan context, never part of the visible display budget:
        # it gets its own allowance and yields to the visible rows at the cap.
        preroll = min(int(_PAGE_ROWS * _PREROLL_FRACTION), max_points, r0, _PAGE_ROWS - visible)
        return PlotWindow(
            time_start=self._epoch_to_iso(x0),
            time_end=self._epoch_to_iso(x1),
            max_points=max_points,
            page_rows=_PAGE_ROWS,
            row_offset=max(0, r0 - preroll),
            row_count=visible,
            preroll_rows=preroll,
        )

    # ---- selection / callbacks ------------------------------------------------------------------------
    def _plot_action(self) -> None:
        """A user plot operation started: collapse the metadata root if this host has one."""
        with suppress(AttributeError):
            self._collapse_metadata_node()

    def _ensure_time_plot(self, *, fit_y: bool = False) -> None:
        """Re-apply the active traces after a selection change."""
        if self._plot_active and self._plot_has_data:
            self._render_traces(reset_view=False, fit_y=fit_y)

    def _set_plot_selection(self, selected: set[str], *, fit_y: bool = True) -> None:
        """Switch between selected channels.

        A plain checkbox click fits Y to the visible data so a newly added channel
        is not clipped; Shift-click keeps the current Y scale.
        """
        self._plot_action()
        allowed = set(self._plot_visible_names())
        self._plot_selected = {name for name in selected if name in allowed}
        self._remember_plot_selection()
        with stage_ctx.section("Channels", "{}", ", ".join(sorted(self._plot_selected)) or "none"):
            self._ensure_time_plot(fit_y=fit_y)
        self._notify_plot_source()

    def _on_plot_change(self, _cells: list) -> None:
        """Repaint sheet state after the plot writes a time_ranges row (raw shade or click target)."""
        for name in (
            "_apply_time_ranges_tint",
            "_apply_validations",
            "_apply_node_label_colors",
            "recompute_zeroing_g0xyz",
            "_sync_apply_boxes",
        ):
            with suppress(Exception):
                getattr(self, name)()
        with suppress(Exception):
            self.sh.redraw()

    def _on_plot_hover(self, text: str) -> None:
        """Forward pointer coordinates; while a page loads, append the wait hint.

        The hint must not outlive the load even when the pointer never moves:
        a short periodic refresh re-emits the last coordinates until loading
        ends, then drops the hint.
        """
        self._plot_hover_last = text
        self._emit_plot_hover()
        if self._plot_loading or self._plot_output_loading:
            self._schedule_plot_hover_refresh()

    def _emit_plot_hover(self) -> None:
        """Route the current hover line: ``{coordinates}; {loading hint}``."""
        text = self._plot_hover_last or ""
        hint = (
            _S.get("plot.loading_hint", "Plot is still loading - you can keep working without it")
            if (self._plot_loading or self._plot_output_loading)
            else ""
        )
        shown = f"{text}; {hint}" if text and hint else (hint or text)
        if self.on_plot_hover is not None:
            self.on_plot_hover(shown)
        elif self.on_hover_status is not None:
            self.on_hover_status(shown, False)

    def _schedule_plot_hover_refresh(self) -> None:
        if self._plot_hover_job is None:
            with suppress(Exception):
                self._plot_hover_job = self.sh.after(300, self._refresh_plot_hover)

    def _pointer_over_plot(self) -> bool:
        """True while the OS pointer is inside the plot canvas (no motion needed)."""
        cv = getattr(self._time_plot, "cv", None)
        if cv is None:
            return False
        try:
            x, y = self.sh.winfo_pointerxy()
            return (
                0 <= x - cv.winfo_rootx() < cv.winfo_width() and 0 <= y - cv.winfo_rooty() < cv.winfo_height()
            )
        except Exception:  # noqa: BLE001 - unmapped/destroyed widget
            return False

    def _refresh_plot_hover(self) -> None:
        """Re-emit the hover line while loading; the first post-load pass drops the hint."""
        self._plot_hover_job = None
        if not self.sh.winfo_exists():
            return
        if not self._pointer_over_plot():  # pointer left: clear the stale line, stop
            self._plot_hover_last = ""
            self._emit_plot_hover()
            return
        self._emit_plot_hover()
        if self._plot_loading or self._plot_output_loading:
            self._schedule_plot_hover_refresh()

    def _on_plot_log(self, text: str, color: str) -> None:
        if self.on_plot_log is not None:
            self.on_plot_log(text, color)
        else:
            _lf.info("{}: {}", color, text)

    def _notify_plot_ready(self) -> None:
        if self.on_plot_ready is not None:
            with suppress(Exception):
                self.on_plot_ready()

    # ---- Run mode --------------------------------------------------------------------------------------
    def _begin_run_plot(self) -> None:
        """Freeze gestures and cancel loaders before Write, keeping the bitmap."""
        self._plot_run_active = True
        self._cancel_plot_refresh()
        self._cancel_plot_worker()
        self._cancel_output_worker()
        self._invalidate_base_cache()
        self._plot_retry_used = False
        self._notify_plot_ready()
        if not self._plot_active:
            return
        if self._time_plot is not None:
            self._time_plot.set_blocked(True)

    def _end_run_plot(self, meta=None) -> None:
        """Unfreeze the preserved view and refresh it in the background."""
        self._plot_run_active = False
        self._run_plot_meta = meta
        self._plot_output_warned = False
        self._cancel_output_worker()
        self._recompute_output_state()
        self._ensure_plot_source()
        if (
            meta is not None
            and not self._plot_source_user
            and meta.signature != self._plot_page_signature
            and self._plot_output_available
            and self._plot_source is not PlotSource.OUTPUT
        ):
            self._remember_plot_selection()
            self._plot_source = PlotSource.OUTPUT
            self._sync_plot_selection(reset=True)
            self._plot_fit_y_pending = True
        if not self._plot_active:
            return
        if self._time_plot is not None:
            self._time_plot.set_blocked(False)
        self._schedule_time_plot(preserve=True)
