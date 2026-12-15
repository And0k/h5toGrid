"""Per-ConfigSheet lifecycle for the interactive time plot.

Paging loads one bounded ``tcm._xr.plot.load_plot_page`` window at a time.
CSV sources are row-addressed (``row_offset``/``row_count``) so bursts do not
distort navigation; NC/HDF5 use time windows.  The loaded rows are always shown
at their own true time axis — never remapped.  Navigation is approximate and
iterative: :class:`tcm._xr.plot.RowTimeMap` anchors are refined after every page
and at most one corrective retry follows a gesture.

The legend's source selector chooses the displayed data: raw channels or
computed channels of the base page, or the persisted processed output.  Output
pages are loaded lazily for the visible window and cached separately, so they
never evict the base page.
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

import numpy as np
from meta_finder import data_proc_funcs as dpf
from utils import log_init

from tcm import _constants, config_yaml, paths, recovery, schema, stage_ctx
from tcm import format as tcm_format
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
from tcm_gui._i18n import STRINGS as _S
from tcm_gui.plot import (
    COMPUTED_CHANNEL_ORDER,
    RAW_CHANNEL_ORDER,
    OutputSource,
    PlotSource,
    SheetTimePlot,
    channel_names,
    default_selection,
    discover_output_sources,
    merge_pages,
    plot_data_from_page,
    source_from_path,
    source_time_bounds,
    traces_for,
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
_PLOT_IO_RETRY_DELAYS_S = (1.0, 2.0, 5.0)  # transient drive/handle IO (Errno 22, sharing violation)
_PLOT_IO_RETRIES = 3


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
    except TypeError, ValueError:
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
        self._plot_request_job = None
        self._plot_selected: set[str] = set()
        self._plot_selected_by_source: dict[PlotSource, set[str]] = {}
        self._plot_fit_y_pending = False
        self._plot_source: PlotSource | None = None
        self._plot_source_user = False
        self._plot_active = False
        self._plot_loading = False
        self._plot_retry_used = False
        self._plot_applying_view = False
        self._plot_view_dirty = False
        self._plot_follow_data = True  # X may follow loaded chunks until the user moves the view
        self._plot_last_xlim: tuple[float, float] | None = None
        self._plot_cancel = threading.Event()
        self._plot_token = 0
        self._plot_queue: Queue = Queue()
        self._plot_poll_job = None
        self._plot_refresh_job = None
        self._plot_pending_view = None  # view applied to the next created plot (tab switch)
        self._plot_saved_view = None  # this tab's last view, restored when coming back
        self._plot_linked = False  # X window shared across plots (app switch)
        self.on_plot_view = None  # app hook: (xlim) after every user X change
        self.on_plot_link = None  # app hook: (bool) combine/split all plots by time
        self.plot_link_state = None  # app hook: () → the current combine state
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
        return bool(self._plot_data is not None and self._plot_data.has_data)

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
        if preserve and self._time_plot is not None and self._plot_data is not None:
            self._cancel_plot_worker()
            self._plot_retry_used = False
            if self._plot_source is PlotSource.OUTPUT and self._plot_output_available:
                self._request_output_page()  # output selected: never reload the source file
            elif (xlim := self._time_plot.xlim) is not None and (
                window := self._window_for_view(xlim)
            ) is not None:
                self._request_page(window, reset_view=False)
            return
        self._plot_cancel.set()
        self._cancel_output_worker()
        self._destroy_time_plot()
        self._plot_data = None
        self._plot_page = None
        self._plot_window = None
        self._plot_target_window = None
        self._plot_requested_window = None
        self._plot_retry_used = False
        self._plot_loading = False
        view = self._plot_pending_view
        self._plot_view_dirty = view is not None  # a queued view must survive its first page
        self._plot_last_xlim = None if view is None else view[0]
        self._plot_page_signature = None
        self._plot_fit_y_pending = False
        self._plot_token += 1
        self._sync_plot_busy()
        if getattr(self, "_loading", False):
            return
        path = self._plot_path()
        if not path:
            return
        if self._plot_source is PlotSource.OUTPUT and self._plot_output_available:
            # The output owns the plot: a rebuild must not start a parallel base read.
            self._request_output_page()
            return
        window = (self._window_for_view(view[0]) if view is not None else None) or self._initial_window(path)
        self._request_page(window, reset_view=view is None)

    # ---- paged mode ------------------------------------------------------------------------------------
    def _plot_path(self):
        return ((getattr(self, "_cfg", {}) or {}).get("input") or {}).get("path")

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
            out = cfg.get("out") or {}
            layout = paths.PathLayout.from_cfg(cfg.get("input") or {}, out)
            raw_path = (
                None if "raw_db_path" in out and not out.get("raw_db_path") else layout.resolve("raw_db")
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

    def _invalidate_base_cache(self) -> None:
        self._plot_base_cache = None

    def _active_kind(self, *, output: bool) -> str:
        """File kind of the running load, read from the source the selector shows."""
        if output:
            source = self._plot_output_source or self._legacy_output_source()
            return self._kind_of(source.paths[0]) if source is not None and source.paths else "TSV"
        return self._kind_of(self._base_load_path() or self._plot_path())

    def _sync_plot_busy(self) -> None:
        """Mirror paging activity to the stage-progress indicator.

        The caption names the load that is actually running (base first) and is
        compared by text, so it switches when one load hands the plot to the
        other instead of keeping the settled load's kind.
        """
        active = bool(self._plot_loading or self._plot_output_loading)
        text = (
            _S.get("plot.drawing_by", "Drawing {kind}…").format(
                kind=self._active_kind(output=not self._plot_loading)
            )
            if active
            else ""
        )
        if (active, text) == (self._plot_busy_shown, self._plot_busy_text):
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
        self._plot_target_window = None
        self._plot_requested_window = None
        self._plot_token += 1
        self._sync_plot_busy()

    def _cfg_input(self) -> dict:
        return dict((getattr(self, "_cfg", {}) or {}).get("input") or {})

    def _cfg_filter(self) -> dict:
        return dict((getattr(self, "_cfg", {}) or {}).get("filter") or {})

    # ---- persisted-output source -----------------------------------------------------------------------
    def _output_cfg(self) -> dict:
        plot = ((getattr(self, "_cfg", {}) or {}).get("program") or {}).get("plot")
        return dict(plot) if isinstance(plot, Mapping) else {}

    def _output_mode(self) -> str:
        return str(self._output_cfg().get("run_overlay") or schema.RunOverlay.AUTO)

    def _output_min_free_mb(self) -> int:
        value = self._output_cfg().get("run_overlay_min_free_mb")
        default = schema.ConfigPlot().run_overlay_min_free_mb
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
        if mode == schema.RunOverlay.OFF:
            return False, "disabled by program.plot.run_overlay"
        n_channels = max(len(COMPUTED_CHANNEL_ORDER), len(RAW_CHANNEL_ORDER))
        required = gui_memory.estimate_output_bytes(_PAGE_ROWS, n_channels)
        min_free = gui_memory.mb_to_bytes(self._output_min_free_mb())
        force = mode == schema.RunOverlay.ON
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

    def _plot_source_options(self) -> dict[object, str]:
        """All discovered sources with localized ``kind: file name`` labels."""
        options: dict[object, str] = {
            PlotSource.RAW: self._source_label("plot.source.raw", self._base_source_label()),
            PlotSource.LIVE_CALC: self._source_label("plot.source.live_calc", self._live_source_label()),
        }
        if self._plot_output_available:
            options.update(
                {
                    source: self._source_label("plot.source.result", source.name)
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
        """One-line output explanation only when an output is expected or active."""
        if self._plot_output_available:
            return ""
        if (
            self._plot_source is PlotSource.OUTPUT
            or self._plot_output_sources
            or self._run_plot_meta is not None
        ):
            return self._plot_output_reason
        return ""

    def _ensure_plot_source(self) -> None:
        """Pick output by default; fall back to live calculation when unavailable.

        Only an untouched view auto-switches, and only to the best source that
        spans this sheet's ``input.time_ranges`` (within its period/bin): a source
        covering just one edge would replace the base plot with a misleading
        partial one.
        """
        if not self._plot_source_user and self._plot_output_available and self._plot_output_sources:
            covering = next(
                (source for source in self._plot_output_sources if self._source_covers_cfg(source)),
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
            self._plot_source = PlotSource.LIVE_CALC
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
        return self._plot_source is PlotSource.RAW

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

    def _output_window(self) -> PlotWindow | None:
        """Current visible window, expressed for the processed-NC loader."""
        if self._time_plot is not None and self._time_plot.xlim is not None:
            x0, x1 = (float(v) for v in sorted(self._time_plot.xlim))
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
        return None

    def _clear_output_data(self) -> None:
        self._plot_output_page = None
        self._plot_output_data = None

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

    def _request_output_page(self) -> None:
        """Load one bounded page for the active persisted output source."""
        if not self._plot_active or self._plot_source is not PlotSource.OUTPUT:
            return
        source = self._plot_output_source or self._legacy_output_source()
        if not self._plot_output_available or source is None or not source.paths:
            return
        if (window := self._output_window()) is None:
            return
        key = (source.cache_key, window.time_start, window.time_end)
        if key == self._plot_output_key and (self._plot_output_loading or self._plot_output_data is not None):
            return
        if self._plot_output_loading:
            self._plot_output_cancel.set()
            self._plot_output_loading = False
            self._plot_output_token += 1
        self._plot_output_key = key
        self._plot_output_loading = True
        self._plot_output_requested = window
        self._plot_output_token += 1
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
        if current is not None and current != window:
            self._request_output_page()
            return
        if page is None:
            self._clear_output_data()
            self._plot_output_reason = "output load failed"
            self._render_traces(reset_view=False)
            self._consume_pending_fit_y()
        elif not page.time.size:
            self._clear_output_data()
            self._plot_output_reason = "no processed data in this window"
            self._render_traces(reset_view=False)
            self._consume_pending_fit_y()
        else:
            data = plot_data_from_page(page, self._plot_output_path)
            if data is None or not channel_names(data, raw=False):
                self._clear_output_data()
                self._plot_output_reason = "no channels in output"
                self._consume_pending_fit_y()
                self._notify_plot_ready()
                return
            self._plot_output_page = page
            old = self._plot_output_data
            merged = merge_pages(old, data, keep=self._plot_keep_xlim(), cap=4 * self._max_points())
            changed = self._plot_data_changed(old, merged)
            self._plot_output_data = merged
            self._plot_output_reason = ""
            selection = set(self._plot_selected)
            self._sync_plot_selection()
            if changed or self._plot_selected != selection:
                self._render_traces(reset_view=False)
            self._consume_pending_fit_y()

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

    def _set_plot_source(self, source: PlotSource | OutputSource) -> None:
        """Switch raw / live-calc / any persisted output while keeping the view."""
        self._plot_action()
        if source is PlotSource.CUSTOM:
            self._open_custom_plot_source()
            return
        active_output = source if isinstance(source, OutputSource) else self._plot_output_source
        mode = PlotSource.OUTPUT if isinstance(source, OutputSource) else PlotSource(source)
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
        self._plot_source = mode
        self._plot_output_source = active_output if mode is PlotSource.OUTPUT else None
        self._plot_output_path = self._plot_output_source.paths[0] if self._plot_output_source else None
        self._plot_source_user = True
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
        else:
            pending = False
        # Defer the fit to the page that will settle X/clamp; fit now only when no load runs.
        self._plot_fit_y_pending = pending
        self._ensure_time_plot(fit_y=not pending)
        self._notify_plot_ready()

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

    def _source_covers_cfg(self, source: OutputSource) -> bool:
        """True when *source* spans ``input.time_ranges`` within its period/bin.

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
        return np.datetime_as_string(np.datetime64(int(float(seconds) * 1e9), "ns"), unit="s")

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
        if not self._is_text(self._base_load_path() or path):
            return PlotWindow(
                time_start=tr[0] if tr else None,
                time_end=tr[1] if tr else None,
                max_points=max_points,
                page_rows=_PAGE_ROWS,
            )

        edge = getattr(self, "_edge_time_range", None) or getattr(self, "_data_time_ranges", None)
        row_map = get_row_time_map(path)
        self._apply_burst_density(row_map)
        total = estimate_total_rows(path, cfg_in.get("skiprows", 0))
        self._plot_total_rows = total
        if row_map.is_empty and (pair := _ordered_edge(edge)):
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

    def _request_page(self, window: PlotWindow, *, reset_view: bool = False) -> None:
        """Start one paged load, cancelling any older in-flight window."""
        if self._plot_run_active or window is None:
            return
        if self._plot_source is PlotSource.OUTPUT and self._plot_output_available:
            # The output owns the plot: a corrective retry or a flushed target must
            # never resurrect a parallel base read after the automatic switch.
            return
        if self._plot_loading:
            if self._same_plot_view(window, self._plot_requested_window):
                return
            self._plot_cancel.set()
            self._plot_loading = False
            self._plot_token += 1
        path = self._plot_path()
        if not path:
            self._sync_plot_busy()
            return
        load_path = self._base_load_path() or path
        # A GUI preview must never snap timestamps or write diagnostics/@-files.
        cfg_in = {**self._cfg_input(), "corr_time_mode": False, "b_correct_raw": False}
        cfg_filter = self._cfg_filter()
        pcid = self._plot_pcid(path)
        text_type = pcid[:1] or cfg_in.get("text_type") or "i"
        tbl = tcm_format.pcid_to_raw_name(pcid) if pcid else ""
        self._plot_loading = True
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
                with stage_ctx.section("Plot", "load page at %s", where):
                    prepared, matrix = prepare_plot_coefs(
                        load_path, cfg_in, pcid=pcid, text_type=text_type, tbl=tbl
                    )
                    if cancel.is_set():
                        return
                    signature = processing_signature(prepared, matrix, cfg_filter, cfg_in)
                    page = self._load_page_with_io_retry(
                        load_path,
                        cfg_in,
                        window,
                        pcid=pcid,
                        text_type=text_type,
                        tbl=tbl,
                        cfg_filter=cfg_filter,
                        prepared_coefs=prepared,
                        coef_zeroing_matrix=matrix,
                        cancel=cancel,
                        on_partial=_preview,
                    )
            except Exception:  # noqa: BLE001 - a bad page hides the plot, never the sheet
                _lf.exception("plot page failed for {}", Path(str(path)).name)
                page, signature = None, None
            if cancel.is_set():
                return
            self._plot_queue.put((token, window, reset_view, page, signature, False))

        gui_threads.spawn(_work)
        self._schedule_plot_poll()

    def _load_page_with_io_retry(self, load_path, cfg_in, window, *, cancel: threading.Event, **kwargs):
        """Load one plot page, retrying transient drive/handle IO failures (Errno 22, sharing violation).

        Concurrent loads of one big CSV can contend on the drive or its staging file; a blip must
        not blank the plot.  A user gesture (``cancel`` set) ends the retries immediately.
        """
        for attempt in range(_PLOT_IO_RETRIES + 1):
            try:
                return load_plot_page(load_path, cfg_in, window, **kwargs)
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
        if partial:
            # A chunk preview never settles the load: keep busy state and the
            # final page pending; only the visible part grows.  Renders are
            # throttled: the newest preview supersedes what a skip would show.
            if token == self._plot_token and not self._plot_run_active and page is not None:
                if self._preview_ready():
                    self._apply_partial(page, requested)
                    self._plot_preview_last = time.monotonic()
                    self._update_row_map(page)  # partial anchors refine the plan for the next zoom
                    if self.on_plot_progress is not None and (
                        plan := self._plot_chunk_progress(page, requested)
                    ):
                        with suppress(Exception):
                            self.on_plot_progress(*plan)
            if self._plot_loading:
                self._schedule_plot_poll()
            return
        if self._plot_run_active:
            self._plot_loading = False
            self._sync_plot_busy()
            return
        if token != self._plot_token:
            if self._plot_target_window is not None:
                self._flush_plot_request()
            elif self._plot_loading:
                self._schedule_plot_poll()
            return
        self._plot_loading = False
        self._sync_plot_busy()
        if page is None or not page.time.size:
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
        busy = self._plot_view_dirty or self._plot_interacting()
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
        if got1 < want0:  # loaded too early → move forward
            if not move:
                return None
            new_offset = page.row_offset + loaded_rows
        elif got0 > want1:  # loaded too late → move back
            if not move:
                return None
            new_offset = max(0, page.row_offset - (page.row_count or _PAGE_ROWS))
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
        data = plot_data_from_page(page, self._plot_output_path if output else self._plot_path())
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
        if not self._plot_data_changed(old, data):
            return  # the preview added nothing new: a render would redraw identical lines
        merged = data
        if output:
            self._plot_output_data = merged
        else:
            self._plot_data = merged
            self._recompute_output_state()  # output sources may appear with the base page
        self._ensure_plot_source()
        self._sync_plot_selection()
        tp = self._time_plot
        xlim = getattr(tp, "xlim", None) if tp is not None else None
        if xlim is not None and (db := _bounds_epoch(page.time_bounds)) is not None:
            x0, x1 = (float(v) for v in sorted(xlim))
            d0, d1 = db
            with suppress(Exception):
                if (x1 - x0) > (d1 - d0):
                    tp.set_partial(d1)  # view wider than loaded data: shade the unloaded rest
                elif self._plot_follow_data:  # initial/reset view: follow the data while it loads
                    tp.set_partial(None)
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
                else:  # a user view never moves (never shrinks to the loaded subset)
                    tp.set_partial(None)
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
        if self._time_plot is not None:
            with suppress(Exception):
                self._time_plot.set_partial(None)  # the settled page owns the view now
        data = plot_data_from_page(page, self._plot_path())
        if data is None:
            return
        self._plot_page_signature = signature
        # A sparse page (approximate paging over bursts) must not erase samples the
        # previous page already drew inside the view; overlap merges, a real move replaces.
        self._plot_data = merge_pages(
            self._plot_data, data, keep=self._plot_keep_xlim(), cap=4 * self._max_points()
        )
        self._recompute_output_state()
        self._ensure_plot_source()
        self._sync_plot_selection()
        self._render_traces(reset_view=reset_view)
        if consume_fit and self._plot_source is not PlotSource.OUTPUT:
            self._consume_pending_fit_y()
        self._sync_output_after_base()

    def _plot_interacting(self) -> bool:
        """True while a canvas gesture (drag/box) is in flight."""
        tp = self._time_plot
        return bool(tp is not None and getattr(tp, "interacting", False))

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
        if (extent := self._full_plot_xlim()) is not None:
            with suppress(Exception):
                self._time_plot.set_data_extent(xlim=extent)
        if fit_y and not self._plot_interacting() and self._time_plot is not None:
            with suppress(Exception):
                self._time_plot.fit_y()
        if notify:
            self._notify_plot_ready()

    def _full_plot_xlim(self) -> tuple[float, float] | None:
        """Full source time extent when scan metadata knows both edges."""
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
                except TypeError, ValueError:
                    continue
                if np.isfinite(x0 + x1) and x0 < x1:
                    return min(x0, x1), max(x0, x1)
        return None

    def _create_time_plot(self, traces, *, reset_view: bool = True) -> None:
        try:
            self._time_plot = SheetTimePlot(
                self.sh,
                traces,
                ranges_iid=self._time_ranges_iid() or "input.time_ranges",
                on_change=self._on_plot_change,
                on_hover=self._on_plot_hover,
                log_line=self._on_plot_log,
                on_view_changed=self._on_view_changed,
                on_action=self._plot_action,
                on_link=self.on_plot_link,
                link_state=self.plot_link_state,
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
        self._plot_view_dirty = True
        current = tuple(float(v) for v in sorted(xlim))
        previous, self._plot_last_xlim = self._plot_last_xlim, current
        if self._plot_source is PlotSource.OUTPUT:
            # Output is time-addressed by the same viewport: no base-file page
            # is needed (reset view included).
            self._request_output_page()
            return
        window = self._plot_edge_window(current, previous) or self._window_for_view(xlim)
        if window is None or self._same_plot_view(window, self._plot_target_window):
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

    def _window_for_view(self, xlim) -> PlotWindow | None:
        path = self._plot_path()
        if not path:
            return None
        x0, x1 = (float(v) for v in sorted(xlim))
        max_points = self._max_points()
        if not self._is_text(self._base_load_path() or path):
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
        self._ensure_time_plot(fit_y=fit_y)

    def _on_plot_change(self, _cells: list) -> None:
        """Repaint sheet state after the plot writes into ``input.time_ranges``."""
        for name in ("_apply_time_ranges_tint", "_apply_validations", "_apply_node_label_colors"):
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
