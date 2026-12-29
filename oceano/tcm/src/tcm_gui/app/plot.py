"""App-level plot legend, colored click log and plot/status wiring."""

from __future__ import annotations

import tkinter as tk
from contextlib import suppress
from pathlib import Path

from utils import log_init

from tcm import stage_ctx

from .. import theme as _th
from .._i18n import STRINGS as _S
from ..plot import PlotLegend
from ._pending import _cancel_pending, _schedule_pending

_lf = log_init.LoggingStyleAdapter(__name__)

_PLOT_STAGE_WATCH_MS = 2000  # a plot-owned stage bar with no load behind it must self-release


class AppPlotMixin:
    """Owns the single wrapping legend over the log and plot log/status callbacks."""

    # Class defaults: test hosts instantiate fragments via App.__new__ without __init__.
    _plot_stage_count: int = 0
    _plot_stage_owned: bool = False
    _plot_stage_text: str = ""  # caption of the newest claim (what a claim would show)
    _plot_stage_shown: str = ""  # caption actually on the bar/label (the first claim's)
    _plot_stage_texts: frozenset[str] = frozenset()  # every caption claimed since the last release
    _plot_stage_job = None
    _plot_stage_watch = None

    def _init_plot_ui(self) -> None:
        """Create the hidden legend frame over the log and bind hover timing."""
        self._plot_legend = PlotLegend(
            self._log,
            background=self._log.cget("bg"),
            help_text=_S.get("plot.legend.tooltip", ""),
            channel_status=_S.get("plot.legend.channel.status", ""),
            source_status=_S.get("plot.legend.source.status", ""),
            on_help=self._on_plot_legend_help,
            on_help_leave=self._cancel_dwell,
            on_status=self._set_status,  # Markdown: channel hints append reference text
        )
        self._plot_legend.place_forget()
        self._plot_legend_show_job = None
        self._plot_legend_hide_job = None
        self._plot_stage_count = 0
        self._plot_stage_owned = False
        self._plot_stage_text = ""
        self._plot_stage_shown = ""
        self._plot_stage_texts: set[str] = set()
        self._plot_stage_job = None
        self._plot_stage_watch = None
        self._plot_hover_tag_ready = False
        self._plot_link_x = False  # combine all plots by time (shared X window)
        self._log.bind("<Motion>", self._on_plot_legend_motion, add="+")
        self._log.bind("<Leave>", self._on_plot_legend_leave, add="+")

    def _on_plot_legend_help(self, text: str) -> None:
        """Arm the plot-operations dwell once while the pointer stays in the legend."""
        if self._dwell_widget is not self._plot_legend:
            self._dwell_widget = self._plot_legend
            self._arm_dwell(text, None)

    def _plot_legend_hot_rects(self) -> tuple[tuple[int, int, int, int], ...]:
        """Screen rects that reveal the legend: log top band and plot bottom half."""
        try:
            x0, y0 = self._log.winfo_rootx(), self._log.winfo_rooty()
            log_rect = (x0, y0, x0 + self._log.winfo_width(), y0 + _th.scaled(self._LOG_DEBUG_HOT_H))
        except tk.TclError:
            log_rect = None
        cs = self._pages.get(getattr(self, "_current", None))
        cv = getattr(getattr(cs, "_time_plot", None), "cv", None)
        try:
            if cv is not None and cv.winfo_ismapped():
                px, py = cv.winfo_rootx(), cv.winfo_rooty()
                pw, ph = cv.winfo_width(), cv.winfo_height()
                plot_rect = (px, py + ph // 2, px + pw, py + ph)  # lower half only
            else:
                plot_rect = None
        except tk.TclError:
            plot_rect = None
        return tuple(rect for rect in (log_rect, plot_rect) if rect is not None)

    def _pointer_over_plot_legend(self) -> bool:
        pw = self._pointer_widget()
        return pw is not None and self._within(pw, self._plot_legend)

    def _plot_has_data(self) -> bool:
        cs = self._pages.get(getattr(self, "_current", None))
        return bool(cs is not None and getattr(cs, "_plot_has_data", False))

    def _on_plot_legend_motion(self, event: tk.Event) -> None:
        """Delayed show/hide for the legend, mirroring the debug checkbox."""
        if getattr(self, "_current", None) is None:
            self._hide_plot_legend()
            return
        over = self._pointer_over_plot_legend()
        inside = any(
            self._in_rect(event.x_root, event.y_root, rect) for rect in self._plot_legend_hot_rects()
        )
        delay = getattr(self, "_log_status_fade_ms", 600)
        if inside or over:
            _cancel_pending(self.root, self, "_plot_legend_hide_job")
            self._plot_legend.set_collapsed(not over)  # only checked boxes until the frame is hovered
            self._sync_plot_legend_width()
            if not self._plot_legend.winfo_ismapped():
                _schedule_pending(self.root, self, "_plot_legend_show_job", delay, self._show_plot_legend)
            return
        _cancel_pending(self.root, self, "_plot_legend_show_job")
        if self._plot_legend.winfo_ismapped():
            _schedule_pending(self.root, self, "_plot_legend_hide_job", delay, self._hide_plot_legend)

    def _on_plot_legend_leave(self, _event: tk.Event | None = None) -> None:
        _cancel_pending(self.root, self, "_plot_legend_show_job")
        if self._plot_legend.winfo_ismapped():
            _schedule_pending(
                self.root,
                self,
                "_plot_legend_hide_job",
                getattr(self, "_log_status_fade_ms", 600),
                self._hide_plot_legend,
            )
        with suppress(tk.TclError):
            self.root.after_idle(self._collapse_plot_legend_if_outside)

    def _collapse_plot_legend_if_outside(self) -> None:
        """Drop unchecked boxes once the pointer truly leaves the legend."""
        if not self._pointer_over_plot_legend():
            self._plot_legend.set_collapsed(True)
            self._sync_plot_legend_width()

    def _bind_plot_hover(self, cs) -> None:
        """Add the plot canvas as a second legend hot zone (log band stays).

        The handler goes on a bindtag placed before the widget: the canvas
        ``_hover`` callback returns ``"break"`` for in-axes motion, which would
        otherwise suppress a later widget-level binding.
        """
        cv = getattr(getattr(cs, "_time_plot", None), "cv", None)
        if cv is None or getattr(cv, "_plot_hover_bound", False):
            return
        cv._plot_hover_bound = True  # type: ignore[attr-defined]
        tag = "PlotLegendHover"
        if not getattr(self, "_plot_hover_tag_ready", False):
            cv.bind_class(tag, "<Motion>", self._on_plot_legend_motion)
            # The canvas ``_hover`` binding returns "break", so the root motion
            # handler never sees the pointer over the graph; arm the stage-tree
            # auto-hide on the same pre-widget tag.
            cv.bind_class(tag, "<Motion>", self._on_stage_tree_motion, add="+")
            cv.bind_class(tag, "<Leave>", self._on_plot_legend_leave)
            self._plot_hover_tag_ready = True
        cv.bindtags((tag, *cv.bindtags()))

    def _bind_legend_events(self, widget: tk.Widget) -> None:
        """Bind hover leave/enter on the legend and every child checkbutton."""
        if getattr(widget, "_plot_legend_bound", False):
            return
        widget._plot_legend_bound = True  # type: ignore[attr-defined]
        widget.bind("<Enter>", self._on_plot_legend_motion, add="+")
        widget.bind("<Leave>", self._on_plot_legend_leave, add="+")
        for child in widget.winfo_children():
            self._bind_legend_events(child)

    def _plot_legend_width(self) -> int:
        """Visible-text width, capped at Run's left edge (full width without Run)."""
        cap = self._run_button_left() if hasattr(self, "_run_button_left") else 0
        cap = cap if cap > 1 else self._log.winfo_width()
        need = self._plot_legend.content_width()
        return max(1, min(cap, need)) if need else cap

    def _sync_plot_legend_width(self) -> None:
        """Reflow a visible legend after its checked set changed."""
        if not self._plot_legend.winfo_ismapped():
            return
        with suppress(Exception):
            self._plot_legend.place_configure(width=self._plot_legend_width(), relwidth=0.0)

    def _show_plot_legend(self) -> None:
        """Place the legend across the log top; the debug checkbox stays above it.

        Shown whenever a config page exists, data or not: the source selector is
        the way out of a bad or empty source, so it must never disappear with the
        graph.
        """
        self._plot_legend_show_job = None
        if getattr(self, "_current", None) is None:
            return
        with suppress(Exception):
            self._bind_legend_events(self._plot_legend)
            self._plot_legend.set_collapsed(True)
            self._plot_legend.place(
                in_=self._log,
                relx=0.0,
                rely=0.0,
                x=0,
                y=0,
                anchor="nw",
                width=self._plot_legend_width(),
                relwidth=0.0,
            )
            self._plot_legend.lift()
            if (cb := getattr(self, "_log_debug_cb", None)) is not None and cb.winfo_ismapped():
                cb.lift()

    def _hide_plot_legend(self) -> None:
        self._plot_legend_hide_job = None
        if self._pointer_over_plot_legend():
            return
        if any(self._in_rect(*self.root.winfo_pointerxy(), rect) for rect in self._plot_legend_hot_rects()):
            return
        with suppress(Exception):
            self._plot_legend.place_forget()
        self._plot_legend.set_collapsed(True)

    def _update_plot_legend(self, cs) -> None:
        """Rebuild the legend for the active config; hide it only without a page.

        The source selector is shown even before any data loads: a bad TSV or an
        empty page must not remove the only way back to the raw file.
        """
        if cs is None:
            with suppress(Exception):
                self._plot_legend.place_forget()
            with suppress(Exception):
                self._plot_legend.clear()
            return
        try:
            self._plot_legend.update_legend(
                cs._plot_visible_data(),
                cs._plot_selected,
                cs._active_plot_source(),
                cs._set_plot_selection,
                cs._set_plot_source,
                sources=cs._plot_source_options(),
                reason=cs._plot_legend_reason(),
                source_reasons=cs._output_bad_details(),
            )
            self._plot_legend._plot_legend_bound = False
            self._bind_legend_events(self._plot_legend)
            self._bind_plot_hover(cs)
            self._sync_plot_legend_width()
        except Exception:  # noqa: BLE001 - a legend failure must not break tab switching
            _lf.exception("plot legend update failed for {}", getattr(cs, "_page_stem", ""))

    def _on_plot_ready(self, stem: str) -> None:
        """A background trace load landed for *stem* — refresh the active legend."""
        if stem == getattr(self, "_current", None):
            self._update_plot_legend(self._pages.get(stem))
            with suppress(Exception):
                self.root.after_idle(self._place_run_button)  # after the canvas _sync places it

    def _on_plot_source(self, source, selected) -> None:
        """Copy a legend source/channel change to every tab that can show it without a read."""
        for stem, cs in getattr(self, "_pages", {}).items():
            if stem == getattr(self, "_current", None):
                continue
            with suppress(Exception):
                cs._adopt_plot_state(source, selected)

    def _stage_processed_files(self, stem: str) -> tuple[str, ...]:
        """Existing NC/TSV files attached to the active tab's Write rows.

        The stage tree already merges config-planned and journal-recorded paths;
        reusing it keeps the plot dropdown in sync with what the user sees and
        avoids a second, divergent discovery rule.
        """
        tree = getattr(self, "_stage_tree", None)
        if tree is None:
            return ()
        try:
            pcid = str(self._pcid_of(stem))
        except Exception:  # noqa: BLE001 - a not-yet-named tab simply has no extra files
            pcid = ""
        if pcid and str(getattr(tree, "pcid", "")) not in ("", pcid):
            return ()
        paths = (
            path
            for stage, sub in (("write", "nc"), ("write", "tsv"))
            if (iid := tree.iid_for(stage, sub))
            for path in tree.files_at(iid)
        )
        return tuple(dict.fromkeys(str(p) for raw in paths if (p := Path(raw)).is_file()))

    def _on_plot_loading(self, active: bool, text: str = "") -> None:
        """Show background plot paging in the stage progress bar.

        The bar belongs to the pipeline too: only claim it while no other stage
        progress is active, and release it only if our text still owns it.  A
        busy bar is retried shortly, so a load that starts during a scan still
        appears once the pipeline frees the bar (a transition-only claim used
        to be lost forever).
        """
        if (stage := getattr(self.rt, "progress_stage", None)) is None:
            return
        if active:
            self._plot_stage_count += 1
            self._plot_stage_text = text or _S.get("plot.drawing_by", "Drawing {kind}…").format(kind="TXT")
            self._plot_stage_texts = {*self._plot_stage_texts, self._plot_stage_text}
            _lf.debug("plot stage claim {} (count={})", self._plot_stage_text, self._plot_stage_count)
            self._claim_plot_stage()
            return
        self._plot_stage_count = max(0, self._plot_stage_count - 1)
        _lf.debug("plot stage release (count={})", self._plot_stage_count)
        if self._plot_stage_job is not None:
            with suppress(Exception):
                self.root.after_cancel(self._plot_stage_job)
            self._plot_stage_job = None
        if self._plot_stage_count:
            return
        # Last claim gone: clear every caption the plot ever put on the bar (a
        # second claim may have overwritten the shown text), owned or not, and
        # re-sync the label from the bar - the 300 ms poll re-prints the bar's
        # desc, so a leftover caption would otherwise renew itself forever.
        self._plot_stage_owned = False
        self._animate_plot_stage(False)
        _cur, total, desc = stage.snapshot()
        # total ≤ 1 is the sweep's own state (the fraction always has total > 1), so it
        # is ours even when the caption no longer matches what was recorded.
        if total <= 1 or desc in ("", self._plot_stage_shown, *self._plot_stage_texts):
            stage.set(0, 0, "")
        _lf.debug(
            "plot stage cleared: bar was ({}, {}, {!r}), caption {!r}",
            _cur,
            total,
            desc,
            self._plot_stage_shown,
        )
        self._plot_stage_shown, self._plot_stage_texts = "", set()
        with suppress(Exception):
            _cur, total, desc = stage.snapshot()
            self._prog_stage_text.config(text=self._translate_desc(desc) if total > 0 and desc else "")

    def _claim_plot_stage(self) -> None:
        """Show plot activity in the stage bar; retry while the pipeline owns it."""
        self._plot_stage_job = None
        if self._plot_stage_count <= 0 or self._plot_stage_owned:
            return
        stage = getattr(self.rt, "progress_stage", None)
        if stage is None:
            return
        _cur, total, _desc = stage.snapshot()
        if total > 0:  # the pipeline owns the bar right now: try again shortly
            if (root := getattr(self, "root", None)) is not None:
                with suppress(Exception):
                    self._plot_stage_job = root.after(300, self._claim_plot_stage)
            return
        self._plot_stage_owned = True
        stage.set(0, 1, self._plot_stage_text)
        self._plot_stage_shown = self._plot_stage_text  # what a later release must clear
        self._animate_plot_stage(True)
        with suppress(Exception):
            self._prog_stage_text.config(text=self._plot_stage_text)

    def _animate_plot_stage(self, active: bool) -> None:
        """Sweep the bar while a load has no meaningful denominator, restore it after.

        While sweeping, a watchdog re-checks that some sheet is really loading:
        a lost release must not leave the caption and the sweep on forever.
        """
        if (job := self._plot_stage_watch) is not None:
            self._plot_stage_watch = None
            with suppress(Exception):
                self.root.after_cancel(job)
        bar = getattr(self, "_prog_stage", None)
        if bar is None:
            return
        with suppress(Exception):
            if active:
                bar.start_indeterminate()
            else:
                bar.stop_indeterminate()
        if active and (root := getattr(self, "root", None)) is not None:
            with suppress(Exception):
                self._plot_stage_watch = root.after(_PLOT_STAGE_WATCH_MS, self._watch_plot_stage)

    def _watch_plot_stage(self) -> None:
        """Release a plot-owned stage bar that no sheet is loading behind (a lost release)."""
        self._plot_stage_watch = None
        if not self._plot_stage_owned:
            return
        if any(
            getattr(cs, "_plot_loading", False) or getattr(cs, "_plot_output_loading", False)
            for cs in getattr(self, "_pages", {}).values()
        ):
            self._animate_plot_stage(True)  # still loading: check again later
            if (stage := getattr(self.rt, "progress_stage", None)) is not None:
                _cur, _total, desc = stage.snapshot()
                if desc != self._plot_stage_shown:
                    # Another actor (stage-tree restore / set_cfg) overwrote the bar mid-load ⇒
                    # re-claim it so the drawing caption actually shows for this load.
                    stage.set(0, 1, self._plot_stage_shown)
                    with suppress(Exception):
                        self._prog_stage_text.config(text=self._plot_stage_shown)
            return
        _lf.warning("plot stage: releasing a bar with no load behind it")
        self._plot_stage_count = 0
        self._plot_stage_owned = False
        self._animate_plot_stage(False)
        if (stage := getattr(self.rt, "progress_stage", None)) is not None:
            _cur, _total, desc = stage.snapshot()
            if _total <= 1 or desc in ("", self._plot_stage_shown, *self._plot_stage_texts):
                stage.set(0, 0, "")
        with suppress(Exception):
            _cur, total, desc = stage.snapshot()
            self._prog_stage_text.config(text=self._translate_desc(desc) if total > 0 and desc else "")
        self._plot_stage_shown, self._plot_stage_texts = "", set()

    def _on_plot_progress(self, done: int, total: int) -> None:
        """Replace the sweep with a real chunk fraction once a plan is known."""
        if not self._plot_stage_owned or total <= 0:
            return
        stage = getattr(self.rt, "progress_stage", None)
        if stage is None:
            return
        _cur, _tot, desc = stage.snapshot()
        if desc != self._plot_stage_shown:  # a newer claim's caption never owns this bar
            return
        self._animate_plot_stage(False)
        stage.set(max(0, min(int(done), int(total) - 1 if total > 1 else 0)), total, self._plot_stage_shown)

    def _plot_run_begin(self) -> None:
        """Freeze every sheet plot and clear the previous output meta."""
        with stage_ctx.section("Plot", "freeze sheet plots for the run"):
            self.rt.run_plot_meta = None
            if isinstance(by_pcid := getattr(self.rt, "run_plot_meta_by_pcid", None), dict):
                by_pcid.clear()
            for cs in getattr(self, "_pages", {}).values():
                with suppress(Exception):
                    cs._begin_run_plot()

    def _plot_run_end(self, meta=None) -> None:
        """Restore paged plots; pass each probe its post-Write meta only."""
        pages = getattr(self, "_pages", {})
        by_pcid = getattr(self.rt, "run_plot_meta_by_pcid", None)
        by_pcid = by_pcid if isinstance(by_pcid, dict) else {}
        single_fallback = meta if len(pages) == 1 else None
        for stem, cs in pages.items():
            with suppress(Exception):
                cs._end_run_plot(by_pcid.get(self._pcid_of(stem), single_fallback))

    def _on_plot_hover(self, text: str) -> None:
        """Show pointer coordinates in the markdown status widget."""
        self._set_status(text)

    def _on_plot_log(self, text: str, color: str) -> None:
        """Write one colored coordinate line into the GUI log."""
        self.log_plot_click(text, color)

    def log_plot_click(self, text: str, color: str) -> None:
        """Insert *text* with *color* as the log line foreground."""
        log = self._log
        tag = f"plot_{color.lstrip('#').lower()}"
        with suppress(Exception):
            log.tag_configure(tag, foreground=color)
        log.config(state="normal")
        log.insert("end", f"{text}\n", (tag,))
        if getattr(self, "_log_autoscroll", False):
            log.see("end")
        log.config(state="disabled")
