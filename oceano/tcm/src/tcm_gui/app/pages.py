"""Page stack + rail sync for :class:`tcm_gui.app.App` — mixin.

Page stack + rail sync: tab lifecycle (select/context/remove/mute), scan and run result handlers, lazy per-row fill.
"""

from __future__ import annotations

import copy
import os
import re
import threading
import tkinter as tk
from contextlib import suppress
from pathlib import Path, PurePath
from queue import Empty
from tkinter import ttk
from typing import Any

from meta_finder.probe import ProbeStage, probe_path
from omegaconf import OmegaConf
from utils import errors, log_init

from tcm import _meta_pairs, config, csv_load, format, incl_calc, paths, stage_ctx, to_omegaconf
from tcm.states import ScanStage
from tcm_gui.cli_cfg import ensure_full_cfg, explicit_none, set_path

from .._browse_button import DATA_FILETYPES, BrowseButtonManager
from .._i18n import (
    STRINGS as _S,
)  # Chrome with auto-detection of OS locale if LANG=auto
from .._i18n import (
    fmt_status,
)
from ..const import (
    get_widget_meta,
    set_widget_meta,
)
from ..results import MetadataIdentity, RunResult, ScanList, ScanResult
from ..sheet import ConfigSheet
from . import reload
from .close import dirty_flags

_lf = log_init.LoggingStyleAdapter(__name__)


class ProbeTask:
    """Cooperative cancellation handle for one tab's staged metadata probe."""

    __slots__ = ("cancel_event", "last_snapshot", "stem")

    def __init__(self, stem: str) -> None:
        self.stem = stem
        self.cancel_event = threading.Event()
        self.last_snapshot = None

    def cancel(self) -> None:
        self.cancel_event.set()

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()


def higher_fs(calculated: float | None, processed: float | None) -> float | None:
    """Return *calculated* when it should replace ``raw.time_correction.fs``; never lower the grid.

    The GUI only raises the run config to the standardized determined frequency.
    ``None`` means nothing is written (equal/lower calculated or no calculated value).
    """
    return calculated if calculated is not None and (processed is None or calculated > processed) else None


def _split_joined_paths(text: str) -> list[str]:
    """Split a ``",".join`` of paths without mangling commas inside one path.

    Browse multi-select joins absolute paths with ``","`` (``B:\\…``), so a
    comma *inside* a single path (cruise ``251201_ABP64@i,t-chain``, experiment
    ``261217@ip7,11-18-stand``) is never followed by a drive — split only at
    ``",(?=X:\\\\)"``.  A whole string that exists on disk is one path even so;
    the naive split remains only as the relative-multi-list fallback (the
    joined string then cannot exist as a whole).
    """
    text = text.strip()
    if not text or "," not in text or Path(text).exists():
        return [text] if text else []
    if parts := [p.strip() for p in re.split(r",(?=[A-Za-z]:[\\/])", text) if p.strip()]:
        if len(parts) > 1:
            return parts
    return [p.strip() for p in text.split(",") if p.strip()]


def _explicit_out_path_disables(yaml_path: Path | None) -> set[str]:
    """Output-path model paths the on-disk run YAML sets to an explicit ``null``.

    The scan hands the GUI a **merged full** config where every output path
    key exists with the model default ``None`` — a user-disabled ``null`` is
    indistinguishable there.  The raw YAML is the only ground truth: it carries
    overrides only, so a key present with ``None`` is a real disable while an
    absent key is "unset → generated default".  Missing/unreadable YAML (e.g. a
    placeholder page) disables nothing.
    """
    if yaml_path is None or not (p := Path(yaml_path)).is_file():
        return set()
    try:
        document = OmegaConf.load(p)
    except Exception:
        _lf.debug("Cannot read output overrides from {} — assuming none disabled", p, exc_info=True)
        return set()
    return {
        dotted
        for entity, dotted in paths.PathLayout.ENTITY_CFG_PATH.items()
        if entity in paths.NC_DEFAULT_ENTITIES and explicit_none(document, dotted)
    }


def _fill_generated_out_paths(cfg: dict, explicitly_disabled: set[str] = frozenset()) -> None:
    """Fill missing (not explicitly disabled) NC output paths with generated defaults.

    Pure-dict helper (no Tk) — an absent or blank output path renders as its
    :func:`tcm.paths.resolve_out_default` default (gray) instead of empty/"disabled".
    *explicitly_disabled* names model paths the raw YAML set to ``null`` (see
    :func:`_explicit_out_path_disables`); a ``None`` returned by the resolver
    (file not needed: no positive ``dt_bins`` / binary output off, or unresolvable
    ``raw.path``) leaves the cell empty.
    """
    for entity in paths.NC_DEFAULT_ENTITIES:
        dotted = paths.PathLayout.ENTITY_CFG_PATH[entity]
        if dotted in explicitly_disabled:
            continue
        *parents, leaf = dotted.split(".")
        node = to_omegaconf.select_path(cfg, ".".join(parents))
        if not isinstance(node, dict):
            continue
        cur = node.get(leaf)
        if (cur is None or (isinstance(cur, str) and not cur.strip())) and (
            dv := paths.resolve_out_default(cfg, entity)
        ):
            node[leaf] = dv


def _deliver_lazy_fill(
    app: object,
    stem: str,
    time_ranges: list[str] | None,
    bdt: str | None,
    bst: str | None,
) -> None:
    """Hand a lazy-fill result to the main thread without touching Tk here.

    Tests run their synchronous Thread fake on the main thread and apply
    inline; real workers enqueue for ``AppPagesMixin._poll_lazy_fill`` —
    calling ``root.after`` from several worker threads is what made fast tab
    switching race.
    """
    if threading.current_thread() is threading.main_thread():
        app._apply_lazy_fill(stem, time_ranges, bdt, bst)
    elif (queue := getattr(app, "_lazy_fill_queue", None)) is not None:
        queue.put((stem, time_ranges, bdt, bst))
    else:
        _lf.debug("Lazy fill result dropped for {} — no main-thread queue", stem)


def _path_key_variants(path: Any) -> set[str]:
    """Return exact/absolute/normalized spellings for a cache-path lookup."""
    raw = str(path)
    variants = {raw}
    try:
        p = Path(raw).expanduser()
        variants.add(str(p.absolute()))
        variants.add(str(p.resolve()))
    except (OSError, ValueError):
        pass
    return {value for value in variants if value}


def _scan_snapshot_for(app: object, path: Any) -> Any | None:
    """Look up a scan snapshot with path-spelling tolerance.

    Scan writes exact config paths; a lazy fill may receive the same file with
    different separators/case or as an absolute path.  Compare normalized
    spellings instead of triggering a second physical probe on a false miss.
    """
    rt = getattr(app, "rt", None)
    cache = getattr(rt, "scan_metadata", None) if rt is not None else None
    if not isinstance(cache, dict) or not path:
        return None
    targets = {os.path.normcase(value) for value in _path_key_variants(path)}
    for key, snapshot in cache.items():
        if os.path.normcase(str(key)) in targets:
            return snapshot
        try:
            resolved = os.path.normcase(str(Path(str(key)).expanduser().resolve()))
        except (OSError, ValueError):
            continue
        if resolved in targets:
            return snapshot
    return None


def _deliver_probe_snapshot(app: object, stem: str, snapshot: Any, repaired: tuple | None = None) -> None:
    """Deliver one partial ProbeSnapshot without touching Tk from a worker.

    *repaired* is the ``(new_data_path, edges)`` outcome of a durable repair;
    the main thread applies it to the tab before the snapshot fields.
    """
    if threading.current_thread() is threading.main_thread():
        if (apply := getattr(app, "_apply_probe_snapshot", None)) is not None:
            apply(stem, snapshot, repaired)
            return
        # Minimal test host: flatten the final snapshot onto the legacy patcher.
        info = getattr(snapshot, "time_info", None)
        tr = (
            [str(info[0]).replace(" ", "T"), str(info[1]).replace(" ", "T")]
            if info and info[0] and info[1]
            else None
        )
        app._apply_lazy_fill(stem, tr, info[2] if info else None, info[3] if info else None)
    elif (queue := getattr(app, "_probe_queue", None)) is not None:
        queue.put((stem, snapshot, repaired))
    else:
        _lf.debug("Probe snapshot dropped for {} — no main-thread queue", stem)


def _set_window_title(app: Any) -> None:
    """Sync the OS window title with *app*'s currently selected tab."""
    stem = getattr(app, "_current", None)
    if stem is None and getattr(app, "_tab_of", None):
        stem = next(iter(app._tab_of))
    title = "TCM" if stem is None else f"TCM:{stem}"
    if (root := getattr(app, "root", None)) is not None:
        with suppress(Exception):
            root.title(title)


class AppPagesMixin:
    """Page stack + rail sync: tab lifecycle (select/context/remove/mute), scan and run result handlers, lazy per-row fill."""

    _nb_hovering: bool = False  # set by _on_rail_hover, read by _any_hovering

    def _select_tab(
        self,
        stem: str,
        lazy: bool = True,
        point: bool = True,
        arm_hide: bool = True,
    ) -> None:
        """Switch to *stem* page (rail click or programmatic).

        No events, no guards — the rail is the sole selection owner;
        tkraise() is the entire mechanism.  All pages stay mapped, so
        ConfigSheets keep their state across switches.  Clicking the shown
        tab is a no-op: a "switch" would destroy and reload its plot page.

        *point* remaps the stage tree to this tab and replays its journal
        snapshot; Run follow passes ``point=False`` to install a fresh plan
        itself.  *lazy=False* skips the per-row YAML fill (background follow
        must never write files during a Run).  *arm_hide=False* leaves the
        auto-hide timer alone — Ctrl+Tab must not hide a tree the pointer is
        keeping visible over Run/Pause or the progress rail.
        """
        if (frame := self._tab_of.get(stem)) is None:
            return
        if stem == self._current:
            # Clicking the shown tab is a no-op: a switch would destroy and
            # reload the same plot page for nothing.
            frame.tkraise()
            return
        # A click owns the target; a stale progress-column hover must not win.
        self._stage_tree_hover_stem = None
        # Capture the leaving tab's view state before the raise: expanded nodes
        # and scroll offset are copied onto the entering sheet (same layout).
        view_state = None
        if (old_stem := self._current) is not None and old_stem != stem:
            if (old_cs := self._pages.get(old_stem)) is not None and hasattr(old_cs, "capture_view_state"):
                try:
                    view_state = old_cs.capture_view_state()
                except Exception:
                    _lf.debug("View-state capture failed for {}", old_stem, exc_info=True)
        frame.tkraise()
        pages = getattr(self, "_pages", {})
        leaving_plot = None
        if old_stem is not None and (old_cs := pages.get(old_stem)) is not None:
            with suppress(Exception):
                leaving_plot = old_cs._plot_view_snapshot()  # kept for X sync + this tab's own restore
                old_cs._plot_saved_view = leaving_plot
            old_cs._plot_active = False
            with suppress(Exception):
                old_cs._cancel_plot_worker()
            with suppress(Exception):
                old_cs._cancel_output_worker()
            if not getattr(old_cs, "_plot_run_active", False):
                old_cs._plot_data = None
                old_cs._plot_page = None
            with suppress(Exception):
                old_cs._destroy_time_plot()
        self._current = stem
        if (new_cs := pages.get(stem)) is not None:
            new_cs._plot_active = True
            with suppress(Exception):
                new_cs._plot_adopt(leaving_plot)
            with suppress(Exception):
                new_cs._refresh_time_plot()
            self._update_plot_legend(new_cs)
        self._rail.set_selected(stem)
        _set_window_title(self)
        pcid = self._pcid_of(stem)
        tree_shown = getattr(self, "_stage_tree_shown", False)
        if (
            point
            and tree_shown
            and not getattr(self, "_run_active", False)
            and not getattr(self, "_scan_active", False)
        ):
            # The three plan getters each resolve the same config; memoise one
            # resolve for this tab remap (the biggest per-switch CPU cost).
            self._plan_memo = {}
            try:
                plan, subs = self._stage_plan_for(stem)
                totals = self._stage_totals_for(stem)
                proc_fn = getattr(self, "_proc_plan_for", None)
                proc_subs, dt_min_proc = proc_fn(stem) if callable(proc_fn) else (None, None)
                load_work = getattr(self, "_planned_load_work", lambda _stem: 0)(stem)
                st = getattr(self, "_stage_tree", None)
                keep = (
                    st is not None
                    and str(st.pcid) == str(pcid)
                    and st.plan_matches(
                        plan,
                        subs,
                        totals,
                        proc_subs=proc_subs,
                        dt_min_proc=dt_min_proc,
                        load_work=load_work,
                    )
                    and getattr(self, "_stage_tree_source", None) in ("live", "restore")
                )
                if not keep:
                    self._point_stage_tree(
                        stem,
                        pcid,
                        plan=plan,
                        write_subs=subs,
                        sub_totals=totals,
                        restore=True,
                        load_work=load_work,
                    )
            finally:
                self._plan_memo = None
        # During Run the tree follows rec.cfg (`_follow_run_record`) and must
        # not replay journal colors into a config awaiting reprocessing.
        # Deferred: fill time_ranges/burst for this row only (scan created stubs without reading files)
        if lazy:
            try:
                self._lazy_fill_for_stem(stem)
            except Exception:
                pass
        # Apply the leaving tab's view state after any lazy reload — a reload
        # rebuilds rows and would otherwise reset open flags / scroll.
        if view_state is not None:
            if (new_cs := self._pages.get(stem)) is not None and hasattr(new_cs, "apply_view_state"):
                try:
                    new_cs.apply_view_state(view_state)
                except Exception:
                    _lf.debug("View-state apply failed for {}", stem, exc_info=True)
        # A rail click while the tree is visible restarts its auto-hide timer;
        # Run follow (point=False) and keyboard cycling (arm_hide=False) must
        # not change whether the tree is currently shown.
        if point and tree_shown and arm_hide:
            if arm := getattr(self, "_arm_stage_tree_hide", None):
                arm()
            elif (root := getattr(self, "root", None)) is not None and (
                cb := getattr(self, "_hide_stage_tree_delayed", None)
            ):
                delay = getattr(self, "_log_status_fade_ms", 600)
                self._stage_tree_hide_job = root.after(delay, cb)

    def _update_window_title(self) -> None:
        """Sync the OS window title with the currently selected tab."""
        stem = getattr(self, "_current", None)
        if stem is None and getattr(self, "_tab_of", None):
            stem = next(iter(self._tab_of))
        title = "TCM" if stem is None else f"TCM:{stem}"
        if (root := getattr(self, "root", None)) is not None:
            with suppress(Exception):
                root.title(title)

    def _switch_config_tab(self, reverse: bool = False, steps: int = 1) -> str:
        """Cycle the visible config tab; wraps around at either end.

        *steps* moves several tabs at once (a coalesced Ctrl+Tab burst).
        Forward from no current tab selects the first one, reverse selects the
        last.  Returns ``"break"`` so Ctrl+Tab does not also move focus.
        """
        names = list(self._tab_of)
        if len(names) < 2:
            return "break"
        step = -abs(steps) if reverse or steps < 0 else abs(steps)
        current = self._current
        target = (
            (names.index(current) + step) % len(names)
            if current in names
            else (0 if step > 0 else len(names) - 1)
        )
        self._select_tab(names[target], arm_hide=False)
        return "break"

    def _switch_tab(self, delta: int = 1) -> str:
        """Directional alias — positive *delta* forward, negative backward."""
        return self._switch_config_tab(steps=delta)

    def _on_ctrl_tab(self, event=None) -> str:
        """Ctrl+Tab handler; coalesces a fast burst into one tab switch.

        The sheet binds this at widget level (tksheet's ``<Tab>`` binding would
        otherwise consume Ctrl+Tab and move the cell selection), while the root
        binding covers every other focused widget.  ``after_idle`` collects all
        presses queued in the same event-loop turn, so a held/repeated shortcut
        performs at most one expensive ``_select_tab``.
        """
        reverse = getattr(event, "keysym", "") == "ISO_Left_Tab" or bool(getattr(event, "state", 0) & 0x0001)
        step = -1 if reverse else 1
        if (root := getattr(self, "root", None)) is None:
            return self._switch_config_tab(steps=step)  # minimal test host
        self._pending_tab_switch = getattr(self, "_pending_tab_switch", 0) + step
        if getattr(self, "_tab_switch_job", None) is None:
            self._tab_switch_job = root.after_idle(self._flush_tab_switch)
        return "break"

    def _flush_tab_switch(self) -> None:
        """Apply the coalesced Ctrl+Tab burst once the event queue settles."""
        self._tab_switch_job = None
        steps, self._pending_tab_switch = getattr(self, "_pending_tab_switch", 0), 0
        if steps and getattr(self, "_tab_of", None):
            self._switch_config_tab(steps=steps)

    def _on_rail_context(self, stem: str, x_root: int, y_root: int) -> None:
        """Right-click menu on rail tab: Remove / Disable↔Enable / mode / combine plots."""
        if stem not in self._tab_of or self.wk.busy:
            return
        menu = tk.Menu(self.root, tearoff=0)
        muted = stem in self._disabled_tabs
        menu.add_command(
            label=str(_S.get("rail_ctx.remove", "Remove")), command=lambda: self._remove_tab(stem)
        )
        menu.add_command(
            label=str(
                _S.get("rail_ctx.enable", "Enable") if muted else _S.get("rail_ctx.disable", "Disable")
            ),
            command=lambda: self._set_tab_muted(stem, not muted),
        )
        # Mode toggle: simplified ↔ full editing mode (rebuilds sheets in place).
        if getattr(self, "_full_mode", False):
            mode_label = str(_S.get("rail_ctx.simple_mode", "Simple mode"))
            mode_cmd = lambda: self._switch_to_simple_mode()
        else:
            mode_label = str(_S.get("rail_ctx.full_mode", "Full mode"))
            mode_cmd = lambda: self._switch_to_full_mode()
        menu.add_command(label=mode_label, command=mode_cmd)
        try:
            menu.tk_popup(x_root, y_root)
        finally:
            menu.grab_release()

    def _plot_snapshots(self) -> dict:
        """Known view/extent per tab: live plot, saved view, else scan metadata X."""
        snaps = {}
        for stem, cs in getattr(self, "_pages", {}).items():
            snap = None
            with suppress(Exception):
                tp = getattr(cs, "_time_plot", None)
                snap = cs._plot_view_snapshot() if tp is not None and tp.xlim is not None else None
            snap = snap or getattr(cs, "_plot_saved_view", None)
            if snap is None:
                with suppress(Exception):
                    if (full := cs._full_plot_xlim()) is not None:
                        snap = {"xlim": full, "xfull": full}  # X is known from scan edges; Y is not
            if snap is not None:
                snaps[stem] = snap
        return snaps

    @staticmethod
    def _snap_xfull(snap: dict) -> tuple[float, float]:
        """A snapshot's own full X extent (older snapshots only carry the view)."""
        return tuple(snap.get("xfull") or snap["xlim"])

    def _set_plot_link(self, linked: bool) -> None:
        """Combine/split all plots by time (the plot menu checkbutton).

        Combining fits every known full X extent into one window and marks each
        tab linked, so any later X change (zoom, pan, reset) is copied to the
        others.  Splitting drops the link and returns every tab to its own
        maximum bounds; combining again returns to the shared window.
        """
        linked = bool(linked)
        if linked == getattr(self, "_plot_link_x", False):
            return
        snaps, pages = self._plot_snapshots(), getattr(self, "_pages", {})
        x = (
            (
                min(self._snap_xfull(s)[0] for s in snaps.values()),
                max(self._snap_xfull(s)[1] for s in snaps.values()),
            )
            if linked and snaps
            else None
        )
        self._plot_link_x = linked
        for stem, cs in pages.items():
            cs._plot_linked = linked
            tp = getattr(cs, "_time_plot", None)
            if tp is not None:
                tp.set_linked_x(x)
                if linked and x is not None:
                    tp.set_limits(xlim=x)
                    with suppress(Exception):
                        # The view jumped without a gesture: load the page for the shared
                        # window so its data (and the empty margins) actually render.
                        cs._on_view_changed(tuple(tp.xlim))
                elif not linked:
                    tp.reset_view()  # own maximum bounds again
            if (snap := snaps.get(stem)) is None:
                continue
            if linked and x is not None:
                cs._plot_saved_view = {**snap, "xlim": x, "home": False}
            elif not linked:
                y = snap.get("yfull") or snap.get("ylim")
                cs._plot_saved_view = {
                    **snap,
                    "xlim": self._snap_xfull(snap),
                    "ylim": None if y is None else tuple(y),
                    "home": True,
                }
        _lf.info("{}", "plots combined by time" if linked else "plots split")

    def _on_plot_view_changed(self, stem: str, xlim) -> None:
        """Linked plots: mirror the active plot's X window to every other tab."""
        if not getattr(self, "_plot_link_x", False):
            return
        for other, cs in getattr(self, "_pages", {}).items():
            if other == stem:
                continue
            tp = getattr(cs, "_time_plot", None)
            if tp is not None:  # normally only the active tab owns a canvas
                tp.set_linked_x(xlim)
                tp.set_limits(xlim=xlim)
            if (snap := getattr(cs, "_plot_saved_view", None)) is not None:
                cs._plot_saved_view = {**snap, "xlim": tuple(xlim), "home": False}

    def _remove_tab(self, stem: str) -> None:
        """Instant session-only drop: page + rail + progress + yaml-path state gone.

        YAML file stays on disk (next Scan re-discovers it); Run stems derive
        from ``_tab_of`` so the stem is excluded automatically.
        """
        if stem not in self._tab_of or self.wk.busy:
            return
        if (page := self._tab_of.pop(stem)) is not None:
            try:
                page.destroy()
            except Exception:
                pass
        self._pages.pop(stem, None)
        self._yaml_paths.pop(stem, None)
        self._disabled_tabs.discard(stem)
        if len(self._pages) <= 1 and getattr(self, "_plot_link_x", False):
            self._set_plot_link(False)  # the switch is gone from the menu: never stay linked invisibly
        _lf.info("Tab removed (session-only, yaml kept on disk): {}", stem)
        if nxt := self._rail.remove_tab(stem):
            self._select_tab(nxt)
        else:
            self._current = None
            _set_window_title(self)
        self._update_run_btn_state()  # last tab gone → Run off (also polled, but instant)

    def _set_tab_muted(self, stem: str, muted: bool) -> None:
        """Mute toggle: dim rail cell (✕), keep page; muted stems skip save+Run."""
        if stem not in self._tab_of:
            return
        (self._disabled_tabs.add if muted else self._disabled_tabs.discard)(stem)
        self._rail.set_tab_disabled(stem, muted)
        self._update_run_btn_state()  # all-muted ≡ no runnable tabs → Run off
        _lf.info("Tab {}: {}", stem, "disabled — skipped on Run" if muted else "enabled")

    def _on_rail_hover(self, name: str | None) -> None:
        """Rail hover callback — show yaml path in status bar; cancel dwell."""
        self._cancel_dwell()
        if name:
            self._nb_hovering = True
            if frame := self._tab_of.get(name):
                self._set_status(get_widget_meta(frame, "status"), raw=True)
        else:
            self._nb_hovering = False

    def _lazy_fill_for_stem(self, stem: str) -> None:
        """Deferred per-row edge/burst read (scan created stubs without file reads).

        Runs on first selection even when config ``time_ranges`` already holds
        the info_devices window: the file edges are the GUI default and must be
        held separately.  Only a completed read (including an empty result)
        suppresses the next attempt; missing ``time_ranges`` and burst are then
        patched into the sheet/YAML, while existing values stay untouched.
        """
        cs = self._pages.get(stem)
        if cs is None or getattr(cs, "_lazy_pending", False):
            return
        md = getattr(cs, "_metadata", None)
        burst_known = (
            isinstance(md, (list, tuple))
            and len(md) >= 10
            and not any(_meta_pairs.is_placeholder(md[i]) for i in (8, 9))
        )
        # Edges may already be known: ``_edge_time_range`` from scan generation or
        # ``_data_time_ranges`` from an earlier lazy read.  Never re-read the file
        # for them — only burst may still be missing.
        known_edges = getattr(cs, "_edge_time_range", None) or getattr(cs, "_data_time_ranges", None)
        if known_edges is not None and (burst_known or getattr(cs, "_lazy_burst_checked", False)):
            return  # both file edges and burst are already known for this path
        cfg = getattr(cs, "_cfg", None) or getattr(cs, "_data", None) or {}
        cs._lazy_pending = True  # type: ignore[attr-defined]
        if not (getattr(self, "_run_active", False) or getattr(self, "_scan_active", False)):
            with suppress(Exception):
                self._restore_path_lbl()  # a probe is active: no terminal 100% caption
        task = ProbeTask(stem)
        getattr(self, "_probe_tasks", {})[stem] = task  # type: ignore[attr-defined]

        def _work() -> None:
            read_cfg = (to_omegaconf.select_path(cfg, "raw") or {}) if isinstance(cfg, dict) else {}
            path_str = read_cfg.get("path", "")
            snapshot = None
            repaired = None
            try:
                if path_str and not task.cancelled:
                    cached = _scan_snapshot_for(self, path_str)
                    if cached is not None:
                        snapshot = cached
                        _lf.debug("Lazy fill {}: reused scan metadata for {}", stem, path_str)
                    else:
                        with csv_load.probe_repair_scope(path_str) as on_stage:
                            snapshot = probe_path(
                                path_str,
                                averaging_interval=read_cfg.get("averaging_interval"),
                                on_stage=on_stage,
                            )
                        repaired = getattr(on_stage, "repaired", None)
            except Exception:
                _lf.debug("Staged metadata probe failed for {}", stem, exc_info=True)
            finally:
                getattr(self, "_probe_tasks", {}).pop(stem, None)  # type: ignore[attr-defined]
            if snapshot is not None or repaired is not None:
                task.last_snapshot = snapshot
                _deliver_probe_snapshot(self, stem, snapshot, repaired)
            else:
                _deliver_lazy_fill(self, stem, None, None, None)

        threading.Thread(target=_work, daemon=True).start()

    def _apply_probe_snapshot(self, stem: str, snapshot: Any, repaired: tuple | None = None) -> None:
        """Apply independently available snapshot fields on the Tk main thread.

        A durable repair runs first: its renamed data path and new edges update
        the tab holders/cells, then the snapshot window fills the remaining gaps.
        """
        cs = self._pages.get(stem)
        if cs is None:
            return
        if repaired is not None:
            with suppress(Exception):
                reload.apply_data_edges(self, cs, *repaired)
        info = getattr(snapshot, "time_info", None) if snapshot is not None else None
        time_ranges = None
        bdt = bst = None
        if info and info[0] and info[1]:
            time_ranges = [str(info[0]).replace(" ", "T"), str(info[1]).replace(" ", "T")]
        if info:
            bdt = None if info[2] in ("-", None) else info[2]
            bst = None if info[3] in ("-", None) else info[3]
        if time_ranges is None and repaired is not None and repaired[1]:
            time_ranges = [str(v) for v in repaired[1]]  # keep the committed span, never wipe it to []
        cs._lazy_columns = tuple(getattr(snapshot, "columns", ()) or ())  # type: ignore[attr-defined]
        final = (
            snapshot.done((ProbeStage.LAYOUT, ProbeStage.COLUMNS, ProbeStage.EDGES, ProbeStage.BURST))
            if snapshot is not None
            else True
        )
        self._apply_lazy_fill(stem, time_ranges, bdt, bst, final=final)

    def _cancel_probe_tasks(self) -> None:
        """Cooperatively cancel tab probes before Run; apply already-queued snapshots."""
        for task in list(getattr(self, "_probe_tasks", {}).values()):
            with suppress(Exception):
                task.cancel()
        if (queue := getattr(self, "_probe_queue", None)) is not None:
            while True:
                try:
                    stem, snapshot, repaired = queue.get_nowait()
                except Empty:
                    break
                with suppress(Exception):
                    self._apply_probe_snapshot(stem, snapshot, repaired)

    def _poll_lazy_fill(self) -> None:
        """Apply one completed background lazy-fill result per poll tick.

        One sheet reload per 300 ms tick keeps a burst of finished workers from
        stalling the event loop when several tabs were visited quickly.
        """
        if (probe_queue := getattr(self, "_probe_queue", None)) is not None:
            try:
                stem, snapshot, repaired = probe_queue.get_nowait()
            except Empty:
                pass
            else:
                try:
                    self._apply_probe_snapshot(stem, snapshot, repaired)
                except Exception:
                    _lf.exception("Probe snapshot apply failed for {}", stem)
                return
        if (queue := getattr(self, "_lazy_fill_queue", None)) is None:
            return
        try:
            stem, time_ranges, bdt, bst = queue.get_nowait()
        except Empty:
            return
        try:
            self._apply_lazy_fill(stem, time_ranges, bdt, bst)
        except Exception:
            _lf.exception("Lazy fill apply failed for {}", stem)

    def _apply_lazy_fill(
        self,
        stem: str,
        time_ranges: list[str] | None,
        bdt: str | None,
        bst: str | None,
        *,
        final: bool = True,
    ) -> None:
        """Patch sheet cfg + YAML + metadata burst on the main thread. Idempotent.

        *final* is false for a partial snapshot: columns/edges are applied, but
        the pending guard stays armed for the remaining stages.
        """
        cs = self._pages.get(stem)
        if cs is None:
            return
        reloaded = False
        try:
            # Hold the file-edge window for raw.time_ranges defaults — the
            # live sheet cells may later be emptied by the user.  A final read
            # marks even an empty result as done so tab switches do not retry.
            if time_ranges is not None or final:
                with suppress(Exception):
                    cs._data_time_ranges = [str(v).strip() for v in (time_ranges or []) if str(v).strip()]
            config_dirty, metadata_dirty = dirty_flags(cs)
            if time_ranges and len(time_ranges) >= 2 and not (config_dirty or metadata_dirty):
                # Only a clean tab is a faithful view of _cfg: a late lazy fill
                # landing after a raw.time_ranges edit would otherwise write
                # file edges into _cfg/YAML and reload the sheet over the fix.
                # The held _data_time_ranges above already serves empty-cell
                # prefill, so dirty tabs keep their cells untouched.
                if hasattr(cs, "_cfg") and isinstance(cs._cfg, dict):
                    cur = to_omegaconf.select_path(cs._cfg, "raw.time_ranges")
                    if not cur or len(cur) < 2 or not cur[0] or not cur[1]:
                        set_path(cs._cfg, "raw.time_ranges", time_ranges)
                if yp := self._yaml_paths.get(stem):
                    if yp.is_file():
                        try:
                            from tcm.config_yaml import _ry as _ry

                            ry = _ry()
                            cur_y = ry.load(yp) or {}
                            cur_tr = to_omegaconf.select_path(cur_y, "raw.time_ranges")
                            if not cur_tr or len(cur_tr) < 2 or not cur_tr[0] or not cur_tr[1]:
                                set_path(cur_y, "raw.time_ranges", time_ranges)
                                ry.dump(cur_y, stream=yp.open(encoding="utf-8", mode="w"))
                        except Exception:
                            pass
                try:
                    view_state = cs.capture_view_state() if hasattr(cs, "capture_view_state") else None
                    cs.load(
                        cs._cfg,
                        full=self._full_mode,
                        config_root=config.Config,
                        metadata=getattr(cs, "_setups", None),
                        sync_status=getattr(cs, "_sync_status", None),
                        metadata_path=getattr(cs, "_metadata_path", None),
                        preserve_plot=True,  # same-path lazy reload: keep the visible bitmap
                    )
                    if view_state is not None:
                        cs.apply_view_state(view_state)
                    cs.sh.redraw()
                    reloaded = True
                except Exception:
                    pass
            # A late edge window must repaint tint/validation even when no reload
            # happened (dirty tab, or a completed read with no edges at all).
            if not reloaded:
                with suppress(Exception):
                    cs._apply_time_ranges_tint()
                    cs._apply_validations()
                    cs.sh.redraw()
            # Edges may land after the first page rendered: re-apply the plot
            # extent now, or navigation stays pinned to that first page.
            with suppress(Exception):
                cs._apply_plot_extent()
            # Lazy column materialisation for full-mode legacy/unscanned files.
            # Simplified mode intentionally hides raw.min/max, so inserting
            # rows there would reveal a section the mode contract omits.  New
            # rows bypass load()'s styling chain, so repaint them explicitly.
            columns = getattr(cs, "_lazy_columns", ())
            if (
                self._full_mode
                and columns
                and not (config_dirty or metadata_dirty)
                and hasattr(cs, "ensure_columns_for")
            ):
                try:
                    if cs.ensure_columns_for(columns):
                        for name in (
                            "_apply_styles",
                            "_apply_default_fg",
                            "_apply_node_label_colors",
                            "_apply_validations",
                        ):
                            if callable(style := getattr(cs, name, None)):
                                with suppress(Exception):
                                    style()
                        cs.sh.redraw()
                except Exception:
                    _lf.debug("Lazy column materialisation failed for {}", stem, exc_info=True)
            # Burst autofill rebuilds the metadata subtree from _setups; never do
            # that over uncommitted metadata cell edits (they live only in the
            # tksheet until commit, so the rebuild would silently drop them).
            if bdt is not None and bst is not None and not metadata_dirty:
                try:
                    if hasattr(cs, "autofill_burst") and cs.autofill_burst(bdt, bst, time_ranges=time_ranges):
                        cs._apply_metadata_dirty_label()  # type: ignore[attr-defined]
                        cs._apply_validations()  # type: ignore[attr-defined]
                        cs.sh.redraw()
                        self._rail.set_dirty(stem, False, True)
                except Exception:
                    pass
        finally:
            try:
                cs._lazy_pending = not final  # type: ignore[attr-defined]
                if final:
                    cs._lazy_burst_checked = True  # type: ignore[attr-defined]
                    if not (getattr(self, "_run_active", False) or getattr(self, "_scan_active", False)):
                        reader = getattr(self, "_reader", None)
                        if reader is not None and reader.ended:
                            self._set_done_path_caption(stage_key="path_state.scan")
                        else:
                            self._restore_path_lbl()
            except Exception:
                pass

    @staticmethod
    def _fmt_multi(files: tuple[str, ...]) -> str:
        """1 file → as-is;  N files → common-root/(rel1|rel2).

        Multiple YAML configs use the pipeline's canonical
        ``(stem1|stem2).yaml`` form: ``processing.run`` detects the ``.yaml``
        suffix (outside the alternation) and filters by the stems.

        Data files use ``(root, rel_pattern)``: the common root is filesystem
        only and each selected file is ``re.escape(rel.as_posix())`` in the
        alternation.  The pattern may therefore contain literal regex specials
        such as ``(tube)`` and may point below the root (``sub1/a.TXT``).
        """
        if len(files) == 1:
            return files[0]

        if all(PurePath(p).suffix.lower() == ".yaml" for p in files):
            parent = PurePath(files[0]).parent
            stems = (PurePath(p).stem for p in files)
            return f"{parent.as_posix()}/({'|'.join(stems)}).yaml"

        root = paths.common_root(files)
        if root is None:
            raise ValueError("Selected files must share a common root")
        names = [re.escape(PurePath(p).relative_to(root).as_posix()) for p in files]
        return f"{root.as_posix()}/({'|'.join(names)})"

    def _on_path_changed(self, _path: str) -> None:
        """PathField committed a new path — trigger scan with immediate overlay."""
        if getattr(self, "_scan_active", False) or self.wk.busy:
            # A late FocusOut commit (e.g. the same click that started Run)
            # must not start an ignored scan or clear the running log.
            _lf.info("Search-path change ignored — pipeline busy")
            self._path_field.set(getattr(self, "_last_scan_path", ""))
            self._sync_path_lbl_cursor()
            return
        self._begin_scan()
        try:
            self._apply_path_change()
        except Exception as exc:
            _lf.exception("Path commit handling failed")
            self._abort_scan(exc)

    def _apply_path_change(self) -> None:
        """Path-commit UI update + scan launch (the phase is already open)."""
        try:
            self._maybe_switch_to_full_mode()
        except Exception:
            pass
        try:
            self._anchor_dropdown.refresh(self._path_field.get().strip())
        except Exception:
            pass
        self._error_active = False
        self._path_field.set_error(False)  # fresh search attempt clears the failure mark
        self._hide_tip()
        self._initial_scan = True
        self._set_cfg_ui_disabled(False)  # search activity — drop the inert look
        # Show the stage row immediately (skip "Ready" → "Loading…" transition).
        # Status was already hard-cleared by _begin_scan.
        self._show_stage_progress()
        self._prog_stage_text.config(text=_S["stage.probe_metadata"])
        # The overall caption switches with the stage row above, not on the next poll.
        self._show_scan_caption()
        self._scan()

    def _scan(self) -> None:
        """Start a scan; a synchronous launch error ends the phase instead of stranding it."""
        self._begin_scan()
        try:
            self._scan_impl()
        except Exception as exc:
            _lf.exception("Scan start failed")
            self._abort_scan(exc)

    def _log_launch_args(self) -> None:
        """Mirror the process launch line into the GUI journal (survives log clears)."""
        _lf.debug("Launch arguments: {}", " ".join(self._original_argv))

    def _scan_impl(self) -> None:
        path = self._path_field.get().strip()
        if path and "," in path:
            # Shift+browse joins ``askopenfilenames()`` with "," and we support
            # multiple paths as a regex alternative ``parent/(a|b)`` via
            # ``_fmt_multi`` — split drive-aware (``_split_joined_paths``) so a
            # comma inside one path (cruise ``@i,t-chain``) survives intact.
            parts = tuple(_split_joined_paths(path))
            if len(parts) > 1 and all(Path(p).is_absolute() for p in parts):
                path = self._fmt_multi(parts)
                self._path_field.set(path)
                try:
                    self._anchor_dropdown.refresh(path)
                except Exception:
                    pass
        self._clear_log()
        self._log_launch_args()  # the clear must not erase the process launch line
        # Live path field — not the stale startup argv — drives the scan,
        # so a GUI browse selection of ``_raw`` rescans that directory.
        # YAML auto-detection (`.yaml`/`.yml` → `raw._yaml_path` filter)
        # happens in processing.run — no GUI-side plumbing needed.
        # An EMPTY path is forwarded as-is: it means "./" and the pipeline
        # owns the verdict (cli.call_in_raw_dir rejects anchors inside the
        # code project) — the failure surfaces like any other scan error
        # instead of freezing the "Loading…" stage.
        self._last_scan_path = path
        self.wk.scan(self._original_argv, path)
        # Enable Run as Pause during scan (even with no pages yet) so user can pause long discovery
        try:
            self._run_btn.config(state="normal", text=_S["run_btn.pause"])
            self._run_forced_during_scan = True
        except Exception:
            pass

    def _add_page(
        self,
        stem: str,
        cfg: dict,
        yaml_path: Path | None = None,
        metadata: list | None = None,
        sync_status: dict | None = None,
        metadata_path: str | None = None,
    ) -> None:
        frame = ttk.Frame(self._stack)
        frame.grid(row=0, column=0, sticky="nsew")  # all pages share cell (0,0)
        self._tab_of[stem] = frame
        # Status for rail hover — full yaml path, stem when no file backs the page.
        status_text = fmt_status(_S["tab.status"], path=yaml_path if yaml_path else stem)
        set_widget_meta(frame, status=status_text)
        self._rail.add_tab(stem)

        cs = ConfigSheet(frame, status_hint=_S["browse_btn.status_files"])
        # Widget-level Ctrl+Tab wins over tksheet's plain <Tab> cell navigation.
        for widget in (cs.sh.MT, cs.sh.RI, cs.sh.CH, cs.sh.TL):
            self._bind_ctrl_tab(widget)
        cs.sh.pack(fill="both", expand=True, padx=2, pady=2)
        cs._mgr = BrowseButtonManager(
            cs.sh,
            on_path_changed=lambda path: self._set_coefs_and_reload(stem, path),
            on_edit_restyler=cs._apply_edit_value,
            on_status=self._on_browse_status,
            status_hint=_S.get("sheet.raw.path", ""),
            filetypes=DATA_FILETYPES,
            dir_title="",
            on_click=self._hide_progress_widgets,
            on_end=self._unfreeze_status,
            on_pick=self._maybe_switch_to_full_mode,
        )
        if self._full_mode:
            # The scan merges the model over the run YAML, so every output path
            # arrives as ``None`` — read the raw YAML to tell a user-disabled
            # ``null`` (must stay empty) from an unset key (fill with default).
            explicitly_disabled = _explicit_out_path_disables(yaml_path)
            # Thin run YAMLs carry only overrides — backfill structured defaults so
            # _build_full renders every section, not just the ones present on disk.
            ensure_full_cfg(cfg)
            # Missing/blank (but not explicitly disabled) NC output paths →
            # render the generated default so the row is gray (default)
            # instead of empty/"disabled". Runs after backfill so an entirely
            # absent ``write.nc`` section is covered too. Paths the run cannot need
            # (no positive dt_bins / binary output off) resolve to None and
            # stay empty by design.
            _fill_generated_out_paths(cfg, explicitly_disabled=explicitly_disabled)
        cfg["_page_stem"] = stem
        cs.load(
            cfg,
            full=self._full_mode,
            config_root=config.Config,
            metadata=metadata,
            sync_status=sync_status,
            metadata_path=metadata_path,
            newly_generated=bool(sync_status and sync_status.get("newly_generated")),
        )
        cs._page_stem = stem
        # Visual sync indicator on time_ranges row (broader → warning fg) + hover detail
        if sync_status:
            try:
                cs.apply_time_ranges_sync_status(sync_status)
            except Exception:
                pass
        cs.on_hover_status = lambda msg, md=False: self._on_cell_status(cs, msg, md)
        cs.on_edit_begin = self._on_edit_begin
        cs.on_edit_end = self._on_edit_end
        cs.on_browse_pick = self._maybe_switch_to_full_mode
        cs.on_validity_change = self._update_run_btn_state
        cs._empty_area_hint = _S[
            "empty_area.synced"
            if yaml_path is not None
            else ("empty_area.unsaved_full" if self._full_mode else "empty_area.unsaved")
        ]
        # Pages may be created mid-scan: inherit the current pipeline mute.
        cs._hint_muted = bool(getattr(self, "_search_locked", False))
        self._pages[stem] = cs
        # Cross-tab metadata sync: a metadata mutation on this sheet fans out
        # to same-identity peers (same device file + pcid).  _metadata_identity
        # resolves the key; None → no sync (indeterminate).
        cs.on_metadata_changed = lambda: self._on_metadata_changed(cs)
        cs.on_instant_apply = lambda kind, stem=stem: self._on_instant_apply(stem, kind)
        cs.on_export_excel = lambda stem=stem: self._export_excel(stem)
        cs.on_plot_hover = self._on_plot_hover
        cs.on_plot_log = self._on_plot_log
        cs.on_plot_loading = self._on_plot_loading
        cs.on_plot_progress = self._on_plot_progress
        cs.on_plot_ready = lambda stem=stem: self._on_plot_ready(stem)
        cs.on_plot_source = self._on_plot_source
        cs.on_plot_view = lambda xlim, stem=stem: self._on_plot_view_changed(stem, xlim)
        cs.on_plot_link = self._set_plot_link
        cs.plot_link_state = lambda: getattr(self, "_plot_link_x", False)
        cs.plot_link_available = lambda: len(self._pages) > 1  # one tab: nothing to combine
        cs._plot_linked = getattr(self, "_plot_link_x", False)  # a tab added mid-link joins it
        cs.plot_extra_files = lambda stem=stem: self._stage_processed_files(stem)
        cs.on_hover_dwell = lambda msg: self._arm_dwell(msg, None)

    def _metadata_identity(self, cs: ConfigSheet) -> tuple[str, str | None] | None:
        """Key that decides whether two tabs share one ``info_devices.yaml``.

        ``(device_path, pcid)`` — device path is the *edited* root cell (the
        user may have browsed a different file on this tab → it detaches);
        pcid is the canonical probe id.  ``None`` when either is missing
        (no metadata, indeterminate name) — such a tab neither syncs nor
        receives.  Different file or different probe ⇒ independent configs.
        """
        path = cs.get_metadata_path().strip()
        if not path:
            return None
        stem = getattr(cs, "_page_stem", "") or ""
        pcid = format.to_pcid_from_name(format.stem_to_pcid(stem)) if stem else None
        return MetadataIdentity(path, pcid)

    def _on_metadata_changed(self, src: ConfigSheet) -> None:
        """Fan out src's metadata model to every same-identity peer.

        Peer's ``apply_metadata_setups`` rebuilds its subtree with programmatic
        refill semantics (clean, no echo).  Coef-only edits never reach here —
        ``_notify_metadata_changed``'s hash guard leaves them silent.
        """
        key = self._metadata_identity(src)
        if key is None:
            return
        # Fan-out must use edited cell values (from sheet), NOT src._setups —
        # the internal model is only updated on structural changes (splits),
        # while cell edits live in the tksheet until the next rebuild.
        edited = src.get_edited_metadata_setups()
        nums = [num for num, _ in (getattr(src, "_setups", None) or [])]
        setups = (
            [[nums[i] if i < len(nums) else i, copy.deepcopy(arr)] for i, arr in enumerate(edited)]
            if edited
            else []
        )
        # Propagate dirty flag: if source metadata is dirty, peers must be dirty too
        src_dirty = src.is_metadata_dirty()
        for stem, cs in self._pages.items():
            cs_key = self._metadata_identity(cs)
            if cs is src:
                continue
            if cs_key != key:
                continue
            try:
                cs.apply_metadata_setups(setups, dirty=src_dirty)
            except Exception:
                _lf.exception("metadata sync: failed to apply to tab {}", stem)

    def _set_coefs_and_reload(self, stem: str, coefs_path: str) -> None:
        """Called from ConfigSheet when the ``coefficients.path`` cell changes."""
        cs = self._pages.get(stem)
        if not cs or not coefs_path.strip():
            return
        # Page stem is a corrected-filename stem (e.g. "i_90"), not the canonical
        # pcid ("i90") — normalize before resolving the coefs table name
        tbl = format.pcid_to_raw_name(format.to_pcid_from_name(format.stem_to_pcid(stem)))
        try:
            coefs = incl_calc.coefs.get_coefs(_split_joined_paths(coefs_path), tbl)
        except Exception:
            with stage_ctx.section("Coefs", "{}: {} ({})", stem, coefs_path, tbl):
                _lf.exception("Failed to load coefficients from {}", coefs_path)
            return
        # Confirmed coefs path = config change: the commit point for Ctrl-mode
        # escalation.  Doing this at browse click would also fire on Esc/cancel.
        try:
            self._maybe_switch_to_full_mode()
        except Exception:
            pass
        # Source attribution stashed by get_coefs (consumed once, as in
        # get_coefs_from_cfg): distinguishes a file load from the defaults
        # fallback, which must never silently pose as a reload.
        src = getattr(incl_calc.coefs.get_coefs, "_src", None) or {}
        incl_calc.coefs.get_coefs._src = None
        from_file = sorted(src.get("from_file") or ())
        source = Path(src["file"]).name if src.get("file") else coefs_path.strip()
        if from_file:
            with stage_ctx.section(
                "Coefs",
                "{}: {} → {} coefficients {} date={}",
                stem,
                source,
                len(from_file),
                from_file,
                coefs.get("date") or "unset",
            ):
                pass
        else:
            with stage_ctx.section(
                "Coefs", "{}: {} (tbl={}) — no coefficient group loaded, values unchanged", stem, source, tbl
            ):
                pass
        # get_coefs returns numpy arrays; cfg models the run YAML (plain lists)
        from tcm.config_yaml import _deep_merge

        # The merge below only serves the display rebuild: capture the
        # pre-reload YAML baseline + snapshot first, and restore both after
        # load, so the bundle save diffs the loaded coefs/path as changed
        # leaves (persisted to the run YAML on Run) instead of treating the
        # mutated baseline as already-saved state — and stays dirty.
        import copy

        baseline_coefs = copy.deepcopy(to_omegaconf.select_path(cs._cfg, "coefficients") or {})
        with suppress(Exception):
            snap = cs._data_snapshot()
        set_path(cs._cfg, "coefficients.path", coefs_path)
        _deep_merge(
            cs._cfg.setdefault("coefficients", {}),
            config.nest_prepare(to_omegaconf.to_omegaconf_compatible_types(coefs)),
        )
        view_state = cs.capture_view_state() if hasattr(cs, "capture_view_state") else None
        cs.load(cs._cfg, full=self._full_mode, config_root=config.Config, preserve_plot=True)
        if view_state is not None:
            cs.apply_view_state(view_state)
        if isinstance(getattr(cs, "_cfg", None), dict) and "coefficients" in cs._cfg:
            cs._cfg["coefficients"] = baseline_coefs
        with suppress(Exception):
            if snap is not None:
                cs._snap, cs._snap_rev = snap, -1

    def _on_scan_list(self, scan: ScanList) -> None:
        """Parent with multiple ``_raw`` anchors — list-fill only, no processing.

        Shows the anchor count and auto-selects the first anchor for tab-fill
        (no ``cfg_proc`` at the parent).  The parent trigger is logged before
        field replacement.
        """
        try:
            parent, anchors = scan.parent, scan.anchors
            # Reset any forced Run→Pause from the lightweight list scan
            if getattr(self, "_run_forced_during_scan", False):
                try:
                    self._run_btn.config(state="disabled", text=_S["run_btn.text"])
                except Exception:
                    pass
                self._run_forced_during_scan = False
            if not anchors:
                self._on_scan_error(RuntimeError("No _raw anchors found"))
                return
            # Log the parent trigger and the selected first anchor; the full
            # anchor list is DEBUG detail.
            first_anchor = anchors[0]
            if parent:
                _lf.info("Scan list: {} anchors for {} (first={})", len(anchors), parent, first_anchor)
            else:
                _lf.info("Scan list: {} anchors (first={})", len(anchors), first_anchor)
            _lf.debug("Scan list anchors: {}", ", ".join(str(a) for a in anchors))
            self._set_overall_text(f"Found {len(anchors)} anchors — loading first…")
            self._set_status(f"Found {len(anchors)} anchors, loading {anchors[0].parent.name}…", raw=True)
            # Feed the inherent path-cell dropdown; the number appears in _path_lbl
            try:
                self._anchor_dropdown.set_paths([str(a) for a in anchors])
                # Clickable caption only when a pick list exists (2+ anchors).
                self._sync_path_lbl_cursor()
            except Exception:
                pass
            # Update path_field to the anchor (so subsequent scans/tabs use anchor, not parent)
            try:
                self._path_field.set(str(first_anchor))
                self._anchor_dropdown.refresh(str(first_anchor))
            except Exception:
                pass
            # Trigger tab-fill scan for the single anchor (this will call processing.run with eager=False stubs)
            self._last_scan_path = str(first_anchor)
            self.wk.scan(self._original_argv, str(first_anchor))
            # Re-enable Run→Pause for the upcoming tab-fill scan
            try:
                self._run_btn.config(state="normal", text=_S["run_btn.pause"])
                self._run_forced_during_scan = True
            except Exception:
                pass
        except Exception as exc:
            self._on_scan_error(exc)

    def _on_anchor_dropdown_select(self, path: str) -> None:
        """Inherent path-cell dropdown commit — rescan the picked anchor for tab-fill."""
        sel = (path or "").strip()
        if not sel or getattr(self, "_scan_active", False) or self.wk.busy:
            return
        self._begin_scan()
        try:
            try:
                self._path_field.set(sel)
                self._anchor_dropdown.refresh(sel)
            except Exception:
                pass
            self._last_scan_path = sel
            _lf.info("Anchor selected: {}", sel)
            self._set_overall_text(f"Loading {Path(sel).parent.name}…")
            self._set_status(f"Loading {Path(sel).parent.name}…", raw=True)
            self.wk.scan(self._original_argv, sel)
            try:
                self._run_btn.config(state="normal", text=_S["run_btn.pause"])
                self._run_forced_during_scan = True
            except Exception:
                pass
        except Exception as exc:
            _lf.exception("Anchor rescan start failed")
            self._abort_scan(exc)

    def _on_scan_error(self, exc: BaseException) -> None:
        try:
            self._path_field.set_error(True)  # failed search — red fg on the search path
            self._surface_error(exc, _S["error.scan"])
            self._fail_stage_tree()
            # Reset state to DEFAULT and clear progress so _poll_progress shows default text.
            self._cfg_state = ScanStage.DEFAULT
            self._cfg_detail = ""
            self.rt.progress_overall.set(0, 0, "")
            self._set_overall_text(self._default_stage_text())
            # No configs from ANY successful scan (placeholder never enters
            # _yaml_paths) → back to the inert look until a valid path.
            if not self._full_mode and not self._yaml_paths:
                self._set_cfg_ui_disabled(True)
            # Scan failed after we forced Run→Pause for pausing — disable again
            if getattr(self, "_run_forced_during_scan", False):
                try:
                    self._run_btn.config(state="disabled", text=_S["run_btn.text"])
                except Exception:
                    pass
                self._run_forced_during_scan = False
            else:
                try:
                    self._update_run_btn_state()
                except Exception:
                    pass
            with suppress(Exception):
                motion = getattr(self, "_on_stage_tree_motion", None)
                if callable(motion):
                    motion()
        finally:
            self._end_scan()
            with suppress(Exception):
                motion = getattr(self, "_on_stage_tree_motion", None)
                if callable(motion):
                    motion()

    def _on_scan_ok(self, result: ScanResult | None) -> None:
        """Scan result handler — always leaves the scan phase, even on a malformed result."""
        try:
            # A repair replaced entered files during generation: the search
            # field names the corrected replacements (alternation) now.
            if new_search := getattr(self.rt, "search_path", None):
                self.rt.search_path = None
                if new_search != self._path_field.get():
                    with suppress(Exception):
                        self._path_field.set(new_search)
                        _lf.info("Search path updated to the repaired file names: {}", new_search)
            self._apply_scan_result(result)
        finally:
            self._end_scan()
            with suppress(Exception):
                motion = getattr(self, "_on_stage_tree_motion", None)
                if callable(motion):
                    motion()

    def _on_scan_cancelled(self, _payload=None) -> None:
        """User stopped the Scan: leave the phase, then start the queued Run, if any."""
        try:
            self.rt.progress_overall.set(0, 0, "")
            self._cfg_state = ScanStage.DEFAULT
            self._cfg_detail = ""
            self._set_overall_text(self._default_stage_text())
            with suppress(Exception):
                self._run_btn.config(text=_S["run_btn.text"])
            with suppress(Exception):
                self._update_run_btn_state()
        finally:
            self._end_scan()
            self._scan_cancel_requested = False
            self._run_forced_during_scan = False
        if getattr(self, "_pending_run", False):
            self.root.after(100, self._start_pending_run)

    def _apply_scan_result(self, scan: ScanResult | None) -> None:
        """Apply a typed scan payload; the worker normalises raw tuples once."""
        if scan is None:
            return
        if not scan.collected:
            # Empty scan result: do not touch tabs/pages — delegate to the
            # standard error recovery path (see _on_scan_error).  Message-only
            # UserInputError in English (it lands in the log): files were
            # found, every candidate config was skipped — the log lines above
            # name the reason per candidate.
            _lf.error("Scan collected no configs for {}", self._path_field.get())
            self._on_scan_error(
                errors.UserInputError(
                    f"No configs collected for {self._path_field.get()}: data files were found, "
                    "but every candidate config was skipped — the log lines above name the reason "
                    "(stale config, raw.path mismatch, or a config name that identifies no probe)"
                )
            )
            return
        # Burst GET is metadata, not input — scan returns it for display only (write on Run)
        # Preload device metadata for ``metadata`` node (frozen build includes meta_finder).
        # DRY: device-dir + file lookup via App helper (also used by _write_metadata).
        device_meta_bundle = self._load_device_meta()
        device_meta = device_meta_bundle.content
        metadata_path = device_meta_bundle.path

        self._error_active = False
        self._path_field.set_error(False)
        self._hide_tip()
        for frame in self._tab_of.values():
            frame.destroy()
        self._pages.clear()
        self._yaml_paths.clear()
        self._disabled_tabs.clear()  # fresh scan — old mutes/removes don't carry over
        self._tab_of.clear()
        self._rail.clear()
        self._set_cfg_ui_disabled(False)  # scanned configs exist — active from first paint
        self._current = None

        for stem, yp, cfg_dc in scan.collected:
            cfg = OmegaConf.to_container(cfg_dc, resolve=True)
            execution = to_omegaconf.select_path(cfg, "control.execution")
            if execution and execution.get("return_") == config.Return.CFG_FROM_ARGS:
                execution["return_"] = str(config.Return.END)
            # Scan sidecars: add empty `min`/`max` leaves for every canonical
            # data column, preserving any user-entered threshold values.
            read_cfg = to_omegaconf.select_path(cfg, "raw")
            scan_path = (read_cfg or {}).get("path")
            rt = getattr(self, "rt", None)
            columns = getattr(rt, "scan_columns", {}).get(str(scan_path), ()) if scan_path and rt else ()
            if columns and isinstance(read_cfg, dict):
                for limit in ("min", "max"):
                    current = read_cfg.get(limit)
                    if isinstance(current, dict) or current is None:
                        read_cfg[limit] = {**{column: None for column in columns}, **(current or {})}
            self._yaml_paths[stem] = Path(yp)
            md = reload.meta_for_stem(stem, device_meta)
            # Burst GET autofill for display (scan) — missing metadata only, no file write yet
            burst_filled = False
            if scan.bursts and stem in scan.bursts:
                bdt, bst = scan.bursts[stem]

                def _is_ph(v: Any) -> bool:
                    return v in ("?", "-", "", None)

                # Only a *real* (non-placeholder) burst value from the scan is
                # new information worth persisting.  Scan reports continuous
                # deployments as "-" (itself a placeholder), so filling a "?" /
                # missing cell with "-" must not flip the metadata dirty flag —
                # otherwise every trimmed info_devices.yaml (burst fields omitted)
                # becomes dirty on a plain scan and Run rewrites an identical file.
                _scan_has_real_burst = not (_is_ph(bdt) and _is_ph(bst))
                if md is None:
                    md = [[0, [None] * 11]]
                    tr = to_omegaconf.select_path(cfg, "raw.time_ranges") or []
                    if len(tr) >= 2:
                        md[0][1][6], md[0][1][7] = tr[0], tr[1]
                    md[0][1][8], md[0][1][9] = bdt, bst
                    burst_filled = _scan_has_real_burst
                else:
                    arr = md[0][1]
                    if len(arr) < 11:
                        arr = list(arr) + [None] * (11 - len(arr))
                        md[0][1] = arr
                    cur_bdt = arr[8] if len(arr) > 8 else None
                    cur_bst = arr[9] if len(arr) > 9 else None
                    if (
                        _scan_has_real_burst
                        and (_is_ph(cur_bdt) or _is_ph(cur_bst))
                        and (str(cur_bdt) != str(bdt) or str(cur_bst) != str(bst))
                    ):
                        arr[8], arr[9] = bdt, bst
                        burst_filled = True
            ss = scan.sync_result.get(stem) if scan.sync_result else None
            self._add_page(
                stem,
                cfg,
                yaml_path=Path(yp),
                metadata=md,
                sync_status=ss,
                metadata_path=str(metadata_path) if metadata_path else None,
            )
            cs = self._pages.get(stem)
            # File edges are already known from the scan snapshot: seed them now
            # so time_ranges tint/validation is correct before the tab is opened
            # (an old config would otherwise keep its stale window until a lazy read).
            if cs is not None and scan_path and (snapshot := _scan_snapshot_for(self, scan_path)) is not None:
                if (info := getattr(snapshot, "time_info", None)) and info[0] and info[1]:
                    cs._data_time_ranges = [str(info[0]).replace(" ", "T"), str(info[1]).replace(" ", "T")]
                    with suppress(Exception):
                        cs._apply_time_ranges_tint()
                        cs._apply_validations()
                        cs.sh.redraw()
            # Mark burst-autofilled sheet dirty so Run persists it to info_devices.yaml
            if burst_filled and cs is not None:
                cs._metadata_unsaved = True
                with suppress(Exception):
                    cs._apply_metadata_dirty_label()
                    cs._apply_validations()
                    cs.sh.redraw()
                # Ensure rail shows metadata dirty (config stays clean)
                self._rail.set_dirty(stem, False, True)
        if self._tab_of:  # top tab gets rail indicator + the raised (visible) page
            self._select_tab(next(iter(self._tab_of)))
        # Restore stage tree from the last run's journal (if present).  The
        # outcome is logged at INFO so a fresh user can tell whether the log
        # panel/tree can show history and why not.
        reader = self._reader = None
        try:
            from tcm import paths

            from .. import journal

            data_dir = paths.find_dir_raw_absolute(Path(self._path_field.get()))
            log_dir = data_dir / journal.LOG_SUBDIR
            reader = self._reader = journal.Reader.open(data_dir)
            self._journal_error = ""
            if reader is None:
                _lf.info("Journal: no log directory at {} — stage tree history unavailable", log_dir)
            else:
                _lf.info(
                    "Journal: latest run {}, {} probe(s), ended={}",
                    reader.latest,
                    len(reader.probes),
                    reader.ended,
                )
            self._stage_tree_h = 0
            self._restore_stage_tree()
        except Exception:
            _lf.exception("Journal: scan-time restore failed")
        self._cfg_state = ScanStage.DONE
        self._cfg_detail = ""
        self._initial_scan = False
        # Clear scan progress so the stage row collapses on next poll.
        self.rt.progress_stage.set(0, 0, "")
        if (chunk := getattr(self.rt, "progress_chunk", None)) is not None:
            chunk.set(0, 0, "")
        # A scan must not inherit the last run's hierarchy text (e.g. the final
        # Time_corr leaf): the overall snapshot otherwise outranks _cfg_state
        # inside _poll_progress and replaces the i18n scan caption.
        if (overall := getattr(self.rt, "progress_overall", None)) is not None:
            overall.set(0, 0, "")
        # Scan done — show "Ready" now.
        self._set_status(_S["status.ready"], raw=True)
        self._set_overall_text(self._translate_scan_stage(self._cfg_state))
        if reader is not None and reader.ended:
            self._set_done_path_caption(stage_key="path_state.scan")
        else:
            self._restore_path_lbl()
        try:
            self._run_btn.config(text=_S["run_btn.text"])
        except Exception:
            pass
        self._update_run_btn_state()
        self._run_forced_during_scan = False
        with suppress(Exception):
            motion = getattr(self, "_on_stage_tree_motion", None)
            if callable(motion):
                motion()

    def _set_done_path_caption(self, *, stage_key: str = "path_state.proc_done") -> None:
        """Show the terminal global state as ``{stage}: {done}`` (never a bare 100%).

        *stage_key* is ``path_state.scan`` after a scan or ``path_state.proc_done``
        after a run; the done marker comes from ``done`` in the active locale.
        """
        self._set_path_lbl_progress(None, _S.get(stage_key, ""), fit=True)

    def _on_run_done(self, run: RunResult) -> None:
        try:
            self._run_active = False
            self._plot_run_end(getattr(self.rt, "run_plot_meta", None))
            self._error_active = False
            self._hide_tip()
            self._run_btn.config(text=_S["run_btn.text"])
            # Collapse the stage progress row; the final summary lives in the
            # distinct Done log line, the path caption shows the terminal state.
            self._hide_stage_progress()
            self.rt.progress_stage.set(0, 0, "")
            if (chunk := getattr(self.rt, "progress_chunk", None)) is not None:
                chunk.set(0, 0, "")
            self._cfg_state = ScanStage.DONE
            self._cfg_detail = ""
            self._set_overall_text(self._translate_scan_stage(self._cfg_state))
            self._set_done_path_caption()
            self.rt.progress_overall.set(0, 0, "")
            self._reader = None
            failed_active = getattr(self, "_stage_tree_pcid", None) in (run.failed or [])
            if failed_active:
                self._stage_tree_error_pcid = self._stage_tree_pcid
            if (st := getattr(self, "_stage_tree", None)) is not None:
                try:
                    if failed_active:
                        st.fail()
                    else:
                        st.finish()
                except Exception:
                    pass
            reload.reload_tabs_after_run(self, run.processed or [], run.rebinds)
            # Update tksheet metadata Burst_dt/t with the robust (median) mean of
            # the values collected during the run.  Do NOT write info_devices.yaml
            # here — mark the metadata dirty when it differs so the user is asked
            # to save on close (or Run persists it as usual).
            try:
                from tcm import processing as _proc_mod

                burst_mean = getattr(_proc_mod, "_LAST_BURST_MEAN", None)
            except Exception:
                burst_mean = None
            if isinstance(burst_mean, (tuple, list)) and len(burst_mean) == 2:
                # Zero/None means no usable burst interval (continuous deployment or no gap):
                # do not overwrite existing metadata with placeholder zeros.
                if any(burst_mean):
                    for stem, cs in list(self._pages.items()):
                        try:
                            if hasattr(cs, "update_burst_values") and cs.update_burst_values(
                                *burst_mean, force=True
                            ):
                                self._rail.set_dirty(stem, bool(cs.is_dirty), True)
                        except Exception:
                            pass
            # Offer the determined sampling frequency in raw.time_correction.fs + the metadata comment.
            try:
                from tcm import processing as _proc_mod

                fs_by_pcid = getattr(_proc_mod, "_LAST_FREQ_BY_PCID", {}) or {}
                fs_used_by_pcid = getattr(_proc_mod, "_LAST_USED_FREQ_BY_PCID", {}) or {}
                fs_mean = getattr(_proc_mod, "_LAST_FREQ_MEAN", None)
                fs_used_mean = getattr(_proc_mod, "_LAST_USED_FREQ_MEAN", None)
            except Exception:
                fs_by_pcid, fs_used_by_pcid, fs_mean, fs_used_mean = {}, {}, None, None
            for stem, cs in list(self._pages.items()):
                fs_calc = fs_by_pcid.get(stem, fs_mean)
                if fs_calc is None:
                    continue
                fs_used = fs_used_by_pcid.get(stem, fs_used_mean)
                fs_offer = higher_fs(fs_calc, fs_used)
                try:
                    changed = False
                    if fs_offer is not None and hasattr(cs, "update_input_value"):
                        changed = cs.update_input_value("fs", fs_offer) or changed
                    if hasattr(cs, "update_fs_comment"):
                        changed = cs.update_fs_comment(fs_calc, fs_used) or changed
                    if changed:
                        self._rail.set_dirty(stem, bool(cs.is_dirty), True)
                except Exception:
                    pass
        finally:
            self._set_search_locked(False)
            self._user_act_span(True)  # the screen is the user's again
            # A Run just finished: if the pointer still rests on the Run button
            # (or another trigger) the stage tree should arm itself without
            # waiting for a physical <Motion> event.
            with suppress(Exception):
                motion = getattr(self, "_on_stage_tree_motion", None)
                if callable(motion):
                    motion()
