"""The workbench itself: one Panel object, served by marimo.

There is exactly one host. marimo owns the page, the Python session and both modes the
workbench is used in (``marimo edit`` for development, ``marimo run`` for the read-only app
view); the panes are ordinary Panel objects returned from cells. The hand-built FastAPI +
``add_application`` host that stood here before is gone, and with it ``/explore`` — the
exploration notebook is now opened directly with ``marimo edit`` instead of being mounted
into a second web runtime. ``mult/__main__`` is the entry point; ``notebooks/workbench.py``
is what it serves. See ``docs/project_developer_guide/marimo_host.md``.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

from utils import log_init

lf = log_init.LoggingStyleAdapter(__name__)

#: How much of the viewport the configuration rail may claim. The pages live in their own marimo
#: cells and therefore render *below* the workbench cell, so an unbounded rail pushed every pane
#: below the fold. `vh`, not px: it follows the window the app is read at, which is the whole
#: point of bounding it by the viewport rather than by a measured pixel count.
RAIL_VIEWPORT_SHARE = "60vh"


#: The chrome controls that publish a hover hint.  One list, so the map and the ``css_classes``
#: that feed it cannot drift apart.
_HINT_KEYS: tuple[str, ...] = (
    "instrument",
    "run",
    "path",
    "browse",
    "recent",
    "pick",
    "anchor",
    "clear_log",
)


def build_workbench() -> Any:
    """Compose the shell: instrument picker, metadata table, progress, pause, log tail.

    The instrument list comes from the registry config group, so a new ``conf/instrument``
    entry appears here without this function changing.  Nothing scans at import time — a
    data path is chosen by the user, in the browser.
    """
    from collections.abc import Sequence
    from dataclasses import replace

    import panel as pn
    from omegaconf import OmegaConf

    from mult import (
        calib_pane,
        calib_state,
        config_tree,
        filter_panel,
        help_view,
        i18n,
        lab,
        log_view,
        metadata,
        path_bar,
        preview_plot,
        run_lifecycle,
        selector,
        stage_view,
        status_bar,
        tabs,
        views,
    )
    from mult import (
        rail as rail_mod,
    )
    from mult.instruments import registry
    from mult.scan_probe import ScanList
    from mult.shell import Shell, fill_row
    from mult.tabs import TabState

    bad: list[str] = []  # validation gate: the selected probe's violations; Run needs []
    sheet_hist: list = []  # one ConfigHistory, replaced when the probe changes
    sheet_cand: list = []  # the candidate the sheet edits (single source of truth)
    stems_run: list[str] = []  # the stems of the last Run — the reload denominator
    trigger_states: dict[str, str] = {}  # instant-trigger verdicts, fed by the calib pane (M6)
    selected: list[str] = _SELECTED  # the rail's selection, shared with :func:`selected_stem`
    pending: list[str] = []  # a configuration asked for but not yet shown; newest wins, see _select
    # Fixed width, and it is the *holder* that carries it: the holder is the object the
    # layout sizes, and the vertical `pn.Tabs` inside it scrolls within that width. A holder
    # with no width let the page take the space and the rail read as a sliver.
    #
    # **Bounded to the viewport, scrolling inside.** The pages are served by their own marimo
    # cells, which render *below* this one — so a rail that claimed the whole scroll height
    # pushed every pane below the fold and the app looked empty. `60vh` leaves the panes
    # reachable; the strip still allocates captions against `rail.RAIL_HEIGHT`, so a long
    # rail scrolls rather than being squeezed into thinner entries.
    rail_holder = pn.Column(
        width=rail_mod.RAIL_WIDTH,
        sizing_mode="fixed",
        styles={"max-height": RAIL_VIEWPORT_SHARE, "overflow-y": "auto"},
    )
    rail_bodies: dict[str, Any] = {}  # stem → that configuration's own tab body (bar + ⏸)
    rail_tabs: list[Any] = [None]  # the live `pn.Tabs`, or None while the rail is empty
    locale = i18n.locale_picker()  # the bare flag; every caption in the workbench follows it
    loc = i18n.Loc(picker=locale)
    sheet_w: list = []  # the config sheet's table, once built — the hover map's source rows
    status = status_bar.Status()  # hover + errors only; session state has its own channels
    status_pane = status_bar.build_status(status, loc)
    progress_row, channels = status_bar.build_progress_row(loc)  # tcm_gui §2: caption + stage
    hints = status_pane.hints  # the hover map rides the line's own parameter

    def _say(message: str) -> None:
        """Session state (scan / run lifecycle) belongs to the **overall** caption, not hover.

        Writing it to the hover line is what made the line read "Обработка" where a field's
        help belonged: ``tcm_gui`` keeps the two apart (``_overall_lbl`` vs ``_status_lbl``).
        """
        channels.overall_text = message
        channels.paint_now()

    def _set_status(message: str, level: status_bar.Lvl = status_bar.Lvl.INFO) -> None:
        """Show *message* unless the line already carries a higher level (errors hold).

        The message is Markdown source; marked.js renders it in the browser
        (``status_bar.marked_src``), the same renderer the Tk doc browser uses.
        """
        if status.set(message, level):
            status_bar.paint(status_pane, status, loc)

    def _publish_hints() -> None:
        """Republish the hover map: chrome captions plus the sheet's documented fields.

        Values are **Markdown source**, rendered by the same marked.js as the line.  The sheet
        half is namespaced, so selecting another probe replaces those entries instead of
        accumulating every field ever shown.
        """
        hints.set(
            "chrome",
            {key: i18n.label(loc.current, f"status.hint.{key}") for key in _HINT_KEYS},
        )
        # `table.value` is a DataFrame, so iterating it yields *columns*; the path column is
        # the key a sheet cell is hovered by, and it is absent until a probe is selected.
        frame = sheet_w[0].value if sheet_w else None
        hints.set(
            "sheet",
            {
                path: help_view.entry_in(str(path), loc.current)[0]
                for path in (frame["path"] if frame is not None and "path" in frame else [])
            },
        )

    def _reset_status() -> None:
        """A new scan/Run starts a fresh session — the status half of Tk's ``_clear_log``."""
        status.reset()
        status_bar.paint(status_pane, status, loc)
        _say("")

    shell = Shell()
    views.install_log_bridge(shell)
    session = lab.LabSession()  # the loaded window every lab pane reads (I0a/I0b)

    # A fresh session opens on an instrument that works here; the rest are one click away.
    picker = loc.widget(
        partial(pn.widgets.Select, options=registry.available(), value=registry.default_name()),
        "workbench.instrument",
    )
    rows: list = []  # scanned Candidates — the frame's source, mutated in place
    states: list[TabState] = []  # per-row chrome: mute + dirty + progress labels
    filled: set[str] = set()  # stems lazy-filled at least once (M2 fill-on-select)

    def _run_stems() -> list[str]:
        """What Run covers: every configuration except the muted ones.

        ``tcm_gui`` has no per-row checkbox — Run covers the enabled tabs, and a tab is
        disabled with its ⏸.  A Run over an explicit tick-list is unreachable by
        construction, because nothing ever ticks one, which is why the button was
        permanently disabled.
        """
        keep = {r.stem for r in rows}
        return [t.stem for t in states if t.stem in keep and not t.muted]

    def _run_blocked() -> list[str]:
        """Why Run is unavailable right now — empty when it may be pressed.

        A disabled control that does not say why is a puzzle; the status line is the one
        place the reason can live, and this is the single predicate behind both the merged
        button's ``disabled`` and that line.
        """
        choice = _run_stems()
        return [
            *([] if choice else [i18n.label(loc.current, "workbench.blocked_no_selection")]),
            *bad,
        ]

    def _sync_run(_event: Any = None) -> None:
        """Re-derive the Run/Pause button and the status line from one predicate."""
        blocked = _run_blocked()
        views.sync_run_button(run_button, shell, loc, not blocked)
        _set_status("; ".join(blocked), status_bar.Lvl.WARNING) if blocked else _reset_status()

    def _refresh_sheet() -> None:
        """Rebuild the sheet rows for the candidate under edit (state marks included)."""
        sheet_hist[:] = []
        if not sheet_cand:
            config_sheet_container.objects = []
            sheet_w.clear()
            _publish_hints()
            return
        cand = sheet_cand[0]
        table_w, hist, help_p = config_tree.build_config_sheet(
            cand.cfg, _sheet_edited, _sheet_undone, _sheet_redone, on_apply=_on_apply_trigger, loc=loc
        )
        sheet_hist.append(hist)
        sheet_w[:] = [table_w]
        config_sheet_container.objects = [
            loc.md("workbench.config", f"`{cand.stem}`"),
            _caption_line("workbench.directory_hint", cand.get("raw.path", "")),
            table_w,
            help_p,
        ]
        _refresh_triggers()
        bad[:] = config_tree.violations(cand.cfg)
        _publish_hints()  # the hover map follows the probe: its fields are what is documented
        _sync_run()

    def _refresh_triggers() -> None:
        """The Run gate's trigger half — recomputed from the config the sheet holds."""
        trigger_states.clear()
        if sheet_cand:
            trigger_states.update(calib_state.states(calib_state.read_triggers(sheet_cand[0].cfg)))

    def _on_apply_trigger(kind: str) -> None:
        """An apply tick: compute the coefficients, keep the triggers, mark the row dirty.

        Nothing is written here — like the Tk sheet, the apply only edits the
        coefficients; the Run pre-write persists them.
        """
        if not sheet_cand:
            return
        cand = sheet_cand[0]
        # The sheet and the pipeline speak the nested prepare model; the instant
        # triggers speak flat coefficient leaf names, so one round trip through
        # tcm.config's own flatten/nest pair is the whole translation.
        from tcm.config import flatten_prepare, nest_prepare

        coefs = flatten_prepare(cand.get("coefficients") or {})
        try:
            new_coefs = calib_state.apply(kind, calib_state.read_triggers(cand.cfg), coefs)
        except Exception:  # noqa: BLE001 — a failed apply must leave the config intact
            lf.exception("instant apply failed for {}", kind)
            _set_status(
                f"{i18n.label(loc.current, 'workbench.apply')}: {kind} — "
                f"{i18n.label(i18n.detect(), 'workbench.pre_write_failed')}",
                status_bar.Lvl.ERROR,
            )
            _refresh_sheet()
            return
        if new_coefs is None:
            return
        updated = OmegaConf.create(OmegaConf.to_container(OmegaConf.create(cand.cfg), resolve=True))
        OmegaConf.update(updated, "coefficients", nest_prepare(new_coefs), merge=True)
        _sheet_edited(updated)
        _set_status(f"{i18n.label(loc.current, 'workbench.apply')}: {kind}")
        _refresh_sheet()

    def _sheet_edited(cand_cfg: Any) -> None:
        """Sheet commit → persist into the candidate's config, refresh states and gate."""
        if not sheet_cand:
            return
        sheet_cand[0] = replace(sheet_cand[0], cfg=OmegaConf.to_container(cand_cfg, resolve=True))
        bad[:] = config_tree.violations(cand_cfg)
        _refresh_triggers()
        stem = sheet_cand[0].stem  # an edit is what the dirty dot means
        for i, t in enumerate(states):
            if t.stem == stem:
                states[i] = replace(t, dirty_cfg=True)
        _repaint_rail()
        _sync_run()
        _preview_now()  # a config field can change the coefficients, the window or the filter

    def _sheet_undone(cand_cfg: Any) -> None:
        _sheet_edited(cand_cfg)

    def _sheet_redone(cand_cfg: Any) -> None:
        _sheet_edited(cand_cfg)

    def _select(stem: str) -> None:
        """One configuration **asked for**; the page swap happens on the tick, newest ask only.

        A tab *is* a config (``tcm_gui``: "usually a tab is one instrument"), so the sheet, the
        metadata, the stage tree, the selector and the filter pane all follow this one stem — a
        stage node must never be read against another probe's data.

        **A click records, it does not work.** Four rail entries clicked in a second used to run
        four page swaps one after another: each is a ``fill_row`` recompose through the pipeline, a
        full config-sheet rebuild (a few hundred rows) and a preview request, and the user was
        still looking at the first result while the fourth was building. The 300 ms tick — the one
        scheduler the workbench has — applies only the newest stem, which is
        :func:`lab.want_preview`'s newest-wins rule applied to the selection itself.
        """
        pending[:] = [stem]

    def _apply_pending() -> None:
        """Show the newest asked-for configuration, unless it is the one already shown.

        The equality test is what makes a click on the entry you are already editing free: the
        watcher cannot fire for an unchanged ``active``, but a *round trip* through another entry
        can, and re-running the swap for a stem already on screen would repeat all of it.
        """
        if not pending:
            return
        stem, pending[:] = pending[0], []
        if stem == (selected[0] if selected else None) and sheet_cand:
            return
        _show_config(stem)

    def _show_config(stem: str) -> None:
        """The page for *stem*: one configuration selected, everything beside the rail follows it."""
        if stem not in {r.stem for r in rows}:
            return  # a stale click after a removal: the rail keeps the current page
        # `shell` here is the *Shell instance* (it shadows the module name), so `fill_row` — a
        # module function, not a method — has to be imported; `shell.fill_row` raised AttributeError
        # on the very first line of every selection, which is why a chosen configuration never
        # reached the panes.
        views.fill_once(rows, [stem], filled, fill_row)  # one recompose per stem, ever
        states[:] = tabs.select(states, stem) or [TabState(stem=stem)]
        selected[:] = [stem]
        sheet_cand[:] = [r for r in rows if r.stem == stem]
        _refresh_sheet()
        _show_meta(stem)
        _show_stages(stem)
        _show_selector(stem)
        _show_filter(stem)
        _sync_run()
        session.clear()  # a different probe: the old window is not its window
        _preview_now()  # the selector needs the session cleared before it binds
        _repaint_rail()

    def _mute(stem: str) -> None:
        """Mute excludes a configuration from the Run; it stays visible and the YAML stays."""
        states[:] = tabs.toggle_muted(states, [stem])
        _sync_run()
        _repaint_rail()

    def _remove(stem: str) -> None:
        """Drop the row and its page. The YAML file is untouched — a rescan re-discovers it."""
        states[:] = tabs.remove(states, stem)
        keep = {t.stem for t in states}
        rows[:] = [r for r in rows if r.stem in keep]
        filled.intersection_update(keep)  # in-place: `filled &= keep` would rebind the closure
        for gone in set(meta_states) - keep:  # a removed row's metadata state goes with it
            meta_states.pop(gone)
        if selected[:1] == [stem]:
            selected[:] = [next(iter(keep), "")]
        _sync_run()
        _rebuild_rail()

    def _rebuild_rail() -> None:
        """(Re)build the rail — on scan, on removal, on instrument change. Never per tick.

        The ``pn.Tabs`` goes into a **stable container**, never into the layout directly:
        ``pn.Row(rail_holder, …)`` captures whatever existed at compose time, so assigning
        ``rail_holder.objects`` later would leave the window showing the empty rail forever
        — two probes scanned, no tabs. ``tab_holder`` already had to be mutated for the same
        reason.

        An **empty** rail shows the hint rather than an empty ``pn.Tabs``: with no tabs the
        widget's ``active`` is bounded to ``(-1, -1)``, so even assigning index ``0`` raises
        — and an empty ``pn.Tabs`` is an empty Bokeh rectangle that logs W-1002 anyway.
        """
        if not rows:
            rail_bodies.clear()
            rail_tabs[0] = None
            rail_holder.objects = [_placeholder("workbench.pick_probe")]
            lf.debug("rail cleared: no configurations")
            return
        built, made = rail_mod.build_rail(
            rail_mod.rail_model(rows, states, selected[0] if selected else None),
            on_select=_select,
            on_mute=_mute,
            on_remove=_remove,
        )
        # The selected entry drives `pn.Tabs.active`; without this a rebuild would always
        # land on the first configuration even when the user had moved on.
        wanted = selected[0] if selected else None
        built.active = next((i for i, s in enumerate(made) if s == wanted), 0)
        rail_bodies.clear()
        rail_bodies.update(made)
        rail_tabs[0] = built
        rail_holder.objects = [built]
        lf.debug("rail rebuilt: {} entry/entries", len(rows))

    def _repaint_rail() -> None:
        """The cheap path: same tabs, new captions and fills. This is what the tick calls.

        ``rail_tabs`` is the guard, not ``rail_holder.objects[0]``: the holder also carries
        the empty-state hint, and retitling a Markdown pane would raise.
        """
        if rail_tabs[0] is not None:
            rail_mod.retitle(
                rail_tabs[0], rail_mod.rail_model(rows, states, selected[0] if selected else None)
            )

    # An empty Column renders as an empty Bokeh rectangle *and* logs W-1002, so each
    # container starts with the hint the user needs — one line, no layout, no warning.
    def _placeholder(key: str) -> Any:
        pane = pn.pane.Markdown(loc.caption(key), sizing_mode="stretch_width")
        loc.apply(pane, "object", key)
        return pane

    def _caption_line(key: str, value: str) -> Any:
        """One caption and a value on a line — the shape the path hint takes."""
        pane = pn.pane.Markdown(i18n.caption_line(loc.current, key, value), sizing_mode="stretch_width")
        loc.apply(pane, "object", fmt=partial(i18n.caption_line, key=key, value=value))
        return pane

    config_sheet_container = pn.Column(_placeholder("workbench.pick_probe"), sizing_mode="stretch_width")
    metadata_container = pn.Column(_placeholder("workbench.pick_probe"), sizing_mode="stretch_width")
    stage_container = pn.Column(_placeholder("workbench.pick_probe"), sizing_mode="stretch_width")
    preview_pane, preview_plot_obj = preview_plot.build_preview_plot(loc)  # I0c, the instant-lab plot
    selector_container = pn.Column(_placeholder("workbench.pick_probe"), sizing_mode="stretch_width")
    filter_container = pn.Column(_placeholder("workbench.pick_probe"), sizing_mode="stretch_width")
    calib_state_ = calib_pane.FitState()  # one slot + last good fit, shared by the pane below
    calib_pane_obj = calib_pane.build_calib_pane(shell, session, calib_state_, loc=loc)
    calib_container = pn.Column(calib_pane_obj.root, sizing_mode="stretch_width")
    selectors: dict[str, dict] = {}  # stem → {pane, fig}; built once, so watchers never stack
    meta_states: dict[str, Any] = {}  # stem → mult.metadata.PaneState, loaded on first select
    trees: dict[str, stage_view.Tree] = {}  # pcid → stage tree (live marks + journal restore)
    stage_cur: list = []  # [(pcid, StagePane)] — the tree on screen, the one a tick repaints
    reader_cell: list = []  # [data dir, journal.Reader | None] — folded once per data dir

    def _reader() -> Any:
        """The journal folded over the data dir's log tree; cached until a scan or a Run."""
        from tcm_gui import journal

        data = bar.effective()
        if reader_cell and reader_cell[0] == data:
            return reader_cell[1]
        try:
            found = journal.Reader.open(Path(data))
        except OSError:  # an unreadable log tree is "no history", not a crash
            lf.warning("journal unreadable under {}", data, exc_info=True)
            found = None
        reader_cell[:] = [data, found]
        return found

    def _paint_stages() -> None:
        """Repaint the tree on screen — other probes keep moving in the model meanwhile."""
        if stage_cur:
            pcid, pane = stage_cur[0]
            stage_view.paint(pane, trees.setdefault(pcid, stage_view.Tree.seeded(pcid)))

    def _on_stage_pick(pcid: str, num: int, sub: str | None) -> None:
        """The outline half: a picked node shows its journal segment, paths chipped."""
        rd = _reader()
        lines = list(rd.segment(pcid, num, sub)) if rd is not None else []
        if stage_cur:
            stage_view.show_segment(stage_cur[0][1], stage_view.segment_html(lines, bar.effective()))

    def _show_stages(stem: str) -> None:
        """The selected probe's tree: restored from the journal, then fed by the tick."""
        cand = next((r for r in rows if r.stem == stem), None)
        if cand is None:
            return
        tree = trees.setdefault(cand.pcid, stage_view.Tree.seeded(cand.pcid))
        if tree.cur is None and (rd := _reader()) is not None and (ps := rd.probes.get(cand.pcid)):
            stage_view.restore(tree, ps, rd.ended)  # never overwrite a run in flight
        root, pane = stage_view.build_stage_pane(tree, _on_stage_pick, loc)
        stage_cur[:] = [(cand.pcid, pane)]
        stage_container.objects = [loc.md("workbench.stages", f"`{stem}`"), root]

    def _load_meta(stem: str) -> Any:
        """The probe's metadata state, loaded from its device file once, then kept."""
        if (state := meta_states.get(stem)) is not None:
            return state
        cand = next((r for r in rows if r.stem == stem), None)
        state = metadata.PaneState(stem=stem)
        if cand is not None:
            state.device_dir, state.info_path = _device_paths(cand)
            state.setups, state.next_num, state.unsaved = metadata.load_setups(
                _read_device_entry(state.info_path, cand.pcid), cand.get("raw.time_ranges") or None
            )
            state.baseline = metadata.snapshot(state.setups)
        meta_states[stem] = state
        return state

    def _show_meta(stem: str) -> None:
        state = _load_meta(stem)
        metadata_container.objects = [
            loc.md("workbench.metadata", f"`{stem}`"),
            metadata.build_metadata_pane(state, on_dirty=_on_meta_dirty, loc=loc),
        ]

    def _on_meta_dirty(stem: str = "", dirty: bool = False, **kw: Any) -> None:
        """Metadata edit → the row's dirty dot, mirrored to every probe sharing the pcid."""
        for i, t in enumerate(states):
            if t.stem == stem or t.stem == _pcid_peer(stem):
                states[i] = replace(t, dirty_meta=dirty)
        _repaint_rail()
        _sync_run()

    def _pcid_peer(stem: str) -> str:
        """A second probe with the same normalized pcid — the Tk mirror scope."""
        pcid = next((r.pcid for r in rows if r.stem == stem), stem)
        return next((r.stem for r in rows if r.stem != stem and r.pcid == pcid), stem)

    def _device_paths(cand: Any) -> tuple[str, str]:
        """(device_dir, info_devices.yaml) for a probe — its ``_raw`` anchor's parent."""
        try:
            from meta_finder.config import DEVICES_FILE_NAME_YAML as INFO_YAML
            from tcm import paths

            raw = paths.anchor_for_fs_path(Path(cand.get("raw.path", "")).parent)
            ddir = (
                raw.parent
                if raw and raw.name.lower() == "_raw"
                else Path(cand.get("raw.path", ".")).parent
            )
            return str(ddir), str(ddir / INFO_YAML)
        except Exception:  # noqa: BLE001 — an unresolvable anchor is an empty device file, not a crash
            lf.debug("no device dir for {}", cand.stem, exc_info=True)
            return "", ""

    def _read_device_entry(info_path: str, pcid: str) -> Any:
        """The probe's entry from ``info_devices.yaml``; ``None`` when absent/unreadable."""
        if not info_path or not Path(info_path).is_file():
            return None
        try:
            from meta_finder.io_info_files import read_metadata_file

            data = read_metadata_file(Path(info_path))
            for key in (pcid, pcid.replace("_", "")):
                if key in data:
                    return data[key]
            return next(iter(data.values()), None)
        except Exception:  # noqa: BLE001 — an unreadable file must not block the pane
            lf.warning("cannot read device metadata at {}", info_path, exc_info=True)
            return None

    def _scan(value: str) -> None:
        log_view.clear(tail, log_pane, clear_btn)  # a new scan is a new session, like Tk's _clear_log
        _reset_status()
        _say(f"{i18n.label(loc.current, 'workbench.scanning')}: {value}")
        shell.submit(registry.load(picker.value).scan, value, tag="scan_ok")

    # Multi-anchor trigger (M2 ScanList): pick an anchor → rescan it, no configs yet.
    anchors = loc.widget(
        partial(pn.widgets.Select, options=[], visible=False, sizing_mode="stretch_width"),
        "workbench.anchors",
    )
    anchors.param.watch(lambda e: _scan(e.new), "value")

    def _selected_stem() -> str:
        """The probe the panes are editing — the sheet's candidate, else the rail's selection."""
        return sheet_cand[0].stem if sheet_cand else (selected[0] if selected else "")

    def _preview_now() -> None:
        """The instant-lab edit path: invalidate, then run a preview off-thread.

        Every state change that alters the *data* routes through here, so there is
        one place that bumps the generation — a pane that forgot to would leave a
        stale plot on screen with no error anywhere.
        """
        if not sheet_cand:
            return
        cand = sheet_cand[0]
        session.bump()
        tr = session.regions.time_ranges("main")
        window = (tr[0] if tr else None, tr[1] if len(tr) > 1 else None)
        lab.want_preview(shell, session, cand, cand.cfg, window)
        lf.debug("preview requested for {} over {}", cand.stem, window)

    def _on_filter(fragment: dict) -> None:
        """A filter widget moved: write the block into the config, mark it, re-preview.

        The pane edits the *same* ``processing.nan_out`` block the config sheet
        renders, so there is one place a threshold lives.  Persistence is then
        free: the Run pre-write deep-merges this candidate's config, so a second
        write path (the pane's own promote) would be a duplicate of an existing one.
        """
        if not sheet_cand:
            return
        cfg = OmegaConf.to_container(OmegaConf.create(sheet_cand[0].cfg), resolve=True)
        cfg.setdefault("processing", {})["nan_out"] = fragment
        _sheet_edited(OmegaConf.create(cfg))
        _refresh_sheet()  # the sheet must show what the pane just wrote

    def _show_filter(stem: str) -> None:
        """The filter pane for this probe — rebuilt from the config it selects."""
        cand = next((r for r in rows if r.stem == stem), None)
        if cand is None:
            return
        pane, _widgets = filter_panel.build_filter_pane(
            cand.get("processing.nan_out") or {}, on_change=_on_filter
        )
        calib_pane_obj.despike["apex"] = _widgets  # I1: the fit despikes exactly what the preview shows
        filter_container.objects = [loc.md("workbench.filters", f"`{stem}`"), pane]

    def _show_selector(stem: str) -> None:
        """The Regions pane for this probe — built once, then only retargeted.

        Rebuilding it per preview would re-register three CDS watchers on the
        same :class:`Regions`, so one drag would fire N callbacks and N previews.
        """
        if stem in selectors:
            selector_container.objects = [selectors[stem]["pane"]]
            return
        res = session.result
        t0, t1 = res.window if res else ("", "")
        fig, table, _tool, _cds, channel_picker = selector.build_selector(
            t0, t1, session.regions, on_change=lambda _rows: _preview_now(), loc=loc
        )
        pane = pn.Row(channel_picker, fig, sizing_mode="stretch_width")
        pane = pn.Column(pane, table, sizing_mode="stretch_width")
        selectors[stem] = {"pane": pane, "fig": fig}
        selector_container.objects = [pane]

    def _on_result(kind: str, payload: Any) -> None:
        if kind == lab.PREVIEW_TAG:  # I0b: off-thread preview, already generation-checked
            gen, res = payload
            if session.adopt(gen, res):
                session.ds_raw = res.ds_raw  # one window, shared — never re-read per pane
                session.stem = session.stem or _selected_stem()
                preview_plot_obj.show_result(res)  # I0c: the lab's one visible output
                if entry := selectors.get(session.stem):  # the axis follows the new window
                    selector.set_extent(entry["fig"], *res.window)
                # A new window invalidates the ellipsoid: it was fitted on the previous
                # one, so the pane shows its placeholder and the next slider move refits.
                calib_state_.last_good = None
                calib_pane.show_placeholder(calib_pane_obj, session, calib_state_, loc)
                _rebuild_tabs()  # the instrument's panes are a function of the data
                lf.debug("preview adopted for {} — {} points", session.stem, res.n_points)
        elif kind == calib_pane.FIT_TAG:  # I1: off-thread fit, generation-checked by adopt_fit
            gen, res = payload
            if calib_pane.adopt_fit(session, calib_state_, gen, res):
                calib_pane.show_result(calib_pane_obj, res, channel=calib_state_.channel)
                lf.debug("fit adopted for {} ({})", session.stem, calib_state_.channel)
        elif kind == "scan_ok" and isinstance(payload, ScanList):
            if len(payload.anchors) == 1:
                # A cruise directory with one `_raw` is not a choice — Tk's `_on_scan_list`
                # auto-selects the single anchor and rescans it, so the user sees probes
                # rather than a picker with nothing to decide.  A multi-cruise parent
                # (`B:\Cruises\BalticSea` → 41 anchors) keeps the picker.
                only = payload.anchors[0]
                lf.info("scan probe: single anchor {} — rescanning it", only)
                anchors.options, anchors.visible = list(payload.anchors), False
                bar.retarget(only)  # the field shows what is really being read
                _scan(only)
                return
            lf.info("scan probe: {} anchors — picker shown, no rows", len(payload.anchors))
            anchors.options, anchors.visible = list(payload.anchors), True
            bar.retarget(payload.anchors[0])  # the field names the first, as Tk's does
        elif kind == "scan_ok":
            rows[:] = payload
            states[:] = [TabState(stem=r.stem) for r in payload]
            filled.clear()
            meta_states.clear()  # a new scan replaces the metadata session
            stems_run.clear()
            anchors.visible = False
            shell.rt.progress_bank.clear()  # a stale done-bank would paint every row 100 %
            _rebuild_rail()
            lf.info("scan: {} row(s) ready", len(payload))
            trees.clear()  # a new scan is a new session for the stage trees too
            reader_cell.clear()
            selectors.clear()  # the regions pane is rebuilt per probe; a rescan invalidates them
            session.clear()  # and for the loaded window: nothing survives a rescan
            preview_plot_obj.show_placeholder()
            _sync_run()
            # tcm_gui: "the first (top) tab is selected after every scan, and the shown tree
            # always corresponds to the selected tab". Auto-picking also means the page is
            # never blank while rows sit in the rail.
            if payload and not selected:
                _select(payload[0].stem)
        elif kind == "run_ok":
            _reset_status()
            reader_cell.clear()  # the run wrote a new log dir — refold on the next pick
            _reload_stems(payload)
        elif kind == "job_error":
            # One place, once: _run_job already logged it, and a *scan* failure is not a
            # preview or a fit failure, so neither pane may claim it. The log is history;
            # the status line is the current state.
            _set_status(str(payload), status_bar.Lvl.ERROR)
        else:
            lf.debug("result {}: {}", kind, payload)

    def _on_progress() -> None:
        """One poll of the three processing channels — the port of ``_poll_progress``.

        ``Channels.paint`` writes the overall caption and the stage row; the bank's fills go
        to the rail, on change only, because a full ``Tabulator`` rebuild three times a second
        for the whole session would fight the user's own editing.
        """

        def _fills(snaps: Any) -> None:
            if tabs.progress_moved(states, snaps):
                states[:] = tabs.apply_progress(states, snaps)
                _repaint_rail()

        channels.paint(shell.rt, shell.busy, loc, _fills)
        if stage_cur:  # the active probe's live row, as in Tk
            current, total, desc = shell.rt.progress_stage.snapshot()
            pcid, _pane = stage_cur[0]
            stage_view.set_live_text(
                trees.setdefault(pcid, stage_view.Tree.seeded(pcid)),
                f"{desc} {current}/{total}" if desc else f"{current}/{total}",
            )
            _paint_stages()

    tail = log_view.Tail()  # newest-first blocks; the pane is their view
    log_pane = log_view.build_log_pane(tail)
    clear_btn = loc.widget(pn.widgets.Button, "workbench.clear_log")
    log_view.sync_clear(clear_btn, tail)  # M11.3: nothing to clear until the first record
    clear_btn.on_click(lambda _e: log_view.clear(tail, log_pane, clear_btn))
    for widget, key in ((clear_btn, "clear_log"), (picker, "instrument"), (anchors, "anchor")):
        widget.css_classes = [*getattr(widget, "css_classes", []), status_bar.hint_class(key)]

    def _on_log() -> None:
        """One drain, two consumers: the log pane renders it, the stage trees feed on it.

        The bridge is re-asserted *here*, immediately before the drain, and not from
        ``_on_tick``: a pipeline call replaces ``root.handlers`` wholesale (hydra's ``dictConfig``
        is non-incremental), so every record the worker emitted since the last tick went to the
        console instead of the queue.  Re-asserting after the drain — the order ``session_tick``
        runs ``on_log`` before ``on_tick`` — restored the handler one tick too late to save
        them, which is why the scan (whose records predate the swap) showed and a Run, whose
        records are the ones lost, came up blank.

        ``StatusLine`` needs no such nudge: it installs its listener from Panel's own
        ``render`` callback, which runs in every browser document that attaches the model.
        """
        views.install_log_bridge(shell)
        records = log_view.drain_records(shell.log_queue)
        log_view.push(tail, log_pane, records, bar.effective(), clear_btn)  # M11.3 keeps Clear honest
        if records and stage_view.feed_all(trees, records):
            _paint_stages()

    def _on_tick() -> None:
        """A preview asked for while the worker was busy goes now that it is free.

        The 300 ms tick is the only scheduler in the workbench, so a request that
        ``want_preview`` could not submit is picked up here rather than by a second
        timer that would need stopping and starting as well.
        """
        # Re-assert first: a pipeline call replaces `root.handlers` with hydra's console handler,
        # so without this the log pane stops receiving after the very first scan.
        views.install_log_bridge(shell)
        _apply_pending()  # newest click only — one page swap per tick, not one per click
        if session.pending is not None and not shell.busy:
            lab.pump(shell, session)
        if calib_state_.pending is not None and not shell.busy:
            calib_pane.pump_fit(shell, session, calib_state_)
        views.sync_run_button(run_button, shell, loc, not _run_blocked())  # Pause while busy
        # "Nothing happened" is what a silent workbench looks like: say what is happening.
        if (running := shell.busy) != _busy_seen[0]:
            _busy_seen[0] = running
            _say(i18n.label(loc.current, "workbench.running" if running else "workbench.done"))

    bars = views.progress_panes(shell)
    _busy_seen: list[bool] = [False]  # the tick's view of the worker, so status is edge-driven
    bar = path_bar.build_path_bar(_scan, loc)  # before the tick: its log hook reads the path
    # One button for the whole lifecycle: Run while idle, Pause/Resume while a job runs.
    # `_run` is defined further down, so the click reaches it through a closure — resolved
    # at click time, not here.
    run_button = views.build_run_button(shell, loc, lambda e: _run(e), lambda: not _run_blocked())
    views.poll_session(shell, bars, _on_result, _on_progress, on_log=_on_log, on_tick=_on_tick)

    # ── the tab bar: core panes, plus whatever the selected instrument adds ──
    lab_panes: dict[str, Any] = {
        "preview": preview_pane,
        "regions": selector_container,
        "filters": filter_container,
        "calibration": calib_container,
        "config": config_sheet_container,
        "metadata": metadata_container,
        "stages": stage_container,
    }
    instrument_views: dict[str, Any] = {}

    def _rebuild_panes() -> None:
        """Ask the selected instrument for its panes and publish them by name.

        No instrument name appears anywhere below: the picker feeds ``registry.load`` and the
        instrument answers with its own views, which is what keeps "adding an instrument means
        adding two files" true.

        **Publication, not layout.** There is no tab bar any more: each pane is served by its own
        marimo cell (:func:`panes`), so the window's page is assembled by the notebook's dependency
        graph rather than by a ``pn.Tabs`` inside this object. What changed here is *where* the
        panes are reached from, not what they are — the core set is the same dict, and an
        instrument still only **adds** to it.
        """
        instrument = registry.load(picker.value)
        ds = session.result.after if session.result else None  # the plottable window
        instrument_views.clear()
        instrument_views.update(instrument.views(ds))
        _PANES.clear()
        _PANES.update(lab_panes)
        _PANES.update(instrument_views)
        lf.info(
            "panes for {}: {} core + {} from the instrument",
            picker.value,
            len(lab_panes),
            len(instrument_views),
        )

    picker.param.watch(lambda _e: _rebuild_panes(), "value")
    # A pane caption is no longer a plain string in a private list, but the *hint map* still has to
    # be rebuilt when the language moves, so the locale watch stays and now refreshes both.
    locale.button.param.watch(lambda _e: (_rebuild_panes(), _publish_hints()), "clicked")
    _rebuild_panes()  # no scan at composition — the instrument is read, the data is not

    # The window, in the order tcm_gui's own walkthrough states it (lines 11-19):
    # path field, status row, vertical rail beside the page, then the log and the
    # status line. The rail is fixed-width, the page takes the rest.
    _rebuild_rail()
    # The status line is deliberately *outside* this column: it is pinned to the viewport
    # bottom, so it stays put while the panes scroll. A status you have to scroll to is not
    # a status line — and the `Row` is what makes both the flow and the overlay siblings.
    status_pane.styles = {**status_bar.STATUS_STYLE, **i18n.STATUS_FLOAT_STYLE}
    _publish_hints()  # chrome only at compose: the sheet's half follows the selected probe
    pane = pn.Row(
        pn.Column(
            locale.root,  # the flag, below the host's top-right controls (i18n.FLOAT_STYLE)
            views.bordered(pn.Row(picker, run_button)),
            bar.root,
            anchors,
            progress_row,  # overall caption + stage bar: session state, not hover
            views.bordered(*bars),
            rail_holder,  # the configuration rail; the pages live in their own cells
            views.bordered(pn.Row(clear_btn), log_pane),
            sizing_mode="stretch_width",
        ),
        status_pane,  # the fixed hover line, above the page and outside the cell
        sizing_mode="stretch_width",
        styles={"position": "relative"},
    )

    def _meta_entries(stems: Sequence[str]) -> list[Any]:
        """Frozen write entries for the stems being Run — read here, written by the worker."""
        return [
            metadata.MetaWrite(
                pcid=next((r.pcid for r in rows if r.stem == stem), stem),
                device_dir=(meta_states[stem].device_dir if stem in meta_states else ""),
                info_path=(meta_states[stem].info_path if stem in meta_states else ""),
                dirty=bool(meta_states.get(stem) and meta_states[stem].is_dirty),
                setups=tuple((num, tuple(arr)) for num, arr in meta_states[stem].setups)
                if stem in meta_states
                else (),
                file_exists=Path(meta_states[stem].info_path).is_file() if stem in meta_states else False,
            )
            for stem in stems
        ]

    def _config_entries(stems: Sequence[str]) -> list[Any]:
        return [
            run_lifecycle.ConfigWrite(
                stem=stem,
                yaml_path=next((r.yaml_path for r in rows if r.stem == stem), ""),
                cfg=next((r.cfg for r in rows if r.stem == stem), {}),
                dirty=any(t.stem == stem and t.dirty_cfg for t in states),
            )
            for stem in stems
        ]

    def _run(_event: Any) -> None:
        """Pre-write the session to disk, then submit — in that order, every time."""
        stems = _run_stems()
        if not stems:
            return
        verdict = run_lifecycle.pre_run(
            trigger_states, _config_entries(stems), _meta_entries(stems), _exists_map(stems)
        )
        if not verdict.ok:
            lf.error("Run not submitted: {}", verdict.error or f"blocked by {', '.join(verdict.blocked)}")
            _set_status(i18n.label(loc.current, "workbench.pre_write_failed"), status_bar.Lvl.ERROR)
            return
        for stem in stems:  # written rows are clean again (the write is the persistence)
            if state := meta_states.get(stem):
                state.touch()
            states[:] = [
                replace(t, dirty_cfg=False, dirty_meta=False) if t.stem == stem else t for t in states
            ]
        stems_run[:] = stems
        _repaint_rail()
        _sync_run()
        log_view.clear(tail, log_pane, clear_btn)  # a new run is a new session, like Tk's _clear_log
        shell.rt.progress_bank.run_start(stems)  # pending rows; the pipeline owns the rest
        views.start_run(
            shell,
            bar.effective(),
            stems,
            on_submit=lambda _p: _say(i18n.label(loc.current, "workbench.running")),
        )

    def _exists_map(stems: Sequence[str]) -> dict[str, bool]:
        return {
            meta_states[s].info_path: Path(meta_states[s].info_path).is_file()
            for s in stems
            if s in meta_states
        }

    def _reload_stems(payload: Any) -> None:
        """Post-Run: re-read clean processed rows from disk and drop their dirty dots."""
        processed, _failed = run_lifecycle.split_result(payload)
        done = []
        for i, t in enumerate(states):
            stem = t.stem
            if not run_lifecycle.reloadable(stem, processed, t.dirty_cfg, t.dirty_meta):
                continue
            cand = next((r for r in rows if r.stem == stem), None)
            if cand is None or not Path(cand.yaml_path).is_file():
                continue
            try:
                disk = OmegaConf.to_container(OmegaConf.load(cand.yaml_path), resolve=True)
                rows[i] = replace(cand, cfg=run_lifecycle.compose_reload_cfg(cand.cfg, disk))
                done.append(stem)
            except Exception:  # noqa: BLE001 — a reload failure must not break the pane
                lf.warning("post-run reload failed for {}", stem, exc_info=True)
        if done:
            _rebuild_rail()
            lf.info("post-run reload: {} row(s) from disk", len(done))
        _say(f"{i18n.label(loc.current, 'workbench.reloaded')}: {len(done)} / {len(stems_run)}")

    lf.info("workbench composed with instruments {}", registry.available())
    return pane


#: The one workbench per process. A marimo cell may re-run at any time; rebuilding would
#: throw away the rendered element and the comm it holds, so the host asks for the same live
#: object every time — see docs/project_developer_guide/marimo_host.md.
_WORKBENCH: Any = None

#: The panes by name, and the configuration they are showing. **Module state on purpose**: each
#: pane is served by its own marimo cell, so a cell can only reach these through the module — the
#: notebook's dataflow passes cell outputs, and these were never cell outputs. They are the same
#: long-lived objects the workbench mutates, so a cell that re-runs gets the live pane rather than
#: a rebuild (see :func:`panes`).
_PANES: dict[str, Any] = {}
_SELECTED: list[str] = []


def workbench() -> Any:
    """The workbench, built once and reused — the value a marimo cell returns.

    Idempotence is the contract, not an optimisation: marimo re-runs a cell when any of its
    inputs change, and a cell that rebuilt the workbench would re-mount the whole UI and drop
    every session (rows, dirty state, log) with it. Reset it only from a test.
    """
    global _WORKBENCH
    if _WORKBENCH is None:
        _WORKBENCH = build_workbench()
    return _WORKBENCH


def panes() -> dict[str, Any]:
    """Every pane by name, keyed by the label the workbench has always used.

    ``preview``, ``regions``, ``filters``, ``calibration``, ``config``, ``metadata``, ``stages``,
    plus whatever the selected instrument adds.  One call per cell, one shared object per pane:
    :func:`workbench` is forced first, so a pane cell never builds a second workbench.
    """
    workbench()
    return dict(_PANES)


def pane(name: str) -> Any:
    """One pane by name — the value a pane cell renders.

    A **live** object, never a copy: the rail's selection mutates these in place, which is the
    build-once rule the marimo host depends on.  A cell that re-runs therefore re-renders the same
    pane rather than rebuilding it.
    """
    workbench()
    return _PANES[name]


def selected_stem() -> str:
    """The configuration every pane is showing — ``''`` before the first selection.

    The value a pane cell takes as an argument, so marimo's graph draws an edge from the
    configuration to each pane and re-runs them when it moves.  It is read *after* the mutation, so
    the re-run sees the new configuration's state rather than the old one.
    """
    return _SELECTED[0] if _SELECTED else ""
