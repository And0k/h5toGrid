"""Config tree in tksheet ≥ 7 treeview — composition root.

:class:`ConfigSheet` wires the sheet widget, builds the tree from a config
dict and owns row-space resolution + the edit lifecycle.  Cross-cutting
behavior lives in focused mixins (see their module docstrings):

* :mod:`tcm_gui.sheet.tint` — defaults, gray/blue tint, ghost placeholders,
  live ``time_ranges`` sync relation;
* :mod:`tcm_gui.sheet.style` — alignment/widgets, node fg, path validation;
* :mod:`tcm_gui.sheet.hover` — hover status bar, floated PathField overlay;
* :mod:`tcm_gui.sheet.metadata_node` — ``metadata`` node model, nesting & split;
* :mod:`tcm_gui.sheet.rows` — row-space caches, selection residency, column geometry;
* :mod:`tcm_gui.sheet.apply` — instant-apply trigger boxes;
* :mod:`tcm_gui.sheet.edit` — edit lifecycle + coef date machinery.

Row spaces:
  * internal rows — all rows, hidden included; cell APIs consume these.
  * display rows — visible rows only; edit events report these.

Hover resolution detects the row space exposed by ``MT.identify_row``
and enforces a visible-row invariant before status or overlay publication.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from contextlib import suppress
from tkinter import TclError
from typing import Any

import numpy as np
from tksheet import Sheet
from tksheet.functions import get_menu_kwargs
from utils import log_init

import tcm_gui.theme
from tcm.config_yaml import RESET, is_default_coef
from tcm.schema import ConfigFilter_InclProc, ConfigInCalib_InclProc
from tcm_gui import _path_field
from tcm_gui._cell_spec import (
    any2str,
    as_date,
    bool_fields_for_path,
    display_date,
    iso_secs,
    parse_float,
    schema_type,
)
from tcm_gui._path_display import display_path
from tcm_gui.cli_cfg import COEF_SHAPES, COEFS_TYPE, infer_coef_shapes
from tcm_gui.sheet.patch import build_patch  # generic patch core (single impl)

from .._browse_button import BrowseButtonManager, BrowseOverlay
from .._placeholder import CellPlaceholder
from .apply import SheetApplyMixin
from .edit import SheetEditMixin
from .hover import SheetHoverMixin
from .metadata_node import MetadataNodeMixin
from .plot import SheetPlotMixin
from .popup import disable_unsafe_menus, install_menu_patch
from .resize import CellBoundaryColumnResize
from .rows import SheetRowsMixin
from .style import SheetStylesMixin, _path_exists
from .xscroll_overlay import install as _install_xscroll_overlay

_install_xscroll_overlay()
from .tint import _DATE_PH_COL, SheetTintMixin, _values_equal

_lf = log_init.LoggingStyleAdapter(__name__)

# Derive field order from dataclass declaration — single source of truth.
# Exclude `dates` / `date` / `path` which are not numeric coef rows (path is string attribute on coef group).
_COEF_FIELDS = [f.name for f in dataclasses.fields(COEFS_TYPE) if f.name not in ("dates", "date", "path")]

_FULL_SECTION_ORDER = ("input", "out", "filter", "proc", "program")  # schema order, not dict luck

_FULL_SKIP_KEYS = frozenset({"defaults", "hydra"})  # Hydra/compose internals — never tree rows

# Computed once per process — builders ran per-``load()`` inference of the same
# Annotated-shape map before; ``infer_coef_shapes`` is deterministic input (O1).
_CALIB_SHAPES: dict[str, tuple[int, ...]] = infer_coef_shapes(ConfigInCalib_InclProc)

_1D_WITH_DATES = {"kVabs"}  # единственное 1D с датами → parent+child

# Default ``filter.max`` keys are the process-variable vocabulary shared by both
# editable filter limits (``filter.min`` has no schema defaults of its own).
_FILTER_DEFAULT_KEYS = tuple(
    (ConfigFilter_InclProc.__dataclass_fields__["max"].default_factory() or {}).keys()
)


def _raw_or_str(v: Any) -> Any:
    """Keep numerics raw for full-precision storage; stringify text/enums/bools."""
    if isinstance(v, np.number) and not isinstance(v, np.bool_):
        return v.item()
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return v
    return any2str(v)


class ConfigSheet(
    SheetTintMixin,
    SheetStylesMixin,
    SheetHoverMixin,
    MetadataNodeMixin,
    SheetRowsMixin,
    SheetPlotMixin,
    SheetApplyMixin,
    SheetEditMixin,
):
    """Composition root — see module docstring."""

    # Meta columns are 1-based; tksheet data column = meta_col - DATA_COL_BASE
    DATA_COL_BASE: int = 1

    def __init__(self, parent, status_hint: str = "") -> None:
        _install_xscroll_overlay()
        self.sh = Sheet(
            parent,
            treeview=True,
            show_header=False,
            show_horizontal_grid=False,
            show_vertical_grid=False,
            allow_cell_overflow=True,
            scrollbar_theme_inheritance="default",
        )
        self._status_hint = status_hint
        # Apply dark theme to tksheet when system theme is dark.
        if tcm_gui.theme.THEME == "dark":
            self.sh.change_theme("dark")

        # Cell-boundary column resize — registered BEFORE enable_bindings
        # so resize handlers fire before tksheet's internal click/drag handlers.
        self._col_resize = CellBoundaryColumnResize(self.sh, on_complete=self._after_column_resize)

        self.sh.enable_bindings(["all"])
        # Sort / column-insert / row-height resize off; load() re-applies after enable-all.
        disable_unsafe_menus(self.sh)
        self.sh.edit_validation(self._on_edit)
        self.sh.extra_bindings(
            [
                ("begin_edit_cell", self._on_begin_edit_cell),
                ("end_edit_cell", self._on_end_edit_cell),
                # Block selection on non-editable cells — fires inside tksheet's pipeline.
                ("cell_select", self._on_cell_select),
            ]
        )
        # Revision tracking is installed on the MainTable cell writer (single
        # choke point for EVERY value write: edit commit, undo/redo, paste,
        # programmatic set_cell_data) — see _install_write_tracking.
        self._rev: int = 0  # bumped on each value-changing cell write
        self._snap_rev: int = -1  # revision captured by _take_snapshot
        self._install_write_tracking()
        # Data-derived ``input.time_ranges`` default. ``None`` means the file
        # edges have not been read yet; ``[]`` means read with no usable edges.
        # Kept separate from config/metadata and preserved by same-path reloads.
        self._data_time_ranges: list[str] | None = None
        self._init_plot()

        self._meta: dict[Any, dict] = {}
        self._invalid_iids: set[Any] = set()  # rows flagged invalid by _apply_validations
        self._ph = CellPlaceholder()  # dim ISO-format hint for empty date cells
        self._nv = 5
        self._full = False
        self._cfg: dict = {}
        self._readonly = False  # blocks editing until scan finds configs (non-full mode)

        # Metadata node state + built-in "Insert rows above/below" interception,
        # existing-menu patch (sort off, append-at-end extras, per-popup split
        # labels, group undo) — see tcm_gui.sheet.popup.install_menu_patch.
        self._init_metadata_node()
        install_menu_patch(self)
        from .._i18n import STRINGS as _sheet_strings

        self.on_export_excel: Callable[[], None] | None = None
        self._install_export_rc_menu(_sheet_strings["sheet.export_excel"])
        self._install_bulk_refresh()

        # Hydra structured-config root type for cell classification
        self._config_root: type | None = None
        # Snapshot of all editable cells for dirty tracking — populated at end of load()
        self._snap: tuple = ()
        # Instant-apply boxes for data-independent calib — {kind: {iid, col, pending}}
        self._apply_boxes: dict[str, dict] = {}
        # Full-precision instant-apply values: {coef_key: {"value": …}}; the
        # number formatter supplies the rounded display, storage stays raw.
        self._coef_overrides: dict[str, dict[str, Any]] = {}
        # Instant-apply dates for coefs without a date cell (azimuth_shift_deg):
        # {coef_key: ISO-T} — merged into get_edited_dates() for YAML persistence.
        self._date_overrides: dict[str, str] = {}
        # Fired when an apply checkbox is clicked — App computes + writes back
        self.on_instant_apply: Callable[[str], None] | None = None
        # Normal (non-default) text color — "clear" side of gray/blue toggles
        self._fg_default: str = tcm_gui.theme.FG_DEFAULT

        # BrowseButtonManager — injected by App after construction
        self._mgr: BrowseButtonManager | None = None

        # ── sheet-hover policy ────────────────────────────────────
        # Status-bar hook — injected by App: ``cs.on_hover_status = lambda msg, md: ...``.
        # Second arg ``md``: True when msg is Markdown (from config_reference.md),
        # False for plain strings (STR labels, Hydra paths).
        self.on_hover_status: Callable[[str, bool], None] | None = None
        # Fired when the user starts editing any cell (double-click / keypress).
        # App wires this to freeze status / hide progress widgets during editing.
        self.on_edit_begin: Callable[[], None] | None = None
        # Fired when an editor closes (commit / Escape / click-away / FocusOut) —
        # the counterpart of ``on_edit_begin``.  App wires this to unfreeze status.
        self.on_edit_end: Callable[[], None] | None = None
        # Fired after a successful hover-browse pick; App wires this to the
        # full-mode escalation, which needs the pick-time Ctrl state.
        self.on_browse_pick: Callable[[bool], None] | None = None
        # Fired after every validation pass — App wires this to re-evaluate
        # the Run button enabled state across all config tabs.
        self.on_validity_change: Callable[[], None] | None = None
        # (hover_status dict removed — time_ranges detail is live via _time_ranges_detail)
        self._empty_area_hint: str = ""  # shown on hover below last row
        # Suppressed while a pipeline owns the app (scan/Run): the hint tells
        # the user to enter a path or edit params, which is moot then.
        self._hint_muted: bool = False
        self._status_iid: Any = None
        # Track which canvas owns the current status: "tree" (RI) or "data" (MT).
        # Moving between tree column and data cell on the SAME row must re-publish.
        self._status_source: str | None = None
        # Data column of the hovered cell (MT). For metadata paired rows each
        # column documents a different field — re-publish when it changes.
        self._status_col: int | None = None
        # Detailed body text for dwell tooltip (App reads via _on_cell_status).
        # Set by _publish_status / _on_tree_motion; cleared by _clear_status.
        self._hover_detail: str = ""

        # ── floated PathField: hover-edit surface for browse rows ──
        # One reusable instance — reposition + .set() per hover; created
        # lazily on first browse hover.  Focus is opt-in by construction.
        self._field_iid: Any = None  # commit target; survives hide (after_idle commits)
        self._field_row: int = 0  # hit_row for expand-on-edit
        self._field_y: int = 0  # fallback_y for expand-on-edit
        self._field_pending: tuple[Any, int, int] | None = None
        self._field_show_job: str | None = None
        self._field_hide_job: str | None = None
        self._hover_field: _path_field.PathField | None = None
        self._hover_btn: BrowseOverlay | None = None
        self._stretch_job: str | None = None

        # Shift key on toplevel → re-publish status for input.coefs (path) hover so
        # the status bar swaps dir↔file content on Shift toggle without
        # requiring pointer motion.  Bound once with add="+".
        root = self.sh.winfo_toplevel()
        root.bind("<KeyPress-Shift_L>", self._on_shift_toggle, add="+")
        root.bind("<KeyRelease-Shift_L>", self._on_shift_toggle, add="+")
        root.bind("<KeyRelease-Shift_R>", self._on_shift_toggle, add="+")

        # Row-space caches — rebuilt on load and expand/collapse.
        self._loading = False
        self._item_lock = False
        self._vis: tuple[Any, ...] = ()
        self._vis_index: dict[Any, int] = {}
        self._int_row_of: dict[Any, int] = {}
        self._iid_by_disp: dict[int, Any] = {}
        self._iid_by_int: dict[int, Any] = {}
        self._row_space: str = "unknown"  # "display" | "internal" | "unknown"

        mt = self.sh.MT
        mt.bind("<Motion>", self._on_sheet_motion, add="+")
        mt.bind("<Enter>", self._on_sheet_motion, add="+")  # RI→MT transition
        mt.bind("<Leave>", self._on_sheet_leave, add="+")
        for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            mt.bind(ev, self._on_sheet_wheel, add="+")
        mt.bind("<Button-1>", self._redirect_overflow_click, add="+")
        mt.bind("<Double-Button-1>", self._redirect_overflow_double, add="+")
        self.sh.bind("<Configure>", self._stretch_last_col, add="+")
        # Tree column (index canvas / RI): hover shows section-level status.
        # MT <Motion> only fires for data cells; the tree column renders on RI.
        ri = getattr(self.sh, "RI", None)
        if ri is not None:
            ri.bind("<Motion>", self._on_tree_motion, add="+")
            ri.bind("<Leave>", self._on_sheet_leave, add="+")
            # Single click on a parent node's tree label toggles expand/collapse
            # (the arrow keeps tksheet's own toggle — see _on_tree_col_click).
            ri.bind("<ButtonRelease-1>", self._on_tree_col_click, add="+")
        # Open-state oracle: hook both public Sheet.item and internal MT.item.
        self._sh_item_orig = self.sh.item
        self._mt_item_orig: Callable | None = None
        self.sh.item = self._item_hook_sh
        with suppress(AttributeError, TypeError):
            self._mt_item_orig = mt.item
            mt.item = self._item_hook_mt
        # Hook hide_text_editor_and_dropdown — every editor-CLOSE path (Escape,
        # click-away, Enter, Tab) calls it; open_text_editor calls plain
        # hide_text_editor instead, so the hook never fires mid-open.
        # Covers the case tksheet never fires end_edit_cell: committing "" over
        # an already-"" cell is rejected by input_valid_for_cell (cell_equal_to).
        self._mt_close_editor_orig = mt.hide_text_editor_and_dropdown
        mt.hide_text_editor_and_dropdown = self._on_editor_closed

    def load(
        self,
        cfg: dict,
        full: bool = False,
        config_root: type | None = None,
        *,
        metadata: list[Any] | None = None,
        sync_status: dict | None = None,
        metadata_path: str | None = None,
        newly_generated: bool = False,
        preserve_plot: bool = False,
    ) -> None:
        self._loading = True
        # A config generated during Scan keeps its data edges as the held GUI
        # default; info_devices overlays only the shown endpoints (not the default).
        old_path = str((self._cfg.get("input", {}) or {}).get("path") or "")
        new_path = str((cfg.get("input", {}) or {}).get("path") or "")
        same_path = old_path == new_path
        # Same-path reloads before Run (coefs, lazy fill) must keep the overlay.
        pending_overlay = bool(getattr(self, "_newly_generated_overlay", False)) and same_path
        newly = (
            newly_generated
            or bool(isinstance(sync_status, dict) and sync_status.get("newly_generated"))
            or pending_overlay
        )
        # Backup naming: a Scan-generated config backs up as ``- original``
        # until the first Run write persists it (then it is pre-existing).
        self._newly_generated_config = bool(newly) or (
            same_path and getattr(self, "_newly_generated_config", False)
        )
        # Cache edge-derived range for newly generated configs (for run-time pre-check).
        # A path change invalidates the previous file's range; same-path reloads keep it.
        if old_path != new_path:
            self._edge_time_range = None
            with suppress(Exception):
                self._cancel_output_worker()
                self._clear_output_data()
                self._invalidate_base_cache()
        if newly and isinstance(sync_status, dict) and (edge_tr := sync_status.get("edge_tr")):
            self._edge_time_range = list(edge_tr)
        stored_overlay = getattr(self, "_time_ranges_overlay", None) if pending_overlay else None
        data_default: list[str] | None = None
        try:
            if newly:
                # The held window survives same-path reloads (lazy fill, coefs
                # reloads); only a path change re-seeds it from the config.
                data_default = (
                    [
                        str(v).strip() if v is not None else ""
                        for v in ((cfg.get("input") or {}).get("time_ranges") or [])
                    ]
                    if old_path != new_path or self._data_time_ranges is None
                    else list(self._data_time_ranges)
                )
            if old_path != new_path:
                self._data_time_ranges = None
                self._lazy_burst_checked = False
            self._cfg, self._full = cfg, full
            self._config_root = config_root if config_root is not None else schema_type(cfg)
            self._metadata = metadata  # raw 11-array for metadata node (None → fallback)
            self._sync_status = sync_status  # {status, meta_tr, existing_tr} for time_ranges
            build_cfg = cfg  # display tree; ``_cfg`` stays the on-disk (data-edge) baseline
            self._newly_generated_overlay = False
            if not newly or not data_default:
                self._time_ranges_overlay = None
            if data_default:
                # Scan-generated configs carry data edges; the journal record
                # overlays run endpoints only (first value, last pair's second).
                st, en = self._metadata_time_range_edges()
                if not (st or en) and isinstance(sync_status, dict) and (mtr := sync_status.get("meta_tr")):
                    # Positional fallback for callers that pass only the sync result.
                    st = str(mtr[0]) if len(mtr) >= 1 and mtr[0] else ""
                    en = str(mtr[-1]) if len(mtr) >= 2 and mtr[-1] else ""
                if not (st or en) and stored_overlay:
                    # Reload without metadata (coefs path, etc.) — reuse the
                    # overlay already applied for this path.
                    st = str(stored_overlay[0]) if len(stored_overlay) >= 1 and stored_overlay[0] else ""
                    en = str(stored_overlay[-1]) if len(stored_overlay) >= 2 and stored_overlay[-1] else ""
                overlaid = list(data_default)
                if st and overlaid:
                    overlaid[0] = st
                if en and len(overlaid) >= 2:
                    overlaid[-1] = en
                if overlaid != data_default:
                    build_cfg = {**cfg, "input": {**(cfg.get("input") or {}), "time_ranges": overlaid}}
                    self._newly_generated_overlay = True  # Run persists it (dirty fast path bypass)
                    self._time_ranges_overlay = overlaid
                else:
                    self._time_ranges_overlay = None
                # Held before styling so the initial tint already compares the
                # overlaid cells against the data edges, not against metadata.
                self._data_time_ranges = data_default
            page_stem = build_cfg.get("_page_stem") or build_cfg.get("input", {}).get("_page_stem") or ""
            if page_stem:
                self._page_stem = str(page_stem)
            if metadata_path is not None:
                self._metadata_path = metadata_path

            self._meta.clear()
            self._apply_boxes = {}
            self._coef_overrides = {}
            self._date_overrides = {}
            self._user_rows = set()  # fresh tree — no user-added rows survive reload
            self._user_col_base = None  # column base re-derives on first append
            self._hide_hover_field()  # rows are about to die
            self._clear_status()

            keep_plot = preserve_plot or bool(getattr(self, "_plot_run_active", False))
            if not keep_plot:
                self._destroy_time_plot()
            self._clear_sheet_rows(preserve_plot=keep_plot)
            self.sh.enable_bindings(["all"])
            disable_unsafe_menus(self.sh)  # enable-all restores entries — keep sort/col-insert off

            self._nv = self._calc_nv(build_cfg, full)
            self.sh.headers([""] * self._nv)

            (self._build_full if full else self._build_coefs)(build_cfg)
            self._build_metadata()
            self._apply_open()

            self._rebuild_row_caches()
            self._apply_styles()
            self._apply_placeholders()
            self._apply_default_fg()
            self._apply_time_ranges_tint()
            self._apply_combine_tint()
            self._apply_validations()
            self.sh.redraw()

            # Geometry sync after redraw: row_positions may change.
            self._rebuild_row_caches()
            self._fit_date_cols()  # first two editable cols must fit the date ghost
        finally:
            self._loading = False

        if data_default is not None:
            self._data_time_ranges = data_default  # overlaid endpoints never become the default

        self._sync_apply_boxes()
        self._take_snapshot()
        # Take metadata snapshot too — without it, edits to metadata loaded from
        # an existing file would never be detected as dirty (snap stays None).
        self._take_metadata_snapshot()
        # Label must reflect autofilled dirty (``_metadata_unsaved``) right after
        # load — otherwise the ``metadata*`` indicator stays ``metadata`` until
        # the next edit, and the user has no signal that a new device file will
        # be created on Run.
        with suppress(Exception):
            self._apply_metadata_dirty_label()
        self._stretch_last_col()
        self._schedule_time_plot(preserve=preserve_plot or bool(getattr(self, "_plot_run_active", False)))

    def get_edited_coefs(self) -> dict[str, Any]:
        """Read coef rows → changed-only patch for YAML write-back.

        Cells are compared as *stored values* (full-precision raw floats, not
        display text) against the values loaded into the sheet, so untouched
        coefs keep their exact YAML text and only user-edited rows are written.
        A loaded non-default coef cleared or returned to its schema default
        emits :data:`~tcm.config_yaml.RESET`.  Instant-applied values keep their
        full-precision override while the shown cells still match it.
        """
        loaded_coefs = (self._cfg.get("input") or {}).get("coefs") or {}
        unset = object()

        def _same(a: Any, b: Any) -> bool:
            a = a.tolist() if hasattr(a, "tolist") else a
            b = b.tolist() if hasattr(b, "tolist") else b
            if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
                return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
            return _values_equal(a, b)

        def _decision(key: str, cells: Any, current: Any, empty: bool, loaded: Any) -> Any:
            override = self._coef_overrides.get(key)
            ov = override["value"] if override is not None and _same(cells, override["value"]) else None
            if loaded is None or (isinstance(loaded, (list, tuple)) and not loaded):
                if empty:
                    return unset
                value = ov if ov is not None else current
                return unset if is_default_coef(key, value) else value
            if ov is not None:
                if _same(ov, loaded):
                    return unset
                if is_default_coef(key, ov):
                    return unset if is_default_coef(key, loaded) else RESET
                return ov
            if _same(cells, loaded):
                return unset
            if empty:
                return unset if is_default_coef(key, loaded) else RESET
            if is_default_coef(key, current):
                return unset if is_default_coef(key, loaded) else RESET
            return current

        out: dict[str, Any] = {}
        for iid, m in self._meta.items():
            key = m.get("key")
            t = m.get("type")
            if not key or t not in ("2d", "1d", "1d_flat", "scalar"):
                continue
            loaded = loaded_coefs.get(key)
            if t == "2d":
                nr, nc = m["shape"]
                cells = [[self._cell_str(c, j) for j in range(nc)] for c in m["children"][:nr]]
                empty = all(not v for row in cells for v in row)
                current = [[parse_float(v) or 0.0 for v in row] for row in cells]
            elif t == "1d":  # kVabs: parent+child
                vals = self.sh.item(m["child"]).get("values") or ()
                cells = [self._cell_str(m["child"], j) for j in range(min(m["len"], len(vals)))]
                empty = not any(cells)
                current = [parse_float(v) or 0.0 for v in cells]
            elif t == "1d_flat":  # Cg, Ch, …: одна строка
                n = min(m["len"], len(self.sh.item(iid).get("values") or ()))
                cells = [self._cell_str(iid, j) for j in range(n)]
                empty = not any(cells)
                current = [parse_float(v) or 0.0 for v in cells]
            else:  # scalar
                cells = self._cell_str(iid, 0)
                empty = not cells
                try:
                    current = float(cells)
                except TypeError, ValueError:
                    current = cells  # string scalars (e.g. calc_version) pass through
            value = _decision(key, cells, current, empty, loaded)
            if value is not unset:
                out[key] = value
        return out

    def get_edited_dates(self) -> dict[str, str]:
        """Return non-empty date values from date cells plus instant-apply overrides.

        Placeholder cells (dim ``YYYY-MM-DD HH:MM:SS``) are treated as empty
        via :meth:`CellPlaceholder.get` — the hint never leaks into YAML.
        Values are canonicalized to stored ISO-T seconds; the sheet itself keeps
        the space-separated display spelling.  Metadata rows (``is_metadata``)
        are not coef dates — skip them (they have no ``key`` in the coefs sense
        and would KeyError).  Coefs without a date cell (``azimuth_shift_deg``)
        carry their instant-apply date in ``_date_overrides``.
        """
        row_of = self._row_map()
        out: dict[str, str] = {}
        for iid, m in self._meta.items():
            if not m.get("has_date") or m.get("is_metadata"):
                continue
            if (r := row_of.get(iid)) is None:
                continue
            d = self._ph.get(self.sh, r, _DATE_PH_COL)
            if d and m.get("key"):
                out[m["key"]] = iso_secs(d) or d
        # Instant-applied coefs without a date cell (azimuth_shift_deg) keep their
        # date in an override until the next load/save.
        out.update({key: date for key, date in getattr(self, "_date_overrides", {}).items() if date})
        return out

    def get_edited_input_path(self) -> str:
        for iid, m in self._meta.items():
            if m.get("type") == "input":
                return self._cell_str(iid, 0)
        return ""

    def get_time_ranges_cells(self) -> list[str]:
        """Return the current (possibly edited) ``input.time_ranges`` cells."""
        for iid, m in self._meta.items():
            if m.get("key") == "time_ranges":
                return [self._cell_str(iid, j) for j in range(self._own_cols(m))]
        return []

    def _install_export_rc_menu(self, label: str) -> None:
        """Offer Excel export in the empty area and on shape-disabled cells.

        tksheet's table extras apply to every cell, so the table popup gets the
        item from the pre-popup hook only when the right-click lands on a cell
        past the row's editable shape — that cell is still a table cell, hence
        it opens ``rc_popup_menu`` rather than the empty-area menu.
        """
        mt = self.sh.MT
        mt.extra_empty_space_rc_menu_funcs[label] = {"command": self._on_export_excel_menu}
        prev = mt.extra_rc_func

        def hook(event: Any = None, _prev: Any = prev) -> None:
            if _prev is not None:
                with suppress(Exception):
                    _prev(event)
            if not self._is_shape_disabled_cell(event):
                return
            menu_kw = {}
            with suppress(Exception):
                menu_kw = get_menu_kwargs(mt.PAR.ops)
            with suppress(Exception):
                mt.rc_popup_menu.add_command(label=label, command=self._on_export_excel_menu, **menu_kw)

        mt.extra_rc_func = hook

    def _is_shape_disabled_cell(self, event: Any) -> bool:
        """True when a right-click targets an empty cell beyond the row's shape.

        Rows span the full ``_nv``-wide grid but stay editable only up to
        :meth:`_editable_cols` (the coef date cell is the exception).  Cells
        past that limit are empty/forbidden yet still open the table popup.
        """
        try:
            mt = self.sh.MT
            r = mt.identify_row(y=event.y)
            c = mt.identify_col(x=event.x)
            # True empty area (below/right of the grid) — the empty-space entry
            # already covers it; anything else is a real table cell.
            if r >= len(mt.row_positions) - 1 or c >= len(mt.col_positions) - 1:
                return False
            m = self._meta.get(self._iid_at_row(r), {})
            return c >= self._editable_cols(m) and not (c == _DATE_PH_COL and m.get("has_date"))
        except AttributeError, TypeError, ValueError, IndexError:
            return False

    def _on_export_excel_menu(self) -> None:
        """Invoke the App-provided Excel export callback for this tab."""
        if self.on_export_excel is not None:
            self.on_export_excel()

    def get_edited_full(
        self, sections: tuple[str, ...] | None = ("out", "filter", "proc", "program")
    ) -> dict:
        """Read generic rows → nested patch of leaves changed vs defaults.

        Thin delegate to :func:`tcm_gui.sheet.patch.build_patch` — typing comes
        from the Hydra structured-config dataclass, ``input.path``/``input.coefs``
        /``metadata*`` keep their dedicated write paths. *sections* defaults to
        the legacy full-mode set for backward compatibility; None covers every
        non-skipped section (faithful-editor mode incl. ``input.calib``).
        """
        return build_patch(
            self._meta,
            self._cell_str,
            self._nv,
            getattr(self, "_config_root", None),
            sections,
            loaded_cfg=self._cfg,
            default_for=self._default_for_path,
        )

    def is_path_valid(self) -> bool:
        """True iff ``input.path`` is non-empty and resolves to an existing file.

        Only the ``input.path`` row gates the Run button — the ``input.coefs``
        path cell is optional (coefficients may be entered manually), even though
        :meth:`_apply_validations` still red-flags it when the path is missing.
        """
        for iid, m in self._meta.items():
            if m.get("type") != "input":
                continue
            if not (s := self._cell_str(iid, 0)) or s.startswith("<"):
                return False
            return _path_exists(s)
        return False

    def is_dates_valid(self) -> bool:
        """True when every filled date cell of non-metadata ``check: "sorted"`` rows parses.

        Run gate next to :meth:`is_path_valid` — an unparseable cell must not
        reach Run, where ``build_patch`` skips the row write (stored window
        would silently apply).  Metadata ``time_range`` stays visual-only.
        """
        return all(
            not (s := self._cell_str(iid, j)) or s.startswith("<") or as_date(s) is not None
            for iid, m in self._meta.items()
            if m.get("check") == "sorted" and not m.get("is_metadata")
            for j in range(self._own_cols(m))
        )

    def _current_state(self) -> tuple[dict, dict, str]:
        """Return changed coefs, changed dates and input path for YAML write-back."""
        coefs = self.get_edited_coefs()
        dates = self.get_edited_dates()
        loaded_coefs = (self._cfg.get("input") or {}).get("coefs") or {}
        loaded_dates = loaded_coefs.get("dates") or {}

        def _stored(value: Any) -> str:
            """Compare display and YAML spellings through one storage contract."""
            s = any2str(value)
            return iso_secs(s) or s

        changed: dict[str, Any] = {}
        for key in sorted(set(dates) | set(loaded_dates)):
            if coefs.get(key) is RESET:
                # A reset coef must not leave its stale calibration timestamp.
                if key in dates or key in loaded_dates:
                    changed[key] = RESET
            elif (date := dates.get(key)) and (key in coefs or date != _stored(loaded_dates.get(key))):
                changed[key] = date
        return coefs, changed, self.get_edited_input_path()

    def _data_snapshot(self) -> tuple[tuple, ...]:
        """Hashable snapshot of ALL editable **coef** value cells (not metadata).

        Metadata rows/root are tracked independently via :meth:`is_metadata_dirty`
        — a metadata edit must not mark the coefs dirty (separate YAML write).
        Numeric cells live on rows with ``max_col>0``; coef date-only rows
        (``coefs``/2d/1d parents) carry ``max_col=0`` but an editable date at
        tksheet col ``_DATE_PH_COL`` — captured here so a date edit marks the
        tab dirty (ghost placeholder reads as ``""`` via ``_cell_str``).
        """
        parts = []

        for iid, m in self._meta.items():
            if m.get("is_metadata") or m.get("is_metadata_root") or m.get("lazy_placeholder"):
                continue
            max_col = int(m.get("max_col") or m.get("len") or 0)
            if m.get("type") == "scalar":
                max_col = 1
            if max_col == 0:
                if not m.get("has_date"):
                    continue
                parts.append((iid, ("date", self._cell_str(iid, _DATE_PH_COL))))
                continue

            with suppress(ValueError):
                parts.append((iid, tuple(self._cell_str(iid, j) for j in range(max_col))))

        return tuple(parts)

    # ── dirty tracking: revision guard around the O(rows) snapshot ─────

    def _install_write_tracking(self) -> None:
        """Wrap ``MainTable.set_cell_data`` — the single writer of table values.

        Every value write funnels here: edit commits, native undo/redo/paste,
        ghost/tint refreshes and direct programmatic ``set_cell_data`` calls.
        A write that leaves the stored value unchanged stays silent, so the
        periodic ``is_dirty`` poll keeps its O(1) fast path instead of paying an
        O(rows) tksheet re-read per tab per tick.

        ``MainTable`` (not ``Sheet``) is the wrap target: ``Sheet.set_cell_data``
        delegates to it *and* undo/redo mutate cells through it directly, so one
        wrapper covers both layers.

        A non-empty write also drops any ghost placeholder on the cell: paste,
        native undo/redo and programmatic writes bypass the begin-edit lifecycle,
        so without this the ghost stays tracked and masks the fresh value on read
        (:meth:`SheetTintMixin._cell_str`) and blanks it on the next begin-edit.
        """
        mt = self.sh.MT
        orig_set, orig_get = mt.set_cell_data, mt.get_cell_data

        def _tracked_set_cell_data(*args: Any, **kwargs: Any) -> Any:
            r = c = value = None
            try:
                r = args[0] if args else kwargs["datarn"]
                c = args[1] if len(args) > 1 else kwargs["datacn"]
                value = args[2] if len(args) > 2 else kwargs["value"]
                prev = orig_get(r, c)
                changed = not (prev in (None, "") and value in (None, "")) and prev != value
            except Exception:
                changed = True  # unknown coordinates/value — assume a real write
            out = orig_set(*args, **kwargs)
            if changed:
                self._rev += 1
                if (
                    r is not None
                    and value is not None
                    and str(value).strip()
                    and (ph := getattr(self, "_ph", None)) is not None
                ):
                    with suppress(Exception):
                        ph.untrack(self.sh, r, c)
            return out

        mt.set_cell_data = _tracked_set_cell_data

    def _install_bulk_refresh(self) -> None:
        """Refresh tint/validation/dirty state after bulk cell writes.

        Single-cell commits run :meth:`SheetTintMixin._apply_edit_value`
        through ``end_edit_cell``; paste and native undo/redo write straight
        through :meth:`MainTable.set_cell_data` and only emit tksheet's
        end-of-operation hooks.  Chain those hooks and schedule one deferred
        refresh so a multi-cell paste/undo repaints the ``time_ranges``
        warning, validation, and metadata label exactly like N single edits.
        """
        mt = self.sh.MT
        prev_v, prev_z = mt.extra_end_ctrl_v_func, mt.extra_end_ctrl_z_func

        def _end_v(event_data: Any = None) -> None:
            if callable(prev_v):
                with suppress(Exception):
                    prev_v(event_data)
            self._schedule_post_write_refresh()

        def _end_z(event_data: Any = None) -> None:
            if callable(prev_z):
                with suppress(Exception):
                    prev_z(event_data)
            self._schedule_post_write_refresh()

        mt.extra_end_ctrl_v_func = _end_v
        mt.extra_end_ctrl_z_func = _end_z

    def _schedule_post_write_refresh(self) -> None:
        """Defer :meth:`_post_write_refresh` — tksheet state settles first."""
        with suppress(Exception):
            self.sh.after_idle(self._post_write_refresh)

    def _post_write_refresh(self) -> None:
        """Repaint everything a bulk write can flip (paste/undo/redo path)."""
        with suppress(Exception):
            self._normalize_date_rows()
        with suppress(Exception):
            self._apply_time_ranges_tint()
        with suppress(Exception):
            self._apply_combine_tint()
        with suppress(Exception):
            self._apply_metadata_dirty_label()
        with suppress(Exception):
            self._apply_validations()
        with suppress(Exception):
            self._apply_node_label_colors()
        with suppress(Exception):
            self._notify_metadata_changed()

    def _take_snapshot(self) -> None:
        """Capture current cell data as the clean baseline — re-arms the fast path."""
        self._snap = self._data_snapshot()
        self._snap_rev = getattr(self, "_rev", 0)

    def update_input_value(self, key: str, value: Any) -> bool:
        """Set ``input.<key>`` in the sheet (creating the row if needed).

        Mirrors :meth:`update_fs_comment`'s role for the *input* section: the
        determined frequency lands in the editable ``input.fs`` cell, so closing
        the sheet asks the user to apply it (no silent YAML write).
        """
        meta = getattr(self, "_meta", {})

        def iid_for(path: str) -> str | None:
            return next((iid for iid, m in meta.items() if m.get("path") == path), None)

        input_iid = iid_for("input")
        if input_iid is None:
            return False
        target = iid_for(f"input.{key}")
        if target is None:
            self._ins_generic(input_iid, key, value)
            self._rev = getattr(self, "_rev", 0) + 1
            changed = iid_for(f"input.{key}") is not None
        else:
            new = _raw_or_str(value)
            changed = self.sh.MT.get_cell_data(target, 0) != new
            if changed:
                self.sh.MT.set_cell_data(target, 0, new)
        if changed:
            with suppress(Exception):
                self._apply_validations()
                self.sh.redraw()
        return changed

    @property
    def is_dirty(self) -> bool:
        """True when any editable coef cell differs from last load/save snapshot.

        Fast path: revision unchanged since the snapshot → no value write
        happened → definitely clean, no O(rows) tksheet re-read.  After a write
        the snapshot is compared for real and, when the write turned out to be a
        revert (undo, placeholder refresh), the fast path is re-armed by
        advancing ``_snap_rev`` to the observed-equal revision.
        """
        try:
            if self._rev == self._snap_rev:
                return False
        except AttributeError:
            return self._data_snapshot() != self._snap  # sheet built via __new__ (tests)
        if not (dirty := self._data_snapshot() != self._snap):
            self._snap_rev = self._rev  # live state == snapshot → re-arm fast path
        return dirty

    def mark_clean(self) -> None:
        """Reset dirty flag + revision after a successful write-back.

        Instant-apply date overrides describe the just-persisted state, so they
        must not leak into a later unrelated write either.
        """
        self._take_snapshot()
        self._date_overrides.clear()

    def set_readonly(self, readonly: bool) -> None:
        """Block/unblock cell editing.

        Used in non-full mode to disable editing until scan finds configs.
        When enabling readonly, also hides any active overlays.
        """
        self._readonly = readonly
        if readonly:
            # Hide any active overlays (hover PathField, browse buttons).
            self._hide_hover_field()
            if self._mgr is not None:
                self._mgr.detach()

    def _calc_nv(self, cfg: dict, full: bool) -> int:
        nv = 5

        for v in cfg.get("input", {}).get("coefs", {}).values():
            if isinstance(v, (list, np.ndarray)) and len(v):
                nv = max(nv, len(v[0]) if isinstance(v[0], (list, np.ndarray)) else len(v))

        if full:
            for sec in cfg.values():
                if isinstance(sec, dict):
                    for v in sec.values():
                        if isinstance(v, (list, np.ndarray)):
                            nv = max(nv, len(v))

        return nv

    def _build_coefs(self, cfg: dict) -> None:
        inp = cfg.get("input", {})

        path = display_path(any2str(inp.get("path", "")))
        inp_iid = self._ins(
            "",
            "input",
            [path] + [""] * (self._nv - 1),
            "",
            meta={
                "key": "input",
                "type": "input",
                "check": "exists",
                "is_string": True,
                "max_col": 1,
                "style": "node",
                "browse": True,
            },
            open_=True,
        )

        # Always create time_ranges row — empty cells get ghost placeholders via unified _apply_placeholders
        self._ins_time_ranges(inp_iid, "time_ranges", inp.get("time_ranges"))

        coefs = inp.get("coefs", {})
        dates = coefs.get("dates", {})
        cdate = self._coefs_date_display(coefs)

        coefs_path = display_path(any2str(coefs.get("path", "")))
        coefs_iid = self._ins(
            inp_iid,
            "coefs",
            [coefs_path] + [""] * (self._nv - 1),
            "",
            meta={
                "key": "coefs",
                "has_date": False,
                "max_col": 1,
                "is_string": True,
                "browse": True,
                "check": "exists",
                "style": "node",
                "_coefs_date": cdate,
            },
            open_=False,
        )

        for name in _COEF_FIELDS:
            if name in coefs:
                self._ins_coef(coefs_iid, name, coefs.get(name), dates.get(name, ""))

        # ── process-stage calibration correction ── (DRY: same Annotated shape pattern as coefs)
        # Always built — trigger rows render empty when calib is absent (e.g.
        # consumed after a Run), so fresh values stay enterable with checkboxes.
        calib_iid = self._ins(inp_iid, "calib", [""] * self._nv, "", meta={"path": "input.calib"})
        self._build_calib_rows(calib_iid, inp.get("calib") or {}, _CALIB_SHAPES)

    def _build_full(self, cfg: dict) -> None:
        ordered = [s for s in _FULL_SECTION_ORDER if s in cfg]
        ordered += [k for k in cfg if k not in ordered and not k.startswith("_") and k not in _FULL_SKIP_KEYS]
        for sec in ordered:
            if (val := cfg[sec]) is None:
                continue
            if sec == "input":
                self._build_input(val if isinstance(val, dict) else {})
            elif sec == "filter" and isinstance(val, dict):
                self._build_filter(val)
            elif isinstance(val, dict):
                sid = self._ins("", sec, [""] * self._nv, "")
                for k, v in val.items():
                    self._ins_generic(sid, k, v)
            else:
                self._ins_leaf("", sec, val)

    def _build_input(self, inp: dict) -> None:
        path = display_path(any2str(inp.get("path", "")))
        inp_iid = self._ins(
            "",
            "input",
            [path] + [""] * (self._nv - 1),
            "",
            meta={
                "key": "input",
                "type": "input",
                "check": "exists",
                "is_string": True,
                "max_col": 1,
                "style": "node",
                "browse": True,
            },
            open_=True,
        )

        for k, v in inp.items():
            if k == "path":
                continue

            if k == "coefs":
                dates = v.get("dates", {})
                cdate = self._coefs_date_display(v)
                coefs_path = any2str(v.get("path", ""))
                cid = self._ins(
                    inp_iid,
                    "coefs",
                    [coefs_path] + [""] * (self._nv - 1),
                    "",
                    meta={
                        "key": "coefs",
                        "has_date": False,
                        "max_col": 1,
                        "is_string": True,
                        "browse": True,
                        "check": "exists",
                        "style": "node",
                        "_coefs_date": cdate,
                    },
                )
                for name in _COEF_FIELDS:
                    if name in v:
                        self._ins_coef(cid, name, v.get(name), dates.get(name, ""))
            elif k == "calib" and isinstance(v, dict):
                calib_iid = self._ins(inp_iid, "calib", [""] * self._nv, "", meta={"path": "input.calib"})
                self._build_calib_rows(calib_iid, v, _CALIB_SHAPES)
            elif k == "time_ranges":
                # Always create time_ranges row with max_col=self._nv (same as simplified mode)
                self._ins_time_ranges(inp_iid, k, v)
            else:
                self._ins_generic(inp_iid, k, v)
        if "calib" not in inp:
            # Consumed/absent calib still renders trigger rows (enterable + boxes)
            _iid = self._ins(inp_iid, "calib", [""] * self._nv, "", meta={"path": "input.calib"})
            self._build_calib_rows(_iid, {}, _CALIB_SHAPES)

    def _build_filter(self, filt: dict) -> None:
        """Render ``filter`` with symmetric editable ``min``/``max`` key rows.

        Both limits expose the same process-variable vocabulary: schema defaults
        (``filter.max``), the current keys of either limit, and therefore every
        key the user can edit.  Empty leaves stay blank cells instead of a
        synthetic placeholder row; ``build_patch`` skips them on write-back.
        """
        sid = self._ins("", "filter", [""] * self._nv, "")
        mins = filt.get("min") if isinstance(filt.get("min"), dict) else {}
        maxs = filt.get("max") if isinstance(filt.get("max"), dict) else {}
        keys = tuple(dict.fromkeys((*_FILTER_DEFAULT_KEYS, *mins, *maxs)))
        for key, value in filt.items():
            if key not in ("min", "max"):
                self._ins_generic(sid, key, value)
        for limit, values in (("min", mins), ("max", maxs)):
            self._ins_generic(sid, limit, {**{key: None for key in keys}, **values})

    def ensure_columns_for(self, columns, *, limits: tuple[str, ...] = ("min", "max")) -> bool:
        """Materialise ``input.<limit>.<column>`` rows for legacy/unscanned files.

        Scanned configs already carry these keys; this lazy path only runs for a
        node whose ``min``/``max`` dict is empty (or holds just a placeholder).
        Idempotent: existing user values and rows are never overwritten.
        """
        if not columns:
            return False
        meta = getattr(self, "_meta", {})
        input_iid = next((iid for iid, m in meta.items() if m.get("path") == "input"), None)
        if input_iid is None:
            return False
        changed = False
        for limit in limits:
            parent = next((iid for iid, m in meta.items() if m.get("path") == f"input.{limit}"), None)
            if parent is None:
                self._ins_generic(input_iid, limit, {})
                parent = next((iid for iid, m in meta.items() if m.get("path") == f"input.{limit}"), None)
            if parent is None:
                continue
            existing = {
                m.get("path", "").rsplit(".", 1)[-1]
                for child in self.sh.get_children(parent)
                if (m := meta.get(child)) and not m.get("lazy_placeholder")
            }
            for child in list(self.sh.get_children(parent)):
                if meta.get(child, {}).get("lazy_placeholder"):
                    self._drop_lazy_placeholder(child)
            for column in columns:
                if column in existing:
                    continue
                self._ins(
                    parent,
                    column,
                    [""] * self._nv,
                    "",
                    meta={"is_string": True, "max_col": 1},
                )
                changed = True
        if changed:
            self._rev = getattr(self, "_rev", 0) + 1
            with suppress(Exception):
                self.sh.redraw()
        return changed

    def _drop_lazy_placeholder(self, iid) -> None:
        """Remove one synthetic placeholder row (best effort under tksheet)."""
        idx = getattr(self, "_int_row_of", {}).get(iid)
        if idx is not None:
            with suppress(Exception):
                self.sh.del_rows(rows=[idx], data_indexes=True)
        self._meta.pop(iid, None)

    @staticmethod
    def _coefs_date_display(coefs: dict) -> str:
        """Calibration date in display form: explicit ``date`` or latest component date."""
        dates = coefs.get("dates") or {}
        latest = max((iso_secs(value) or any2str(value) for value in dates.values()), default="")
        value = coefs.get("date") or latest
        return display_date(value) or any2str(value)

    def _ins_coef(self, par: Any, name: str, value: Any, date: str) -> None:
        shape = COEF_SHAPES.get(name, ())

        if len(shape) == 2:
            self._ins_2d(par, name, value, shape, date)
        elif len(shape) == 1 and name in _1D_WITH_DATES:
            self._ins_1d(par, name, value, shape[0], date)
        elif len(shape) == 1:
            self._ins_1d_flat(par, name, value, shape[0])
        else:
            self._ins_scalar(par, name, value)

    def _ins_2d(self, par, name, value, shape, date) -> None:
        nr, nc = shape
        children: list = []

        pid = self._ins(
            par,
            name,
            [""] * self._nv,
            date,
            meta={
                "key": name,
                "type": "2d",
                "children": children,
                "has_date": True,
                "shape": shape,
                "max_col": 0,
            },
        )

        parent_path = self._meta[pid]["path"]

        for i in range(nr):
            row = [_raw_or_str(x) for x in value[i]] if (value is not None and len(value) > 0) else [""] * nc
            children.append(
                self._ins(
                    pid,
                    f"{name}[{i}]",
                    row + [""] * (self._nv - len(row)),
                    "",
                    meta={"max_col": nc, "type": "_coef_child", "path": f"{parent_path}[{i}]"},
                )
            )

    def _ins_1d(self, par, name, value, n, date):
        """1D с датами (kVabs): parent + child."""
        pid = self._ins(
            par,
            name,
            [""] * self._nv,
            date,
            meta={"key": name, "type": "1d", "child": None, "has_date": True, "len": n, "max_col": 0},
        )

        row = [_raw_or_str(x) for x in value] if (value is not None and len(value) > 0) else [""] * n

        # Child holds the array values — same config path as parent.
        self._meta[pid]["child"] = self._ins(
            pid,
            name,
            row + [""] * (self._nv - len(row)),
            "",
            meta={"max_col": n, "type": "_coef_child", "path": self._meta[pid]["path"]},
        )

    def _ins_1d_flat(self, par, name, value, n):
        """1D without dates (Cg, Ch, P, …): single row without children"""
        row = [_raw_or_str(x) for x in value] if (value is not None and len(value) > 0) else [""] * n
        self._ins(
            par,
            name,
            row + [""] * (self._nv - len(row)),
            "",
            meta={"key": name, "type": "1d_flat", "len": n, "max_col": n},
        )

    def _ins_scalar(self, par, name, value):
        self._ins(
            par,
            name,
            [_raw_or_str(value)] + [""] * (self._nv - 1),
            "",
            meta={"key": name, "type": "scalar", "max_col": 1},
        )

    def _ins_generic(self, par: Any, key: str, value: Any) -> None:
        if isinstance(value, dict):
            parent_path = self._meta.get(par, {}).get("path", "")
            path = f"{parent_path}.{key}" if parent_path else key
            if fields := bool_fields_for_path(self._config_root, path):
                # All-bool dataclass → one row of sequential checkboxes.
                vals = [bool(value.get(f, False)) for f in fields]
                self._ins(
                    par,
                    key,
                    vals + [""] * (self._nv - len(vals)),
                    "",
                    meta={"path": path, "bool_fields": fields, "max_col": len(fields)},
                )
                return
            sid = self._ins(par, key, [""] * self._nv, "")
            for k, v in value.items():
                self._ins_generic(sid, k, v)

        elif isinstance(value, (list, np.ndarray)):
            if len(value) == 0:  # empty [] / np.array([]) → show nothing
                self._ins_leaf(par, key, None)
            elif isinstance(value[0], (list, np.ndarray)):
                sid = self._ins(par, key, [""] * self._nv, "")
                sid_path = self._meta[sid]["path"]
                for i, row in enumerate(value):
                    self._ins(
                        sid,
                        f"{key}[{i}]",
                        [_raw_or_str(x) for x in row] + [""] * (self._nv - len(row)),
                        "",
                        meta={"path": f"{sid_path}[{i}]", "max_col": len(row)},
                    )
            else:
                self._ins(
                    par,
                    key,
                    [_raw_or_str(x) for x in value] + [""] * (self._nv - len(value)),
                    "",
                    meta={"is_string": True, "max_col": self._nv},
                )
        else:
            self._ins_leaf(par, key, value)

    def _ins_leaf(self, par: Any, key: str, value: Any) -> None:
        self._ins(
            par,
            key,
            [_raw_or_str(value)] + [""] * (self._nv - 1),
            "",
            meta={"is_string": True, "max_col": 1},
        )

    def _ins_time_ranges(self, par: Any, key: str, value: Any) -> None:
        """Create a multi-col editable string row for ``time_ranges*`` fields.

        Used for both ``input.time_ranges`` and ``input.calib.time_ranges_*``.
        Path is auto-derived from parent via :meth:`_ins`; ``max_col=self._nv``
        makes every column editable regardless of current value length.
        ``check: "sorted"`` — :meth:`_apply_validations` red-flags date cells
        that are unparseable or break the ascending order of the sequence.
        Parseable values are shown as ``YYYY-MM-DD HH:MM:SS``; write-back still
        canonicalizes to ISO-T seconds through ``build_patch``.
        """
        self._ins(
            par,
            key,
            [any2str(x) for x in (value or [])] + [""] * (self._nv - len(value or [])),
            "",
            meta={"label": key, "is_string": True, "max_col": self._nv, "check": "sorted"},
        )

    def _build_calib_rows(self, calib_iid: Any, calib: dict, shapes: dict) -> None:
        """Build calib child rows from *calib* dict using pre-computed *shapes*.

        Handles: 1-D numeric arrays (g0xyz, coordinates), date lists
        (time_ranges_*), and scalar/generic fallbacks. Shared by
        ``_build_coefs`` (simplified) and ``_build_input`` (full mode).
        Instant-apply triggers (g0xyz/coordinates/azimuth_add) always render —
        even when absent from *calib* (e.g. consumed after a Run) — so fresh
        values stay enterable and their checkboxes visible.
        """
        calib = {"g0xyz": None, "coordinates": None, "azimuth_add": 0, **(calib or {})}
        for ck, cv in calib.items():
            shape = shapes.get(ck, ())
            if len(shape) == 1 and shape[0] > 0:
                row = [_raw_or_str(x) for x in (cv or [])] if isinstance(cv, (list, tuple)) else []
                row += [""] * (shape[0] - len(row))
                self._ins(
                    calib_iid,
                    ck,
                    row + [""] * (self._nv - len(row)),
                    "",
                    meta={"path": f"input.calib.{ck}", "max_col": shape[0]},
                )
            elif (
                len(shape) <= 1 and isinstance(cv, (list, tuple, type(None))) and ck.startswith("time_ranges")
            ):
                self._ins_time_ranges(calib_iid, ck, cv)
            else:
                self._ins_generic(calib_iid, ck, cv)

    def _item_hook_sh(self, iid=None, *args, **kwargs):
        return self._item_call(self._sh_item_orig, iid, args, kwargs)

    def _item_hook_mt(self, iid=None, *args, **kwargs):
        if self._mt_item_orig is None:
            raise AttributeError("MT.item is unavailable")
        return self._item_call(self._mt_item_orig, iid, args, kwargs)

    def _item_call(self, orig: Callable, iid: Any, args: tuple, kwargs: dict) -> Any:
        if self._item_lock:
            return orig(iid, *args, **kwargs)

        op = self._open_intent(iid, kwargs)
        self._item_lock = True
        try:
            out = orig(iid, *args, **kwargs)
        finally:
            self._item_lock = False

        if op is not None and self._commit_open(iid, op):
            self._tree_shape_changed()

        return out

    def _open_intent(self, iid: Any, kwargs: dict) -> bool | None:
        if iid is None or (op := kwargs.get("open_")) is None:
            return None
        if iid not in self._meta:
            return None
        return bool(op)

    def _commit_open(self, iid: Any, op: bool) -> bool:
        m = self._meta.get(iid)
        if m is None or m.get("open") == op:
            return False
        m["open"] = op
        return True

    def _tree_shape_changed(self) -> None:
        if self._loading:
            return

        self._hide_hover_field()
        self._clear_status()

        self._rebuild_row_caches()
        with suppress(AttributeError, TclError):
            self.sh.after_idle(self._rebuild_row_caches)

    def _ins(self, parent_iid, text, vals, date="", meta=None, open_=False):
        if meta is None:
            meta = {}

        meta.setdefault("label", text)
        meta.setdefault("open", open_)
        # Containers hold no values — non-editable unless a caller states a width.
        meta.setdefault("max_col", 0)

        # Backlink for ancestor traversal (blue-label propagation in _on_end_edit)
        meta.setdefault("parent", parent_iid or None)

        # Compute Hydra config path from parent path + node text
        parent_path = self._meta.get(parent_iid, {}).get("path", "")
        meta.setdefault("path", f"{parent_path}.{text}" if parent_path else text)

        # Sorted date rows display every parseable cell canonically; raw invalid
        # values stay untouched so _validate_dates can flag them red.
        if meta.get("check") == "sorted":
            vals = [display_date(v) or any2str(v) for v in vals]

        if date and len(vals) > 1:
            vals = list(vals)
            vals[1] = display_date(date) or any2str(date)
            meta.setdefault("meta_date_cols", []).append(2)

        # даты по содержимому
        if dc := [c + 1 for c, v in enumerate(vals) if v and as_date(str(v))]:
            meta.setdefault("date_cols", []).extend(dc)

        try:
            iid = self.sh.insert(parent=parent_iid, text=text, values=vals, open_=open_)
        except TypeError:
            iid = self.sh.insert(parent=parent_iid, text=text, values=vals)
            if open_:
                with suppress(TclError):
                    self.sh.item(iid, open_=True)

        self._meta[iid] = meta
        return iid
