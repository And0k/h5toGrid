"""Default-value tinting, ghost placeholders and time_ranges sync state.

Mixin for :class:`tcm_gui.sheet.ConfigSheet` — everything that decides
whether a cell/node is *at default* and paints it accordingly:

* **Cell gray** (:meth:`SheetTintMixin._apply_default_fg`) — value equals the
  held default (:meth:`SheetTintMixin._default_for_cell`): config dataclass
  factory default, or the scan/metadata window for ``raw.time_ranges``.
* **Node label blue** (:meth:`SheetTintMixin._node_at_default`) — every cell in
  the subtree matches its default.
* **Node label red** (:meth:`SheetTintMixin._node_has_error`) — an incomplete
  calib trigger in the subtree (partial/non-numeric); error wins over blue.
* **Ghost placeholders** (:meth:`SheetTintMixin._apply_placeholders`) — dim
  example text in empty cells via :class:`tcm_gui._placeholder.CellPlaceholder`;
  ghost cells always read as ``""`` (:meth:`SheetTintMixin._cell_str`).
* **time_ranges sync** (:meth:`SheetTintMixin._time_ranges_relation`) — the
  relation of the *live* sheet window to the info_devices window is recomputed
  on every hover/edit; nothing is cached from the scan.

Default semantics (single source — :meth:`SheetTintMixin._default_for_cell`):

* config leaf → dataclass default; ``None``/empty-list default ⇒ ``""`` per
  cell (empty means default, e.g. ``corrections.*.time_ranges``);
* ``raw.time_ranges`` → held data/scan window when it exists, else metadata
  ``time_range``; the data window is kept in ``_data_time_ranges``;
* ``is_metadata`` rows → ghost-empty (``""``) except ``time_range`` which
  defaults to the live ``raw.time_ranges[0, -1]``;
* ``is_metadata_root`` / containers → :data:`NO_DEFAULT` (state = children).
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from tkinter import TclError
from typing import Any, Final

import numpy as np
from utils import log_init

import tcm_gui.theme
from tcm import _meta_pairs
from tcm import paths as tcm_paths
from tcm.to_omegaconf import select_path

from .._cell_spec import (
    DATE_DISPLAY_PLACEHOLDER,
    as_date,
    display_date,
    edit_text,
    iso_secs,
    parse_float,
    unwrap_singleton,
)
from .._i18n import STRINGS as _S
from .._i18n import fmt_status
from ..cli_cfg import NO_DEFAULT, default_for_path
from .patch import _base

_lf = log_init.LoggingStyleAdapter(__name__)

_DATE_FMT = DATE_DISPLAY_PLACEHOLDER  # ghost only; stored YAML keeps ISO-T seconds
_DATE_PH_COL = 1  # 0-based tksheet col of the date cell (meta col 2, not tree col 0)
_DATE_COL = _DATE_PH_COL + 1  # meta col (1-based): 1=col0, 2=date, 3=col2...

# Central placeholder registry — full Hydra path → example texts per column.
# Ghost shown only for empty cells; single source via _placeholder_for() +
# _apply_placeholders().  Type-derived generics cover unseen calib vectors;
# only hand-picked examples live here.
_PH_BY_FIELD: dict[str, list[str]] = {
    "raw.path": [_S["raw.path.placeholder"]],
    "coefficients.path": [_S["coefficients.path.placeholder"]],
    **{
        f"metadata.{lbl.replace(', ', '_').replace('/', '_')}": ex for lbl, ex in _meta_pairs.EXAMPLES.items()
    },
}

# ``write`` rows whose shown values can disable the combined output.  Guards
# mirror ``tcm.processing._combine_probes`` skips: db_path unset → no combined
# file target; avg_db_path unset → no merge source; no positive dt_bins → noAvg
# (bin 0) is per-probe and never combined.
_COMBINE_ROW_WARN: Final[frozenset[str]] = frozenset(
    {"write.nc.db_path", "write.nc.avg_db_path", "processing.binning.dt_bins"}
)

# Output paths that share one generated-default source (:func:`tcm.paths.resolve_out_default`).
_GENERATED_OUT_PATHS: Final = frozenset(
    tcm_paths.PathLayout.ENTITY_CFG_PATH[entity] for entity in tcm_paths.NC_DEFAULT_ENTITIES
)
_ENTITY_BY_PATH: Final = {dotted: entity for entity, dotted in tcm_paths.PathLayout.ENTITY_CFG_PATH.items()}

# Path rows whose empty value needs no warning when binned output itself is off
# or no data path is known yet (pre-Scan default).  With no positive live
# ``dt_bins`` the run cannot need them, so only the bins row carries the signal.
# :func:`_combine_row_reason` further treats a noh5 / nc-disabled build: an
# empty path is the expected default, a filled hdf5 path warns as unused.
_CONTEXT_NONE_PATHS: Final = frozenset({"write.nc.db_path", "write.nc.avg_db_path"})


def _combine_row_reason(
    base: str, vals: list[str], *, needs_paths: bool, nc_enabled: bool, paths_expected: bool = True
) -> str:
    """Reason the shown ``out`` row disables combined output; ``""`` when enabled.

    Single resolver behind cell tint, hover detail and node-label warning — the
    three must never disagree.  ``db_path`` / ``avg_db_path`` are needed only
    when NC output is on, a positive bin exists, *and* a target path is already
    resolvable from the current data path.  Before Scan the generated path is
    unknown: an empty cell is the expected default, not a disabled output.  In a
    noh5 / nc-disabled build those files never exist: an empty path is the
    expected default, while a filled (leftover) hdf5 path is flagged as unused.
    """
    if base in _CONTEXT_NONE_PATHS:
        filled = any(v.strip() for v in vals)
        if not nc_enabled:  # noh5 / nc disabled: a filled hdf5 path is unused
            return (
                fmt_status(_S.get("sheet.combine.unused", "{key} unused in this build"), key=base)
                if filled
                else ""
            )
        if not (needs_paths and paths_expected):
            return ""  # no target can exist yet / only the bins row speaks
        if filled:
            return ""
        return fmt_status(
            _S.get("sheet.combine.unset", "{key} is empty — the combined output file will not be written"),
            key=base,
        )
    if base == "processing.binning.dt_bins":
        if any((p := parse_float(v)) is not None and p.is_integer() and p > 0 for v in vals):
            return ""
        return _S.get("sheet.combine.no_bins", "no positive dt_bins (noAvg is per-probe only)")
    return ""


# float64 round-trips decimal text exactly; 4 ULP covers serializer noise only.
_RTOL: Final = 4 * np.finfo(np.float64).eps


def _values_equal(a: Any, b: Any) -> bool:
    """Storage equality: exact text, else numeric within float64 round-trip noise.

    Display rounding (``any2str``) must never decide equality: a cell holding
    ``12.3456789`` is not at a default of ``12.346``.
    """
    sa, sb = str(a).strip(), str(b).strip()
    if sa == sb:
        return True
    fa, fb = parse_float(sa), parse_float(sb)
    return fa is not None and fb is not None and bool(np.isclose(fa, fb, rtol=_RTOL, atol=0.0))


def _existing_path(value: Any) -> bool:
    """True when *value* is a non-empty path resolving to an existing target.

    Single gate for path-header defaults: only an existing file may read as a
    default (``raw.path`` / coef source path / metadata root).  The
    local import keeps the sheet mixin modules acyclic (``style`` imports this
    module for the tint primitives).
    """
    if not isinstance(value, (str, Path)) or not str(value).strip():
        return False
    try:
        from .style import _path_exists

        return _path_exists(str(value))
    except (ImportError, OSError, ValueError):
        return False


class SheetTintMixin:
    """Default tinting + ghost placeholders + live time_ranges sync relation."""

    # ── ph-aware reads ────────────────────────────────────────────────

    def _cell_str(self, iid: Any, j: int) -> str:
        """Stored cell value as trimmed text; ghost placeholder cells read as ``""``.

        Raw storage is authoritative: formatted numeric cells yield their full
        float/int value and formatted date cells ``str(datetime)`` (seconds
        intact); display rounding belongs to the tksheet formatters only.
        Single read primitive for tint, validation and YAML write-back — the
        dim hint never leaks as data.
        """
        vals = self.sh.item(iid).get("values") or ()
        raw = vals[j] if j < len(vals) else ""
        cur = "" if raw is None else str(unwrap_singleton(raw))
        if cur.strip() and (ph := getattr(self, "_ph", None)) is not None:
            with suppress(AttributeError):
                if (r := self._internal_row(iid)) is not None and ph.has(r, j):
                    return ""
        return cur.strip()

    def _own_cols(self, m: Mapping[str, Any], *, with_len: bool = True) -> int:
        """Editable value-cell count of a row: scalar→1, ``time_ranges*``→``_nv``.

        ``with_len=False`` — container rows (``1d`` parents carrying ``len``
        for shape only) report 0; their child row holds the values.
        """
        if m.get("type") == "scalar":
            return 1
        if m.get("label", "").startswith("time_ranges"):
            return int(m.get("max_col", self._nv))
        return int(m.get("max_col") or (m.get("len") if with_len else 0) or 0)

    # ── live time_ranges window ───────────────────────────────────────

    def _time_ranges_iid(self) -> Any | None:
        """iid of the ``raw.time_ranges`` row (never the metadata ``time_range`` row)."""
        # Path-scoped: corrections rows share the ``time_ranges`` label since the
        # Vabs/time_ranges renames, so a label match would return a calib row.
        return next(
            (iid for iid, m in self._meta.items() if m.get("path") == "raw.time_ranges"),
            None,
        )

    def _selected_time_ranges_iid(self) -> Any | None:
        """Iid of the selected non-raw ``*.time_ranges`` row (plot-click target).

        The plot shade stays bound to ``raw.time_ranges``; selecting a
        corrections window row (cells or whole row) retargets plot clicks to
        it through the same fill machinery.  ``None`` keeps the raw target.
        """
        rows = {
            *self.sh.get_selected_rows(),
            *(r for r, _c in self.sh.get_selected_cells()),
        }
        return next(
            (
                iid
                for r in sorted(rows)
                if (iid := self._iid_at_row(r)) is not None
                and (path := str((self._meta.get(iid) or {}).get("path") or "")).endswith(".time_ranges")
                and path != "raw.time_ranges"
            ),
            None,
        )

    def _sheet_time_ranges(self) -> list[str]:
        """Live ``raw.time_ranges`` values (ghost cells excluded); cfg fallback."""
        if (iid := self._time_ranges_iid()) is not None and (
            cleaned := [
                v for v in (self._cell_str(iid, j) for j in range(self._own_cols(self._meta[iid]))) if v
            ]
        ):
            return cleaned
        tr = select_path(getattr(self, "_cfg", {}) or {}, "raw.time_ranges") or []
        return [str(v).strip() for v in tr if str(v).strip()]

    def _metadata_time_range_default(self, col_idx: int) -> str:
        """``raw.time_ranges[[0, -1]]`` — DRY for cell and tree tint."""
        # Walrus-in-conditional is a trap: the condition reads ``tr`` before
        # the assignment runs — assign first (regression: UnboundLocalError
        # on load of a sheet with a metadata time_range row).
        tr = self._sheet_time_ranges()
        return tr[0 if col_idx == 0 else -1] if tr else ""

    def _default_input_time_ranges(self) -> list[str]:
        """Held ``raw.time_ranges`` default: data edges, else metadata.

        The data-derived window wins when available and survives config
        reloads; the config's ``time_ranges`` are metadata-sync output and must
        never become the default.  Metadata ``time_range`` is only a fallback
        before/without a data read.  The held list — not the live sheet cells —
        backs the default, so deleting the row and pressing Enter restores the
        found window instead of staying blank.
        """
        data_tr = [
            str(v).strip()
            for v in (getattr(self, "_data_time_ranges", None) or [])
            if v is not None and str(v).strip()
        ]
        fallback: list[str] = []
        if not data_tr and isinstance(md := getattr(self, "_metadata", None), (list, tuple)) and len(md) >= 8:
            with suppress(Exception):
                raw = (md[6], md[7])
                vals = [str(v).strip() if v is not None else "" for v in raw]
                if all(vals) and not any(_meta_pairs.is_placeholder(v) for v in raw):
                    fallback = vals
        if not (data_tr or fallback):
            # Binary/legacy configs may be the only carrier of the data window.
            cfg_tr = select_path(getattr(self, "_cfg", {}) or {}, "raw.time_ranges") or []
            fallback = [str(v).strip() for v in cfg_tr if v is not None and str(v).strip()]
        # Defaults feed the editor directly — keep the same display spelling as cells.
        return [display_date(value) or value for value in (data_tr or fallback)]

    def _metadata_time_range_edges(self) -> tuple[str, str]:
        """``(start, end)`` journal edges from the raw 11-array; ``""`` where absent.

        Positional — unlike :meth:`_time_ranges_meta_window`, a missing start
        never shifts the end into the start slot.
        """
        md = getattr(self, "_metadata", None)
        if not isinstance(md, (list, tuple)) or len(md) < 8:
            return "", ""
        vals = (
            str(md[6]).strip() if md[6] is not None else "",
            str(md[7]).strip() if md[7] is not None else "",
        )
        return tuple(  # type: ignore[return-value]
            "" if _meta_pairs.is_placeholder(v) else v for v in vals
        )

    def _time_ranges_meta_window(self) -> list[str]:
        """Info_devices window from sync status, falling back to raw metadata."""
        meta_tr = [str(t) for t in ((getattr(self, "_sync_status", None) or {}).get("meta_tr") or ()) if t]
        if (
            len(meta_tr) < 2
            and isinstance(md := getattr(self, "_metadata", None), (list, tuple))
            and len(md) >= 8
        ):
            meta_tr = [str(t) for t in (md[6], md[7]) if not _meta_pairs.is_placeholder(t)]
        return meta_tr

    def _time_ranges_relation(self) -> tuple[str, list[str]]:
        """``(status, meta_tr)`` — live relation of the sheet window to info_devices.

        ``""`` — window or info_devices range absent; ``"equal"``; ``"broader"``
        — extends beyond either end (review); ``"differs"`` — narrowed/shifted.
        """
        meta_tr = self._time_ranges_meta_window()
        if len(meta_tr) < 2 or len(cur := self._sheet_time_ranges()) < 2:
            return "", meta_tr
        # Canonical compare — cells display str(datetime) (space form), stored YAML is ISO-T;
        # mixed spellings would compare lexicographically and misreport equal windows.
        s, e, ms, me = (iso_secs(x) or x for x in (cur[0], cur[-1], meta_tr[0], meta_tr[-1]))
        if (s, e) == (ms, me):
            return "equal", meta_tr
        return ("broader" if s < ms or e > me else "differs"), meta_tr

    def _time_ranges_broader_ends(self) -> tuple[bool, bool]:
        """``(start_broader, end_broader)`` vs the info_devices window."""
        meta_tr = self._time_ranges_meta_window()
        cur = self._sheet_time_ranges()
        if len(meta_tr) < 2 or len(cur) < 2:
            return False, False
        s, e, ms, me = (iso_secs(x) or x for x in (cur[0], cur[-1], meta_tr[0], meta_tr[-1]))
        return s < ms, e > me

    def _edge_window(self) -> list[tuple[Any, str]]:
        """Parsed edge-derived window ``[(dt, raw)]`` — scan cache, else lazy data edges."""
        edge = [
            str(v)
            for v in (
                getattr(self, "_edge_time_range", None) or getattr(self, "_data_time_ranges", None) or []
            )
        ]
        return [(d, v) for v in edge if (d := as_date(v)) is not None]

    def _outside_edges(self, cells: list[str]) -> list[str]:
        """Edge window when *cells*' interval is completely disjoint from it, else ``[]``.

        Shared by ``raw.time_ranges`` and metadata ``time_range``: a window
        entirely before/after the data edges can never select data — a known
        user error (error fg + hover detail). Overlap, including an open/absent
        bound, is never flagged.
        """
        edge = self._edge_window()
        if len(edge) < 2:
            return []
        cur = [d for s in cells if (d := as_date(s)) is not None]
        if not cur:
            return []
        start, end = cur[0], (cur[-1] if len(cur) > 1 else None)  # single value → open end
        return (
            [edge[0][1], edge[-1][1]] if (end is not None and end < edge[0][0]) or start > edge[-1][0] else []
        )

    def _time_ranges_outside_edges(self) -> list[str]:
        """Disjoint check for the live ``raw.time_ranges`` window (hover + tint)."""
        return self._outside_edges(self._sheet_time_ranges())

    def _time_ranges_detail(self) -> str:
        """Hover detail from the live relation (``""`` — nothing to report).

        Never cached: a narrowed window must not keep claiming it *matches*
        info_devices (regression: stale scan-time status lied on hover).
        Disjoint-from-edges wins over the info_devices relation (error over warning).
        """
        if outside := self._time_ranges_outside_edges():
            return fmt_status(_S["time_ranges.hover.outside"], s=outside[0], e=outside[-1])
        st, meta_tr = self._time_ranges_relation()
        if not st:
            return ""
        key = {"equal": "kept"}.get(st, st)
        return fmt_status(_S[f"time_ranges.hover.{key}"], s=meta_tr[0], e=meta_tr[-1])

    def apply_time_ranges_sync_status(self, status: dict | None) -> None:
        """Store the info_devices window; tint the live ``time_ranges`` row.

        The hover detail is derived live by :meth:`_time_ranges_detail` — the
        scan-time ``status`` classification is deliberately not trusted.
        """
        self._sync_status = status
        self._apply_time_ranges_tint()
        self._apply_validations()  # cells + node labels: error > warning > default

    def _apply_time_ranges_tint(self) -> None:
        """Per-cell fg: broader endpoints warn, default values stay blue, else normal."""
        target = self._time_ranges_iid()
        if target is None or (row := self._row_map().get(target)) is None:
            return
        m = self._meta[target]
        cols = range(self._own_cols(m))
        values = {c: self._cell_str(target, c) for c in cols}
        last_col = max((c for c, value in values.items() if value), default=None)
        start_broader, end_broader = self._time_ranges_broader_ends()
        warn = tcm_gui.theme.TAG_COLORS["warning"]
        ph = getattr(self, "_ph", None)
        for c in cols:
            if ph is not None and ph.has(row, c):
                continue  # ghost cells manage their own dim fg
            dv = self._default_for_cell(target, m, c)
            endpoint_broader = (c == 0 and start_broader) or (c == last_col and end_broader)
            at_default = bool(values[c]) and dv is not NO_DEFAULT and _values_equal(values[c], dv)
            self.sh.highlight_cells(
                row=row,
                column=c,
                fg=(
                    warn
                    if endpoint_broader
                    else (tcm_gui.theme.CELL_DEFAULT_VAL_FG if at_default else self._fg_default)
                ),
                redraw=False,
            )
        self.sh.redraw()

    # ── combine-disabled warning ──────────────────────────────────────

    def _live_has_positive_bins(self) -> bool:
        """True when the live ``processing.binning.dt_bins`` cells hold at least one positive bin."""
        for iid, m in self._meta.items():
            if m.get("is_metadata") or _base(str(m.get("path") or "")) != "processing.binning.dt_bins":
                continue
            return any(
                (p := parse_float(self._cell_str(iid, j))) is not None and p.is_integer() and p > 0
                for j in range(self._own_cols(m))
            )
        return False

    def _combine_paths_expected(self) -> bool:
        """True when the current data path resolves a generated NC target.

        Before Scan there is no usable ``raw.path``: the empty generated path
        is the expected default, not a disabled output.  Once the data path is
        known, an empty path cell means the user cleared it and the combined
        output will not be produced.
        """
        cfg = getattr(self, "_cfg", {}) or {}
        if any(tcm_paths.resolve_out_default(cfg, entity) for entity in ("db", "avg_db")):
            return True
        # The loaded cfg may still carry an empty path while the live cell (or a
        # just-edited path) already points at data — resolve against it too.
        live = ""
        if hasattr(self, "get_edited_input_path"):
            with suppress(Exception):
                live = (self.get_edited_input_path() or "").strip()
        if not live:
            return False
        raw_cfg = {**(cfg.get("raw") or {}), "path": live}
        probe = {**cfg, "raw": raw_cfg}
        return any(tcm_paths.resolve_out_default(probe, entity) for entity in ("db", "avg_db"))

    def _combine_detail(self) -> str:
        """Hover detail listing the reasons combining is disabled (``""`` when enabled)."""
        needs_paths = self._live_has_positive_bins()
        nc_enabled = tcm_paths.nc_enabled_for_cfg(getattr(self, "_cfg", {}) or {})
        paths_expected = self._combine_paths_expected()
        reasons = [
            reason
            for iid, m in self._meta.items()
            if not m.get("is_metadata")
            and (base := _base(str(m.get("path") or ""))) in _COMBINE_ROW_WARN
            and (
                reason := _combine_row_reason(
                    base,
                    [self._cell_str(iid, j) for j in range(self._own_cols(m))],
                    needs_paths=needs_paths,
                    nc_enabled=nc_enabled,
                    paths_expected=paths_expected,
                )
            )
        ]
        return "; ".join(reasons)

    def _apply_combine_tint(self) -> None:
        """Warning fg on ``out`` rows whose shown values disable the combined output.

        Each of :data:`_COMBINE_ROW_WARN`'s rows (``write.nc.db_path``,
        ``write.nc.avg_db_path``, ``processing.binning.dt_bins``) gets warning fg when its live
        cells mirror one of the :func:`tcm.processing._combine_probes` skip
        guards — notably a full-mode sheet showing a thin YAML auto-saved in
        simplified mode (``db_path: ~``, ``dt_bins: [0]``).  A ``None`` path
        the run cannot need (no positive live ``dt_bins``) carries no warning —
        only the bins row does.  Before Scan no generated target is resolvable,
        so the default empty path is expected (no warning); after the data path
        is known, clearing it warns that the combined file will not be written.
        In a noh5 / nc-disabled build the hdf5 paths are never produced: empty is
        the expected default and a filled leftover path warns as unused.  An
        enabled row is restyled back (gray at default, normal fg otherwise);
        ghost cells keep their own dim fg.
        Rows not present → no-op (simplified mode never renders them).  Log
        the reasons once per call at INFO.
        """
        row_of = self._row_map()
        ph = getattr(self, "_ph", None)
        warn_fg = tcm_gui.theme.TAG_COLORS["warning"]
        needs_paths = self._live_has_positive_bins()
        nc_enabled = tcm_paths.nc_enabled_for_cfg(getattr(self, "_cfg", {}) or {})
        paths_expected = self._combine_paths_expected()
        reasons: list[str] = []
        for iid, m in self._meta.items():
            if m.get("is_metadata") or (base := _base(str(m.get("path") or ""))) not in _COMBINE_ROW_WARN:
                continue
            if (r := row_of.get(iid)) is None:
                continue
            vals = [self._cell_str(iid, j) for j in range(self._own_cols(m))]
            reason = _combine_row_reason(
                base,
                vals,
                needs_paths=needs_paths,
                nc_enabled=nc_enabled,
                paths_expected=paths_expected,
            )
            if reason:
                reasons.append(reason)
            for j in range(self._own_cols(m)):
                if ph is not None and ph.has(r, j):
                    continue
                dv = self._default_for_cell(iid, m, j)
                at_def = bool(vals[j]) and dv is not NO_DEFAULT and _values_equal(vals[j], dv)
                self.sh.highlight_cells(
                    row=r,
                    column=j,
                    fg=warn_fg
                    if reason
                    else (tcm_gui.theme.CELL_DEFAULT_VAL_FG if at_def else self._fg_default),
                    redraw=False,
                )
        if reasons:
            key = (tuple(reasons),)
            if getattr(self, "_combine_log_key", None) != key:
                self._combine_log_key = key
                _lf.info("Combine disabled — {}", "; ".join(reasons))
        else:
            self._combine_log_key = None
        self.sh.redraw()

    # ── defaults ──────────────────────────────────────────────────────

    def _default_for_path(self, path: str) -> Any:
        """Default for a full model *path* — schema table plus generated NC paths.

        Generated NC paths (``db/avg_db/not_joined_db/raw_db``) have no schema
        literal: their default is :func:`tcm.paths.resolve_out_default` over the
        loaded cfg (``NO_DEFAULT`` when the run cannot need the file).  Single
        resolver shared by cell tint and :func:`build_patch`, so a cleared path
        cell and the gray "at default" state always agree.
        """
        if path in _GENERATED_OUT_PATHS:
            dv = tcm_paths.resolve_out_default(getattr(self, "_cfg", {}) or {}, _ENTITY_BY_PATH[path])
            return dv if dv else NO_DEFAULT
        return default_for_path(path)

    def _default_for_cell(self, iid: Any, m: dict, col_idx: int) -> Any:
        """Default value for cell at 0-based *col_idx*, or :data:`NO_DEFAULT`.

        ``is_metadata`` rows default to ghost-empty; ``time_range`` defaults to
        the live ``raw.time_ranges[0, -1]`` (copy-paste from that row grays
        instantly, re-evaluated on every edit via ``_apply_edit_value``).
        ``raw.time_ranges`` defaults to the held data/scan window when it
        exists, else metadata ``time_range``; the window is kept in
        ``_data_time_ranges`` and an emptied cell refills on Enter.
        ``None``/empty-list defaults ⇒ every cell defaults to ``""`` — so an
        emptied ``corrections.*.time_ranges`` row reads as at-default, not as modified.
        A blank ``azimuth_add`` also reads as default (its schema default is 0,
        but blank is the GUI's synced-trigger spelling).
        Generated NC paths (``db/avg_db/not_joined_db/raw_db``) ⇒
        :func:`tcm.paths.resolve_out_default` — ``None`` when the run cannot
        need the file (no positive ``dt_bins`` / binary output off) ⇒
        :data:`NO_DEFAULT`.
        Path headers are defaults only when their target exists: metadata root →
        computed ``device_dir/info_devices.yaml``; coef source path cell →
        ``coefficients.path`` dataclass default (``None`` — empty cell is the
        default, no implicit document search); source path cell →
        loaded run-YAML ``raw.path``.  A missing target is :data:`NO_DEFAULT`
        (normal color, still restorable by the edit path); empty/unset paths keep
        their historical ``""`` default.  Containers without a path leaf →
        :data:`NO_DEFAULT` (state = children).
        """
        if fields := m.get("bool_fields"):
            if 0 <= col_idx < len(fields):
                return self._default_for_path(f"{m.get('path')}.{fields[col_idx]}")
            return NO_DEFAULT
        if str(m.get("path") or "") == "coefficients.corrections.zeroing.g0xyz":
            # Window-computed vector counts as the default (blue) while the
            # window cells still match the stamp it was computed from.
            if (
                (computed := getattr(self, "_g0xyz_computed", None)) is not None
                and col_idx < len(computed)
                and tuple(self.get_calib_time_ranges("g0xyz")) == getattr(self, "_g0xyz_window", None)
            ):
                return computed[col_idx]
            return ""
        if m.get("key") == "coefs" and col_idx == 0:
            # No source document by default (schema ``None`` → empty cell is
            # the default state).  An explicitly set default path counts only
            # when it exists — a missing one must not tint the cell blue.
            dv = default_for_path("coefficients.path")
            if not dv:
                return ""
            return dv if _existing_path(dv) else NO_DEFAULT
        if m.get("is_metadata_root") and col_idx == 0:
            # An absent metadata file is the normal "new file" case — it is
            # not a default value, so the cell stays normal-colored (part 1/2).
            path = self._default_metadata_path()
            return path if _existing_path(path) else NO_DEFAULT
        if m.get("type") == "input" and col_idx == 0:
            # raw.path has no schema default (None) — restore the loaded run-YAML value.
            if not (stored := select_path(self._cfg, "raw.path")):
                return ""
            return stored if _existing_path(stored) else NO_DEFAULT
        if str(m.get("path") or "") == "raw.time_ranges":
            tr = self._default_input_time_ranges()
            return tr[col_idx] if 0 <= col_idx < len(tr) else ""
        if m.get("is_metadata"):
            if m.get("label") == "time_range" and 0 <= col_idx <= 1:
                return self._metadata_time_range_default(col_idx)
            return ""
        path = str(m.get("path") or "")
        if not path:
            return NO_DEFAULT
        if path in _GENERATED_OUT_PATHS:
            return self._default_for_path(path)
        if path == "coefficients.corrections.azimuth.azimuth_add" and not self._cell_str(iid, col_idx):
            # Blank trigger = synced/default; the schema 0 would otherwise make
            # a cleared cell read as modified (focused regression).
            return ""
        default = default_for_path(path)
        if default is NO_DEFAULT or isinstance(default, dict):
            return NO_DEFAULT
        if default is None:
            return ""
        if isinstance(default, (list, tuple)):
            return default[col_idx] if col_idx < len(default) else ""
        return default if col_idx == 0 else NO_DEFAULT

    def _node_at_default(self, iid: Any) -> bool:
        """True iff every cell in the node's subtree matches its default.

        Ghost placeholders count as ``""`` — empty metadata children (whose
        default IS empty) are at default → blue label; a child holding real
        data breaks the chain.  Parents without own defaults (``metadata``
        root, ``coefs`` container) defer to their children.

        ``coefficients.path`` — the coef source node's path cell
        — is the source locator whose file supplies missing matrices
        (``get_coefs_from_cfg``); tint reflects the matrix values and
        ignores the locator string and ``dates`` metadata — a file
        bringing non-default values for not-yet-shown coefs appears
        as new matrix rows after the immediate path-triggered reload
        (``notify_path_changed`` → ``get_coefs`` → ``load``), then
        tint updates.
        """
        m = self._meta.get(iid, {})
        # An absent/new metadata file must not read as "all defaults" (blue):
        # the parent node is dirty and normal-colored instead (part 1).
        if m.get("is_metadata_root"):
            if getattr(self, "_metadata_unsaved", False):
                return False
            target = (self.get_metadata_path() or "").strip() if hasattr(self, "get_metadata_path") else ""
            target = target or (self._default_metadata_path() or "").strip()
            if target and not _existing_path(target):
                return False
        # A broader live window is a review state, not a default state — keep
        # the label out of the blue-default group even when values equal it.
        if str(m.get("path") or "") == "raw.time_ranges" and any(self._time_ranges_broader_ends()):
            return False
        # Locator cells (coefs path, metadata root path) are skipped for the node
        # label — own_ok reflects data/children, not the pointer. Cell coloring
        # still tints them via _default_for_cell above.
        own_ok, has_defined = True, False
        for j in range(self._own_cols(m, with_len=False)):
            if (m.get("key") == "coefs" or m.get("is_metadata_root")) and j == 0:
                continue  # skip locator cell — node label reflects data, not the pointer
            if (dv := self._default_for_cell(iid, m, j)) is NO_DEFAULT:
                # NO_DEFAULT means the cell is not applicable (e.g. an unneeded
                # generated output path).  An empty cell is then at its default;
                # a filled one breaks the chain.
                if str(self._cell_str(iid, j)).strip():
                    own_ok = False
                    break
                has_defined = True
                continue
            has_defined = True
            if not _values_equal(self._cell_str(iid, j), dv):
                own_ok = False
                break
        # Exclude path child from subtree check
        kids = [k for k, km in self._meta.items() if km.get("parent") == iid and km.get("key") != "path"]
        if not has_defined and kids:
            return all(self._node_at_default(k) for k in kids)
        if kids:
            return own_ok and all(self._node_at_default(k) for k in kids)
        return own_ok and (has_defined or self._own_cols(m, with_len=False) == 0)

    def _node_has_error(self, iid: Any) -> bool:
        """True when an incomplete calib trigger sits at/in *iid*'s subtree.

        Each trigger row maps to its own kind; ``incomplete``
        (partial/non-numeric) blocks Run. Children recurse with the same
        rule — parents (incl. the stage roots) redden while anything below is
        incomplete.
        """
        invalid = getattr(self, "_invalid_iids", None)
        if invalid is not None and iid in invalid and iid in getattr(self, "_meta", {}):
            return True
        path = str(self._meta.get(iid, {}).get("path") or "")
        kind = path.rsplit(".", 1)[-1] if path.startswith("coefficients.corrections.") else None
        if kind in ("g0xyz", "coordinates", "azimuth_add"):
            with suppress(Exception):
                if str(self.apply_state(kind)) == "incomplete":  # type: ignore[attr-defined]
                    return True
        return any(self._node_has_error(k) for k, km in self._meta.items() if km.get("parent") == iid)

    def _node_has_warning(self, iid: Any) -> bool:
        """True when a warning state sits at/in *iid*'s subtree.

        Warning states: a broader ``raw.time_ranges`` window, or a
        ``write`` row whose shown values disable the combined output.  Propagates
        up so a parent header turns warning when any descendant warns.
        """
        m = self._meta.get(iid, {})
        if str(m.get("path") or "") == "raw.time_ranges" and any(self._time_ranges_broader_ends()):
            return True
        base = _base(str(m.get("path") or ""))
        if (
            base in _COMBINE_ROW_WARN
            and not m.get("is_metadata")
            and _combine_row_reason(
                base,
                [self._cell_str(iid, j) for j in range(self._own_cols(m))],
                needs_paths=self._live_has_positive_bins(),
                nc_enabled=tcm_paths.nc_enabled_for_cfg(getattr(self, "_cfg", {}) or {}),
                paths_expected=self._combine_paths_expected(),
            )
        ):
            return True
        return any(self._node_has_warning(k) for k, km in self._meta.items() if km.get("parent") == iid)

    def _node_label_fg(self, iid: Any) -> str:
        """Header fg priority: error > warning > default > normal."""
        if self._node_has_error(iid):
            return tcm_gui.theme.INVALID_FG
        if self._node_has_warning(iid):
            return tcm_gui.theme.TAG_COLORS["warning"]
        return tcm_gui.theme.NODE_DEFAULT_VALS_FG if self._node_at_default(iid) else self._fg_default

    def _apply_node_label_colors(self) -> None:
        """Repaint the index (header) column fg using :meth:`_node_label_fg`."""
        row_of = self._row_map()
        for iid in self._meta:
            if (r := row_of.get(iid)) is not None:
                self.sh.highlight_cells(
                    row=r,
                    column=0,
                    canvas="index",
                    fg=self._node_label_fg(iid),
                    redraw=False,
                    overwrite=False,
                )
        self.sh.redraw()

    # ── tint application ──────────────────────────────────────────────

    def _apply_default_fg(self) -> None:
        """Tint cells whose values match their resolved defaults (blue in light theme)."""
        ph = getattr(self, "_ph", None)
        for iid, m in self._meta.items():
            if (r := self._row_map().get(iid)) is None:
                continue
            for j in range(self._own_cols(m)):
                if ph is not None and ph.has(r, j):
                    continue  # ghost already dim — its emptiness IS the default state
                if not (cur := self._cell_str(iid, j)):
                    continue
                if (dv := self._default_for_cell(iid, m, j)) is NO_DEFAULT:
                    continue
                if _values_equal(cur, dv):
                    self.sh.highlight_cells(
                        row=r, column=j, fg=tcm_gui.theme.CELL_DEFAULT_VAL_FG, redraw=False, overwrite=False
                    )

    def _apply_edit_value(self, iid: Any, col: int, value: Any, *, restore_default: bool = False) -> None:
        """Restyle cell + ancestors after a committed value; re-tint the sync row.

        *restore_default* is opt-in: only an Enter commit (or the explicit
        empty-commit path) fills a non-empty default.  Delete/click-away leaves
        the cell empty so the stored value becomes ``None`` instead of silently
        restoring the default.
        """
        m = self._meta.get(iid, {})
        if m.get("is_metadata"):
            # Defer — sheet may not have committed yet; keeps ``metadata*`` label in sync
            self.sh.after_idle(self._apply_metadata_dirty_label)
        if str(m.get("path") or "") == "raw.time_ranges":
            self.sh.after_idle(self._apply_time_ranges_tint)  # broader⇄normal may flip
            self.sh.after_idle(self._apply_validations)  # invalid date wins over tint
        if str(m.get("path") or "") == "coefficients.corrections.zeroing.time_ranges":
            self.sh.after_idle(
                self.recompute_zeroing_g0xyz
            )  # window filled/cleared ⇒ recompute g0xyz defaults
        if _base(str(m.get("path") or "")) in _COMBINE_ROW_WARN:
            self.sh.after_idle(self._apply_combine_tint)  # combine-disabled state may flip
        if (ri := self._row_map().get(iid)) is None:
            return

        ph = getattr(self, "_ph", None)
        dv = self._default_for_cell(iid, m, col)
        # Enter on an empty cell fills the default; Delete/click-away keeps the
        # cell empty (the patch writer then stores None / RESET), so disabling
        # a path by clearing it still works.
        if (
            restore_default
            and isinstance(value, str)
            and not value.strip()
            and dv is not NO_DEFAULT
            and edit_text(dv).strip()
        ):
            if ph is not None and ph.has(ri, col):
                ph.untrack(self.sh, ri, col)
            with suppress(Exception):
                self.sh.set_cell_data(ri, col, dv, redraw=False)
            value = dv  # raw full precision, never the rounded display text

        if dv is not NO_DEFAULT and not (ph is not None and ph.has(ri, col)):
            self.sh.highlight_cells(
                row=ri,
                column=col,
                fg=tcm_gui.theme.CELL_DEFAULT_VAL_FG if _values_equal(value, dv) else self._fg_default,
                redraw=False,
                overwrite=False,
            )

        # node labels: error > warning > default > normal,
        # propagated up the ancestor chain after every committed value
        node: Any = iid
        while node is not None:
            if (nr := self._row_map().get(node)) is not None:
                self.sh.highlight_cells(
                    row=nr,
                    column=0,
                    canvas="index",
                    fg=self._node_label_fg(node),
                    redraw=False,
                    overwrite=False,
                )
            node = self._meta.get(node, {}).get("parent")
        self.sh.redraw()
        # Live coefficients edits (manual commit or instant apply) drive the
        # preview calculation: reload the current view with the edited values.
        if str(m.get("path") or "").startswith("coefficients."):
            with suppress(Exception):
                self.sh.after_idle(lambda: self._schedule_time_plot(preserve=True))

    def _apply_end_edit_style(self, event, col: int | None = None) -> None:
        """Toggle default/default-node fg after a committed edit."""
        c = col if col is not None else event.column
        r = event.row
        iid = self._iid_at_row(r)

        if iid is None:
            _lf.debug("end_edit r={} c={} → no iid (invalid display row)", r, c)
            return

        new_val = str(event.value) if event.value is not None else ""
        _lf.debug(
            "end_edit r={} c={} iid={} path={} val={!r}",
            r,
            c,
            iid,
            self._meta.get(iid, {}).get("path"),
            new_val,
        )
        restore_default = getattr(event, "key", "") in {"Return", "KP_Enter"}
        self._apply_edit_value(iid, c, new_val, restore_default=restore_default)
        # Manual g0xyz edit (this commit path only — programmatic writes via
        # _write_cell never land here): a changed component invalidates the
        # plumb window it was computed from.
        if str(
            self._meta.get(iid, {}).get("path") or ""
        ) == "coefficients.corrections.zeroing.g0xyz" and not (self._is_computed_g0xyz_value(c, new_val)):
            self.reset_zeroing_time_ranges()

    # ── ghost placeholders ────────────────────────────────────────────

    def _ghost_fg(self) -> str:
        """Ghost fg above this sheet's own table bg — live, theme-aware.

        :func:`tcm_gui.theme.ghost_fg` blends ≈3× fainter than the gray
        default; the background comes from the rendered MT canvas so dark
        mode (``change_theme``) is honored without a second palette table.
        """
        with suppress(TclError, AttributeError):
            bg = tcm_gui.theme.tk_color_to_hex(self.sh.MT, self.sh.MT.cget("background"))
            return tcm_gui.theme.ghost_fg(bg)
        return tcm_gui.theme.ghost_fg(tcm_gui.theme.ENTRY_BG_FALLBACK)

    def _placeholder_for(self, iid: Any, col_idx: int) -> str | None:
        """Ghost text for (iid, col): full-Hydra-path registry → field type generic."""
        m = self._meta.get(iid, {})
        if m.get("label") == "time_range" and col_idx in (0, 1):
            return _meta_pairs.EXAMPLES["time_range"][col_idx]
        if m.get("has_date") and col_idx == _DATE_PH_COL:
            return _DATE_FMT
        path = str(m.get("path") or "")
        if exs := _PH_BY_FIELD.get(path):
            return exs[col_idx if col_idx < len(exs) else col_idx % len(exs)]
        if "time_ranges" in path:  # date lists classify as text
            return _DATE_FMT
        with suppress(Exception):
            spec = self._cell_spec_for(iid, m, col_idx + self.DATA_COL_BASE)
            if spec.kind == "date":
                return _DATE_FMT
            if spec.kind == "number":
                return "0"
            # Multi-col text lists: date placeholder only for date-like fields (time_ranges*)
            if (
                spec.kind == "text"
                and m.get("is_string")
                and int(m.get("max_col", 0)) > 1
                and "time_ranges" in path
            ):
                return _DATE_FMT
        return None

    def _apply_placeholders(self) -> None:
        """Show ghosts in empty cells of every row (left-aligned, dim)."""
        row_of = self._row_map()
        dim_fg = self._ghost_fg()
        for iid, m in self._meta.items():
            if (r := row_of.get(iid)) is None:
                continue
            # date-only parents (2d/1d with has_date, max_col 0) — only date cell, no value ghosts
            if m.get("has_date") and m.get("max_col", 0) == 0:
                maxc = _DATE_PH_COL + 1
            else:
                maxc = self._own_cols(m)
            vals = self.sh.item(iid).get("values") or ()
            for c in range(maxc):
                # date-only parents have no value columns — only date at _DATE_PH_COL
                if m.get("has_date") and m.get("max_col", 0) == 0 and c != _DATE_PH_COL:
                    continue
                if c < len(vals) and vals[c] is not None and str(vals[c]).strip():
                    continue
                if self._ph.has(r, c):
                    continue
                if (ph := self._placeholder_for(iid, c)) is None:
                    continue
                # left-aligned to be distinct from right-aligned values
                self._ph.show(self.sh, r, c, ph, dim_fg)
                with suppress(Exception):
                    self.sh.align_cells(r, c, align="w", redraw=False)

    def _restore_placeholder(self, iid: Any, r: int, c: int) -> None:
        """Show the ghost in (r, c) when the cell is empty — after a deletion commit."""
        ph = getattr(self, "_ph", None)
        if ph is None or ph.has(r, c):
            return
        # ``0.0`` is a real value, not empty — never ``or ""`` a stored cell.
        if (stored := self.sh.get_cell_data(r, c)) is not None and str(stored).strip():
            return
        if txt := self._placeholder_for(iid, c):
            ph.show(self.sh, r, c, txt, self._ghost_fg())
            with suppress(Exception):
                self.sh.align_cells(r, c, align="w", redraw=False)
            self.sh.redraw()

    def _on_editor_closed(self, redraw: bool = True) -> None:
        """Restore the ghost when an editor closed on an empty cell (unified hook).

        ``MT.hide_text_editor_and_dropdown`` is the single funnel EVERY edit
        close (Escape, Enter-commit, click-away, FocusOut) goes through —
        ``open_text_editor`` calls plain ``hide_text_editor``, so no false fire
        mid-open.  Also notifies ``on_edit_end`` (App releases the edit-time
        status freeze here).
        """
        self._mt_close_editor_orig(redraw=redraw)
        if (cb := self.on_edit_end) is not None:
            try:
                cb()
            except Exception:  # noqa: BLE001 — a Tk callback must never escape
                _lf.exception("on_edit_end callback failed")
        with suppress(AttributeError, TypeError, IndexError, TclError):
            r, c = self.sh.MT.text_editor.coords
            if (iid := self._iid_at_row(r)) is not None and (int_row := self._internal_row(iid)) is not None:
                self._restore_placeholder(iid, int_row, c)
