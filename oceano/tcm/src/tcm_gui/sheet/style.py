"""Sheet styling: per-cell alignment/widgets, node fg, path-existence validation.

Mixin for :class:`tcm_gui.sheet.ConfigSheet`.

* :meth:`SheetStylesMixin._apply_styles` — tree-label fg priority (see
  :mod:`tcm_gui.sheet.tint`), uniform bg for browse rows, raw
  numeric/date formatters (storage vs display), date alignment + blue fg,
  dropdowns/checkboxes from the field's :class:`tcm_gui._cell_spec.CellSpec`,
  column-resize zones.
* :meth:`SheetStylesMixin._apply_validations` — red fg on rows failing their
  ``check``: ``"exists"`` path rows whose path resolves to nothing,
  ``"sorted"`` date rows (``time_ranges*``) that are unparseable or break
  ascending order; gray fg
  when the value matches its config default via
  :meth:`SheetTintMixin._default_for_cell`; reads via
  :meth:`SheetTintMixin._cell_str` so a ghost placeholder (deleted value) is
  skipped instead of validated.
"""

from __future__ import annotations

import glob as _glob_mod
from collections.abc import Mapping
from contextlib import suppress
from datetime import date, datetime, time
from pathlib import Path
from tkinter import TclError
from typing import Any

import numpy as np
from tksheet import formatter

import tcm_gui.theme
from tcm import _constants, _meta_pairs

from .._cell_spec import (
    DATE_DISPLAY_MINUTES_FMT,
    NUMBER_SPEC,
    TEXT_SPEC,
    CellSpec,
    any2str,
    as_bool,
    as_date,
    enum_values,
    iso_secs,
    parse_float,
    spec_for_path,
)
from ..cli_cfg import NO_DEFAULT
from .tint import _DATE_PH_COL, _values_equal


def _path_exists(path_str: str) -> bool:
    """True iff *path_str* resolves to a source or matches files via glob.

    A corrected ``@`` name is valid while only its raw counterpart exists (and
    vice versa): correction happens on read, so :func:`tcm.config_yaml.input_path_exists`
    resolves the pair instead of a plain ``Path.exists``.  That probe-aware
    resolution runs for data sources only: a non-data path (metadata YAML,
    coefs file, …) is answered by the plain existence check above, so the TCM
    name parser never reports it as a bad probe name.
    """
    p = Path(path_str).expanduser()
    if p.exists() or bool(_glob_mod.glob(path_str)):
        return True
    if p.suffix.lower() not in _constants.EXT_DATA_AVAILABLE:
        return False
    try:
        from tcm.config_yaml import input_path_exists
    except ImportError:
        return False
    return input_path_exists(path_str)


def _input_path_matches_config(path_str: str, page_stem: str) -> bool:
    """True iff *path_str* stem matches the config stem per ``format.pcid_key``.

    The input path "belongs" to this config when their canonical identities
    align (prefix/case/comment separators normalized — see
    ``docs/reference/io_formats.md``).  Missing/empty stems never match.
    """
    if not path_str or not page_stem:
        return False
    try:
        from tcm.format import pcid_key

        return pcid_key(Path(path_str).stem) == pcid_key(page_stem)
    except Exception:
        return False


def _to_number(v: Any, **_: Any) -> int | float | None:
    """Parse numeric storage; formatter calls this on set/edit, not on display."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return v
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    s = str(v).strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        return float(s)


def _display_number(v: Any, **_: Any) -> str:
    """Display contract stays ``:g`` ≈ 6 significant digits; storage is untouched."""
    return any2str(v)


# ``str`` keeps unparseable pasted text visible; ``type(None)`` must be listed
# explicitly because ``data_to_str`` (display path) validates against the raw
# tuple, where ``nullable`` alone would show "NaN" for empty cells.
_NUMBER_FMT = formatter(
    datatypes=(int, float, str, type(None)),
    format_function=_to_number,
    to_str_function=_display_number,
    nullable=True,
)


def _to_datetime(v: Any, **_: Any) -> datetime | str | None:
    """Parse date cells; keep unparseable text so validation can paint/block it."""
    if isinstance(v, datetime):
        return v
    if isinstance(v, date):
        return datetime.combine(v, time.min)
    if v is None:
        return None
    s = str(v).strip()
    return (as_date(s) or s) if s else None


def _datetime_display(v: Any, **_: Any) -> str:
    """Screen spelling: minutes only; storage keeps the seconds."""
    if isinstance(v, datetime):
        return v.strftime(DATE_DISPLAY_MINUTES_FMT)
    return "" if v is None else str(v)


def _date_clipboard(v: Any, **_: Any) -> str:
    """Copy/export keeps ISO-T seconds (display is minutes only)."""
    return (
        v.isoformat(sep="T", timespec="seconds") if isinstance(v, datetime) else ("" if v is None else str(v))
    )


_DATE_FMT_OPTS = formatter(
    datatypes=(datetime, str, type(None)),
    format_function=_to_datetime,
    to_str_function=_datetime_display,
    clipboard_function=_date_clipboard,
    nullable=True,
)


class SheetStylesMixin:
    """Row/cell styling and validation for the config tree."""

    # Coef meta types — always numeric; skip Hydra path resolution for these.
    _COEF_TYPES = frozenset({"2d", "1d_flat", "scalar", "_coef_child"})

    def _node_depth(self, iid: Any) -> int:
        """Tree depth of *iid*: top-level roots are 0, their children are 1."""
        depth, parent = 0, self._meta.get(iid, {}).get("parent")
        while parent:
            depth += 1
            parent = self._meta.get(parent, {}).get("parent")
        return depth

    def _apply_open(self) -> None:
        """Apply the auto open policy: default nodes contract, non-default ones expand.

        Every all-default container contracts, including the stage roots
        and the ``metadata`` root.  Non-default top-level sections expand;
        second-level containers always contract so a deep section never unfolds
        on load.  Deeper containers keep the default/non-default rule, so
        expanding the contracted second level reveals changed rows instantly.
        """
        for iid, m in list(self._meta.items()):
            try:
                children = self.sh.get_children(iid)
            except (AttributeError, TclError, TypeError, ValueError):
                children = ()
            if not children:
                continue
            nad = getattr(self, "_node_at_default", None)
            try:
                at_default = bool(nad(iid)) if callable(nad) else not bool(m.get("open"))
            except (AttributeError, IndexError, KeyError, TclError, TypeError, ValueError):
                at_default = not bool(m.get("open"))
            desired = False if at_default or self._node_depth(iid) == 1 else True
            with suppress(AttributeError, TclError, TypeError):
                self.sh.item(iid, open_=desired)
            m["open"] = desired

    def _cell_spec_for(self, iid: str, m: Mapping[str, Any], meta_col: int) -> CellSpec:
        """Resolve ``CellSpec`` for a cell at *meta_col* in row *iid*."""
        if m.get("type") in self._COEF_TYPES:
            return NUMBER_SPEC
        # Metadata numeric columns: sea_depth/h_above/lat/lon/burst_dt/bursts_t → number.
        if m.get("is_metadata"):
            # paired label → column within pair (0/1) → 11-array index
            try:
                idxs = dict(_meta_pairs.PAIRS)[m.get("label", "")]
                col0 = meta_col - self.DATA_COL_BASE
                if 0 <= col0 < len(idxs) and idxs[col0] in _meta_pairs.NUMERIC_IDXS:
                    return NUMBER_SPEC
            except Exception:
                pass
            return TEXT_SPEC
        if fields := m.get("bool_fields"):
            idx = meta_col - self.DATA_COL_BASE
            if 0 <= idx < len(fields):
                return spec_for_path(self._config_root, f"{m.get('path')}.{fields[idx]}")
        # Strip array indices (e.g. "coefficients.Ag[0]" → "…Ag")
        path = str(m.get("path", iid))
        clean = path.split("[")[0] if "[" in path else path
        return spec_for_path(self._config_root, clean)

    @staticmethod
    def _clear_cell_widgets(sh: Any, r: int, c: int) -> None:
        """Remove existing dropdown/checkbox at (r, c) before re-creating."""
        with suppress(AttributeError, KeyError, ValueError, TypeError):
            sh.delete_dropdown(r, c)
        with suppress(AttributeError, KeyError, ValueError, TypeError):
            sh.delete_checkbox(r, c)

    def _apply_metadata_dirty_label(self) -> None:
        """Append ``*`` to ``metadata`` tree label when metadata dirty, remove when clean."""
        for iid, m in self._meta.items():
            if not m.get("is_metadata_root"):
                continue
            if iid not in self._row_map():
                continue
            dirty = getattr(self, "is_metadata_dirty", False) and self.is_metadata_dirty()
            label = "metadata*" if dirty else "metadata"
            # Tree label via highlight is fg only; update text via item
            with suppress(Exception):
                cur = self.sh.item(iid).get("text", "")
                if cur != label:
                    self.sh.item(iid, text=label)
            break

    def _apply_styles(self) -> None:
        sh = self.sh

        bg = tcm_gui.theme.resolved_frame_bg(sh)
        meta_bg = tcm_gui.theme.META_TREE_BG
        config_bg = tcm_gui.theme.CONFIG_TREE_BG
        self._fg_default = tcm_gui.theme.FG_DEFAULT

        with suppress(AttributeError, TypeError):
            sh.set_options(index_background=bg)

        row_of = self._row_map()
        first_data_col = self.DATA_COL_BASE - 1  # tksheet 0-based
        total_cols = sh.total_columns()
        resize_cells: set[tuple[int, int]] = set()

        # Metadata root + all its descendants get the tinted tree column.
        meta_roots = {iid for iid, m in self._meta.items() if m.get("is_metadata_root")}
        meta_descendants = set(meta_roots)
        for iid, m in self._meta.items():
            if iid in meta_descendants:
                continue
            cur = m.get("parent")
            while cur:
                if cur in meta_descendants:
                    meta_descendants.add(iid)
                    break
                cur = self._meta.get(cur, {}).get("parent")

        for iid, m in self._meta.items():
            if (r := row_of.get(iid)) is None:
                continue

            is_input = m.get("type") == "input"
            is_browse = is_input or m.get("browse")
            is_meta = iid in meta_descendants
            max_col = int(m.get("max_col") or 0)

            # ── 1) node label — treeview column = "index" canvas ──
            # Input row: button-face bg + normal black fg; other rows: blue/black fg.
            # Incomplete calib triggers paint the label red (error wins everywhere).
            # Metadata subtree gets a tinted tree column to visually separate it;
            # non-metadata config nodes get a cooler lavender tint.
            sh.highlight_cells(
                row=r,
                column=0,
                canvas="index",
                bg=meta_bg if is_meta else config_bg,
                fg=self._node_label_fg(iid),
                redraw=False,
            )

            # ── 1b) browse/input rows: paint ALL columns uniform ────
            # Prevents colour mismatch between col-0 and overflow columns.
            if is_browse:
                for col in range(first_data_col, total_cols):
                    sh.highlight_cells(row=r, column=col, bg=bg, redraw=False)

            date_cols = tuple(int(c) for c in (m.get("meta_date_cols") or ()))
            date_set = frozenset(date_cols)

            # ── 2) metadata row bg up to last date cell inclusive ───
            if date_cols and (last_tk := max(date_cols) - self.DATA_COL_BASE) >= first_data_col:
                for col in range(first_data_col, last_tk + 1):
                    sh.highlight_cells(row=r, column=col, bg=bg, redraw=False)

            # ── 3) date cells: formatter, alignment + blue fg ─────────
            # Format by row type, not ``date_cols`` (loaded-empty rows may not
            # advertise date columns yet). Display shows minutes; storage keeps
            # datetime seconds; invalid text stays a string for red validation.
            date_cells = set()
            if m.get("has_date"):
                date_cells.add(_DATE_PH_COL)  # coef date cells (0-based col 1)
            if m.get("check") == "sorted":
                date_cells.update(range(max_col))  # time_ranges / time_range
            for col in date_cells:
                sh.format_cell(r, col, formatter_options=_DATE_FMT_OPTS, redraw=False)
            # Left-align so allow_cell_overflow extends to next empty cell
            # (right-aligned dates are clipped on the left when narrow, ghost
            # placeholders are left-aligned and overflow — make real dates match).
            for dc in date_cols:
                col = dc - self.DATA_COL_BASE
                if col >= first_data_col:
                    sh.align_cells(r, col, align="w", redraw=False)
                    if m.get("date_style") == "blue":
                        sh.highlight_cells(
                            row=r,
                            column=col,
                            fg=tcm_gui.theme.NODE_DEFAULT_VALS_FG,
                            highlight_fg=tcm_gui.theme.NODE_DEFAULT_VALS_FG,
                            redraw=False,
                        )

            # ── 4) build resize cells: non-browse data cells only ──
            # Browse rows use overflow — no column boundaries needed.
            if max_col > 0 and not is_browse:
                for col in range(max_col):
                    resize_cells.add((r, col))

            for meta_col in range(1, max_col + 1):
                col = meta_col - self.DATA_COL_BASE
                if col < 0 or meta_col in date_set:
                    continue

                spec = self._cell_spec_for(iid, m, meta_col)
                self._clear_cell_widgets(sh, r, col)

                if spec.kind == "bool":
                    checked = as_bool(sh.get_cell_data(r, col))
                    fields = m.get("bool_fields") or ()
                    label = fields[col] if col < len(fields) else ""
                    sh.create_checkbox(r, col, checked=checked, state="normal", redraw=False, text=label)
                    sh.set_cell_data(r, col, checked, redraw=False)

                elif spec.kind == "enum" and spec.enum is not None:
                    values = enum_values(spec.enum)
                    if values:
                        current = str(sh.get_cell_data(r, col) or "")
                        if current and current not in values:
                            current = values[0]
                        sh.create_dropdown(
                            r,
                            col,
                            values=values,
                            set_value=current,
                            state="normal",
                            redraw=False,
                        )
                    sh.align_cells(r, col, align="w", redraw=False)

                elif spec.kind == "text":
                    # Left-align to preserve allow_cell_overflow (extends RIGHT).
                    # The floated overlay PathField shows the right-aligned end.
                    sh.align_cells(r, col, align="w", redraw=False)

                elif spec.kind == "number":
                    raw = sh.get_cell_data(r, col)
                    numeric = (
                        raw is None
                        or (isinstance(raw, (int, float, np.number)) and not isinstance(raw, bool))
                        or (isinstance(raw, str) and parse_float(raw) is not None)
                    )
                    if numeric:  # skip string scalars such as Vabs.version
                        sh.format_cell(r, col, formatter_options=_NUMBER_FMT, redraw=False)
                    sh.align_cells(r, col, align="e", redraw=False)

                elif spec.kind == "date":
                    sh.format_cell(r, col, formatter_options=_DATE_FMT_OPTS, redraw=False)
                    sh.align_cells(r, col, align="w", redraw=False)

                else:  # unknown kinds keep the historical right-align
                    sh.align_cells(r, col, align="e", redraw=False)

        self._col_resize.set_resize_cells(resize_cells)
        sh.redraw()

    def _apply_validations(self, target_iid: Any = None) -> None:
        """Red fg on any cell whose ``check`` validation fails.

        Called after every edit commit and at the end of ``load()``.
        The failing row iids are tracked in ``_invalid_iids`` so
        :meth:`SheetTintMixin._node_has_error` can propagate the error to every
        ancestor header (a stage root reddens for an invalid ``time_ranges``).
        ``check: "exists"`` rows (``raw.path``, coef source path cell) are
        marked red when the path doesn't exist on disk; glob patterns are red
        only when zero matches; ``~`` is expanded.  ``check: "sorted"`` rows
        (``raw.time_ranges``, metadata ``time_range``) — red on any date cell
        that is unparseable or breaks ascending order, see :meth:`_validate_dates`.  Values
        are read through :meth:`_cell_str` — a deleted value (ghost
        placeholder) reads empty and is skipped, never validated against the
        placeholder text.  Sentinels (``<…>``) are never marked invalid.
        """
        sh = self.sh
        row_of = self._row_map()

        invalid = getattr(self, "_invalid_iids", None)
        if invalid is None:
            self._invalid_iids = set()
            invalid = self._invalid_iids
        full_pass = target_iid is None
        if full_pass:
            invalid.clear()

        for iid, m in self._meta.items():
            if not (check := m.get("check")):
                continue
            if target_iid is not None and iid != target_iid:
                continue
            if (r := row_of.get(iid)) is None:
                continue

            row_invalid = False
            if check == "exists":
                path_str = self._cell_str(iid, 0)
                if not path_str or path_str.startswith("<"):
                    invalid.discard(iid)
                    continue

                exists = _path_exists(path_str)
                # An absent metadata file is the normal "save new file in default
                # path" case — not an error, so keep normal color (part 1).
                if m.get("is_metadata_root") and not exists:
                    sh.highlight_cells(row=r, column=0, fg=self._fg_default, redraw=False)
                    invalid.discard(iid)
                    continue

                if exists:
                    # Restore normal fg: gray if value matches config default, else default fg.
                    dv = self._default_for_cell(iid, m, 0)
                    if dv is not NO_DEFAULT and _values_equal(path_str, dv):
                        restore_fg = tcm_gui.theme.CELL_DEFAULT_VAL_FG
                    elif m.get("type") == "input" and _input_path_matches_config(
                        path_str, getattr(self, "_page_stem", "")
                    ):
                        # raw.path "belongs" to this config — a different but same-probe
                        # file (stem matches per pcid_key) also reads as default.
                        restore_fg = tcm_gui.theme.CELL_DEFAULT_VAL_FG
                    else:
                        restore_fg = self._fg_default
                    sh.highlight_cells(row=r, column=0, fg=restore_fg, redraw=False)
                    invalid.discard(iid)
                else:
                    sh.highlight_cells(row=r, column=0, fg=tcm_gui.theme.INVALID_FG, redraw=False)
                    row_invalid = True
            elif check == "sorted":
                row_invalid = bool(self._validate_dates(iid, m, r))

            if row_invalid:
                invalid.add(iid)
            else:
                invalid.discard(iid)

        apply_labels = getattr(self, "_apply_node_label_colors", None)
        if callable(apply_labels):
            apply_labels()  # repaints index labels and redraws once
        else:
            sh.redraw()
        if self.on_validity_change:
            self.on_validity_change()

    def _validate_dates(self, iid: Any, m: Mapping[str, Any], r: int) -> bool:
        """Red fg on date cells of a ``check: "sorted"`` row failing format or order.

        ``raw.time_ranges`` / ``metadata.time_range`` hold ordered ISO dates.
        A non-empty cell unparseable by :func:`as_date` (ISO or dd.mm.yyyy)
        gets :data:`~tcm_gui.theme.INVALID_FG` — the same format error that
        makes the write path skip the row (see ``sheet.patch.build_patch``).
        A parseable cell breaking the sequence against its parseable neighbors
        gets the same error fg.  ``raw.time_ranges`` and metadata ``time_range``
        cells are also red when the whole interval misses the newly determined
        data edges (:meth:`SheetTintMixin._outside_edges`).  Valid cells restore
        gray (at default, compared via :func:`~tcm_gui._cell_spec.iso_secs` so
        display spelling never masks equality) / warning (broader input window —
        keeps the tint :meth:`SheetTintMixin._apply_time_ranges_tint` painted
        before this) / normal fg.  Returns ``True`` when any cell was invalid.
        """
        sh = self.sh
        invalid = False
        # Collect (col, str, datetime) — non-empty, parseable, non-sentinel cells
        parsed: list[tuple[int, str, datetime]] = []
        for c in range(self._own_cols(m)):
            s = self._cell_str(iid, c)
            if not s or s.startswith("<"):
                continue
            if (dt := as_date(s)) is None:
                # Format error — red now; the row stays out of the YAML write.
                sh.highlight_cells(row=r, column=c, fg=tcm_gui.theme.INVALID_FG, redraw=False)
                invalid = True
                continue
            parsed.append((c, s, dt))
        if not parsed:
            return invalid

        # raw.time_ranges — broader start/end endpoints warn independently;
        # warning wins over the default-blue tint, but invalid dates win over both.
        start_broader, end_broader = (
            self._time_ranges_broader_ends()
            if str(m.get("path") or "") == "raw.time_ranges"
            else (False, False)
        )
        last_col = max((c for c in range(self._own_cols(m)) if self._cell_str(iid, c)), default=None)
        # Whole interval outside the data edges is an error, like an inverted pair.
        # Path-scoped: calib ``time_ranges`` rows share the label but not the edge rule.
        disjoint = bool(
            (str(m.get("path") or "") == "raw.time_ranges" or m.get("label") == "time_range")
            and self._outside_edges([s for _, s, _ in parsed])
        )

        for i, (c, s, dt) in enumerate(parsed):
            is_unsorted = (i > 0 and dt < parsed[i - 1][2]) or (i < len(parsed) - 1 and dt > parsed[i + 1][2])
            if disjoint or is_unsorted:
                sh.highlight_cells(row=r, column=c, fg=tcm_gui.theme.INVALID_FG, redraw=False)
                invalid = True
            else:
                dv = self._default_for_cell(iid, m, c)
                endpoint_broader = (c == 0 and start_broader) or (c == last_col and end_broader)
                if endpoint_broader:
                    fg = tcm_gui.theme.TAG_COLORS["warning"]
                elif dv is not NO_DEFAULT and (iso_secs(s) or s) == (iso_secs(str(dv)) or str(dv)):
                    fg = tcm_gui.theme.CELL_DEFAULT_VAL_FG
                else:
                    fg = self._fg_default
                sh.highlight_cells(row=r, column=c, fg=fg, redraw=False)
        return invalid
