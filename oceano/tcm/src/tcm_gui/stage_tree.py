"""Per-probe stage tree: live and restored view of one probe's processing.

Top level — the full stage plan (load, coefs, proc, per-bin NC/TSV); children —
the substages each stage is expected to emit.  The plan is pre-created so the
tree is a hierarchy, not a list of events; live records only change state,
colour, and the numbered text of the current substage.

Fed two ways, one parser: queue records carrying ``stage_fresh`` /
``stage_prefix`` (live) and :class:`tcm.journal.ProbeState` (restore).  The
widget is reused across tabs — the App remaps ``pcid`` and replays the active
tab's snapshot; only the active tab is observed live.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from tkinter import font as tkfont
from tkinter import ttk
from typing import Final

from utils import log_init

from tcm import _constants
from tcm.states import HIER, SUBPLAN, Stage, display_name, stage_number

from ._i18n import STRINGS as _S
from ._i18n import fmt_status
from .const import set_widget_meta
from .journal import ProbeState, parse_prefix

_DEFAULT_PLAN: Final = (Stage.RAW, Stage.COEFS, Stage.PROC, Stage.WRITE)
_lf = log_init.LoggingStyleAdapter(__name__)

# Sticky priority: level escalation outranks state, interrupted outranks all.
# ``disabled`` marks historical-only rows; warnings/errors still outrank it.
_PRIOR: Final = {
    "pending": 0,
    "disabled": 0,
    "done": 1,
    "running": 2,
    "warning": 3,
    "error": 4,
    "critical": 5,
    "interrupted": 6,
}


def _base_linespace(widget) -> int:
    """Default Treeview font linespace — row-height source for both style and fit."""
    try:
        return tkfont.Font(font=ttk.Style(widget).lookup("Treeview", "font") or "TkDefaultFont").metrics(
            "linespace"
        )
    except Exception:
        return 15


class _FileStore(dict):
    """Dict of iid -> list[path] that is also callable for getter-style access."""

    def __call__(self, iid=None):
        if iid is None:
            return {k: list(v) for k, v in self.items()}
        return list(self.get(str(iid), []))


def _as_source_set(item) -> set[str] | None:
    """One provenance spec: ``None`` keeps old sources, a string/set adds them."""
    if item is None:
        return None
    return {item} if isinstance(item, str) else {str(part) for part in item}


def _source_sets(source, count: int) -> list[set[str] | None]:
    """Normalize a provenance argument to one source set per path.

    A string or set applies to every path; a sequence of the same length is
    per-path (``None`` means "keep existing provenance"); a shorter sequence of
    strings is a multi-source set for every path.
    """
    if isinstance(source, str):
        return [{source}] * count
    if isinstance(source, (set, frozenset)):
        return [set(source)] * count
    values = list(source) if isinstance(source, (list, tuple)) else [source]
    if len(values) == count:
        return [_as_source_set(item) for item in values]
    if values and all(isinstance(item, str) for item in values):
        return [set(values)] * count
    return [_as_source_set(values[0]) if values else {"config"}] * count


@dataclass(frozen=True, slots=True)
class FileRoots:
    """Categorized roots for relative file names found in a journal.

    Output roots come from :class:`tcm.paths.PathLayout`, which anchors relative
    ``out.*_path`` values at ``proc_dir`` — never at the process cwd (often
    ``_raw``).  ``fallback`` keeps the legacy flat-root behaviour for callers
    that only have one root list.
    """

    raw: tuple[str, ...] = ()
    input: tuple[str, ...] = ()
    text: tuple[str, ...] = ()
    db: tuple[str, ...] = ()
    fallback: tuple[str, ...] = ()

    def all(self) -> tuple[str, ...]:
        """Every root in stable order, without duplicates."""
        return tuple(dict.fromkeys((*self.raw, *self.input, *self.text, *self.db, *self.fallback)))

    def for_path(self, stage: str | None, suffix: str) -> tuple[str, ...]:
        """Preferred roots for a logged path of *stage* and *suffix*."""
        suffix = suffix.lower()
        if stage == Stage.RAW:
            preferred = (*self.raw, *self.input)
        elif stage == Stage.COEFS and suffix in {".nc", ".h5"}:
            # Coefficients writes the raw archive and saves coefs back into the
            # source NC; both live with raw/input data, never in proc DBs.
            preferred = (*self.raw, *self.input)
        elif suffix in {".tsv", ".csv"}:
            preferred = (*self.text, *self.db)
        elif suffix in {".nc", ".h5"}:
            preferred = (*self.db, *self.text)
        else:
            preferred = ()
        return tuple(dict.fromkeys(preferred)) or self.all()


class StageTree(ttk.Treeview):
    """One reusable tree widget, remapped to the active tab's probe."""

    def __init__(
        self,
        parent,
        pcid: str,
        on_pick,
        on_layout=None,
        on_header_click=None,
        on_heading_click=None,
        on_config_click=None,
        header_click=None,
        config_click=None,
        on_status=None,
        on_file_open=None,
        on_file_hover=None,
        on_files_changed=None,
        status_callback=None,
        file_open_callback=None,
        **_extra,
    ) -> None:
        super().__init__(
            parent, style="Stage.Treeview", columns=(), show="tree headings", selectmode="browse"
        )
        self.pcid = str(pcid)
        self._on_pick = on_pick
        self.on_status = on_status or status_callback
        self.on_file_open = on_file_open or file_open_callback
        self.on_file_hover = on_file_hover
        self.on_files_changed = on_files_changed
        self.files = _FileStore()
        self._files = self.files
        self._file_sources: dict[str, list[set[str]]] = {}
        self.planned_files: set[str] = set()
        self.planned_raw_nc: tuple[str, ...] = ()  # raw archive, owned by Coefficients›Save
        self.planned_groups: dict[str, tuple[str, ...]] = {}  # role → planned paths (no journal needed)
        self._warned_files: set[tuple[str, str]] = set()
        self._text_left_cache: dict[str, int] = {}
        self.file_roots: list[str] = []
        self._on_layout = on_layout
        header_cb = next(
            (
                cb
                for cb in (on_header_click, on_heading_click, on_config_click, header_click, config_click)
                if cb is not None
            ),
            None,
        )
        self._header_click = header_cb
        self.on_header_click = header_cb
        self._header_pressed = False
        from tkinter import ttk as _ttk

        import tcm_gui.theme as _th

        _st = _ttk.Style()
        _st.configure(
            "Stage.Treeview",
            background=_th.ENTRY_BG_FALLBACK,
            foreground=_th.FG_DEFAULT,
            fieldbackground=_th.ENTRY_BG_FALLBACK,
            borderwidth=0,
            relief="flat",
        )
        _st.configure(
            "Stage.Treeview.Heading",
            background=_th.ENTRY_BG_FALLBACK,
            foreground=_th.FG_DEFAULT,
            relief="flat",
            borderwidth=0,
        )
        _st.map("Stage.Treeview.Heading", relief=[("active", "flat"), ("pressed", "flat")])
        # Keep tag foregrounds (warning/error/done) visible while a row is
        # selected: the default Treeview map forces SystemHighlightText, which
        # hides the level tint.  Only the selected background is themed.
        _st.map(
            "Stage.Treeview",
            background=[("selected", _th.STAGE_CURRENT_BG)],
            foreground=[("disabled", _th.TAG_COLORS["debug"])],
        )
        _base_font = tkfont.Font(font=_st.lookup("Treeview", "font") or "TkDefaultFont")
        _st.configure("Stage.Treeview", rowheight=_base_font.metrics("linespace") + 2)
        self.heading("#0", text=str(pcid))
        self.column("#0", width=250, minwidth=80, stretch=True)
        self.tag_configure("pending", foreground=_th.FG_DEFAULT)
        self.tag_configure("disabled", foreground=_th.TAG_COLORS["debug"])
        self.tag_configure("done", foreground=_th.DONE_FG)
        self.tag_configure("running", foreground=_th.FG_DEFAULT)
        self.tag_configure("current", foreground=_th.FG_DEFAULT, background=_th.STAGE_CURRENT_BG)
        self.tag_configure("interrupted", foreground=_th.TAG_COLORS["error"])
        for lvl, clr in _th.TAG_COLORS.items():
            self.tag_configure(lvl, foreground=clr)
        self._tag: dict[str, str] = {}  # iid → current tag (single)
        self._state: dict[str, str] = {}  # iid → pending|running|done
        self._items: set[str] = set()
        self._base: dict[str, str] = {}  # node iid → rendered label
        self._bare: dict[str, str] = {}  # node iid → canonical stage/sub name
        self._info: dict[str, str] = {}  # node iid → running info suffix
        self._counts: dict[str, tuple[int, int]] = {}  # node iid → (current, total)
        self._count_cache: dict[str, dict[str, tuple[int, int]]] = {}  # pcid → counts
        self._done: set[str] = set()  # iid with an explicit ``done`` marker
        self._disabled: set[str] = set()  # historical-only rows
        self._disabled_reason: dict[str, str] = {}  # iid → nc|tsv|combine|write|stage
        self._cur: str | None = None  # running stage iid
        self._cur_num: int = 0  # running stage number
        self._live: str | None = None  # live sublevel row iid
        self.user_owned: set[str] = set()  # nodes the user opened — never auto-close
        self._guard = 0
        self._plan: list[str] = []
        self._current_subs: dict[str, tuple[str, ...]] = {}
        self._sub_totals: dict[str, int] = {}  # canonical sub name → planned denominator
        self._load_work: int = 0  # pre-Run Load chunk plan (0 disables the counter)
        self.dt_min_proc: timedelta | None = None  # raw-binning threshold for the label
        self._mouse_pressed = False  # a mouse button went down on this tree
        self._suppress_select = False  # selection event produced by our own mouse pick
        self.bind("<<TreeviewOpen>>", lambda _: self._own(True))
        self.bind("<<TreeviewClose>>", lambda _: self._own(False))
        self.bind("<<TreeviewSelect>>", self._select)
        self.bind("<ButtonPress-1>", self._on_press, add="+")
        self.bind("<ButtonRelease-1>", self._on_release, add="+")
        self.bind("<Motion>", self._on_motion_files, add="+")
        set_widget_meta(
            self, status=fmt_status(_S.get("stage_tree.status", "Stage journal: {pcid}"), pcid=self.pcid)
        )
        self.reset()

    # ── plan / nodes ───────────────────────────────────────────────
    def reset(
        self,
        plan: Sequence[str] | None = None,
        write_subs: Sequence[str] | None = None,
        sub_totals: Mapping[str, int] | None = None,
        *,
        proc_subs: Sequence[str] | None = None,
        dt_min_proc: timedelta | None = None,
        load_work: int | None = None,
        preserve_counts: bool = False,
        preserve_planned: bool = False,
    ) -> None:
        """Clear and pre-create the current stage/substage hierarchy.

        *write_subs* / *proc_subs* are the config-derived subplans for the
        logical ``write`` and ``proc`` stages; other stages use the static
        :data:`SUBPLAN` registry.  *dt_min_proc* only changes the
        ``binning_raw`` label.  *sub_totals* supplies planned denominators
        (``Binning raw``/``Velocity``/``Pressure``/``NC``/``TSV``) so pending
        rows render ``0/T`` before the first progress record.

        *preserve_counts* keeps the probe's cached counters across a rebuild
        (tab switch / journal restore); *preserve_planned* reattaches the
        config-derived file groups after the rows are rebuilt.  A fresh Run
        clears both the live counters and the cache.
        """
        planned = (
            (set(self.planned_files), self.planned_raw_nc, dict(self.planned_groups))
            if preserve_planned
            else None
        )
        if preserve_counts:
            if self._counts:
                self._remember_counts()
        else:
            self._count_cache.pop(self.pcid, None)
        self.delete(*self.get_children())
        self._tag.clear()
        self._state.clear()
        self._items.clear()
        self._base.clear()
        self._bare.clear()
        self._info.clear()
        self._counts.clear()
        self._done.clear()
        self._disabled.clear()
        self._disabled_reason.clear()
        self.files.clear()
        self._file_sources.clear()
        self.planned_files.clear()
        self.planned_raw_nc = ()
        self.planned_groups.clear()
        self._text_left_cache.clear()
        if not preserve_counts:
            self._warned_files.clear()
        self.user_owned.clear()
        self._cur = self._live = None
        self._cur_num = 0
        self._sub_totals = dict(sub_totals or {})
        self._load_work = max(0, int(load_work or 0))
        self.dt_min_proc = dt_min_proc
        self._plan = list(plan) if plan else list(_DEFAULT_PLAN)
        self._current_subs = {
            name: tuple(write_subs)
            if name == Stage.WRITE and write_subs is not None
            else tuple(proc_subs)
            if name == Stage.PROC and proc_subs is not None
            else SUBPLAN.get(name, ())
            for name in self._plan
        }
        for num, name in enumerate(self._plan, start=1):
            self._ensure(num, name)
            for sub in self._current_subs.get(name, ()):
                self._ensure_sub(num, sub)
            self.item(f"s{num}", open=True)
        if preserve_counts:
            for iid, count in self._count_cache.get(self.pcid, {}).items():
                if iid in self._tag:
                    self._counts[iid] = count
        for iid in tuple(self._bare):  # every row incl. stage rows (Raw carries the chunk plan)
            self._render(iid)
        if planned is not None:
            self.planned_files, self.planned_raw_nc, self.planned_groups = planned
            self._attach_planned_files()
        self._notify_layout()

    def plan_matches(
        self,
        plan: Sequence[str] | None,
        write_subs: Sequence[str] | None = None,
        sub_totals: Mapping[str, int] | None = None,
        *,
        proc_subs: Sequence[str] | None = None,
        dt_min_proc: timedelta | None = None,
        load_work: int | None = None,
    ) -> bool:
        """True when plan, subplans, denominators, and raw-bin threshold match."""
        return plan is None or (
            list(plan) == self._plan
            and (write_subs is None or tuple(write_subs) == self._current_subs.get(Stage.WRITE, ()))
            and (proc_subs is None or tuple(proc_subs) == self._current_subs.get(Stage.PROC, ()))
            and (dt_min_proc is None or dt_min_proc == self.dt_min_proc)
            and (sub_totals is None or dict(sub_totals) == self._sub_totals)
            and (load_work is None or load_work == self._load_work)
        )

    def set_plan(
        self,
        plan: Sequence[str],
        write_subs: Sequence[str] | None = None,
        sub_totals: Mapping[str, int] | None = None,
        *,
        proc_subs: Sequence[str] | None = None,
        dt_min_proc: timedelta | None = None,
        load_work: int | None = None,
        preserve_counts: bool = False,
    ) -> None:
        """Adopt a new current plan (and subplans) when it differs."""
        if not self.plan_matches(
            plan,
            write_subs,
            sub_totals,
            proc_subs=proc_subs,
            dt_min_proc=dt_min_proc,
            load_work=load_work,
        ):
            self.reset(
                plan,
                write_subs,
                sub_totals,
                proc_subs=proc_subs,
                dt_min_proc=dt_min_proc,
                load_work=load_work,
                preserve_counts=preserve_counts,
            )

    def _remember_counts(self) -> None:
        """Cache the current probe's counters before another probe replaces them."""
        self._count_cache[self.pcid] = dict(self._counts)

    def set_pcid(self, pcid: str) -> None:
        """Point the widget at another probe without recreating it."""
        new_pcid = str(pcid)
        if new_pcid != self.pcid:
            self._remember_counts()
            self._counts.clear()
            self._done.clear()
        self.pcid = new_pcid
        self.heading("#0", text=str(pcid))
        set_widget_meta(
            self, status=fmt_status(_S.get("stage_tree.status", "Stage journal: {pcid}"), pcid=self.pcid)
        )

    def visible_rows(self) -> int:
        """Rows the tree wants to show (all planned nodes; no scrolling)."""
        return len(self._tag)

    def row_height(self) -> int:
        """One tree row in pixels, from the active ttk theme."""
        try:
            rh = ttk.Style(self).lookup("Stage.Treeview", "rowheight")
            if rh and str(rh).isdigit():
                return int(rh)
        except Exception:
            pass
        return _base_linespace(self) + 2

    def content_height(self) -> int:
        """Pixels needed for heading + every visible row + border (no scrolling)."""
        rows, rh = self.visible_rows(), self.row_height()
        first = self.get_children()
        header = first_box[1] if first and (first_box := self.bbox(first[0])) else rh + 8
        return header + rows * rh + 4

    def preferred_width(self) -> int:
        """Minimal width fitting header, row names, indent, and the arrow."""
        style = ttk.Style(self)
        font = tkfont.Font(font=style.lookup("Stage.Treeview", "font") or "TkDefaultFont")
        head_font = tkfont.Font(font=style.lookup("Stage.Treeview.Heading", "font") or "TkHeadingFont")
        heading = str(self.heading("#0")["text"])
        # Text starts ~21 px in for a top-level row and gains one indent step
        # (20 px) per nesting level; keep a small right-hand margin too.
        width = max(
            head_font.measure(heading) + 24,
            max(
                (
                    21 + (20 if ":" in iid else 0) + font.measure(str(self.item(iid, "text"))) + 8
                    for iid in self._tag
                ),
                default=80,
            ),
        )
        return max(80, width)

    def current_info(self) -> tuple[str, str, str]:
        """Current headline, live info, and state tag for external readers."""
        if not (iid := self._live or self._cur):
            return "", "", ""
        head = self._base.get(self._cur, "") if self._cur else self._base.get(iid, "")
        if self._live and self._cur:
            head = f"{head}{HIER}{self._base.get(self._live, '')}"
        return head, self._info.get(iid, ""), self._tag.get(iid, self._state.get(iid, ""))

    def _stage_num(self, name: str) -> int:
        """Resolve a stage name to its plan position (index-free log prefix)."""
        logical = name.lower()
        return self._plan.index(logical) + 1 if logical in self._plan else stage_number(logical)

    def _ensure(self, num: int, name: str) -> str:
        iid = f"s{num}"
        if iid not in self._tag:
            label = display_name(name, dt_min=self.dt_min_proc)
            self.insert("", "end", iid=iid, text=label, tags=("pending",))
            self._tag[iid] = self._state[iid] = "pending"
            self._base[iid] = label
            self._bare[iid] = name
        return iid

    def _ensure_sub(self, num: int, name: str) -> str:
        iid = f"s{num}:{name}"
        if iid not in self._tag:
            label = display_name(name, dt_min=self.dt_min_proc)
            self.insert(f"s{num}", "end", iid=iid, text=label, tags=("pending",))
            self._tag[iid] = self._state[iid] = "pending"
            self._base[iid] = label
            self._bare[iid] = name
            self._items.add(iid)
        return iid

    def _mark_disabled(self, iid: str, reason: str) -> None:
        """Paint a historical-only row gray; it stays selectable."""
        self._disabled.add(iid)
        self._disabled_reason[iid] = reason
        if self._tag.get(iid) not in ("warning", "error", "critical"):
            self._tag[iid] = "disabled"
            self.item(iid, tags=("disabled",))

    # ── file icons on a row ───────────────────────────────────────
    TEXT_FILE_ICON: str = "\U0001f4c4"  # existing planned text output
    BINARY_FILE_ICON: str = "\U0001f9ca"  # existing planned NetCDF / binary output
    JOURNAL_FILE_ICON: str = "\u25c7"  # planned but missing and absent from the journal
    BOTH_FILE_ICON: str = "\U0001f4a0"  # planned, missing, and named by the journal
    EXISTING_FILE_ICON: str = "\u25aa"  # existing but not planned (historical leftover)
    VSZ_FILE_ICON: str = "\U0001f4c8"  # existing planned Veusz stub
    TEXT_ICON: str = TEXT_FILE_ICON
    BINARY_ICON: str = BINARY_FILE_ICON
    _TEXT_EXTS: Final = frozenset({".txt", ".tsv", ".csv", ".yaml", ".yml", ".json", ".log", ".md"})
    _DATA_EXTS: Final = frozenset({".nc", ".h5", ".tsv", ".csv", ".txt", ".vsz"})
    _LOGGED_FILE_RE: Final = re.compile(
        r"(?P<path>[A-Za-z]:[\\/][^\"'<>|\r\n]+|[\w@.,()\-+]+\.(?:nc|h5|tsv|csv|txt))",
        re.IGNORECASE,
    )

    @classmethod
    def _file_icon(cls, path) -> str:
        """Type glyph for an existing planned file."""
        ext = Path(str(path)).suffix.lower()
        if ext == ".vsz":
            return cls.VSZ_FILE_ICON
        return cls.TEXT_FILE_ICON if ext in cls._TEXT_EXTS else cls.BINARY_FILE_ICON

    def _icon_for(self, path, sources) -> str:
        """Icon from the planned/in-journal/exists matrix; ``""`` hides the path."""
        source_set = {sources} if isinstance(sources, str) else set(sources)
        planned = self._is_planned(path)
        exists = self._path_exists(path)
        journal = "journal" in source_set
        if planned and not exists:
            return self.BOTH_FILE_ICON if journal else self.JOURNAL_FILE_ICON
        if planned and exists:
            return self._file_icon(path)
        if exists:
            return self.EXISTING_FILE_ICON
        return ""

    def file_sources(self, path) -> set[str]:
        """Provenance set recorded for *path* (empty-ish default for unknown paths)."""
        for iid, paths in self.files.items():
            for idx, stored in enumerate(paths):
                if stored == str(path):
                    sources = self._file_sources.get(iid, [])
                    value = sources[idx] if idx < len(sources) else {"config"}
                    return {value} if isinstance(value, str) else set(value)
        return {"config"}

    @classmethod
    def _file_kind_key(cls, path) -> str:
        """i18n key for the file kind (first status suffix)."""
        ext = Path(str(path)).suffix.lower()
        if ext == ".vsz":
            return "stage_tree.file_status.kind_vsz"
        return (
            "stage_tree.file_status.kind_text"
            if ext in cls._TEXT_EXTS
            else "stage_tree.file_status.kind_binary"
        )

    def file_status_suffix(self, path) -> str:
        """Comma-separated localized description suffix for *path*."""
        sources = self.file_sources(path)
        if not self._icon_for(path, sources):
            return ""
        planned = self._is_planned(path)
        exists = self._path_exists(path)
        keys = [
            self._file_kind_key(path),
            "stage_tree.file_status.exists" if exists else "stage_tree.file_status.missing",
            "stage_tree.file_status.planned" if planned else "stage_tree.file_status.unplanned",
        ]
        if planned and not exists and "journal" in sources:
            keys.append("stage_tree.file_status.journal")
        return "— " + ", ".join(text for key in keys if (text := _S.get(key)))

    def file_status_text(self, path) -> str:
        """Path plus its icon description suffix, for status-bar display."""
        suffix = self.file_status_suffix(path)
        return f"{path} {suffix}".strip() if suffix else str(path)

    @staticmethod
    def _clean_log_path(token: str) -> str:
        """Cut log decorations (``//group``, ``(…``, arrows) from a path token."""
        for sep in (" (", "//", ", ", "; ", " - ", " \u2192 ", ": "):
            token = token.split(sep, 1)[0]
        return token.strip(" .,;:()[]")

    def _path_exists(self, path) -> bool:
        """True for an existing file holding this probe's data.

        Binary NC/HDF5 files must also contain the probe's ``/{tbl}`` group: a
        shared raw or processed DB can exist for other probes while this one
        was never written, and must not paint the existing-file glyph.  Archive
        members keep the file-only check (no group access inside an archive).
        """
        try:
            p = Path(str(path))
            if not p.exists():
                from data_layout.archive_paths import is_archive_composite, split_archive_path

                split = split_archive_path(p) if is_archive_composite(p) else None
                if split and split[0].is_file():
                    return True
                # Missing ``@`` whose raw sibling exists (or vice versa) is a
                # planned file that the first full read will create — not missing.
                from tcm.config_yaml import input_path_exists

                return input_path_exists(str(p))
            return p.suffix.lower() not in _constants.EXT_BINARY or self._table_in_file(p)
        except Exception:
            return False

    def _group_prefixes(self) -> tuple[str, ...]:
        """Root group prefixes the probe's data may use across NC file roles.

        Raw archives name the table ``incl76``; per-probe processed DBs use
        ``i76`` / ``i76bin600s``; combined DBs use the probe type ``i`` /
        ``i_bin600s``.
        """
        try:
            from tcm import format as tcm_format

            raw = tcm_format.pcid_to_raw_name(self.pcid)
        except Exception:
            raw = ""
        return tuple(dict.fromkeys(p for p in (raw, self.pcid, self.pcid[:1]) if p))

    def _table_in_file(self, path: Path) -> bool:
        """Whether *path* contains a root group holding the current probe's data."""
        if _constants._h5py is None:
            return True  # no HDF5 backend: file existence is all we can know
        if not (prefixes := self._group_prefixes()):
            return True  # cannot derive the probe name: keep file-existence semantics
        from tcm._xr.storage import nc_groups

        names = nc_groups(path)
        if names is None:
            return True  # locked/unreadable file: don't hide a real path
        return any(
            name == prefix or name.startswith((f"{prefix}bin", f"{prefix}_bin"))
            for name in names
            for prefix in prefixes
        )

    @staticmethod
    def _norm_path(path) -> str:
        """Stable lookup key for planned/logged paths across relative spellings."""
        try:
            return os.path.normcase(str(Path(str(path)).resolve()))
        except Exception:
            return os.path.normcase(str(path))

    def set_planned_files(
        self,
        paths,
        *,
        refresh: bool = False,
        raw_nc=(),
        groups: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        """Replace the current probe's config-derived output paths.

        *raw_nc* is the raw archive (``*.raw.nc``): Phase 4 writes it while
        ``Coefficients›Save`` is the active sublevel, so it is attached there
        instead of ``Write›NC``.  *groups* maps ``input``/``nc``/``tsv``/``vsz``
        to the paths of their stage rows, so existing files show without a
        journal.  *refresh* repaints every row when a kept tree receives an
        edited config whose stage plan did not change but whose file names did.
        """
        self._detach_config_files()
        self.planned_files = {self._norm_path(path) for path in paths or () if path}
        self.planned_raw_nc = tuple(dict.fromkeys(str(path) for path in raw_nc or () if path))
        self.planned_groups = {
            str(role): tuple(dict.fromkeys(str(path) for path in files or () if path))
            for role, files in (groups or {}).items()
        }
        self._attach_planned_files()
        if refresh:
            for iid in self._tag:
                self._render(iid)

    def _detach_config_files(self) -> None:
        """Drop config-only attachments before a new planned set replaces them."""
        for iid in tuple(self.files):
            paths = self.files.get(iid, [])
            sources = self._file_sources.get(iid, [])
            keep = [
                (path, source)
                for idx, path in enumerate(paths)
                if (source := sources[idx] if idx < len(sources) else {"config"}) - {"config", "planned"}
            ]
            if len(keep) == len(paths):
                continue
            if keep:
                self.files[iid] = [path for path, _ in keep]
                self._file_sources[iid] = [source for _, source in keep]
            else:
                self.files.pop(iid, None)
                self._file_sources.pop(iid, None)
            if iid in self._tag:
                self._render(iid)

    def _attach_planned_files(self) -> None:
        """Attach every planned path to its stage row, journal or not.

        Raw archives belong to ``Coefficients›Save`` (its save lines are DEBUG
        and may omit the path); input drives ``Load›Read``; NC/TSV/VSZ drive
        their Write rows.  Merging keeps journal-only files already on a row.
        """
        rows = {
            "input": self.iid_for(Stage.RAW),
            "nc": self.iid_for(Stage.WRITE, "nc"),
            "tsv": self.iid_for(Stage.WRITE, "tsv"),
            "vsz": self.iid_for(Stage.WRITE),
        }
        for role, iid in rows.items():
            if iid and (files := self.planned_groups.get(role)):
                self.set_files(iid, files, source="config", merge=True)
        if (iid := self.iid_for(Stage.RAW, "save")) and self.planned_raw_nc:
            self.set_files(iid, list(self.planned_raw_nc), source="config", merge=True)

    def add_planned_file(self, path) -> None:
        """Mark one live-produced path as planned for the current probe."""
        self.planned_files.add(self._norm_path(path))

    def _is_planned(self, path) -> bool:
        return self._norm_path(path) in self.planned_files

    def set_files(
        self,
        iid: str,
        paths,
        *,
        check_exists: bool = False,
        source: str | Sequence[str | set[str] | None] | set[str] = "config",
        merge: bool = False,
    ) -> None:
        """Attach *paths* to *iid* as icons; missing planned files warn.

        *source* records provenance: ``"config"``/``"planned"`` also adds the
        paths to :attr:`planned_files`, while ``"journal"`` keeps them
        historical.  A string or set applies to every path; a same-length
        sequence is per-path (``None`` keeps existing provenance).  *merge*
        unions by normalized path instead of replacing the row, so a journal
        replay never duplicates or drops config-planned files.
        """
        items = (
            []
            if paths is None
            else [str(paths)]
            if isinstance(paths, (str, os.PathLike, Path))
            else [str(p) for p in paths]
        )
        iid = str(iid)
        if items:
            incoming = items
            new_sources = _source_sets(source, len(incoming))
            if merge:
                items = list(self.files.get(iid, []))
                merged = [set(value) for value in self._file_sources.get(iid, [])]
                by_key = {self._norm_path(path): idx for idx, path in enumerate(items)}
                for path, new_source in zip(incoming, new_sources, strict=False):
                    if (idx := by_key.get(self._norm_path(path))) is not None:
                        merged[idx] |= new_source or set()
                    else:
                        by_key[self._norm_path(path)] = len(items)
                        items.append(path)
                        merged.append(new_source or set())
            else:
                old_sources = {
                    path: set(value)
                    for path, value in zip(
                        self.files.get(iid, []), self._file_sources.get(iid, []), strict=False
                    )
                }
                merged = [
                    old_sources.get(path, set()) | (new_source or set())
                    for path, new_source in zip(items, new_sources, strict=False)
                ]
            self.files[iid] = items
            self._file_sources[iid] = [value or {"config"} for value in merged]
            self.planned_files.update(
                self._norm_path(path)
                for path, value in zip(items, self._file_sources[iid], strict=False)
                if {"config", "planned"} & value
            )
        else:
            self.files.pop(iid, None)
            self._file_sources.pop(iid, None)
        if check_exists and (
            missing := [
                p
                for p in items
                if self._is_planned(p) and not self._path_exists(p) and (iid, p) not in self._warned_files
            ]
        ):
            self._warned_files.update((iid, p) for p in missing)
            self._escalate_iid(iid, "warning")
            _lf.warning("Stage {}: {} expected file(s) missing: {}", iid, len(missing), ", ".join(missing))
        if iid in self._tag:
            self._render(iid)
        if self.on_files_changed is not None:
            with suppress(Exception):
                self.on_files_changed(iid, list(self.files.get(iid, [])))

    def set_expected_files(self, iid: str, paths, *, source: str = "config", merge: bool = False) -> None:
        """Attach expected files and flag the row when any is missing."""
        self.set_files(iid, paths, check_exists=True, source=source, merge=merge)

    def add_file(self, iid: str, path, *, source: str = "config") -> None:
        self.set_files(iid, [str(path)], source=source, merge=True)

    def files_at(self, iid: str | None = None):
        """Paths attached to *iid*; all rows when *iid* is omitted."""
        return (
            {k: list(v) for k, v in self.files.items()} if iid is None else list(self.files.get(str(iid), []))
        )

    file_paths = files_at

    def clear_files(self, iid: str | None = None) -> None:
        targets = list(self._tag) if iid is None else [str(iid)]
        if iid is None:
            self.files.clear()
            self._file_sources.clear()
        else:
            self.files.pop(str(iid), None)
            self._file_sources.pop(str(iid), None)
        for target in targets:
            if target in self._tag:
                self._render(target)

    def _text_left(self, iid: str) -> int | None:
        """Widget x where *iid*'s label text starts (after disclosure/indent)."""
        if iid in self._text_left_cache:
            return self._text_left_cache[iid]
        with suppress(Exception):
            x0, y0, width, height = self.bbox(iid)
            y = y0 + height // 2
            for x in range(x0, x0 + width):
                if self.identify_element(x, y) == "text":
                    self._text_left_cache[iid] = x
                    return x
        return None

    def _visible_files(self, iid: str) -> list[tuple[str, str]]:
        """``(path, icon)`` pairs that survive the planned/in-journal/exists matrix."""
        files = self.files.get(str(iid), [])
        sources = self._file_sources.get(str(iid), [])
        visible = []
        for idx, path in enumerate(files):
            source = sources[idx] if idx < len(sources) else {"config"}
            if icon := self._icon_for(path, source):
                visible.append((path, icon))
        return visible

    def _file_index_at(self, iid: str, x: int):
        """Index into visible icons under *x* on *iid*, or ``None``."""
        iid = str(iid)
        if not (visible := self._visible_files(iid)) or (left := self._text_left(iid)) is None:
            return None
        rx = int(x) - left
        icons = [icon for _, icon in visible]
        icon_str = "".join(icons)
        text = str(self.item(iid, "text"))
        prefix = text[: -len(icon_str)].rstrip() if text.endswith(icon_str) else text
        font = tkfont.Font(font=ttk.Style(self).lookup("Stage.Treeview", "font") or "TkDefaultFont")
        cx = font.measure(prefix + " ") if prefix else 0
        for idx, icon in enumerate(icons):
            icon_width = font.measure(icon)
            if cx <= rx < cx + icon_width:
                return idx
            cx += icon_width
        return None

    def file_at(self, iid: str, x: int):
        """Path of the icon under widget-column *x* on *iid*, or ``None``."""
        idx = self._file_index_at(iid, x)
        visible = self._visible_files(iid)
        return visible[idx][0] if idx is not None and idx < len(visible) else None

    def file_at_xy(self, x: int, y: int):
        return self.file_at_point(x, y)

    def file_at_point(self, x: int, y: int):
        with suppress(Exception):
            iid = self.identify("item", x, y)
            return self.file_at(iid, x) if iid else None
        return None

    def open_file(self, path) -> None:
        """Open *path* with its OS-associated application."""
        if self.on_file_open is not None:
            with suppress(Exception):
                self.on_file_open(path)
                return
        with suppress(Exception):
            from ..browser.browser import open_os_target

            open_os_target(str(path))

    @staticmethod
    def _is_raw_root(root) -> bool:
        """True only for the ``_raw`` anchor itself, not its descendants."""
        return Path(str(root)).name.lower() == _constants.RAW_DIR_NAME.lower()

    @classmethod
    def _roots_for_stage(cls, roots: Sequence[str], stage: str | None) -> tuple[str, ...]:
        """Legacy flat-root preference for callers without categorized roots."""
        if stage == Stage.RAW:
            preferred = [root for root in roots if cls._is_raw_root(root)]
        elif stage == Stage.WRITE:
            preferred = [root for root in roots if not cls._is_raw_root(root)]
        else:
            preferred = []
        return tuple(preferred or roots)

    @classmethod
    def _resolve_log_path(cls, token: str, roots: FileRoots | Sequence[str], stage: str | None = None) -> str:
        """Resolve a logged file name against the roots that match its row.

        Categorized roots follow the documented ``PathLayout`` contract: Load
        names use the raw anchor, Write TSV names use ``text_path``, and Write
        NC names use the proc/DB directories.  A flat root list keeps the older
        stage preference for compatibility.
        """
        path = Path(token)
        if path.is_absolute():
            candidates = (path,)
        else:
            roots_used = (
                roots.for_path(stage, path.suffix)
                if isinstance(roots, FileRoots)
                else cls._roots_for_stage(roots, stage)
            )
            candidates = tuple(Path(root) / token for root in roots_used)
        fallback = candidates[0] if candidates else path
        return str(next((candidate for candidate in candidates if candidate.exists()), fallback).absolute())

    def set_files_from_log(
        self, reader, pcid: str, roots: FileRoots | Sequence[str] = ()
    ) -> dict[str, list[str]]:
        """Attach icons for files named in *pcid*'s journal segments.

        Only logged file names are considered (the journal is the source of
        truth after a scan).  A missing logged file paints its row warning and
        is reported once.  *roots* resolves relative names; categorized
        :class:`FileRoots` keep Load, Coefficients, and Write paths in their
        documented directories.
        """
        probe = getattr(reader, "probes", {}).get(str(pcid))
        if probe is None:
            return {}
        if not isinstance(roots, FileRoots):
            roots = FileRoots(fallback=tuple(str(root) for root in roots if root))

        def num_of(stage) -> int | None:
            return next((n for n, seg in probe.stages.items() if seg.name.lower() == str(stage)), None)

        def tokens(lines) -> list[str]:
            return [
                token
                for line in lines
                for m in self._LOGGED_FILE_RE.finditer(line)
                if (token := self._clean_log_path(m["path"]))
                and Path(token).suffix.lower() in self._DATA_EXTS
            ]

        def lines(num: int, subs: Sequence[str] = (), *, stage: bool = True) -> list[str]:
            try:
                actual = [s.name for s in probe.subs.get(num, []) if s.name.lower() in subs]
                return [
                    *(reader.segment(str(pcid), num) if stage else ()),
                    *(line for sub in actual for line in reader.segment(str(pcid), num, sub)),
                ]
            except OSError:
                return []

        found: dict[str, list[str]] = {}
        if (raw_stage := num_of(Stage.RAW)) is not None:
            found["read"] = list(
                dict.fromkeys(
                    self._resolve_log_path(token, roots, Stage.RAW) for token in tokens(lines(raw_stage))
                )
            )
            # Raw›Save writes the raw archive (and saves coefs back into the source NC).
            found["raw_nc"] = list(
                dict.fromkeys(
                    self._resolve_log_path(token, roots, Stage.RAW)
                    for token in tokens(lines(raw_stage, ("save",), stage=False))
                    if Path(token).suffix.lower() in _constants.EXT_BINARY
                )
            )
        if (write := num_of(Stage.WRITE)) is not None:
            for token in tokens(lines(write, ("nc", "tsv"))):
                path = self._resolve_log_path(token, roots, Stage.WRITE)
                suffix = Path(path).suffix.lower()
                if suffix == ".vsz":
                    found.setdefault("vsz", []).append(path)
                else:
                    key = Stage.NC if suffix in {".nc", ".h5"} else Stage.TSV
                    found.setdefault(key, []).append(path)
            found = {key: list(dict.fromkeys(paths)) for key, paths in found.items()}
            if (vsz_paths := found.pop("vsz", None)) and (iid := self.iid_for(Stage.WRITE)):
                self.set_expected_files(iid, vsz_paths, source="journal", merge=True)
        for want, paths in found.items():
            stage, sub = {
                "read": (Stage.RAW, None),
                "raw_nc": (Stage.RAW, "save"),
            }.get(want, (Stage.WRITE, want))
            if paths and (iid := self.iid_for(stage, sub)):
                self.set_expected_files(iid, paths, source="journal", merge=True)
        return found

    # ── external row accessors ─────────────────────────────────────
    def name_at(self, num: int) -> str:
        """Canonical stage name for plan position *num* (empty when absent)."""
        return str(self._bare.get(f"s{num}", ""))

    def iid_for(self, name: str, sub: str | None = None) -> str | None:
        """Row iid for canonical *name* (top-level) or *name*/*sub* (child)."""
        want, want_sub = str(name).lower(), str(sub).lower() if sub is not None else None
        for iid, bare in self._bare.items():
            parent, _, child = iid.partition(":")
            if want_sub is None:
                if not child and bare.lower() == want:
                    return iid
            elif child and bare.lower() == want_sub and self._bare.get(parent, "").lower() == want:
                return iid
        return None

    row_for = iid_for

    def is_disabled(self, item: str) -> bool:
        """True iff *item* exists only in the restored history, not the current plan."""
        return item in self._disabled

    def disabled_reason(self, item: str) -> str:
        """Reason key for a disabled *item* (``nc``/``tsv``/``combine``/``write``/``stage``)."""
        return self._disabled_reason.get(item, "")

    # ── state transitions ─────────────────────────────────────────
    def enter_stage(self, num: int, name: str = "", status: str = "") -> None:
        """[## …] boundary: previous stage → done (children ✔), this one opens."""
        iid = self._ensure(num, name or str(num))
        if iid == self._cur:
            return
        if self._cur:
            if self._cur in self._done:
                self._complete_counts(self._cur)
                self._close_children(self._cur, "done")
                self._set_state(self._cur, "done")
            else:
                # A stage boundary without a prior done marker = unclosed work.
                self._info[self._cur] = _S.get("stage_tree.unclosed", "unclosed")
                self._set_state(self._cur, "error")
                if self._live:
                    self._set_state(self._live, "error")
        self._close_live()
        self._cur, self._cur_num = iid, num
        self._info[iid] = (status or "").strip()
        self._set_state(iid, "running")
        with self._guarded():
            self.item(iid, open=True)
        self._select_live(iid)
        self.see(iid)
        self._notify_layout()

    def _close_children(self, iid: str, state: str) -> None:
        for child in self.get_children(iid):
            self._set_state(child, state)

    def _complete_counts(self, stage_iid: str) -> None:
        """Set every planned counted child of an explicitly completed stage to its total.

        A ``done`` marker is authoritative even when the 300 ms poll missed
        every pass or when a cached probe was captured before its own marker.
        Rows already owned by a warning/error or a historical-only row are left
        untouched.
        """
        for child in self.get_children(stage_iid):
            if child in self._disabled or self._tag.get(child) in ("warning", "error", "critical"):
                continue
            total = self._sub_totals.get(self._bare.get(child, ""), 0)
            if total <= 0:
                continue
            if self._counts.get(child) != (total, total):
                self._counts[child] = (total, total)
                self._render(child)

    def _raw_stage_iid(self) -> str | None:
        """The Load stage's initial ``Read`` child that owns CSV chunk counts."""
        return self.iid_for(Stage.RAW)

    def _planned_total(self, iid: str) -> int:
        """Planned denominator for *iid* (sub-total, or Scan's Load chunk plan)."""
        total = self._sub_totals.get(self._bare.get(iid, ""), 0)
        return total or (self._load_work if iid == self._raw_stage_iid() else 0)

    def count_hint(self, iid: str) -> tuple[str, int, int]:
        """``(bare_name, current, planned_total)`` for hover help on a row."""
        bare = self._bare.get(iid, "")
        current = self._counts.get(iid, (0, 0))[0]
        total = max(current, self._planned_total(iid))
        return bare, current, total

    def _count_text(self, iid: str) -> str:
        """Render a row's counter: ``n/total`` while running, ``n`` when done.

        ``1``-based by construction (the pipeline publishes pass numbers).  A
        pending but planned row shows ``0/total`` immediately; a finished
        complete pass drops the denominator.  A denominator below the current
        index is clamped so the row can never read ``5/4``.
        """
        n, total = self._counts.get(iid, (0, 0))
        total = max(total, n) or self._planned_total(iid)
        if n <= 0:
            if total > 0 and (self._state.get(iid) != "done" or iid == self._raw_stage_iid()):
                # Journal replay may know the Raw stage is done while carrying
                # no chunk count; keep the Scan-seeded Raw 0/N visible.
                return f"0/{total}"
            return ""
        if total <= 0:
            return f"{n}"
        if self._state.get(iid) == "done" and n >= total:
            return f"{n}"
        return f"{n}/{total}"

    def _render(self, iid: str) -> None:
        """Repaint a row from its base label plus the retained progress count."""
        base = self._base.get(iid, "")
        count = self._count_text(iid)
        text = f"{base} {count}" if base and count else base
        if icons := "".join(icon for _, icon in self._visible_files(iid)):
            text = f"{text} {icons}".strip() if text else icons
        if str(self.item(iid, "text")) != text:
            self.item(iid, text=text)
            self._notify_layout()

    def _row_for(self, desc: str) -> str | None:
        """Current-stage sublevel row named by *desc* (case-insensitive)."""
        key = str(desc).strip().lower()
        if not key or not self._cur_num:
            return None
        prefix = f"s{self._cur_num}:"
        return next(
            (iid for iid, bare in self._bare.items() if iid.startswith(prefix) and bare.lower() == key),
            None,
        )

    def _set_state(self, iid: str, state: str) -> None:
        self._state[iid] = state
        if state in ("done", "pending", "interrupted"):
            self._info.pop(iid, None)
            self._render(iid)
        if iid in self._disabled and self._tag.get(iid) == "disabled":
            return  # historical-only rows keep their gray until WARNING+ escalates
        current = self._tag[iid]
        # Normal lifecycle may complete a running row; warning/error stay sticky.
        promotes = (state == "done" and current in ("pending", "running")) or (
            state == "running" and current == "pending"
        )
        if promotes or _PRIOR[state] > _PRIOR[current]:
            self._tag[iid] = state
            self.item(iid, tags=(state,))

    def escalate(self, num: int, lvl: str) -> None:
        self._escalate_iid(f"s{num}", lvl)

    def _escalate_iid(self, iid: str, lvl: str) -> None:
        """WARNING+ paints the node; sticks (level tags never fade)."""
        if iid in self._tag and _PRIOR[lvl] > _PRIOR[self._tag[iid]]:
            self._tag[iid] = lvl
            self.item(iid, tags=(lvl,))

    def enter_sublevel(self, name: str, status: str = "") -> None:
        """[### …]: mark the planned substage running; repeats update in place."""
        if not self._cur:
            return
        self._close_live()
        iid = self._ensure_sub(self._cur_num, name)
        # Keep the last known count: the next progress poll updates it, and a
        # repeated boundary must not erase the index captured for tab switches.
        self._live = iid
        self._info[iid] = (status or "").strip()
        self._set_state(iid, "running")
        self._select_live(iid)
        self.see(iid)
        self._notify_layout()

    def finish_stage(
        self,
        name: str,
        sub: str | None = None,
        count: int | None = None,
        total: int | None = None,
    ) -> None:
        """Close a stage/substage on an explicit ``[# … done]`` marker.

        A ``done/total`` counter closes the row only when it reaches the
        denominator; a bare marker closes immediately.  Progress is untouched.
        """
        num = self._stage_num(name)
        if not num:
            return
        iid = f"s{num}:{sub}" if sub else f"s{num}"
        if iid not in self._tag:
            return
        count_iid = (
            self._raw_stage_iid() or iid if not sub and self._bare.get(iid, "").lower() == Stage.RAW else iid
        )
        if total is not None:
            n = count or 0
            self._counts[count_iid] = (n, total)
            self._render(count_iid)
            if n < total:
                if count_iid == self._live:
                    self._info[count_iid] = self._count_text(count_iid)
                self._notify_layout()
                return
        self._done.add(iid)
        if sub:
            if self._live == iid:
                self._close_live()
            self._set_state(iid, "done")
        else:
            self._complete_counts(iid)
            self._close_live()
            self._close_children(iid, "done")
            self._set_state(iid, "done")
            if self._cur == iid:
                self._cur, self._cur_num = None, 0
        self._notify_layout()

    def _close_live(self) -> None:
        if self._live:
            if self._state.get(self._live) == "running":
                self._set_state(self._live, "done")
            self._info.pop(self._live, None)
        self._live = None

    def finish(self) -> None:
        """Run ended: close explicit done rows, flag open ones, snap counters."""
        if self._cur:
            if self._cur in self._done:
                self._complete_counts(self._cur)
                self._close_children(self._cur, "done")
                self._set_state(self._cur, "done")
            else:
                # No [# … done] marker: the stage never closed.  Keep it red
                # instead of silently painting an interrupted pass green.
                self._info[self._cur] = _S.get("stage_tree.unclosed", "unclosed")
                self._set_state(self._cur, "error")
                if self._live:
                    self._set_state(self._live, "error")
        self._close_live()
        self._cur, self._cur_num = None, 0
        self._notify_layout()

    def set_live_progress(self, desc: str, n: int, total: int) -> None:
        """progress_chunk poll → ``N/T`` suffix on the row that owns the count.

        The owner may be an outer pass while a nested sublevel is live
        (``Binning raw 3/5`` counts raw bins while ``Velocity``/``Pressure`` run); the suffix
        is retained when the row later completes.  Empty *desc* falls back to
        the live row.
        """
        key = str(desc).strip().lower()
        current_iid = f"s{self._cur_num}" if self._cur_num else None
        current_bare = self._bare.get(current_iid or "", "").lower()
        if key == "raw" or (not key and current_bare == Stage.RAW):
            # ``set_work`` names the owning stage (``raw``), but the CSV chunk
            # sequence belongs to the stage row itself.  Keeping it
            # there also avoids a duplicate counter on the Raw row.
            iid = self._raw_stage_iid() or current_iid
        else:
            iid = (
                self._live
                if self._live and (not key or key == self._bare.get(self._live, "").lower())
                else self._row_for(desc)
            )
        if iid is None:
            return
        if total > 0 or n > 0:
            self._counts[iid] = (n, total)
        else:
            self._counts.pop(iid, None)
        if iid == self._live:
            if count := self._count_text(iid):
                self._info[iid] = count
            else:
                self._info.pop(iid, None)
        self._render(iid)

    # ── feed: live records / restore ───────────────────────────────
    def observe(self, rec: logging.LogRecord) -> None:
        pf = parse_prefix(getattr(rec, "stage_prefix", ""))
        if not pf:
            return
        if pf.get("terminal"):
            self.finish()  # run-level [# Done]: close the last live stage
            return
        if "name" in pf and pf.get("pcid", self.pcid) == self.pcid:
            self._observe_files(rec, pf)
        if "done" in pf:
            name = pf.get("name", "")
            num = self._stage_num(name)
            if not num:
                return
            if (pcid := pf.get("pcid")) and pcid != self.pcid:
                return
            if "pcid" not in pf and num != self._cur_num:
                return  # run-level done applies only to the currently running stage
            total_s = pf.get("done_total", "")
            count = int(pf["done"]) if total_s and pf["done"].isdigit() else None
            self.finish_stage(name, pf.get("sub"), count, int(total_s) if total_s else None)
            return
        if pf.get("pcid") != self.pcid:
            return
        match getattr(rec, "stage_fresh", 0):
            case 2:
                if name := pf.get("name"):
                    self.enter_stage(self._stage_num(name), name, getattr(rec, "boundary_msg", ""))
            case 3:
                if "sub" in pf:
                    # A sublevel boundary can be the first mark of a stage
                    # (set_stage without details → set_sublevel): open the
                    # parent stage first so NC/TSV never attach to Proc.
                    if name := pf.get("name"):
                        self.enter_stage(self._stage_num(name), name)
                    self.enter_sublevel(pf["sub"], getattr(rec, "boundary_msg", ""))
        if (chunk := getattr(rec, "stage_chunk", None)) and (sub := pf.get("sub")):
            # Boundary records carry the pass counter; apply it before the next
            # fast sublevel overwrites the polled progress_chunk value.
            self.set_live_progress(sub, *chunk)
        if rec.levelno >= logging.WARNING and "name" in pf:
            num = self._stage_num(pf["name"])
            lvl = rec.levelname.lower()
            self.escalate(num, lvl)
            if "sub" in pf:
                self._escalate_iid(f"s{num}:{pf['sub']}", lvl)

    def _observe_files(self, rec: logging.LogRecord, pf: Mapping[str, str]) -> None:
        """Attach icons from a live record whose stage already names the files."""
        message = rec.getMessage() if hasattr(rec, "getMessage") else str(getattr(rec, "msg", ""))
        if not any(
            word in message for word in ("Loading", "Loaded", "Saved", "Stored", "Appended", "Persisted")
        ):
            return
        stage = str(pf.get("name", "")).lower()
        tokens = [
            token
            for m in self._LOGGED_FILE_RE.finditer(message)
            if (token := self._clean_log_path(m["path"])) and Path(token).suffix.lower() in self._DATA_EXTS
        ]
        paths = [self._resolve_log_path(token, self.file_roots, stage) for token in tokens]
        if not paths:
            return
        if stage == Stage.RAW:
            row = self.iid_for(Stage.RAW)
            if row:
                self.set_expected_files(row, list(dict.fromkeys(paths)), source="config")
        elif stage == Stage.WRITE:
            vsz_paths = [p for p in paths if Path(p).suffix.lower() == ".vsz"]
            other_paths = [p for p in paths if Path(p).suffix.lower() != ".vsz"]
            if sub := pf.get("sub"):
                if other_paths and (row := self.iid_for(Stage.WRITE, sub)):
                    self.set_expected_files(row, list(dict.fromkeys(other_paths)), source="config")
                if vsz_paths and (row := self.iid_for(Stage.WRITE)):
                    self.set_expected_files(row, list(dict.fromkeys(vsz_paths)), source="config")
                return
            grouped: dict[str, list[str]] = {}
            for path in other_paths:
                key = Stage.NC if Path(path).suffix.lower() in {".nc", ".h5"} else Stage.TSV
                grouped.setdefault(key, []).append(path)
            for key, group in grouped.items():
                if row := self.iid_for(Stage.WRITE, key):
                    self.set_expected_files(row, list(dict.fromkeys(group)), source="config")
            if vsz_paths and (row := self.iid_for(Stage.WRITE)):
                self.set_expected_files(row, list(dict.fromkeys(vsz_paths)), source="config")

    def apply_snap(
        self,
        ps: ProbeState,
        ended: bool,
        plan: Sequence[str] | None = None,
        write_subs: Sequence[str] | None = None,
        sub_totals: Mapping[str, int] | None = None,
        active: bool = False,
        *,
        proc_subs: Sequence[str] | None = None,
        dt_min_proc: timedelta | None = None,
        load_work: int | None = None,
        preserve_counts: bool = True,
        run_combine_done: bool = False,
    ) -> None:
        """Restore from Reader: done stages green, unclosed/error rows red.

        The rendered hierarchy is the union of the *current* plan (fresh,
        pending) and every stage/sublevel found in the journal.  History-only
        rows are gray ``disabled`` — they remain clickable — while rows still
        present in the current plan keep their restored state color.
        *preserve_counts* keeps counters collected during the live Run.
        *run_combine_done* propagates the run-level ``Combine done`` marker,
        journaled under one probe, to every probe's planned Combine row.
        """
        restore_plan = list(plan) if plan else [seg.name for _, seg in sorted(ps.stages.items())]
        planned_files = set(self.planned_files)
        planned_raw_nc = self.planned_raw_nc
        planned_groups = dict(self.planned_groups)
        self.reset(
            restore_plan or None,
            write_subs,
            sub_totals,
            proc_subs=proc_subs,
            dt_min_proc=dt_min_proc,
            load_work=load_work,
            preserve_counts=preserve_counts,
        )
        self.planned_files = planned_files
        self.planned_raw_nc = planned_raw_nc
        self.planned_groups = planned_groups
        self._attach_planned_files()
        current_by_num = dict(enumerate(self._plan, start=1))
        historical = {num: seg.name for num, seg in ps.stages.items()}
        for num in sorted(set(current_by_num) | set(historical)):
            planned = num in current_by_num
            name = current_by_num[num] if planned else historical[num]
            iid = self._ensure(num, name)
            if not planned:
                self._mark_disabled(iid, self._stage_reason(name))
            current_subs = self._current_subs.get(name, ()) if planned else ()
            hist_subs = [sseg.name for sseg in ps.subs.get(num, [])]
            for sub in dict.fromkeys((*current_subs, *hist_subs)):
                sid = self._ensure_sub(num, sub)
                if sub not in current_subs:
                    self._mark_disabled(sid, self._sub_reason(name, sub))
        for num, seg in ps.stages.items():
            iid = self._ensure(num, seg.name)
            if iid in self._disabled:
                self._set_state(iid, "done")
            elif active and num == ps.last:
                self._set_state(iid, "running")
                self._cur, self._cur_num = iid, num
                self._select_live(iid)
            elif not ended and num == ps.last:
                self._set_state(iid, "interrupted")
            elif ended and not seg.done:
                self._info[iid] = _S.get("stage_tree.unclosed", "unclosed")
                self._set_state(iid, "error")
            else:
                self._set_state(iid, "done")
        for num, ssegs in ps.subs.items():
            for sseg in ssegs:
                self._set_state(self._ensure_sub(num, sseg.name), "done")
        # Completed static stages close every planned child, not only the
        # sublevels that happened to emit a boundary record (filter_nan_out /
        # Calc_velocity arm a mark that the next setter may overwrite).  Write
        # is config-dependent: its subplan stays history-authoritative.
        for num, seg in ps.stages.items():
            iid = self._ensure(num, seg.name)
            if (
                iid in self._disabled
                or self._state.get(iid) != "done"
                or self._bare.get(iid, "").lower() == Stage.WRITE
            ):
                continue
            for child in self.get_children(iid):
                if child not in self._disabled:
                    self._set_state(child, "done")
        # An explicit stage done marker is authoritative for its counters:
        # polling can miss fast passes, and a probe cached before its marker
        # would otherwise keep a 2/5 or 4/5 index forever.
        for num, seg in ps.stages.items():
            if seg.done and self._state.get(f"s{num}") == "done":
                self._complete_counts(f"s{num}")
        # Combine is run-level: the journal records its done marker only under
        # the probe that happened to be active after the loop.  Propagate that
        # explicit marker to every probe whose plan includes the row; without
        # one (old logs, failed combine) the row stays unclosed/pending.
        if run_combine_done and ps.ok is not False:
            for num, seg in ps.stages.items():
                if str(seg.name).lower() != Stage.WRITE or self._state.get(f"s{num}") != "done":
                    continue
                for child in self.get_children(f"s{num}"):
                    if (
                        self._bare.get(child, "").lower() == Stage.COMBINE
                        and child not in self._disabled
                        and self._state.get(child) != "done"
                    ):
                        self._done.add(child)
                        self._set_state(child, "done")
        if ps.ok is False and ps.last:
            self.escalate(ps.last, "error")
        self._notify_layout()

    @staticmethod
    def _stage_reason(name: str) -> str:
        """Disabled-reason key for a history-only stage."""
        return "write" if str(name).lower() == Stage.WRITE else "stage"

    @staticmethod
    def _sub_reason(stage_name: str, sub: str) -> str:
        """Disabled-reason key for a history-only sublevel."""
        if str(stage_name).lower() != Stage.WRITE:
            return "stage"
        key = str(sub).lower()
        return key if key in (Stage.NC.lower(), Stage.TSV.lower(), Stage.COMBINE) else "write"

    # ── user ownership of open/close ───────────────────────────────
    def _own(self, opened: bool) -> None:
        if self._guard:
            return
        (self.user_owned.add if opened else self.user_owned.discard)(self.focus())

    @contextmanager
    def _guarded(self):
        self._guard += 1
        try:
            yield
        finally:
            self._guard -= 1

    def _on_motion_files(self, event) -> None:
        try:
            iid = self.identify("item", event.x, event.y)
        except Exception:
            iid = ""
        path = self.file_at(iid, event.x) if iid else None
        if path is not None:
            if self.on_status is not None:
                try:
                    self.on_status(self.file_status_text(path))
                except TypeError:
                    try:
                        self.on_status(self.file_status_text(path), raw=True)
                    except Exception:
                        pass
            if self.on_file_hover is not None:
                try:
                    self.on_file_hover(path)
                except Exception:
                    pass
            with __import__("contextlib").suppress(Exception):
                self.configure(cursor="hand2")
        else:
            with __import__("contextlib").suppress(Exception):
                self.configure(cursor="")

    def _on_press(self, event) -> None:
        """Remember that the next selection may come from a mouse click."""
        try:
            if self.identify("region", event.x, event.y) == "heading":
                self._header_pressed = True
                return
        except Exception:
            pass
        self._mouse_pressed = True

    def _on_release(self, event) -> None:
        """Pick the clicked row on every click — even when it is already selected.

        ``<<TreeviewSelect>>`` does not fire for a second click on the same
        row, so the release handler identifies the item itself and suppresses
        the selection event that the class binding will emit afterwards.
        """
        header_pressed = getattr(self, "_header_pressed", False)
        self._header_pressed = False
        if header_pressed:
            cb = getattr(self, "_header_click", None) or getattr(self, "on_header_click", None)
            if callable(cb):
                try:
                    cb(self.pcid)
                except TypeError:
                    cb()
            return
        pressed, self._mouse_pressed = self._mouse_pressed, False
        if not pressed:
            return
        iid = self.identify("item", event.x, event.y)
        if iid and (path := self.file_at(str(iid), event.x)) is not None:
            self.open_file(path)
            self._suppress_select = True
            self.after_idle(self._clear_suppress_select)
            return
        if iid and self._pick_iid(str(iid)):
            self._suppress_select = True
            self.after_idle(self._clear_suppress_select)

    def _clear_suppress_select(self) -> None:
        self._suppress_select = False

    def _select_live(self, iid: str) -> None:
        """Highlight the live node without firing the user-pick callback."""
        self._suppress_select = True
        try:
            self.selection_set(iid)
            self.focus(iid)
        except Exception:
            self._suppress_select = False
            return
        self.after_idle(self._clear_suppress_select)

    def _select(self, _e) -> None:
        """Keyboard/mouse selection event — mouse clicks are picked on release."""
        if self._mouse_pressed or self._suppress_select:
            self._suppress_select = False
            return
        self._pick_iid(self.focus())

    def _pick_iid(self, iid: str) -> bool:
        """Invoke the pick callback for *iid*; return whether it was a plan row."""
        if ":" in iid:
            stage_iid, name = iid.split(":", 1)
            num = self._num_of(stage_iid)
            if num:
                self._on_pick(self.pcid, num, name)
                return True
        elif iid.startswith("s"):
            num = self._num_of(iid)
            if num:
                self._on_pick(self.pcid, num, None)
                return True
        return False

    @staticmethod
    def _num_of(stage_iid: str) -> int:
        """Plan position encoded in a stage iid (``s3`` → 3); 0 when malformed."""
        try:
            return int(stage_iid[1:])
        except (TypeError, ValueError):
            return 0

    def fail(self) -> None:
        """Mark the current (or first) stage and live substage as errored."""
        if self._cur:
            self._escalate_iid(self._cur, "error")
        elif self._tag:
            self._escalate_iid(next(iter(self._tag)), "error")
        if self._live:
            self._escalate_iid(self._live, "error")
        self._notify_layout()

    def _notify_layout(self) -> None:
        if self._on_layout is not None:
            try:
                self._on_layout()
            except Exception:
                pass
