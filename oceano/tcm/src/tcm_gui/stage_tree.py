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
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from datetime import timedelta
from tkinter import font as tkfont
from tkinter import ttk
from typing import Final

from tcm.states import HIER, SUBPLAN, Stage, display_name, stage_number

from ._i18n import STRINGS as _S
from ._i18n import fmt_status
from .const import set_widget_meta
from .journal import ProbeState, parse_prefix

_DEFAULT_PLAN: Final = (Stage.LOAD, Stage.COEFS, Stage.PROC, Stage.WRITE)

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
        **_extra,
    ) -> None:
        super().__init__(
            parent, style="Stage.Treeview", columns=(), show="tree headings", selectmode="browse"
        )
        self.pcid = str(pcid)
        self._on_pick = on_pick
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
        self.dt_min_proc: timedelta | None = None  # raw-binning threshold for the label
        self._mouse_pressed = False  # a mouse button went down on this tree
        self._suppress_select = False  # selection event produced by our own mouse pick
        self.bind("<<TreeviewOpen>>", lambda _: self._own(True))
        self.bind("<<TreeviewClose>>", lambda _: self._own(False))
        self.bind("<<TreeviewSelect>>", self._select)
        self.bind("<ButtonPress-1>", self._on_press, add="+")
        self.bind("<ButtonRelease-1>", self._on_release, add="+")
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
        preserve_counts: bool = False,
    ) -> None:
        """Clear and pre-create the current stage/substage hierarchy.

        *write_subs* / *proc_subs* are the config-derived subplans for the
        logical ``write`` and ``proc`` stages; other stages use the static
        :data:`SUBPLAN` registry.  *dt_min_proc* only changes the
        ``binning_raw`` label.  *sub_totals* supplies planned denominators
        (``Binning raw``/``Velocity``/``Pressure``/``NC``/``TSV``) so pending
        rows render ``0/T`` before the first progress record.

        *preserve_counts* keeps the probe's cached counters across a rebuild
        (tab switch / journal restore).  A fresh Run clears both the live
        counters and the cache.
        """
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
        self.user_owned.clear()
        self._cur = self._live = None
        self._cur_num = 0
        self._sub_totals = dict(sub_totals or {})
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
        for iid in self._items:
            self._render(iid)
        self._notify_layout()

    def plan_matches(
        self,
        plan: Sequence[str] | None,
        write_subs: Sequence[str] | None = None,
        sub_totals: Mapping[str, int] | None = None,
        *,
        proc_subs: Sequence[str] | None = None,
        dt_min_proc: timedelta | None = None,
    ) -> bool:
        """True when plan, subplans, denominators, and raw-bin threshold match."""
        return plan is None or (
            list(plan) == self._plan
            and (write_subs is None or tuple(write_subs) == self._current_subs.get(Stage.WRITE, ()))
            and (proc_subs is None or tuple(proc_subs) == self._current_subs.get(Stage.PROC, ()))
            and (dt_min_proc is None or dt_min_proc == self.dt_min_proc)
            and (sub_totals is None or dict(sub_totals) == self._sub_totals)
        )

    def set_plan(
        self,
        plan: Sequence[str],
        write_subs: Sequence[str] | None = None,
        sub_totals: Mapping[str, int] | None = None,
        *,
        proc_subs: Sequence[str] | None = None,
        dt_min_proc: timedelta | None = None,
        preserve_counts: bool = False,
    ) -> None:
        """Adopt a new current plan (and subplans) when it differs."""
        if not self.plan_matches(plan, write_subs, sub_totals, proc_subs=proc_subs, dt_min_proc=dt_min_proc):
            self.reset(
                plan,
                write_subs,
                sub_totals,
                proc_subs=proc_subs,
                dt_min_proc=dt_min_proc,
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

    # ── external row accessors ─────────────────────────────────────
    def name_at(self, num: int) -> str:
        """Canonical stage name for plan position *num* (empty when absent)."""
        return str(self._bare.get(f"s{num}", ""))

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

    def count_hint(self, iid: str) -> tuple[str, int, int]:
        """``(bare_name, current, planned_total)`` for hover help on a row."""
        bare = self._bare.get(iid, "")
        current = self._counts.get(iid, (0, 0))[0]
        total = max(current, self._sub_totals.get(bare, 0))
        return bare, current, total

    def _count_text(self, iid: str) -> str:
        """Render a row's counter: ``n/total`` while running, ``n`` when done.

        ``1``-based by construction (the pipeline publishes pass numbers).  A
        pending but planned row shows ``0/total`` immediately; a finished
        complete pass drops the denominator.  A denominator below the current
        index is clamped so the row can never read ``5/4``.
        """
        n, total = self._counts.get(iid, (0, 0))
        total = max(total, n) or self._sub_totals.get(self._bare.get(iid, ""), 0)
        if n <= 0:
            if total > 0 and self._state.get(iid) != "done":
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
        if total is not None:
            n = count or 0
            self._counts[iid] = (n, total)
            self._render(iid)
            if n < total:
                if iid == self._live:
                    self._info[iid] = self._count_text(iid)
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
        self.reset(
            restore_plan or None,
            write_subs,
            sub_totals,
            proc_subs=proc_subs,
            dt_min_proc=dt_min_proc,
            preserve_counts=preserve_counts,
        )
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
        # sublevels that happened to emit a boundary record (Filter_local /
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
        if (iid := self.identify("item", event.x, event.y)) and self._pick_iid(str(iid)):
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
