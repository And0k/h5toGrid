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
from collections.abc import Sequence
from contextlib import contextmanager
from tkinter import font as tkfont
from tkinter import ttk
from typing import Final

from ._i18n import STRINGS as _S
from ._i18n import fmt_status
from .const import set_widget_meta
from .journal import ProbeState, parse_prefix
from .theme import FG_DEFAULT, LINK_FG, TAG_COLORS

_FIXED: Final = ((1, "load"), (2, "coefs"), (3, "proc"))

# Substages emitted by the pipeline for each stage name.  Order is the order
# the tree should show while pending; a record may enter them in any order.
_SUBPLAN: Final[dict[str, tuple[str, ...]]] = {
    "load": ("read", "time_corr", "merge"),
    "coefs": ("prepare", "save"),
    "proc": ("filter_local", "calc_velocity", "calc_pressure", "binning"),
}

# Sticky priority: level escalation outranks state, interrupted outranks all.
_PRIOR: Final = {
    "pending": 0,
    "done": 1,
    "running": 2,
    "warning": 3,
    "error": 4,
    "critical": 5,
    "interrupted": 6,
}


class StageTree(ttk.Treeview):
    """One reusable tree widget, remapped to the active tab's probe."""

    def __init__(self, parent, pcid: str, on_pick, on_layout=None) -> None:
        super().__init__(
            parent, style="Stage.Treeview", columns=("status",), show="tree headings", selectmode="browse"
        )
        self.pcid = str(pcid)
        self._on_pick = on_pick
        self._on_layout = on_layout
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
        self.heading("#0", text=_S.get("stage_tree.heading.stage", "Stage"))
        self.heading("status", text=_S.get("stage_tree.heading.status", "Status"))
        self.column("#0", width=170, minwidth=80, stretch=False)
        self.column("status", width=80, minwidth=60, anchor="e", stretch=False)
        self.tag_configure("pending", foreground=TAG_COLORS["debug"])
        self.tag_configure("done", foreground=LINK_FG)
        self.tag_configure("running", foreground=FG_DEFAULT)
        self.tag_configure("interrupted", foreground=TAG_COLORS["error"])
        for lvl, clr in TAG_COLORS.items():
            self.tag_configure(lvl, foreground=clr)
        self._tag: dict[str, str] = {}  # iid → current tag (single)
        self._state: dict[str, str] = {}  # iid → pending|running|done
        self._items: set[str] = set()
        self._base: dict[str, str] = {}  # sublevel iid → bare name
        self._cur: str | None = None  # running stage iid
        self._cur_num: int = 0  # running stage number
        self._live: str | None = None  # live sublevel row iid
        self.user_owned: set[str] = set()  # nodes the user opened — never auto-close
        self._guard = 0
        self._plan: list[str] = []
        self.bind("<<TreeviewOpen>>", lambda _: self._own(True))
        self.bind("<<TreeviewClose>>", lambda _: self._own(False))
        self.bind("<<TreeviewSelect>>", self._select)
        set_widget_meta(
            self, status=fmt_status(_S.get("stage_tree.status", "Stage journal: {pcid}"), pcid=self.pcid)
        )
        self.reset()

    # ── plan / nodes ───────────────────────────────────────────────
    def reset(self, plan: Sequence[str] | None = None) -> None:
        """Clear and pre-create the full stage/substage hierarchy."""
        self.delete(*self.get_children())
        self._tag.clear()
        self._state.clear()
        self._items.clear()
        self._base.clear()
        self.user_owned.clear()
        self._cur = self._live = None
        self._cur_num = 0
        self._plan = list(plan) if plan else [name for _, name in _FIXED]
        for num, name in enumerate(self._plan, start=1):
            self._ensure(num, name)
            for sub in _SUBPLAN.get(name, ()):
                self._ensure_sub(num, sub)
            self.item(f"s{num}", open=True)
        self._notify_layout()

    def set_plan(self, plan: Sequence[str]) -> None:
        """Adopt the backend stage plan when it differs from the current one."""
        if list(plan) != self._plan:
            self.reset(plan)

    def set_pcid(self, pcid: str) -> None:
        """Point the widget at another probe without recreating it."""
        self.pcid = str(pcid)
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
        try:
            return tkfont.Font(self, self.cget("font")).metrics("linespace") + 4
        except Exception:
            return 20

    def _ensure(self, num: int, name: str) -> str:
        iid = f"s{num}"
        if iid not in self._tag:
            self.insert(
                "",
                "end",
                iid=iid,
                text=f"{num} {name}",
                values=(_S.get("stage_tree.pending", "\u2014"),),
                tags=("pending",),
            )
            self._tag[iid] = self._state[iid] = "pending"
        return iid

    def _ensure_sub(self, num: int, name: str) -> str:
        iid = f"s{num}:{name}"
        if iid not in self._tag:
            self.insert(
                f"s{num}",
                "end",
                iid=iid,
                text=name,
                values=(_S.get("stage_tree.pending", "\u2014"),),
                tags=("pending",),
            )
            self._tag[iid] = self._state[iid] = "pending"
            self._base[iid] = name
            self._items.add(iid)
        return iid

    # ── state transitions ─────────────────────────────────────────
    def enter_stage(self, num: int, name: str = "") -> None:
        """[## …] boundary: previous stage → done (children ✔), this one opens."""
        _done = _S.get("stage_tree.done", "\u2714")
        _run = _S.get("stage_tree.running", "\u2026")
        iid = self._ensure(num, name or str(num))
        if iid == self._cur:
            return
        if self._cur:
            self._close_children(self._cur, "done", _done)
            self._set_state(self._cur, "done", _done)
        self._close_live()
        self._cur, self._cur_num = iid, num
        self._set_state(iid, "running", _run)
        with self._guarded():
            self.item(iid, open=True)
        self.see(iid)
        self._notify_layout()

    def _close_children(self, iid: str, state: str, status: str) -> None:
        for child in self.get_children(iid):
            self._set_state(child, state, status)

    def _set_state(self, iid: str, state: str, status: str) -> None:
        self._state[iid] = state
        self.item(iid, values=(status,))
        if _PRIOR[state] > _PRIOR[self._tag[iid]]:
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
        _run = _S.get("stage_tree.running", "\u2026")
        if not self._cur:
            return
        self._close_live()
        iid = self._ensure_sub(self._cur_num, name)
        self._live = iid
        self._set_state(iid, "running", status or _run)
        self.item(iid, text=name)
        self.see(iid)
        self._notify_layout()

    def _close_live(self) -> None:
        if self._live and self._state.get(self._live) == "running":
            self._set_state(self._live, "done", _S.get("stage_tree.done", "\u2714"))
        self._live = None

    def finish(self) -> None:
        """Run ended: the last running stage/substage is complete."""
        _done = _S.get("stage_tree.done", "\u2714")
        if self._cur:
            self._close_children(self._cur, "done", _done)
            self._set_state(self._cur, "done", _done)
        self._close_live()
        self._cur, self._cur_num = None, 0
        self._notify_layout()

    def set_live_progress(self, desc: str, n: int, total: int) -> None:
        """progress_stage poll → numbered text on the live substage row."""
        if not self._live:
            return
        base = self._base.get(self._live, self.item(self._live, "text").split(" ", 1)[0])
        if desc and desc != base:
            return  # stale bar from the previous substage — keep the current row
        self.item(self._live, text=f"{base} {n}/{total}" if total else base)

    # ── feed: live records / restore ───────────────────────────────
    def observe(self, rec: logging.LogRecord) -> None:
        pf = parse_prefix(getattr(rec, "stage_prefix", ""))
        if not pf or pf.get("pcid") != self.pcid:
            return
        match getattr(rec, "stage_fresh", 0):
            case 2:
                if "num" in pf:
                    self.enter_stage(int(pf["num"]), pf.get("name", ""))
            case 3:
                if "sub" in pf:
                    self.enter_sublevel(pf["sub"], getattr(rec, "boundary_msg", ""))
        if rec.levelno >= logging.WARNING and "num" in pf:
            lvl = rec.levelname.lower()
            self.escalate(int(pf["num"]), lvl)
            if "sub" in pf:
                self._escalate_iid(f"s{pf['num']}:{pf['sub']}", lvl)

    def apply_snap(
        self, ps: ProbeState, ended: bool, plan: Sequence[str] | None = None, active: bool = False
    ) -> None:
        """Restore from Reader: seen stages done; last interrupted/running."""
        _done = _S.get("stage_tree.done", "\u2714")
        _run = _S.get("stage_tree.running", "\u2026")
        _interrupted = _S.get("stage_tree.interrupted", "interrupted")
        restore_plan = list(plan) if plan else [seg.name for _, seg in sorted(ps.stages.items())]
        self.reset(restore_plan or None)
        for num, seg in ps.stages.items():
            iid = self._ensure(num, seg.name)
            if active and num == ps.last:
                self._set_state(iid, "running", _run)
                self._cur, self._cur_num = iid, num
            elif not ended and num == ps.last:
                self._set_state(iid, "interrupted", _interrupted)
            else:
                self._set_state(iid, "done", _done)
        for num, ssegs in ps.subs.items():
            for sseg in ssegs:
                iid = self._ensure_sub(num, sseg.name)
                self._set_state(iid, "done", _done)
        if ps.ok is False and ps.last:
            self.escalate(ps.last, "error")
        self._notify_layout()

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

    def _select(self, _e) -> None:
        iid = self.focus()
        if ":" in iid:
            stage_iid, name = iid.split(":", 1)
            self._on_pick(self.pcid, int(stage_iid[1:]), name)
        elif iid.startswith("s"):
            self._on_pick(self.pcid, int(iid[1:]), None)

    def _notify_layout(self) -> None:
        if self._on_layout is not None:
            try:
                self._on_layout()
            except Exception:
                pass
