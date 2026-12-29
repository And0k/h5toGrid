"""Per-probe stage tree — live marks and journal restore over one model.

The Tk ``tcm_gui.stage_tree`` + ``journal`` pair is the spec this ports (both are written but
never instantiated in ``tcm_gui``), so its semantics are kept exactly while the widgets are
re-cut for a browser:

* **One model, two feeds.**  :func:`feed` takes records the pipeline already emits —
  ``log_bridge``'s own ``StageContextFilter`` stamps ``stage_prefix`` / ``stage_fresh`` /
  ``boundary_msg`` on every record, so no new pipeline hook exists.  :func:`restore` takes a
  ``journal.ProbeState`` folded from ``cfg_proc/log``.  Both write the model and return; the
  view is repainted by :func:`paint`, which is why restore is not a different kind of update.
* **The tag is sticky.**  ``state`` moves (pending → running → done → interrupted) while ``tag``
  is the worst level ever seen — Tk's ``_PRIOR``: escalation outranks state, interrupted
  outranks all.  A later ``running`` update can therefore never wipe a ``warning``.
* **Progress is text on the live sublevel row.**  ``ProgressBank`` tracks one canonical stage
  plus an inner fraction, so no per-stage fraction exists to feed a bar; Tk shows exactly this
  text on the live row, for the active probe only.
* **Colors** come from :data:`tcm_gui.theme.TAG_COLORS` for warning/error/critical and from the
  Tk state tags otherwise; the base states are told apart by their mark (— / … / ✔ /
  interrupted), as in Tk.

Panel facts this leans on, verified in 1.9.4: ``Accordion(toggle=True)`` expands one child at a
time, and a widget in a ``Card`` header does not also toggle the card —
``card.js::_toggle_button`` skips the toggle for any element in the click's ``composedPath()``
that is an ``HTMLInputElement`` or carries a ``bk-panel-models-widgets-*`` class, which is what
``panel.models.widgets.Button`` carries.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from tcm.states import stage_number
from tcm_gui import journal
from tcm_gui.journal import parse_prefix
from tcm_gui.theme import CELL_DEFAULT_VAL_FG, FG_DEFAULT, TAG_COLORS
from utils import log_init

from mult import i18n, log_view

lf = log_init.LoggingStyleAdapter(__name__)

#: Sticky priority of Tk's ``_PRIOR``, verbatim: escalation outranks state, interrupted all.
RANK: dict[str, int] = {
    "pending": 0,
    "done": 1,
    "running": 2,
    "warning": 3,
    "error": 4,
    "critical": 5,
    "interrupted": 6,
}

#: The stages every probe has, pending-gray until a mark arrives (Tk's ``_FIXED``).
FIXED: tuple[tuple[int, str], ...] = ((1, "raw"), (2, "coefs"), (3, "proc"))

#: State → the Tk ``stage_tree.*`` string key (the i18n overlay already carries them).
STATE_KEYS: dict[str, str] = {
    "pending": "stage_tree.pending",
    "running": "stage_tree.running",
    "done": "stage_tree.done",
    "interrupted": "stage_tree.interrupted",
}

#: Base-state foregrounds — Tk's tags: pending gray-blue, done/running default, interrupted red.
MARK_FG: dict[str, str] = {
    "pending": CELL_DEFAULT_VAL_FG,
    "done": FG_DEFAULT,
    "running": FG_DEFAULT,
    "interrupted": TAG_COLORS["error"],
}

#: Levels that paint the card header — the channel that survives a collapsed, header-only row.
BG_TAGS: tuple[str, ...] = ("warning", "error", "critical")


@dataclass
class SubNode:
    """A sublevel row: chunks of one name are one row whose live text advances."""

    name: str
    state: str = "running"
    tag: str = "running"
    live: str = ""


@dataclass
class StageNode:
    num: int
    name: str = ""
    state: str = "pending"
    tag: str = "pending"
    subs: dict[str, SubNode] = field(default_factory=dict)


@dataclass
class Tree:
    """One probe's tree — the always-updated truth; ``rev`` lets the view skip idle repaints."""

    pcid: str = ""
    stages: dict[int, StageNode] = field(default_factory=dict)
    cur: int | None = None  # the running stage (sublevels attach to it)
    live: str | None = None  # the sublevel whose row shows progress text
    rev: int = 0

    @classmethod
    def seeded(cls, pcid: str = "") -> Tree:
        """A tree with the fixed stages only — stage 4+ arrives with its first mark."""
        tree = cls(pcid=pcid)
        for num, name in FIXED:
            tree.ensure(num, name)
        return tree

    def ensure(self, num: int, name: str = "") -> StageNode:
        """The node for *num*, created on first sight (Tk's ``_ensure``)."""
        node = self.stages.get(num)
        if node is None:
            self.stages[num] = node = StageNode(num, name or str(num))
            self.bump()
        elif name and node.name != name:
            node.name = name
            self.bump()
        return node

    def bump(self) -> None:
        self.rev += 1


# ── transitions ───────────────────────────────────────────────────────────────


def set_state(node: StageNode | SubNode, state: str) -> bool:
    """Set the state; the tag only ever moves up — Tk's ``_set_state`` + ``_PRIOR``."""
    changed = node.state != state
    node.state = state
    if RANK.get(state, 0) > RANK.get(node.tag, 0):
        node.tag, changed = state, True
    return changed


def escalate(node: StageNode | SubNode, level: str) -> bool:
    """WARNING+ paints the node; sticks — Tk's ``_escalate_iid``: level tags never fade."""
    if RANK.get(level, 0) > RANK.get(node.tag, 0):
        node.tag = level
        return True
    return False


def enter_stage(tree: Tree, num: int, name: str = "") -> None:
    """Tk's ``enter_stage``: the previous stage closes (children first), this one opens."""
    if tree.cur == num:
        return
    node = tree.ensure(num, name)
    if tree.cur is not None and (prev := tree.stages.get(tree.cur)) is not None:
        for sub in prev.subs.values():
            set_state(sub, "done")
        set_state(prev, "done")
    set_state(node, "running")
    tree.cur, tree.live = num, None
    tree.bump()


def enter_sub(tree: Tree, name: str, text: str = "") -> None:
    """``[### …]``: a row per sublevel name; a repeated chunk updates the same row in place."""
    if tree.cur is None:
        return
    node = tree.stages[tree.cur]
    if (sub := node.subs.get(name)) is None:
        node.subs[name] = sub = SubNode(name)
    sub.live = text or ""
    tree.live = name
    tree.bump()


def set_live_text(tree: Tree, text: str) -> None:
    """Progress text for the live row — the active probe's tree only, as in Tk."""
    if tree.live is None or tree.cur is None:
        return
    if (sub := tree.stages[tree.cur].subs.get(tree.live)) is None or sub.live == text:
        return  # unchanged text must not bump ``rev`` — the tick calls this every pass
    sub.live = text
    tree.bump()


def escalate_mark(tree: Tree, num: int, level: str, sub: str | None = None) -> None:
    """A WARNING+ record with a stage prefix — sticks on the stage, and on the named sublevel."""
    node = tree.stages.get(num)
    if node is None:
        return
    changed = escalate(node, level)
    if sub is not None and (subnode := node.subs.get(sub)) is not None:
        changed |= escalate(subnode, level)
    if changed:
        tree.bump()


# ── feeds ─────────────────────────────────────────────────────────────────────


def observe(tree: Tree, rec: Any) -> bool:
    """One record → model.  ``False`` when it is not this probe's or carries no mark."""
    pf = parse_prefix(getattr(rec, "stage_prefix", ""))
    if not pf or pf.get("pcid") != tree.pcid:
        return False
    match getattr(rec, "stage_fresh", 0):
        case 2 if "name" in pf:
            enter_stage(tree, stage_number(pf["name"]), pf["name"])
        case 3 if "sub" in pf:
            if "name" in pf:
                enter_stage(tree, stage_number(pf["name"]), pf["name"])
            enter_sub(tree, pf["sub"], getattr(rec, "boundary_msg", ""))
    if rec.levelno >= logging.WARNING and "name" in pf:
        escalate_mark(tree, stage_number(pf["name"]), rec.levelname.lower(), pf.get("sub"))
    return True


def feed(tree: Tree, records: Sequence[Any]) -> int:
    """Live feed for one probe; returns how many records belonged to it."""
    return sum(observe(tree, rec) for rec in records)


def feed_all(trees: dict[str, Tree], records: Sequence[Any]) -> int:
    """Route records to their probe's tree, seeding on first sight — a mark is never lost."""
    n = 0
    for rec in records:
        if pcid := (parse_prefix(getattr(rec, "stage_prefix", "")) or {}).get("pcid"):
            n += observe(trees.setdefault(pcid, Tree.seeded(pcid)), rec)
    return n


def restore(tree: Tree, ps: journal.ProbeState, ended: bool) -> None:
    """Journal restore: seen stages done, the last one interrupted mid-run, error when failed."""
    for num, seg in ps.stages.items():
        set_state(tree.ensure(num, seg.name), "done" if ended or num != ps.last else "interrupted")
    for num, ssegs in ps.subs.items():
        if (node := tree.stages.get(num)) is None:
            continue
        for name in dict.fromkeys(s.name for s in ssegs):
            set_state(node.subs.setdefault(name, SubNode(name, state="done", tag="done")), "done")
    if ps.ok is False and ps.last:
        escalate_mark(tree, ps.last, "error")
    tree.cur, tree.live = None, None
    tree.bump()


# ── view ──────────────────────────────────────────────────────────────────────

SEGMENT_STYLE: dict[str, str] = {
    "font-family": "monospace",
    "font-size": "11px",
    "background": "#fafafa",
    "border": "1px solid #ddd",
    "border-radius": "4px",
    "padding": "4px 6px",
    "overflow-y": "auto",
}


def mark(state: str, loc: str) -> str:
    """The state's mark — Tk's ``stage_tree.*`` strings, translated by the i18n overlay.

    *loc* is a **language**, not a :class:`~mult.i18n.Loc`: the marks are re-read on every
    sync, so the caller asks for the language in force at that moment.
    """
    return i18n.label(loc, STATE_KEYS[state]) if state in STATE_KEYS else state


def tag_fg(tag: str) -> str:
    """Foreground for a node: the level colour when escalated, the Tk state tag otherwise."""
    return TAG_COLORS.get(tag) or MARK_FG.get(tag, FG_DEFAULT)


@dataclass
class StagePane:
    """Mounted widgets: one card per stage, one row per sublevel, one segment viewer."""

    on_pick: Callable[..., None] | None = None  # (pcid, num, sub | None)
    loc: Any = None
    root: Any = None
    accordion: Any = None
    segment: Any = None
    cards: dict[int, dict[str, Any]] = field(default_factory=dict)
    rev: int = -1


def _mount_stage(view: StagePane, tree: Tree, num: int) -> dict[str, Any]:
    """A Card whose header is the click target — a header widget does not toggle collapse."""
    import panel as pn

    button = pn.widgets.Button(label=f"{num} {tree.stages[num].name}")
    if view.on_pick is not None:
        button.on_click(lambda _e, n=num: view.on_pick(tree.pcid, n, None))
    status = pn.pane.Markdown("", margin=(0, 8, 0, 4))
    body = pn.Column(margin=(0, 0, 0, 16))
    card = pn.Card(body, header=pn.Row(button, status, sizing_mode="stretch_width"))
    view.accordion.append(card)
    view.cards[num] = {"card": card, "status": status, "body": body, "subs": {}}
    return view.cards[num]


def _mount_sub(view: StagePane, tree: Tree, num: int, name: str) -> dict[str, Any]:
    """A sublevel row: coloured dot + clickable name + live text.  Nothing to collapse."""
    import panel as pn

    dot = pn.pane.Markdown("●", margin=(0, 4, 0, 0))
    button = pn.widgets.Button(label=name)
    if view.on_pick is not None:
        button.on_click(lambda _e, n=num, s=name: view.on_pick(tree.pcid, n, s))
    text = pn.pane.Markdown("", margin=(0, 8, 0, 4))
    view.cards[num]["body"].append(pn.Row(dot, button, text, sizing_mode="stretch_width"))
    row = {"dot": dot, "button": button, "text": text}
    view.cards[num]["subs"][name] = row
    return row


def paint(view: StagePane, tree: Tree) -> bool:
    """Mount what is missing and write the model through; an idle repaint is skipped."""
    if view.rev == tree.rev:
        return False
    for num in sorted(tree.stages):
        node = tree.stages[num]
        slot = view.cards.get(num) or _mount_stage(view, tree, num)
        slot["status"].object = mark(node.state, view.loc.current)
        slot["status"].styles = {**(slot["status"].styles or {}), "color": tag_fg(node.tag)}
        if node.tag in BG_TAGS:
            slot["card"].header_background = TAG_COLORS[node.tag]
        elif node.tag == "interrupted":
            slot["card"].header_background = TAG_COLORS["error"]
        for name in sorted(node.subs):
            sub = node.subs[name]
            row = slot["subs"].get(name) or _mount_sub(view, tree, num, name)
            row["dot"].styles = {**(row["dot"].styles or {}), "color": tag_fg(sub.tag)}
            row["text"].object = sub.live or mark(sub.state, view.loc.current)
    view.rev = tree.rev
    return True


def build_stage_pane(
    tree: Tree, on_pick: Callable[..., None] | None = None, loc: Any = None
) -> tuple[Any, StagePane]:
    """The tree (exclusive-expand accordion) plus the segment viewer a pick fills."""
    import panel as pn

    view = StagePane(on_pick=on_pick, loc=loc or i18n.Loc())
    view.accordion = pn.Accordion(toggle=True, sizing_mode="stretch_width")
    view.segment = pn.pane.HTML("", styles=SEGMENT_STYLE, height=220, sizing_mode="stretch_width")
    view.root = pn.Column(view.accordion, view.segment, sizing_mode="stretch_width")
    paint(view, tree)
    return view.root, view


def segment_html(lines: Sequence[str], root: str = "") -> str:
    """A journal segment as a ``<pre>`` — paths chipped by the log renderer, one renderer."""
    text = "\n".join(lines)
    return f'<pre style="margin:0">{log_view.chunk_html(text, root)}</pre>' if text else ""


def show_segment(view: StagePane, html: str) -> None:
    """Write a fetched segment into the viewer (the app resolves the journal lines)."""
    view.segment.object = html

