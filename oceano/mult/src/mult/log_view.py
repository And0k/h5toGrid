"""Browser log surface: level colors, function column, path chips, newest-first tail.

The Tk ``LogText`` is a scrolling ``tk.Text`` with per-record tag colors, filesystem
paths made clickable for the OS, and auto-scroll that yields once the user scrolls up.
An HTML pane keeps the first two and must re-cut the last two, because they are browser
constraints rather than preferences:

* **Newest-first** — Tk's ``see("end")`` plus its scroll-position guard need per-frame JS
  that a server-rendered pane does not have, and the line a log tail exists for is the
  latest one.  Records keep their internal order: a traceback still reads top-down.
* **Paths are chips, not anchors** — browsers refuse ``file:`` navigation from an http
  page, so a matched path renders as ``<code title=full/path>name.ext</code>`` (the Tk
  ``insert_linked`` display rule: file name as text, full path as the tooltip).  Opening
  a log path needs a server route; recorded as not built in
  ``docs/project_developer_guide/log_and_status.md``.

Reused rather than rebuilt: :data:`tcm_gui.theme.TAG_COLORS` / ``FUNC_COLOR`` (the Tk
chrome palette is the web palette — identical severity reading), :mod:`tcm_gui._allowed_paths`
(path detection), and the record contract frozen by :class:`tcm_gui.log_bridge.QueueHandler`
(the message is rendered at emit time, so ``getMessage()`` is stable here).
"""

from __future__ import annotations

import html
import time
import traceback
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Queue
from typing import Any

from tcm_gui import _allowed_paths, theme
from utils import log_init

lf = log_init.LoggingStyleAdapter(__name__)

#: Records kept in the pane — a long run must not grow the DOM without bound.
MAX_BLOCKS = 200

#: The pane's look lives here, not in the app, so the test can find it by its styles.
LOG_STYLE: dict[str, str] = {
    "font-family": "monospace",
    "font-size": "11px",
    "background": "#fafafa",
    "border": "1px solid #ddd",
    "border-radius": "4px",
    "padding": "4px 6px",
    "overflow-y": "auto",
}


def level_color(levelname: str) -> str:
    """Severity color for a record — the Tk tag palette, one source for both surfaces."""
    return theme.TAG_COLORS.get(levelname.lower(), theme.TAG_COLORS["info"])


def chunk_html(text: str, root: str = "") -> str:
    """Escape *text*; linkable paths under *root* become chips, newlines become ``<br>``.

    ``root=''`` is the Tk unrestricted mode: any absolute path matches, files only.
    """
    out, pos = [], 0
    for m in _allowed_paths.allowed_path_re(root).finditer(text):
        if not (kind := _allowed_paths.path_kind(p := m[0])):
            continue  # odd extension / nonexistent dir → stays plain, like the Tk log
        display = Path(p).name if kind == "file" else p
        out.append(html.escape(text[pos : m.start()]))
        out.append(f'<code title="{html.escape(p, quote=True)}">{html.escape(display)}</code>')
        pos = m.end()
    out.append(html.escape(text[pos:]))
    return "".join(out).replace("\n", "<br>")


def line_html(rec: Any, root: str = "") -> str:
    """One record as ``time│func│message``, colored by severity — the Tk insert order."""
    color = level_color(rec.levelname)
    ts = time.strftime("%H:%M:%S", time.localtime(rec.created))
    return (
        f'<span style="color:{color}">{ts}│</span>'
        f'<span style="color:{theme.FUNC_COLOR}">{html.escape(rec.funcName or "")}│</span>'
        f'<span style="color:{color}">{chunk_html(rec.getMessage(), root)}</span>'
    )


def block_html(rec: Any, root: str = "") -> str:
    """A record with its full traceback — a worker-side ``lf.exception`` lands here."""
    block = line_html(rec, root)
    if rec.exc_info:
        trace = html.escape("".join(traceback.format_exception(*rec.exc_info)))
        block += f'<pre style="color:{level_color(rec.levelname)};margin:0">{trace}</pre>'
    return f"<div>{block}</div>"


def drain_records(q: Queue, limit: int = MAX_BLOCKS) -> list[Any]:
    """Drain the queue → records oldest-first, capped to the newest *limit*.

    **The single drain point.**  A queue hands each record to exactly one consumer, so the
    session tick drains here and fans out: the log pane renders what it returns and the stage
    tree feeds on the same list.  Two drainers would each see half the log.
    """
    records: list[Any] = []
    while True:
        try:
            records.append(q.get_nowait())
        except Empty:
            break
    return records[-limit:]


def drain_html(q: Queue, root: str = "", limit: int = MAX_BLOCKS) -> list[str]:
    """Drain the queue → newest-first blocks (for a caller with no other consumer)."""
    return [block_html(r, root) for r in reversed(drain_records(q, limit))]


def push(tail: Tail, pane: Any, records: Sequence[Any], root: str = "", clear_btn: Any = None) -> int:
    """Render already-drained *records* into the tail; an empty batch leaves the pane alone."""
    if not (n := tail.push([block_html(r, root) for r in reversed(records)])):
        return 0
    pane.object = tail.html
    sync_clear(clear_btn, tail)
    return n


@dataclass
class Tail:
    """The pane's state: newest-first blocks, capped. Pure — no Panel needed to test."""

    max_blocks: int = MAX_BLOCKS
    blocks: list[str] = field(default_factory=list)

    def push(self, newest: Sequence[str]) -> int:
        """Prepend an already-newest-first batch; drop the oldest beyond the cap."""
        self.blocks[:0] = newest
        del self.blocks[self.max_blocks :]
        return len(newest)

    @property
    def html(self) -> str:
        return "".join(self.blocks)


def build_log_pane(tail: Tail) -> Any:
    """The HTML pane; a refresh rewrites ``object`` in place, never rebuilds the pane."""
    import panel as pn

    return pn.pane.HTML(tail.html, styles=LOG_STYLE, height=300, sizing_mode="stretch_width")


def refresh(tail: Tail, pane: Any, q: Queue, root: str = "", clear_btn: Any = None) -> int:
    """Drain once into the tail and repaint; an empty drain leaves the pane alone."""
    return push(tail, pane, drain_records(q), root, clear_btn)


def sync_clear(clear_btn: Any, tail: Tail) -> None:
    """The clear button is enabled only while there is something to clear.

    A button that clears nothing is chrome pretending to be a control — the reported session
    showed "clear log" over an already-empty log.  The invariant lives here rather than at the
    call site so a new caller cannot forget it.
    """
    if clear_btn is not None:
        clear_btn.disabled = not tail.blocks


def clear(tail: Tail, pane: Any, clear_btn: Any = None) -> None:
    """Drop the tail — a new scan/Run starts a new session, like Tk's ``_clear_log``."""
    tail.blocks.clear()
    pane.object = ""
    sync_clear(clear_btn, tail)
