"""LogRecord → queue → ScrolledText color tags.  No ANSI parsing.

Records buffered in the queue may be drained long after their originating
``_lf.debug(...)`` call returned.  :class:`utils.log_init.LoggingStyleAdapter`
mutates a single ``Message`` instance across log calls (its ``fmt``/``args``
overwrite in place), so a deferred ``rec.getMessage()`` would render the
:param latest: message instead of the one recorded at emit time — every record
from a given logger collapses to the last text it produced.

Hydra's ``job_logging/colorlog`` formatter sidesteps this by rendering
``record.getMessage()`` synchronously inside ``Formatter.format`` (writing
straight to its stream).  :class:`QueueHandler` mirrors that contract: it
formats the message once at emit time and freezes the result back onto the
record (``rec.msg = text; rec.args = ()``) so the GUI side, which only ever
calls ``rec.getMessage()`` lazily from the queue, sees the same immutable text
Hydra already wrote to console/file.

``emit`` degrades gracefully: a record whose message cannot render through
stdlib ``%``-formatting (e.g. a ``{}``-style string on a plain logger, or a
stray ``%`` in user content) still reaches the queue with its raw text — a
logging bug must never crash the GUI callback that produced it (the About
dialog used to die this way).  ``drain`` additionally renders ``exc_info``
records' **full traceback** (``traceback.format_exception``) so worker-side
``_lf.exception(...)`` errors surface their exact location (file:line of each
frame) in the GUI log.

Message and traceback chunks render through :meth:`LogText.insert_linked`
when the widget provides it — bare filesystem paths under the allowed dir
(:mod:`tcm_gui._allowed_paths`) become clickable links there.
"""

from __future__ import annotations

import logging
import re
import time
import tkinter as tk
import tkinter.font as tkfont
import traceback
from functools import cache
from pathlib import Path
from queue import Empty, Queue

from tcm.stage_ctx import StageContextFilter
from tcm.states import DONE_MARK

from . import _allowed_paths, _rtf_clipboard, const, progress_bridge, theme
from ._shell_context_menu import show_file_context_menu as show_file_context_menu
from .browser.browser import open_md_link
from .md_label import LinkActivationMixin, bind_link_activation

# Re-export for ``install()`` callers.
__all__ = ["QueueHandler", "install", "drain", "split_stage_prefix", "stage_level"]

# Browser mark injected by StageContextFilter: ``[# Done]``, ``[# Probe i90]``,
# ``[## …Load]``, ``[### …Read]``.  Only this leading span gets the hierarchy
# colour; the rest of the record keeps its severity tag.
_STAGE_PREFIX_RE = re.compile(r"^(\[#+ [^\]]*\])")

# Timestamp (10) + longest function name (``_extract_burst_info_from_lines``,
# 30) + margin.  Tk tab stops are distances, not character counts; "30m" is
# 30 millimetres and is narrower than that prefix, so the tab would collapse.
_LOG_TAB_COLUMNS = 20  # | 45 ну и что, тогда они будут торчать в другую сторону, а остальным куча пустого места - компромисс: сделать чтоб сколько-то выравнивалось достаточно.
_LOG_MSG_MAX = 20_000  # chars kept per GUI record; the file log keeps the full text


# Markdown-significant characters in plain log text: log lines are prose, not
# markup, so `[# stage]`, `a*b*`, `_raw`, `<tag>` must render literally.  A lone
# backslash matters most on Windows paths (`C:\_raw` would eat the `_`).
_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>])")


def _md_escape(text: str) -> str:
    """Escape Markdown-significant characters so log text renders literally."""
    return _MD_SPECIAL.sub(r"\\\1", text)


def _capped(text: str) -> str:
    """Truncate one GUI-displayed text chunk (a huge record must not stall Tk)."""
    if len(text) <= _LOG_MSG_MAX:
        return text
    return f"{text[:_LOG_MSG_MAX]} … (truncated {len(text) - _LOG_MSG_MAX} chars)"


def split_stage_prefix(msg: str) -> tuple[str, str]:
    """Split a leading stage boundary mark from the message body.

    Returns ``("", msg)`` for ordinary records.  The prefix keeps its own tag
    (hierarchy colour) while the body keeps the record's level tag, so a
    WARNING/ERROR body stays red/orange instead of inheriting the prefix
    colour.
    """
    m = _STAGE_PREFIX_RE.match(msg or "")
    return (m[1], msg[m.end() :]) if m else ("", msg or "")


def stage_level(prefix: str) -> int:
    """Hierarchy level from a stage prefix: number of leading ``#`` (1..3)."""
    m = re.match(r"^\[(#+)", prefix or "")
    return min(len(m.group(1)), 3) if m else 1


class QueueHandler(logging.Handler):
    """Enqueue record; PauseGate checkpoint before enqueue; skip consecutive dupes.

    Has its own :class:`StageContextFilter` so ``emit()`` sees the prefixed
    message (boundary marks like ``[## …]``) **before** freezing.  Without
    it the dedup key would be the raw message, collapsing same-named
    boundaries.

    The pause checkpoint lives in :meth:`handle`, not :meth:`emit`: ``logging``
    calls ``emit`` while holding the handler lock, so blocking there would
    freeze the Tk main thread on its next log record.  Waiting before
    ``super().handle()`` keeps the lock free while workers are parked.
    """

    def __init__(self, q: Queue, gate: PauseGate) -> None:  # noqa: F821
        super().__init__()
        self.q, self.gate = q, gate
        self._last_key: tuple[str, str] | None = None
        # Own filter — mark prefix must be visible to freeze + dedup.
        self.addFilter(StageContextFilter())

    def handle(self, record: logging.LogRecord) -> bool:
        """Pause workers before acquiring the logging handler lock."""
        self.gate.wait()
        return super().handle(record)

    def reset_dedup(self) -> None:
        """Clear consecutive-duplicate state — call at the start of each worker task."""
        self._last_key = None

    def emit(self, rec: logging.LogRecord) -> None:
        # Never block here: this runs under logging.Handler's lock.  Pause is
        # handled by ``handle`` before the lock is taken.
        # Attribute the record to the config active at emit time: the queue may
        # be drained after the worker moved on to the next config.
        rec.cfg = progress_bridge.get_cfg()  # type: ignore[attr-defined]
        # Render once with live fmt/args, then freeze the result so later
        # drain-time getMessage() returns the same text — not whatever the
        # caller's reused Message object was last mutated to.
        try:
            text = rec.getMessage()
        except Exception:
            # fmt can't survive stdlib %-formatting ({} on plain logger, stray
            # % in user content) — keep the record's raw text and move on:
            # the GUI log must still receive it and the caller must never crash.
            text = str(rec.msg)
        rec.msg, rec.args = _capped(text), ()
        key = (rec.funcName, text)
        if key == self._last_key:
            return
        self._last_key = key
        self.q.put(rec)


def install(q: Queue, gate, level: int = logging.DEBUG) -> QueueHandler:
    """Attach a new :class:`QueueHandler` to the root logger and return it.

    Intended to be called **once** at GUI startup.  The returned handler
    reference should be stored (e.g. on :attr:`Runtime.queue_handler`) so
    that :meth:`QueueHandler.reset_dedup` can be called between worker
    tasks and the handler can be re-attached after Hydra's ``dictConfig``
    replaces root handlers.
    """
    h = QueueHandler(q, gate)
    h.setLevel(level)
    logging.getLogger().addHandler(h)
    return h


@cache
def _source_uri(path: str) -> str:
    """``file:`` URI for a real source file, ``""`` for pseudo/absent paths.

    Cached per path: a busy log repeats the same few call sites, so the
    ``is_file`` stat must not run once per record.
    """
    if not path or path.startswith("<"):
        return ""
    try:
        return _allowed_paths.to_uri(path) if Path(path).is_file() else ""
    except OSError, ValueError:
        return ""


def _func_tags(rec: logging.LogRecord, level_tag: str) -> tuple[str, ...]:
    """Func-column tags: usual colour, DEBUG elide, source link, tab alignment."""
    tags = ["func"]
    if level_tag == "debug":
        tags.append("debug")
    if uri := _source_uri(getattr(rec, "pathname", "") or ""):
        line = getattr(rec, "lineno", 0) or 0
        target = f"{uri}#L{line}" if line else uri
        tags += ["srclink", f"link:{target}"]
    tags.append("aligned")
    return tuple(tags)


def _aligned(tags) -> tuple[str, ...]:
    """Append the tab-stop tag to a string tag or an existing tag tuple."""
    return (tags, "aligned") if isinstance(tags, str) else (*tags, "aligned")


def drain(q: Queue, w, root: str = "", on_record=None, on_line=None, limit: int | None = None) -> int:
    """Drain queue → Text.  Returns count of appended records.

    Boundary marks (``stage_fresh > 0``) are already baked into
    ``rec.getMessage()`` by the QueueHandler's own ``StageContextFilter``.
    Message and traceback chunks go through ``w.insert_linked(text, tags,
    root)`` when the widget provides it (path auto-linking under the *root*
    allowed dir); plain widgets fall back to a plain insert.

    *limit* caps the records handled in this call; the rest stay queued for the
    next poll, so a burst backlog can never freeze the Tk event loop.
    *on_line* receives ``(rec, line)`` with the widget index the record's first
    chunk will occupy, immediately before insertion — the hook for a live
    stage log index.
    """
    linked = getattr(w, "insert_linked", None)

    def insert(text: str, tags) -> None:
        if linked:
            linked(text, tags, root)
        else:
            w.insert("end", text, tags)

    n = 0
    while limit is None or n < limit:
        try:
            rec = q.get_nowait()
        except Empty:
            break
        if on_record is not None:
            try:
                on_record(rec)
            except Exception:
                pass
        if on_line is not None:
            try:
                on_line(rec, w.index("end-1c"))
            except Exception:
                pass
        n += 1
        ts = time.strftime("%H:%M:%S", time.localtime(rec.created))
        msg = rec.getMessage()
        # Terminal summaries are distinct; failures make them red, not green.
        summary = f"[# {DONE_MARK}]" in msg or "Scan done — " in msg
        tag = "error" if summary and " failed (" in msg else "done" if summary else rec.levelname.lower()
        # Only genuine stage-start records (the first record after a setter,
        # below WARNING) are green; a WARNING inside a stage keeps its severity
        # colour on the whole body, including the context prefix.
        stage_start = tag != "error" and (
            (getattr(rec, "stage_fresh", 0) > 0 and rec.levelno < logging.WARNING) or tag == "done"
        )
        if stage_start:
            # Live records carry the filter's exact prefix/body split; fall
            # back to the text regex for filter-less records.
            if getattr(rec, "stage_shown", False) and getattr(rec, "stage_prefix_display", ""):
                prefix, body = rec.stage_prefix_display, getattr(rec, "stage_body", msg)
            else:
                prefix, body = split_stage_prefix(msg)
            lvl = getattr(rec, "stage_level", 0) or (stage_level(prefix) if prefix else 1)
            stag = f"stage{lvl}"
            # Timestamp keeps the record's log-level colour; only the message
            # body (prefix + body) may be overwritten by the stage colour.
            # The level tag rides along so DEBUG elide and RTF export work.
            w.insert("end", f"{ts} ", _aligned(rec.levelname.lower()))
            w.insert("end", f"{rec.funcName}\t", _func_tags(rec, tag))
            body_tag = "done" if tag == "done" else (stag, tag)
            if prefix:
                insert(prefix, _aligned((stag, tag)))
                insert(f"{body}\n", _aligned(body_tag))
            else:
                insert(f"{msg}\n", _aligned(body_tag))
        else:
            w.insert("end", f"{ts} ", _aligned(tag))
            w.insert("end", f"{rec.funcName}\t", _func_tags(rec, tag))
            insert(f"{msg}\n", _aligned(tag))
        if rec.exc_info:  # exception records: full traceback — exact error location
            insert(_capped("".join(traceback.format_exception(*rec.exc_info))), tag)
    return n


class LogText(LinkActivationMixin, tk.Text):
    """Log ``tk.Text`` with clickable filesystem-path links.

    Linkable paths (:mod:`tcm_gui._allowed_paths`, restricted to the *root*
    allowed dir) are inserted by :meth:`insert_linked`: files display shrunk
    to the file name, directories in full.  Link chunks carry the shared
    ``loglink`` visual tag plus a per-target data tag ``link:<file: URI>``
    (URI-escaped → space-free → valid Tk tag name) — the same "tag IS the
    URL" convention as ``tcm._md_parse`` spans.  Tk adjusts tag ranges on any
    edit, so there is no index bookkeeping; :meth:`link_url_at` is the hook
    duck-typed by ``tcm_gui._rtf_clipboard`` (Ctrl+C exports hyperlinks).
    Clicks route through ``open_md_link`` → the OS-associated application.
    """

    def __init__(self, master=None, **kwargs) -> None:
        super().__init__(master, **kwargs)
        # The log never keeps keyboard focus (disabled Text), and an unfocused
        # Text hides its selection when the inactive colour is empty: without
        # this, Select All / mouse selections vanish once focus moves elsewhere.
        self.configure(inactiveselectbackground=self.cget("selectbackground"))
        self.tag_configure("loglink", foreground=theme.LINK_FG, underline=True)
        self.tag_configure("srclink", foreground=theme.FUNC_COLOR)
        tab_px = tkfont.Font(self, self.cget("font")).measure("0" * _LOG_TAB_COLUMNS)
        self.tag_configure("aligned", tabs=(tab_px,))
        bind_link_activation(self, "loglink", "srclink")
        self.tag_bind("loglink", "<Enter>", lambda _e: self.configure(cursor="hand2"))
        self.tag_bind("loglink", "<Leave>", lambda _e: self.configure(cursor=""))
        # Source-file links on the func name keep the func colour (no underline).
        self.tag_bind("srclink", "<Enter>", lambda _e: self.configure(cursor="hand2"))
        self.tag_bind("srclink", "<Leave>", lambda _e: self.configure(cursor=""))

    def insert_linked(self, text: str, base_tags, root: str = "") -> None:
        """Insert *text*; linkable paths under the *root* allowed dir become links.

        A match containing ``//`` links only its part before the first ``//``
        (e.g. ``path//comment`` — the tail breaks linkability and stays plain);
        the linked part displays compactly like any other link.
        """
        tags = (base_tags,) if isinstance(base_tags, str) else tuple(base_tags)
        pos = 0
        for m in _allowed_paths.allowed_path_re(root).finditer(text):
            p = m[0]
            if "//" in p:  # `path//comment` — link only the part before `//`
                p = p.split("//", 1)[0].rstrip("/\\")
            if not p or not (kind := _allowed_paths.path_kind(p)):
                continue  # odd extension / nonexistent dir → stays plain
            self.insert("end", text[pos : m.start()], tags)
            display = Path(p).name if kind == "file" else Path(p).as_posix()
            self.insert("end", display, (*tags, "loglink", f"link:{_allowed_paths.to_uri(p)}"))
            pos = m.start() + len(p)
        self.insert("end", text[pos:], tags)

    def link_url_at(self, index: str) -> str | None:
        """``file:`` URI of the link span at *index* (``None`` outside links)."""
        return next(
            (t.removeprefix("link:") for t in self.tag_names(index) if t.startswith("link:")),
            None,
        )

    def link_text_at(self, index: str) -> str | None:
        """Visible text of the link span at *index* (``None`` outside links)."""
        idx = self.index(index)
        for tag in self.tag_names(idx):
            if tag.startswith("link:"):
                ranges = self.tag_ranges(tag)
                for a, b in zip(ranges[::2], ranges[1::2]):
                    if self.compare(a, "<=", idx) and self.compare(idx, "<", b):
                        return self.get(a, b)
        return None

    def link_at(self, x: int, y: int) -> str | None:
        """Target URL of the link span at widget coordinates ``(x, y)``."""
        return self.link_url_at(f"@{x},{y}")

    def to_markdown(self, *, selection: bool = False) -> str:
        """Buffer (or its selection) as Markdown: link spans become ``[text](url)``.

        Plain text is :func:`_md_escape`-escaped; every line gets a Markdown
        hard break (two trailing spaces) so viewers keep the log's line
        structure instead of reflowing it into one paragraph.  Elided DEBUG
        spans stay included (``include_elided=True``): the saved file is a
        complete export, unlike a copy which mirrors the visible text.
        """
        md = "".join(
            f"[{_md_escape(text)}]({url})" if url else _md_escape(text)
            for a, b, _fg, url in _rtf_clipboard.segments(self, use_selection=selection, include_elided=True)
            if (text := self.get(a, b))
        )
        return md.replace("\n", "  \n")

    def _activate_link(self, url: str) -> None:
        """Open the activated log/source link through the shared router."""
        open_md_link(url)
