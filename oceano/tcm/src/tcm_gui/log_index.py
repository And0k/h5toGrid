"""Line index for stage-tree click navigation.

Two feeds share one parser:

* **live** — :meth:`StageLogIndex.observe` receives queue records just before
  the log widget inserts them, so the recorded line index is the position the
  record's text will occupy;
* **restored** — :meth:`StageLogIndex.add` parses raw journal lines as they
  are re-inserted into the widget.

Keys are ``(pcid, stage_name)`` for a logical stage and
``(pcid, stage_name, sub)`` for a sublevel.  Stage keys aggregate warnings
emitted by their sublevels; sub keys stay scoped to that sublevel.
"""

from __future__ import annotations

import logging
from typing import Final

from .journal import parse_mark, parse_prefix

_WARNING_LEVEL: Final = logging.WARNING
_LEVELNO: Final = {"WARNING": 30, "ERROR": 40, "CRITICAL": 50}

Key = tuple[str, str, str]  # (pcid, stage name, sub name or "")


class StageLogIndex:
    """Map stage/sublevel identities to log-widget line starts and warnings."""

    def __init__(self) -> None:
        self._starts: dict[Key, str] = {}
        self._warnings: dict[Key, list[str]] = {}
        self._dones: dict[Key, list[str]] = {}

    # ── feeds ──────────────────────────────────────────────────────
    def observe(self, rec: logging.LogRecord, line: str) -> None:
        """Index one live record at its pre-insert line index."""
        if not (pf := parse_prefix(getattr(rec, "stage_prefix", ""))) or "pcid" not in pf:
            return
        pcid = pf["pcid"]
        name, sub = pf.get("name", ""), pf.get("sub", "")
        if name and getattr(rec, "stage_fresh", 0) in (2, 3):
            self._starts.setdefault((pcid, name, ""), line)
            if sub:
                self._starts.setdefault((pcid, name, sub), line)
        if name and rec.levelno >= _WARNING_LEVEL:
            self._warnings.setdefault((pcid, name, ""), []).append(line)
            if sub:
                self._warnings.setdefault((pcid, name, sub), []).append(line)
        if name and pf.get("done") is not None:
            self._dones.setdefault((pcid, name, ""), []).append(line)
            if sub:
                self._dones.setdefault((pcid, name, sub), []).append(line)

    def add(self, line: str, text: str, level: str = "") -> None:
        """Index one raw journal line (``time|name.func:line|LEVEL|message``)."""
        mk = parse_mark(text)
        if mk is not None:
            mark_level, pf = mk
            if (pcid := pf.get("pcid")) and (name := pf.get("name")):
                sub = pf.get("sub", "")
                if mark_level in (2, 3):
                    self._starts.setdefault((pcid, name, ""), line)
                if mark_level == 3 and sub:
                    self._starts.setdefault((pcid, name, sub), line)
                self._add_warning(pcid, name, sub, line, _LEVELNO.get(level.strip().upper(), 0))
                if "done" in pf:
                    self._add_done(pcid, name, sub, line)

    def clear(self) -> None:
        """Drop every indexed position (new log content)."""
        self._starts.clear()
        self._warnings.clear()
        self._dones.clear()

    def shift(self, n_lines: int) -> None:
        """Move indexed positions up by *n_lines* deleted from the widget top."""
        if n_lines <= 0:
            return

        def moved(index: str) -> str | None:
            line, _, col = index.partition(".")
            if not line.isdigit():
                return None
            new = int(line) - n_lines
            return f"{new}.{col}" if new > 0 else None

        self._starts = {k: m for k, v in self._starts.items() if (m := moved(v))}
        for attr in ("_warnings", "_dones"):
            old: dict[Key, list[str]] = getattr(self, attr)
            setattr(
                self,
                attr,
                {k: new for k, v in old.items() if (new := [m for i in v if (m := moved(i))])},
            )

    # ── queries ────────────────────────────────────────────────────
    def start(self, pcid: str, name: str, sub: str | None = None) -> str | None:
        """Index of the item's own start; a missing sublevel falls back to its stage."""
        if sub:
            return self._starts.get((pcid, name, sub)) or self._starts.get((pcid, name, ""))
        return self._starts.get((pcid, name, ""))

    def warnings(self, pcid: str, name: str, sub: str | None = None) -> list[str]:
        """Ascending indices of WARNING+ lines for the item."""
        return self._warnings.get((pcid, name, sub or ""), []).copy()

    def dones(self, pcid: str, name: str, sub: str | None = None) -> list[str]:
        """Ascending indices of ``stage_ctx.done(...)`` lines for the item."""
        return self._dones.get((pcid, name, sub or ""), []).copy()

    def _add_warning(self, pcid: str, name: str, sub: str, line: str, levelno: int) -> None:
        if levelno < _WARNING_LEVEL:
            return
        self._warnings.setdefault((pcid, name, ""), []).append(line)
        if sub:
            self._warnings.setdefault((pcid, name, sub), []).append(line)

    def _add_done(self, pcid: str, name: str, sub: str, line: str) -> None:
        self._dones.setdefault((pcid, name, ""), []).append(line)
        if sub:
            self._dones.setdefault((pcid, name, sub), []).append(line)
