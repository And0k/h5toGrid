"""Close guard (``WM_DELETE_WINDOW``) for :class:`tcm_gui.app.App` — mixin.

Native ``messagebox`` only (no custom ``Toplevel``): busy → ``askyesno``
(Close/Cancel); dirty → ``askyesnocancel`` with ``default=messagebox.YES``
(Yes = close saving configs/meta, the default; No = close; Cancel = stay).
Clean idle closes instantly.  Reuses :meth:`AppRunMixin._write_coefs` +
:meth:`AppMetadataMixin._write_metadata` verbatim — a write failure surfaces
via ``_surface_error`` and aborts the close.
"""

from __future__ import annotations

import logging
from tkinter import messagebox

from .._i18n import STRINGS as _S

_lf = logging.getLogger(__name__)


class AppCloseMixin:
    """``WM_DELETE_WINDOW`` guard: busy confirm, dirty save-choice, else instant close."""

    def _dirty_stems(self) -> list[str]:
        """Stems with unsaved coefs or metadata edits (same call pattern as ``_poll_dirty_tabs``)."""
        out = []
        for stem, cs in self._pages.items():
            try:
                dirty = bool(cs.is_dirty)
            except Exception:
                continue
            try:
                dm = getattr(cs, "is_metadata_dirty", False)
                dirty = dirty or (bool(dm()) if callable(dm) else bool(dm))
            except Exception:
                pass
            if dirty:
                out.append(stem)
        return out

    def _save_dirty_and_close(self, stems: list[str]) -> bool:
        """Write coefs + metadata for *stems*; True = written, safe to destroy."""
        try:
            for stem in stems:
                self._write_coefs(stem, self._pages[stem])
            self._write_metadata()
        except Exception as exc:
            _lf.exception("Close pre-write failed")
            self._surface_error(exc, _S.get("error.run", "Run: {p}"))
            return False
        return True

    def _on_close(self) -> None:
        """Root close: confirm while busy, save-choice while dirty, else destroy."""
        title = _S.get("dialog.close.title", "Close")
        if self.wk.busy:
            if messagebox.askyesno(title, _S.get("dialog.close_busy.text", ""), parent=self.root):
                self.root.destroy()
            return
        if stems := self._dirty_stems():
            # YES = close saving (default), NO = close, CANCEL/None = stay.
            ans = messagebox.askyesnocancel(
                title,
                _S.get("dialog.close_dirty.text", ""),
                parent=self.root,
                default=messagebox.YES,
            )
            if ans is None:
                return
            if ans and not self._save_dirty_and_close(stems):
                return
            self.root.destroy()
            return
        self.root.destroy()
