"""Close guard (``WM_DELETE_WINDOW``) for :class:`tcm_gui.app.App` — mixin.

Native ``messagebox`` only (no custom ``Toplevel``): busy → ``askyesno``
(Close/Cancel); dirty → ``askyesnocancel`` with ``default=messagebox.YES``
(Yes = close saving only what is dirty — configs and/or metadata, the default;
No = close; Cancel = stay). Clean idle closes instantly.  Reuses
:meth:`AppRunMixin._write_coefs` + :meth:`AppMetadataMixin._write_metadata`
verbatim — a write failure surfaces via ``_surface_error`` and aborts the close.

Dirty state is resolved once per tab into ``(stem, config_dirty, metadata_dirty)``
so the dialog can name exactly the tabs it will persist and the save path can
skip the other kind.
"""

from __future__ import annotations

import logging
from tkinter import messagebox

from .._i18n import STRINGS as _S
from ..results import DirtyTab

_lf = logging.getLogger(__name__)


def dirty_flags(cs) -> tuple[bool, bool]:
    """``(config_dirty, metadata_dirty)`` for one page, tolerant of test doubles.

    Shared by the close guard, post-Run reload and lazy fill: every consumer
    must see the same verdict so an edit is never discarded by one path after
    another path already treated it as dirty.
    """
    try:
        config_dirty = bool(cs.is_dirty)
    except Exception:
        config_dirty = False
    try:
        dm = getattr(cs, "is_metadata_dirty", False)
        metadata_dirty = bool(dm()) if callable(dm) else bool(dm)
    except Exception:
        metadata_dirty = False
    return config_dirty, metadata_dirty


def _dirty_tabs_of(pages) -> list[DirtyTab]:
    """``(stem, config_dirty, metadata_dirty)`` for every page needing persistence."""
    tabs = []
    for stem, cs in (pages or {}).items():
        if any(flags := dirty_flags(cs)):
            tabs.append(DirtyTab(stem, *flags))
    return tabs


def _describe_dirty_tabs(tabs: list[DirtyTab]) -> str:
    """Group dirty tabs by what needs saving, compacting identical kind sets.

    Identical config and metadata tab sets render once as
    ``configs and metadata: a, b`` instead of two duplicate groups.
    """
    group_fmt = _S.get("dialog.close_dirty.group", "{kind}: {tabs}")
    group_join = _S.get("dialog.close_dirty.group_join", "\n")
    tabs_join = _S.get("dialog.close_dirty.tabs_join", ", ")
    config_names = [tab.stem for tab in tabs if tab.config]
    metadata_names = [tab.stem for tab in tabs if tab.metadata]

    def _group(label_key: str, default: str, names: list[str]) -> str:
        return group_fmt.format(kind=_S.get(label_key, default), tabs=tabs_join.join(names))

    if config_names and config_names == metadata_names:
        return _group("dialog.close_dirty.both", "configs and metadata", config_names)
    groups = [
        _group(label_key, default, names)
        for label_key, default, names in (
            ("dialog.close_dirty.configs", "configs", config_names),
            ("dialog.close_dirty.metadata", "metadata", metadata_names),
        )
        if names
    ]
    return group_join.join(groups)


class AppCloseMixin:
    """``WM_DELETE_WINDOW`` guard: busy confirm, dirty save-choice, else instant close."""

    def _dirty_kinds(self) -> tuple[bool, bool]:
        """Whether closing needs to persist config edits and/or metadata edits."""

        tabs = _dirty_tabs_of(getattr(self, "_pages", {}))
        return any(tab.config for tab in tabs), any(tab.metadata for tab in tabs)

    def _dirty_stems(self) -> list[str]:
        """Stems with unsaved coefs or metadata edits (same call pattern as ``_poll_dirty_tabs``)."""
        return [tab.stem for tab in _dirty_tabs_of(getattr(self, "_pages", {}))]

    def _save_dirty_and_close(self, stems: list[str]) -> bool:
        """Persist only what is actually dirty (configs and/or metadata); True = written."""
        tabs = _dirty_tabs_of(getattr(self, "_pages", {}))
        config_stems = {tab.stem for tab in tabs if tab.config}
        try:
            for stem in stems or []:
                if stem in config_stems:
                    self._write_coefs(stem, self._pages[stem])
            if any(tab.metadata for tab in tabs):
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
        if tabs := _dirty_tabs_of(getattr(self, "_pages", {})):
            text = _S.get(
                "dialog.close_dirty.text",
                "Unsaved changes will be lost. Save before closing?\n\n{items}",
            ).format(items=_describe_dirty_tabs(tabs))
            # YES = close saving (default), NO = close, CANCEL/None = stay.
            ans = messagebox.askyesnocancel(
                title,
                text,
                parent=self.root,
                default=messagebox.YES,
            )
            if ans is None:
                return
            if ans and not self._save_dirty_and_close([tab.stem for tab in tabs]):
                return
            self.root.destroy()
            return
        self.root.destroy()
