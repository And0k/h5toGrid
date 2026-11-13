"""Close guard: busy confirm (``askyesno``), dirty save-choice (``askyesnocancel``).

Native ``messagebox`` only: YES = close saving only the dirty kinds (default),
NO = close, CANCEL/None = stay.  The prompt groups tab names by what needs
saving (configs, metadata).  Clean idle closes instantly.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox
from types import SimpleNamespace

import pytest

from tcm_gui._i18n import STRINGS as _S
from tcm_gui.app.close import AppCloseMixin

_CONFIGS = _S.get("dialog.close_dirty.configs", "configs")
_METADATA = _S.get("dialog.close_dirty.metadata", "metadata")
_BOTH = _S.get("dialog.close_dirty.both", "configs and metadata")


def _group(kind: str, *names: str) -> str:
    return _S.get("dialog.close_dirty.group", "{kind}: {tabs}").format(
        kind=kind, tabs=_S.get("dialog.close_dirty.tabs_join", ", ").join(names)
    )


@pytest.fixture
def root():
    try:
        r = tk.Tk()
        r.withdraw()
    except tk.TclError:
        pytest.skip("no display")
        return
    yield r
    r.destroy()


def _ns(root, *, busy=False, config_dirty=(), metadata_dirty=(), write_fails=False):
    ns = SimpleNamespace()
    for name in ("_dirty_stems", "_save_dirty_and_close", "_on_close"):
        setattr(ns, name, getattr(AppCloseMixin, name).__get__(ns))
    ns.root = root
    ns.wk = SimpleNamespace(busy=busy)
    ns._pages = {
        stem: SimpleNamespace(is_dirty=stem in config_dirty, is_metadata_dirty=stem in metadata_dirty)
        for stem in sorted({*config_dirty, *metadata_dirty})
    }
    ns.destroyed = False
    orig_destroy = root.destroy
    root.destroy = lambda: setattr(ns, "destroyed", True)
    ns._restore_destroy = orig_destroy
    ns.writes = []
    ns._write_coefs = lambda s, cs: ns.writes.append(("coefs", s))
    ns._write_metadata = lambda: (
        (ns.writes.append(("meta",)), (_ for _ in ()).throw(RuntimeError("w")))[0]
        if write_fails
        else ns.writes.append(("meta",))
    )
    ns.errors = []
    ns._surface_error = lambda *a, **k: ns.errors.append(a)
    return ns


def _ask_capture(seen):
    def _ask(*a, **k):
        seen.update(k)
        seen["message"] = a[1] if len(a) > 1 else ""
        return True

    return _ask


def test_clean_idle_destroys(root, monkeypatch):
    """No busy, no dirty → instant destroy, no dialog."""
    ns = _ns(root)
    called = []
    monkeypatch.setattr(messagebox, "askyesno", lambda *a, **k: called.append(1) or True)
    monkeypatch.setattr(messagebox, "askyesnocancel", lambda *a, **k: called.append(1) or True)
    ns._on_close()
    assert ns.destroyed and called == []
    ns._restore_destroy()


def test_busy_yes_destroys(root, monkeypatch):
    """Busy + Yes → destroy; Busy + No → stay."""
    ns = _ns(root, busy=True)
    monkeypatch.setattr(messagebox, "askyesno", lambda *a, **k: True)
    ns._on_close()
    assert ns.destroyed
    ns.destroyed = False
    monkeypatch.setattr(messagebox, "askyesno", lambda *a, **k: False)
    ns._on_close()
    assert not ns.destroyed
    ns._restore_destroy()


@pytest.mark.parametrize(
    "kwargs, expected_writes, shown, hidden",
    [
        (
            {"config_dirty": {"a"}},
            {("coefs", "a")},
            (_group(_CONFIGS, "a"),),
            (_METADATA,),
        ),
        (
            {"metadata_dirty": {"a"}},
            {("meta",)},
            (_group(_METADATA, "a"),),
            (_CONFIGS,),
        ),
        (
            {"config_dirty": {"a"}, "metadata_dirty": {"a"}},
            {("coefs", "a"), ("meta",)},
            (_group(_BOTH, "a"),),
            (),
        ),
        (
            {"config_dirty": {"a", "b"}, "metadata_dirty": {"a", "b"}},
            {("coefs", "a"), ("coefs", "b"), ("meta",)},
            (_group(_BOTH, "a", "b"),),
            (),
        ),
        (
            {"config_dirty": {"a", "b"}, "metadata_dirty": {"b", "c"}},
            {("coefs", "a"), ("coefs", "b"), ("meta",)},
            (_group(_CONFIGS, "a", "b"), _group(_METADATA, "b", "c")),
            (),
        ),
    ],
    ids=["config-only", "metadata-only", "same-single", "same-many", "multiple-tabs"],
)
def test_dirty_yes_saves_only_dirty_kinds_and_names_tabs(
    root, monkeypatch, kwargs, expected_writes, shown, hidden
):
    """YES (default) writes only dirty kinds; identical kind sets compact to one group."""
    ns = _ns(root, **kwargs)
    seen = {}
    monkeypatch.setattr(messagebox, "askyesnocancel", _ask_capture(seen))
    ns._on_close()
    assert seen.get("default") == messagebox.YES  # saving is the default button
    assert set(ns.writes) == expected_writes
    assert all(part in seen["message"] for part in shown), (
        f"dialog must group affected tabs by kind: {seen['message']!r}"
    )
    assert all(part not in seen["message"] for part in hidden), (
        f"dialog must not mention clean kinds: {seen['message']!r}"
    )
    assert ns.destroyed
    ns._restore_destroy()


def test_dirty_no_destroys_without_save(root, monkeypatch):
    """Dirty + NO → destroy, no writes."""
    ns = _ns(root, config_dirty={"a"})
    monkeypatch.setattr(messagebox, "askyesnocancel", lambda *a, **k: False)
    ns._on_close()
    assert ns.writes == [] and ns.destroyed
    ns._restore_destroy()


def test_dirty_cancel_stays(root, monkeypatch):
    """Dirty + Cancel/None → no destroy, no writes."""
    ns = _ns(root, config_dirty={"a"})
    monkeypatch.setattr(messagebox, "askyesnocancel", lambda *a, **k: None)
    ns._on_close()
    assert not ns.destroyed and ns.writes == []
    ns._restore_destroy()


def test_dirty_save_failure_aborts(root, monkeypatch):
    """Write failure → error surfaced, window stays open."""
    ns = _ns(root, metadata_dirty={"a"}, write_fails=True)
    monkeypatch.setattr(messagebox, "askyesnocancel", lambda *a, **k: True)
    ns._on_close()
    assert ns.errors and not ns.destroyed
    ns._restore_destroy()


def test_dirty_stems_reads_both_flags():
    """``_dirty_stems`` calls the bound ``is_metadata_dirty`` (never stores it)."""
    ns = SimpleNamespace()
    ns._dirty_stems = AppCloseMixin._dirty_stems.__get__(ns)
    clean = SimpleNamespace(is_dirty=False, is_metadata_dirty=lambda: False)
    meta = SimpleNamespace(is_dirty=False, is_metadata_dirty=lambda: True)
    ns._pages = {"c": clean, "m": meta}
    assert ns._dirty_stems() == ["m"]
