"""Close guard: busy confirm (``askyesno``), dirty save-choice (``askyesnocancel``).

Native ``messagebox`` only: YES = close saving configs/meta (default),
NO = close, CANCEL/None = stay.  Clean idle closes instantly.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox
from types import SimpleNamespace

import pytest

from tcm_gui.app.close import AppCloseMixin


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


def _ns(root, *, busy=False, dirty=(), write_fails=False):
    ns = SimpleNamespace()
    for name in ("_dirty_stems", "_save_dirty_and_close", "_on_close"):
        setattr(ns, name, getattr(AppCloseMixin, name).__get__(ns))
    ns.root = root
    ns.wk = SimpleNamespace(busy=busy)
    pages = {}
    for stem in dirty:
        pages[stem] = SimpleNamespace(is_dirty=True)
    ns._pages = pages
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


def test_dirty_yes_saves_then_destroys(root, monkeypatch):
    """Dirty + YES (default) → writes coefs + meta, then destroy."""
    ns = _ns(root, dirty=["a"])
    seen = {}

    def _ask(*a, **k):
        seen.update(k)
        return True

    monkeypatch.setattr(messagebox, "askyesnocancel", _ask)
    ns._on_close()
    assert seen.get("default") == messagebox.YES  # saving is the default button
    assert ("coefs", "a") in ns.writes and ("meta",) in ns.writes
    assert ns.destroyed
    ns._restore_destroy()


def test_dirty_no_destroys_without_save(root, monkeypatch):
    """Dirty + NO → destroy, no writes."""
    ns = _ns(root, dirty=["a"])
    monkeypatch.setattr(messagebox, "askyesnocancel", lambda *a, **k: False)
    ns._on_close()
    assert ns.writes == [] and ns.destroyed
    ns._restore_destroy()


def test_dirty_cancel_stays(root, monkeypatch):
    """Dirty + Cancel/None → no destroy, no writes."""
    ns = _ns(root, dirty=["a"])
    for ans in (None,):
        monkeypatch.setattr(messagebox, "askyesnocancel", lambda *a, **k: ans)
        ns.destroyed = False
        ns.writes.clear()
        ns._on_close()
        assert not ns.destroyed and ns.writes == []
    ns._restore_destroy()


def test_dirty_save_failure_aborts(root, monkeypatch):
    """Write failure → error surfaced, window stays open."""
    ns = _ns(root, dirty=["a"], write_fails=True)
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
