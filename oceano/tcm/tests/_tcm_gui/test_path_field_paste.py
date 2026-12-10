"""Single-click paste on the PathField overlay opens the Entry editor.

tksheet's own paste binding only writes into a selected cell without
opening an editor; on a PathField that silently overwrites the path and
never commits via ``_notify``.  The PathField owns paste: a real Ctrl+V
opens the custom Entry editor and inserts the clipboard, matching the
double-click -> Ctrl+V path (Enter commits, Esc cancels).
"""

from __future__ import annotations

from contextlib import suppress
from tkinter import TclError

import pytest
import tkinter as tk

from tcm_gui._path_field import PathField

OLD = "D:/old_path"
PASTED = "D:/pasted_dir"


@pytest.fixture()
def field(_session_tk_root):
    if _session_tk_root is None:
        pytest.skip("Tk not available")
    f = PathField(_session_tk_root)
    f.pack(fill="x")
    f.set(OLD)
    _session_tk_root.update()
    yield f
    with suppress(TclError):
        f.destroy()


def _mouse_ev(mt, r=0, c=0):
    ev = tk.Event()
    ev.x = mt.col_positions[c] + 3
    ev.y = mt.row_positions[r] + 3
    ev.state = 0
    ev.num, ev.keycode = 1, "??"
    return ev


def _set_clipboard(root, text):
    root.clipboard_clear()
    root.clipboard_append(text)
    root.update()


def test_paste_binding_registered(field):
    """The PathField must bind ``<<Paste>>`` to its own handler (not tksheet's)."""
    mt = field.sh.MT
    binding = mt.bind("<<Paste>>")
    assert "_on_paste" in str(binding), f"PathField must route <<Paste>> to _on_paste - binding={binding!r}"
    # tksheet's physical paste sequences must be unbound (no silent cell overwrite).
    for seq in ("<Control-v>", "<Control-V>"):
        assert mt.bind(seq) in (None, ""), (
            f"physical paste sequence {seq!r} must be unbound - got {mt.bind(seq)!r}"
        )


@pytest.mark.clipboard
def test_single_click_paste_opens_entry_and_inserts(field):
    """A single click followed by Ctrl+V opens the Entry and inserts the clipboard."""
    root = field.master
    mt = field.sh.MT
    mt.b1_press(_mouse_ev(mt))
    root.update()
    _set_clipboard(root, PASTED)
    result = field._on_paste()
    root.update()
    assert result == "break", f"_on_paste must return 'break' - got {result!r}"
    assert field._editing is True, "paste did not open the editor"
    assert field._entry is not None, "paste did not create an Entry"
    assert field._entry.get() == OLD + PASTED, (
        f"Entry should contain old value + pasted text - "
        f"expected={OLD + PASTED!r}, actual={field._entry.get()!r}"
    )
    commits: list[str] = []
    field._on_commit = commits.append
    field._commit_entry()
    root.update()
    assert commits == [OLD + PASTED], f"commit must notify the pasted value once - {commits!r}"


@pytest.mark.clipboard
def test_paste_over_placeholder(field):
    """Pasting into an empty (placeholder) field yields an Entry with only the pasted text."""
    root = field.master
    mt = field.sh.MT
    field.set("")
    root.update()
    mt.b1_press(_mouse_ev(mt))
    root.update()
    _set_clipboard(root, PASTED)
    field._on_paste()
    root.update()
    assert field._entry is not None, "paste did not create an Entry"
    assert field._entry.get() == PASTED, (
        f"placeholder field paste should contain only the pasted text - "
        f"expected={PASTED!r}, actual={field._entry.get()!r}"
    )


@pytest.mark.clipboard
def test_paste_escape_cancels_without_notify(field):
    """Esc after a paste must restore the original value and not notify."""
    root = field.master
    mt = field.sh.MT
    mt.b1_press(_mouse_ev(mt))
    root.update()
    _set_clipboard(root, PASTED)
    field._on_paste()
    root.update()
    commits: list[str] = []
    field._on_commit = commits.append
    field.cancel_edit()
    root.update()
    assert commits == [], f"Esc-cancelled paste must not notify - {commits!r}"
    assert field.get() == OLD, (
        f"Esc-cancelled paste must restore original value - expected={OLD!r}, actual={field.get()!r}"
    )
    assert field._entry is None, "Entry must be destroyed after cancel"


@pytest.mark.clipboard
def test_paste_does_not_overwrite_cell_before_commit(field):
    """Paste must not mutate the underlying cell before commit."""
    root = field.master
    mt = field.sh.MT
    mt.b1_press(_mouse_ev(mt))
    root.update()
    _set_clipboard(root, PASTED)
    field._on_paste()
    root.update()
    assert field.get() == OLD, (
        f"underlying cell must stay unchanged until commit - expected={OLD!r}, actual={field.get()!r}"
    )
    if field._entry is not None:
        field.cancel_edit()
        root.update()
