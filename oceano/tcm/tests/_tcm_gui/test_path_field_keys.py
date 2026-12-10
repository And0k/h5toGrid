"""Keyboard commands on the PathField overlay must stay commit-gated.

tksheet binds Delete / Ctrl+X straight to cell mutation: on a PathField
that blanks the displayed path without ever calling ``_notify`` - the app
keeps scanning the old path while the field shows nothing, and no undo
records the divergence.  The Entry overlay owns every mutation instead:
Delete / Cut open it with the whole path selected, Enter commits (rescan),
Esc restores.  Mirrors ``test_path_field_paste.py`` for paste.
"""

from __future__ import annotations

from contextlib import suppress
from tkinter import TclError

import pytest

from tcm_gui._path_field import PathField

OLD = "D:/old_path"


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


def _open_editor(field):
    """Edit key with the cell selected → Entry open, whole path selected."""
    field.sh.MT.select_cell(0, 0)
    field.sh.MT.focus_set()
    ret = field._on_edit_key()
    field.master.update()
    return ret


def test_delete_cut_bindings_registered(field):
    """Delete / Ctrl+X route to ``_on_edit_key``; tksheet's mutators are unbound."""
    mt = field.sh.MT
    assert "_on_edit_key" in str(mt.bind("<Delete>")), (
        f"Delete must open the Entry editor - binding={mt.bind('<Delete>')!r}"
    )
    assert mt.event_linker["<<Delete>>"] == field._on_edit_key
    assert mt.event_linker["<<Cut>>"] == field._on_edit_key
    for seq in ("<Control-x>", "<Control-X>"):
        assert mt.bind(seq) in (None, ""), (
            f"tksheet cut sequence {seq!r} must be unbound - got {mt.bind(seq)!r}"
        )


def test_undo_redo_unbound(field):
    """tksheet undo would revert the displayed path without a rescan - keep it off."""
    mt = field.sh.MT
    for seq in ("<Control-z>", "<Control-Z>"):
        assert mt.bind(seq) in (None, ""), f"undo sequence {seq!r} must be unbound - got {mt.bind(seq)!r}"
    assert "<<Undo>>" not in mt.event_linker and "<<Redo>>" not in mt.event_linker


@pytest.mark.parametrize("key", ["delete", "cut"])
def test_edit_key_opens_entry_without_clearing_cell(field, key):
    """The underlying cell must keep its value until an Entry commit."""
    commits: list[str] = []
    field._on_commit = commits.append
    ret = _open_editor(field)
    assert ret == "break"
    assert field._entry is not None, f"{key} did not open the Entry editor"
    assert field.get() == OLD, f"{key} must not mutate the cell before commit - got {field.get()!r}"
    assert commits == [], f"{key} must not notify before commit - {commits!r}"
    assert field._entry.selection_get() == OLD, (
        f"{key} should select the whole path for replacement - got {field._entry.selection_get()!r}"
    )


def test_edit_key_while_editing_is_native(field):
    """A second key press belongs to the open Entry (its own delete/cut)."""
    _open_editor(field)
    entry = field._entry
    entry.icursor(0)
    assert field._on_edit_key() is None, "open editor must own the key natively"
    field.cancel_edit()
    field.master.update()


def test_edit_key_commit_notifies(field):
    """Typing over the selection and committing rescans exactly once."""
    commits: list[str] = []
    field._on_commit = commits.append
    _open_editor(field)
    field._entry.delete(0, "end")  # what typing over the selection does
    field._entry.insert(0, "D:/new_path")
    field._commit_entry()
    field.master.update()
    assert field.get() == "D:/new_path"
    assert commits == ["D:/new_path"], f"commit must notify the new path once - {commits!r}"
