"""``ConfigSheet.is_dirty`` — revision-guarded O(1) fast path around the snapshot.

Style: real ``ConfigSheet`` on the session Tk root (``conftest._session_tk_root``),
no mocked sheet — the guard lives in the tksheet write path itself.

Reference: ``tcm_gui/sheet/__init__.py`` (``_install_write_tracking``, ``is_dirty``),
``docs/project_developer_guide/GUI/sheet.md#dirty-tracking-and-undo`` (why a write-path guard).
"""

from __future__ import annotations

import pytest


@pytest.fixture
def clean_sheet(_session_tk_root):
    """Snapshotted single-row sheet → the clean baseline every test edits from.

    The row is built through the real tksheet tree so ``_data_snapshot`` reads
    actual cell values (it resolves rows via ``sh.item(iid)``), and the tksheet
    iid is the one the tree handed back — a hardcoded literal would silently
    skip the row and yield an empty snapshot.
    """
    if _session_tk_root is None:
        pytest.skip("Tk not available")
    from tcm_gui.sheet import ConfigSheet

    cs = ConfigSheet(_session_tk_root)
    cs._nv = 2
    iid = cs.sh.insert(parent="", text="dt_from_utc", values=["0", ""])
    cs._meta = {iid: {"path": "input.dt_from_utc", "max_col": 1, "label": "dt_from_utc"}}
    cs._rebuild_row_caches()
    cs._take_snapshot()  # baseline == current data → clean
    try:
        yield cs
    finally:
        cs.sh.destroy()


def test_fast_path_wins_when_untouched(clean_sheet, monkeypatch):
    """Revision unchanged → no snapshot re-read at all (the O(1) win)."""
    calls = {"n": 0}
    real = clean_sheet._data_snapshot

    def counted(_self):
        calls["n"] += 1
        return real()

    monkeypatch.setattr(type(clean_sheet), "_data_snapshot", counted)
    assert clean_sheet.is_dirty is False
    assert clean_sheet.is_dirty is False
    assert calls["n"] == 0, f"snapshot re-read on the clean fast path: {calls['n']}"


def test_direct_write_marks_dirty(clean_sheet):
    """A direct ``sh.set_cell_data`` (no edit event) must flip the verdict."""
    clean_sheet.sh.set_cell_data(0, 0, "5", redraw=False)
    assert clean_sheet.is_dirty is True


def test_identical_write_keeps_fast_path(clean_sheet):
    """Rewriting the same value is not a change → revision (and verdict) intact."""
    before = clean_sheet._rev
    clean_sheet.sh.set_cell_data(0, 0, "0", redraw=False)  # same value as loaded
    assert clean_sheet._rev == before, "no-op write bumped the revision"
    assert clean_sheet.is_dirty is False


def test_revert_rearms_fast_path(clean_sheet):
    """Edit → revert re-arms the guard instead of re-reading every poll."""
    clean_sheet.sh.set_cell_data(0, 0, "5", redraw=False)
    assert clean_sheet.is_dirty is True
    clean_sheet.sh.set_cell_data(0, 0, "0", redraw=False)  # back to the snapshot value
    assert clean_sheet.is_dirty is False
    assert clean_sheet._snap_rev == clean_sheet._rev, "re-armed guard must record the equal revision"


def test_native_undo_marks_dirty(clean_sheet):
    """Native undo stack replay writes through the wrapper → dirty again."""
    clean_sheet.sh.MT.set_cell_data_undo(0, 0, value="7")  # real undo-stack push
    clean_sheet._take_snapshot()  # "saved" with the edited value
    assert clean_sheet.is_dirty is False
    clean_sheet.sh.MT.undo()  # replay back to "0"
    assert clean_sheet.is_dirty is True, "native undo must not stay on the clean fast path"


def test_metadata_only_edit_stays_coef_clean(clean_sheet):
    """A metadata row write bumps the revision but must not report coefs dirty."""
    iid = clean_sheet.sh.insert(parent="", text="time_st", values=["", ""])
    clean_sheet._meta[iid] = {"path": "metadata.time_st", "max_col": 1, "is_metadata": True}
    clean_sheet._rebuild_row_caches()
    clean_sheet._take_snapshot()
    clean_sheet.sh.set_cell_data(clean_sheet._internal_row(iid), 0, "2026-01-01T00:00:00")
    assert clean_sheet.is_dirty is False, "metadata edits are tracked by is_metadata_dirty, not is_dirty"
