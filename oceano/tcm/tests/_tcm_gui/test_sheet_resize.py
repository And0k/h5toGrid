"""CellBoundaryColumnResize — hit-testing + drag lifecycle (tcm_gui/sheet/resize.py).

All geometry/mouse behavior is exercised with fakes (no Tk interpreter):
the class only needs ``sheet.MT`` bindings, ``get_column_widths``,
``column_width`` getter/setter, ``deselect`` and ``refresh``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tcm_gui.sheet.resize import _RESIZE_ZONE, _safe_select, CellBoundaryColumnResize


def _rig(widths=(60, 120, 90), cells={(0, 1)}, on_complete=None):
    """(resizer, sheet, mt, calls): widths → canvas positions [0, 60, 180, 270]."""
    calls = []
    pos = [0]
    for w in widths:
        pos.append(pos[-1] + w)
    mt = SimpleNamespace(
        bind=lambda *a, **k: calls.append(("bind", a[0])),
        canvasx=lambda x: x,
        configure=lambda **kw: calls.append(("cursor", kw.get("cursor"))),
    )
    state = {"widths": {i: w for i, w in enumerate(widths)}}
    sheet = SimpleNamespace(
        MT=mt,
        get_column_widths=lambda canvas_positions=False: list(pos),
        column_width=lambda c, width=None: (
            calls.append(("set", c, width)) or state["widths"].__setitem__(c, width)
            if width is not None
            else state["widths"][c]
        ),
        deselect=lambda: calls.append(("deselect",)),
        refresh=lambda *a, **k: calls.append(("refresh",)),
    )
    return CellBoundaryColumnResize(sheet, resize_cells=set(cells), on_complete=on_complete), sheet, mt, calls


def _ev(x, y=5):
    return SimpleNamespace(x=x, y=y)


class TestSafeSelect:
    def test_swallows_stale_row(self):
        """IndexError from a stale row never propagates."""

        class _Bad:
            def select_cell(self, r, c):
                raise IndexError("stale")

        _safe_select(_Bad(), 99, 0)

    def test_forwards_call(self):
        seen = []

        class _Ok:
            def select_cell(self, r, c):
                seen.append((r, c))

        _safe_select(_Ok(), 2, 3)
        assert seen == [(2, 3)]


class TestBoundaryHit:
    def test_hit_inside_zone(self):
        """positions [0,60,180,270]: cell (0,1) arms boundary x=180."""
        rz, *_ = _rig()
        assert rz._boundary_col_at(180, 5) == 1
        assert rz._boundary_col_at(180 + _RESIZE_ZONE, 5) == 1
        assert rz._boundary_col_at(180 - _RESIZE_ZONE, 5) == 1

    def test_miss_outside_zone(self):
        rz, *_ = _rig()
        assert rz._boundary_col_at(100, 5) is None
        assert rz._boundary_col_at(180 + _RESIZE_ZONE + 1, 5) is None

    def test_no_cells_never_hits(self):
        rz, *_ = _rig(cells=set())
        assert rz._boundary_col_at(180, 5) is None

    def test_out_of_range_column_clipped(self):
        """A cell past the last position has no boundary (c+1 guard)."""
        rz, *_ = _rig(widths=(60,), cells={(0, 1)})
        assert rz._boundary_col_at(60, 5) is None

    def test_single_column_right_edge_hits(self):
        """The last column's own right edge stays resizable."""
        rz, *_ = _rig(widths=(60,), cells={(0, 0)})
        assert rz._boundary_col_at(60, 5) == 0

    def test_row_independent(self):
        """Any row with data in the column arms the boundary (y ignored)."""
        rz, *_ = _rig(cells={(7, 1)})
        assert rz._boundary_col_at(180, 999) == 1


class TestDragLifecycle:
    def test_press_drag_release(self):
        """Press arms the column, drag resizes by dx, release completes."""
        done = []
        rz, _sheet, _mt, calls = _rig(on_complete=lambda: done.append(True))
        assert rz._on_press(_ev(180)) == "break"
        assert (rz._col, rz._x0, rz._w0) == (1, 180, 120)
        assert rz._on_drag(_ev(200)) == "break"
        assert ("set", 1, 140) in calls and ("refresh",) in calls
        assert rz._on_release(_ev(200)) == "break"
        assert (rz._col, rz._x0, rz._w0) == (None, None, None)
        assert done == [True]

    def test_press_miss_noop(self):
        rz, *_ = _rig()
        assert rz._on_press(_ev(100)) is None
        assert rz._col is None

    def test_drag_release_without_press_noop(self):
        rz, *_ = _rig()
        assert rz._on_drag(_ev(200)) is None
        assert rz._on_release(_ev(200)) is None

    def test_motion_while_dragging_ignores_cursor(self):
        """Cursor follows the drag, not hover hit-testing."""
        rz, _sheet, _mt, calls = _rig()
        rz._on_press(_ev(180))
        n = len(calls)
        rz._on_motion(_ev(100))
        assert len(calls) == n


class TestCursor:
    def test_motion_toggles_cursor(self):
        rz, _sheet, _mt, calls = _rig()
        rz._on_motion(_ev(180))
        assert ("cursor", "sb_h_double_arrow") in calls
        rz._on_motion(_ev(100))
        assert ("cursor", "") in calls

    def test_set_idempotent(self):
        """Repeated hits configure the cursor once."""
        rz, _sheet, _mt, calls = _rig()
        rz._on_motion(_ev(180))
        rz._on_motion(_ev(181))
        assert [c for c in calls if c[0] == "cursor"] == [("cursor", "sb_h_double_arrow")]

    def test_set_resize_cells_resets(self):
        rz, _sheet, _mt, calls = _rig()
        rz._on_motion(_ev(180))
        rz.set_resize_cells(set())
        assert ("cursor", "") in calls
        assert rz.resize_cells == set()
        assert rz._boundary_col_at(180, 5) is None

    def test_binds_all_gestures(self):
        _rz, _sheet, _mt, calls = _rig()
        bound = {c[1] for c in calls if c[0] == "bind"}
        assert {"<Motion>", "<Leave>", "<ButtonPress-1>", "<B1-Motion>", "<ButtonRelease-1>"} <= bound


class TestLeave:
    def test_leave_resets_cursor(self):
        rz, _sheet, _mt, calls = _rig()
        rz._on_motion(_ev(180))
        rz._on_leave(_ev(0))
        assert ("cursor", "") in calls

    def test_leave_during_drag_keeps_cursor(self):
        rz, *_ = _rig()
        rz._on_press(_ev(180))
        rz._on_leave(_ev(0))  # must not reset mid-drag
        assert rz._cursor_on is True
