"""Stage-tree hover trigger: full-height rail column union with the Run/Pause button.

The rail progress column triggers at every vertical position; the only
keep-alive outside the triggers is the tree widget's own area.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from tcm_gui.app import App


class _Widget:
    """Minimal live geometry stand-in for Tk widgets."""

    def __init__(self, x: int, y: int, w: int, h: int, mapped: bool = True) -> None:
        self._x, self._y, self._w, self._h, self._mapped = x, y, w, h, mapped

    def winfo_rootx(self) -> int:
        return self._x

    def winfo_rooty(self) -> int:
        return self._y

    def winfo_width(self) -> int:
        return self._w

    def winfo_height(self) -> int:
        return self._h

    def winfo_ismapped(self) -> bool:
        return self._mapped


class _Rail(_Widget):
    """Rail stand-in with per-tab vertical cells for progress-column hover."""

    def __init__(self, x: int, y: int, w: int, h: int, cells: list[tuple[str, int, int]]) -> None:
        super().__init__(x, y, w, h)
        self._cells = cells

    def _at(self, y: int) -> str | None:
        return next((name for name, y0, y1 in self._cells if y0 <= y < y1), None)


class _Tree(_Widget):
    """Shown/hidden state via ``place_info`` like the real widget."""

    def __init__(self, shown: bool) -> None:
        super().__init__(0, 300, 200, 120)
        self._shown = shown

    def place_info(self) -> dict:
        return {"x": 0, "y": 300} if self._shown else {}


class _Root:
    """Record scheduled/cancelled Tk jobs."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def after(self, ms: int, fn) -> str:
        self.calls.append(("after", ms, fn))
        return f"job{len(self.calls)}"

    def after_cancel(self, job: str) -> None:
        self.calls.append(("cancel", job))

    def after_idle(self, fn) -> None:
        self.calls.append(("idle", fn))

    def winfo_pointerxy(self) -> tuple[int, int]:
        return (610, 610)


def _app(shown: bool = False) -> SimpleNamespace:
    """Minimal App host with the rail/log rect and Run button geometry."""
    ns = type("NS", (), {"_stage_tree_shown": App._stage_tree_shown})()
    ns.root = _Root()
    ns._rail = _Widget(100, 0, 20, 500)
    ns._log = _Widget(100, 100, 400, 300)
    ns._run_btn = _Widget(600, 600, 90, 30)
    ns._stage_tree = _Tree(shown)
    ns._stage_tree_show_job = None
    ns._stage_tree_hide_job = None
    ns._log_status_fade_ms = 600
    ns._yaml_paths = {"i90": Path("i90.yaml")}
    ns._pointer_widget = lambda: None
    ns._within = App._within
    ns._stage_tree_trigger_rect = App._stage_tree_trigger_rect.__get__(ns)
    ns._stage_tree_trigger_rects = App._stage_tree_trigger_rects.__get__(ns)
    ns._in_rect = App._in_rect
    ns._pointer_in_rects = App._pointer_in_rects.__get__(ns)
    ns._on_stage_tree_motion = App._on_stage_tree_motion.__get__(ns)
    ns._cancel_stage_tree_job = App._cancel_stage_tree_job.__get__(ns)
    ns._show_stage_tree_delayed = lambda: ns.root.calls.append(("show",))
    ns._hide_stage_tree_delayed = lambda: ns.root.calls.append(("hide",))
    return ns


def _motion(x: int, y: int) -> SimpleNamespace:
    return SimpleNamespace(x_root=x, y_root=y)


def test_trigger_rects_include_run_button():
    """Both the full rail progress column and the Run button are hover triggers."""
    ns = _app()

    rects = ns._stage_tree_trigger_rects()

    assert len(rects) == 2, f"expected rail/log + Run button rects - {rects!r}"
    assert ns._pointer_in_rects(610, 610), "the Run button must be inside a trigger"
    assert ns._pointer_in_rects(105, 200), "the rail progress column must stay a trigger"


def test_rail_trigger_spans_full_rail_height():
    """The progress column triggers above and below the log panel too."""
    ns = _app()

    assert ns._pointer_in_rects(105, 20), "rail must trigger above the log panel"
    assert ns._pointer_in_rects(105, 480), "rail must trigger below the log panel"


def test_motion_over_run_arms_show():
    """Moving over Run/Pause schedules the same delayed show."""
    ns = _app()

    ns._on_stage_tree_motion(_motion(610, 610))

    assert ("after", 600, ns._show_stage_tree_delayed) in ns.root.calls, (
        f"Run-button motion must arm the delayed show - {ns.root.calls!r}"
    )


def test_tab_column_is_not_a_hover_trigger():
    """The tab column only acts on click; hover never arms the tree."""
    ns = _app()
    ns._rail = _Widget(100, 0, 40, 500)  # progress column ends near x=112–116

    ns._on_stage_tree_motion(_motion(125, 50))  # tab column, outside the progress strip

    assert not any(call[0] == "after" and call[2] == ns._show_stage_tree_delayed for call in ns.root.calls), (
        f"tab-column hover must not arm the tree - {ns.root.calls!r}"
    )


def test_progress_hover_targets_its_own_config():
    """Each progress segment names its tab as the tree target."""
    ns = _app()
    ns._rail = _Rail(100, 0, 40, 500, [("i90", 0, 250), ("i67", 250, 500)])

    ns._on_stage_tree_motion(_motion(105, 300))  # i67 progress segment

    assert ns._stage_tree_hover_stem == "i67", (
        f"progress hover must target the segment's config - {ns._stage_tree_hover_stem!r}"
    )
    assert ("after", 600, ns._show_stage_tree_delayed) in ns.root.calls, (
        f"hidden-tree progress hover must arm the delayed show - {ns.root.calls!r}"
    )


def test_progress_hover_switches_a_visible_tree_immediately():
    """Moving along the bar swaps an already-visible tree to the next config."""
    ns = _app(shown=True)
    ns._rail = _Rail(100, 0, 40, 500, [("i90", 0, 250), ("i67", 250, 500)])
    ns._stage_tree_pcid = "i90"
    ns._pcid_of = lambda stem: str(stem)
    ns.show_calls: list[str | None] = []
    ns._show_stage_tree = lambda stem=None: ns.show_calls.append(stem)

    ns._on_stage_tree_motion(_motion(105, 300))  # i67 segment, tree currently i90

    assert ns.show_calls == ["i67"], f"visible tree must switch to the hovered segment - {ns.show_calls!r}"


def test_shown_tree_stays_over_run():
    """A visible tree is not hidden while the pointer rests on Run/Pause."""
    ns = _app(shown=True)
    ns._stage_tree_hide_job = "pending-hide"

    ns._on_stage_tree_motion(_motion(610, 610))

    assert ("cancel", "pending-hide") in ns.root.calls, f"hide job must be cancelled - {ns.root.calls!r}"
    assert not any(call[0] == "after" and call[2] == ns._hide_stage_tree_delayed for call in ns.root.calls), (
        f"no hide may be scheduled over a trigger - {ns.root.calls!r}"
    )


def test_run_hover_returns_visible_tree_to_selected_target():
    """Leaving the progress bar for Run/Pause restores the selected-tab target."""
    ns = _app(shown=True)
    ns._stage_tree_pcid = "i67"
    ns._current = "i90"
    ns._run_active = False
    ns._pcid_of = lambda stem: str(stem)
    ns.show_calls: list[tuple] = []
    ns._show_stage_tree = lambda *a: ns.show_calls.append(a)

    ns._on_stage_tree_motion(_motion(610, 610))

    assert ns.show_calls == [()], f"Run hover must remap to the selected config - {ns.show_calls!r}"


def test_shown_tree_stays_over_tree_area():
    """The tree's own area is a keep-alive even away from every trigger."""
    ns = _app(shown=True)
    ns._stage_tree_hide_job = "pending-hide"

    ns._on_stage_tree_motion(_motion(50, 350))  # inside the tree bbox (0,300)-(200,420)

    assert ("cancel", "pending-hide") in ns.root.calls, f"hide job must be cancelled - {ns.root.calls!r}"
    assert not any(call[0] == "after" and call[2] == ns._hide_stage_tree_delayed for call in ns.root.calls), (
        f"no hide may be scheduled over the tree - {ns.root.calls!r}"
    )


def test_motion_between_trigger_and_tree_schedules_hide():
    """Only triggers and the tree keep the tree alive; the gap is off-region."""
    ns = _app(shown=True)

    ns._on_stage_tree_motion(_motion(300, 250))  # right of the rail, above the tree

    assert ("after", 600, ns._hide_stage_tree_delayed) in ns.root.calls, (
        f"the gap between trigger and tree must hide - {ns.root.calls!r}"
    )


def test_motion_outside_all_triggers_schedules_hide():
    """Leaving every trigger (and the tree) schedules the delayed hide."""
    ns = _app(shown=True)

    ns._on_stage_tree_motion(_motion(900, 900))

    assert ("after", 600, ns._hide_stage_tree_delayed) in ns.root.calls, (
        f"motion outside all triggers must schedule hide - {ns.root.calls!r}"
    )
