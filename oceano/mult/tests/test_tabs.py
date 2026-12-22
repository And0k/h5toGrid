"""Tab state: select / mute / remove / progress — pure mappings, no browser."""

from __future__ import annotations

import pytest

from mult import tabs
from mult.tabs import TabState


def _three() -> list[TabState]:
    return [TabState(stem=s) for s in ("a", "b", "c")]


def test_select_marks_one_and_unknown_stem_keeps_the_old_page() -> None:
    picked = tabs.select(_three(), "b")
    assert [t.selected for t in picked] == [False, True, False]
    assert tabs.select(picked, "ghost") == picked  # pane must not clear on a miss


def test_remove_selected_advances_to_the_next_survivor() -> None:
    kept = tabs.remove(tabs.select(_three(), "b"), "b")
    assert [t.stem for t in kept] == ["a", "c"]
    assert kept[0].selected  # Tk: _remove_tab → _select_tab(nxt)


def test_mute_is_a_flag_and_run_stems_exclude_muted_in_order() -> None:
    muted = tabs.set_muted(_three(), "b", True)
    assert tabs.run_stems(muted) == ["a", "c"]
    assert tabs.run_stems(_three()) == ["a", "b", "c"]  # unmuted keeps order
    assert tabs.run_stems(tabs.set_muted(muted, "b", False)) == ["a", "b", "c"]


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        pytest.param({}, "s1", id="plain"),
        pytest.param({"dirty_cfg": True}, "●s1", id="config-dirty"),
        pytest.param({"dirty_meta": True}, "◐s1", id="metadata-dirty"),
        pytest.param({"dirty_cfg": True, "dirty_meta": True}, "●◐s1", id="both-dirty"),
        pytest.param({"muted": True}, "s1 ⏸", id="muted"),
        pytest.param({"state": "running", "frac": 0.0}, f"{'▱' * 6} s1", id="running-empty"),
        pytest.param({"state": "running", "frac": 0.5}, f"{'▰' * 3}{'▱' * 3} s1", id="running-half"),
        pytest.param({"state": "done", "frac": 1.0}, f"{'▰' * 6} s1", id="done"),
        pytest.param({"state": "error", "frac": 0.0}, f"{'▱' * 6} s1", id="error"),
        pytest.param(
            {"state": "done", "frac": 1.0, "dirty_cfg": True, "muted": True},
            f"●{'▰' * 6} s1 ⏸",
            id="everything-at-once",
        ),
    ],
)
def test_the_row_label_for_representative_states(kwargs: dict, expected: str) -> None:
    """The rail cell as text: dirty dots, then the fill, then the stem, then the mute mark."""
    assert TabState(stem="s1", **kwargs).label == expected


@pytest.mark.parametrize(
    ("kwargs", "expected_frac"),
    [
        pytest.param({}, 0.0, id="pending"),
        pytest.param({"state": "running", "frac": 0.25}, 0.25, id="quarter"),
        pytest.param({"state": "done", "frac": 1.0}, 1.0, id="full"),
    ],
)
def test_the_fill_tracks_the_fraction(kwargs: dict, expected_frac: float) -> None:
    assert TabState(stem="s1", **kwargs).frac == expected_frac


def test_an_untouched_row_shows_no_fill() -> None:
    """`pending` means the bank never ran — a 0 % fill on every fresh row is noise."""
    assert TabState(stem="s1").label == "s1"


def test_the_fill_is_block_glyphs_from_the_fraction() -> None:
    half = TabState(stem="s1", state="running", frac=0.5)
    assert half.label == f"{'▰' * 3}{'▱' * 3} s1"
    assert TabState(stem="s1", state="done", frac=1.0).label == f"{'▰' * 6} s1"
    assert TabState(stem="s1", state="error", frac=0.0).label == f"{'▱' * 6} s1"  # a row that failed


def test_progress_moved_is_false_until_the_bank_says_something() -> None:
    """The 300 ms tick must not repaint a table whose rows have not changed."""
    base = _three()
    assert not tabs.progress_moved(base, {})
    assert not tabs.progress_moved(base, {"a": ("pending", 0.0, "", 20)})  # nothing to draw


def test_progress_moved_sees_a_state_change_and_a_fraction_change() -> None:
    base = _three()  # all pending, nothing merged yet
    assert tabs.progress_moved(base, {"b": ("running", 0.0, "Load", 20)})  # pending → running
    merged = tabs.apply_progress(base, {"b": ("running", 0.0, "Load", 20)})
    assert not tabs.progress_moved(merged, {"b": ("running", 0.0, "Load", 20)})  # already applied
    assert tabs.progress_moved(merged, {"b": ("running", 0.2, "Load", 20)})  # fraction moved
    assert tabs.progress_moved(merged, {"b": ("done", 1.0, "Finished", 20)})  # terminal state


def test_apply_progress_merges_fraction_by_stem() -> None:
    snapped = tabs.apply_progress(_three(), {"b": ("running", 0.4, "Processing", 20)})
    assert [(t.state, t.frac) for t in snapped] == [("pending", 0.0), ("running", 0.4), ("pending", 0.0)]


def test_apply_progress_ignores_stems_that_are_gone() -> None:
    assert tabs.apply_progress(_three(), {"ghost": ("done", 1.0, "", 20)}) == _three()


def test_the_real_bank_snapshot_drives_the_labels() -> None:
    """The bank's tuple shape is the contract — a stubbed dict would not catch a reorder.

    ``ProgressBank`` is the object ``tcm.cli`` and ``GuiTqdm`` write to, so the test walks
    the same path the pipeline does: run_start → stage_start → inner → finish.
    """
    from tcm_gui.progress_bank import ProgressBank

    bank = ProgressBank()
    bank.run_start(["a", "b"])
    assert [t.label for t in tabs.apply_progress(_three(), bank.snapshot_all())] == ["a", "b", "c"]

    bank.stage_start("a", "Processing")
    bank.inner("a", 1, 2)
    moved = tabs.apply_progress(_three(), bank.snapshot_all())
    assert tabs.progress_moved(_three(), bank.snapshot_all())
    assert "▰" in moved[0].label and 0 < moved[0].frac < 1
    assert moved[1].label == "b"  # untouched row stays clean

    bank.finish("a", ok=True)
    assert tabs.apply_progress(_three(), bank.snapshot_all())[0].frac == 1.0
    bank.run_start(["a"])  # a new run resets, and clear() drops the rest
    bank.clear()
    assert bank.snapshot_all() == {}
