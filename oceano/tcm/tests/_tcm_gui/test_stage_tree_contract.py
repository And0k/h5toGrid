"""Stage tree widget contract: one column, external info, error paint, row fit.

Rows show only names; the caller renders the current state line from
:meth:`StageTree.current_info` in a separate overlay.  Error paint must stick
even when the tree was created before the failure surfaced.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from tkinter import font as tkfont
from tkinter import ttk
from types import SimpleNamespace

import pytest

from tcm.states import HIER
from tcm_gui.journal import ProbeState, StageSeg, SubSeg
from tcm_gui.stage_tree import StageTree
from tcm_gui.theme import DONE_FG, FG_DEFAULT, STAGE_CURRENT_BG


@pytest.fixture(scope="module")
def root(_session_tk_root):
    """Reuse the session interpreter — a second Tk root is unreliable in tests."""
    if _session_tk_root is None:
        pytest.skip("Tk not available")
    return _session_tk_root


@pytest.fixture()
def tree(root):
    widget = StageTree(root, "i90", lambda *_args: None)
    try:
        yield widget
    finally:
        widget.destroy()


def test_single_column_heading_is_probe(tree):
    """No status column; the first heading names the probe."""
    assert not tree["columns"], f"expected one tree column, got {tree['columns']!r}"
    assert tree.heading("#0")["text"] == "i90", "heading must identify the config/probe"


def test_rows_keep_names_and_info_moves_to_current_info(tree):
    """Rows carry no totals; the live substage appends current chunk/T."""
    tree.reset(["load"])
    tree.enter_stage(1, "load", "Loading i90.TXT")
    assert tree.item("s1", "text") == "Load", "stage row must show only its name"
    assert tree.current_info() == ("Load", "Loading i90.TXT", "running"), "stage info must be external"
    tree.enter_sublevel("read", "chunk 2/3")
    assert tree.item("s1:read", "text") == "Read", "substage row must show only its name"
    assert tree.current_info() == ("Load\u203aRead", "chunk 2/3", "running"), "substage info must be external"
    tree.set_live_progress("read", 3, 5)
    assert tree.item("s1:read", "text") == "Read 3/5", "live row must carry chunk/current total"
    assert tree.current_info()[1] == "3/5", "live count must replace the substage detail"
    tree._close_live()
    assert tree.item("s1:read", "text") == "Read 3/5", "done substage keeps its last count"
    assert tree.current_info()[1] == "Loading i90.TXT", "closing live detail falls back to stage info"
    tree.finish()
    assert tree.current_info() == ("", "", ""), "finished run clears the external state line"


def test_first_sublevel_mark_opens_its_parent_stage(tree):
    """A `###` mark without a prior `##` must open Write, not attach NC to Proc."""
    tree.reset(["load", "coefs", "proc", "write"])
    tree.enter_stage(3, "proc")
    prefix = f"Probe i90{HIER}Write{HIER}NC"
    record = type(
        "Rec",
        (),
        {
            "stage_prefix": prefix,
            "stage_fresh": 3,
            "boundary_msg": "bin 1/4",
            "levelno": 20,
            "levelname": "INFO",
        },
    )()
    tree.observe(record)
    assert "s4:NC" in tree.get_children("s4"), "NC must be a child of Write"
    assert "s3:NC" not in tree.get_children("s3"), "Proc must not receive the NC child"
    assert tree.item("s3", "tags") == ("done",), "leaving Proc must complete it"


def test_planned_totals_render_zero_denominators(tree):
    """A ready plan shows 0/T immediately, before the first progress record."""
    tree.reset(
        ["load", "coefs", "proc", "write"],
        ["NC", "TSV"],
        {"binning_raw": 5, "NC": 5, "TSV": 4},
    )

    assert tree.item("s3:binning_raw", "text") == "Binning raw 0/5", "binning denominator must be visible"
    assert tree.item("s4:NC", "text") == "NC 0/5", "NC denominator must be visible"
    assert tree.item("s4:TSV", "text") == "TSV 0/4", "TSV denominator must be visible"
    assert tree.item("s3:velocity", "text") == "Velocity", "uncounted rows stay clean"


def test_count_hint_reports_live_and_planned_counts(tree):
    """Hover help can read the current and planned count from the tree."""
    tree.reset(
        ["load", "coefs", "proc", "write"],
        ["NC"],
        {"binning_raw": 5, "NC": 5},
    )
    tree.enter_stage(3, "proc")
    tree.enter_sublevel("binning_raw")
    tree.set_live_progress("binning_raw", 2, 5)

    assert tree.count_hint("s3:binning_raw") == ("binning_raw", 2, 5), (
        "count_hint must expose the bare name, current pass, and planned total"
    )


def test_proc_subplan_without_raw_bins_omits_binning_row(tree):
    """A config with no raw-binned bins must not plan the Binning raw row."""
    tree.reset(
        ["load", "coefs", "proc", "write"],
        ["NC"],
        {"velocity": 3, "pressure": 3},
        proc_subs=["filter_local", "velocity", "pressure"],
        dt_min_proc=timedelta(seconds=2),
    )

    children = tree.get_children("s3")
    assert "s3:binning_raw" not in children, f"raw binning row must be absent - {children!r}"
    assert "s3:velocity" in children and "s3:pressure" in children, (
        f"velocity/pressure rows must stay planned - {children!r}"
    )


def test_binning_raw_label_includes_configured_threshold(tree):
    """The raw-binning row names the configured dt_min_binning_proc."""
    tree.reset(
        ["load", "coefs", "proc", "write"],
        ["NC"],
        {"binning_raw": 5, "NC": 5},
        proc_subs=["filter_local", "binning_raw", "velocity", "pressure"],
        dt_min_proc=timedelta(seconds=2),
    )

    assert tree.item("s3:binning_raw", "text") == "Binning raw \u2264 2 s 0/5", (
        "raw-binning label must carry the configured threshold"
    )


def test_closing_stage_snaps_missed_final_count(tree):
    """A fast pass that finished between polls completes instead of 2/5."""
    tree.reset(["load", "coefs", "proc", "write"], ["NC"], {"binning_raw": 5, "NC": 5})
    tree.enter_stage(3, "proc")
    tree.enter_sublevel("binning_raw")
    tree.set_live_progress("binning_raw", 2, 5)

    tree.enter_stage(4, "write")

    assert tree.item("s3:binning_raw", "text") == "Binning raw 5", (
        "a non-error counted row is completed when its stage closes"
    )


def test_closing_stage_keeps_incomplete_error_count(tree):
    """An errored pass is never snapped to a green complete state."""
    tree.reset(["load", "coefs", "proc", "write"], ["NC"], {"binning_raw": 5, "NC": 5})
    tree.enter_stage(3, "proc")
    tree.enter_sublevel("binning_raw")
    tree.set_live_progress("binning_raw", 2, 5)
    tree.fail()

    tree.enter_stage(4, "write")

    assert tree.item("s3:binning_raw", "text") == "Binning raw 2/5", "incomplete index stays visible"
    assert tree.item("s3:binning_raw", "tags") == ("error",), "incomplete pass stays red"


def test_binning_count_stays_on_owning_row(tree):
    """The bin index keeps updating Binning while nested calc rows are live."""
    tree.reset(["load", "coefs", "proc", "write"], ["NC", "TSV"])
    tree.enter_stage(3, "proc")
    tree.enter_sublevel("binning_raw")
    tree.set_live_progress("binning_raw", 1, 5)
    assert tree.item("s3:binning_raw", "text") == "Binning raw 1/5", "live Binning row carries the index"

    tree.enter_sublevel("velocity")
    tree.set_live_progress("binning_raw", 3, 5)
    assert tree.item("s3:binning_raw", "text") == "Binning raw 3/5", (
        "nested calc_velocity must not steal the bin index"
    )
    assert tree.item("s3:velocity", "text") == "Velocity", "nested row stays clean"

    tree.enter_sublevel("pressure")
    tree.set_live_progress("binning_raw", 5, 5)
    tree.enter_stage(4, "write")
    assert tree.item("s3:binning_raw", "text") == "Binning raw 5", (
        "a complete finished pass keeps the index and drops the denominator"
    )


def test_save_chunk_count_lands_on_nc_and_tsv_rows(tree):
    """NC/TSV persistence passes show their per-bin chunk number."""
    tree.reset(["load", "coefs", "proc", "write"], ["NC", "TSV"])
    tree.enter_stage(4, "write")
    tree.enter_sublevel("NC")
    tree.set_live_progress("NC", 2, 4)
    assert tree.item("s4:NC", "text") == "NC 2/4", "NC row must show the saving chunk"

    tree.enter_sublevel("TSV")
    tree.set_live_progress("TSV", 3, 4)
    assert tree.item("s4:TSV", "text") == "TSV 3/4", "TSV row must show the saving chunk"
    assert tree.item("s4:NC", "text") == "NC 2/4", "the finished NC row keeps its last chunk"


def test_count_is_one_based_clamped_and_finishes_clean(tree):
    """A known total shows 0/T; the index never outruns the denominator."""
    tree.reset(["load", "coefs", "proc", "write"], ["NC", "TSV"])
    tree.enter_stage(4, "write")
    tree.enter_sublevel("NC")
    tree.set_live_progress("NC", 0, 4)
    assert tree.item("s4:NC", "text") == "NC 0/4", "a not-started pass shows its denominator"

    tree.set_live_progress("NC", 5, 4)
    assert tree.item("s4:NC", "text") == "NC 5/5", "denominator is clamped to the index"

    tree.enter_sublevel("TSV")
    assert tree.item("s4:NC", "text") == "NC 5", "finished complete pass keeps only the index"


def test_error_paint_sticks_on_stage_and_live_substage(tree):
    """A surfaced failure paints both the current stage and its live child."""
    tree.reset(["load"])
    tree.enter_stage(1, "load")
    tree.enter_sublevel("read")
    tree.fail()
    assert tree.item("s1", "tags") == ("error",), "current stage must carry the error colour"
    assert tree.item("s1:read", "tags") == ("error",), "live substage must carry the error colour"


def test_current_row_has_distinct_background(tree):
    """The running stage/substage row uses the tksheet selected-cell tint."""
    tree.reset(["load"])
    tree.enter_stage(1, "load")
    assert str(tree.tag_configure("current", "background")) == STAGE_CURRENT_BG, (
        "current stage row must have a distinct background"
    )


def test_live_node_is_selected_without_a_user_pick(tree):
    """Run observation selects the processing node but never triggers navigation."""
    calls: list[tuple] = []
    tree._on_pick = lambda *args: calls.append(args)  # type: ignore[method-assign]
    tree.reset(["load"])
    tree.enter_stage(1, "load")
    assert tree.selection() == ("s1",), "the running stage must be selected"
    tree.enter_sublevel("read")
    assert tree.selection() == ("s1:read",), "the live substage must take over the selection"
    assert calls == [], f"programmatic selection must stay silent - {calls!r}"


def test_selected_row_keeps_tag_foreground_and_uses_stage_tint(tree):
    """Selection paints the tksheet tint without overriding warning/error tags."""
    style = ttk.Style(tree)
    foreground = style.map("Stage.Treeview", "foreground")
    background = style.map("Stage.Treeview", "background")
    assert not any(state == "selected" for state, _value in foreground), (
        "selected foreground must not mask warning/error/done tag colours"
    )
    assert ("selected", STAGE_CURRENT_BG) in background, (
        "selected row background must reuse the tksheet stage tint"
    )


def test_done_uses_readable_green(tree):
    """Finished work is green (theme-specific token), not link blue."""
    tree.reset(["load"])
    tree.enter_stage(1, "load")
    tree.finish()
    assert tree.item("s1", "tags") == ("done",), "finished stage must use the done tag"
    assert str(tree.tag_configure("done", "foreground")) == DONE_FG, "done tag must use the theme green"


def test_terminal_done_finishes_without_a_row(tree):
    """``[# Done]`` closes the live stage and never appears as a tree item."""
    tree.reset(["load"])
    tree.enter_stage(1, "load")
    record = type(
        "Rec",
        (),
        {
            "stage_prefix": "Done",
            "stage_fresh": 1,
            "boundary_msg": "2 probes: i90, i67 ok | 0 failed ()",
            "levelno": 20,
            "levelname": "INFO",
        },
    )()
    tree.observe(record)
    assert tree.item("s1", "tags") == ("done",), "terminal boundary must finish the last stage"
    assert all(str(tree.item(iid, "text")) != "Done" for iid in tree.get_children()), (
        "terminal boundary must not create a visible stage row"
    )


def test_row_height_keeps_full_glyphs_with_minimal_padding(tree):
    """Row height is at least the font linespace and adds at most 2 px."""
    font = tkfont.Font(font=ttk.Style(tree).lookup("Treeview", "font") or "TkDefaultFont")
    linespace = font.metrics("linespace")
    assert 0 <= tree.row_height() - linespace <= 2, (
        f"row height {tree.row_height()} must fit linespace {linespace} without excess gap"
    )


def test_content_height_covers_every_planned_row(tree):
    """The fitted height includes heading plus all rows (no hidden last row)."""
    tree.set_plan(["load", "coefs", "proc"])
    assert tree.content_height() > tree.row_height() * tree.visible_rows(), (
        "content height must include the heading and border beyond the rows"
    )


def test_preferred_width_covers_long_header(tree):
    """Header font/text is part of the minimal width, not just row labels."""
    heading = "long-config-name-with-header"
    tree.heading("#0", text=heading)
    head_font = tkfont.Font(font=ttk.Style(tree).lookup("Stage.Treeview.Heading", "font") or "TkHeadingFont")
    assert tree.preferred_width() >= head_font.measure(heading), "header must not be clipped"


def _probe_state(
    stages: dict[int, str], subs: dict[int, list[str]] | None = None, *, ok: bool | None = True, last: int = 0
):
    """Build a journal snapshot with in-memory spans."""
    return ProbeState(
        "i90",
        stages={
            num: StageSeg(file=Path("tcm_proc.log"), a=idx, name=name, b=idx + 1)
            for idx, (num, name) in enumerate(stages.items())
        },
        subs={
            num: [SubSeg(file=Path("tcm_proc.log"), a=0, name=name, b=1) for name in names]
            for num, names in (subs or {}).items()
        },
        last=last or max(stages, default=0),
        ok=ok,
    )


def test_apply_snap_union_marks_history_only_disabled(tree):
    """Historic stages/subs absent from the current plan stay gray but clickable."""
    ps = _probe_state(
        {1: "load", 2: "coefs", 3: "proc", 4: "write"},
        {4: ["NC", "combine"]},
    )

    tree.apply_snap(ps, ended=True, plan=["load", "coefs", "proc"], write_subs=[])

    assert tree.item("s4", "tags") == ("disabled",), "history-only Write must be disabled"
    assert tree.is_disabled("s4") and tree.disabled_reason("s4") == "write", "Write needs a reason"
    assert tree.item("s4:NC", "tags") == ("disabled",), "history-only NC must be disabled"
    assert tree.is_disabled("s4:NC") and tree.disabled_reason("s4:NC") == "nc", "NC needs its reason"
    assert tree.item("s4:combine", "tags") == ("disabled",), "history-only combine must be disabled"
    assert not tree.is_disabled("s1"), "a still-planned stage must keep its normal colour"
    assert tree.name_at(4) == "write", "historical stage name must remain addressable"


def test_apply_snap_current_only_rows_are_pending_black(tree):
    """A planned write pass with no history is an unprocessed normal row."""
    ps = _probe_state({1: "load", 2: "coefs", 3: "proc"})

    tree.apply_snap(ps, ended=True, plan=["load", "coefs", "proc", "write"], write_subs=["TSV"])

    assert tree.item("s4:TSV", "tags") == ("pending",), "current-only substage must be pending"
    assert str(tree.tag_configure("pending", "foreground")) == FG_DEFAULT, (
        "pending rows must use the normal foreground, not gray"
    )
    assert not tree.is_disabled("s4:TSV"), "current-only rows are not historical"


def test_apply_snap_closes_missing_static_sublevels(tree):
    """A completed Proc closes planned children that never emitted a boundary."""
    ps = _probe_state({1: "load", 2: "coefs", 3: "proc", 4: "write"}, {3: ["binning_raw"], 4: ["NC"]})

    tree.apply_snap(ps, ended=True, plan=["load", "coefs", "proc", "write"], write_subs=["NC", "TSV"])

    for iid in ("s3:filter_local", "s3:velocity", "s3:pressure"):
        assert tree.item(iid, "tags") == ("done",), f"{iid} must inherit the completed Proc state"
    assert tree.item("s4:TSV", "tags") == ("pending",), (
        "Write subplan stays history-authoritative; no false green for a missing pass"
    )


def test_apply_snap_warning_still_paints_disabled_row(tree):
    """A failure in history remains visible even when the stage is disabled."""
    ps = _probe_state({1: "load", 2: "coefs", 3: "proc", 4: "write"}, ok=False)

    tree.apply_snap(ps, ended=True, plan=["load", "coefs", "proc"], write_subs=[])

    assert tree.item("s4", "tags") == ("error",), "error escalation must override the gray disabled tag"


def test_combine_stays_a_write_child(tree):
    """The combine pass is never promoted to a top-level stage."""
    ps = _probe_state({1: "load", 2: "coefs", 3: "proc", 4: "write"}, {4: ["NC", "combine"]})

    tree.apply_snap(ps, ended=True, plan=["load", "coefs", "proc", "write"], write_subs=["NC", "combine"])

    assert tree.parent("s4:combine") == "s4", "combine must stay under the logical Write stage"
    assert "s4:combine" in tree.get_children("s4"), "combine must be a Write child"


def test_mouse_pick_fires_on_already_selected_row(root):
    """A second click on the selected row must still invoke the pick callback."""
    calls: list[tuple] = []
    widget = StageTree(root, "i90", lambda *args: calls.append(args))
    try:
        widget.reset(["load"])
        widget.identify = lambda *_args: "s1"  # type: ignore[method-assign]
        event = SimpleNamespace(x=1, y=1)
        for _ in range(2):
            widget._on_press(event)
            widget._on_release(event)
    finally:
        widget.destroy()

    assert calls == [("i90", 1, None), ("i90", 1, None)], (
        f"every click must pick the row, even when already selected - {calls!r}"
    )
