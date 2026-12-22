"""Stage tree: the model fed two ways (live marks, journal restore) plus the Panel view.

Live records are produced by the pipeline's own machinery — ``tcm.stage_ctx`` setters plus the
real ``StageContextFilter`` — so the parser is verified against the marks the pipeline actually
emits, not against hand-written prefixes.  The restore path folds a synthetic ``cfg_proc/log``
tree with the real ``tcm_gui.journal.Reader``; synthetic sources stay in ``tmp_path``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from tcm import stage_ctx

from mult import stage_view


@pytest.fixture
def _panel():
    """Skip UI construction when panel is absent — per test, not per module."""
    pytest.importorskip("panel", reason="panel is not in this environment")


def _live(pcid: str, events: list) -> list[logging.LogRecord]:
    """Records the pipeline really emits for *events* under probe *pcid*.

    ``(callable, args)`` runs a ``stage_ctx`` setter; ``("warn", msg)`` logs a WARNING inside
    the current context.  The setters log through ``tcm.stage_ctx``'s own logger and at INFO
    for the boundaries, so the capture handler sits on the **root** and that logger's level is
    lowered for the duration — otherwise the marks never leave the logger.
    """
    from tcm import stage_ctx
    from tcm.stage_ctx import StageContextFilter

    recs: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = recs.append  # capture without formatting
    handler.addFilter(StageContextFilter())
    root = logging.getLogger()
    root.addHandler(handler)
    stage_log = logging.getLogger("tcm.stage_ctx")
    old_level = stage_log.level
    stage_log.setLevel(logging.DEBUG)
    try:
        stage_ctx.set_probe(pcid, stem_idx=1, n_cfgs_total=1)
        for event in events:
            (stage_log.warning(event[1]) if event[0] == "warn" else event[0](*event[1]))
    finally:
        stage_log.setLevel(old_level)
        root.removeHandler(handler)
        stage_ctx.clear()
    return recs


def _tree(pcid: str = "i1") -> stage_view.Tree:
    return stage_view.Tree.seeded(pcid)


# ── the model ─────────────────────────────────────────────────────────────────


def test_seeded_tree_precreates_the_three_fixed_stages() -> None:
    tree = _tree()
    assert sorted(tree.stages) == [1, 2, 3]
    assert [s.name for s in tree.stages.values()] == ["load", "coefs", "proc"]
    assert {s.state for s in tree.stages.values()} == {"pending"}
    assert tree.cur is None


def test_a_stage_beyond_the_fixed_three_appears_on_arrival() -> None:
    tree = _tree()
    assert stage_view.feed(tree, _live("i1", [(stage_ctx.set_stage, (1, "load", "x"))])) == 1
    assert sorted(tree.stages) == [1, 2, 3]  # stage 4 has not been announced
    stage_view.feed(tree, _live("i1", [(stage_ctx.set_stage, (4, "write", "y"))]))
    assert sorted(tree.stages) == [1, 2, 3, 4]
    assert (tree.stages[4].name, tree.stages[4].state) == ("write", "running")


def test_entering_a_stage_closes_the_previous_one_and_its_sublevels() -> None:
    """Tk's ``enter_stage``: children ✔ first, then the stage itself, then the new one opens."""
    recs = _live(
        "i1",
        [
            (stage_ctx.set_stage, (1, "load", "x")),
            (stage_ctx.set_sublevel, ("read", "chunk")),
            (stage_ctx.set_stage, (2, "coefs", "y")),
        ],
    )
    tree = _tree()
    stage_view.feed(tree, recs)
    assert tree.stages[1].state == "done" and tree.stages[1].subs["read"].state == "done"
    assert (tree.stages[2].state, tree.cur, tree.live) == ("running", 2, None)


def test_records_of_another_probe_are_ignored() -> None:
    tree = _tree("i1")
    assert stage_view.feed(tree, _live("other", [(stage_ctx.set_stage, (1, "load", "x"))])) == 0
    assert tree.stages[1].state == "pending"


def test_sublevels_are_keyed_by_name_and_repeats_update_the_same_row() -> None:
    """Chunks of one sublevel are one row whose live text advances — not one row per chunk."""
    recs = _live(
        "i1",
        [
            (stage_ctx.set_stage, (1, "load", "x")),
            (stage_ctx.set_sublevel, ("read", "chunk 1/3")),
            (stage_ctx.set_sublevel, ("read", "chunk 2/3")),
        ],
    )
    tree = _tree()
    stage_view.feed(tree, recs)
    assert list(tree.stages[1].subs) == ["read"]
    assert tree.stages[1].subs["read"].live == "chunk 2/3"
    assert tree.live == "read"


def test_a_warning_escalates_and_is_never_downgraded() -> None:
    """``_PRIOR`` is sticky: the tag is the worst level seen; the state still moves on."""
    recs = _live(
        "i1",
        [
            (stage_ctx.set_stage, (3, "proc", "x")),
            ("warn", "something odd"),
            (stage_ctx.set_stage, (4, "write", "y")),
        ],
    )
    tree = _tree()
    stage_view.feed(tree, recs)
    assert tree.stages[3].tag == "warning"  # survives the "done" transition
    assert tree.stages[3].state == "done"
    assert tree.stages[4].tag == "running"


def test_restore_marks_seen_stages_done_and_the_last_one_interrupted() -> None:
    from tcm_gui.journal import ProbeState, StageSeg

    ps = ProbeState(pcid="i1", last=3)
    ps.stages[1] = StageSeg(file=Path("x.log"), a=0, name="load", b=3)
    ps.stages[3] = StageSeg(file=Path("x.log"), a=3, name="proc", b=9)
    tree = _tree()
    stage_view.restore(tree, ps, ended=False)
    assert (tree.stages[1].state, tree.stages[3].state) == ("done", "interrupted")
    stage_view.restore(tree, ps, ended=True)  # a finished run has no interrupted stage
    assert tree.stages[3].state == "done"


def test_a_failed_probe_escalates_its_last_stage_to_error() -> None:
    from tcm_gui.journal import ProbeState, StageSeg

    ps = ProbeState(pcid="i1", last=2, ok=False)
    ps.stages[2] = StageSeg(file=Path("x.log"), a=0, name="coefs", b=4)
    tree = _tree()
    stage_view.restore(tree, ps, ended=True)
    assert (tree.stages[2].state, tree.stages[2].tag) == ("done", "error")


def test_the_real_journal_reader_folds_a_synthetic_log(tmp_path) -> None:
    """Restore end to end: real ``Reader`` over a synthetic ``cfg_proc/log`` tree."""
    from tcm_gui import journal

    run = tmp_path / "cfg_proc" / "log" / "run1"
    run.mkdir(parents=True)
    log_text = (
        "2026-01-01 00:00:00 INFO [Probe i1] started\n"
        "2026-01-01 00:00:01 INFO [## Probe i1\u203aLoad] Loading x.txt\n"
        "2026-01-01 00:00:02 INFO [### Probe i1\u203aLoad\u203aRead]"
        " chunk 1/2\n"
        "2026-01-01 00:00:03 INFO [## Probe i1\u203aProc] Processing\n"
        "2026-01-01 00:00:04 INFO Done — 1 probes: i1 ok, failed ()\n"
    )

    (run / "x.log").write_text(log_text, encoding="utf-8")
    reader = journal.Reader.open(tmp_path)
    assert reader is not None and reader.ended
    tree = _tree()
    stage_view.restore(tree, reader.probes["i1"], reader.ended)
    assert tree.stages[1].state == "done" and tree.stages[3].state == "done"
    assert list(tree.stages[1].subs) == ["read"]
    assert "Loading x.txt" in "\n".join(reader.segment("i1", 1))


def test_feed_all_routes_by_pcid_and_seeds_on_sight() -> None:
    trees: dict[str, stage_view.Tree] = {}
    assert stage_view.feed_all(trees, _live("i7", [(stage_ctx.set_stage, (1, "load", "x"))])) == 1
    assert sorted(trees) == ["i7"] and trees["i7"].stages[1].state == "running"


# ── the view ──────────────────────────────────────────────────────────────────


def _walk(obj):
    """Every widget below *obj*, headers included — a Card's header is not in ``objects``."""
    out = [obj]
    for child in getattr(obj, "objects", []) or []:
        out.extend(_walk(child))
    header = getattr(obj, "header", None)
    if header is not None:
        out.extend(_walk(header))
    return out


def test_a_stage_button_click_reaches_on_pick(_panel) -> None:
    """The Card header is the click target; the verified Panel idiom, unchanged."""
    import panel as pn

    seen: list = []
    root, _view = stage_view.build_stage_pane(_tree(), lambda *a: seen.append(a))
    accordion = next(w for w in _walk(root) if isinstance(w, pn.Accordion))
    assert accordion.toggle is True  # exclusive expand: one stage open at a time
    buttons = [w for w in _walk(root) if isinstance(w, pn.widgets.Button)]
    next(b for b in buttons if b.name.startswith("1 ")).clicks += 1
    assert seen == [("i1", 1, None)]


def test_a_sublevel_click_reports_its_name(_panel) -> None:
    import panel as pn

    seen: list = []
    tree = _tree()
    stage_view.feed(
        tree,
        _live(
            "i1",
            [
                (stage_ctx.set_stage, (1, "load", "x")),
                (stage_ctx.set_sublevel, ("read", "chunk")),
            ],
        ),
    )
    root, view = stage_view.build_stage_pane(tree, lambda *a: seen.append(a))
    stage_view.paint(view, tree)  # mounts the sublevel row the feed produced
    buttons = [w for w in _walk(root) if isinstance(w, pn.widgets.Button)]
    next(b for b in buttons if b.name == "read").clicks += 1
    assert seen == [("i1", 1, "read")]


def test_paint_repaints_only_when_the_model_moved(_panel) -> None:
    tree = _tree()
    _root, view = stage_view.build_stage_pane(tree, lambda *a: None)
    assert stage_view.paint(view, tree) is False  # nothing moved since the build
    stage_view.feed(tree, _live("i1", [(stage_ctx.set_stage, (1, "load", "x"))]))
    assert stage_view.paint(view, tree) is True
    assert stage_view.paint(view, tree) is False


def test_the_live_row_carries_the_progress_text(_panel) -> None:
    """Progress has no per-stage fraction; it is text on the live row — the Tk shape."""
    tree = _tree()
    stage_view.feed(
        tree,
        _live(
            "i1",
            [
                (stage_ctx.set_stage, (1, "load", "x")),
                (stage_ctx.set_sublevel, ("read", "chunk")),
            ],
        ),
    )
    _root, view = stage_view.build_stage_pane(tree, lambda *a: None)
    stage_view.set_live_text(tree, "reading 2/9")
    assert stage_view.paint(view, tree) is True
    assert "reading 2/9" in view.cards[1]["subs"]["read"]["text"].object


def test_segment_html_reuses_the_log_renderer_for_path_chips(tmp_path) -> None:
    data = tmp_path / "i1.txt"
    html = stage_view.segment_html([f"opened {data}", "done"], root=str(tmp_path))
    assert html.startswith("<pre") and f'<code title="{data}">i1.txt</code>' in html
    assert stage_view.segment_html([]) == ""  # nothing picked yet


def test_show_segment_writes_the_pane(_panel) -> None:
    _root, view = stage_view.build_stage_pane(_tree(), lambda *a: None)
    stage_view.show_segment(view, "<pre>lines</pre>")
    assert view.segment.object == "<pre>lines</pre>"
