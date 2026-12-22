"""Log surface: HTML rendering and the newest-first tail, verified without a browser.

The record shape is the one :class:`tcm_gui.log_bridge.QueueHandler` freezes (message
rendered at emit time), so these tests build records directly instead of through a
logger — the bridge itself is covered in ``test_views``.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import pytest

from mult import log_view


@pytest.fixture
def _panel():
    """Skip UI construction when panel is absent — per test, not per module."""
    pytest.importorskip("panel", reason="panel is not in this environment")


def _rec(msg: str = "hello", level: int = logging.INFO, func: str = "", exc: bool = False):
    record = logging.LogRecord("t", level, __file__, 7, msg, None, None, func)
    record.created = time.time()
    if exc:
        try:
            raise ValueError("boom")
        except ValueError:
            record.exc_info = sys.exc_info()
    return record


def test_line_orders_time_func_and_message_in_the_tk_insert_order(_panel) -> None:
    """``ts│func│message`` — the func column carries its own color, the rest the level's."""
    out = log_view.line_html(_rec("scan done", func="scan"))
    assert f"color:{log_view.level_color('INFO')}" in out
    assert f"color:{log_view.theme.FUNC_COLOR}" in out
    assert out.index("│") < out.index("scan│") < out.index("scan done")


def test_level_color_is_case_insensitive_and_falls_back_to_info() -> None:
    assert log_view.level_color("ERROR") == log_view.level_color("error")
    assert log_view.level_color("nonsense") == log_view.level_color("INFO")


def test_message_markup_is_escaped_not_rendered() -> None:
    """A message containing HTML must render as text — the log shows what was logged."""
    out = log_view.line_html(_rec("<b>hi</b>"))
    assert "&lt;b&gt;hi&lt;/b&gt;" in out and "<b>" not in out


def test_multi_line_message_keeps_its_lines() -> None:
    assert "a<br>b" in log_view.line_html(_rec("a\nb"))


def test_linkable_path_under_the_root_becomes_a_chip(tmp_path) -> None:
    """File name as the text, full path as the tooltip — the Tk ``insert_linked`` rule."""
    data = tmp_path / "i01.txt"
    out = log_view.line_html(_rec(f"wrote {data}"), root=str(tmp_path))
    assert f'<code title="{data}">i01.txt</code>' in out


def test_path_outside_the_root_stays_plain(tmp_path) -> None:
    outside = Path(tmp_path.parent) / "elsewhere" / "i01.txt"
    out = log_view.line_html(_rec(f"wrote {outside}"), root=str(tmp_path / "sub"))
    assert "<code" not in out and "i01.txt" in out


def test_exception_record_renders_the_full_traceback(_panel) -> None:
    """A worker-side ``lf.exception`` must show where it failed, not just that it did."""
    out = log_view.block_html(_rec("failed", exc=True))
    assert "ValueError: boom" in out and "<pre" in out


def test_drain_html_is_newest_first_and_respects_the_cap() -> None:
    shell_queue = log_view.Queue()
    for i in range(5):
        shell_queue.put(_rec(f"line {i}"))
    blocks = log_view.drain_html(shell_queue, limit=3)
    assert len(blocks) == 3
    assert "line 4" in blocks[0]  # newest first — the tail exists to show the latest
    assert "line 1" not in "".join(blocks)  # the cap dropped the oldest on purpose
    assert log_view.drain_html(shell_queue) == []  # drained, not repeated


def test_tail_prepends_and_drops_the_oldest_beyond_the_cap() -> None:
    tail = log_view.Tail(max_blocks=2)
    assert tail.push(["b"]) == 1
    tail.push(["c", "d"])  # newest first within the batch, too
    assert tail.blocks == ["c", "d", "b"][:2]
    tail.push(["e"])
    assert tail.blocks == ["e", "c"]


def test_drain_records_hands_each_record_to_exactly_one_consumer() -> None:
    """The tick drains once and fans out — a second drainer would see half the log."""
    q = log_view.Queue()
    q.put(_rec("a"))
    q.put(_rec("b"))
    assert [r.getMessage() for r in log_view.drain_records(q)] == ["a", "b"]  # oldest first
    assert log_view.drain_records(q) == []  # handed over once, not twice


def test_refresh_repaints_and_clear_empties_the_pane(_panel) -> None:
    """An empty drain must leave the pane alone; clear is the only way to empty it."""
    from mult.shell import Shell

    shell_ = Shell()
    tail = log_view.Tail()
    pane = log_view.build_log_pane(tail)
    shell_.log_queue.put(_rec("first"))
    assert log_view.refresh(tail, pane, shell_.log_queue) == 1
    assert "first" in pane.object
    assert log_view.refresh(tail, pane, shell_.log_queue) == 0
    assert "first" in pane.object
    log_view.clear(tail, pane)
    assert pane.object == "" and tail.blocks == []


def test_the_clear_button_is_only_enabled_while_there_is_something_to_clear(_panel) -> None:
    """A button that clears nothing is chrome pretending to be a control.

    The reported session showed "clear log" over an already-empty log; the invariant lives in
    ``push``/``clear`` rather than at the call site, so a new caller cannot forget it.
    """
    import panel as pn

    from mult.shell import Shell

    shell_ = Shell()
    tail = log_view.Tail()
    pane = log_view.build_log_pane(tail)
    btn = pn.widgets.Button(label="clear")
    log_view.sync_clear(btn, tail)  # the app's one construction step
    assert btn.disabled is True, "nothing to clear yet"

    shell_.log_queue.put(_rec("first"))
    log_view.refresh(tail, pane, shell_.log_queue, clear_btn=btn)
    assert btn.disabled is False

    log_view.clear(tail, pane, clear_btn=btn)
    assert btn.disabled is True
