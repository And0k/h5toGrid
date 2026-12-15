"""Stage-log navigation: starts, repeated warning cycling, restored replacement."""

from __future__ import annotations

import logging
import tkinter as tk
from pathlib import Path
from types import SimpleNamespace

import pytest

from tcm import paths
from tcm.states import HIER, cap
from tcm_gui._i18n import STRINGS as _S
from tcm_gui._i18n import fmt_status
from tcm_gui.app import App
from tcm_gui.log_index import StageLogIndex


@pytest.fixture()
def root(_session_tk_root):
    """Reuse the session interpreter — a second Tk root is unreliable in tests."""
    if _session_tk_root is None:
        pytest.skip("Tk not available")
    return _session_tk_root


@pytest.fixture()
def log_widget(root):
    """Real Text widget, destroyed after each test."""
    widget = tk.Text(root, wrap="none", height=10)
    try:
        yield widget
    finally:
        widget.destroy()


class _Log:
    """Comparable fake log with a movable viewport top."""

    def __init__(self, top: str = "1.0") -> None:
        self.top = top

    def index(self, idx: str) -> str:
        assert idx == "@0,0", f"unexpected index query: {idx}"
        return self.top

    @staticmethod
    def _key(index: str) -> tuple[int, int]:
        line, col = index.split(".")
        return int(line), int(col)

    def compare(self, a: str, op: str, b: str) -> bool:
        assert op == ">", f"unexpected comparison: {op}"
        return self._key(a) > self._key(b)


class _Root:
    def __init__(self) -> None:
        self.idle: list = []

    def after_idle(self, fn) -> None:
        self.idle.append(fn)


def _rec(prefix: str, fresh: int = 0, level: int = logging.INFO) -> SimpleNamespace:
    return SimpleNamespace(stage_prefix=prefix, stage_fresh=fresh, levelno=level)


def _index() -> StageLogIndex:
    idx = StageLogIndex()
    idx.observe(_rec("Probe i90\u203aLoad", fresh=2), "5.0")
    idx.observe(_rec("Probe i90\u203aLoad", level=logging.WARNING), "10.0")
    idx.observe(_rec("Probe i90\u203aLoad\u203aRead", fresh=3), "12.0")
    idx.observe(_rec("Probe i90\u203aLoad\u203aRead", level=logging.ERROR), "20.0")
    return idx


def test_index_shifts_with_lines_trimmed_from_the_log_top():
    """Deleting old widget lines must move or drop their indexed positions."""
    idx = _index()

    idx.shift(6)

    assert idx.start("i90", "load") is None, "positions deleted with the trimmed lines must go"
    assert idx.warnings("i90", "load") == ["4.0", "14.0"]
    assert idx.start("i90", "load", "read") == "6.0"


def _nav(top: str = "5.0") -> SimpleNamespace:
    ns = SimpleNamespace()
    ns._log = _Log(top)
    ns._log_index = _index()
    ns._last_tree_pick = None
    ns._log_restored = False
    ns._target_index = App._target_index.__get__(ns)
    ns._jump_log = App._jump_log.__get__(ns)
    ns.root = _Root()
    ns._log.yview = lambda index: setattr(ns._log, "top", index)
    ns._log_autoscroll = True
    ns._check_log_scroll_position = lambda: setattr(ns, "_log_autoscroll", True)
    return ns


def test_first_click_targets_item_start():
    """First click on a live item jumps to its start."""
    ns = _nav()

    assert ns._target_index("i90", "load", None, "5.0", True) == "5.0", (
        "first click must target the stage start"
    )


def test_repeated_click_cycles_warnings_in_order():
    """Repeated clicks advance through warnings after the viewport top, then stay last."""
    ns = _nav(top="5.0")
    assert ns._target_index("i90", "load", None, "5.0", False) == "10.0", (
        "first repeat must find the first warning after the top"
    )
    ns._log.top = "10.0"
    assert ns._target_index("i90", "load", None, "5.0", False) == "20.0", (
        "second repeat must find the next warning"
    )
    ns._log.top = "20.0"
    assert ns._target_index("i90", "load", None, "5.0", False) == "20.0", (
        "at/after the last warning the target must stay on it"
    )


def test_sublevel_warnings_are_scoped():
    """A sublevel click cycles only its own warnings; the stage sees both."""
    ns = _nav(top="0.0")

    assert ns._target_index("i90", "load", "read", "12.0", False) == "20.0", (
        "sublevel target must be scoped to Read"
    )
    assert ns._target_index("i90", "load", None, "5.0", False) == "10.0", (
        "stage target must aggregate sublevel warnings in emit order"
    )


def test_no_warnings_keeps_item_start():
    """An item without warnings stays on its start on every click."""
    ns = _nav()
    ns._log_index._warnings.clear()

    assert ns._target_index("i90", "load", None, "5.0", False) == "5.0", "a clean item must keep its start"


def test_jump_disables_autoscroll():
    """Every navigation jump pauses follow-the-tail scrolling."""
    ns = _nav()

    ns._jump_log("10.0")

    assert ns._log.top == "10.0", f"jump must move the viewport - {ns._log.top!r}"
    assert ns._log_autoscroll is False, "a jump must disable auto-scroll"
    assert ns.root.idle, "the bottom re-check must be scheduled after the jump"


class _Reader:
    """Fake journal reader exposing a probe section and combine spans."""

    latest = "run7"

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.probes = {"i90": object()}

    def probe_segment(self, pcid: str):
        self.calls.append(("probe_segment", pcid))
        return Path("tcm_proc.log"), 0, 3

    def probe_lines(self, pcid: str):
        self.calls.append(("probe_lines", pcid))
        return iter(
            [
                "t|m.f:1|INFO|[# Probe i90] start\n",
                "t|m.f:2|INFO|[## Probe i90\u203aLoad] load\n",
                "t|m.f:3|WARNING|[Probe i90\u203aLoad] warn\n",
            ]
        )


def _restored_app(root, reader: _Reader, log) -> SimpleNamespace:
    ns = SimpleNamespace()
    ns._log = log
    ns._log_index = StageLogIndex()
    ns._last_tree_pick = None
    ns._log_restored = False
    ns._reader_for_pick = lambda: reader
    ns._stage_tree = SimpleNamespace(name_at=lambda num: "load")
    ns._on_tree_pick = App._on_tree_pick.__get__(ns)
    ns._load_restored_section = App._load_restored_section.__get__(ns)
    ns._restored_header = App._restored_header
    ns._restored_separator = App._restored_separator.__get__(ns)
    ns._target_index = App._target_index.__get__(ns)
    ns._jump_log = App._jump_log.__get__(ns)
    ns._set_status = lambda *a, **k: None
    ns.root = root
    ns._log_autoscroll = True
    ns._check_log_scroll_position = lambda: None
    return ns


def test_restored_click_replaces_log_with_header_and_probe_section(root, log_widget):
    """An unindexed restored item reloads the whole probe section with provenance."""
    reader = _Reader()
    ns = _restored_app(root, reader, log_widget)

    ns._on_tree_pick("i90", 1, None)

    text = ns._log.get("1.0", "end")
    expected = fmt_status(
        _S["stage_tree.log_header"],
        latest="run7",
        file="tcm_proc.log",
        part="i90 part till Done",
    )
    assert expected in text, f"restored header missing - {text!r}"
    rules = [line for line in text.splitlines() if line and set(line) == {"\u2500"}]
    assert len(rules) == 2, f"restored section needs top/bottom rules only - {text!r}"
    assert text.rstrip().endswith("\u2500"), "loaded section must be closed by a bottom rule"
    expected_footer = fmt_status(
        _S["stage_tree.log_footer"],
        latest="run7",
        file="tcm_proc.log",
        part="i90 part till Done",
    )
    assert expected_footer in text, f"restored footer missing - {text!r}"
    assert "\t" in text, f"restored lines must use the live time/func columns - {text!r}"
    assert ns._log.tag_ranges("warning"), "restored WARNING must keep its level tag"
    assert ns._log.tag_ranges("func"), "restored function column must keep its tag"
    assert "load" in text and "warn" in text, f"probe section missing - {text!r}"
    assert ns._log_restored is True, "restored replacement must set the historical flag"
    assert ns._log_index.start("i90", "load") is not None, "static section must fill the log index"
    assert ns._last_tree_pick == ("i90", 1, None), "pick identity must be recorded"
    assert "probe_segment" in {call[0] for call in reader.calls}, "the reader must serve the probe span"


def test_restored_second_click_cycles_warning(root, log_widget):
    """A repeated restored click advances to the static warning line."""
    reader = _Reader()
    ns = _restored_app(root, reader, log_widget)
    jumps: list[str] = []
    base_jump = ns._jump_log

    def _record_jump(index):
        if index:
            jumps.append(index)
        base_jump(index)

    ns._jump_log = _record_jump
    ns._on_tree_pick("i90", 1, None)
    ns._on_tree_pick("i90", 1, None)

    warnings = ns._log_index.warnings("i90", "load")
    assert warnings, "the restored static index must carry the WARNING line"
    assert jumps[-1] == warnings[0], f"second restored click must target the warning - {jumps!r}"
    assert ns._last_tree_pick == ("i90", 1, None), "repeated pick must keep the same identity"


def test_combine_header_names_all_probes():
    """The combine part is labelled as a cross-probe section."""
    header = App._restored_header(_Reader(), Path("tcm_proc.log"), "i90", "write", "combine", True)

    expected = fmt_status(
        _S["stage_tree.log_header"],
        latest="run7",
        file="tcm_proc.log",
        part="i90 part till Done",
    )
    assert header == expected, f"combine header mismatch - {header!r}"


def test_restored_header_links_source_file(root, tmp_path):
    """The header displays the journal name and opens it as an OS file link."""
    from tcm_gui.log_bridge import LogText

    source = tmp_path / "processing.log"
    source.write_text("")
    log = LogText(root, wrap="none", height=3)
    try:
        header = App._restored_header(_Reader(), source, "i90", "load", None, False)
        log.insert_linked(header, "restored_header", str(tmp_path))
        at = log.search("processing.log", "1.0")
        assert at, f"header must display the file name - {log.get('1.0', 'end')!r}"
        assert log.link_url_at(at) == source.as_uri(), "the file name must open the journal path"
    finally:
        log.destroy()


def test_live_run_never_replaces_unindexed_log(root, log_widget):
    """During Run an unindexed click must not swap the live log for history."""
    ns = _restored_app(root, _Reader(), log_widget)
    ns._run_active = True

    ns._on_tree_pick("i90", 1, None)

    assert ns._log.get("1.0", "end").strip() == "", "active Run must leave the log untouched"
    assert ns._log_restored is False, "active Run must not enter historical mode"


def test_restore_reports_missing_journal(caplog):
    """A scan-time restore is visible in the log even when no journal exists."""

    class _Tree:
        reset_args: tuple = ()

        def reset(self, *args, **kwargs):
            self.reset_args = args

        def fail(self) -> None:
            raise AssertionError("fail() must not run without a restored state")

    ns = SimpleNamespace(
        _stage_tree=_Tree(),
        _stage_tree_pcid="i90",
        _stage_tree_error_pcid=None,
        _current="i90",
        wk=SimpleNamespace(busy=False),
    )
    ns._stage_plan_for = lambda _stem: (["load"], [])
    ns._reader_for_pick = lambda: None
    ns._restore_stage_tree = App._restore_stage_tree.__get__(ns)

    with caplog.at_level(logging.INFO, logger="tcm_gui.app"):
        ns._restore_stage_tree(log_level=logging.INFO)

    assert "no cfg_proc/log journal" in caplog.text, f"restore outcome missing from log - {caplog.text!r}"
    assert "plan=" not in caplog.text, f"INFO must not include plan diagnostics - {caplog.text!r}"
    assert "totals=" not in caplog.text, f"INFO must not include totals diagnostics - {caplog.text!r}"
    assert ns._stage_tree.reset_args == (["load"], [], {}), (
        "missing history must still install the current plan (and empty totals)"
    )


def test_restore_debug_keeps_plan_details(caplog):
    """Hover/tab restore keeps the technical plan at DEBUG only."""

    class _Tree:
        def reset(self, *_args, **_kwargs):
            pass

        def fail(self):
            pass

    ns = SimpleNamespace(
        _stage_tree=_Tree(),
        _stage_tree_pcid="i90",
        _stage_tree_error_pcid=None,
        _current="i90",
        wk=SimpleNamespace(busy=False),
    )
    ns._stage_plan_for = lambda _stem: (["load"], [])
    ns._reader_for_pick = lambda: None
    ns._restore_stage_tree = App._restore_stage_tree.__get__(ns)

    with caplog.at_level(logging.DEBUG, logger="tcm_gui.app"):
        ns._restore_stage_tree(log_level=logging.DEBUG)

    assert "Stage tree i90: no cfg_proc/log journal" in caplog.text, "restore outcome missing from debug log"
    assert "plan=load" in caplog.text, f"DEBUG must keep plan details - {caplog.text!r}"


def test_reader_for_pick_uses_gui_journal(monkeypatch, tmp_path):
    """The App reader must open ``tcm_gui.journal`` (not a nonexistent tcm.journal)."""
    log_dir = tmp_path / "cfg_proc" / "log" / "run1"
    log_dir.mkdir(parents=True)
    (log_dir / "tcm_proc.log").write_text(
        "12:00:00|tcm.stage_ctx|INFO|[## Probe i90\u203aLoad] load\n", encoding="utf-8"
    )
    monkeypatch.setattr(paths, "find_dir_raw_absolute", lambda _p: tmp_path)
    ns = SimpleNamespace(
        _reader=None,
        _journal_error="",
        _path_field=SimpleNamespace(get=lambda: str(tmp_path)),
    )
    ns._reader_for_pick = App._reader_for_pick.__get__(ns)

    rd = ns._reader_for_pick()

    assert rd is not None, "a valid cfg_proc/log tree must produce a reader"
    assert rd.latest == "run1", f"wrong journal selected - {rd.latest!r}"
    assert ns._journal_error == "", "a successful open must clear the failure reason"


def test_restore_reports_open_failure_reason(caplog):
    """A journal-open exception is named in the restore log, not just swallowed."""

    class _Tree:
        def reset(self, *_args, **_kwargs):
            pass

        def fail(self):
            pass

    ns = SimpleNamespace(
        _stage_tree=_Tree(),
        _stage_tree_pcid="i90",
        _stage_tree_error_pcid=None,
        _current="i90",
        wk=SimpleNamespace(busy=False),
    )
    ns._stage_plan_for = lambda _stem: (["load"], [])
    ns._reader_for_pick = lambda: None
    ns._journal_error = "ImportError: cannot import name 'journal'"
    ns._restore_stage_tree = App._restore_stage_tree.__get__(ns)

    with caplog.at_level(logging.INFO, logger="tcm_gui.app"):
        ns._restore_stage_tree(log_level=logging.INFO)

    assert "journal unavailable — ImportError" in caplog.text, (
        f"open-failure reason missing from log - {caplog.text!r}"
    )
