"""log_bridge QueueHandler: dedup, freeze, install-once, cross-task persistence.

Split from test_gui_actions.py — GUI-thread log capture feeding the App log
widget (see docs/project_developer_guide/GUI/architecture.md §log_bridge).
"""

from __future__ import annotations

import logging
from queue import Empty, Queue

import utils.log_init


# --------------------------------------------------------------------------- #
# Log dedup: QueueHandler skips consecutive identical messages
# --------------------------------------------------------------------------- #


class TestQueueHandlerDedup:
    """QueueHandler.emit drops consecutive records with same (funcName, message)."""

    @staticmethod
    def _make_record(func: str, msg: str) -> logging.LogRecord:
        return logging.LogRecord("test", logging.INFO, "", 0, msg, (), None, func)

    def test_consecutive_duplicates_skipped(self):
        """Two identical records in a row → only one enqueued."""
        from tcm_gui.log_bridge import QueueHandler
        from tcm_gui.runtime import PauseGate

        q: Queue = Queue()
        gate = PauseGate()
        h = QueueHandler(q, gate)

        h.emit(self._make_record("func_a", "hello"))
        h.emit(self._make_record("func_a", "hello"))

        assert q.qsize() == 1, f"expected 1 record, got {q.qsize()}"

    def test_non_consecutive_same_message_passes(self):
        """A, B, A → all three pass (only consecutive dupes filtered)."""
        from tcm_gui.log_bridge import QueueHandler
        from tcm_gui.runtime import PauseGate

        q: Queue = Queue()
        gate = PauseGate()
        h = QueueHandler(q, gate)

        h.emit(self._make_record("func_a", "hello"))
        h.emit(self._make_record("func_a", "world"))
        h.emit(self._make_record("func_a", "hello"))

        assert q.qsize() == 3, f"expected 3 records, got {q.qsize()}"

    def test_different_funcname_not_deduped(self):
        """Same message from different functions → both pass."""
        from tcm_gui.log_bridge import QueueHandler
        from tcm_gui.runtime import PauseGate

        q: Queue = Queue()
        gate = PauseGate()
        h = QueueHandler(q, gate)

        h.emit(self._make_record("func_a", "hello"))
        h.emit(self._make_record("func_b", "hello"))

        assert q.qsize() == 2, f"expected 2 records, got {q.qsize()}"


# --------------------------------------------------------------------------- #
# Regression: LoggingStyleAdapter shares one mutable Message instance across
# log calls; QueueHandler must freeze the rendered text onto the record so
# deferred drain-time getMessage() returns the message that was actually
# logged at emit time, not whatever the shared Message was last mutated to.
# Without this freeze, every record from a given logger would render as the
# *last* message that logger produced (see docs/project_developer_guide/GUI/architecture.md → Log bridge invariants).
# --------------------------------------------------------------------------- #


class TestQueueHandlerFreezeMutableMessage:
    """QueueHandler.emit freezes the rendered text onto the LogRecord.

    :class:`utils.init.LoggingStyleAdapter` calls ``logger._log(level,
    self.message, ())`` — i.e. it passes the same ``Message`` instance to
    every log call and mutates its ``fmt``/``args`` in place.  By the time
    :func:`tcm_gui.log_bridge.drain` runs (later, on the GUI poll thread)
    ``record.msg`` would still point at that shared, by-then-mutated object,
    so ``record.getMessage()`` would return the *latest* rendered text rather
    than the one captured at emit time → every record from that logger
    collapses to the last message → appearance of duplicate log lines.

    Hydra's ``job_logging/colorlog`` formatter sidesteps this by rendering
    ``record.getMessage()`` once synchronously inside ``Formatter.format``.
    ``QueueHandler`` mirrors that contract by freezing the rendered text back
    onto the record (``record.msg = text; record.args = ()``).
    """

    def test_subsequent_records_render_orig_text_not_mutated(self):
        """Two consecutive log calls on one adapter → drain shows each original text."""
        from utils import init
        from tcm_gui.log_bridge import QueueHandler
        from tcm_gui.runtime import PauseGate

        q: Queue = Queue()
        gate = PauseGate()
        h = QueueHandler(q, gate)
        h.setLevel(logging.DEBUG)
        root = logging.getLogger()
        root.addHandler(h)
        root.setLevel(logging.DEBUG)
        try:
            lf = utils.log_init.LoggingStyleAdapter("test_freeze_message")

            def func_alpha():
                lf.info("alpha message {}", 1)

            def func_beta():
                lf.info("beta message {}", 2)

            func_alpha()
            func_beta()

            records: list[logging.LogRecord] = []
            while True:
                try:
                    records.append(q.get_nowait())
                except Empty:
                    break
        finally:
            root.removeHandler(h)

        assert len(records) == 2, f"expected 2 records, got {len(records)}"
        # Drain later — by then the shared Message's fmt/args are mutated to
        # "beta message {}".format(2).  Without emit-time freeze, BOTH records
        # would render as "beta message 2".
        drained = [(r.funcName, r.getMessage()) for r in records]
        assert drained == [
            ("func_alpha", "alpha message 1"),
            ("func_beta", "beta message 2"),
        ], f"text not frozen on record: drained={drained!r}"

    def test_consecutive_same_text_still_dedups_after_freeze(self):
        """Freeze preserves the consecutive-dedup invariant from TestQueueHandlerDedup."""
        from utils import init
        from tcm_gui.log_bridge import QueueHandler
        from tcm_gui.runtime import PauseGate

        q: Queue = Queue()
        gate = PauseGate()
        h = QueueHandler(q, gate)
        h.setLevel(logging.DEBUG)
        root = logging.getLogger()
        root.addHandler(h)
        root.setLevel(logging.DEBUG)
        try:
            lf = utils.log_init.LoggingStyleAdapter("test_freeze_dup")

            def func_same():
                lf.debug("repeated same")

            func_same()
            func_same()  # consecutive identical → dedup should drop this one
            func_same()

            records: list[logging.LogRecord] = []
            while True:
                try:
                    records.append(q.get_nowait())
                except Empty:
                    break
        finally:
            root.removeHandler(h)

        assert len(records) == 1, f"expected 1 record (consecutive dedup), got {len(records)}"
        assert records[0].getMessage() == "repeated same", (
            f"deduped record text wrong: {records[0].getMessage()!r}"
        )


class TestQueueHandlerFormatFailures:
    """A record that cannot survive stdlib %-formatting must still reach the GUI log.

    Regression: ``theme.py`` logged with ``{}``-style format strings on a plain
    stdlib logger, so ``rec.getMessage()`` raised TypeError inside
    ``QueueHandler.emit`` while the About dialog was being built — the dialog
    never opened and the line never reached ``App._log`` (console-only).
    """

    @staticmethod
    def _make_record(func: str, msg, args=(), level=logging.INFO, exc_info=None) -> logging.LogRecord:
        return logging.LogRecord("test", level, "", 0, msg, args, exc_info, func)

    def test_brace_style_message_still_queued(self):
        """``{}`` fmt + args on a plain logger → emit never raises, raw text queued."""
        from tcm_gui.log_bridge import QueueHandler
        from tcm_gui.runtime import PauseGate

        q: Queue = Queue()
        h = QueueHandler(q, PauseGate())
        raw = "DwmSetWindowAttribute(HWND={:#x}) → HRESULT={:#010x}"
        rec = self._make_record("_opt_into_dark_titlebar", raw, (5705430, 0))
        h.emit(rec)  # must not raise
        assert q.qsize() == 1, f"record lost on format failure: {q.qsize()}"
        assert q.get().getMessage() == raw, "raw text must survive a format failure"

    def test_mismatched_args_message_still_queued(self):
        """msg without % conversions + non-empty args → raw text still queued.

        The exact failure from the traceback: 'not all arguments converted
        during string formatting'.  The degraded raw text must reach the queue.
        """
        from tcm_gui.log_bridge import QueueHandler
        from tcm_gui.runtime import PauseGate

        q: Queue = Queue()
        h = QueueHandler(q, PauseGate())
        raw = "Scan: FileNotFoundError: No input files found matching B:\\cruises"
        rec = self._make_record("scan", raw, (1,))
        h.emit(rec)
        assert q.get().getMessage() == raw

    def test_drain_renders_exception_line(self):
        """Records with exc_info show the FULL traceback in drain — exact error location."""
        from tcm_gui.log_bridge import QueueHandler, drain
        from tcm_gui.runtime import PauseGate

        q: Queue = Queue()
        h = QueueHandler(q, PauseGate())
        try:
            raise FileNotFoundError("No input files found matching B:\\cruises\\x.txt")
        except FileNotFoundError as exc:
            rec = self._make_record(
                "_scan", "scan failed", exc_info=(FileNotFoundError, exc, exc.__traceback__)
            )
        h.emit(rec)

        class _FakeText:
            def __init__(self) -> None:
                self.parts: list[str] = []

            def insert(self, _end: str, text: str, _tag: str | None = None) -> None:
                self.parts.append(text)

        w = _FakeText()
        assert drain(q, w) == 1
        text = "".join(w.parts)
        assert "FileNotFoundError: No input files found matching B:\\cruises\\x.txt" in text
        assert "Traceback (most recent call last)" in text
        assert 'test_log_bridge.py", line' in text  # exact error location


class TestQueueHandlerPersistsAcrossTasks:
    """GUI-thread log calls reach the queue via the single persistent QueueHandler.

    Regression: previously the QueueHandler was installed *inside* the worker
    wrap (per-task) and removed afterwards, so log calls from GUI callbacks
    (e.g. ``_reload_coefs`` triggered by treeview interaction) silently went
    to the Stream/File handlers but never to the ScrolledText.  With the
    handler installed once at App startup, log records from the *main* thread
    — not just the worker thread — also reach ``log_queue``.  This test
    simulates that scenario without a worker thread: install once, log from
    the current thread, assert the record is queued.
    """

    def test_main_thread_logs_reach_queue_without_worker(self):
        from utils import init
        from tcm_gui.log_bridge import install
        from tcm_gui.runtime import PauseGate

        q: Queue = Queue()
        gate = PauseGate()
        h = install(q, gate)
        h.setLevel(logging.DEBUG)
        root = logging.getLogger()
        root.setLevel(logging.DEBUG)
        try:
            lf = utils.log_init.LoggingStyleAdapter("test_main_thread_reach")
            lf.error("coef table not found for {}", "incl_67")
            lf.warning("user edited coefs path")
        finally:
            root.removeHandler(h)

        records: list[logging.LogRecord] = []
        while True:
            try:
                records.append(q.get_nowait())
            except Empty:
                break
        # Two distinct messages → both enqueued (no dedup since func/text differ)
        texts = [r.getMessage() for r in records]
        assert "coef table not found for incl_67" in texts, (
            f"GUI-thread error log missing from queue; got {texts!r}"
        )
        assert "user edited coefs path" in texts, f"GUI-thread warning log missing from queue; got {texts!r}"

    def test_reset_dedup_allows_first_record_of_new_task(self):
        """reset_dedup() clears _last_key so the new task's first record is not swallowed.

        Scenario: same caller frame (identical funcName) emits the same message
        twice in a row.  Without reset, the second would be dropped as a
        consecutive duplicate.  After explicit :meth:`reset_dedup`, it is
        enqueued — modelling the boundary between two worker tasks where the
        trailing record of task A and leading record of task B happen to
        match: the GUI should still show both.
        """
        from tcm_gui.log_bridge import QueueHandler
        from tcm_gui.runtime import PauseGate

        def _emit_boundary(q: Queue, gate: PauseGate, *, reset: bool) -> int:
            """Install a handler, optionally reset dedup, emit once, return enq count."""
            q.queue.clear()  # fresh queue for each sub-test
            h = QueueHandler(q, gate)
            root = logging.getLogger()
            root.addHandler(h)
            root.setLevel(logging.DEBUG)
            try:
                # First emit seeds _last_key
                logging.getLogger("probe").info("boundary marker")
                if reset:
                    h.reset_dedup()
                # Second emit — identical (funcName='test_…? no — caller frame is
                # _emit_boundary, so funcName='_emit_boundary' both times)
                logging.getLogger("probe").info("boundary marker")
            finally:
                root.removeHandler(h)
            return q.qsize()

        # Without reset: the second identical record would be dropped as a dup → 1 record.
        n_no_reset = _emit_boundary(Queue(), PauseGate(), reset=False)
        assert n_no_reset == 1, (
            f"without reset_dedup the consecutive identical record must be dropped; got {n_no_reset}"
        )
        # With reset: the second record is enqueued → 2 records total.
        n_with_reset = _emit_boundary(Queue(), PauseGate(), reset=True)
        assert n_with_reset == 2, f"after reset_dedup the boundary record must enqueue; got {n_with_reset}"


def test_drain_limit_leaves_the_rest_queued():
    """A burst backlog drains in bounded batches so the Tk loop is never frozen."""
    from tcm_gui.log_bridge import QueueHandler, drain
    from tcm_gui.runtime import PauseGate

    q: Queue = Queue()
    h = QueueHandler(q, PauseGate())
    for k in range(5):
        h.emit(logging.LogRecord("test", logging.INFO, "", 0, f"m{k}", (), None, "run"))
    w = _TagText()

    assert drain(q, w, limit=2) == 2
    assert q.qsize() == 3, "the rest must stay queued for the next poll"
    assert drain(q, w) == 3
    assert q.empty()


def test_oversized_record_is_truncated_in_the_gui():
    """A DataFrame-sized message must never reach the Text widget whole."""
    from tcm_gui.log_bridge import _LOG_MSG_MAX, QueueHandler
    from tcm_gui.runtime import PauseGate

    q: Queue = Queue()
    h = QueueHandler(q, PauseGate())
    h.emit(logging.LogRecord("test", logging.INFO, "", 0, "x" * (_LOG_MSG_MAX * 2), (), None, "run"))

    msg = q.get_nowait().getMessage()
    assert len(msg) < _LOG_MSG_MAX + 100, "record text must be capped before it is queued"
    assert "truncated" in msg


def test_trim_log_drops_oldest_lines_and_shifts_index():
    """The widget cap deletes from the top and moves the stage index with it."""
    from unittest.mock import MagicMock

    from tcm_gui.app.engine import _LOG_KEEP_LINES, _LOG_MAX_LINES, AppEngineMixin

    host = AppEngineMixin()
    host._log = MagicMock()
    host._log.index.return_value = f"{_LOG_MAX_LINES + 500}.0"
    host._log_index = MagicMock()

    host._trim_log()

    drop = _LOG_MAX_LINES + 500 - _LOG_KEEP_LINES
    host._log.delete.assert_called_once_with("1.0", f"{drop + 1}.0")
    host._log_index.shift.assert_called_once_with(drop)


def test_trim_log_keeps_a_small_log_untouched():
    from unittest.mock import MagicMock

    from tcm_gui.app.engine import AppEngineMixin

    host = AppEngineMixin()
    host._log = MagicMock()
    host._log.index.return_value = "100.0"

    host._trim_log()

    host._log.delete.assert_not_called()


class _TagText:
    """Minimal Text stand-in capturing the tag of each inserted chunk."""

    def __init__(self) -> None:
        self.tags: list[str] = []

    def insert(self, _end: str, _text: str, tag: str | None = None) -> None:
        if tag:
            self.tags.append(tag)


def test_completion_summary_is_green_only_without_failures():
    from tcm_gui.log_bridge import QueueHandler, drain
    from tcm_gui.runtime import PauseGate

    def _tag_for(message: str) -> list[str]:
        q: Queue = Queue()
        h = QueueHandler(q, PauseGate())
        h.emit(logging.LogRecord("test", logging.INFO, "", 0, message, (), None, "run"))
        w = _TagText()
        drain(q, w)
        out: list[str] = []
        for tag in w.tags:
            out.extend(tag if isinstance(tag, tuple) else (tag,))
        return out

    assert "done" in _tag_for("[# Done] 1 probes: i66 ok"), "clean run summary must be green"
    assert "error" in _tag_for("[# Done] 1 probes: i66 ok | 3 failed (i70, i72, i75)"), (
        "failed run summary must be red"
    )
    assert "done" in _tag_for("Scan done — 1 config(s) collected"), "clean scan summary must be green"


def test_emit_freezes_current_cfg_per_record():
    """Each record carries the config active at emit time, even if drained later."""
    from tcm_gui import progress_bridge
    from tcm_gui.log_bridge import QueueHandler
    from tcm_gui.runtime import PauseGate

    q: Queue = Queue()
    h = QueueHandler(q, PauseGate())
    try:
        progress_bridge.set_cfg("i90")
        h.emit(logging.LogRecord("test", logging.INFO, "", 0, "first", (), None, "run"))
        progress_bridge.set_cfg("i67")
        h.emit(logging.LogRecord("test", logging.INFO, "", 0, "second", (), None, "run"))
    finally:
        progress_bridge.set_cfg(None)

    assert [rec.cfg for rec in (q.get_nowait(), q.get_nowait())] == ["i90", "i67"], (
        "config attribution must be frozen at emit time, not drain time"
    )


def test_drain_on_line_receives_pre_insert_index():
    """``on_line`` arrives before insertion with the index the record will occupy."""
    from tcm_gui.log_bridge import QueueHandler, drain
    from tcm_gui.runtime import PauseGate

    q: Queue = Queue()
    h = QueueHandler(q, PauseGate())
    h.emit(logging.LogRecord("test", logging.INFO, "", 0, "hello", (), None, "run"))

    events: list[tuple] = []

    class _Text:
        def index(self, idx: str) -> str:
            assert idx == "end-1c", f"unexpected index probe: {idx}"
            return "7.0"

        def insert(self, _end: str, text: str, _tag: str | None = None) -> None:
            events.append(("insert", text))

    w = _Text()
    drain(
        q,
        w,
        on_record=lambda rec: events.append(("record", rec.getMessage())),
        on_line=lambda rec, line: events.append(("line", line)),
    )

    kinds = [event[0] for event in events]
    assert kinds[:2] == ["record", "line"], f"on_line must run after on_record - {kinds!r}"
    assert kinds.index("line") < kinds.index("insert"), "on_line must precede insertion"
    assert ("line", "7.0") in events, f"line index mismatch - {events!r}"


def test_split_stage_prefix_only_matches_marked_boundaries():
    """The regex split applies to ``[#…]`` boundaries, never hashless warnings."""
    from tcm_gui.log_bridge import split_stage_prefix

    prefix, body = split_stage_prefix("[### Probe i90\u203aProc\u203aNaN out] NaN out")
    assert prefix == "[### Probe i90\u203aProc\u203aNaN out]", f"prefix split wrong: {prefix!r}"
    assert body == " NaN out", f"body split wrong: {body!r}"
    assert split_stage_prefix("plain body") == ("", "plain body"), "ordinary records must not split"
    warn = "[Probe i90\u203aProc] not monotone"
    assert split_stage_prefix(warn) == ("", warn), f"hashless warning prefix must not split - {warn!r}"


def _drain_chunks(h, q):
    """Drain *q* into a list of ``(text, tag)`` chunks."""
    from tcm_gui.log_bridge import drain

    chunks: list[tuple[str, object]] = []

    class W:
        def insert(self, _end: str, text: str, tag=None) -> None:
            chunks.append((text, tag))

    drain(q, W())
    return chunks


def test_stage_start_line_body_green_time_level():
    """Stage start: level-coloured timestamp, usual function colour, green body+prefix."""
    from tcm import stage_ctx
    from tcm_gui.log_bridge import QueueHandler, stage_level
    from tcm_gui.runtime import PauseGate

    assert stage_level("[# Done]") == 1, "probe/Done mark is level 1"
    assert stage_level("[## Probe i70\u203aLoad]") == 2, "stage mark is level 2"
    assert stage_level("[### Probe i70\u203aLoad\u203aRead]") == 3, "sublevel mark is level 3"

    q: Queue = Queue()
    h = QueueHandler(q, PauseGate())
    stage_ctx.clear()
    try:
        stage_ctx.set_probe("i70", 1, 1, 1, 1)
        stage_ctx.set_stage(1, "load")  # arms the stage boundary (no emit)
        # handle(), not emit(): only handle() runs the handler filters.
        h.handle(logging.LogRecord("test", logging.INFO, "", 0, "[2/2] probe i70", (), None, "run"))
    finally:
        stage_ctx.clear()
    chunks = _drain_chunks(h, q)

    assert any(
        text == "[## Probe i70\u203aLoad] " and isinstance(tag, tuple) and "stage2" in tag
        for text, tag in chunks
    ), f"stage prefix must carry the stage2 tag - {chunks!r}"
    assert any(
        text == "[2/2] probe i70\n" and isinstance(tag, tuple) and "stage2" in tag and "info" in tag
        for text, tag in chunks
    ), f"stage body must stay stage-green (keeping info for elide) - {chunks!r}"
    assert any(text.endswith(" ") and tag == ("info", "aligned") for text, tag in chunks), (
        f"stage timestamp must follow the log level - {chunks!r}"
    )
    assert any(text == "run\t" and tag == ("func", "aligned") for text, tag in chunks), (
        f"stage function name must keep the usual func colour - {chunks!r}"
    )


def test_warning_inside_stage_is_not_green():
    """A WARNING inside a stage keeps the warning colour on prefix and body.

    Regression for the user-visible bug: ``[Probe i66›Load›Time correction]
    not monotone: …`` was green; only stage-start messages may be green.
    """
    from tcm import stage_ctx
    from tcm_gui.log_bridge import QueueHandler
    from tcm_gui.runtime import PauseGate

    q: Queue = Queue()
    h = QueueHandler(q, PauseGate())
    stage_ctx.clear()
    try:
        stage_ctx.set_probe("i66", 1, 1, 1, 1)
        stage_ctx.set_stage(1, "load")
        # First record consumes the boundary mark; the next is a warning.
        h.handle(logging.LogRecord("test", logging.INFO, "", 0, "Loading i66", (), None, "run"))
        q.queue.clear()  # inspect only the warning record below
        h.handle(
            logging.LogRecord("test", logging.WARNING, "", 0, "not monotone: 7830/492170", (), None, "run")
        )
    finally:
        stage_ctx.clear()
    chunks = _drain_chunks(h, q)

    stage_tags = [
        tag
        for _text, tag in chunks
        if (isinstance(tag, tuple) and any("stage" in str(t) for t in tag))
        or (isinstance(tag, str) and "stage" in tag)
    ]
    assert not stage_tags, f"warning inside a stage must not be green - {chunks!r}"
    assert any(
        text == "[Probe i66\u203aLoad] not monotone: 7830/492170\n" and tag == ("warning", "aligned")
        for text, tag in chunks
    ), f"warning body+prefix must be warning-coloured - {chunks!r}"
    assert any(text.endswith(" ") and tag == ("warning", "aligned") for text, tag in chunks), (
        f"warning timestamp must be warning-coloured - {chunks!r}"
    )


def test_func_name_links_to_source_line(tmp_path):
    """The short func name stays visible but links to ``pathname:lineno``."""
    from tcm_gui.log_bridge import QueueHandler
    from tcm_gui.runtime import PauseGate

    src = tmp_path / "module.py"
    src.write_text("x = 1\n", encoding="utf-8")
    q: Queue = Queue()
    h = QueueHandler(q, PauseGate())
    h.emit(logging.LogRecord("test", logging.INFO, str(src), 42, "hello", (), None, "_extract"))
    chunks = _drain_chunks(h, q)

    text, tags = next((text, tags) for text, tags in chunks if text.startswith("_extract"))
    assert text == "_extract\t", f"func column must keep the short visible name: {text!r}"
    assert isinstance(tags, tuple) and {"srclink", "aligned"} <= set(tags), (
        f"func column must carry source-link and alignment tags: {tags!r}"
    )
    target = next(t.removeprefix("link:") for t in tags if str(t).startswith("link:"))
    assert target.endswith("#L42"), f"source link must point at the record line: {target!r}"


def test_debug_record_marks_every_chunk_for_elide():
    """A DEBUG record's timestamp, function, and message all carry the `debug` tag.

    Eliding only the message would leave the timestamp/function columns visible;
    the App's default filter requires every chunk of the row to collapse.
    """
    from tcm_gui.log_bridge import QueueHandler, drain
    from tcm_gui.runtime import PauseGate

    q: Queue = Queue()
    h = QueueHandler(q, PauseGate())
    h.emit(logging.LogRecord("test", logging.DEBUG, "", 0, "hidden detail", (), None, "run"))
    w = _TagText()
    drain(q, w)

    assert len(w.tags) == 3, f"expected timestamp/function/message chunks - {w.tags!r}"
    assert all(tag == "debug" or (isinstance(tag, tuple) and "debug" in tag) for tag in w.tags), (
        f"every debug chunk must be elidable - {w.tags!r}"
    )
