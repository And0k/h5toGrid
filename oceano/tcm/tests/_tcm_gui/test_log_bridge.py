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
# *last* message that logger produced (see docs/project_developer_guide/GUI/decisions.md → log_bridge).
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
