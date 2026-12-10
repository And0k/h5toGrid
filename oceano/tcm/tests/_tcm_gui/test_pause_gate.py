"""Pause must park workers without freezing the Tk main thread."""

from __future__ import annotations

import logging
import queue
import threading
import time

from tcm_gui.log_bridge import QueueHandler
from tcm_gui.runtime import PauseGate


def _record(message: str) -> logging.LogRecord:
    return logging.LogRecord("pause-test", logging.INFO, __file__, 1, message, (), None)


def test_pause_gate_does_not_block_main_thread():
    gate = PauseGate()
    gate.pause()
    started = time.monotonic()
    assert gate.wait(0.2) is True, "main thread must not be parked by PauseGate"
    assert time.monotonic() - started < 0.1, "main-thread gate.wait must return immediately"


def test_paused_worker_does_not_hold_the_logging_lock():
    gate = PauseGate()
    gate.pause()
    q: queue.Queue = queue.Queue()
    handler = QueueHandler(q, gate)
    entered, returned = threading.Event(), threading.Event()

    def _worker() -> None:
        entered.set()
        handler.handle(_record("worker"))
        returned.set()

    threading.Thread(target=_worker, daemon=True).start()
    assert entered.wait(1.0), "worker did not enter the handler"
    time.sleep(0.1)
    assert not returned.is_set(), "paused worker must stay parked"

    started = time.monotonic()
    handler.handle(_record("main"))
    elapsed = time.monotonic() - started
    assert elapsed < 0.5, f"main-thread log blocked for {elapsed:.3f}s behind a paused worker"
    main_rec = q.get_nowait()
    assert main_rec.getMessage() == "main", f"unexpected main record: {main_rec.getMessage()!r}"

    gate.resume()
    assert returned.wait(1.0), "worker did not resume after gate.resume()"
    assert q.get_nowait().getMessage() == "worker"
