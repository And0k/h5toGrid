"""Start worker threads without ever blocking the Tk callback.

``Thread.start()`` waits until the new thread actually runs.  If another thread
holds the interpreter lock inside a long native call, that wait freezes the Tk
event loop for the whole duration (observed as a dead GUI while the main thread
sat in ``Thread.start``).  Requests are therefore queued to one long-lived
dispatcher thread, started at app startup while no competing threads exist;
GUI callbacks only enqueue and can never wait for thread creation.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable

_lf = logging.getLogger(__name__)

_queue: queue.Queue[Callable[[], None]] = queue.Queue()
_lock = threading.Lock()
_started = False


def _dispatch() -> None:
    """Start queued targets on their own daemon threads, forever."""
    while True:
        target = _queue.get()
        try:
            threading.Thread(target=target, daemon=True).start()
        except Exception:  # noqa: BLE001 - a failed start must not kill the dispatcher
            _lf.exception("Worker thread failed to start")


def ensure_dispatcher() -> None:
    """Start the dispatcher once; call at app startup before concurrent work."""
    global _started
    with _lock:
        if _started:
            return
        _started = True
    threading.Thread(target=_dispatch, name="tcm-dispatch", daemon=True).start()


def spawn(target: Callable[[], None]) -> None:
    """Queue *target* to be started on its own daemon thread (never blocks Tk)."""
    ensure_dispatcher()
    _queue.put(target)
