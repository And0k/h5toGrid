"""Dump all thread stacks when the Tk main loop stops ticking.

A GUI hang (deadlock, GIL starvation inside a native call) leaves no Python
traceback by itself.  The main poll beats a heartbeat; a daemon watchdog writes
``faulthandler`` stacks of every thread to a file once the beat goes stale,
capped per stall so one hang cannot fill the disk.  The next beat closes the
stall and re-arms the dumper.
"""

from __future__ import annotations

import faulthandler
import threading
import time
from collections.abc import Callable
from pathlib import Path


class HangWatch:
    """Heartbeat watchdog: ``beat()`` from the Tk poll, stacks dumped on a stall."""

    def __init__(
        self,
        path: Path,
        stall_s: float = 30.0,
        tick_s: float = 5.0,
        max_dumps: int = 3,
        clock: Callable[[], float] = time.monotonic,
        dump: Callable[[], None] | None = None,
    ) -> None:
        self.path = Path(path)
        self.stall_s = stall_s
        self.tick_s = tick_s
        self.max_dumps = max_dumps
        self._clock = clock
        self._dump = dump
        self._last = clock()
        self._dumps = 0
        self._stop = threading.Event()
        self._thr: threading.Thread | None = None

    def beat(self) -> None:
        """Main-thread liveness signal (called from the 300 ms poll)."""
        self._last = self._clock()
        self._dumps = 0  # a fresh beat closes the stall

    def stalled(self) -> float:
        """Seconds since the last beat."""
        return self._clock() - self._last

    def check(self) -> bool:
        """Dump once when stalled; True when a dump was written."""
        if self.stalled() < self.stall_s or self._dumps >= self.max_dumps:
            return False
        self._dumps += 1
        if (dump := self._dump) is not None:
            dump()
        else:
            with self.path.open("a", encoding="utf-8") as fh:
                faulthandler.dump_traceback(file=fh, all_threads=True)
        return True

    def _loop(self) -> None:
        while not self._stop.wait(self.tick_s):
            self.check()

    def start(self) -> None:
        """Start the watchdog thread once."""
        if self._thr is not None:
            return
        self._thr = threading.Thread(target=self._loop, name="tcm-hangwatch", daemon=True)
        self._thr.start()

    def stop(self) -> None:
        """Ask the watchdog thread to exit (daemon: never blocks app close)."""
        self._stop.set()
