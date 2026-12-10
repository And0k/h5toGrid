"""Shared state: queues, progress snapshots, pause gate."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from queue import Queue
from typing import Any

from tcm import _constants

from .progress_bank import ProgressBank
from .results import WorkerEvent


class PauseGate:
    """Freeze/resume worker at log/tqdm checkpoints; recovery backoff also uses it."""

    __slots__ = ("_ev", "_resumed_at")

    def __init__(self) -> None:
        self._ev = threading.Event()
        self._ev.set()
        self._resumed_at: float | None = None

    def pause(self) -> None:
        self._ev.clear()
        self._resumed_at = None

    def resume(self) -> None:
        self._resumed_at = time.monotonic()
        self._ev.set()

    def wait(self, timeout: float | None = None) -> bool:
        """Block workers at a checkpoint; the Tk main thread is never frozen.

        PauseGate is also used from the logging handler.  A main-thread log must
        never wait here: Tk has to keep repainting the Pause/Resume label and
        processing input even while every worker is parked.
        """
        if threading.current_thread() is threading.main_thread():
            return True
        return self._ev.wait(timeout)

    @property
    def paused(self) -> bool:
        return not self._ev.is_set()

    def was_recently_resumed(self, window: float = _constants.RECENT_RESUME_WINDOW_S) -> bool:
        """True when :meth:`resume` ran within *window* seconds."""
        return self._resumed_at is not None and time.monotonic() - self._resumed_at <= window


@dataclass
class ProgressState:
    """Worker writes, GUI reads (lock-guarded).

    :param _clear_status: one-shot flag — :meth:`clear_and_reset` sets it,
        :meth:`consume_clear` atomically reads-and-resets it.  Used at probe
        boundaries so the GUI poll can wipe stale stage text without touching
        it in every idle tick.
    """

    current: int = 0
    total: int = 0
    desc: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _clear_status: bool = field(default=False, repr=False)

    def set(self, cur: int, tot: int, desc: str = "") -> None:
        with self._lock:
            self.current, self.total, self.desc = cur, tot, desc

    def snapshot(self) -> tuple[int, int, str]:
        with self._lock:
            return self.current, self.total, self.desc

    def clear_and_reset(self) -> None:
        """Reset to idle *and* signal the GUI to clear status text once."""
        with self._lock:
            self.current, self.total, self.desc = 0, 0, ""
            self._clear_status = True

    def consume_clear(self) -> bool:
        """Atomically check-and-reset the clear-status flag (GUI thread)."""
        with self._lock:
            if self._clear_status:
                self._clear_status = False
                return True
            return False


@dataclass
class Runtime:
    """Passed to every worker thread."""

    log_queue: Queue = field(default_factory=Queue)
    result_queue: Queue[WorkerEvent] = field(default_factory=Queue)
    # ``Return.PLOT`` headless contract: the sink is invoked in the worker and
    # must not touch Tk.  Normal GUI Run no longer publishes plot arrays here.
    plot_queue: Queue = field(default_factory=Queue)
    plot_sink: Callable[[Any, dict, str], None] | None = field(default=None, repr=False)
    # Post-Write output descriptors (``tcm._xr.plot.RunPlotMeta``); small,
    # immutable and keyed by pcid so multi-probe runs do not cross-wire tabs.
    run_plot_meta: Any | None = None
    run_plot_meta_by_pcid: dict[str, Any] = field(default_factory=dict)
    progress_overall: ProgressState = field(default_factory=ProgressState)
    progress_stage: ProgressState = field(default_factory=ProgressState)
    # Stage-owned chunk counter for the stage tree: unlike progress_stage it is
    # never overwritten by tqdm/dask task progress, so Binning/save rows keep
    # the bin index even while a task-level bar runs.
    progress_chunk: ProgressState = field(default_factory=ProgressState)
    progress_bank: ProgressBank = field(default_factory=ProgressBank)
    pause_gate: PauseGate = field(default_factory=PauseGate)
    # Set to stop a running Scan at its next checkpoint (Run preemption from the
    # paused-Scan dialog).  Cleared when a new Scan or Run starts.
    scan_cancel: threading.Event = field(default_factory=threading.Event)
    # Summary tail of the terminal ``[# Done]`` boundary, reused by the path caption.
    run_summary: str = ""
    # Cross-thread probe identity for the search-path caption.
    probe_id: str = ""
    # QueueHandler installed once at GUI startup on the root logger so log
    # records from GUI callbacks (main thread) AND worker tasks (background
    # thread) both reach the ScrolledText.  Worker resets dedup state per task.
    queue_handler: QueueHandler | None = field(default=None, repr=False)  # noqa: F821
    # Simplified (non-full) GUI mode — Scan writes ``out`` binning overrides
    # (:data:`tcm_gui.cli_cfg.SIMPLE_OUT_DEFAULTS`) into generated run YAMLs
    # unless the command line overrides them.  Run and full mode keep the
    # YAML values or the full-mode schema defaults.
    full_mode: bool = False
    # ``out`` section overrides applied only to newly generated run YAMLs
    # (Scan), never to the base config that existing YAMLs merge over.  Empty
    # in Run/full mode, so omitted YAML keys keep the structured defaults.
    config_gen_out: dict = field(default_factory=dict)
    # Scan sidecars keyed by exact ``input.path``: canonical data columns for
    # ``input.min``/``input.max`` and the pre-Run Load chunk plan.  Cleared at
    # Scan start so a failed scan cannot leave stale values.
    scan_columns: dict[str, tuple[str, ...]] = field(default_factory=dict)
    scan_chunks: dict[str, int] = field(default_factory=dict)
    # Per-scan staged probe snapshots keyed by exact ``input.path``.  This is
    # the source of truth for partial GUI fill and re-probe avoidance; derived
    # scan_columns/scan_chunks are kept for existing consumers.
    scan_metadata: dict[str, object] = field(default_factory=dict)
