"""Paused-Scan Run button: continue / stop / run-on-found choice."""

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

from tcm_gui.app.run import AppRunMixin


class _Gate:
    """PauseGate stand-in recording transitions."""

    def __init__(self) -> None:
        self.paused = True
        self.calls: list[str] = []

    def pause(self) -> None:
        self.paused = True
        self.calls.append("pause")

    def resume(self) -> None:
        self.paused = False
        self.calls.append("resume")


def _host(choice: str) -> tuple[AppRunMixin, _Gate]:
    host = AppRunMixin()
    host.wk = SimpleNamespace(busy=True)
    host.rt = SimpleNamespace(pause_gate=(gate := _Gate()), scan_cancel=threading.Event())
    host._run_active = False
    host._scan_cancel_requested = False
    host._pending_run = False
    host._pages = {}
    host._cancel_probe_tasks = MagicMock()
    host._run_btn = MagicMock()
    host._ask_scan_action = lambda: choice
    return host, gate


def test_continue_resumes_the_scan_without_cancelling():
    host, gate = _host("continue")

    host._choose_after_paused_scan()

    assert gate.calls == ["resume"]
    assert not host.rt.scan_cancel.is_set(), "continuing must not cancel"
    assert host._pending_run is False


def test_stop_cancels_and_resumes_so_the_worker_reaches_a_checkpoint():
    host, gate = _host("stop")

    host._choose_after_paused_scan()

    assert host.rt.scan_cancel.is_set()
    assert gate.calls == ["resume"], "a paused worker must be released to see the cancel"
    assert host._pending_run is False
    assert host._scan_cancel_requested is True
    host._cancel_probe_tasks.assert_called_once()


def test_run_queues_a_run_after_the_cancelled_scan():
    host, _gate = _host("run")

    host._choose_after_paused_scan()

    assert host._pending_run is True
    assert host.rt.scan_cancel.is_set()


def test_dismissed_dialog_leaves_the_scan_paused():
    host, gate = _host("cancel")

    host._choose_after_paused_scan()

    assert gate.calls == []
    assert not host.rt.scan_cancel.is_set()


def test_pending_run_starts_when_the_worker_is_gone():
    host, _gate = _host("run")
    host.wk.busy = False
    host._pending_run = True
    host._on_run = MagicMock()

    host._start_pending_run()

    assert host._pending_run is False
    host._on_run.assert_called_once()


def test_pending_run_waits_while_the_worker_is_alive():
    host, _gate = _host("run")
    scheduled: list = []
    host.root = SimpleNamespace(after=lambda _ms, cb: scheduled.append(cb))
    host._pending_run = True
    host._on_run = MagicMock()

    host._start_pending_run()

    host._on_run.assert_not_called()
    assert scheduled, "must retry until the scan thread exits"
