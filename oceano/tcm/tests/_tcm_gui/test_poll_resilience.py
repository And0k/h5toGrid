"""Poll-loop resilience: a failing GUI step must not strand a scan or kill the loop."""

from __future__ import annotations

import logging
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock

from tcm_gui.app import App


def _app() -> App:
    app = App.__new__(App)
    app._status_font_fitted = True
    app._poll_errors = set()
    app._scan_active = False
    app.root = MagicMock()
    return app


def test_poll_isolates_failing_step_and_reschedules():
    """A NameError in one step still reaches ``_poll_results`` and re-arms the timer."""
    app = _app()
    app._poll_dirty_tabs = MagicMock()
    app._poll_logs = MagicMock()
    app._poll_progress = MagicMock(side_effect=NameError("cur_o"))
    app._poll_results = MagicMock()
    app._report_poll_error = MagicMock()
    app._poll()
    app._report_poll_error.assert_called_once()
    assert app._report_poll_error.call_args.args[0] == "_poll_progress"
    app._poll_results.assert_called_once()
    app.root.after.assert_called_once_with(App.POLL, app._poll)


def test_poll_results_handler_crash_is_recovered():
    """A crashing result handler is logged and routed to the recovery hook."""
    app = _app()
    app.rt = SimpleNamespace(result_queue=Queue())
    app.rt.result_queue.put(("scan_ok", None))
    app._on_scan_ok = MagicMock(side_effect=NameError("cur_o"))
    app._recover_result_error = MagicMock()
    app._poll_results()
    app._recover_result_error.assert_called_once()
    kind, exc = app._recover_result_error.call_args.args
    assert kind == "scan_ok"
    assert isinstance(exc, NameError)


def test_report_poll_error_logs_full_trace_once(caplog):
    """Unique failures log their traceback once; repeats are deduped."""
    caplog.set_level(logging.ERROR)
    app = _app()
    app._surface_error = MagicMock()
    try:
        raise NameError("cur_o")
    except NameError as exc:
        app._report_poll_error("_poll_progress", exc)
        app._report_poll_error("_poll_progress", exc)
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert errors[0].exc_info is not None
    app._surface_error.assert_called_once()


def test_report_tk_exception_keeps_exc_info(caplog):
    """Tk callback failures reach ``drain`` with ``exc_info`` for the full traceback."""
    caplog.set_level(logging.ERROR)
    app = _app()
    app._surface_error = MagicMock()
    try:
        raise NameError("boom")
    except NameError as exc:
        app._report_tk_exception(NameError, exc, exc.__traceback__)
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert errors[0].exc_info is not None
    app._surface_error.assert_called_once()
