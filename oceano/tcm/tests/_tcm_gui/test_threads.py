"""Dispatcher starts worker threads away from the Tk callback."""

import threading

from tcm_gui import _threads


def test_spawn_runs_target_on_a_worker_thread():
    done, seen = threading.Event(), {}

    def target():
        seen["thread"] = threading.current_thread()
        done.set()

    _threads.spawn(target)

    assert done.wait(2.0), "queued target must run"
    assert seen["thread"] is not threading.main_thread(), "work must not run on the caller (Tk) thread"


def test_ensure_dispatcher_is_idempotent():
    _threads.ensure_dispatcher()
    _threads.ensure_dispatcher()

    assert _threads._started is True, "the dispatcher is started exactly once"
