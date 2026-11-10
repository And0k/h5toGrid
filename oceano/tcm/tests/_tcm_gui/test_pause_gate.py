"""PauseGate: timeout-aware wait and recent-resume tracking."""

from __future__ import annotations

from tcm_gui.runtime import PauseGate


class TestPauseGate:
    """PauseGate state used by the recovery helper to avoid re-pausing after Continue."""

    def test_initially_unpaused_and_not_recently_resumed(self) -> None:
        gate = PauseGate()

        assert not gate.paused, "a fresh gate must be open"
        assert not gate.was_recently_resumed(), "a fresh gate has no resume timestamp"

    def test_wait_times_out_while_paused(self) -> None:
        gate = PauseGate()
        gate.pause()

        assert gate.wait(timeout=0.01) is False, "a paused gate must report the timeout"
        assert gate.paused, "a timed-out wait must not resume the gate by itself"

    def test_resume_marks_recent(self) -> None:
        gate = PauseGate()
        gate.pause()
        gate.resume()

        assert not gate.paused, "resume must open the gate"
        assert gate.was_recently_resumed(), "resume must record the timestamp used by recovery"

    def test_pause_clears_recent_resume(self) -> None:
        gate = PauseGate()
        gate.pause()
        gate.resume()
        gate.pause()

        assert gate.paused, "the second pause must close the gate"
        assert not gate.was_recently_resumed(), "a new pause invalidates the previous resume timestamp"
