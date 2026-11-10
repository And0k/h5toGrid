"""Tests for tcm.recovery: retry selection, backoff, and pause-gate interaction."""

from __future__ import annotations

import pytest

import tcm.recovery as _recovery


class _FakeGate:
    """Minimal PauseGateLike double recording pause/wait/resume calls."""

    def __init__(self, *, paused: bool = False, recently_resumed: bool = False) -> None:
        self._paused = paused
        self._recently_resumed = recently_resumed
        self.calls: list[tuple[str, float | None]] = []

    @property
    def paused(self) -> bool:
        return self._paused

    def pause(self) -> None:
        self._paused = True
        self.calls.append(("pause", None))

    def resume(self) -> None:
        self._paused = False
        self.calls.append(("resume", None))

    def wait(self, timeout: float | None = None) -> bool:
        self.calls.append(("wait", timeout))
        return False

    def was_recently_resumed(self, window: float = 60.0) -> bool:
        return self._recently_resumed


class _Logger:
    """Logger double recording the call level and arguments."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, tuple[object, ...]]] = []

    def exception(self, msg: str, *args: object) -> None:
        self.calls.append(("exception", msg, args))

    def warning(self, msg: str, *args: object) -> None:
        self.calls.append(("warning", msg, args))

    def info(self, msg: str, *args: object) -> None:
        self.calls.append(("info", msg, args))


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        pytest.param(OSError(22, "Invalid argument"), True, id="oserror-errno-22"),
        pytest.param(PermissionError("locked"), True, id="permission-error"),
        pytest.param(FileNotFoundError("missing"), False, id="file-not-found"),
        pytest.param(NotADirectoryError("not-a-dir"), False, id="not-a-directory"),
        pytest.param(IsADirectoryError("is-a-dir"), False, id="is-a-directory"),
        pytest.param(ValueError("bad config"), False, id="value-error"),
    ],
)
def test_is_recoverable_io(exc: Exception, expected: bool) -> None:
    actual = _recovery.is_recoverable_io(exc)
    assert actual is expected, f"recoverability classification mismatch for {type(exc).__name__}: {exc!r}"


def test_retry_recoverable_retries_io_failures_then_reports_recovery() -> None:
    attempts: list[int] = []

    def op() -> str:
        attempts.append(1)
        if len(attempts) <= 2:
            raise OSError(22, "Invalid argument")
        return "ok"

    log, gate = _Logger(), _FakeGate()
    result = _recovery.retry_recoverable(
        op,
        label="load i_01",
        log=log,
        gate=gate,
        delays=(0.0,),
    )

    assert result == "ok", "operation must return the successful value"
    assert len(attempts) == 3, "two failures must be followed by a successful third attempt"
    assert [call[0] for call in log.calls] == ["exception", "warning", "info"], (
        "first failure logs a traceback, later failures log one line, success logs recovery"
    )
    assert (
        gate.calls
        == [
            ("pause", None),
            ("wait", 0.0),
            ("resume", None),
        ]
        * 2
    ), "each retry must pause, wait for the backoff, then auto-resume"


def test_retry_recoverable_propagates_non_io_error_without_retry() -> None:
    attempts: list[int] = []

    def op() -> None:
        attempts.append(1)
        raise ValueError("bad config")

    with pytest.raises(ValueError, match="bad config"):
        _recovery.retry_recoverable(op, label="load i_01", log=_Logger(), gate=_FakeGate())

    assert len(attempts) == 1, "non-IO errors must propagate immediately, without retry"


def test_retry_recoverable_does_not_retry_missing_file() -> None:
    attempts: list[int] = []

    def op() -> None:
        attempts.append(1)
        raise FileNotFoundError("gone")

    with pytest.raises(FileNotFoundError):
        _recovery.retry_recoverable(op, label="load i_01", log=_Logger(), gate=_FakeGate())

    assert len(attempts) == 1, "missing source files keep the existing skip semantics"


def test_retry_recoverable_skips_first_pause_after_recent_resume() -> None:
    attempts: list[int] = []

    def op() -> str:
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError(22, "Invalid argument")
        return "ok"

    log, gate = _Logger(), _FakeGate(recently_resumed=True)
    result = _recovery.retry_recoverable(op, label="load i_01", log=log, gate=gate, delays=(0.0,))

    assert result == "ok", "operation must recover after the immediate retry"
    assert gate.calls == [], "a recent user resume must skip the first auto-pause"
    assert [call[0] for call in log.calls] == ["exception", "info"], (
        "only the first failure gets a traceback; recovery is reported once"
    )


def test_retry_recoverable_uses_first_backoff_after_skipped_pause() -> None:
    attempts: list[int] = []

    def op() -> str:
        attempts.append(1)
        if len(attempts) <= 2:
            raise OSError(22, "Invalid argument")
        return "ok"

    gate = _FakeGate(recently_resumed=True)
    result = _recovery.retry_recoverable(
        op,
        label="load i_01",
        log=_Logger(),
        gate=gate,
        delays=(5.0, 10.0),
    )

    assert result == "ok", "operation must recover after the second retry"
    waits = [call for call in gate.calls if call[0] == "wait"]
    assert waits == [("wait", 5.0)], (
        "after a skipped first pause, the first actual backoff must use the first delay"
    )


def test_retry_recoverable_waits_when_gate_is_already_paused() -> None:
    attempts: list[int] = []

    def op() -> str:
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError(22, "Invalid argument")
        return "ok"

    gate = _FakeGate(paused=True)
    result = _recovery.retry_recoverable(op, label="load i_01", log=_Logger(), gate=gate, delays=(0.0,))

    assert result == "ok", "operation must recover after the paused gate auto-resumes"
    assert gate.calls == [("wait", 0.0), ("resume", None)], (
        "an already-paused gate must be waited on, then auto-resumed after the backoff"
    )


def test_retry_recoverable_sleeps_without_gui_gate(mocker) -> None:
    attempts: list[int] = []
    sleep = mocker.patch.object(_recovery.time, "sleep")
    mocker.patch.object(_recovery, "get_pause_gate", return_value=None)

    def op() -> str:
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError(22, "Invalid argument")
        return "ok"

    result = _recovery.retry_recoverable(op, label="load i_01", log=_Logger(), delays=(7.5,))

    assert result == "ok", "operation must recover without a GUI gate"
    assert len(attempts) == 2, "the first OSError must be followed by one successful retry"
    sleep.assert_called_once_with(7.5)
