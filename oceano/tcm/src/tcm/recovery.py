"""Recoverable IO retry policy shared by the CLI and processing pipeline.

A disk/IO failure (``OSError``) is treated as transient: pause the worker,
back off exponentially, and retry the *same* operation.  Non-IO errors and
missing input files propagate unchanged, so callers keep their existing skip
semantics.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Protocol, TypeVar

from . import _constants

T = TypeVar("T")

_NON_RECOVERABLE_OS_ERRORS = (FileNotFoundError, NotADirectoryError, IsADirectoryError)


class PauseGateLike(Protocol):
    """Minimal pause gate contract used by :func:`retry_recoverable`."""

    @property
    def paused(self) -> bool: ...

    def pause(self) -> None: ...

    def resume(self) -> None: ...

    def wait(self, timeout: float | None = None) -> bool: ...

    def was_recently_resumed(self, window: float = _constants.RECENT_RESUME_WINDOW_S) -> bool: ...


class LoggerLike(Protocol):
    """Subset of the logging adapter used by the retry helper."""

    def exception(self, msg: str, *args: object) -> None: ...

    def warning(self, msg: str, *args: object) -> None: ...

    def info(self, msg: str, *args: object) -> None: ...


def is_recoverable_io(exc: Exception) -> bool:
    """True for transient disk/IO failures, false for missing or invalid paths."""
    return isinstance(exc, OSError) and not isinstance(exc, _NON_RECOVERABLE_OS_ERRORS)


def get_pause_gate() -> PauseGateLike | None:
    """Return the GUI pause gate when the GUI bridge is active, else ``None``."""
    try:
        from tcm_gui import progress_bridge
    except ImportError:
        return None
    runtime = progress_bridge.get_runtime()
    return getattr(runtime, "pause_gate", None) if runtime is not None else None


def retry_recoverable(  # noqa: UP047 — TypeVar keeps Python 3.11 compatibility
    op: Callable[[], T],
    *,
    label: str,
    log: LoggerLike,
    gate: PauseGateLike | None = None,
    delays: Sequence[float] = _constants.RECOVERY_DELAYS_S,
    recoverable: Callable[[Exception], bool] = is_recoverable_io,
    before_retry: Callable[[], None] | None = None,
) -> T:
    """Run *op*, retrying recoverable failures until it succeeds.

    The first failure logs a full traceback; later failures log one line.
    Before each retry the worker pauses on *gate* (or sleeps when the GUI is
    absent) for the current backoff delay.  A recent user resume skips the
    first pause so the operation retries immediately after Resume.

    :param op: Zero-argument callable that performs the operation.
    :param label: Human-readable operation name for log messages.
    :param log: Logger with ``exception``/``warning``/``info`` methods.
    :param gate: Optional pause gate; discovered from the GUI bridge by default.
    :param delays: Backoff delays in seconds; the last value repeats.
    :param recoverable: Predicate deciding whether an exception is retryable.
    :param before_retry: Optional hook run before each backoff (e.g. reset progress).
    :return: The value returned by *op*.
    :raises Exception: Any non-recoverable exception from *op*.
    """
    attempt = 0
    pause_count = 0
    while True:
        try:
            result = op()
        except Exception as exc:
            if not recoverable(exc):
                raise
            if attempt == 0:
                log.exception("{} failed; retrying until success", label)  # noqa: PLE1205 — str.format logger
            else:
                log.warning("{} retry {} after: {}", label, attempt + 1, exc)  # noqa: PLE1205 — str.format logger
            if before_retry is not None:
                before_retry()
            if _wait_before_retry(
                gate if gate is not None else get_pause_gate(),
                delay=delays[min(pause_count, len(delays) - 1)],
                attempt=attempt,
            ):
                pause_count += 1
            attempt += 1
        else:
            if attempt:
                log.info(  # noqa: PLE1205 — str.format logger
                    "{} recovered after {} retr{}", label, attempt, "y" if attempt == 1 else "ies"
                )
            return result


def _wait_before_retry(gate: PauseGateLike | None, *, delay: float, attempt: int) -> bool:
    """Pause or sleep for *delay* before the next attempt.

    Returns ``True`` when a backoff actually happened.  A recent user resume
    skips the first auto-pause: the user just asked to resume, so retry
    immediately instead of freezing again.  Later failures still back off.
    """
    if gate is None:
        time.sleep(delay)
        return True
    if attempt == 0 and not gate.paused and gate.was_recently_resumed():
        return False
    if not gate.paused:
        gate.pause()
    if not gate.wait(timeout=delay) and gate.paused:
        gate.resume()
    return True
