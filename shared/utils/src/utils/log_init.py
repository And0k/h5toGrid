"""
Message-style layer of unified monorepo logging: str.format()-style records,
caller-context filters and duplicate-suppression options used at call sites
(``lf = LoggingStyleAdapter(__name__)``).  Handler/formatter/root-logger setup
lives in :mod:`utils.logging_config`.
"""

import logging
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

# Setup API implementation lives in logging_config; re-exported for legacy call sites
from .logging_config import apply_caller_frame, find_caller_frame, init_logging  # noqa: F401


@dataclass(repr=False)  # , slots=True
class Message:
    fmt: str
    args: tuple

    def __str__(self):
        try:
            return self.fmt.format(*self.args) if self.args else self.fmt
        except KeyError:  # allow dict argument
            try:
                return self.fmt.format_map(self.args[0])
            except IndexError:
                return (
                    self.fmt
                    + "\n- Bad format string!\n"
                    + (f"Logging arguments: {self.args}" if len(self.args) else "")
                )
        except (TypeError, IndexError):
            print("Logging error due to wrong format string:", self.fmt, "for arguments:", self.args)
            raise


# ── Task/file logging scope ──────────────────────────────────────────────
# Thread-local (ContextVar) identity of the work whose records these are:
# set at a pipeline boundary, read by context_tag() for message text and by
# LoggingFilter_DuplicatesOption for per-scope "once" suppression.
_ctx: ContextVar[Mapping[str, str]] = ContextVar("log_ctx", default={})
_ONCE_MAX = 1024  # bounded memory of the "once" dedup mode


def current_context() -> Mapping[str, str]:
    """Fields of the current task/file logging scope (empty outside one)."""
    return _ctx.get()


def context_tag(*keys: str) -> str:
    """Render `` [k=v …]`` for *keys* present in the current scope ('' if none).

    Use it in DEBUG/INFO texts that can interleave with other threads' records,
    so a line stays attributable to its probe/file.
    """
    ctx = _ctx.get()
    parts = [f"{k}={ctx[k]}" for k in keys if ctx.get(k)]
    return f" [{' '.join(parts)}]" if parts else ""


@contextmanager
def log_context(**fields: str) -> Iterator[Mapping[str, str]]:
    """Scope records to a task/file: nested calls merge, exit restores.

    ContextVars are thread-local: a worker thread must enter its own scope.
    ``{"filter_same": "once"}`` messages are suppressed per this scope.
    """
    token = _ctx.set({**_ctx.get(), **fields})
    try:
        yield _ctx.get()
    finally:
        _ctx.reset(token)


class LoggingContextFilter(logging.Filter):
    """Point ``record.funcName``/``lineno`` at the real call site through adapter layers."""

    # https://docs.python.org/3/howto/logging-cookbook.html

    def filter(self, record):
        if (frame := find_caller_frame(sys._getframe(1))) is not None:
            apply_caller_frame(record, frame)
        return True


class LoggingStyleAdapter(logging.LoggerAdapter):
    """
    Switch stdlib %-style to loguru {} format (str.format() style) in logging messages. Usage:
    logger = LoggingStyleAdapter(__name__)
    also prepends message with [self.extra['id']]
    """

    def __init__(self, logger, extra=None):
        if isinstance(logger, str):
            logger = logging.getLogger(logger)
        f = LoggingContextFilter()
        logger.addFilter(f)

        self.message = Message("", ())
        super().__init__(logger, extra or {})

    def process(self, msg, kwargs):
        try:
            extra_id = self.extra["id"]
        except KeyError:
            return msg, kwargs
        else:
            return f"[{extra_id}] {msg}", kwargs

    def log(self, level, msg, *args, **kwargs):
        if self.isEnabledFor(level):
            self.message.fmt, kwargs = self.process(msg, kwargs)
            self.message.args = args
            self.logger._log(level, self.message, (), **kwargs)


class LoggingFilter_DuplicatesOption(logging.Filter):
    """
    A logging filter that provides options to handle duplicate log messages.

    This filter can either suppress duplicate messages at regular intervals or
    append a counter showing how many times a message has been repeated.

    Usage:
        - To suppress duplicates: logger.info("message", {"filter_same": interval})
        - To show once per logging scope: logger.info("message", {"filter_same": "once"})
        - To add counter: logger.info("message", {"add_same_counter": interval})

    ``"once"`` keeps the first record of a message per :func:`log_context` scope
    (file/probe), so a per-chunk operation logs once per file instead of per chunk.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._lookup_lockup = {}
        self._once: dict[tuple, None] = {}  # seen (message, scope) keys, bounded

    def _once_only(self, msg: Message, msg_args0: Mapping) -> bool:
        """True only for the first record of this message in the current scope."""
        key = (
            msg.fmt,
            tuple(sorted((k, repr(v)) for k, v in msg_args0.items())),
            tuple(sorted(_ctx.get().items())),
        )
        if key in self._once:
            return False
        self._once[key] = None
        while len(self._once) > _ONCE_MAX:  # bounded: drop the oldest scope
            self._once.pop(next(iter(self._once)))
        return True

    def filter(self, record):
        """
        Filter log records based on duplicate handling configuration.

        Args:
            record: The log record to filter

        Returns:
            bool: True if the record should be logged, False otherwise
        """
        try:
            msg_args0 = (msg := record.msg).args[0]
            try:
                # Check for 'filter_same' option - suppresses duplicates
                log_interval = msg_args0.pop("filter_same")
                b_change_msg = False
            except KeyError:
                try:
                    # Check for 'add_same_counter' option - adds repetition counter
                    log_interval = msg_args0.pop("add_same_counter")
                    b_change_msg = True
                except KeyError:
                    # No duplicate handling options found - allow the message
                    b_change_msg = False
                    return True
            if log_interval == "once":
                return self._once_only(msg, msg_args0)
            # If interval is None or 1 (and not changing message), allow the message
            if log_interval is None or (log_interval == 1 and not b_change_msg):
                return True
        except TypeError:  # argument is not a dict => no filter options inside
            return True  # continue with general logging argument
        except (AttributeError, IndexError):
            return True  # Invalid message format - allow the message

        # Create a unique key for the message based on format and arguments
        current_log = (msg.fmt, tuple(msg_args0.items()))

        try:
            # Get the current count for this message
            cnt = self._lookup_lockup[current_log]
        except KeyError:
            # First occurrence of this message - initialize counter and allow
            self._lookup_lockup[current_log] = 0
            return True

        # Increment the counter for this message
        cnt += 1
        self._lookup_lockup[current_log] = cnt

        # If adding counter to message, modify the format string
        if b_change_msg:
            record.msg.fmt += f" (repeated {cnt})"

        # Return True only if we should log at this interval
        return not cnt % log_interval


def my_logging(name: str, logger: logging.Logger | None = None) -> LoggingStyleAdapter:
    """Adapter with duplicate suppression — ``lf = my_logging(__name__)``.

    The explicit *logger* wins over *name*, so both module loggers and ad-hoc
    loggers share one setup call.
    """
    lg = logger if logger is not None else logging.getLogger(name)
    lg.addFilter(LoggingFilter_DuplicatesOption())
    return LoggingStyleAdapter(lg)
