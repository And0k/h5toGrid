"""Caller-site reporting for the message-style logging adapter."""

import logging
from pathlib import Path

import pytest

from utils import log_init
from utils.log_init import (
    LoggingContextFilter,
    LoggingFilter_DuplicatesOption,
    LoggingStyleAdapter,
    context_tag,
    log_context,
)


@pytest.fixture()
def context_logger(caplog):
    """Logger with the adapter-style caller filter and captured records."""
    logger = logging.getLogger("test_log_init.context")
    logger.filters.clear()
    logger.addFilter(LoggingContextFilter())
    with caplog.at_level(logging.DEBUG, logger=logger.name):
        yield logger, caplog
    logger.filters.clear()


def test_context_filter_keeps_user_function_named_done(context_logger):
    logger, caplog = context_logger

    def done():
        logger.info("payload")

    done()

    record = next(r for r in caplog.records if r.getMessage() == "payload")
    assert record.funcName == "done", (
        f"user function named done must remain the call site: {record.funcName!r}"
    )


def test_logging_style_adapter_reports_user_caller(context_logger):
    logger, caplog = context_logger
    lf = LoggingStyleAdapter(logger)

    def caller():
        lf.info("payload")

    caller()

    record = next(r for r in caplog.records if r.getMessage() == "payload")
    assert record.funcName == "caller", f"adapter frame must be skipped: {record.funcName!r}"
    assert Path(record.pathname).name == Path(__file__).name, (
        f"pathname must point at the caller's file, not the adapter: {record.pathname!r}"
    )


# ── Task/file logging scope ──────────────────────────────────────────────


def test_log_context_merges_nested_scopes_and_restores():
    assert dict(log_init.current_context()) == {}
    with log_context(file="a.txt"):
        assert dict(log_init.current_context()) == {"file": "a.txt"}
        with log_context(probe="i1"):
            assert dict(log_init.current_context()) == {"file": "a.txt", "probe": "i1"}
        assert dict(log_init.current_context()) == {"file": "a.txt"}
    assert dict(log_init.current_context()) == {}, "exit must restore the previous scope"


def test_context_tag_renders_requested_keys_only():
    with log_context(file="a.txt", probe="i1"):
        assert context_tag("file") == " [file=a.txt]"
        assert context_tag("probe", "file") == " [probe=i1 file=a.txt]"
        assert context_tag("stage") == "", "unset keys must not render"
    assert context_tag("file") == "", "no scope ⇒ no tag"


class _Collect(logging.Handler):
    """Format records eagerly: the adapter reuses one Message, so caplog would see only the last."""

    def __init__(self):
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record):
        self.lines.append(record.getMessage())


@pytest.fixture()
def once_logger():
    """Adapter with the duplicates filter, collecting formatted lines synchronously."""
    logger = logging.getLogger("test_log_init.once")
    logger.handlers.clear()
    logger.filters.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addFilter(LoggingFilter_DuplicatesOption())
    out = _Collect()
    logger.addHandler(out)
    yield LoggingStyleAdapter(logger), out
    logger.handlers.clear()
    logger.filters.clear()


def test_filter_same_once_is_per_log_context(once_logger):
    lf, out = once_logger

    def op():
        lf.info("op applied{file}", {"file": context_tag("file"), "filter_same": "once"})

    with log_context(file="a.txt"):
        op()
        op()  # same file ⇒ suppressed
    with log_context(file="b.txt"):
        op()  # new file ⇒ logged
    op()
    op()  # no scope ⇒ once for all

    assert out.lines == ["op applied [file=a.txt]", "op applied [file=b.txt]", "op applied"]


def test_filter_same_once_memory_is_bounded(once_logger, monkeypatch):
    lf, out = once_logger
    monkeypatch.setattr(log_init, "_ONCE_MAX", 2)

    def op():
        lf.info("op{file}", {"file": context_tag("file"), "filter_same": "once"})

    for k in range(5):
        with log_context(file=f"{k}.txt"):
            op()
    with log_context(file="0.txt"):  # evicted scope logs again
        op()
    assert len(out.lines) == 6, "the once-seen set must drop the oldest scope, not grow forever"
