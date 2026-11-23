"""Caller-site reporting for the message-style logging adapter."""

import logging
from pathlib import Path

import pytest

from utils.log_init import LoggingContextFilter, LoggingStyleAdapter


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
