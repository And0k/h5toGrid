"""Unit tests for utils.logging_config extras used by tcm's declarative YAML."""

import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from utils.logging_config import (
    ColoredSafeFormatter,
    CustomLogger,
    colored_formatter,
    find_caller_frame,
    is_infra_frame,
    upgrade_loggers,
)


@pytest.fixture(autouse=True)
def _cleanup_pkg_ctx():
    """Reset module globals that upgrade_loggers caches across tests."""
    import utils.logging_config as lc

    yield
    lc._pkg_dir, lc._pkg_prefix = None, ""


def test_colored_formatter_strips_prefix_shows_module_func_lineno():
    fmtr = colored_formatter(
        fmt="%(asctime)s|%(name)s.%(funcName)s:%(lineno)d|%(levelname)s|%(message)s",
        datefmt="%H:%M:%S",
        package_prefix="tcm.",
    )
    rec = logging.LogRecord("tcm.gui._help", logging.DEBUG, "p.py", 425, "Loaded %d entries", (85,), None)
    rec.funcName = "_load"
    out = fmtr.format(rec)
    assert "gui._help._load:425" in out  # prefix stripped, location shown
    assert not out.startswith("tcm.")


def test_colored_formatter_is_colorlog_composed():
    if ColoredSafeFormatter is None:
        pytest.skip("colorlog not installed")
    fmtr = colored_formatter(fmt="%(log_color)s%(message)s", package_prefix="")
    assert isinstance(fmtr, ColoredSafeFormatter)
    rec = logging.LogRecord("m", logging.ERROR, "p.py", 1, "err", (), None)
    assert "\x1b[" in fmtr.format(rec)  # ANSI colour codes present


def test_upgrade_loggers_reclasses_existing(caplog):
    lg = logging.getLogger("tcm.upgrade_probe")
    assert type(lg) is not CustomLogger  # plain stdlib logger created at import time

    n = upgrade_loggers("tcm.")

    assert n >= 1
    assert type(lg) is CustomLogger


def test_custom_logger_reports_exception_origin_lineno():
    lg = logging.getLogger("tcm.lineno_probe")  # must exist before upgrade (see docstring)
    records: list[logging.LogRecord] = []

    class Cap(logging.Handler):
        def emit(self, record):
            records.append(record)

    lg.handlers[:] = [Cap()]
    lg.setLevel(logging.DEBUG)
    upgrade_loggers("tcm.")
    try:
        raise ValueError("boom")
    except ValueError:
        origin_lineno = sys.exc_info()[2].tb_lineno  # the ``raise`` line above
        lg.error("failed", exc_info=True)

    assert type(lg) is CustomLogger
    assert getattr(records[0], "_original_lineno", None) == origin_lineno


def _fake_frame(filename: str, name: str = "f", back=None) -> SimpleNamespace:
    """Minimal frame stand-in for the infra/caller tests."""
    return SimpleNamespace(f_code=SimpleNamespace(co_filename=filename, co_name=name), f_back=back)


@pytest.mark.parametrize(
    "filename",
    [
        pytest.param(str(Path(logging.__file__)), id="stdlib-logging"),
        pytest.param(r"tcm\stage_ctx.py", id="stage-context"),
        pytest.param(r"shared\utils\src\utils\log_init.py", id="adapter-layer"),
        pytest.param(r"shared\utils\src\utils\logging_config.py", id="handler-setup"),
        pytest.param(r"tcm\states.py", id="stage-states"),
    ],
)
def test_is_infra_frame_skips_only_infrastructure(filename):
    assert is_infra_frame(_fake_frame(filename)), f"expected infrastructure frame for {filename!r}"


@pytest.mark.parametrize(
    "filename",
    [
        pytest.param(r"tcm\processing.py", id="pipeline-module"),
        pytest.param(r"tcm\user\helpers.py", id="user-module"),
        pytest.param(r"scripts\my_done.py", id="user-script"),
    ],
)
def test_is_infra_frame_keeps_user_files(filename):
    assert not is_infra_frame(_fake_frame(filename)), f"user frame {filename!r} must not be skipped"


def test_find_caller_frame_skips_infra_chain():
    caller = _fake_frame(r"tcm\processing.py", "run_processing")
    infra = _fake_frame(r"tcm\stage_ctx.py", "done", back=caller)
    logging_frame = _fake_frame(str(Path(logging.__file__)), "_log", back=infra)

    assert find_caller_frame(logging_frame) is caller, "infra frames must be skipped"


def test_find_caller_frame_keeps_user_function_named_done():
    frame = _fake_frame(r"tcm\user\helpers.py", "done")

    assert find_caller_frame(frame) is frame, "generic user function name must not be filtered"
