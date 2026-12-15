"""IO resilience of the plot page worker: transient OSErrors retry, real ones surface."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

import tcm_gui.sheet.plot as sheet_plot
from tcm_gui.sheet.plot import SheetPlotMixin


class _FakeSh:
    """Tk-scheduler double: jobs are stored, never run."""

    def winfo_exists(self) -> bool:
        return True

    def after(self, _ms, fn):
        return fn

    def after_cancel(self, _job) -> None:
        pass


class _Sheet(SheetPlotMixin):
    def __init__(self) -> None:
        self.sh = _FakeSh()
        self._init_plot()


@pytest.fixture()
def sheet() -> _Sheet:
    return _Sheet()


def test_transient_oserror_retries_then_succeeds(sheet, mocker):
    """Errno 22 (Windows' generic handle/IO failure) is retried instead of blanking the plot."""
    attempts: list[int] = []
    sentinel = object()

    def _load(*_args, **_kwargs):
        attempts.append(1)
        if len(attempts) < 3:
            raise OSError(22, "Invalid argument")
        return sentinel

    mocker.patch.object(sheet_plot, "load_plot_page", _load)
    mocker.patch.object(sheet_plot, "_PLOT_IO_RETRY_DELAYS_S", (0.0,))
    mocker.patch.object(sheet_plot, "_PLOT_IO_RETRIES", 2)
    result = sheet._load_page_with_io_retry(Path("x.txt"), {}, None, cancel=threading.Event(), pcid="i_01")
    assert result is sentinel, "the retried load's page must be returned"
    assert len(attempts) == 3, "two transient failures then one success"


def test_oserror_reraises_after_retry_limit(sheet, mocker):
    """A persistent IO failure still surfaces after the bounded retries."""
    attempts: list[int] = []

    def _load(*_args, **_kwargs):
        attempts.append(1)
        raise OSError(22, "Invalid argument")

    mocker.patch.object(sheet_plot, "load_plot_page", _load)
    mocker.patch.object(sheet_plot, "_PLOT_IO_RETRY_DELAYS_S", (0.0,))
    mocker.patch.object(sheet_plot, "_PLOT_IO_RETRIES", 2)
    with pytest.raises(OSError, match="Invalid argument"):
        sheet._load_page_with_io_retry(Path("x.txt"), {}, None, cancel=threading.Event())
    assert len(attempts) == sheet_plot._PLOT_IO_RETRIES + 1, "initial attempt + every retry"


def test_non_recoverable_error_is_not_retried(sheet, mocker):
    """A missing file is a real error: no retry, no delay."""
    attempts: list[int] = []

    def _load(*_args, **_kwargs):
        attempts.append(1)
        raise FileNotFoundError("gone")

    mocker.patch.object(sheet_plot, "load_plot_page", _load)
    with pytest.raises(FileNotFoundError):
        sheet._load_page_with_io_retry(Path("x.txt"), {}, None, cancel=threading.Event())
    assert len(attempts) == 1, "missing input must propagate immediately"


def test_cancelled_request_stops_retrying(sheet, mocker):
    """A user gesture sets the cancel event: the worker must not keep retrying."""
    attempts: list[int] = []
    cancel = threading.Event()

    def _load(*_args, **_kwargs):
        attempts.append(1)
        cancel.set()
        raise OSError(22, "Invalid argument")

    mocker.patch.object(sheet_plot, "load_plot_page", _load)
    mocker.patch.object(sheet_plot, "_PLOT_IO_RETRY_DELAYS_S", (0.0,))
    mocker.patch.object(sheet_plot, "_PLOT_IO_RETRIES", 2)
    with pytest.raises(OSError):
        sheet._load_page_with_io_retry(Path("x.txt"), {}, None, cancel=cancel)
    assert len(attempts) == 1, "cancelled work is not retried"
