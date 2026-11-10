"""Worker scan log — one path field unless resolving a relative input adds information."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from tcm_gui.runtime import Runtime
from tcm_gui.worker import Worker


@pytest.mark.parametrize(
    ("relative", "expected_abspath", "test_description"),
    [
        pytest.param(False, False, "absolute scan path logs no duplicate abspath", id="absolute-input"),
        pytest.param(True, True, "relative scan path reports the resolved abspath", id="relative-input"),
    ],
)
def test_worker_scan_log_avoids_duplicate_abspath(
    tmp_path, monkeypatch, caplog, relative, expected_abspath, test_description
):
    """Worker scan should not repeat the same path as ``input`` and ``abspath``."""
    target = Path("data") / "_raw"
    if not relative:
        target = tmp_path / target
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Worker, "_setup", lambda self, _argv: None)

    def _no_files(*_args, **_kwargs):
        raise FileNotFoundError("no scan files in test")

    monkeypatch.setattr("tcm.csv_load.search_csv_files", _no_files)
    caplog.set_level(logging.INFO, logger="tcm_gui.worker")

    Worker(Runtime())._scan(["prog"], str(target))

    assert "Worker scan input=" in caplog.text, f"{test_description}: expected a Worker scan input log record"
    assert ("abspath=" in caplog.text) is expected_abspath, (
        f"{test_description}: expected_abspath={expected_abspath}, log={caplog.text!r}"
    )
