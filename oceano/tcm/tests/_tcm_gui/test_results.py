"""Worker→GUI payload normalisation: named fields, optional tails."""

from __future__ import annotations

from pathlib import Path

import pytest

from tcm_gui.results import (
    DeviceMeta,
    DirtyTab,
    MetadataIdentity,
    RunResult,
    ScanList,
    ScanResult,
    WorkerEventKind,
)


def test_scan_result_separates_sync_and_bursts() -> None:
    raw = (
        ["p"],
        [],
        None,
        [("p", "p.yaml", None)],
        {"p": {"status": "ok"}},
        {"p": ("1s", "2s")},
    )

    scan = ScanResult.from_raw(raw)

    assert scan.collected == [("p", "p.yaml", None)]
    assert scan.sync_result == {"p": {"status": "ok"}}
    assert scan.bursts == {"p": ("1s", "2s")}


def test_scan_result_accepts_bursts_as_the_only_tail() -> None:
    scan = ScanResult.from_raw(([], [], None, [], {"p": ("1s", "2s")}))

    assert scan.sync_result is None
    assert scan.bursts == {"p": ("1s", "2s")}


def test_run_result_names_rebinds() -> None:
    run = RunResult.from_raw((["p"], [], None, [], {"p": {"coefs": "x"}}))

    assert run.rebinds == {"p": {"coefs": "x"}}


def test_core_fields_are_required() -> None:
    with pytest.raises(ValueError, match="4 core fields"):
        ScanResult.from_raw(([], [], None))
    with pytest.raises(ValueError, match="4 core fields"):
        RunResult.from_raw(([], [], None))


def test_none_result_is_value_error_not_type_error() -> None:
    """Pipeline ``None`` (binary full-run path) → ValueError, not ``len(None)``."""
    with pytest.raises(ValueError, match="4 core fields, got None"):
        ScanResult.from_raw(None)
    with pytest.raises(ValueError, match="4 core fields, got None"):
        RunResult.from_raw(None)


def test_scan_list_and_event_kind_are_explicit() -> None:
    scan_list = ScanList("parent", [Path("a"), Path("b")])

    assert scan_list.parent == "parent"
    assert scan_list.anchors == [Path("a"), Path("b")]
    assert WorkerEventKind.SCAN_LIST == "scan_list"


def test_worker_event_dispatch_is_named() -> None:
    from tcm_gui.app.engine import _RESULT_HANDLERS

    assert _RESULT_HANDLERS[WorkerEventKind.SCAN_LIST] == "_on_scan_list"
    assert _RESULT_HANDLERS[WorkerEventKind.RUN_OK] == "_on_run_done"


def test_app_helper_records_are_named() -> None:
    assert DeviceMeta(None, Path("d"), Path("p")).device_dir == Path("d")
    assert MetadataIdentity("/x", "i1").pcid == "i1"
    assert DirtyTab("s", True, False).metadata is False
