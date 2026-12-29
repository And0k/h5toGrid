"""Explicit GUI payloads and records.

``processing.run`` returns positional tuples whose optional tail varies with
mode: scan adds sync/burst maps, run adds calibration rebinds.  Normalising
those shapes once at the worker boundary keeps GUI handlers free of magic
indices.  Small named records also replace multi-value helper returns where
field names carry meaning.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, NamedTuple


class WorkerEventKind(StrEnum):
    """Stable worker→GUI result kinds routed by ``engine._RESULT_HANDLERS``."""

    SCAN_OK = "scan_ok"
    SCAN_ERROR = "scan_error"
    SCAN_CANCELLED = "scan_cancelled"
    SCAN_LIST = "scan_list"
    RUN_OK = "run_ok"
    RUN_ERROR = "run_error"


class ScanList(NamedTuple):
    """Parent-directory scan result: the original trigger plus its ``_raw`` anchors."""

    parent: str
    anchors: list[Path]


class DeviceMeta(NamedTuple):
    """Resolved device-metadata bundle: parsed content, directory, and file path."""

    content: dict[str, Any] | None = None
    device_dir: Path | None = None
    path: Path | None = None


class MetadataIdentity(NamedTuple):
    """Key deciding whether two tabs share one ``info_devices.yaml``."""

    device_path: str
    pcid: str | None


class DirtyTab(NamedTuple):
    """One tab requiring persistence on close."""

    stem: str
    config: bool
    metadata: bool


def _is_burst_map(value: Mapping[str, Any]) -> bool:
    """True when *value* maps stems to ``(burst_dt, burst_t)`` pairs."""
    sample = next(iter(value.values()), None)
    return isinstance(sample, tuple) and len(sample) == 2


class ScanResult(NamedTuple):
    """Scan payload: the four core fields plus optional sync/burst metadata."""

    processed: list[str]
    failed: list[str]
    last_cfg: Any
    collected: list[tuple[str, str, Any]]
    sync_result: dict[str, Any] | None = None
    bursts: dict[str, tuple[Any, Any]] | None = None

    @classmethod
    def from_raw(cls, result: Sequence[Any] | None) -> ScanResult:
        """Normalise the pipeline's positional scan tuple into named fields."""
        if isinstance(result, cls):
            return result
        if (n := len(result) if isinstance(result, Sequence) else -1) < 4:
            got = n if n >= 0 else repr(result)
            raise ValueError(f"scan result needs 4 core fields, got {got}")
        processed, failed, last_cfg, collected = result[:4]
        sync_result = bursts = None
        for extra in result[4:]:
            if not isinstance(extra, dict):
                continue
            if bursts is None and _is_burst_map(extra):
                bursts = extra
            elif sync_result is None:
                sync_result = extra
        return cls(processed, failed, last_cfg, collected, sync_result, bursts)


class RunResult(NamedTuple):
    """Run payload: the four core fields plus the calibration rebind map."""

    processed: list[str]
    failed: list[str]
    last_cfg: Any
    collected: list[tuple[str, str, Any]]
    rebinds: dict[str, Any] | None = None

    @classmethod
    def from_raw(cls, result: Sequence[Any] | None) -> RunResult:
        """Normalise the pipeline's positional run tuple into named fields."""
        if isinstance(result, cls):
            return result
        if (n := len(result) if isinstance(result, Sequence) else -1) < 4:
            got = n if n >= 0 else repr(result)
            raise ValueError(f"run result needs 4 core fields, got {got}")
        processed, failed, last_cfg, collected = result[:4]
        rebinds = result[4] if len(result) > 4 and isinstance(result[4], dict) else None
        return cls(processed, failed, last_cfg, collected, rebinds)


WorkerPayload = ScanResult | RunResult | ScanList | BaseException | None
WorkerEvent = tuple[WorkerEventKind, WorkerPayload]
