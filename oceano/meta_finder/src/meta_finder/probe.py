"""Staged, read-once text-file metadata for Scan and GUI partial states.

The legacy :func:`meta_finder.data_proc_funcs.probe_text_file` returns one flat
probe.  Scan/UI consumers need independent stage outcomes instead: a failed
burst must not hide discovered columns or edges, and cancellation must return
the last successful snapshot.  This module defines that contract and the
minimal shared sample used to build it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class ProbeStage(StrEnum):
    """Independent stages of a text-file probe."""

    LAYOUT = "layout"
    COLUMNS = "columns"
    EDGES = "edges"
    BURST = "burst"
    PREVIEW = "preview"
    PLOT = "plot"


class StageStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    OK = "ok"
    FAILED = "failed"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class StageOutcome:
    """Result of one probe stage; ``error`` is diagnostic text, never raised."""

    status: StageStatus = StageStatus.PENDING
    error: str | None = None


@dataclass(frozen=True, slots=True)
class FileSample:
    """One physical head/tail sample of a text source.

    ``head_lines`` is intentionally retained: burst detection and plot preview
    may consume the same bounded window instead of reopening the file.
    """

    path: Path
    identity: tuple[str, int, int] | None = None
    head_lines: tuple[str, ...] = ()
    tail_line: str | None = None
    separator: str | None = None
    encoding: str | None = None
    file_size: int | None = None
    sample_bytes: int | None = None
    sample_newlines: int | None = None


@dataclass(slots=True)
class ProbeSnapshot:
    """Partial probe result; every stage is independently applicable."""

    path: Path
    sample: FileSample | None = None
    layout: dict[str, Any] | None = None
    columns: tuple[str, ...] = ()
    time_info: tuple[str, str, int | str, int | str] | None = None
    stages: dict[ProbeStage, StageOutcome] = field(default_factory=dict)

    def stage(self, stage: ProbeStage) -> StageOutcome:
        return self.stages.get(stage, StageOutcome())

    def set_stage(self, stage: ProbeStage, status: StageStatus, error: str | None = None) -> None:
        self.stages[stage] = StageOutcome(status=status, error=error)

    def done(self, stages: tuple[ProbeStage, ...]) -> bool:
        """True when every requested stage is terminal."""
        terminal = {StageStatus.OK, StageStatus.FAILED, StageStatus.SKIPPED, StageStatus.CANCELLED}
        return all(self.stage(stage).status in terminal for stage in stages)


def _file_identity(path: Path) -> tuple[str, int, int] | None:
    try:
        stat = path.stat()
        return str(path.resolve()), stat.st_mtime_ns, stat.st_size
    except OSError:
        return None


def _density_sample(path: Path, sample_bytes: int = 1_000_000) -> tuple[int | None, int | None, int | None]:
    """Return ``(file_size, sample_bytes, sample_newlines)`` for a loose file."""
    try:
        file_size = path.stat().st_size
        n = min(file_size, sample_bytes)
        if not n:
            return file_size, 0, 0
        with path.open("rb") as fp:
            return file_size, n, fp.read(n).count(b"\n")
    except OSError:
        return None, None, None


def read_probe_sample(
    path: str | Path,
    *,
    encoding: str | None = None,
    sep: str | None = None,
    max_lines: int | None = None,
    skip_header: int | None = None,
) -> FileSample | None:
    """Read one bounded head/tail window and a cheap density sample.

    Archives reuse :func:`read_file_lines_universal`; loose files use the same
    reader and add physical-size/newline statistics.  No pandas/CSV parsing
    happens here.
    """
    from data_layout import archive_paths as layout_ap

    from .data_proc_funcs import EDGE_TOP_WINDOW, read_file_lines_universal

    p = Path(path)
    if not layout_ap.is_archive_composite(p) and not p.is_file():
        return None
    head_limit = max(EDGE_TOP_WINDOW, int(max_lines or 0))
    if layout_ap.is_archive_composite(p):
        split = layout_ap.split_archive_path(p)
        if split is None:
            return None
        dir_archive, rel_path = split
        file_size = sample_bytes = sample_newlines = None
    else:
        dir_archive, rel_path = p.parent, Path(p.name)
        file_size, sample_bytes, sample_newlines = _density_sample(p)
    lines, tail, error = read_file_lines_universal(
        Path(dir_archive),
        rel_path,
        max_lines=head_limit,
        skip_nan_rows=True,
        encoding=encoding,
        sep=sep,
        skip_header=skip_header,
    )
    if error and not lines:
        return None
    return FileSample(
        path=p,
        identity=_file_identity(p) if not layout_ap.is_archive_composite(p) else None,
        head_lines=tuple(lines),
        tail_line=tail,
        separator=sep,
        encoding=encoding,
        file_size=file_size,
        sample_bytes=sample_bytes,
        sample_newlines=sample_newlines,
    )


def snapshot_from_text_probe(
    path: str | Path,
    probe: Any,
    *,
    sample: FileSample | None = None,
    edges_requested: bool = True,
    burst_requested: bool = True,
) -> ProbeSnapshot:
    """Map a legacy flat ``TextFileProbe`` to independent stage outcomes.

    ``None`` probe → every stage failed with a generic read error.  A probe with
    columns but no time info keeps COLUMNS=OK and EDGES=FAILED, which is exactly
    what the GUI partial-state path needs.
    """
    p = Path(path)
    snapshot = ProbeSnapshot(path=p, sample=sample)
    if probe is None:
        for stage in (ProbeStage.LAYOUT, ProbeStage.COLUMNS, ProbeStage.EDGES, ProbeStage.BURST):
            snapshot.set_stage(stage, StageStatus.FAILED, "probe returned no result")
        return snapshot

    layout = {
        "header_line": getattr(probe, "header_line", None),
        "sep": getattr(probe, "sep", None),
        "skiprows": getattr(probe, "skiprows", None),
    }
    snapshot.layout = layout
    snapshot.columns = tuple(getattr(probe, "columns", ()) or ())
    snapshot.time_info = getattr(probe, "time_info", None)
    snapshot.set_stage(ProbeStage.LAYOUT, StageStatus.OK)
    snapshot.set_stage(
        ProbeStage.COLUMNS,
        StageStatus.OK if snapshot.columns else StageStatus.FAILED,
        None if snapshot.columns else "no columns discovered",
    )
    snapshot.set_stage(
        ProbeStage.EDGES,
        StageStatus.OK if (not edges_requested or snapshot.time_info) else StageStatus.FAILED,
        None if (not edges_requested or snapshot.time_info) else "no time edges extracted",
    )
    if burst_requested:
        burst_ok = bool(snapshot.time_info and snapshot.time_info[2:] != ("-", "-"))
        snapshot.set_stage(ProbeStage.BURST, StageStatus.OK if burst_ok else StageStatus.SKIPPED)
    else:
        snapshot.set_stage(ProbeStage.BURST, StageStatus.SKIPPED)
    return snapshot


def probe_path(
    path: str | Path,
    *,
    averaging_interval: int | None = None,
    encoding: str | None = None,
    sep: str | None = None,
    skip_header: int | None = None,
    edges: bool = True,
    on_stage: Callable[[str, int, int], None] | None = None,
) -> ProbeSnapshot:
    """Probe *path* once and return a stage-outcome snapshot.

    The heavy lifting stays in :func:`probe_text_file`; this adapter adds the
    stable snapshot contract for Scan metadata and GUI consumers.
    """
    from .data_proc_funcs import probe_text_file

    p = Path(path)
    probe = probe_text_file(
        p,
        averaging_interval=averaging_interval,
        encoding=encoding,
        sep=sep,
        skip_header=skip_header,
        edges=edges,
        on_stage=on_stage,
    )
    sample = (
        FileSample(
            path=p,
            separator=getattr(probe, "sep", None),
            file_size=getattr(probe, "file_size", None),
            sample_bytes=getattr(probe, "sample_bytes", None),
            sample_newlines=getattr(probe, "sample_newlines", None),
        )
        if probe is not None
        else None
    )
    return snapshot_from_text_probe(
        p,
        probe,
        sample=sample,
        edges_requested=edges,
        burst_requested=averaging_interval is not None,
    )


def snapshot_from_probe(path: str | Path, probe: Any) -> ProbeSnapshot:
    """Small alias used by Scan when it already has a ``TextFileProbe``."""
    return snapshot_from_text_probe(path, probe)
