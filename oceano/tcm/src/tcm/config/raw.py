"""Raw stage: reading one source, correcting its clock and saving the raw archive.

The stage owns the raw data document: source identity and window (``path``,
``tables``, ``time_ranges``, DROP bounds), the streaming read size, the clock
correction operation and the raw archive output.

Reference: ``docs/reference/config_reference.md`` (``raw`` section);
behaviour tables: ``docs/reference/config_tuning.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

from tcm.config.types import (
    ProbeKind,
    Render,
    RenderKind,
    Role,
    RoleName,
    TimeCorrectionMode,
    Visibility,
    VisibilityLevel,
)


@dataclass
class TimeCorrectionConfig:
    """Clock and sampling-frequency correction (``raw.time_correction``).

    ``dt_from_utc`` (or its ``date_to_from`` sugar) shifts instrument time to
    UTC; ``mode`` selects the timestamp policy; ``outlier_threshold_s`` and
    ``dt_interp_between`` tune spike detection and burst-gap interpolation;
    ``fs``/``fs_rounding`` lock or round the sampling frequency.
    """

    #: Offset from UTC in seconds (positive = instrument ahead of UTC).
    dt_from_utc: int | None = 0
    #: Two timestamps of one moment ``[true, instrument]`` → sugar for ``dt_from_utc``.
    date_to_from: list[Any] | None = None
    #: Timestamp policy; legacy spellings are migrated by ``tcm.config_migrate``.
    mode: Annotated[str, TimeCorrectionMode] = TimeCorrectionMode.SNAP
    #: Spike/backward threshold in seconds (lower = stricter).
    outlier_threshold_s: float | None = 0.6
    #: Min gap (s) that distinguishes a real hole from jitter within a burst.
    dt_interp_between: float | None = 1.5
    #: Locked sampling frequency (Hz); overrides the estimate when set.
    fs: float | None = None
    #: Allowed frequency precision: >1 = decimals, 0<v≤1 = Hz step, 0/None = exact.
    fs_rounding: float | None = 2


@dataclass
class RawSaveConfig:
    """Raw archive persistence targets (``raw.save``)."""

    #: Raw data archive (``*.raw.nc``) written by the pipeline.
    raw_db_path: Path | None = None
    #: Coefficient documents written by the calibration entry point.
    db_paths: list[Path] = field(default_factory=list)


@dataclass
class ConfigRaw:
    """Raw stage settings (``raw``): source read, time correction and archive save."""

    #: Source data path; determines probe identity (pcid) when generating configs.
    path: Annotated[str | None, Role(RoleName.SOURCE_PATH), Visibility(VisibilityLevel.SIMPLE)] = None
    #: Table groups inside a binary (NC/HDF5) source; globs expanded per table.
    tables: list[str] = field(default_factory=lambda: ["incl*"])
    #: Probe id used instead of the one derived from the source filename when
    #: generating per-probe configs (empty = derive).
    pcid_override: str = ""
    #: Raw text column-layout variant; ``None`` = derive from the probe letter.
    text_type: Annotated[str, ProbeKind] | None = None
    #: Streaming read chunk size (rows per CSV chunk).
    blocksize: int = 500_000
    #: Processing window, pairwise ``[start, end, …]``; empty end = up to the file end.
    time_ranges: Annotated[
        list[str | None] | None, Render(RenderKind.TIME_RANGES), Visibility(VisibilityLevel.SIMPLE)
    ] = None
    #: Load-stage DROP lower/upper bounds on raw sensor values (rows removed, not NaN'd).
    min: dict[str, float] = field(default_factory=dict)
    max: dict[str, float] = field(default_factory=dict)
    #: Warn when a data gap exceeds this many seconds (``dt_`` → timedelta in main_init).
    dt_hole_warning: int | None = 600
    time_correction: TimeCorrectionConfig = field(default_factory=TimeCorrectionConfig)
    save: RawSaveConfig = field(default_factory=RawSaveConfig)
