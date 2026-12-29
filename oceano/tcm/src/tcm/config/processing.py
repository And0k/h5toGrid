"""Processing stage: NaN-out thresholds, binning and pressure cleanup.

Mirrors the runtime ``Processing`` stage operations ``NaN out → Binning raw →
Velocity → Pressure``: every setting here is consumed after loading, on raw or
computed columns.  Load-stage DROP bounds live in :class:`tcm.config.load.ReadConfig`
(rows removed); the bounds here only become NaN (rows kept).

Reference: ``docs/reference/config_reference.md`` (``processing`` section);
stage sequence: ``docs/user_guide/processing.md#pipeline-stages``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tcm.config.types import Period

#: Process-variable keys with schema defaults (shared vocabulary of filter limits).
DEFAULT_FILTER_MAX: dict[str, float] = {"g_minus_1": 1, "h_minus_1": 8}


@dataclass
class NanOutConfig:
    """Process-stage thresholds: readings beyond them become NaN (``processing.nan_out``)."""

    min: dict[str, float] = field(default_factory=dict)
    max: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_FILTER_MAX))


@dataclass
class BinningConfig:
    """Time-averaging bins (``processing.binning``).

    ``dt_min_binning_proc`` splits the path: positive bins at/below it are binned
    on raw data (``Binning raw`` row), larger bins after velocity/pressure.
    ``dt_bins`` are the output averaging windows (``0`` = full resolution);
    ``dt_bins_min_save_text`` is the minimum bin exported to TSV.
    """

    #: ``dt_`` → timedelta in main_init; default 2 s.
    dt_min_binning_proc: int | None = 2
    #: ``dt_`` → timedelta list; ``0`` = full resolution, several = several outputs.
    dt_bins: list[int] | None = field(default_factory=lambda: [0, 2, 600, 3600, 7200])
    #: ``dt_`` → timedelta; 0/None enables the full-resolution TSV export.
    dt_bins_min_save_text: int | None = 1


@dataclass
class PressureFilterConfig:
    """Pressure burst cleanup (``processing.pressure``)."""

    #: Period group size whose first two pressure samples are nulled; empty disables.
    bad_p_at_bursts_starts_period: Period | None = None


@dataclass
class ConfigProcessing:
    """Processing stage settings."""

    nan_out: NanOutConfig = field(default_factory=NanOutConfig)
    binning: BinningConfig = field(default_factory=BinningConfig)
    pressure: PressureFilterConfig = field(default_factory=PressureFilterConfig)
