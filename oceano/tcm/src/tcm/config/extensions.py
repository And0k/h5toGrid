"""Linked parameter documents: the calibration extension (and the future spectrum one).

``ExtensionsConfig`` is a runtime composition of documents linked to a probe, not
a section of the run YAML: the calibration sidecar (``cfg_proc/calib/{pcid}.yaml``)
and the calibration CLI share :class:`CalibrationConfig`, and the GUI renders both
through the same model walker as the run config.

The ``Fit`` operation inserts into the runtime ``Coefficients`` stage when
``coefficients.corrections.auto_fit`` is set (see :mod:`tcm.plan`).

Reference: ``docs/reference/config_reference.md`` (calibration extension);
pipeline: ``docs/python_developer_guide/calibration.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated

from tcm.config.types import (
    Channel,
    Period,
    ProbeKind,
    Projection,
    TimeCorrectionMode,
)

#: Reused process-variable default upper bounds (same vocabulary as processing.nan_out).
_DEFAULT_LIMIT_MAX: dict[str, float] = {"g_minus_1": 1, "h_minus_1": 8}


@dataclass
class ApexConfig:
    """Apex despike parameters for one channel axis (or the shared apex defaults)."""

    blocks: list[int] | None = field(default_factory=lambda: [21, 7])
    offsets: list[float] | None = field(default_factory=lambda: [1.5, 2])
    std_smooth_sigma: float | None = 4


@dataclass
class ChannelOverride:
    """Per-axis ``ApexConfig`` overrides for one channel; ``None`` = inherit."""

    x: ApexConfig | None = field(default_factory=lambda: ApexConfig(None, None, None))
    y: ApexConfig | None = field(default_factory=lambda: ApexConfig(None, None, None))
    z: ApexConfig | None = field(default_factory=lambda: ApexConfig(None, None, None))


@dataclass
class DespikeLimits:
    """Process-stage thresholds applied before fitting (rows kept, values NaN'd)."""

    min: dict[str, float] = field(default_factory=dict)
    max: dict[str, float] = field(default_factory=lambda: dict(_DEFAULT_LIMIT_MAX))
    bad_p_at_bursts_starts_period: Period | None = None


@dataclass
class DespikeConfig:
    """Per-channel despiking of the calibration data."""

    apex: ApexConfig = field(default_factory=ApexConfig)
    A: ChannelOverride = field(default_factory=ChannelOverride)
    M: ChannelOverride = field(default_factory=ChannelOverride)
    limits: DespikeLimits = field(default_factory=DespikeLimits)


@dataclass
class CalibDataOverrides:
    """Load-stage overrides for the calibration only (``None`` = inherit the run config)."""

    time_ranges: list[str | None] | None = None
    min: dict[str, float] | None = None
    max: dict[str, float] | None = None
    tables: list[str] | None = None
    text_type: Annotated[str, ProbeKind] | None = None
    mode: Annotated[str, TimeCorrectionMode] | None = None
    dt_from_utc: int | None = None


@dataclass
class RobustFitConfig:
    """Robust (MAD) Li-Griffiths fit parameters."""

    robust: bool = True
    #: Weighted fit for uneven angular coverage (robust path only).
    weighted: bool = True
    #: MAD multiplier for outlier rejection (4 ≈ 2.7σ).
    mad_threshold: float = 4.0
    n_iterations: int = 5
    #: Known reference magnitude (IGRF for M, gravity for A); 1.0 = unit sphere.
    field_magnitude: float = 1.0


@dataclass
class FitPlotsConfig:
    """Diagnostic figure projections."""

    calibration_projection: Annotated[str, Projection] = Projection.SPHERE
    coverage_projection: Annotated[str, Projection] = Projection.MOLLWEIDE


@dataclass
class LegacyRejectionConfig:
    """Progressive distance-threshold schedule (``robust=False``)."""

    dist_outliers_max_pct: float = 10.0
    dist_check_range: list[float] = field(default_factory=lambda: [0.07, 0.3])
    dist_check_steps: int = 3


@dataclass
class FitConfig:
    """The ``Fit`` operation: robust/legacy rejection, diagnostics and plots."""

    robust: RobustFitConfig = field(default_factory=RobustFitConfig)
    plots: FitPlotsConfig = field(default_factory=FitPlotsConfig)
    legacy_rejection: LegacyRejectionConfig = field(default_factory=LegacyRejectionConfig)


@dataclass
class CalibrationConfig:
    """Calibration parameter document shared by the sidecar and the calibration CLI."""

    channels: list[Channel] = field(default_factory=lambda: [Channel.M, Channel.A])
    data: CalibDataOverrides = field(default_factory=CalibDataOverrides)
    despike: DespikeConfig = field(default_factory=DespikeConfig)
    fit: FitConfig = field(default_factory=FitConfig)


@dataclass
class SpectrumWindows:
    """Spectral windowing parameters."""

    overlap: float = 0.5
    time_intervals_center: list[str] | None = None
    dt_interval: str | None = None


@dataclass
class SpectrumBands:
    """Frequency band limits (Hz)."""

    fmin: float | None = None
    fmax: float | None = None


@dataclass
class SpectrumConfig:
    """Spectrum extension placeholder: real windows/bands, port deferred."""

    windows: SpectrumWindows = field(default_factory=SpectrumWindows)
    bands: SpectrumBands = field(default_factory=SpectrumBands)


@dataclass
class ExtensionsConfig:
    """Runtime composition of linked documents (never serialized in the run YAML)."""

    calibration: CalibrationConfig | None = None
    spectrum: SpectrumConfig | None = None
