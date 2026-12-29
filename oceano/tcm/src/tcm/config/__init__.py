"""Unified stage-shaped configuration model for the tcm pipeline and GUI.

One typed model is simultaneously the YAML/CLI contract, the pipeline's input
model, the GUI tree vocabulary and the container for linked parameter documents.
Top-level :class:`Config` sections are the pipeline stage spine plus control::

    Config
    ├─ raw             Raw stage settings             (tcm.config.raw)
    ├─ coefficients    Coefficients stage settings   (tcm.config.coefficients)
    ├─ processing      Processing stage settings     (tcm.config.processing)
    ├─ write           Write stage settings          (tcm.config.write)
    └─ control         Cross-stage run control       (tcm.config.control)

:class:`~tcm.config.extensions.ExtensionsConfig` composes linked parameter
documents at runtime (never serialized in the run YAML) and
:class:`~tcm.config.metadata.MetadataDocument` models the ``info_devices.yaml``
sidecar.  Stage order is pipeline order; a setting has exactly one owner.

Field tables: ``docs/reference/config_reference.md``; behavior:
``docs/reference/config_tuning.md``; internals: ``docs/project_developer_guide/CLI.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

from tcm.config.coefficients import (
    AzimuthCorrection,
    CoefDates,
    ConfigCoefficients,
    CorrectionsConfig,
    VabsConfig,
    ZeroingCorrection,
    coef_defaults,
    coefs_are_defaults,
    correction_kwargs,
    flatten_prepare,
    has_triggers,
    leaf_paths,
    nest_prepare,
)
from tcm.config.control import ConfigControl, ExecutionControl, PlotOutputControl
from tcm.config.extensions import (
    ApexConfig,
    CalibDataOverrides,
    CalibrationConfig,
    ChannelOverride,
    DespikeConfig,
    DespikeLimits,
    ExtensionsConfig,
    FitConfig,
    FitPlotsConfig,
    LegacyRejectionConfig,
    RobustFitConfig,
    SpectrumBands,
    SpectrumConfig,
    SpectrumWindows,
)
from tcm.config.metadata import MetadataDocument, MetadataInterval
from tcm.config.processing import BinningConfig, ConfigProcessing, NanOutConfig, PressureFilterConfig
from tcm.config.raw import ConfigRaw, RawSaveConfig, TimeCorrectionConfig
from tcm.config.types import (
    Channel,
    GeoPoint,
    Matrix3,
    OverwriteDb,
    Period,
    ProbeKind,
    Projection,
    Render,
    RenderKind,
    Return,
    Role,
    RoleName,
    RunOverlay,
    TimeCorrectionMode,
    UseH5,
    Vector3,
    Visibility,
    VisibilityLevel,
    shape_of,
    time_corr_process,
    validate_period,
)
from tcm.config.write import ConfigWrite, NcWriteConfig, TsvWriteConfig, VszTargets


@dataclass
class Config:
    """Top-level Hydra config: the stage spine plus cross-stage control.

    Groups: ``raw``, ``coefficients``, ``processing``, ``write``, ``control``.
    Registered via :data:`cs`; the top-level class itself is resolved by Hydra
    from ``config.yaml`` + the defaults list and is used directly by
    :func:`tcm.to_omegaconf.to_omegaconf_merge_compatible` for YAML writes.
    """

    defaults: list[Any] = field(
        default_factory=lambda: [
            {"raw": "base"},
            {"coefficients": "base"},
            {"processing": "base"},
            {"write": "base"},
            {"control": "base"},
            "_self_",
        ]
    )
    raw: ConfigRaw = MISSING
    coefficients: ConfigCoefficients = MISSING
    processing: ConfigProcessing = MISSING
    write: ConfigWrite = MISSING
    control: ConfigControl = MISSING


cs = ConfigStore.instance()

# Pipeline stage groups (one structured node per stage).
cs.store(group="raw", name="base", node=ConfigRaw)
cs.store(group="coefficients", name="base", node=ConfigCoefficients)
cs.store(group="processing", name="base", node=ConfigProcessing)
cs.store(group="write", name="base", node=ConfigWrite)
cs.store(group="control", name="base", node=ConfigControl)

# Linked parameter documents: nested groups composed only by the entry point
# that consumes them (extensions are not serialized in the run YAML).
cs.store(group="extensions/calibration", name="base", node=CalibrationConfig)
cs.store(group="extensions/spectrum", name="base", node=SpectrumConfig)

__all__ = [
    "ApexConfig",
    "AzimuthCorrection",
    "BinningConfig",
    "CalibDataOverrides",
    "CalibrationConfig",
    "Channel",
    "ChannelOverride",
    "CoefDates",
    "Config",
    "ConfigCoefficients",
    "ConfigControl",
    "ConfigProcessing",
    "ConfigRaw",
    "ConfigWrite",
    "CorrectionsConfig",
    "DespikeConfig",
    "DespikeLimits",
    "ExecutionControl",
    "ExtensionsConfig",
    "FitConfig",
    "FitPlotsConfig",
    "GeoPoint",
    "LegacyRejectionConfig",
    "Matrix3",
    "MetadataDocument",
    "MetadataInterval",
    "NanOutConfig",
    "NcWriteConfig",
    "OverwriteDb",
    "Period",
    "PlotOutputControl",
    "PressureFilterConfig",
    "ProbeKind",
    "Projection",
    "RawSaveConfig",
    "Render",
    "RenderKind",
    "Return",
    "RobustFitConfig",
    "Role",
    "RoleName",
    "RunOverlay",
    "SpectrumBands",
    "SpectrumConfig",
    "SpectrumWindows",
    "TimeCorrectionConfig",
    "TimeCorrectionMode",
    "TsvWriteConfig",
    "UseH5",
    "VabsConfig",
    "Vector3",
    "Visibility",
    "VisibilityLevel",
    "VszTargets",
    "ZeroingCorrection",
    "coef_defaults",
    "coefs_are_defaults",
    "correction_kwargs",
    "cs",
    "flatten_prepare",
    "has_triggers",
    "leaf_paths",
    "nest_prepare",
    "shape_of",
    "time_corr_process",
    "validate_period",
]
