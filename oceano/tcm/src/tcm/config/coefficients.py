"""Coefficients stage: probe coefficients, one-shot corrections and their dates.

Coefficient leaves live directly under ``coefficients`` (``Ag``/``P_t``/…),
except the velocity group :class:`VabsConfig` (``coefficients.Vabs.k`` /
``switch_to_linear`` / ``version``).  The coefficient source path is
``coefficients.path`` and the hidden :class:`CoefDates` feeds the GUI date
cells.  :class:`CorrectionsConfig` groups the one-shot calibration triggers;
the ``fit`` operation belongs to :mod:`tcm.config.extensions`.

Reference: ``docs/reference/config_reference.md`` (``coefficients`` section);
methodology: ``docs/methodology/velocity.md``, ``docs/methodology/pressure.md``.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Annotated, Any

from tcm.config.types import Role, RoleName, Visibility, VisibilityLevel

#: Coefficient leaves that are document metadata, not row items.
_META_LEAVES = ("path", "dates", "date")


@dataclass
class CoefDates:
    """Per-component and overall calibration dates (rendered as coef cell dates, not rows)."""

    dates: Annotated[dict[str, str] | None, Role(RoleName.DATE), Visibility(VisibilityLevel.HIDDEN)] = field(
        default_factory=dict
    )
    date: Annotated[str | None, Role(RoleName.DATE), Visibility(VisibilityLevel.HIDDEN)] = None


@dataclass
class ZeroingCorrection:
    """Vertical-alignment trigger: known accelerometer vector or plumb time windows."""

    #: Accelerometer vector ``[Ax, Ay, Az]`` measured at zero flow → recompute ``Rz``;
    #: auto-filled in the GUI with the channel means over ``time_ranges`` when set.
    g0xyz: Annotated[list[float], 3, Visibility(VisibilityLevel.SIMPLE)] | None = None
    #: Intervals the instrument hangs plumb (zero flow): their accel means fill ``g0xyz``
    #: in the GUI and compute ``Rz`` in the pipeline.
    time_ranges: Annotated[list[str], Visibility(VisibilityLevel.SIMPLE)] = field(default_factory=list)


@dataclass
class AzimuthCorrection:
    """Azimuth trigger: known-direction tilt windows, station coordinates, manual offset."""

    time_ranges: Annotated[list[str], Visibility(VisibilityLevel.SIMPLE)] = field(default_factory=list)
    #: Station ``[lat, lon]`` → magnetic declination correction.
    coordinates: Annotated[list[float], 2, Visibility(VisibilityLevel.SIMPLE)] | None = None
    #: Manual offset added to the azimuth shift (degrees).
    azimuth_add: Annotated[float, Visibility(VisibilityLevel.SIMPLE)] = 0


@dataclass
class CorrectionsConfig:
    """One-shot coefficient corrections applied during preparation.

    The ``auto_fit`` trigger links the probe to the calibration parameter document
    (``cfg_proc/calib/{pcid}.yaml``); zeroing/azimuth triggers are consumed after a
    successful coefficient write.
    """

    auto_fit: Annotated[bool, Role(RoleName.TRIGGER)] = False
    zeroing: ZeroingCorrection = field(default_factory=ZeroingCorrection)
    azimuth: AzimuthCorrection = field(default_factory=AzimuthCorrection)


@dataclass
class VabsConfig:
    """Velocity magnitude ``Vabs(inclination)``: series, linear-switch angle, method."""

    #: Trigonometric-series coefficients of ``Vabs(inclination)``.
    k: Annotated[list[float] | None, Visibility(VisibilityLevel.SIMPLE)] = field(
        default_factory=lambda: [10, -10, -10, -3, 3]
    )
    #: Extreme tilt angle (Θ_last, °) where the velocity curve switches to the linear tangent.
    switch_to_linear: Annotated[float | None, Visibility(VisibilityLevel.SIMPLE)] = 70.0
    #: Velocity calculation method (``trigonometric(incl)`` is standard).
    version: str = "trigonometric(incl)"


@dataclass
class ConfigCoefficients:
    """Coefficients stage settings (``coefficients``)."""

    #: Coefficient source document: a per-probe YAML directory or one HDF5/NC/YAML file.
    #: ``None`` (default) = no document search — coefficients come from the run
    #: config leaves and any data-file layer only.  Point this at the bundled
    #: ``cfg/coef/calibration.h5`` / ``yaml_export`` explicitly for legacy
    #: standalone use.
    path: Annotated[Path | None, Role(RoleName.COEFS_PATH), Visibility(VisibilityLevel.SIMPLE)] = None
    Ag: Annotated[list[list[float]], (3, 3), Visibility(VisibilityLevel.SIMPLE)] | None = field(
        default_factory=lambda: [[0.00173, 0, 0], [0, 0.00173, 0], [0, 0, 0.00173]],
    )
    Cg: Annotated[list[float], 3, Visibility(VisibilityLevel.SIMPLE)] | None = field(
        default_factory=lambda: [10, 10, 10]
    )
    Ah: Annotated[list[list[float]], (3, 3), Visibility(VisibilityLevel.SIMPLE)] | None = field(
        default_factory=lambda: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    )
    Ch: Annotated[list[float], 3, Visibility(VisibilityLevel.SIMPLE)] | None = field(
        default_factory=lambda: [10, 10, 10]
    )
    #: Sensor-to-instrument alignment rotation (Z axis to the vertical).
    Rz: Annotated[list[list[float]], (3, 3), Visibility(VisibilityLevel.SIMPLE)] | None = field(
        default_factory=lambda: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    )
    #: Azimuth correction in degrees added to the resulting direction.
    azimuth_shift_deg: Annotated[float | None, Visibility(VisibilityLevel.SIMPLE)] = 180
    Vabs: VabsConfig = field(default_factory=VabsConfig)
    #: Temperature-compensated pressure polynomial (override only, file-provided).
    P_t: Annotated[list[list[float]], (3, 3), Visibility(VisibilityLevel.SIMPLE)] | None = None
    corrections: CorrectionsConfig = field(default_factory=CorrectionsConfig)
    dates: CoefDates = field(default_factory=CoefDates)


# ---------------------------------------------------------------------------
# Flat coefficient vocabulary ↔ nested coefficients section
# ---------------------------------------------------------------------------

_MISSING = object()


@functools.cache
def leaf_paths() -> dict[str, str]:
    """Coefficient leaf name → dotted path under :class:`ConfigCoefficients`.

    Leaves keep their historical flat names because coefficient documents, NC
    coef groups and the GUI date cells address them that way — the nested
    ``Vabs`` group therefore maps ``kVabs``/``kVabs_switch_to_linear``/
    ``calc_version`` onto ``Vabs.k``/``switch_to_linear``/``version``.  ``PTemp``
    passes through at the top level: it is no model field, but coefficient
    files and ``+coefficients.PTemp`` overrides carry it to the flat dict the
    pressure/temperature computation reads.  The ``corrections`` subtree is not
    part of the coefficient vocabulary.
    """
    flat: dict[str, str] = {
        "path": "path",
        "dates": "dates.dates",
        "date": "dates.date",
        "PTemp": "PTemp",
        "kVabs": "Vabs.k",
        "kVabs_switch_to_linear": "Vabs.switch_to_linear",
        "calc_version": "Vabs.version",
    }
    for fld in fields(ConfigCoefficients):
        if fld.name in ("path", "corrections", "dates", "Vabs"):
            continue
        flat.setdefault(fld.name, fld.name)
    return flat


def _as_mapping(value: Any) -> Any:
    """Dataclass instance → plain nested mapping; mappings pass through."""
    return asdict(value) if is_dataclass(value) and not isinstance(value, type) else value


def flatten_prepare(prepare: Mapping[str, Any] | ConfigCoefficients | None) -> dict[str, Any]:
    """Nested ``coefficients`` section → flat coefficient mapping (leaf names).

    The inverse of :func:`nest_prepare`; absent leaves are omitted so a partial
    YAML section stays partial.
    """
    prepare = _as_mapping(prepare)
    out: dict[str, Any] = {}
    for leaf, dotted in leaf_paths().items():
        current: Any = prepare
        for part in dotted.split("."):
            if not isinstance(current, Mapping) or part not in current:
                current = _MISSING
                break
            current = current[part]
        if current is not _MISSING:
            out[leaf] = current
    return out


def nest_prepare(flat: Mapping[str, Any] | None) -> dict[str, Any]:
    """Flat coefficient mapping → nested ``coefficients`` patch (inverse of :func:`flatten_prepare`)."""
    out: dict[str, Any] = {}
    paths = leaf_paths()
    for leaf, value in (flat or {}).items():
        if (dotted := paths.get(leaf)) is None:
            continue
        *parents, last = dotted.split(".")
        node = out
        for part in parents:
            node = node.setdefault(part, {})
        node[last] = value
    return out


@functools.cache
def coef_defaults() -> dict[str, Any]:
    """Schema default per coefficient leaf name (flat)."""
    return flatten_prepare(ConfigCoefficients())


def _plain_coef(value: Any) -> Any:
    """Numpy array/scalar → plain Python for value comparison."""
    if hasattr(value, "tolist"):
        return value.tolist()
    return (
        value.item() if hasattr(value, "item") and not isinstance(value, (list, dict, str, bytes)) else value
    )


def coefs_are_defaults(coefs: Mapping[str, Any] | None) -> bool:
    """True when every coefficient equals its schema default and no calibration dates exist.

    The never-loaded gate: nothing came from a coefficient file or a config
    override (values still equal :func:`coef_defaults`) and no calibration was
    ever stamped (``date``/``dates`` empty) — computed outputs and computed
    NaN-out thresholds are meaningless on such identity values.
    """
    if not coefs:
        return True
    if coefs.get("date") or any(v for v in (coefs.get("dates") or {}).values() if v):
        return False
    defaults = coef_defaults()
    for key, value in coefs.items():
        if key in ("path", "dates", "date", "i", "pid"):
            continue
        if key == "PTemp":
            if value is not None and _plain_coef(value) != [0.0, 1.0]:
                return False
            continue
        if (default := defaults.get(key, _MISSING)) is _MISSING:
            if value is not None:
                return False  # unknown carried leaf (file/override extra) is not a schema default
            continue
        if _plain_coef(value) != _plain_coef(default):
            return False
    return True


def correction_kwargs(corrections: Mapping[str, Any] | CorrectionsConfig | None) -> dict[str, Any]:
    """``CorrectionsConfig`` → truthy keyword arguments of ``prepare_coefs``."""
    corr = _as_mapping(corrections) or {}
    zeroing, azimuth = corr.get("zeroing") or {}, corr.get("azimuth") or {}
    return {
        key: value
        for key, value in {
            "g0xyz": zeroing.get("g0xyz"),
            # prepare_coefs takes both windows in one flat call, so its kwargs
            # keep the distinguishing suffixes the config parents now carry.
            "time_ranges_zeroing": zeroing.get("time_ranges"),
            "time_ranges_azimuth": azimuth.get("time_ranges"),
            "azimuth_add": azimuth.get("azimuth_add"),
            "coordinates": azimuth.get("coordinates"),
        }.items()
        if value
    }


def has_triggers(corrections: Mapping[str, Any] | CorrectionsConfig | None) -> bool:
    """True when any one-shot trigger (auto-fit, zeroing, azimuth) is set."""
    corr = _as_mapping(corrections) or {}
    zeroing, azimuth = corr.get("zeroing") or {}, corr.get("azimuth") or {}
    if corr.get("auto_fit"):
        return True
    if any(zeroing.get(key) for key in ("g0xyz", "time_ranges")):
        return True
    if any(azimuth.get(key) for key in ("time_ranges", "coordinates")):
        return True
    try:
        return float(azimuth.get("azimuth_add") or 0) != 0.0
    except (TypeError, ValueError):
        return bool(azimuth.get("azimuth_add"))
