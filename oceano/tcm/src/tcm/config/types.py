"""Shared vocabulary of the unified configuration model.

Everything here is consumed by the stage modules (:mod:`load`, :mod:`coefficients`,
:mod:`processing`, :mod:`write`, :mod:`control`, :mod:`extensions`) and by the GUI
model walker:

* scalar aliases with ``Annotated`` shape/period metadata (no extra YAML level),
* closed variant sets stored as plain strings (``Annotated[str, Enum]`` keeps Hydra
  accepting the string while the GUI renders a dropdown and code documents intent),
* render/role/visibility markers read through ``get_type_hints(include_extras=True)``.

Field contract: only OmegaConf-representable types may be declared
(``str/int/float/bool/Path/list/dict`` and dataclasses of those).  Numeric
``dt_*`` fields are stored in seconds and converted to :class:`datetime.timedelta`
by :func:`tcm.cli.main_init` via the name-driven ``type_fix`` pass; a ``timedelta``
annotation would be rejected by OmegaConf.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Any, Final, get_args, get_origin

# ---------------------------------------------------------------------------
# Scalar aliases with shape metadata (Annotated adds no YAML level)
# ---------------------------------------------------------------------------

#: ``[x, y, z]`` vector.
Vector3 = Annotated[list[float], 3]
#: ``3×3`` matrix.
Matrix3 = Annotated[list[list[float]], (3, 3)]
#: ``[lat, lon]`` station point in decimal degrees.
GeoPoint = Annotated[list[float], 2]
#: pandas offset alias (``"1h"``, ``"1D"``, …) validated by
#: :func:`validate_period` during :func:`tcm.cli.main_init` normalisation.
Period = Annotated[str, "period"]

# ---------------------------------------------------------------------------
# Closed variant sets (string storage, enum as documentation/dropdown source)
# ---------------------------------------------------------------------------


class Return(StrEnum):
    """Phase-stop values for ``control.execution.return_`` — see ``config_tuning.md#phase-stopping``."""

    CFG_FROM_ARGS = "<cfg_from_args>"  # config composition only (no I/O)
    SAVED_COEFS = "<saved_coefs>"  # coef persistence (YAML+NC), stop
    SAVED_RAW = "<saved_raw>"  # coefs + raw NC save, stop
    SAVED_NOAVG = "<saved_noavg>"  # no-avg processed output, stop
    SAVED_ALL = "<saved_all>"  # all binned NC writes, stop
    PLOT = "<plot>"  # load + coefs + plot_bundle only, no writes
    END = "<end>"  # full pipeline (default)


class OverwriteDb(StrEnum):
    """NC overwrite strategies for ``write.nc.overwrite_db``."""

    APPEND = "append"  # append-only (default, safe)
    SPLICE = "splice"
    TRIM = "trim"
    EXPORT = "export"


class UseH5(StrEnum):
    """Binary-I/O policy for ``control.execution.use_h5`` (resolved by :class:`tcm.policy.IOPolicy`)."""

    AUTO = "auto"
    OFF = "off"
    PREFER = "prefer"
    REQUIRE = "require"


class RunOverlay(StrEnum):
    """Persisted-output plot source mode (``control.plot.run_overlay``)."""

    OFF = "off"
    AUTO = "auto"
    ON = "on"


class ProbeKind(StrEnum):
    """Raw text column-layout variant (``raw.text_type``); selects default column groups.

    Values are the probe type letters from the data filename / pcid
    (``i`` inclinometer, ``w`` wave gauge, ``b``/``d``/``p`` sensor layouts).
    """

    I = "i"
    P = "p"
    B = "b"
    D = "d"
    W = "w"


class TimeCorrectionMode(StrEnum):
    """Timestamp handling modes (``raw.time_correction.mode``).

    Each member maps onto one legacy value accepted by ``csv_io.time_corr``
    (see :func:`time_corr_process`): five magic values become named members.
    """

    SNAP = "snap"  # True / 'increase': snap to the sub-second grid
    CLEANUP = "cleanup"  # 'delete_inversions': drop backward sections, keep stamps
    INTERPOLATE_DUP = "interpolate_dup"  # 'interpolate_dup_time': display, spread equal stamps
    MASK = "mask"  # None: no snap, mask non-monotone only
    OFF = "off"  # False: skip time correction entirely


#: ``TimeCorrectionMode`` → value understood by the shared ``csv_io.time_corr``.
_TIME_CORR_PROCESS: Final[dict[str, bool | str | None]] = {
    TimeCorrectionMode.SNAP: True,
    TimeCorrectionMode.CLEANUP: "delete_inversions",
    TimeCorrectionMode.INTERPOLATE_DUP: "interpolate_dup_time",
    TimeCorrectionMode.MASK: None,
    TimeCorrectionMode.OFF: False,
}


def time_corr_process(mode: Any) -> bool | str | None:
    """Translate a ``TimeCorrectionMode`` (member or string) to ``time_corr``'s process value.

    Unknown values pass through unchanged so a ``+`` override keeps the shared
    library's own tolerant parsing.
    """
    return _TIME_CORR_PROCESS.get(str(mode), mode)


class Channel(StrEnum):
    """Sensor channel groups fitted by the calibration extension."""

    M = "M"  # magnetometer
    A = "A"  # accelerometer


class Projection(StrEnum):
    """Matplotlib projection for calibration diagnostic figures."""

    SPHERE = "sphere"
    MOLLWEIDE = "mollweide"


# ---------------------------------------------------------------------------
# Render hints (GUI row shape)
# ---------------------------------------------------------------------------


class RenderKind(StrEnum):
    """Row-shape hints for the GUI model walker."""

    TIME_RANGES = "time_ranges"  # pairwise start/end row
    COEF_MATRIX = "coef_matrix"  # numeric matrix/vector coef row with dates
    BOOL_GROUP = "bool_group"  # all-bool dataclass → one row of checkboxes
    APPLY = "apply"  # tri-state trigger box next to the value


class RoleName(StrEnum):
    """Semantic roles consumed by sheet/patch machinery."""

    SOURCE_PATH = "source_path"  # data source path (Run gate, browse)
    COEFS_PATH = "coefs_path"  # coefficient document path
    TRIGGER = "trigger"  # one-shot calibration trigger
    DATE = "date"  # cell-date machinery, not a row
    METADATA = "metadata"  # info_devices sidecar row


class VisibilityLevel(StrEnum):
    """Tree pruning levels."""

    SIMPLE = "simple"  # shown in simple mode and full mode
    ADVANCED = "advanced"  # full mode only
    HIDDEN = "hidden"  # never a row (consumed by other machinery)


@dataclass(frozen=True, slots=True)
class Render:
    """GUI row-shape hint carried in ``Annotated`` metadata."""

    kind: RenderKind


@dataclass(frozen=True, slots=True)
class Role:
    """Semantic role of a leaf, consumed by sheet/patch machinery."""

    name: RoleName


@dataclass(frozen=True, slots=True)
class Visibility:
    """Tree pruning hint; unmarked leaves are :attr:`VisibilityLevel.ADVANCED`."""

    level: VisibilityLevel


# ---------------------------------------------------------------------------
# Validation helpers used by cli.main_init normalisation
# ---------------------------------------------------------------------------


def validate_period(value: Any, key: str = "period") -> Any:
    """Return *value* unchanged when it parses as a pandas offset alias.

    Empty/``None`` stays as-is (disabled).  Raises :class:`ValueError` with the
    offending key so a typo fails at startup instead of deep inside a write.
    """
    if value in (None, ""):
        return value
    import pandas as pd

    try:
        pd.tseries.frequencies.to_offset(str(value))
    except ValueError as exc:
        raise ValueError(f"{key}={value!r} is not a pandas offset alias (e.g. '1h', '1D')") from exc
    return value


def shape_of(tp: Any) -> tuple[int, ...]:
    """Shape carried by ``Annotated[T, n]``/``Annotated[T, (n, m)]`` metadata.

    Unwraps ``Optional``/``Annotated`` wrappers first; returns ``()`` when the
    field declares no shape (scalar or free-form text).
    """
    while (origin := get_origin(tp)) is not None:
        args = get_args(tp)
        if origin is Annotated:
            for marker in args[1:]:
                if isinstance(marker, int):
                    return (marker,)
                if isinstance(marker, tuple) and all(isinstance(v, int) for v in marker):
                    return marker
            tp = args[0]
            continue
        stripped = tuple(a for a in args if a is not type(None))
        if len(stripped) != 1:
            return ()
        tp = stripped[0]
    return ()
