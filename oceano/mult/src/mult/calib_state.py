"""Instant calibration triggers — readiness and the two dataset-free calls.

Ported semantics of ``tcm_gui.sheet.instant_calib`` (the Tk trigger boxes) with the
Tk string-cell state machine removed: Panel gives real floats, so readiness is
"all finite" and ``azimuth_add == 0`` is a no-op instead of a pending trigger.  The
compute is **not** reimplemented — the same two ``tcm`` entry points the Tk sheet and
the Run pipeline call are called directly:

* :func:`tcm._xr.coefs.get_coef_zeroing_matrix` — ``g0xyz`` → ``Rz``
* :func:`tcm.incl_calc.coefs.get_coef_azimuth_shift` — ``coordinates``/``azimuth_add`` → shift

The *window* triggers (``zeroing.time_ranges``/``azimuth.time_ranges``) are not
handled here: they need the loaded preview window and belong to
:func:`mult.preview.recompute`, which already forwards ``calib`` to
:func:`tcm._xr.coefs.prepare_coefs`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
from omegaconf import OmegaConf
from utils import log_init

lf = log_init.LoggingStyleAdapter(__name__)

G0XYZ_N = 3
COORDS_N = 2
NAN = float("nan")

#: The three dataset-free triggers with an in-sheet apply control, in sheet order.
#: ``time_ranges_*`` are deliberately absent — they need the loaded window and belong
#: to :func:`mult.preview.recompute` (Tk: ``tcm_gui.sheet.instant_calib``).
KINDS: tuple[str, ...] = ("g0xyz", "coordinates", "azimuth_add")

#: The dotted config path each kind lives at (under the one-shot corrections) —
#: the sheet row that hosts its checkbox.
KIND_PATHS: dict[str, str] = {
    "g0xyz": "coefficients.corrections.zeroing.g0xyz",
    "coordinates": "coefficients.corrections.azimuth.coordinates",
    "azimuth_add": "coefficients.corrections.azimuth.azimuth_add",
}


def _finites(values: Sequence[Any]) -> bool:
    return all(np.isfinite(v) for v in values)


def _set_finites(values: Sequence[Any]) -> int:
    """How many of *values* are finite (NaN = an empty cell)."""
    return sum(1 for v in values if np.isfinite(v))


def state(triggers: Triggers, kind: str) -> str:
    """Tri-state of one trigger: ``empty`` | ``incomplete`` | ``ready``.

    The Tk tri-state over cell *strings*, re-expressed for floats: nothing set is
    ``empty``, partly set is ``incomplete`` (a half-typed trigger blocks Run and shows
    no error — fill or clear it), fully set is ``ready`` and its box is enabled.
    """
    if kind == "g0xyz":
        given, total = _set_finites(triggers.g0xyz), G0XYZ_N
        ready = triggers.g0xyz_ready
    elif kind == "coordinates":
        given, total = _set_finites(triggers.coordinates), COORDS_N
        ready = triggers.coords_ready
    elif not np.isfinite(triggers.azimuth_add) or triggers.azimuth_add == 0:
        return "empty"  # a scalar has no half-typed state: NaN and the zero default are both "no trigger"
    else:
        given, total, ready = 1, 1, triggers.add_ready
    if not given:
        return "empty"
    return "ready" if ready and given == total else "incomplete"


def states(triggers: Triggers) -> dict[str, str]:
    """``{kind: state}`` for the three triggers — the Run gate's input."""
    return {kind: state(triggers, kind) for kind in KINDS}


def read_triggers(cfg: Any) -> Triggers:
    """The session's ``coefficients.corrections`` → :class:`Triggers` (NaN where unset).

    The config sheet is the only input surface, so this reads what the sheet wrote — and the
    host hands over the row's **dict**, which ``OmegaConf.select`` cannot read on its own
    (``config_tree.as_config`` is the one wrap).
    """
    from mult.config_tree import as_config

    cfg = as_config(cfg)

    def _floats(dotted: str, n: int) -> tuple[float, ...]:
        values = list(OmegaConf.select(cfg, dotted, default=()) or ())
        return tuple(float(v) if v is not None and np.isfinite(float(v)) else NAN for v in values[:n])

    add = OmegaConf.select(cfg, KIND_PATHS["azimuth_add"], default=None)
    return Triggers(
        g0xyz=_floats(KIND_PATHS["g0xyz"], G0XYZ_N),
        coordinates=_floats(KIND_PATHS["coordinates"], COORDS_N),
        azimuth_add=float(add) if add is not None else NAN,
    )


def apply(kind: str, triggers: Triggers, coefs: Any) -> Any:
    """Apply one trigger fully, alone — the call the checkbox makes.

    Returns the new coefficients, or ``None`` when the trigger is not ready (the box
    is disabled then, so this is a guard, not a silent failure).  ``g0xyz`` yields
    ``Rz``; ``coordinates``/``azimuth_add`` yield a new ``azimuth_shift_deg`` rebuilt
    from the stored base.  The coefficients stay dirty for the Run pre-write — the
    apply does not write anything.
    """
    base = float(coefs.get("azimuth_shift_deg", 0.0) or 0.0)
    if kind == "g0xyz":
        matrix = rz(triggers, coefs)
        return None if matrix is None else {**coefs, "Rz": np.asarray(matrix).tolist()}
    if kind in ("coordinates", "azimuth_add"):
        ready = triggers.coords_ready if kind == "coordinates" else triggers.add_ready
        return None if not ready else {**coefs, "azimuth_shift_deg": azimuth_shift(base, triggers)}
    raise KeyError(f"unknown instant trigger {kind!r}; expected one of {KINDS}")


@dataclass(frozen=True, slots=True)
class Triggers:
    """``coefficients.corrections`` trigger values — NaN means "not set" (an empty Tk cell).

    ``windows`` are the selector's regions, kept as ISO pairs so a patch can be
    built without consulting the config tree.
    """

    g0xyz: tuple[float, ...] = field(default_factory=lambda: (NAN,) * G0XYZ_N)
    coordinates: tuple[float, ...] = field(default_factory=lambda: (NAN,) * COORDS_N)
    azimuth_add: float = NAN
    time_ranges_zeroing: tuple[tuple[str, str], ...] = ()
    time_ranges_azimuth: tuple[tuple[str, str], ...] = ()

    @property
    def g0xyz_ready(self) -> bool:
        """Three finite numbers — the ``Rz`` trigger."""
        return len(self.g0xyz) == G0XYZ_N and _finites(self.g0xyz)

    @property
    def coords_ready(self) -> bool:
        """A finite ``[lat, lon]`` pair — the magnetic-declination trigger."""
        return len(self.coordinates) == COORDS_N and _finites(self.coordinates)

    @property
    def add_ready(self) -> bool:
        """A finite, non-zero manual offset — zero means "no adjustment"."""
        return np.isfinite(self.azimuth_add) and self.azimuth_add != 0


def rz(triggers: Triggers, coefs: Any) -> np.ndarray | None:
    """``Rz`` from ``g0xyz`` via the pipeline's own zeroing call, or ``None``.

    ``None`` means "no trigger to apply" (incomplete input) — the caller decides
    whether that is a disabled control or a failed fit; it is not an error here.
    """
    if not triggers.g0xyz_ready:
        lf.debug("g0xyz not complete — no Rz")
        return None

    from tcm._xr.coefs import get_coef_zeroing_matrix

    matrix, _ = get_coef_zeroing_matrix(
        Rz=None, g0xyz=np.asarray(triggers.g0xyz, dtype=np.float64), Ag=coefs["Ag"], Cg=coefs["Cg"]
    )
    if matrix is None:  # EAFP: the kernel is the authority on "no rotation"
        lf.debug("zeroing matrix not produced for g0xyz={}", triggers.g0xyz)
    return matrix


def azimuth_shift(base: float, triggers: Triggers, data_date: datetime | None = None) -> float:
    """Stored ``azimuth_shift_deg`` plus the manual/declination triggers.

    Rebuilt from the *base* on every call — a slider drag must re-derive the value,
    never accumulate onto the previous result.
    """
    from tcm.incl_calc.coefs import get_coef_azimuth_shift

    out = get_coef_azimuth_shift(
        triggers.azimuth_add if triggers.add_ready else None,
        tuple(triggers.coordinates) if triggers.coords_ready else None,
        base,
        # only when given: the kernel's own default is "now", and an explicit None
        # reaches mag_dec and dies there
        **({"data_date": data_date} if data_date is not None else {}),
    )
    return float(np.asarray(out).item() if isinstance(out, np.ndarray) else out)


def calib_patch(triggers: Triggers) -> dict[str, Any]:
    """Lab triggers → the ``coefficients.corrections`` one-shot patch.

    Unset triggers are **omitted** rather than written as empty: the block is
    consume-once, so an explicit ``[]``/``0`` would clear a trigger a later Run still
    needs (same reasoning as :meth:`mult.selector.Regions.patch`).
    """
    zeroing = {
        key: value
        for key, value in (
            ("g0xyz", [float(v) for v in triggers.g0xyz] if triggers.g0xyz_ready else None),
            (
                "time_ranges",
                [[start, end] for start, end in triggers.time_ranges_zeroing] or None,
            ),
        )
        if value
    }
    azimuth = {
        key: value
        for key, value in (
            ("coordinates", [float(v) for v in triggers.coordinates] if triggers.coords_ready else None),
            ("azimuth_add", float(triggers.azimuth_add) if triggers.add_ready else None),
            (
                "time_ranges",
                [[start, end] for start, end in triggers.time_ranges_azimuth] or None,
            ),
        )
        if value
    }
    return {key: body for key, body in (("zeroing", zeroing), ("azimuth", azimuth)) if body}


def to_prepare_coefs(triggers: Triggers) -> dict[str, Any]:
    """Triggers as :func:`tcm._xr.coefs.prepare_coefs` keyword arguments.

    The window keys are flattened to the list-of-pairs shape ``prepare_coefs``
    accepts, and only when non-empty.
    """
    kwargs: dict[str, Any] = {}
    if triggers.g0xyz_ready:
        kwargs["g0xyz"] = [float(v) for v in triggers.g0xyz]
    if triggers.coords_ready:
        kwargs["coordinates"] = tuple(triggers.coordinates)
    if triggers.add_ready:
        kwargs["azimuth_add"] = float(triggers.azimuth_add)
    for key, windows in (
        ("time_ranges_zeroing", triggers.time_ranges_zeroing),
        ("time_ranges_azimuth", triggers.time_ranges_azimuth),
    ):
        if windows:
            kwargs[key] = [[start, end] for start, end in windows]
    return kwargs
