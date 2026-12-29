"""Classify Hydra structured-config field types for tksheet widget rendering.

Maps dataclass field types to ``CellSpec`` describing how each cell should
be rendered: ``bool`` → checkbox, ``Enum`` (including ``StrEnum``) →
dropdown, ``str``/``Path`` → left-aligned text, ``int``/``float`` →
right-aligned number, ``date``/``datetime`` → right-aligned date.

Resolution walks the dataclass tree along a dotted path (e.g.
``"control.execution.return_"``) via :func:`resolve_dataclass_field`.  An all-bool
dataclass is detected by :func:`bool_fields_for_path` and rendered as one row
of sequential checkboxes instead of child rows.
"""

from __future__ import annotations

import functools
import os
import types
from contextlib import suppress
from dataclasses import dataclass, fields, is_dataclass
from datetime import date, datetime, time
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import (
    Annotated,
    Any,
    Final,
    Literal,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

import numpy as np

CellKind = Literal["bool", "text", "number", "date", "enum"]

DATE_DISPLAY_FMT: Final = "%Y-%m-%d %H:%M:%S"
DATE_DISPLAY_MINUTES_FMT: Final = "%Y-%m-%d %H:%M"
DATE_DISPLAY_PLACEHOLDER: Final = "YYYY-MM-DD HH:MM:SS"


@dataclass(frozen=True, slots=True)
class CellSpec:
    kind: CellKind = "text"
    enum: type[Enum] | None = None


TEXT_SPEC: Final = CellSpec("text")
BOOL_SPEC: Final = CellSpec("bool")
NUMBER_SPEC: Final = CellSpec("number")
DATE_SPEC: Final = CellSpec("date")


# ── type unwrapping ──────────────────────────────────────────────────────────


def _unwrap(tp: Any) -> Any:
    """Unwrap ``Annotated`` / ``Optional`` / ``Union`` — return first concrete type."""
    while True:
        origin = get_origin(tp)
        if origin is Annotated:
            tp = get_args(tp)[0]
        elif origin is Union or isinstance(origin, types.UnionType):
            args = tuple(a for a in get_args(tp) if a is not type(None))
            if len(args) == 1:
                tp = args[0]
            else:
                return args[0] if args else tp
        else:
            return tp


def _unwrap_optional(tp: Any) -> Any:
    """Unwrap ``Optional`` but keep ``Annotated`` metadata for variant detection."""
    while True:
        origin = get_origin(tp)
        if origin is Union or isinstance(origin, types.UnionType):
            args = tuple(a for a in get_args(tp) if a is not type(None))
            if len(args) == 1:
                tp = args[0]
                continue
            return args[0] if args else tp
        return tp


# ── classification ───────────────────────────────────────────────────────────


def _annotated_enum(args: tuple[Any, ...]) -> type[Enum] | None:
    """First ``Enum`` subclass in ``Annotated`` metadata (schema variant declaration)."""
    return next((a for a in args if isinstance(a, type) and issubclass(a, Enum)), None)


def classify_type(tp: Any) -> CellSpec:
    """Map a (possibly wrapped) Python type → ``CellSpec``.

    ``Annotated[T, SomeEnum]`` declares the closed variant set for a field whose
    storage type stays ``T`` (Hydra keeps accepting plain strings); the GUI
    renders it as a dropdown without any path table.
    """
    origin = get_origin(tp)
    if origin is Annotated:
        (base, *meta) = get_args(tp)
        if (enum := _annotated_enum(tuple(meta))) is not None:
            return CellSpec("enum", enum)
        return classify_type(base)
    if origin is Union or isinstance(origin, types.UnionType):
        args = tuple(a for a in get_args(tp) if a is not type(None))
        return classify_type(args[0]) if args else TEXT_SPEC
    if isinstance(tp, type):
        if issubclass(tp, bool):
            return BOOL_SPEC
        if issubclass(tp, Enum):
            return CellSpec("enum", tp)
        if issubclass(tp, (str, os.PathLike, Path)):
            return TEXT_SPEC
        if issubclass(tp, (int, float, Decimal)):
            return NUMBER_SPEC
        if issubclass(tp, (date, datetime, time)):
            return DATE_SPEC
    # List[T] → classify by inner type (calib vectors like list[float] → number, list[str]→text)
    if origin is list:
        inner = get_args(tp)[0] if get_args(tp) else None
        if inner is not None:
            return classify_type(inner)
    return TEXT_SPEC


# ── dataclass path resolution ────────────────────────────────────────────────


def resolve_dataclass_field(root: Any, path: str) -> Any:
    """Walk the dataclass tree along *path* (e.g. ``"control.execution.return_"``) and return the leaf type."""
    tp = root
    for part in filter(None, path.split(".")):
        tp = _unwrap(tp)
        if not is_dataclass(tp):
            return Any
        dc = tp if isinstance(tp, type) else type(tp)
        with suppress(NameError, TypeError):
            hints = get_type_hints(dc, include_extras=True)
        if "hints" not in locals() or part not in hints:
            hints = {f.name: f.type for f in fields(dc)}
        if part not in hints:
            return Any
        tp = hints[part]
    return _unwrap_optional(tp)


def bool_fields_for_path(root: type | None, path: str) -> tuple[str, ...] | None:
    """Field names when *path* resolves to an all-bool dataclass (bool-group row)."""
    if root is None:
        return None
    tp = _unwrap(resolve_dataclass_field(root, path))
    if not (isinstance(tp, type) and is_dataclass(tp)):
        return None
    with suppress(NameError, TypeError):
        hints = get_type_hints(tp, include_extras=True)
    names: list[str] = []
    for f in fields(tp):
        ft = _unwrap(hints.get(f.name, f.type))
        if not (isinstance(ft, type) and issubclass(ft, bool)):
            return None
        names.append(f.name)
    return tuple(names) or None


@functools.lru_cache(maxsize=4096)
def spec_for_path(root: type | None, path: str) -> CellSpec:
    """Resolve *path* against the Hydra dataclass *root* → :class:`CellSpec`."""
    return TEXT_SPEC if root is None else classify_type(resolve_dataclass_field(root, path))


# ── OmegaConf → dataclass type ──────────────────────────────────────────────


def schema_type(cfg: Any) -> type | None:
    """Extract the structured-config dataclass type from an OmegaConf DictConfig."""
    try:
        from omegaconf import OmegaConf

        return OmegaConf.get_type(cfg)
    except (ImportError, AttributeError, TypeError):
        return cfg if isinstance(cfg, type) else type(cfg)


# ── helpers for tksheet widgets ──────────────────────────────────────────────


def enum_values(enum: type[Enum]) -> list[str]:
    """Return display values for an Enum (values for StrEnum, names otherwise)."""
    return [str(e.value) for e in enum]


def as_bool(value: Any) -> bool:
    """Coerce a cell value to bool (handles str variants like 'true', 'on')."""
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def unwrap_singleton(v: Any) -> Any:
    """Collapse ``[x]`` / ``[[x]]`` / 1-elem arrays to ``x`` (recursively).

    Array nesting in tksheet is expressed by child rows / extra columns,
    never by ``[]`` inside a cell: a column-vector element ``[x]`` reaching a
    scalar cell must unwrap to ``x`` instead of stringifying as ``[x]``.
    """
    while True:
        if isinstance(v, np.ndarray) and v.size == 1:
            v = v.item()
        elif isinstance(v, (list, tuple)) and len(v) == 1:
            v = v[0]
        else:
            return v


def any2str(v: Any) -> str:
    """
    String formatting for cell display: :g for floats, str for other types.

    :param v: _description_
    :return: _description_
    """
    if v is None:
        return ""
    v = unwrap_singleton(v)
    if isinstance(v, (float, np.floating)):
        return f"{v:g}"
    return str(v)


def edit_text(v: Any) -> str:
    """Full-precision editor text (shortest float64 repr), unlike display :func:`any2str`.

    Datetime fractions are preserved but trailing zeros trimmed (``.600000`` →
    ``.6`` — same instant, shortest spelling); whole seconds stay plain.
    """
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    if isinstance(v, datetime) and v.microsecond:
        return str(v).rstrip("0").rstrip(".")
    s = str(v)
    return s.rstrip("0").rstrip(".") if isinstance(v, np.datetime64) and "." in s else s


def parse_float(v: str) -> float | None:
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def as_date(s: str) -> datetime | None:
    """Create datetime if s is an ISO date string or looks like an naive European dd.mm.yyyy"""
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        parts = s.split(".")
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            try:
                return datetime.strptime(s, "%d.%m.%Y")
            except ValueError:
                return None


def display_date(value: Any) -> str | None:
    """Return *value* in the GUI's canonical date form, ``YYYY-MM-DD HH:MM:SS[.ffffff]``.

    Parsing is deliberately delegated to :func:`as_date`, so every accepted input
    spelling (ISO with ``T``, ISO with a space, or ``dd.mm.yyyy``) converges here.
    A sub-second fraction is preserved at microsecond width (the ``str(datetime)``
    spelling, so normalization stays idempotent); whole seconds stay plain.
    Unparseable values return ``None`` and must be preserved by the caller for the
    validation path to mark them invalid.
    """
    if not (d := as_date(str(value))):
        return None
    base = d.strftime(DATE_DISPLAY_FMT)
    return f"{base}.{d.microsecond:06d}" if d.microsecond else base


def iso_secs(s: str) -> str | None:
    """Canonical YAML timestamp: *s* via :func:`as_date` → ISO ``T``-separated.

    Single format contract for every date write-back (``raw.time_ranges``,
    ``coefficients.corrections.*.time_ranges_*``, ``metadata.time_range``): cells display
    ``str(datetime)`` (space-separated), while a space/``T`` mix inside one
    stored list makes ``pd.to_datetime`` fail wholesale (pandas 2 format
    inference) — so stored values normalize to one ``T`` separator here, and the
    parse boundary (``csv_io.time_corr.parse_time_ranges``) reads with
    ``format="ISO8601"``, which accepts a whole/fractional mix per element.
    A sub-second fraction is preserved (trailing zeros trimmed, ``.600000`` →
    ``.6``) — never silently truncated; whole seconds stay plain.  ``None`` =
    unparseable; empties pass through via ``iso_secs(s) or s``.
    """
    if not (d := as_date(s)):
        return None
    if d.microsecond:
        return d.isoformat(sep="T", timespec="microseconds").rstrip("0").rstrip(".")
    return d.isoformat(sep="T", timespec="seconds")
