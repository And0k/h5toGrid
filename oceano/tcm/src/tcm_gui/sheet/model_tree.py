"""Model-driven row specs for the config sheet.

Walks a dataclass model (type + current values) and emits :class:`RowSpec`
items describing one tree row each.  This is the **single** tree-shape source
for the sheet: simple and full mode are the same walk with advanced leaves
pruned, and no GUI table owns a tree shape of its own.  The render hints
(:class:`tcm.config.Render`, :class:`Role`, :class:`Visibility`) live on the
model fields and are read through ``get_type_hints(include_extras=True)``.

Row kinds map to the sheet insertion routines:

* ``GROUP``/``DICT_GROUP`` - non-editable container row (``max_col=0``) whose
  children follow;
* ``LEAF`` - one editable value row;
* ``TIME_RANGES`` - multi-column pairwise date row (validated);
* ``BOOL_GROUP`` - all-bool dataclass rendered as one row of checkboxes;
* ``SOURCE_PATH``/``COEF_PATH`` - browseable locator cells;
* ``COEF`` - coefficient leaf with its calibration date cell (the flat leaf
  name stays the key: coefficient documents and NC groups address it that way).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import UnionType
from typing import Annotated, Any, get_args, get_origin, get_type_hints

from tcm import states
from tcm.config import Config, leaf_paths, shape_of
from tcm.config.types import Render, RenderKind, Role, RoleName, Visibility, VisibilityLevel
from tcm.to_omegaconf import get_field_default

#: Prefix of the coefficient subtree inside the model.
COEFS_PREFIX = "coefficients"

#: Dotted path (relative to ``coefficients``) → flat coefficient leaf name.
_FLAT_LEAF_BY_REL = {dotted: flat for flat, dotted in leaf_paths().items()}


class RowKind(StrEnum):
    """How the sheet renders one model row."""

    GROUP = "group"
    DICT_GROUP = "dict_group"
    LEAF = "leaf"
    TIME_RANGES = "time_ranges"
    BOOL_GROUP = "bool_group"
    SOURCE_PATH = "source_path"
    COEF_PATH = "coef_path"
    COEF = "coef"


@dataclass(frozen=True, slots=True)
class RowSpec:
    """One tree row emitted by the walker (iids are assigned by the sheet)."""

    path: str  # dotted model path
    label: str  # display text
    kind: RowKind = RowKind.LEAF
    value: Any = None  # current leaf value / row values
    field_type: Any = None  # resolved leaf type
    shape: tuple[int, ...] = ()  # Annotated shape (coef rows)
    date: str = ""  # coef date cell
    meta: Mapping[str, Any] = field(default_factory=dict)  # render hints (role, keys)
    children: tuple[RowSpec, ...] = ()


# ---------------------------------------------------------------------------
# Type inspection
# ---------------------------------------------------------------------------


def _unwrap(tp: Any) -> Any:
    """Strip ``Annotated``/``Optional`` wrappers → the concrete type."""
    while (origin := get_origin(tp)) is not None:
        args = get_args(tp)
        if origin is Annotated:
            tp = args[0]
            continue
        stripped = tuple(a for a in args if a is not type(None))
        if (
            origin is UnionType or origin is not list and origin is not dict and origin is not tuple
        ) and stripped:
            tp = stripped[0]
            continue
        return tp
    return tp


def _metadata(tp: Any) -> tuple[Any, ...]:
    """Marker metadata of the outermost ``Annotated`` wrapper."""
    while get_origin(tp) is not None:
        args = get_args(tp)
        if get_origin(tp) is Annotated:
            return tuple(args[1:])
        stripped = tuple(a for a in args if a is not type(None))
        if len(stripped) != 1:
            return ()
        tp = stripped[0]
    return ()


def _marker(meta: tuple[Any, ...], cls: type) -> Any | None:
    """First metadata item of type *cls* (``None`` when absent)."""
    return next((m for m in meta if isinstance(m, cls)), None)


def _is_dataclass_type(tp: Any) -> bool:
    return isinstance(tp, type) and dataclasses.is_dataclass(tp)


def _is_dict_type(tp: Any) -> bool:
    """True for ``dict[...]``/``Mapping[...]``-shaped annotations."""
    base = _unwrap(tp)
    return base is dict or get_origin(base) is dict


def _value_shape(value: Any) -> tuple[int, ...]:
    """Concrete value → shape tuple: scalar ``()``, vector ``(n,)``, matrix ``(n, m)``."""
    if value is None or isinstance(value, (str, bytes, Mapping)):
        return ()
    if hasattr(value, "shape"):  # numpy arrays
        return tuple(int(size) for size in value.shape)
    if isinstance(value, (list, tuple)):
        if not value:
            return (0,)
        return (len(value), len(value[0])) if isinstance(value[0], (list, tuple)) else (len(value),)
    return ()


def _hints(cls: type) -> dict[str, Any]:
    """Field name → resolved annotation (extras kept)."""
    return get_type_hints(cls, include_extras=True)


def _humanize(name: str) -> str:
    """Display label for a field name (stage names reuse the states registry)."""
    return states.display_name(name)


def _values_of(value: Any) -> Mapping[str, Any]:
    """Dataclass instance → ``{field: value}``; mappings pass through."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    return value if isinstance(value, Mapping) else {}


# ---------------------------------------------------------------------------
# Date sidecar collection
# ---------------------------------------------------------------------------


def collect_dates(value: Any, tp: Any) -> tuple[dict[str, str], str]:
    """Pull hidden ``Role(DATE)`` leaves out of a dataclass subtree.

    Returns ``({coef_leaf: date}, overall_date)``: the per-coef mapping
    (``CoefDates.dates``) and the overall date (``CoefDates.date``).  Hidden
    leaves never become rows; coefficient rows consume them as date cells.
    """
    per_coef: dict[str, str] = {}
    overall = ""

    def visit(val: Any, cur_tp: Any) -> None:
        nonlocal overall
        if not _is_dataclass_type(cur_tp):
            return
        values = _values_of(val)
        for name, hint in _hints(cur_tp).items():
            child = values.get(name)
            if (role := _marker(_metadata(hint), Role)) is not None and role.name is RoleName.DATE:
                if isinstance(child, Mapping):
                    per_coef.update({str(k): str(v) for k, v in child.items() if v})
                elif child:
                    overall = str(child)
            elif _is_dataclass_type(_unwrap(hint)):
                visit(child, _unwrap(hint))

    visit(value, tp)
    return per_coef, overall


# ---------------------------------------------------------------------------
# Walker
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _WalkState:
    """Settings shared by the whole walk."""

    simple: bool = False
    dates: Mapping[str, str] = field(default_factory=dict)


def _effective_visibility(meta: tuple[Any, ...], inherited: VisibilityLevel) -> VisibilityLevel:
    """Explicit marker wins, else the inherited level."""
    marker = _marker(meta, Visibility)
    return marker.level if marker is not None else inherited


def _walk(
    value: Any,
    tp: Any,
    *,
    path: str,
    label: str,
    inherited: VisibilityLevel,
    state: _WalkState,
    default: Any = None,
    dict_keys: tuple[str, ...] = (),
) -> RowSpec | None:
    """Walk one field/value pair; ``None`` when pruned."""
    meta = _metadata(tp)
    vis = _effective_visibility(meta, inherited)
    if vis is VisibilityLevel.HIDDEN:
        return None
    base = _unwrap(tp)

    # Containers are always walked so a simple-mode leaf deeper down stays reachable.
    if _is_dataclass_type(base):
        return _walk_dataclass(value, base, path=path, label=label, inherited=vis, state=state)

    if state.simple and vis is not VisibilityLevel.SIMPLE:
        return None

    render = _marker(meta, Render)
    role = _marker(meta, Role)
    leaf_label = path.rsplit(".", 1)[-1] if path else label  # leaves keep their model name
    if base is dict or get_origin(base) is dict:
        current = value if isinstance(value, Mapping) else {}
        keys = dict.fromkeys((*dict_keys, *(default or {}), *current))
        return RowSpec(
            path=path,
            label=label,
            kind=RowKind.DICT_GROUP,
            value=current,
            children=tuple(
                RowSpec(path=f"{path}.{key}", label=str(key), value=current.get(key)) for key in keys
            ),
        )

    if render is not None and render.kind is RenderKind.TIME_RANGES:
        return RowSpec(path=path, label=leaf_label, kind=RowKind.TIME_RANGES, value=list(value or []))

    if role is not None and role.name is RoleName.SOURCE_PATH:
        return RowSpec(path=path, label=leaf_label, kind=RowKind.SOURCE_PATH, value=value)
    if role is not None and role.name is RoleName.COEFS_PATH:
        return RowSpec(path=path, label=leaf_label, kind=RowKind.COEF_PATH, value=value)

    if path == COEFS_PREFIX or path.startswith(COEFS_PREFIX + "."):
        leaf = path.rsplit(".", 1)[-1]
        # Labels are model names; the flat leaf name keys documents/NC/dates.
        flat = _FLAT_LEAF_BY_REL.get(path.removeprefix(f"{COEFS_PREFIX}."), leaf)
        return RowSpec(
            path=path,
            label=leaf,
            kind=RowKind.COEF,
            value=value,
            field_type=base,
            # Annotated shape, else the default/value structure: Vabs.k carries
            # no Annotated metadata but its default list fixes the row width.
            shape=shape_of(tp) or _value_shape(default if default is not None else value),
            date=str(state.dates.get(flat, "")),
            meta={"key": flat},
        )

    return RowSpec(
        path=path, label=leaf_label, kind=RowKind.LEAF, value=value, field_type=base, shape=shape_of(tp)
    )


def _walk_dataclass(
    value: Any,
    tp: type,
    *,
    path: str,
    label: str,
    inherited: VisibilityLevel,
    state: _WalkState,
) -> RowSpec | None:
    """One dataclass node: bool-group row or a group with walked children."""
    values = _values_of(value)
    hints = _hints(tp)
    fields = {f.name: f for f in dataclasses.fields(tp)}
    names = tuple(hints)

    if names and all(
        isinstance(_unwrap(hints[n]), type) and issubclass(_unwrap(hints[n]), bool) for n in names
    ):
        if state.simple and inherited is not VisibilityLevel.SIMPLE:
            return None
        return RowSpec(
            path=path,
            label=label,
            kind=RowKind.BOOL_GROUP,
            value={n: bool(values.get(n, False)) for n in names},
            meta={"bool_fields": names},
        )

    # Symmetric editable dicts: min/max (and similar sibling pairs) share one
    # key vocabulary so a key added to either limit appears in both.
    dict_keys = tuple(
        dict.fromkeys(
            key
            for name in names
            if _is_dict_type(hints[name])
            for source in (get_field_default(fields[name]), values.get(name) or {})
            for key in (source or {})
        )
    )
    children = tuple(
        row
        for name in names
        if (
            row := _walk(
                values.get(name),
                hints[name],
                path=f"{path}.{name}" if path else name,
                label=_humanize(name),
                inherited=inherited,
                state=state,
                default=get_field_default(fields[name]) if name in fields else None,
                dict_keys=dict_keys,
            )
        )
        is not None
    )
    if not children:
        return None  # nothing visible below (e.g. a group of hidden date leaves)
    return RowSpec(path=path, label=label, kind=RowKind.GROUP, value=values, field_type=tp, children=children)


def walk_model(
    cfg: Mapping[str, Any] | None, root: type = Config, *, simple: bool = False
) -> tuple[RowSpec, ...]:
    """Walk a config mapping against the model *root* → stage-root rows.

    Every section of the model becomes one root row labelled through
    :func:`tcm.states.display_name` (``load`` → ``Load``); hidden leaves are
    consumed as date cells, advanced subtrees are pruned when *simple*.
    """
    cfg = cfg or {}
    hints = _hints(root)
    fields = {f.name: f for f in dataclasses.fields(root)}
    state = _WalkState(simple=simple, dates=collect_dates(cfg, root)[0])
    return tuple(
        row
        for name in hints
        if name != "defaults"
        and (
            row := _walk(
                cfg.get(name),
                hints[name],
                path=name,
                label=_humanize(name),
                inherited=VisibilityLevel.ADVANCED,
                state=state,
                default=get_field_default(fields[name]),
            )
        )
        is not None
    )


def walk_extensions(extensions: Mapping[str, Any] | None) -> tuple[RowSpec, ...]:
    """Walk the linked-document composition (``extensions``) under its own root.

    Calibration rows are marked ``sidecar`` so ``patch.is_skipped`` never writes
    them into the run YAML.
    """
    from tcm.config.extensions import ExtensionsConfig

    extensions = extensions or {}
    hints = _hints(ExtensionsConfig)
    state = _WalkState()
    return tuple(
        _mark_sidecar(row)
        for name in hints
        if (
            row := _walk(
                extensions.get(name),
                hints[name],
                path=f"extensions.{name}",
                label=_humanize(name),
                inherited=VisibilityLevel.ADVANCED,
                state=state,
            )
        )
        is not None
    )


def _mark_sidecar(row: RowSpec) -> RowSpec:
    """Tag a row subtree as linked-document content (never patched into the run YAML)."""
    return dataclasses.replace(
        row,
        meta={**row.meta, "sidecar": True},
        children=tuple(_mark_sidecar(c) for c in row.children),
    )
