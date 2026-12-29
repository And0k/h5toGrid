import copy
import dataclasses
from typing import Any, Callable, Final, get_type_hints

from omegaconf import OmegaConf

from tcm import config, paths, to_omegaconf

from ._cell_spec import resolve_dataclass_field

#: Sentinel for "no value here": an absent config path or no applicable default.
NO_DEFAULT: Final = object()


def default_cfg() -> dict:
    """Plain dict with the simplified view's sections: ``Load`` and ``Coefficients``."""
    return {section: _structured_section(section) for section in ("raw", "coefficients")}


def build_defaults(cls: type) -> dict[str, Any]:
    """Build `{field_name: default}` from a dataclass using :func:`get_field_default`.

    Nested dataclasses are recursively expanded into sub-dicts.
    """
    result: dict[str, Any] = {}
    for fld in dataclasses.fields(cls):
        d = to_omegaconf.get_field_default(fld)
        result[fld.name] = build_defaults(type(d)) if dataclasses.is_dataclass(type(d)) else d
    return result


# Derive section types from the unified Config - one import replaces the old flat model.
_SECTION_TYPES: dict[str, type] = {
    name: tp
    for name, tp in get_type_hints(config.Config).items()
    if name != "defaults" and dataclasses.is_dataclass(tp)
}

# Nested defaults for every config section - single source of truth for gray-out.
CFG_DEFAULTS: dict[str, dict[str, Any]] = {
    section: build_defaults(cls) for section, cls in _SECTION_TYPES.items()
}


def _structured_section(section: str) -> dict[str, Any]:
    """Plain-dict defaults for one ``Config`` section via its structured type."""
    return OmegaConf.to_container(OmegaConf.structured(_SECTION_TYPES[section]()), resolve=True)


def full_default_cfg() -> dict:
    """Plain dict with defaults for every ``Config`` section (full-mode placeholder)."""
    return {section: _structured_section(section) for section in _SECTION_TYPES}


def ensure_full_cfg(cfg: dict) -> dict:
    """Backfill missing ``Config`` sections/leaves in *cfg* with structured defaults.

    Full-mode tree renders whatever keys *cfg* carries - a placeholder or thin
    run YAML holding only one stage would show just that stage. Missing sections
    are added whole; present sections are deep-filled leaf-wise so every option
    is visible (defaults render dim gray via ``CFG_DEFAULTS``). Mutates and
    returns *cfg*.
    """
    for section in _SECTION_TYPES:
        if not isinstance(cfg.get(section), dict):
            cfg[section] = _structured_section(section)
        else:
            _deep_fill(cfg[section], _structured_section(section))
    return cfg


def _deep_fill(target: dict, defaults: dict) -> None:
    """Insert missing leaves from *defaults* into *target* recursively (in place)."""
    for k, v in defaults.items():
        if k not in target:
            target[k] = copy.deepcopy(v)
        elif isinstance(target[k], dict) and isinstance(v, dict):
            _deep_fill(target[k], v)


def set_path(cfg: dict, dotted: str, value: Any) -> None:
    """Assign *value* at *dotted* in a plain nested dict, creating parents."""
    *parents, leaf = dotted.split(".")
    node = cfg
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = value


def explicit_none(cfg: Any, dotted: str) -> bool:
    """True when *dotted* is present in *cfg* and set to ``None`` (a real disable)."""
    return to_omegaconf.select_path(cfg, dotted, NO_DEFAULT) is None


# ── Coefficient shape inference ──────────────────────────────────────────────

_COEF_META_SKIP = frozenset(("dates", "date", "path"))  # tree-level metadata, not row items


def _leaf_default(value: Any) -> Callable[[], Any]:
    """Factory returning a fresh copy of one model default (mutable lists safe)."""
    return lambda: copy.deepcopy(value)


def _flat_coefs_type() -> type:
    """Flat coefficient vocabulary of ``config.ConfigCoefficients`` as one dataclass.

    The sheet iterates dataclass fields of the flat coefficient mapping while the
    unified model nests them under ``coefficients``; this view keeps leaf
    names, annotated types and defaults so :func:`infer_coef_shapes` is unchanged.
    """
    defaults = config.coef_defaults()
    return dataclasses.make_dataclass(
        "Coefs",
        [
            (
                leaf,
                resolve_dataclass_field(config.ConfigCoefficients, dotted),
                dataclasses.field(default_factory=_leaf_default(defaults.get(leaf))),
            )
            for leaf, dotted in config.leaf_paths().items()
        ],
    )


COEFS_TYPE: type = _flat_coefs_type()


def _shape_of(value: Any) -> tuple[int, ...]:
    """Concrete default → shape tuple.  Scalar=(), 1D=(n,), 2D=(n, m)."""
    if isinstance(value, list):
        return (len(value), len(value[0])) if value and isinstance(value[0], list) else (len(value),)
    return ()


def _shape_from_annotation(tp: Any) -> tuple[int, ...]:
    """Shape carried by ``Annotated[T, n]``/``Annotated[T, (n, m)]``; ``()`` if absent."""
    return config.shape_of(tp)


def infer_coef_shapes(coefs_type: type = COEFS_TYPE) -> dict[str, tuple[int, ...]]:
    """Derive coefficient array shapes from a structured config's defaults.

    Shape sources (priority):
      1. Default value structure (when not ``None``)
      2. ``Annotated`` metadata (e.g. ``Annotated[list[float], 3]``)

    Restrictions:
      - Fields must follow the convention: ``List[List[float]]`` for 2D,
        ``List[float]`` for 1D, ``float`` for scalar.
      - ``None``-default fields **must** carry ``Annotated`` metadata.
      - ``dates`` / ``date`` fields are skipped (tree-level metadata).
    """
    hints = get_type_hints(coefs_type, include_extras=True)
    shapes: dict[str, tuple[int, ...]] = {}
    for fld in dataclasses.fields(coefs_type):
        if fld.name in _COEF_META_SKIP:
            continue
        default = to_omegaconf.get_field_default(fld)
        shapes[fld.name] = (
            _shape_of(default) if default is not None else _shape_from_annotation(hints[fld.name])
        )
    return shapes


COEF_SHAPES: dict[str, tuple[int, ...]] = infer_coef_shapes()

# Simplified-mode (non-full GUI) `processing.binning` overrides - written by Scan into
# generated run YAMLs, explicitly overwriting the full-mode model defaults
# (``config.BinningConfig``). Run, full mode and the CLI never apply them.
SIMPLE_OUT_DEFAULTS: dict[str, Any] = {"dt_bins": [0], "dt_bins_min_save_text": 0}


def default_out_db_path(cfg: Any) -> str:
    """Auto-resolved ``write.nc.db_path`` (``*.proc.nc``) for *cfg*, or ``""``.

    Thin delegate over :func:`tcm.paths.resolve_out_default` - an absent
    ``write.nc.db_path`` renders as its generated default (gray, not "disabled");
    ``None`` when the run cannot need the file (no positive ``dt_bins`` or
    binary output disabled) reads as ``""`` here.
    """
    return paths.resolve_out_default(cfg, "db") or ""


def default_out_avg_db_path(cfg: Any) -> str:
    """Auto-resolved ``write.nc.avg_db_path`` (``*.proc_Avg.nc``) for *cfg*, or ``""``."""
    return paths.resolve_out_default(cfg, "avg_db") or ""


def default_for_path(path: str) -> Any:
    """Walk dotted config path through :data:`CFG_DEFAULTS`, return default or :data:`NO_DEFAULT`.

    Handles array indices (e.g. ``Ag[0]``) and ``None`` → ``""``.
    """
    parts = path.split(".")
    if not parts or parts[0] not in CFG_DEFAULTS:
        return NO_DEFAULT
    current: Any = CFG_DEFAULTS[parts[0]]
    for part in parts[1:]:
        if current is None:
            return ""
        # Handle array indices like "Ag[0]"
        if "[" in part:
            name, idx_str = part.split("[", 1)
            idx = int(idx_str.rstrip("]"))
        else:
            name, idx = part, None
        if isinstance(current, dict) and name in current:
            current = current[name]
        else:
            return NO_DEFAULT
        if idx is not None:
            if current is None:
                return ""
            if isinstance(current, (list, tuple)) and idx < len(current):
                current = current[idx]
            else:
                return NO_DEFAULT
    return current

