"""Generic sheet → YAML patch builder — dataclass-typed "write all non-default".

Pure-logic sidekick to :class:`tcm_gui.sheet.ConfigSheet`: turns the
sheet's ``_meta`` + cell strings into the minimal override patch that
``config_yaml.update_run_yaml`` merges. No tkinter here — the caller injects
a ``cell_str(iid, col)`` reader, so the builder is unit-testable headless.

Type source is the Hydra structured-config dataclass (``_config_root``),
resolved via :func:`tcm_gui._cell_spec.resolve_dataclass_field` — never the
``is_string`` / ``max_col`` / ``"["`` display heuristics.  Date rows
(``check: "sorted"`` — ``raw.time_ranges``,
``coefficients.corrections.*.time_ranges_*``) are validated before
writing: every value is canonicalized through
:func:`tcm_gui._cell_spec.iso_secs` (ISO ``T``-separated seconds) and a row
holding an unparseable cell is **skipped** with a warning — the stored YAML
value survives instead of a mixed-format list that ``pd.to_datetime`` would
reject at load (see :func:`tcm_gui._cell_spec.iso_secs`).  Special subtrees
keep their dedicated write paths and are skipped here:

* ``raw.path`` + ``coefficients`` (matrix/date/``dates`` machinery);
* ``metadata*`` rows — owned by the metadata node mixin;
* linked-document (sidecar) rows;
* coef date cells (``has_date``).

All-bool dataclass rows (``bool_fields`` meta) are written field-per-cell as
``<path>.<field>`` overrides before the generic leaf logic runs.

``int`` vs ``float`` is strict: ``processing.binning.dt_bins: list[int]`` accepts only
canonical int spellings — ``"600.0"`` skips the row instead of silently
writing ``600.0`` (the old ``parse_float``-for-everything bug).
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import is_dataclass
from datetime import date, datetime, time
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any, Final, get_args, get_origin

from utils import log_init

from tcm.config_yaml import RESET
from tcm_gui._cell_spec import _unwrap, as_bool, iso_secs, parse_float, resolve_dataclass_field
from tcm_gui.cli_cfg import NO_DEFAULT, default_for_path

_lf = log_init.LoggingStyleAdapter(__name__)

_LEAF_RE: Final = re.compile(r"\[\d+\]")
_MISSING: Final = object()
_SKIP_TOP: Final = frozenset({"defaults", "hydra", "metadata"})
#: Prefix of the coefficient subtree inside the model.
_COEFS_PREFIX: Final = "coefficients"
#: Subtree of ``prepare`` written through the generic patch: one-shot corrections
#: and auto-fit trigger are ordinary editable settings, not coefficient leaves.
_CORRECTIONS_PREFIX: Final = f"{_COEFS_PREFIX}.corrections"
_INPUT_PATH: Final = "raw.path"


def _base(path: str) -> str:
    """Strip ``[i]`` indices — ``processing.binning.dt_bins[2]`` → ``…dt_bins``."""
    return _LEAF_RE.sub("", path)


def _leaf_kind(root: Any, base: str) -> tuple[str, type[Enum] | None]:
    """Dataclass leaf kind for *base*: ``bool|int|float|text|date|enum|dict|list|none``."""
    if root is None:
        return "text", None
    tp = _unwrap(resolve_dataclass_field(root, base))
    if tp is Any or tp is None:
        return ("none", None) if tp is None else ("text", None)
    if isinstance(tp, type):
        if issubclass(tp, bool):
            return "bool", None
        if issubclass(tp, Enum):
            return "enum", tp
        if issubclass(tp, (str, Path, os.PathLike)):
            return "text", None
        if issubclass(tp, int):
            return "int", None
        if issubclass(tp, (float, Decimal)):
            return "float", None
        if issubclass(tp, (date, datetime, time)):
            return "date", None
        if is_dataclass(tp):
            return "dict", None
    if get_origin(tp) is list:
        return "list", None
    if get_origin(tp) is dict:
        return "dict", None
    return "text", None


def _elem_kind(root: Any, base: str) -> str:
    """Element kind for ``list[T]`` at *base* — ``bool|int|float|text|date``."""
    tp = _unwrap(resolve_dataclass_field(root, base)) if root is not None else Any
    if get_origin(tp) is list and (args := get_args(tp)):
        inner = _unwrap(args[0])
        if isinstance(inner, type):
            if issubclass(inner, bool):
                return "bool"
            if issubclass(inner, int):
                return "int"
            if issubclass(inner, (float, Decimal)):
                return "float"
            if issubclass(inner, (date, datetime, time)):
                return "date"
            if issubclass(inner, (str, Path)):
                return "text"
    return "text"


def parse_int_strict(v: str) -> int | None:
    """Strict int parse — ``"600"`` ok; ``"600.0"``/``"1e3"``/``"abc"`` → None (row skipped)."""
    s = v.strip()
    if not s or not re.fullmatch(r"[+-]?\d+", s):
        return None
    with suppress(ValueError):
        return int(s)
    return None


def convert_cell(kind: str, v: str) -> Any:
    """Convert one cell string per leaf *kind*; None = unparseable (row skipped)."""
    if kind == "bool":
        return as_bool(v)
    if kind == "int":
        return parse_int_strict(v)
    if kind == "float":
        return parse_float(v)
    return v  # text/date/enum — verbatim (date validity vetted by _on_edit)


def _scalar_equal(kind: str, a: Any, b: Any) -> bool:
    """True when sheet-read *a* matches default *b* (int/float/bool-aware)."""
    if b is None:
        return False  # non-empty cell vs None default → changed
    if kind == "int":
        with suppress(TypeError, ValueError):
            return int(a) == int(b)
    if kind == "float":
        with suppress(TypeError, ValueError):
            return float(a) == float(b)
    if kind == "bool":
        return bool(a) == bool(b)
    if str(a) == str(b):
        return True
    with suppress(TypeError, ValueError):  # text-kind numeric leaf (e.g. dict value): "1" == 1.0
        return float(a) == float(b)
    return False


def _values_equal(kind: str, conv: list, dflt: Any) -> bool:
    """True when sheet-read *conv* matches default *dflt* (shape + value)."""
    if not isinstance(dflt, (list, tuple)):
        return len(conv) == 1 and _scalar_equal(kind, conv[0], dflt)
    return len(conv) == len(dflt) and all(_scalar_equal(kind, a, b) for a, b in zip(conv, dflt))


def _lookup_dotted(root: Any, path: str) -> Any:
    """Read *path* (dotted + ``[i]`` indices) from *root*; ``_MISSING`` if absent."""
    node = root
    for part in path.split("."):
        m = re.fullmatch(r"([^\[]+)(.*)", part)
        if not m or not isinstance(node, Mapping):
            return _MISSING
        name, rest = m.groups()
        node = node.get(name, _MISSING)
        for idx_s in re.findall(r"\[(\d+)\]", rest):
            idx = int(idx_s)
            if not isinstance(node, (list, tuple)) or idx >= len(node):
                return _MISSING
            node = node[idx]
        if node is _MISSING:
            return _MISSING
    return node


def _as_list(value: Any) -> list:
    """Normalize a loaded scalar/list to the comparison list shape."""
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _loaded_is_default(loaded: Any, kind: str, dflt: Any) -> bool:
    """True when a loaded value is absent, ``None`` or equals the schema default."""
    if loaded is _MISSING or loaded is None:
        return True
    if dflt is NO_DEFAULT:
        return False
    return _values_equal(kind, _as_list(loaded), dflt)


def assign_dotted(root: dict, path: str, value: Any) -> None:
    """Assign *value* into nested *root* along dotted *path* with ``[i]`` indices."""
    node: Any = root
    parts = path.split(".")
    for part in parts[:-1]:
        if "[" in part:
            name, idx = part[:-1].split("[", 1)
            lst = node.setdefault(name, [])
            i = int(idx.rstrip("]"))
            while len(lst) <= i:
                lst.append({})
            node = lst[i]
        else:
            nxt = node.get(part)
            if not isinstance(nxt, dict):
                nxt = node[part] = {}
            node = nxt
    last = parts[-1]
    if "[" in last:
        name, idx = last[:-1].split("[", 1)
        lst = node.setdefault(name, [])
        if not isinstance(lst, list):
            lst = node[name] = []
        i = int(idx.rstrip("]"))
        while len(lst) <= i:
            lst.append(None)
        lst[i] = value
    else:
        node[last] = value


def is_skipped(path: str, meta: Mapping[str, Any]) -> bool:
    """True when *path* keeps its dedicated write path (never generic)."""
    if meta.get("lazy_placeholder"):
        return True
    if meta.get("sidecar"):
        return True  # linked calibration document — written by its own save path
    if not path or path.startswith("_") or path.split(".", 1)[0] in _SKIP_TOP:
        return True
    if meta.get("is_metadata") or meta.get("is_metadata_root") or meta.get("has_date"):
        return True
    if path == _INPUT_PATH:
        return True
    if path == _COEFS_PREFIX or path.startswith(_COEFS_PREFIX + "."):
        # Coefficient leaves use the matrix/date machinery; the corrections
        # trigger block is a normal editable subtree.
        return not (path == _CORRECTIONS_PREFIX or path.startswith(_CORRECTIONS_PREFIX + "."))
    return False


def is_leaf(root: Any, base: str, leaf: str, meta: Mapping[str, Any]) -> bool:
    """True when the row holds values itself (not a dict/2-D parent container)."""
    kind, _ = _leaf_kind(root, base)
    if kind == "dict":
        return False  # values live on children
    # bare list node w/o own width — children carry [i]; flat rows (g0xyz, dt_bins) have max_col
    return not (kind == "list" and "[" not in leaf and not meta.get("max_col"))


def row_values(cell_str: Callable[[Any, int], str], iid: Any, width: int) -> list[str]:
    """Read + right-trim empties; [] = empty row (at-default, omitted)."""
    vals = [cell_str(iid, j) for j in range(width)]
    while vals and not vals[-1]:
        vals.pop()
    return vals


def _patch_bool_fields(
    patch: dict,
    meta: Mapping[str, Any],
    fields: tuple[str, ...] | list[str],
    cell_str: Callable[[Any, int], str],
    iid: Any,
    loaded_cfg: Mapping[str, Any] | None,
    default_for: Callable[[str], Any],
) -> None:
    """Write one bool-group row's cells as ``<path>.<field>`` overrides."""
    path = meta.get("path") or ""
    for idx, name in enumerate(fields):
        sub = f"{path}.{name}"
        val = as_bool(cell_str(iid, idx))
        dflt = default_for(sub)
        loaded = _lookup_dotted(loaded_cfg, sub) if loaded_cfg is not None else _MISSING
        if loaded_cfg is not None:
            if loaded is not _MISSING and _values_equal("bool", [val], loaded):
                continue
            if dflt is not NO_DEFAULT and _values_equal("bool", [val], dflt):
                if loaded is not _MISSING and not _loaded_is_default(loaded, "bool", dflt):
                    assign_dotted(patch, sub, RESET)
                continue
            assign_dotted(patch, sub, val)
        elif dflt is NO_DEFAULT or not _values_equal("bool", [val], dflt):
            assign_dotted(patch, sub, val)


def build_patch(
    meta_items: Mapping[Any, Mapping[str, Any]],
    cell_str: Callable[[Any, int], str],
    nv: int,
    config_root: Any = None,
    sections: tuple[str, ...] | None = None,
    loaded_cfg: Mapping[str, Any] | None = None,
    default_for: Callable[[str], Any] = default_for_path,
) -> dict:
    """Generic patch over sheet rows — changed-only when *loaded_cfg* is given.

    Without *loaded_cfg* this keeps the legacy "write all non-default" behavior.
    With it, rows equal to the loaded value are omitted, cleared/reset rows emit
    :data:`~tcm.config_yaml.RESET`, and a changed value that happens to equal the
    schema default is still written when the key was absent before.

    :param meta_items: ``{iid: meta}`` with ``path`` (+``max_col`` for width).
    :param cell_str: ``(iid, col) → trimmed str`` (ghost-aware).
    :param nv: fallback row width.
    :param config_root: Hydra structured-config dataclass for typing.
    :param sections: top-level sections to cover (None = all non-skipped).
    :param loaded_cfg: config as loaded into the sheet (``ConfigSheet._cfg``).
    :param default_for: ``base path → default`` resolver; defaults to the schema
        table, but the sheet supplies one that also resolves *generated* out NC
        paths (``tcm.paths.resolve_out_default``) so a cleared path cell is
        written as an explicit ``None`` disable instead of ``RESET``.
    """
    patch: dict[str, Any] = {}
    for iid, m in meta_items.items():
        path = m.get("path") or ""
        if is_skipped(path, m):
            continue
        if sections is not None and path.split(".", 1)[0] not in sections:
            continue
        if fields := m.get("bool_fields"):
            _patch_bool_fields(patch, m, fields, cell_str, iid, loaded_cfg, default_for)
            continue
        base = _base(path)
        leaf = path.rsplit(".", 1)[-1]
        if not is_leaf(config_root, base, leaf, m):
            continue
        kind, _enum_tp = _leaf_kind(config_root, base)
        if kind in ("dict", "none"):
            continue
        if kind == "list":
            kind = _elem_kind(config_root, base)
        dflt = default_for(base)
        cmp_kind = kind if kind in ("int", "float", "bool") else "text"
        loaded = _lookup_dotted(loaded_cfg, path) if loaded_cfg is not None else _MISSING
        vals = row_values(cell_str, iid, int(m.get("max_col") or nv))
        if not vals:
            # Cleared row. Path fields with a non-empty generated default become
            # an explicit disable (None) — not a delete (RESET) and not "default".
            # With a loaded cfg, write only when a real value is being cleared
            # (absent/None already means unset-or-disabled → nothing to persist).
            if base.endswith("_path") and dflt not in (NO_DEFAULT, None, ""):
                if loaded_cfg is None or (loaded is not _MISSING and loaded is not None):
                    assign_dotted(patch, path, None)
                continue
            # Cleared row: delete a previously non-default value, else nothing.
            if loaded_cfg is not None and not _loaded_is_default(loaded, cmp_kind, dflt):
                assign_dotted(patch, path, RESET)
            continue
        if m.get("check") == "sorted":
            # Date rows: validate format + write canonical ISO-T (see iso_secs) —
            # verbatim cell strings carry the space-separated display form, and a
            # mixed space/T list crashes pd.to_datetime at load.
            if any(v and iso_secs(v) is None for v in vals):
                _lf.warning(
                    "Unparseable date cell(s) {} in {} — row write skipped, stored value kept", vals, path
                )
                continue
            vals_conv = [iso_secs(v) or v for v in vals]
        else:
            vals_conv = (
                list(vals) if kind in ("text", "date", "enum") else [convert_cell(kind, v) for v in vals]
            )
        if any(v is None for v in vals_conv):
            continue
        out = vals_conv if isinstance(dflt, (list, tuple)) or len(vals_conv) > 1 else vals_conv[0]
        if loaded_cfg is not None:
            if loaded is not _MISSING and _values_equal(cmp_kind, vals_conv, loaded):
                continue  # unchanged vs loaded
            if dflt is not NO_DEFAULT and _values_equal(cmp_kind, vals_conv, dflt):
                if loaded is not _MISSING and not _loaded_is_default(loaded, cmp_kind, dflt):
                    assign_dotted(patch, path, RESET)
                else:
                    # Changed from absent/None to an explicit default value.
                    assign_dotted(patch, path, out)
                continue
            assign_dotted(patch, path, out)
            continue
        if dflt is not NO_DEFAULT and _values_equal(cmp_kind, vals_conv, dflt):
            continue  # at default — run YAMLs carry overrides only
        assign_dotted(patch, path, out)
    return patch
