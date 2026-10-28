"""Path resolution — two-layer architecture.

**Anchor discovery** (stateless functions):
  :func:`find_dir_raw`      — low-level: walk path ancestors for ``_raw/``.
  :func:`find_dir_raw_absolute` — CLI bootstrap: find ``_raw/`` or infer fallback.
  :func:`_fallback_anchor`  — the single no-``_raw`` fallback rule, shared by
  ``find_dir_raw_absolute`` (adds the warning) and :class:`PathLayout` outputs.

**Output path layout** (:class:`PathLayout`):
  Declarative, lazily-evaluated resolver for SCHEMA entities (``raw_db``, ``db``,
  ``not_joined_db``, ``text``).  Uses the anchor discovery functions internally — never
  re-implements ancestor scanning.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import cached_property
from pathlib import Path, PurePosixPath
from typing import Any

from omegaconf import DictConfig, OmegaConf

from data_layout import constants as dlc
from data_layout import dates as dld
from utils import log_init

from tcm import _constants

lf = log_init.LoggingStyleAdapter(__name__)


class PathLayout:
    """Declarative, lazily-evaluated path resolver for output paths.

    Uses anchor discovery functions (:func:`find_dir_raw`, :func:`_infer_proc_dir`)
    for anchor detection — never re-implements ancestor scanning.

    Instead of hard-coding logic for individual entities (e.g., ``get_db_path``),
    this class uses a SCHEMA dictionary to define how to construct any path based
    on structural anchors (``proc_dir``, ``raw_dir``).  Paths are resolved
    generically via ``resolve()`` and accessed lazily as attributes.

    Resolution hierarchy for each entity:
      1. **Absolute path** — user-provided absolute path used as-is.
      2. **Relative path** — resolved against ``proc_dir``.
      3. **Auto-generation** — stem + SCHEMA suffix: ``raw_db`` inside the anchor,
         all other outputs (``text_output``, proc DBs) in ``anchor.parent``.

    Anchor resolution (``_resolve_anchors``):
      - ``_raw/`` in path → ``raw_dir = _raw``, ``proc_dir = parent``.
      - ``.proc``/``.proc_noAvg`` suffix → ``proc_dir = parent``, ``raw_dir = parent/_raw``.
      - Fallback → :func:`_fallback_anchor` plays the ``_raw`` role: ``raw_dir = anchor``
        (same rule as :func:`find_dir_raw_absolute`), ``proc_dir = anchor.parent`` —
        so Info metadata, ``text_output`` and proc DBs are siblings of the data dir,
        never inside it.
    """

    # Schema Definition: entity_name -> (base_anchor_attribute, suffix, use_stem)
    # Entity name equal to an `config.out` name with "_path" suffix stripped
    SCHEMA: dict[str, tuple[str, str, bool]] = {
        "raw_db": ("raw_dir", ".raw.nc", True),
        "not_joined_db": ("proc_dir", ".proc_noAvg.nc", True),
        "avg_db": ("proc_dir", ".proc_Avg.nc", True),
        "db": ("proc_dir", ".proc.nc", True),
        "text": ("proc_dir", "", False),  # Directory
    }

    def __init__(self, path_in: Path | str, **user_paths: Any):
        self._path_in = Path(path_in)
        self._user_paths = user_paths
        self._cache: dict[str, Path | None] = {}

        self._resolve_anchors()

    @classmethod
    def from_cfg(cls, cfg_in: DictConfig | Mapping[str, Any], cfg_out: DictConfig | Mapping[str, Any]) -> PathLayout:
        """
        Extracting the source paths of the Hydra structured config available in SCHEMA for deferred processing
        """
        path_in = cfg_in.get("path") if isinstance(cfg_in, Mapping) else cfg_in.path

        # 2. Собираем user_paths только для ключей из SCHEMA
        def _select(out: DictConfig | Mapping[str, Any], key_path: str) -> Any:
            return out.get(key_path) if isinstance(out, Mapping) else OmegaConf.select(out, key_path)

        user_paths = {
            key_path: val_path
            for key in cls.SCHEMA.keys()
            if (val_path := _select(cfg_out, key_path := f"{key}_path")) is not None
        }

        return cls(path_in=path_in, **user_paths)

    def apply_to_cfg(self, cfg_out: DictConfig):
        """
        Разрешает все ленивые пути и записывает их обратно в OmegaConf.
        """
        OmegaConf.set_struct(cfg_out, False)  # Разрешаем модификацию конфига
        for entity_name in self.SCHEMA.keys():
            resolved_path = self.resolve(entity_name)
            if resolved_path is not None:
                setattr(cfg_out, f"{entity_name}_path", resolved_path)
        OmegaConf.set_struct(cfg_out, True)  # Возвращаем строгий режим

    def _resolve_anchors(self):
        """Determines the absolute layout anchors (``proc_dir`` and ``raw_dir``).

        Resolution order:
        1. If *path_in* is relative, anchor it to the first absolute user path.
        2. ``find_dir_raw`` → ``_raw/`` found: ``raw_dir = _raw``, ``proc_dir = parent``.
        3. ``.proc``/``.proc_noAvg`` suffix: ``proc_dir = parent``, ``raw_dir = parent/_raw``.
        4. Fallback: :func:`_fallback_anchor` plays the ``_raw`` role — shared with
        :func:`find_dir_raw_absolute` so CLI bootstrap and output paths never diverge.
        """
        path_in = self._path_in

        # 1. If path_in is relative, find an absolute path among user_paths to anchor it
        if not path_in.is_absolute():
            for val in self._user_paths.values():
                if (p := Path(val)).is_absolute():
                    path_in = p.parent / path_in
                    break

        path_in = path_in.resolve()

        # 2. Detect anchors via shared primitives (case-insensitive _raw matching)
        if (
            (hit := find_dir_raw(path_in)) is None
            and path_in.suffixes
            and any(sfx in path_in.suffixes for sfx in [".proc", ".proc_noAvg"])
        ):
            self.proc_dir = path_in.parent
            self.raw_dir = self.proc_dir / _constants.RAW_DIR_NAME
        else:
            # Anchor (or fallback anchor playing the ``_raw`` role): raw data +
            # ``cfg_proc`` + ``raw_db`` stay INSIDE; ``info_devices``, ``text_output``
            # and proc DBs are SIBLINGS (``anchor.parent``) — one shared DB per
            # deployment dir; devices live as groups inside, not as separate files.
            self.raw_dir = hit if hit is not None else _fallback_anchor(path_in)
            self.proc_dir = self.raw_dir.parent

    @cached_property
    def stem(self) -> str:
        """Auto-detects the project stem from the proc_dir structure."""
        p = self.proc_dir
        name = p.name
        parent_name = p.parent.name

        raw_stem = (
            name
            if name and dld.is_dated_dir_name(name)
            else parent_name
            if parent_name and (dld.is_dated_dir_name(parent_name) or name.startswith("inclinometer"))
            else name
        )

        # Strip everything after first '_' or '@'
        return raw_stem.replace("@", "_", 1).split("_")[0]

    def resolve(self, entity_name: str) -> Path | None:
        """
        Generic lazy resolver for any entity defined in SCHEMA.
        - Absolute user paths are used as-is.
        - Relative user paths are resolved against `proc_dir`.
        - "auto", True, or None triggers auto-generation from Schema.
        """
        if entity_name in self._cache:
            return self._cache[entity_name]

        if entity_name not in self.SCHEMA:
            raise ValueError(f"Unknown path entity: '{entity_name}'")

        user_val = self._user_paths.get(f"{entity_name}_path")
        result = None

        # 1. Explicit absolute path
        if user_val and Path(user_val).is_absolute():
            result = Path(user_val)

        # 2. Explicit relative path
        elif user_val and user_val not in (True, "auto"):
            result = self.proc_dir / str(user_val)

        # 3. Auto-generation
        else:
            base_attr, suffix, use_stem = self.SCHEMA[entity_name]
            base_dir = getattr(self, base_attr)

            if use_stem:
                result = (base_dir / self.stem).with_suffix(suffix)
            else:
                # Fallback for schema items that don't use the auto-stem
                result = base_dir / suffix

        # --- Entity-specific Edge Cases (kept minimal) ---
        if entity_name == "not_joined_db":
            # If the input file itself is noAvg, it becomes the not_joined_db
            if self._path_in.suffixes and ".proc_noAvg" in self._path_in.suffixes:
                result = self._path_in if self._path_in.is_absolute() else self.proc_dir / self._path_in

        self._cache[entity_name] = result
        return result

    # --- Dynamic Attribute Access ---
    def __getattr__(self, name: str) -> Any:
        if name in self.SCHEMA:
            return self.resolve(name)
        raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")

    def select_input_db(self, dt_bins: list[float], dt_min_binning_proc: float) -> Path:
        """Select the correct input DB based on binning parameters.

        Checks ``.nc`` first, then falls back to ``.h5`` for legacy files.
        """
        need_load_counts = True
        p_sfx = self._path_in.suffixes[-2:-1]

        if p_sfx and p_sfx[0].startswith(".proc"):
            need_load_counts = any((not bin) or (bin <= dt_min_binning_proc) for bin in dt_bins)

        paths_to_check = ([] if need_load_counts else [self.not_joined_db]) + [self.raw_db]

        # Also add .h5 fallback variants for each path
        h5_fallbacks = [
            p.with_suffix(p.suffix.replace(".nc", ".h5")) for p in paths_to_check if p and p.suffix == ".nc"
        ]
        all_paths = paths_to_check + h5_fallbacks

        for path in all_paths:
            if path and path.is_file():
                return path

        raise FileNotFoundError(f"Not found stored data: {[p for p in all_paths if p]}")


def find_dir_raw(path_in: Path, raw_dir_name: str | None = None) -> Path | None:
    """Return *path_in* or its nearest ancestor whose name equals the raw marker.

    Delegates to :func:`data_layout.ancestors.find_raw_dir` for the default
    marker; an explicit *raw_dir_name* keeps the historical override.
    """
    if raw_dir_name and raw_dir_name.lower() != _constants.RAW_DIR_NAME.lower():
        marker = raw_dir_name.lower()
        if path_in.name.lower() == marker:
            return path_in
        return next((p for p in path_in.parents if p.name.lower() == marker), None)
    from data_layout import ancestors as dla

    return dla.find_raw_dir(path_in)


def _fallback_anchor(path_in: Path) -> Path:
    """Anchor when no ``_raw`` ancestor exists: deepest dir plays the ``_raw`` role.

    A trigger inside ``cfg_proc/`` anchors to ``cfg_proc``'s parent
    (mirrors the ``_raw`` layout: configs live in anchor's ``cfg_proc/run``).
    The single no-``_raw`` rule — :func:`find_dir_raw_absolute` adds the warning,
    :class:`PathLayout` reuses the result silently so CLI bootstrap and output
    layout can never diverge.

    :param path_in: Resolved absolute input path.
    :return: Fallback anchor dir (valid directory, never ``None``).
    """
    anchor = path_in if path_in.is_dir() else path_in.parent
    cfg_proc = next(
        (p for p in (anchor, *anchor.parents) if p.name.lower() == _constants.CFG_PROC_DIR_NAME.lower()),
        None,
    )
    return cfg_proc.parent if cfg_proc else anchor


def find_dir_raw_absolute(path_in: Path) -> Path:
    """Find the ``_raw`` data directory and auto-infer when not standard.

    The ``_raw`` directory is the anchor for all relative paths:
    ``cfg_proc/run/`` (configs), ``cfg_proc/log/`` (Hydra logs),
    ``diagnostics/``, etc.

    Resolution order:
      1. ``find_dir_raw`` → ``_raw/`` ancestor found → return it.
      2. Not found → warn, delegate to :func:`_fallback_anchor`.

    Always returns a valid directory — never ``None``.

    .. note::
       This is the **CLI bootstrap** anchor (``os.chdir``, ``cfg_proc/`` search).
       :class:`PathLayout` shares the same fallback so CLI bootstrap and output
       paths can never diverge when ``_raw/`` is absent: raw files, ``cfg_proc``
       and ``raw_db`` live INSIDE the anchor; ``info_devices``, ``text_output``
       and proc DBs are SIBLINGS.
    """
    if (dir_raw := find_dir_raw(path_in)) is not None:
        return dir_raw
    lf.warning(
        "Not standard input path {}: raw data should be in {} subdirectory. Using deepest dir as anchor…",
        path_in,
        _constants.RAW_DIR_NAME,
    )
    return _fallback_anchor(path_in)


# ---------------------------------------------------------------------------
# Anchor helpers for multi-_raw scan (Phase B) — anchor discovery lives in
# ``tcm.anchors`` via meta_finder filter; no rglob here.
# ---------------------------------------------------------------------------


def anchor_for_fs_path(fs_path: Path) -> Path:
    """Return anchor ``_raw`` for filesystem parent *fs_path* (resolved)."""
    return find_dir_raw_absolute(Path(fs_path).expanduser().resolve())


def link_root(path_in: Path | str) -> Path:
    """GUI auto-link root: parent of the anchor ``_raw`` when *path_in* points into one, else *path_in*.

    Matching from the anchor parent covers ``_raw`` contents *and* the sibling
    ``cfg_proc`` outputs (configs, logs, diagnostics).
    """
    return raw.parent if (raw := find_dir_raw(Path(path_in))) else Path(path_in)


def fs_parent_for_entry(dir_archive: Path, rel) -> Path:
    """Filesystem parent for ``(dir_archive, rel)`` pair from ``find_raw_files_recursive``.

    ``dir_archive`` is a directory for loose files, archive file for members.
    """
    p = Path(dir_archive)
    return p if p.is_dir() else p.parent


def common_ancestor(paths: list[Path]) -> Path | None:
    """Return common ancestor for *paths* via ``commonpath``, or ``None`` on mismatch."""
    if not paths:
        return None
    try:
        import os

        # Resolve to handle drive letter case and relative components
        resolved = [Path(p).expanduser().resolve().as_posix() for p in paths]
        common = os.path.commonpath(resolved)
        return Path(common) if common else None
    except ValueError:
        return None
