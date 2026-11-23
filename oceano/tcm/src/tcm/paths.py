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

import os
import re
from collections.abc import Mapping, Sequence
from datetime import timedelta
from functools import cached_property
from pathlib import Path
from typing import Any, Final

from data_layout import constants as dlc
from data_layout import dates as dld
from omegaconf import DictConfig, OmegaConf

from tcm import _constants, schema

#: ``(root, relative-pattern)`` contract shared by discovery and processing.
#: The second element is regex/glob text matched against ``rel.as_posix()``;
#: it is never passed through :class:`Path`.
PathPattern = tuple[Path, str]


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
        "raw_db": ("raw_dir", f".{dlc.TCM_DB_SUFFIX_RAW}.nc", True),
        "not_joined_db": ("proc_dir", f".{dlc.TCM_DB_SUFFIX_PROC_NOAVG}.nc", True),
        "avg_db": ("proc_dir", f".{dlc.TCM_DB_SUFFIX_PROC_AVG}.nc", True),
        "db": ("proc_dir", f".{dlc.TCM_DB_SUFFIX_PROC}.nc", True),
        "text": ("proc_dir", "", False),  # Directory
    }

    def __init__(self, path_in: Path | str, **user_paths: Any):
        self._path_in = Path(path_in)
        self._user_paths = user_paths
        self._cache: dict[str, Path | None] = {}

        self._resolve_anchors()

    @classmethod
    def from_cfg(
        cls, cfg_in: DictConfig | Mapping[str, Any], cfg_out: DictConfig | Mapping[str, Any]
    ) -> PathLayout:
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
      2. Not found → delegate to :func:`_fallback_anchor`.

    Always returns a valid directory — never ``None``.

    Pure resolver: the user-facing "not standard" notice belongs to the
    pipeline entry (:func:`tcm.cli.call_in_raw_dir`), so a scan/run logs it
    once instead of every anchor lookup here.

    .. note::
       This is the **CLI bootstrap** anchor (``os.chdir``, ``cfg_proc/`` search).
       :class:`PathLayout` shares the same fallback so CLI bootstrap and output
       paths can never diverge when ``_raw/`` is absent: raw files, ``cfg_proc``
       and ``raw_db`` live INSIDE the anchor; ``info_devices``, ``text_output``
       and proc DBs are SIBLINGS.
    """
    if (dir_raw := find_dir_raw(path_in)) is not None:
        return dir_raw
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
        # Resolve to handle drive letter case and relative components
        resolved = [Path(p).expanduser().resolve().as_posix() for p in paths]
        common = os.path.commonpath(resolved)
        return Path(common) if common else None
    except ValueError:
        return None


def common_root(paths: Sequence[str | Path]) -> Path | None:
    """Common root for raw path strings, preserving their relative/absolute form.

    Unlike :func:`common_ancestor`, this does not resolve paths: GUI multi-file
    selections are emitted with the same form the user picked (relative paths
    stay relative), so the resulting composite remains stable for tests and
    for the path field.
    """
    if not paths:
        return None
    try:
        common = os.path.commonpath([str(Path(p)) for p in paths])
    except (OSError, ValueError):
        return None
    return Path(common) if common else Path(".")


def _split_composite(raw: str) -> PathPattern | None:
    """Return ``(root, "(...)|...")`` for a GUI multi-file composite.

    The boundary is ``/(`` or a Windows ``\\(`` before the alternation.  Only
    an existing-directory prefix is accepted; internal literal ``(`` is escaped
    by ``re.escape`` (``\\(``), so it cannot become the root accidentally.
    """
    for i in range(len(raw) - 1, -1, -1):
        posix = raw.startswith("/(", i)
        windows = raw.startswith("\\(", i) and "|" in raw[i + 1 :]
        if (posix or windows) and (root_s := raw[:i]) and (root := Path(root_s).expanduser()).is_dir():
            return root, raw[i + 1 :]
    return None


def split_path_pattern(raw: str | Path) -> PathPattern:
    """Split user input into ``(root, relative-pattern)``.

    Contract used throughout discovery and processing:

    - ``root`` is a real directory used for filesystem access.
    - the pattern is regex/glob text over ``rel.as_posix()`` and is *never*
      passed to :class:`Path` (so ``re.escape`` backslashes stay intact).

    Rules:

    - existing file → ``(file.parent, re.escape(file.name))``;
    - existing directory → ``(dir, "")`` (empty pattern = directory scan);
    - otherwise the longest existing directory prefix is the root and the
      entire remainder is the pattern (may include ``/`` and ``|``).

    A pattern may therefore point below the root:

    ``root/(dir1/INKL_P05_zeroing\\(tube\\)\\.TXT|dir2/other\\.TXT)``

    :param raw: concrete path, glob/regex, or GUI multi-file composite.
    :return: ``(root, relative pattern)``.
    """
    raw_s = str(raw).strip()
    p = Path(raw_s).expanduser()
    if p.is_file():
        return p.parent, re.escape(p.name)
    if p.is_dir():
        return p, ""

    if composite := _split_composite(raw_s):
        return composite

    # Try separators from right to left.  The first existing directory prefix
    # wins; the remainder keeps its full text, including any earlier cuts.
    # A missing *literal* directory stops the walk (typo → clear error); only
    # components containing pattern syntax may be folded into the pattern.
    s = raw_s.rstrip("/\\")
    for i in range(len(s) - 1, -1, -1):
        if s[i] in "/\\" and (prefix := s[:i]):
            try:
                root = Path(prefix).expanduser()
                if root.is_dir():
                    return root, s[i + 1 :]
                if not any(ch in root.name for ch in "*?[({|\\"):
                    return root, s[i + 1 :]
            except OSError:
                continue

    # No existing prefix: absolute paths keep their (missing) parent so the
    # caller can report a useful FileNotFoundError; relative patterns are
    # rooted at cwd and keep the whole remainder.
    if p.is_absolute():
        return p.parent, p.name
    return Path.cwd(), s


#: ``out`` entities whose defaults are generated (not schema literals) and
#: resolved only when the run actually needs them — mirrors the
#: :func:`tcm.processing._combine_probes` skip guards and per-bin writes:
#: ``avg_db``/``db`` need a positive ``dt_bins`` entry, ``not_joined_db``
#: needs bin 0, every entity needs binary output enabled.
NC_DEFAULT_ENTITIES: Final = ("db", "avg_db", "not_joined_db", "raw_db")


def _bin_seconds(value: Any) -> float | None:
    """Bin width in seconds for an ``out.dt_bins`` entry, or ``None`` when blank."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        if not (s := value.strip()):
            return None
        try:
            return float(s)
        except ValueError:
            return None
    return None


def has_positive_bins(dt_bins: Any) -> bool:
    """True when *dt_bins* holds at least one positive bin (binned output exists)."""
    if not isinstance(dt_bins, (list, tuple)):
        return False
    return any((s := _bin_seconds(v)) is not None and s > 0 for v in dt_bins)


def _has_zero_bin(dt_bins: Any) -> bool:
    """True when *dt_bins* holds bin 0 (per-probe no-avg output exists)."""
    if not isinstance(dt_bins, (list, tuple)):
        return False
    return any((s := _bin_seconds(v)) is not None and s == 0 for v in dt_bins)


def nc_enabled_for_cfg(cfg: Mapping[str, Any] | DictConfig) -> bool:
    """True when binary (NC/HDF5) output is enabled for *cfg* — ``use_h5`` × libs.

    Pure-dict mirror of :class:`tcm.policy.IOPolicy` resolution (no ContextVar):
    ``program.use_h5=off`` or missing HDF5 libs → ``False``.
    """
    prog = cfg.get("program") if isinstance(cfg, Mapping) else OmegaConf.select(cfg, "program")
    if isinstance(prog, Mapping):
        raw = prog.get("use_h5")
    elif prog is None:
        raw = None
    else:
        raw = OmegaConf.select(prog, "use_h5")
    try:
        request = schema.UseH5(raw if raw is not None else schema.UseH5.AUTO)
    except ValueError:
        return False
    return bool(_constants.H5_AVAILABLE) and request is not schema.UseH5.OFF


def resolve_out_default(cfg: Mapping[str, Any] | DictConfig, entity: str) -> str | None:
    """Generated default for one ``out.<entity>_path`` — explicit value wins.

    Returns the configured value as-is when the YAML sets one (including an
    explicit ``None`` disable, which the caller must detect beforehand), else
    ``None`` when the run cannot need the file (binary output disabled, or the
    bins that would produce it are absent), else the :class:`PathLayout`
    resolution, or ``None`` when it fails (e.g. no ``input.path`` yet).
    """
    out = cfg.get("out") if isinstance(cfg, Mapping) else OmegaConf.select(cfg, "out")
    if not isinstance(out, Mapping):
        out = {}
    key = f"{entity}_path"
    cur = out.get(key) if isinstance(out, Mapping) else OmegaConf.select(out, key)
    if cur is not None:
        return str(cur)
    if not nc_enabled_for_cfg(cfg):
        return None
    bins = out.get("dt_bins") if isinstance(out, Mapping) else OmegaConf.select(out, "dt_bins")
    need = (
        _has_zero_bin(bins)
        if entity == "not_joined_db"
        else has_positive_bins(bins)
        if entity in ("avg_db", "db")
        else True
    )
    if not need:
        return None
    try:
        cfg_in = cfg.get("input") if isinstance(cfg, Mapping) else OmegaConf.select(cfg, "input")
        if not isinstance(cfg_in, Mapping):
            cfg_in = OmegaConf.to_container(cfg_in, resolve=True) if cfg_in is not None else {}
        layout = PathLayout.from_cfg(cfg_in, dict(out))
        resolved = layout.resolve(entity)
        return str(resolved) if resolved else None
    except Exception:
        return None
