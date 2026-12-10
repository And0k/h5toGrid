"""
YAML config management for probe-specific processing parameters.
Saves, loads, and validates per-file YAML configs in ``cfg_proc/run/``.
"""

import contextlib
import copy
import dataclasses
import functools
import io
import os
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, MutableMapping, Sequence
from datetime import datetime
from pathlib import Path, PurePath
from typing import Any

from csv_io import clean as csv_clean
from csv_io import time_corr
from data_layout import archive_paths as layout_ap
from meta_finder import discovery as meta_discovery
from meta_finder.instruments import tcm as tcm_instrument
from omegaconf import OmegaConf
from utils import log_init
from utils import paths as upaths

from tcm import (
    _constants,
    csv_load,
    format,
    incl_calc,
    metadata,
    paths,
    policy,
    schema,
    to_omegaconf,
)

lf = log_init.LoggingStyleAdapter(__name__)

# Compatibility alias for callers (tests, GUI) importing the resolver here.
get_coefs_from_cfg = incl_calc.coefs.get_coefs_from_cfg

_RETRY_DELAY_S = 0.1

# Per-scan probe cache: one file sample feeds scan columns and pre-Run chunk
# planning.  Cleared at the start of each Scan so a failed scan cannot leave
# stale values behind.
_SCAN_PROBES: dict[Path, Any] = {}


def clear_scan_probes() -> None:
    """Drop the per-scan probe cache before a new scan."""
    _SCAN_PROBES.clear()


def scan_probes() -> dict[Path, Any]:
    """Return the current per-scan ``{input.path: TextFileProbe}`` cache."""
    return dict(_SCAN_PROBES)


def probe_for_path(path) -> Any | None:
    """Look up a probe by an exact input path (raw or corrected spelling)."""
    return _SCAN_PROBES.get(Path(path)) if path else None


def _retry_permission(action: Callable[[], None], *, attempts: int = 3) -> bool:
    """Run *action*, retrying brief Windows sharing violations.

    Rename/replace operations can transiently fail with ``PermissionError``
    while antivirus or a lingering reader holds the target.  A short bounded
    retry keeps normal writes robust without hiding a permanent lock.

    :returns: True when *action* completed, False after the final attempt.
    """
    for attempt in range(attempts):
        try:
            action()
            return True
        except PermissionError:
            if attempt == attempts - 1:
                return False
            time.sleep(_RETRY_DELAY_S)
    return False


def extracted_time_ranges(t_st: str | None, t_en: str | None, pcid: str, src: str) -> list[str] | None:
    """Normalize extractor ``(t_st, t_en)`` to YAML ``time_ranges``.

    The extractor self-repairs inverted edges to min/max over parsed rows, so an
    inverted pair here only means repair was impossible (unreadable file) — keep
    it with an error; ``main_init`` strips it at Run so the probe degrades to a
    full load instead of filtering 100% out.
    Pure validator is :func:`csv_io.time_corr.drop_inverted_pairs`.
    """
    if not t_st or not t_en:
        return None
    # " "→"T" keeps YAML byte-identical to the old edge path (cosmetic only)
    norm = [t.replace(" ", "T") if " " in t else t for t in (t_st, t_en)]
    if time_corr.drop_inverted_pairs(norm)[1]:
        lf.error(
            "Inverted extracted time_ranges [{}, {}] for {} from {} — keeping pair "
            "(main_init strips it at Run: full load, no silent empty)",
            *norm,
            pcid,
            src,
        )
    return norm


def date_prefix(edges: Sequence[Any]) -> str:
    """``yymmdd_hhmm`` prefix from the first edge of a time window ("" if absent)."""
    if isinstance(edges, str):
        edges = [edges]
    if not edges or not (edge := edges[0]):
        return ""
    dt = edge if isinstance(edge, datetime) else datetime.fromisoformat(str(edge).replace(" ", "T"))
    return dt.strftime("%y%m%d_%H%M")


def dated_run_yaml_stem(stem: str, time_ranges: Sequence[Any]) -> str:
    """Return *stem* (suffix excluded) with its ``date@`` prefix replaced.

    The prefix comes from ``time_ranges[0]``; an empty window drops the date but
    keeps the ``@`` delimiter (``@pcid``).  The pcid/comment text after ``@`` is
    preserved, so a renamed config keeps its identity.
    """
    rest = stem.split("@", 1)[-1]
    prefix = date_prefix(time_ranges)
    return f"{prefix}@{rest}" if prefix else f"@{rest}"


def has_run_yamls(dir_run: Path) -> bool:
    """Return True when ``cfg_proc/run/`` contains at least one YAML."""
    return dir_run.is_dir() and any(dir_run.glob("*.yaml"))


def _set_binary_time_ranges(cfg1: MutableMapping[str, Any], path: Path, table: str, pcid: str) -> None:
    """Set ``input.time_ranges`` from the shared binary edge reader when available."""
    try:
        from meta_finder.binary_processor import extract_time_range_from_binary_table as _edges

        if edges := _edges(path, table):
            start, end, _, _ = edges
            if ranges := extracted_time_ranges(start, end, pcid, Path(path).name):
                cfg1["input"]["time_ranges"] = ranges
    except Exception:
        lf.debug("Binary time-edge read failed for %s:%s", path, table, exc_info=True)


try:
    from ruamel.yaml import YAML
except ImportError as e:
    print(f"{e}: ruamel lib is required for yaml saving in consistent format")


_YAML_HEADER = "# @package _global_\n"


class _ResetSentinel:
    """Marker meaning "remove this key" in a deep-merge patch."""

    def __repr__(self) -> str:
        return "RESET"


RESET = _ResetSentinel()


def _sorted_mapping(value: Any) -> Any:
    """Recursively sort mapping keys (generated configs get stable field order)."""
    if isinstance(value, Mapping):
        return {key: _sorted_mapping(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_sorted_mapping(item) for item in value]
    return value


def _compat_with_reset(value: Any) -> Any:
    """Convert *value* to OmegaConf-compatible primitives, preserving :data:`RESET`."""
    if value is RESET:
        return RESET
    if isinstance(value, Mapping):
        return {k: _compat_with_reset(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_compat_with_reset(v) for v in value]
    return to_omegaconf.to_omegaconf_compatible_types(value)


def _represent_path(dumper, data: PurePath):
    """Represent ``pathlib`` objects as plain strings."""
    return dumper.represent_scalar("tag:yaml.org,2002:str", str(data))


def _ry(write: bool = True) -> YAML:
    """Pre-configured round-trip YAML instance for run configs.

    Round-trip mode (``typ="rt"``) preserves comments, quoting, key order and
    untouched scalar text across read-modify-write cycles — the core of the
    "editing one field must not rewrite the others" guarantee.  Newly computed
    floats are emitted with the full float64 round-trip representation; no
    significant-digit rounding is applied.

    :param write: If True, configure block style, unicode and path emission for
        human-readable output.  Read-only callers may pass ``write=False``.
    """
    ry = YAML(typ="rt", pure=True)
    if write:
        ry.default_flow_style = False
        ry.allow_unicode = True
        ry.preserve_quotes = True
        ry.width = 4096
        ry.representer.add_multi_representer(PurePath, _represent_path)
    return ry


def _dump_run_yaml(data: Any) -> str:
    """Serialize *data* with exactly one leading ``# @package _global_`` line.

    Comments already attached to a round-trip-loaded document are preserved;
    any pre-existing header line is collapsed so the result never carries
    duplicates and always merges into the top-level ``Config``.
    """
    ry = _ry(write=True)
    with io.StringIO() as stream:
        ry.dump(data, stream)
        body = "".join(
            line
            for line in stream.getvalue().splitlines(keepends=True)
            if line.strip() != _YAML_HEADER.strip()
        )
    return _YAML_HEADER + body.lstrip("\n")


def _write_run_yaml(
    path: Path, data: Any, *, backup: bool | str = True, newly_generated: bool = False
) -> bool:
    """Write *data* to *path* only when the serialized text actually changes.

    Serialization happens first so comment/format-only differences also count as
    changes; an identical result is a no-op (DEBUG) with no write and no backup.
    Otherwise the pre-write text is backed up (see :func:`_backup_before_write`)
    and the new text is written atomically through a same-directory temp file.

    :param backup: ``True`` → ``- backup`` suffix; ``False`` → no backup; a
        string overrides the suffix word (``"original"`` for generated configs).
    :param newly_generated: Newly generated configs back up as ``- original``
        unless *backup* explicitly names another suffix.
    :returns: True when the file was written, False for a no-op.
    """
    path = Path(path)
    text = _dump_run_yaml(data)
    current = path.read_text(encoding="utf-8") if path.is_file() else None
    if current == text:
        lf.debug("No change in {} — write skipped", path.name)
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
    backup_path: Path | None = None
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fp:
            fp.write(text)
            fp.flush()
            os.fsync(fp.fileno())
        # Back up the pre-write file only after the replacement text is safely
        # on disk: the backup is created by renaming the original file, so its
        # modification/creation dates survive (a write_text copy would reset them).
        if backup and current is not None:
            backup_path = _backup_before_write(
                path,
                current,
                newly_generated=newly_generated,
                backup_name=backup if isinstance(backup, str) else None,
            )
        # Windows: os.replace can fail with PermissionError when the target
        # is briefly locked (antivirus, lingering handle). Retry, then fall
        # back to a direct in-place overwrite.
        if not _retry_permission(functools.partial(os.replace, tmp_name, path)):
            path.write_text(text, encoding="utf-8", newline="")
            Path(tmp_name).unlink(missing_ok=True)
    except Exception:
        # Restore the original file when the backup step renamed it away and
        # the write did not complete.
        if backup_path is not None and backup_path.exists() and not path.exists():
            if not _retry_permission(functools.partial(backup_path.rename, path)):
                lf.warning("Could not restore {} from backup {}", path.name, backup_path.name)
        Path(tmp_name).unlink(missing_ok=True)
        raise
    lf.debug("Wrote {}", path.name)
    return True


def _backup_before_write(
    path: Path, current_text: str, *, newly_generated: bool = False, backup_name: str | None = None
) -> Path:
    """Back up the current text of *path* unless the latest backup already has it.

    *backup_name* (or ``"original"`` when *newly_generated*) selects the
    backup stem word: ``backup`` for pre-existing configs, ``original`` for
    newly generated ones.  Backup names keep the load-bearing whitespace so
    discovery ignores them.  The timestamp is minute-precision
    (``yymmdd_HHMM``); the latest existing backup is reused when it equals
    the pre-write text.  A new backup is made by renaming *path* so the
    original timestamps survive; a locked file falls back to a content copy
    with its modification time restored.
    """
    label = backup_name or ("original" if newly_generated else "backup")
    backups = sorted(path.parent.glob(f"{path.stem} - {label}*.yaml"))
    if backups:
        latest = backups[-1]
        try:
            if latest.read_text(encoding="utf-8") == current_text:
                lf.debug("Reusing backup {} (matches pre-write state)", latest.name)
                return latest
        except OSError:
            pass
    ts = datetime.now().strftime("%y%m%d_%H%M")
    backup = path.with_stem(f"{path.stem} - {label}{ts}")
    for _n in range(1, 100):
        if not backup.exists():
            break
        backup = path.with_stem(f"{path.stem} - {label}{ts}_{_n}")
    # Prefer a pure rename so the backup keeps the original file's
    # modification/creation timestamps.  Windows may briefly lock the file
    # (antivirus, lingering handle); retry, then fall back to a content copy
    # with restored mtime so backup creation never fails.
    original_stat = path.stat()
    if not _retry_permission(functools.partial(path.rename, backup), attempts=5):
        lf.debug("Backup rename failed for {} — copying content instead", path.name)
        backup.write_text(current_text, encoding="utf-8", newline="")
        with contextlib.suppress(OSError):
            os.utime(backup, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    lf.info("Backup created: {}", backup.name)
    return backup


def load_run_cfg(
    yaml_path: Path,
    base_cfg: Mapping[str, Any] | None = None,
    resolve_coefs: bool = True,
) -> dict[str, Any]:
    """Read a run YAML into a plain config, optionally over *base_cfg*.

    The whole on-disk document is the source of truth: keys absent on disk
    disappear instead of surviving from *base_cfg* (faithful post-Run reload).
    ``input.coefs`` is resolved through the same fallback chain used at run
    time, so the GUI/CLI sees effective coefficients rather than raw overrides.

    :param yaml_path: run YAML to read.
    :param base_cfg: optional base config; disk values win where present.
    :param resolve_coefs: resolve ``input.coefs`` with :func:`get_coefs_from_cfg`.
    :raises ValueError: when the document has no usable ``input.path``.
    """
    path = Path(yaml_path)
    with path.open(encoding="utf-8") as fp:
        disk = _ry(write=False).load(fp) or {}
    if not isinstance(disk, Mapping):
        raise ValueError(f"{path.name}: top-level YAML must be a mapping")
    disk = {k: v for k, v in disk.items()}
    merged: dict[str, Any] = copy.deepcopy(dict(base_cfg)) if base_cfg else {}
    _deep_merge(merged, disk)
    cfg_in = merged.get("input")
    if not isinstance(cfg_in, Mapping) or not cfg_in.get("path"):
        raise ValueError(f"{path.name}: input.path is missing or empty")
    cfg_in = dict(cfg_in)
    if resolve_coefs:
        try:
            pcid = format.to_pcid_from_name(format.stem_to_pcid(path.stem))
        except Exception:
            pcid = format.pcid_key(path.stem)[0]
        cfg_in["coefs"] = incl_calc.coefs.get_coefs_from_cfg(cfg_in, pcid)

    # ruamel round-trip resolves unquoted timestamps to datetime; keep the GUI
    # and CLI contract (ISO strings) for windows and calibration dates.
    def _iso(value: Any) -> Any:
        return value.isoformat() if isinstance(value, datetime) else value

    if tr_in := cfg_in.get("time_ranges"):
        cfg_in["time_ranges"] = [_iso(value) for value in tr_in]
    if isinstance(coefs := cfg_in.get("coefs"), Mapping):
        coefs = dict(coefs)
        if isinstance(coefs.get("date"), datetime):
            coefs["date"] = coefs["date"].isoformat()
        if isinstance(coefs.get("dates"), Mapping):
            coefs["dates"] = {key: _iso(value) for key, value in coefs["dates"].items()}
        cfg_in["coefs"] = coefs
    merged["input"] = cfg_in
    for issue in validate_run_cfg(merged, path):
        lf.warning("{}: {}", path.name, issue)
    return merged


def validate_run_cfg(data: Mapping[str, Any], path: Path) -> list[str]:
    """Lightweight run-YAML validation issues (WARNING-level, never raises).

    Checks the top-level mapping shape, ``input.path``, ``input.time_ranges``
    pair sanity, and unknown top-level schema keys.  Hand-edited manual fields
    are preserved by writes; this is a diagnostic, not a schema rejection.
    """
    issues: list[str] = []
    if not isinstance(data, Mapping):
        return [f"{path.name}: top-level YAML must be a mapping"]
    cfg_in = data.get("input")
    if not isinstance(cfg_in, Mapping):
        issues.append("input must be a mapping")
    elif not cfg_in.get("path"):
        issues.append("input.path is missing or empty")
    if isinstance(cfg_in, Mapping) and (tr := cfg_in.get("time_ranges")) is not None:
        if not isinstance(tr, (list, tuple)):
            issues.append("input.time_ranges must be a list")
        else:
            try:
                _valid, dropped = time_corr.drop_inverted_pairs(list(tr))
                if dropped:
                    issues.append(f"inverted input.time_ranges pairs {dropped}")
            except Exception:
                issues.append("input.time_ranges is not a parseable list of date pairs")
    allowed_top = {fld.name for fld in dataclasses.fields(schema.Config)} | {
        "defaults",
        "hydra",
        "proc",
        "metadata",
    }
    unknown = sorted(str(key) for key in data if str(key) not in allowed_top and not str(key).startswith("_"))
    if unknown:
        issues.append(f"unknown top-level keys (preserved): {unknown}")
    return issues


def input_path_exists(p_str: str) -> bool:
    """Whether a stored ``input.path`` resolves to an existing source file.

    Archive composites are valid when the archive file itself exists.  Correction
    happens on read, so a config may point at ``@`` while only the raw exists (or at
    the raw while ``@`` already exists): resolve the pair first.
    """
    path = Path(p_str)
    try:
        from data_layout.archive_paths import is_archive_composite, split_archive_path

        if is_archive_composite(path):
            sp = split_archive_path(path)
            return bool(sp is not None and sp[0].is_file())
    except Exception:
        pass
    try:
        source, _, _ = csv_load.resolve_csv_source(path)
        return source.is_file()
    except Exception:
        try:
            return path.expanduser().is_file()
        except Exception:
            return False


def calib_is_active(cfg: Any) -> bool:
    """True when ``input.calib`` carries any one-shot calibration trigger."""
    inp = cfg.get("input") if hasattr(cfg, "get") else None
    calib = (inp or {}).get("calib") if hasattr(inp, "get") else None
    if not calib:
        return False
    if any(calib.get(key) for key in ("g0xyz", "time_ranges_zeroing", "time_ranges_azimuth", "coordinates")):
        return True
    try:
        return float(calib.get("azimuth_add") or 0) != 0.0
    except TypeError, ValueError:
        return bool(calib.get("azimuth_add"))


def find_normal_cfgs(
    dir_cfgs: Path,
    src_path: Path,
    ident_stem: str,
    exclude: Path | None = None,
) -> list[Path]:
    """Non-calibration YAMLs of *ident_stem*'s identity pointing at *src_path*.

    :param exclude: the calibration YAML itself when it still has a normal name.
    """
    identity = format.pcid_key(ident_stem)
    target = Path(str(src_path)).as_posix()
    ry = _ry(write=False)
    found: list[Path] = []
    for yaml_file in dir_cfgs.glob("*.yaml"):
        if exclude is not None and yaml_file == exclude:
            continue
        if is_ignored_config_stem(yaml_file.stem) or format.is_explicit_only_stem(yaml_file.stem):
            continue
        if format.pcid_key(yaml_file.stem) != identity:
            continue
        try:
            with yaml_file.open(encoding="utf-8") as fp:
                stored = ((ry.load(fp) or {}).get("input", {}) or {}).get("path")
        except Exception:
            continue
        if stored and Path(str(stored)).as_posix() == target:
            found.append(yaml_file)
    return sorted(found)


def retire_calib_file(calib_path: Path) -> Path:
    """Rename a calibration config to ``…-calib`` without overwriting.

    The ``-calib`` comment keeps the identity (``pcid_key`` ignores the prefix
    before ``@``) while making the file explicit-only for discovery.  A name
    collision gets an ordinal prefix before ``@`` so the comment stays ``calib``.
    """
    calib_path = Path(calib_path)
    if format.is_calibration_stem(calib_path.stem):
        return calib_path

    def _target(n: int | None = None) -> Path:
        if n is None:
            return calib_path.with_stem(f"{calib_path.stem}-calib")
        prefix, sep, rest = calib_path.stem.rpartition("@")
        stem = f"{prefix}_{n}@{rest}-calib" if sep else f"{n}@{calib_path.stem}-calib"
        return calib_path.with_stem(stem)

    target = _target()
    for n in range(1, 1000):
        if not target.exists():
            break
        target = _target(n)
    if target.exists():
        raise FileExistsError(f"No free calibration name for {calib_path.name}")
    calib_path.rename(target)
    lf.info("Retired calibration config {} -> {}", calib_path.name, target.name)
    return target


def is_explicit_only_stem(stem: str) -> bool:
    """Whether *stem* is an explicit-only config (``-calib`` / ``-backup…`` / ``-original…``).

    Thin wrapper over :func:`tcm.format.is_explicit_only_stem`; lives here so
    callers can use a single ``config_yaml`` predicate alongside
    :func:`is_ignored_config_stem`.
    """
    return format.is_explicit_only_stem(stem)


def is_ignored_config_stem(stem: str) -> bool:
    """True for non-config names / trigger artifacts that must never be run configs.

    Discovery-level ignore (see ``io_formats.md#config-file-matching``).  Valid
    generated configs always use ``{yymmdd_hhmm}@{probe}[-{comment}]``; therefore a
    stem is ignored when it lacks ``@`` or is fully wrapped in parentheses — the
    shape of a GUI Run trigger ``(stem1|stem2)``.  Whitespace is **not** a
    criterion: accidental spaces do not hide a file.  Parentheses *inside* a
    probe comment (``i_p05-zeroing(tube)``) stay legitimate.
    """
    return "@" not in stem or (stem.startswith("(") and stem.endswith(")"))


def get_existed_cfgs(
    dir_cfgs: Path,
    glob: str = "*.yaml",
    include_temporary: bool = False,
) -> dict[str, list[str]]:
    """Resolve config mapping ``{pcid: [stem, …]}`` from *dir_cfgs*.

    Each YAML file's stem is used directly (no timestamp extraction).
    Across different source files for the same probe (pcid), **all** are
    kept — multirun processes each independently.
    Stems matching :func:`is_ignored_config_stem` (missing ``@``, whole-stem
    parenthesized GUI triggers) or :func:`is_explicit_only_stem` (``-calib`` /
    ``-backup…`` / ``-original…``, unless *include_temporary*) are excluded —
    user copies / trigger artifacts only: not counted as existing, never
    processed, never deleted (io_formats.md#config-file-matching); a lone copy
    does not suppress regeneration.

    :param dir_cfgs: directory containing YAML config files (``cfg_proc/run/``).
    :param glob: glob pattern for YAML files.
    :param include_temporary: include explicit-only configs (explicit selection only).
    :returns: ``{pcid: [stem_sorted, …]}``.
    """
    # Lazy import keeps the tcm ↔ meta_finder boundary optional at import time.
    from meta_finder.parse_data_file_name import extract_device_ids_from_prefixed_name

    result: dict[str, list[str]] = {}
    for f in dir_cfgs.glob(glob):
        stem = f.stem
        if is_ignored_config_stem(stem):
            continue  # non-config name / trigger artifact
        # `@{probe}` must name a real probe/group per meta_finder's grammar.
        if not extract_device_ids_from_prefixed_name(stem):
            continue
        if not include_temporary and is_explicit_only_stem(stem):
            continue  # -calib / -backup… / -original… are explicit-only
        # Derive TCM pcid from stem; skip when no non-empty probe number
        # (group-only stems have no single probe identity).
        parts = format.parse_name(format.stem_to_pcid(stem))
        if not parts or not parts.get("number"):
            lf.debug("Skipping group-only/non-probe config stem {!r}", stem)
            continue
        pcid = format.pcid_from_parts(model=parts.get("model") or parts.get("type"), number=parts["number"])
        result.setdefault(pcid, []).append(stem)
    # Sort stems within each pcid for deterministic order
    for stems in result.values():
        stems.sort()
    return result


def _iso_seconds(value: Any) -> str | None:
    """Normalize a device-metadata timestamp to canonical ISO-T whole seconds."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value))
    except TypeError, ValueError:
        return None
    return dt.replace(tzinfo=None).isoformat(timespec="seconds")


def _load_devmeta_time_ranges(dev_dir: Path, pcids: Iterable[str]) -> dict[str, list[str | None]] | None:
    """Load ``info_devices`` ranges keyed by underscore-free pcid.

    ``None`` means the metadata file is absent/unreadable; an empty mapping means
    it was read but has no ranges for *pcids*.  Values are canonicalized through
    :func:`_iso_seconds` so every caller writes the same storage spelling.
    """
    try:
        devmeta_path = metadata.get_path_in_parents(dev_dir, "info_devices.yaml", "info_devices.json")
        meta_arrays = metadata.load_file_meta(devmeta_path)
        device_info = metadata.extract_devices_info(meta_arrays, [pcid.replace("_", "") for pcid in pcids])
    except FileNotFoundError:
        lf.debug("No info_devices.yaml/.json in {} — skipping time_ranges metadata", dev_dir)
        return None
    except Exception:
        lf.warning(
            'Failed to load or parse "info_devices" metadata from {} — skipping time_ranges sync',
            dev_dir,
            exc_info=True,
        )
        return None
    ranges: dict[str, list[str | None]] = {}
    for key, info in device_info.items():
        if raw := info.get("r"):
            edges = raw if isinstance(raw, (list, tuple)) else [raw]
            ranges[key] = [_iso_seconds(t) for t in edges]
    return ranges


def _sanitize_devmeta_time_ranges(ranges: list[str | None], pcid: str) -> list[str | None]:
    """Apply the shared inverted-pair policy to metadata time ranges."""
    valid, dropped = time_corr.drop_inverted_pairs(ranges)
    if not dropped:
        return list(ranges)
    if len(ranges) == 2:
        # Single inverted pair matches nothing downstream and its file bounds are
        # unknown here — keep it with a loud warning; main_init strips it at Run.
        lf.warning(
            "Inverted time_ranges [{}, {}] for {} in info_devices metadata — "
            "keeping pair (main_init strips it at Run: full load)",
            *ranges,
            pcid,
        )
        return list(ranges)
    lf.warning(
        "Inverted time_ranges pairs {} for {} in info_devices metadata — dropping them",
        dropped,
        pcid,
    )
    return valid


def sync_yamls_devmeta_and_hydra(dev_dir, dir_cfgs, cfgs: dict[str, list[str]]):
    """Load date ranges from ``info_devices.yaml/.json`` and update ``time_ranges``.

    For each probe (pcid), iterates all its config stems.  When multiple configs exist,
    synchronises start time from the first config's ``time_ranges[0]`` and end time from
    the last config's ``time_ranges[-1]`` to the metadata file — using the minimum start
    and maximum end across sources.

    Bidirectional fill: if device metadata provides ``time_range`` [6,7] and the run
    YAML's ``input.time_ranges`` is missing or has <2 elements, absent ends are
    filled from metadata (existing elements are never overwritten).

    :param dev_dir: directory to search for ``info_devices`` metadata file.
    :param dir_cfgs: directory containing YAML config files.
    :param cfgs: ``{pcid: [cfg_stems, …]}`` from :func:`get_existed_cfgs`.
    :returns: ``SyncResult`` ``{stem: {status, meta_tr, existing_tr?}}`` or ``None``
        when no metadata file / no records. ``status`` in ``written, kept, broader``.
    """
    lf.debug('Loading date range from "info_devices" metadata file')
    # ``cfgs`` keys are already canonical pcids (get_existed_cfgs normalizes via
    # probe_from_name and falls back to the raw stem). Reuse them instead of
    # re-parsing stems: parse_name() returns None for non-probe YAMLs and
    # _load_devmeta_time_ranges already strips underscores.
    devmeta_ranges = _load_devmeta_time_ranges(dev_dir, cfgs)
    if devmeta_ranges is None:
        return None
    if not devmeta_ranges:
        lf.debug("No time records in metadata file")
        return None

    ry = _ry(write=False)
    sync_result: dict[str, dict] = {}
    try:
        for pcid, stems in cfgs.items():
            pcid_key = pcid.replace("_", "")
            if not (ranges := devmeta_ranges.get(pcid_key)):
                lf.debug("  {}: no time ranges in metadata", pcid)
                continue
            if not any(time_ranges_devmeta := _sanitize_devmeta_time_ranges(ranges, pcid)):
                lf.warning("  {}: no usable info_devices time_ranges after validation — skipped", pcid)
                continue
            updated_stems: list[str] = []
            kept_stems: list[str] = []
            broader_stems: dict[str, list[str]] = {}
            for stem in stems:
                if format.is_explicit_only_stem(stem):
                    continue  # explicit-only configs (calib/backup/original) are not synced
                cfg_path = (dir_cfgs / stem).with_suffix(".yaml")
                try:
                    cfg_cur = ry.load(cfg_path)
                    tr_existing = (cfg_cur or {}).get("input", {}).get("time_ranges")
                    # Bidirectional: device time_range → input.time_ranges for absent ends
                    if (
                        time_ranges_devmeta[0]
                        and time_ranges_devmeta[-1]
                        and (
                            not tr_existing
                            or len(tr_existing) < 2
                            or not tr_existing[0]
                            or not tr_existing[-1]
                        )
                    ):
                        filled = list(tr_existing or [])
                        if not filled or not filled[0]:
                            filled = [time_ranges_devmeta[0]] + (filled[1:] if len(filled) > 1 else [])
                            if len(filled) == 1:
                                filled.append(time_ranges_devmeta[-1])
                        if len(filled) < 2 or not filled[-1]:
                            if len(filled) >= 2:
                                filled[-1] = time_ranges_devmeta[-1]
                            else:
                                filled.append(time_ranges_devmeta[-1])
                        if filled != (tr_existing or []):
                            cfg_cur.setdefault("input", {})["time_ranges"] = filled
                            _write_run_yaml(cfg_path, cfg_cur)
                            updated_stems.append(stem)
                            sync_result[stem] = {"status": "written", "meta_tr": time_ranges_devmeta}
                            continue
                    if tr_existing:
                        kept_stems.append(stem)
                        broader = (time_ranges_devmeta[0] and tr_existing[0] < time_ranges_devmeta[0]) or (
                            time_ranges_devmeta[-1] and tr_existing[-1] > time_ranges_devmeta[-1]
                        )
                        sync_result[stem] = {
                            "status": "broader" if broader else "kept",
                            "meta_tr": time_ranges_devmeta,
                            "existing_tr": list(tr_existing),
                        }
                        if broader:
                            broader_stems[stem] = tr_existing
                        continue
                    cfg_cur.setdefault("input", {})["time_ranges"] = time_ranges_devmeta
                    _write_run_yaml(cfg_path, cfg_cur)
                    updated_stems.append(stem)
                    sync_result[stem] = {"status": "written", "meta_tr": time_ranges_devmeta}
                except Exception:
                    # Per-stem isolation: one malformed YAML must not abort the sync.
                    lf.warning("  Skipping {} (load/write error)", stem, exc_info=True)
                    continue
            lf.debug(
                "  {}: [{}, {}] in info_devices metadata file",
                pcid,
                time_ranges_devmeta[0],
                time_ranges_devmeta[-1],
            )
            if updated_stems:
                lf.info("    written to {}", ", ".join(f"{s}.yaml" for s in updated_stems))
            if kept_stems:
                if broader_stems:
                    lf.warning(
                        "  found: {} - broader than in metadata file",
                        ", ".join(f"[{tr[0]}, {tr[-1]}] in {s}.yaml" for s, tr in broader_stems.items()),
                    )
                else:
                    lf.debug("    already configured: {}", ", ".join(f"{s}.yaml" for s in kept_stems))
    except Exception:
        lf.exception('Date range job from "info_devices" metadata file failed')
    return sync_result if sync_result else None


def _discover_tables(path: Path, table_pattern: str) -> list[str]:
    """List groups/tables in HDF5 or NC file matching *table_pattern*.

    Patterns use glob semantics (same as text-file search in
    :func:`csv_load.search_csv_files`): ``*`` matches any characters,
    ``?`` matches one character, literal dots are escaped.
    Example: ``incl*`` matches both ``incl.05`` and ``incl_p05``.

    Returns: bare group names (no leading ``/``).
    Raises :exc:`ImportError` when the needed backend is not installed.
    """
    import re

    from tcm.csv_load import _glob_to_regex

    re_pattern = re.compile(_glob_to_regex(table_pattern))
    suffix = path.suffix.lower()
    if suffix in _constants.EXT_BINARY:
        try:
            from meta_finder.binary_processor import list_root_groups as _lrg
        except ImportError:
            _lrg = None
        if _lrg is not None:
            groups = _lrg(path)
        elif suffix in _constants.EXT_HDF5:
            if not _constants.TABLES_AVAILABLE:
                raise ImportError(
                    "pytables (tables) required to read HDF5 files — install or use NC/CSV input"
                )
            import pandas as pd

            with pd.HDFStore(str(path), mode="r") as s:
                groups = [k.lstrip("/") for k in s.keys()]
        else:
            groups = []
        return [k for k in groups if re_pattern.fullmatch(k)]
    return []


def corrected_source_path(path: str | PurePath | None, pcid: str | None = None) -> Path | None:
    """Return *path* or the canonical corrected ``@`` name **without creating it**.

    Correction now happens on the first read: a config may reference ``@`` before the
    file exists, and :func:`tcm.csv_load.resolve_csv_source` maps it back to the raw
    sibling.  Binary / archive / already-corrected inputs are returned unchanged;
    a path with neither a raw nor an ``@`` counterpart is returned as given.
    """
    del pcid  # kept for callers; the name no longer depends on the model letter
    if path is None:
        return None
    p = Path(str(path))
    if (
        p.stem.startswith("@")
        or layout_ap.is_archive_composite(p)
        or p.suffix.lower() in _constants.EXT_BINARY
    ):
        return p
    _, corrected_name = tcm_instrument.mod_name(p.name, parse=True, add_prefix="@")
    corrected = csv_clean.lower_ext(p.with_name(corrected_name.name))
    return corrected if corrected.is_file() or p.is_file() else p


def _apply_corrected_input_path(cfg1: Any, pcid: str | None = None) -> Any:
    """Mutate ``cfg1['input']['path']`` to its corrected counterpart in place."""
    if not isinstance(cfg1, MutableMapping):
        return cfg1
    inp = cfg1.get("input")
    if not isinstance(inp, MutableMapping) or "path" not in inp:
        return cfg1
    inp["path"] = corrected_source_path(inp.get("path"), pcid if pcid is not None else inp.get("text_type"))
    return cfg1


def prep_cfg_for_probe(
    pcid: str,
    cfg_in_for_probes: Mapping[str, Any],
    cfg_in_common: Mapping[str, Any],
    cfg: Mapping[str, Any],
    path_csv: Path | None = None,
) -> MutableMapping[str, Any]:
    """Build probe-specific config with coefficients.

    :param pcid: Probe output Column ID (e.g. ``"i_01"``).
    :param cfg_in_for_probes: per-probe overrides keyed by pcid.
    :param cfg_in_common: input config common to all probes.
    :param cfg: top-level config dict (``cfg["input"]``, ``cfg["out"]``, ``cfg["filter"]``).
    :param path_csv: if set, overrides ``cfg1["input"]["path"]``; :func:`gen_metadata`
        later resolves it to the corrected ``@``-prefixed counterpart when available.
    :return: ``cfg1`` dict with keys ``input``, ``out``, ``filter``, and loaded coefs.
    """

    # Merge with deep coefs handling: per-probe coefs.path overrides common
    per_probe = cfg_in_for_probes.get(pcid, {})
    cfg_in = {**cfg_in_common.copy(), **per_probe}
    # Deep merge for coefs dict (path + overrides)
    if "coefs" in cfg_in_common or "coefs" in per_probe:
        merged_coefs = {**(cfg_in_common.get("coefs") or {}), **(per_probe.get("coefs") or {})}
        # OmegaConf containers → plain dict for consistent merging
        if OmegaConf.is_config(merged_coefs):
            merged_coefs = OmegaConf.to_container(merged_coefs, resolve=True)
        cfg_in["coefs"] = merged_coefs

    # Preserve source path before it is consumed by get_coefs_from_cfg
    _coefs_path = (cfg_in.get("coefs") or {}).get("path") if isinstance(cfg_in.get("coefs"), dict) else None

    # Build coefs dict: explicit coefs.path → class default → yaml_export dir.
    # The yaml_export fallback lets ``dist/tcm_proc`` packaging (without the
    # bundled ``calibration.h5`` file) load coefs silently from exported YAMLs.
    loaded_coefs = incl_calc.coefs.get_coefs_from_cfg(cfg_in, pcid)
    # Keep the source locator so it does not vanish after Run: explicit path
    # wins, otherwise the class-default source (calibration.h5 / yaml_export)
    # is recorded, matching where the shown coefs were actually loaded from.
    if _coefs_path is not None:
        loaded_coefs["path"] = _coefs_path
    else:
        loaded_coefs["path"] = schema.ConfigInCoefs_InclProc.__dataclass_fields__["path"].default
    cfg_in["coefs"] = loaded_coefs

    # Override path with the selected source path if provided.
    if path_csv is not None:
        cfg_in["path"] = path_csv

    # Expand glob "incl*" to the concrete raw table name for this probe
    if cfg_in.get("tables") and cfg_in["tables"][0] == "incl*":
        cfg_in["tables"] = [format.pcid_to_raw_name(pcid)]

    return {
        "input": cfg_in,
        "out": dict(cfg["out"]),
        "filter": dict(cfg["filter"]),
    }


def _gen_metadata(
    cfg: MutableMapping[str, Any],
    input_paths: Sequence[Path | upaths.PathPattern],
    cfg_in_for_probes: dict = {},
    eager: bool = True,
    discovered: Mapping[tuple, Sequence[Path]] | None = None,
) -> Iterator[tuple[dict[str, dict[str, Any]], tuple[bool, str, None]]]:
    """
    Yield per-probe metadata (config + edge time rows) for YAML export in the xarray pipeline.

    CSV mode only — HDF5 mode raises :exc:`NotImplementedError`.

    File pairing (corrected ``@``-prefixed over raw) and pcid grouping are
    handled internally by :func:`csv_load.load_from_csv_gen` — no separate
    ``discover_probes`` step needed.

    Per-file overrides come from the run YAML itself (``@package _global_``)

    :param cfg: top-level configuration dict.  ``cfg["input"]`` must contain ``path``,
        ``tables``, etc.  ``cfg["out"]["dt_bins"]`` and ``cfg["filter"]`` are also read.
    :param input_paths: concrete paths or ``(root, rel_pattern)`` selections.
    :param discovered: precomputed :func:`csv_load.search_csv_files` mapping;
        when supplied, the second discovery scan is skipped.
    :param incl_calc_kwargs: forwarded (unused in metadata-only mode).
    :param cfg_in_for_probes: per-probe overrides if need
    :yields: ``(cfg1, (False, pcid, None))`` where ``cfg1`` is a probe-specific config dict
        with coefficients and optional ``time_ranges`` from edge data rows.

    :raises FileNotFoundError: when no probe files match any input path.
    """
    # Convert to plain dict — cfg["input"] may be a DictConfig backed by ConfigIn_InclProc
    # schema, which rejects extra keys like corr_time_mode.  A plain dict accepts them.
    cfg_in_input = cfg["input"]
    cfg_in_common: dict = (
        OmegaConf.to_container(cfg_in_input, resolve=True)
        if OmegaConf.is_config(cfg_in_input)
        else dict(cfg_in_input)
    )

    # HDF5/NC mode: discover table groups in the file
    if Path(cfg["input"]["path"]).suffix.lower() in _constants.EXT_HDF5 | _constants.EXT_NC:
        cfg_in_common["corr_time_mode"] = cfg["input"].get("corr_time_mode", True)
        table_patterns = cfg["input"].get("tables", ["incl*"])
        discovered: list[tuple[Path, str]] = [
            (path, table)
            for path in map(Path, input_paths)
            for pattern in table_patterns
            for table in _discover_tables(path, pattern)
        ]
        if not discovered:
            raise FileNotFoundError(f"No table groups matching {table_patterns} in {input_paths}")
        lf.info("Discovered {} table groups: {}", len(discovered), [table for _, table in discovered])
        for path, tbl in discovered:
            try:
                pcid = format.to_pcid_from_name(tbl)
                cfg1 = prep_cfg_for_probe(pcid, cfg_in_for_probes, cfg_in_common, cfg)
                cfg1["input"]["tables"] = [tbl]
                _set_binary_time_ranges(cfg1, path, tbl, pcid)
                cfg1["out"]["dt_bins"] = cfg["out"].get("dt_bins", [0, 2, 600, 3600, 7200])
                for del_field in [
                    "tables",
                    "nfiles",
                    "temp_db_path",
                    "overwrite_db",
                    "b_del_temp_db",
                    "b_incremental_update",
                ]:
                    cfg1["out"].pop(del_field, None)
                cfg1["input"].pop("dt_min_binning_proc", None)
                cfg1["input"].pop("b_insert_separator", None)
                cfg1["input"].pop("corr_time_mode", None)
                cfg1["input"].pop("cfgFile", None)
                yield cfg1, (False, pcid, None)
            except Exception:
                lf.warning(
                    "Skipping config generation for table {:s} (will use existing config if available)",
                    tbl,
                    exc_info=True,
                )
        return

    # CSV mode: locate corrected CSV files across input_paths
    cfg_in_common["corr_time_mode"] = cfg["input"].get("corr_time_mode", True)

    _prog_return = (
        OmegaConf.select(cfg, "program.return_")
        if OmegaConf.is_config(cfg)
        else (cfg.get("program") or {}).get("return_")
    )
    # ``processing.run`` already discovered these files to detect new sources;
    # reuse that mapping instead of scanning the same tree twice.
    merged: dict[tuple, list[Path]] = (
        {key: list(files) for key, files in discovered.items()} if discovered is not None else {}
    )
    for p in () if discovered is not None else input_paths:
        try:
            try:
                found = meta_discovery.search_csv_files(
                    p, trigger=p, allowed_exts=policy.effective_data_exts(), instrument=tcm_instrument
                )
            except TypeError as _te:
                # Test mocks may not accept trigger kw
                if "trigger" in str(_te):
                    found = meta_discovery.search_csv_files(
                        p, allowed_exts=policy.effective_data_exts(), instrument=tcm_instrument
                    )
                else:
                    raise
        except FileNotFoundError:
            # Missing input path (e.g. YAML stem filter with no physical files yet, or
            # non-existent path in cfg) — skip, do not abort discovery; gen_metadata
            # will yield nothing for this path rather than raising mid-iteration.
            lf.debug("search_csv_files skipped for non-existent input_path={}", p, exc_info=True)
            continue
        for key, files in found.items():
            merged.setdefault(key, []).extend(files)
    if not merged:
        raise FileNotFoundError(
            f"No input files found from {input_paths} (trigger={input_paths[0] if input_paths else '?'})"
        )
    lf.info(
        "Discovered {} probes (from {} data files, trigger={}, eager={})",
        len(merged),
        ",".join(str(s) for s in input_paths),
        input_paths[0] if input_paths else "?",
        eager,
    )

    # Partition by storage type: loose text, archive text (composite), loose h5
    try:
        from data_layout.archive_paths import is_archive_composite, split_archive_path
    except ImportError:

        def is_archive_composite(p: Path) -> bool:  # type: ignore[no-redef]
            return False

        def split_archive_path(p: Path):  # type: ignore[no-redef]
            return None

    merged_loose: dict[tuple, list[Path]] = {}
    merged_archive: dict[tuple, list[Path]] = {}
    merged_h5: dict[tuple, list[Path]] = {}
    for _key, _files in merged.items():
        for _f in _files:
            if is_archive_composite(_f):
                merged_archive.setdefault(_key, []).append(_f)
            elif _f.suffix.lower() in (_constants.EXT_HDF5 | _constants.EXT_NC):
                if not policy.io().h5:
                    lf.debug("Skipping HDF5/NC file {} — {}", _f, policy.io().reason)
                    continue
                merged_h5.setdefault(_key, []).append(_f)
            else:
                merged_loose.setdefault(_key, []).append(_f)

    # ── H5 loose files discovered via recursive search (when dir input) ──
    if merged_h5:
        if not eager:
            # Deferred: stub without opening H5 (row-select will discover tables)
            for _key, _files in merged_h5.items():
                for path_h5 in _files:
                    try:
                        pcid_h5 = format.pcid_from_parts(model=_key[0], number=_key[1])
                        cfg1_h5 = prep_cfg_for_probe(
                            pcid_h5, cfg_in_for_probes, cfg_in_common, cfg, path_csv=path_h5
                        )
                        cfg1_h5["out"]["dt_bins"] = cfg["out"].get("dt_bins", [0, 2, 600, 3600, 7200])
                        for del_field in [
                            "tables",
                            "nfiles",
                            "temp_db_path",
                            "overwrite_db",
                            "b_del_temp_db",
                            "b_incremental_update",
                        ]:
                            cfg1_h5["out"].pop(del_field, None)
                        cfg1_h5["input"].pop("dt_min_binning_proc", None)
                        cfg1_h5["input"].pop("b_insert_separator", None)
                        cfg1_h5["input"].pop("cfgFile", None)
                        yield cfg1_h5, (False, pcid_h5, None)
                    except Exception:
                        lf.warning(
                            "Skipping config generation for h5 {:s} (will use existing config if available)",
                            str(path_h5),
                            exc_info=True,
                        )
        else:
            table_patterns = cfg["input"].get("tables", ["incl*"])
            for _key, _files in merged_h5.items():
                for path_h5 in _files:
                    try:
                        tables: list[str] = []
                        for pat in table_patterns:
                            tables.extend(_discover_tables(path_h5, pat))
                        if not tables:
                            lf.warning("No table groups matching {} in {}", table_patterns, path_h5)
                            continue
                        for tbl in tables:
                            pcid_h5 = format.to_pcid_from_name(tbl)
                            cfg1_h5 = prep_cfg_for_probe(
                                pcid_h5, cfg_in_for_probes, cfg_in_common, cfg, path_csv=path_h5
                            )
                            cfg1_h5["input"]["tables"] = [tbl]
                            _set_binary_time_ranges(cfg1_h5, path_h5, tbl, pcid_h5)
                            cfg1_h5["out"]["dt_bins"] = cfg["out"].get("dt_bins", [0, 2, 600, 3600, 7200])
                            for del_field in [
                                "tables",
                                "nfiles",
                                "temp_db_path",
                                "overwrite_db",
                                "b_del_temp_db",
                                "b_incremental_update",
                            ]:
                                cfg1_h5["out"].pop(del_field, None)
                            cfg1_h5["input"].pop("dt_min_binning_proc", None)
                            cfg1_h5["input"].pop("b_insert_separator", None)
                            cfg1_h5["input"].pop("cfgFile", None)
                            yield cfg1_h5, (False, pcid_h5, None)
                    except Exception:
                        lf.warning(
                            "Skipping config generation for h5 {:s} (will use existing config if available)",
                            str(path_h5),
                            exc_info=True,
                        )

    # ── Archive text files — time/burst via meta_finder without extraction ──
    if merged_archive:
        if not eager:
            # Deferred: stub configs without reading archive members (row-select will fill time_ranges/burst)
            for _key, _files in merged_archive.items():
                for path_csv in _files:
                    try:
                        pcid_arc = format.pcid_from_parts(model=_key[0], number=_key[1])
                        cfg1_arc = prep_cfg_for_probe(
                            pcid_arc, cfg_in_for_probes, cfg_in_common, cfg, path_csv=path_csv
                        )
                        if cfg["out"]["table"]:
                            pcid_arc = format.to_pcid_from_name(cfg["out"]["table"])
                        cfg1_arc["out"]["dt_bins"] = cfg["out"].get("dt_bins", [0, 2, 600, 3600, 7200])
                        for del_field in [
                            "tables",
                            "nfiles",
                            "temp_db_path",
                            "overwrite_db",
                            "b_del_temp_db",
                            "b_incremental_update",
                        ]:
                            cfg1_arc["out"].pop(del_field, None)
                        cfg1_arc["input"].pop("dt_min_binning_proc", None)
                        cfg1_arc["input"].pop("b_insert_separator", None)
                        cfg1_arc["input"].pop("cfgFile", None)
                        yield cfg1_arc, (False, pcid_arc, None)
                    except Exception:
                        lf.warning(
                            "Skipping config generation for probe {:s} (will use existing config if available)",
                            format.pcid_from_parts(model=_key[0], number=_key[1]),
                            exc_info=True,
                        )
        else:
            # Single unified time/burst extraction per archive member (streaming, no temp extraction)
            try:
                from meta_finder.data_proc_funcs import extract_time_info_from_path as _eti_path
            except ImportError:
                _eti_path = None  # type: ignore[assignment]

            for _key, _files in merged_archive.items():
                for path_csv in _files:
                    try:
                        averaging_interval = cfg_in_common.get("averaging_interval")
                        info = None
                        if _eti_path is not None:
                            try:
                                info = _eti_path(path_csv, averaging_interval=averaging_interval)
                            except Exception:
                                lf.debug("extract_time_info failed for {}", path_csv, exc_info=True)
                                info = None
                        pcid_arc = format.pcid_from_parts(model=_key[0], number=_key[1])
                        cfg1_arc = prep_cfg_for_probe(
                            pcid_arc, cfg_in_for_probes, cfg_in_common, cfg, path_csv=path_csv
                        )
                        if info is not None:
                            t_st, t_en, burst_dt, bursts_t = info
                            if tr := extracted_time_ranges(
                                t_st,
                                t_en,
                                pcid_arc,
                                path_csv.name
                                if hasattr(path_csv, "name")
                                else str(path_csv).rsplit("/", 1)[-1],
                            ):
                                cfg1_arc["input"]["time_ranges"] = tr
                            if burst_dt != "-" or bursts_t != "-":
                                lf.info(
                                    "Burst for {}: burst_dt={} bursts_t={} (from {})",
                                    pcid_arc,
                                    burst_dt,
                                    bursts_t,
                                    path_csv.name
                                    if hasattr(path_csv, "name")
                                    else str(path_csv).rsplit("/", 1)[-1],
                                )
                            else:
                                lf.debug("Burst for {}: continuous (-/-) in {}", pcid_arc, path_csv)
                        else:
                            lf.warning(
                                "Time extraction failed for {} from {} (unified reader)", pcid_arc, path_csv
                            )
                        if cfg["out"]["table"]:
                            pcid_arc = format.to_pcid_from_name(cfg["out"]["table"])
                        cfg1_arc["out"]["dt_bins"] = cfg["out"].get("dt_bins", [0, 2, 600, 3600, 7200])
                        for del_field in [
                            "tables",
                            "nfiles",
                            "temp_db_path",
                            "overwrite_db",
                            "b_del_temp_db",
                            "b_incremental_update",
                        ]:
                            cfg1_arc["out"].pop(del_field, None)
                        cfg1_arc["input"].pop("dt_min_binning_proc", None)
                        cfg1_arc["input"].pop("b_insert_separator", None)
                        cfg1_arc["input"].pop("cfgFile", None)
                        yield cfg1_arc, (False, pcid_arc, None)
                    except Exception:
                        lf.warning(
                            "Skipping config generation for probe {:s} (will use existing config if available)",
                            format.pcid_from_parts(model=_key[0], number=_key[1]),
                            exc_info=True,
                        )

    # ── Loose text files — time/burst edges via the shared CSV reader ──
    if not merged_loose:
        if not merged_archive and not merged_h5:
            # Nothing left to yield (should have been caught earlier)
            return
        # Only archive/h5 existed — already yielded above
        if not merged_loose:
            return

    if not eager:
        # Deferred: stub configs without reading file edges/burst (filled on row-select)
        for _key, _files in merged_loose.items():
            for path_csv in _files:
                try:
                    pcid = format.pcid_from_parts(model=_key[0], number=_key[1])
                    cfg1 = prep_cfg_for_probe(pcid, cfg_in_for_probes, cfg_in_common, cfg, path_csv=path_csv)
                    cfg1["out"]["dt_bins"] = cfg["out"].get("dt_bins", [0, 2, 600, 3600, 7200])
                    for del_field in [
                        "tables",
                        "nfiles",
                        "temp_db_path",
                        "overwrite_db",
                        "b_del_temp_db",
                        "b_incremental_update",
                    ]:
                        cfg1["out"].pop(del_field, None)
                    cfg1["input"].pop("dt_min_binning_proc", None)
                    cfg1["input"].pop("b_insert_separator", None)
                    cfg1["input"].pop("cfgFile", None)
                    yield cfg1, (False, pcid, None)
                except Exception:
                    lf.warning(
                        "Skipping config generation for probe {:s} (will use existing config if available)",
                        format.pcid_from_parts(model=_key[0], number=_key[1]),
                        exc_info=True,
                    )
        return

    # Time/burst edges + canonical columns per loose file via one shared probe
    # sample (actual data loading still goes through csv_load at run time).
    try:
        from meta_finder.data_proc_funcs import probe_text_file as _probe
    except ImportError:
        _probe = None  # type: ignore[assignment]
    _avg = cfg_in_common.get("averaging_interval")
    for _key, _files in merged_loose.items():
        for path_csv in _files:
            pcid = format.pcid_from_parts(model=_key[0], number=_key[1])
            try:
                # Configuration with coefficients for current input pcid
                cfg1 = prep_cfg_for_probe(pcid, cfg_in_for_probes, cfg_in_common, cfg, path_csv=path_csv)
                _probe_result = None
                if _probe is not None:
                    try:
                        _probe_result = _probe(path_csv, averaging_interval=_avg)
                    except Exception:
                        lf.debug("probe_text_file failed for {}", path_csv, exc_info=True)
                        _probe_result = None
                if _probe_result is not None:
                    _SCAN_PROBES[Path(path_csv)] = _probe_result
                    _info = _probe_result.time_info
                    if _info is not None:
                        _t_st, _t_en, _bdt, _bst = _info
                        if tr := extracted_time_ranges(_t_st, _t_en, pcid, path_csv.name):
                            cfg1["input"]["time_ranges"] = tr
                        if _bdt != "-" or _bst != "-":
                            lf.info(
                                "Burst for {}: burst_dt={} bursts_t={} (from {})",
                                pcid,
                                _bdt,
                                _bst,
                                path_csv.name,
                            )
                        else:
                            lf.debug("Burst for {}: continuous (-/-) in {}", pcid, path_csv.name)
                    else:
                        lf.warning("Time extraction failed for {} from {} (unified reader)", pcid, path_csv)
                else:
                    lf.warning("Time extraction failed for {} from {} (unified reader)", pcid, path_csv)

                # output pcid
                if cfg["out"]["table"]:
                    pcid = format.to_pcid_from_name(cfg["out"]["table"])

                cfg1["out"]["dt_bins"] = cfg["out"].get("dt_bins", [0, 2, 600, 3600, 7200])

                # Delete fields not in structured config or which we enforce to be specified explicitly
                for del_field in [
                    "tables",
                    "nfiles",
                    "temp_db_path",
                    "overwrite_db",
                    "b_del_temp_db",
                    "b_incremental_update",
                ]:
                    cfg1["out"].pop(del_field, None)
                cfg1["input"].pop("dt_min_binning_proc", None)
                cfg1["input"].pop("b_insert_separator", None)
                cfg1["input"].pop("cfgFile", None)

                yield cfg1, (False, pcid, None)
            except Exception:
                lf.warning(
                    "Skipping config generation for probe {:s} (will use existing config if available)",
                    pcid,
                    exc_info=True,
                )


def gen_metadata(
    cfg: MutableMapping[str, Any],
    input_paths: Sequence[Path | upaths.PathPattern],
    cfg_in_for_probes: Mapping[str, Any] | None = None,
    eager: bool = True,
    discovered: Mapping[tuple, Sequence[Path]] | None = None,
) -> Iterator[tuple[dict[str, dict[str, Any]], tuple[bool, str, None]]]:
    """Yield per-probe metadata with ``input.path`` resolved to the corrected text file.

    Thin wrapper over :func:`_gen_metadata`; see that function for parameters and
    yield shape.  Resolving here keeps the corrected-path policy identical across
    every source branch (loose text, archive, binary, deferred stubs).
    """
    for cfg1, meta in _gen_metadata(
        cfg, input_paths, cfg_in_for_probes or {}, eager=eager, discovered=discovered
    ):
        original = (cfg1.get("input") or {}).get("path") if isinstance(cfg1, MutableMapping) else None
        resolved = _apply_corrected_input_path(cfg1, meta[1])
        if original is not None and resolved is not None:
            probe = _SCAN_PROBES.get(Path(str(original)))
            corrected = (
                (resolved.get("input") or {}).get("path") if isinstance(resolved, MutableMapping) else None
            )
            if probe is not None and corrected is not None:
                _SCAN_PROBES[Path(str(corrected))] = probe
        yield resolved, meta


def save_config_to_yaml(
    cfg: Mapping[str, Any],
    input_paths: Sequence[Path | upaths.PathPattern],
    eager: bool = True,
    discovered: Mapping[tuple, Sequence[Path]] | None = None,
    out_overrides: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Save per-file YAML configs from gen_metadata() to ``cfg_proc/run/``.

    Each source file gets one YAML named ``{yymmdd_hhmm}@{pcid}[-{comment}].yaml``
    when ``input.time_ranges[0]`` is determined from data; otherwise just
    ``@{pcid}[-{comment}].yaml``.  The ``@`` delimiter isolates the date prefix
    (metadata) from the pcid stem — see :func:`format.stem_to_pcid`.  The
    ``comment`` is the source-name part after the pcid with ``-``/``_``
    separators stripped (``INKL_P05_маг`` → ``-маг``) — multiple files of one
    probe therefore get distinct, collision-free names.
    Each YAML starts with ``# @package _global_`` so it merges into the
    top-level :class:`Config`.  Text sources store the precorrected
    ``@``-prefixed sibling in ``input.path`` when correction succeeds.

    **Deduplication**: before writing, checks if an existing YAML of the same
    canonical identity (:func:`format.pcid_key` of its stem) already
    references a valid (existing) ``input.path`` file — if so, the new config
    is skipped, avoiding duplicates that only differ in pid formatting (e.g.
    ``i_090`` vs ``i90``) or date prefix.  An existing config of a different
    identity pointing at the same file (manual copy, comment-less stem after
    a source rename) does not suppress generation — the correctly-named
    config is written alongside; the mismatched one is then ignored by the
    stem validation at processing (matching contract in
    :doc:`io_formats — Config-file matching </docs/reference/io_formats.md>`).  When
    generation proceeds for a probe that already has a valid config of the same
    identity and exactly one such config is valid, the new YAML inherits **all**
    of its settings (existing values are first priority) while file-specific keys
    (``input.path``, ``input.tables``, ``out.table``) stay generated and
    ``input.calib``/``program.return_`` are never inherited.  Two or more valid
    same-identity configs are an ambiguity: generated values are kept and a
    warning names every template.  Valid binary-sourced configs with undated
    stems (``@pcid.yaml``, from before binary time edges) are renamed in place
    to ``{yymmdd_hhmm}@pcid.yaml`` from their stored ``input.time_ranges[0]`` —
    identity-preserving, byte-identical, no backup.  **Stale configs are never
    deleted**:
    a regenerated config overwrites only a file of exactly the same name
    (``open(mode="w")``); stale YAMLs (``input.path`` missing) of other names
    stay on disk and are ignored for processing with a warning (orphan check
    in :func:`tcm.processing.run`).

    :param cfg: top-level config dict.
    :param input_paths: concrete paths or ``(root, rel_pattern)`` selections.
    :param discovered: precomputed :func:`csv_load.search_csv_files` mapping
        from the caller's new-source check; reused by :func:`gen_metadata`.
    :param out_overrides: optional ``out`` section values applied **only** to
        the YAMLs written here (GUI simplified Scan writes full-resolution
        binning); the base config and existing YAMLs keep structured defaults.
    :return: mapping of ``{input_path_str: cfg1_dict}``.
    """
    out_dicts: dict[str, dict[str, Any]] = {}
    # Single-anchor: dir_cfg_proc derived from trigger (processing.run enforces one _raw)
    in_path, _ = upaths.split_user_path_pattern(cfg["input"]["path"])
    lf.debug("save_config_to_yaml trigger={} input_paths={}", in_path, input_paths)
    dir_cfg_proc = paths.find_dir_raw_absolute(Path(in_path)) / _constants.CFG_PROC_DIR_NAME / "run"

    # Read-only round-trip loader for existing configs; writes go through
    # _write_run_yaml (header, comments, no-op and backup policy in one place).
    ry = _ry(write=False)

    # Build set of input.path strings that already have a valid config.
    # Per-file dedup (not per-pcid) so multiple files of same probe with
    # different dates each get a YAML tab.  Archive composites are valid when
    # the archive file itself exists.
    def _is_valid_input_path(p_str: str) -> bool:
        return input_path_exists(p_str)

    # Identities that already have a non-stale config.  Generation is suppressed
    # for every identity present here regardless of source path: an existing
    # config is loaded; a genuinely different file of the same probe must carry
    # its own comment in the data filename.  Ignored stems (see
    # is_ignored_config_stem) and explicit-only (-calib / -backup… / -original…)
    # stems are invisible to discovery.
    valid_idents: set[tuple[str, str]] = set()
    _undated: list[tuple[Path, str]] = []
    if dir_cfg_proc.is_dir():
        for yaml_file in dir_cfg_proc.glob("*.yaml"):
            if is_ignored_config_stem(yaml_file.stem):
                continue  # non-config / trigger artifact in name → ignored (io_formats.md#config-file-matching)
            if format.is_explicit_only_stem(yaml_file.stem):
                continue  # -calib / -backup… / -original… configs are explicit-only
            try:
                with yaml_file.open(encoding="utf-8") as fp:
                    _inp = (ry.load(fp) or {}).get("input", {}) or {}
                cfg_path = _inp.get("path")
                if cfg_path and _is_valid_input_path(str(cfg_path)):
                    valid_idents.add(format.pcid_key(yaml_file.stem))
                    _tr = _inp.get("time_ranges") or []
                    if (
                        yaml_file.stem.startswith("@")
                        and Path(str(cfg_path)).suffix.lower() in _constants.EXT_BINARY
                        and len(_tr) >= 2
                        and _tr[0]
                    ):
                        _undated.append((yaml_file, _tr[0]))
            except Exception:
                continue

    def _inner_stem(src_path: Path) -> str:
        """Probe stem of a source: archive-member stem, else the file stem."""
        try:
            from data_layout.archive_paths import is_archive_composite, split_archive_path

            if is_archive_composite(src_path) and (sp := split_archive_path(src_path)) is not None:
                return sp[1].stem
        except Exception:
            pass
        return src_path.stem

    def _source_rank(src_path: Path) -> tuple[int, int, int]:
        """Best-source order: NC < H5 < text, then the shortest breadth-path."""
        suffix = src_path.suffix.lower()
        kind = 0 if suffix in _constants.EXT_NC else 1 if suffix in _constants.EXT_HDF5 else 2
        return kind, len(src_path.parts), len(src_path.as_posix())

    # One-time migration: valid binary-sourced configs generated before binary
    # time edges existed carry undated stems (``@pcid.yaml``) while their
    # content already has ``time_ranges`` (metadata sync).  Stamp the date
    # prefix from the stored first edge: identity-preserving (``pcid_key``
    # ignores everything before ``@``), a pure rename with no content rewrite
    # and no backup.  Skipped when the dated name already exists.
    for _yf, _first in _undated:
        try:
            _target = dir_cfg_proc / f"{dated_run_yaml_stem(_yf.stem, [_first])}.yaml"
            if not _target.exists():
                _yf.rename(_target)
                lf.info("Renamed {} -> {} (date prefix from stored time_ranges)", _yf.name, _target.name)
        except Exception:
            lf.debug("Config rename failed for {}", _yf.name, exc_info=True)

    # Collect candidates once, skipping diagnostics outputs and grouping by
    # identity: one best source per probe yields the only config.  A second
    # source of the same identity is a copy unless the user adds a comment to
    # its filename (comment is part of the identity).
    candidates: dict[tuple[str, str], list[tuple]] = {}
    for cfg1, (probe_continues, pcid, _) in gen_metadata(
        cfg, input_paths, eager=eager, discovered=discovered
    ):
        _apply_corrected_input_path(cfg1, pcid)
        src_path = Path(str(cfg1["input"]["path"]))
        out_dicts[str(cfg1["input"]["path"])] = cfg1
        if any(part.lower() == "diagnostics" for part in src_path.parts):
            lf.debug("{}: skipping config generation — {} is a diagnostics output", pcid, src_path)
            continue
        # Binary sources hold many probes per file: the stem lists them and is
        # not an identity; the per-table probe name is.  Text/archive sources
        # take their identity from the file stem comment.
        comment = (
            ""
            if src_path.suffix.lower() in (_constants.EXT_HDF5 | _constants.EXT_NC)
            else ((format.parse_name(_inner_stem(src_path)) or {}).get("comment") or "").lstrip("-_")
        )
        identity = format.pcid_key(f"@{pcid}{'-' + comment if comment else ''}")
        candidates.setdefault(identity, []).append((_source_rank(src_path), cfg1, pcid, comment))

    # Generation is deliberately metadata-free: a new config starts from the
    # data-discovered edges.  info_devices overrides run endpoints in the GUI
    # only (ConfigSheet.load(newly_generated=True)), never the generated YAML.
    for identity, group in candidates.items():
        if identity in valid_idents:
            lf.debug(
                "{}: config generation skipped — valid config exists for identity {}", identity[0], identity
            )
            continue
        group.sort(key=lambda item: item[0])
        _rank, cfg1, pcid, comment = group[0]
        if len(group) > 1:
            lf.warning(
                "{}: {} source(s) share identity {} and are skipped ({}) — add a comment to a filename "
                "to keep more than one source per probe",
                pcid,
                len(group) - 1,
                identity,
                ", ".join(str(item[1]["input"]["path"]) for item in group[1:]),
            )
        _stem = f"{pcid}{'-' + comment if comment else ''}"
        _prefix = date_prefix(cfg1["input"].get("time_ranges") or [])
        file_name = f"{_prefix + '@' if _prefix else '@'}{_stem}.yaml"

        # OmegaConf schema expects str for path — convert Path (posix for archive composites)
        if isinstance(cfg1["input"].get("path"), Path):
            cfg1["input"]["path"] = cfg1["input"]["path"].as_posix()
        # Default-valued / P_t-zero coefficients are semantically unset.
        if isinstance(cfg1["input"].get("coefs"), Mapping):
            cfg1["input"]["coefs"] = filter_default_coefs(cfg1["input"]["coefs"])
        # Generation-only ``out`` overrides (GUI simplified Scan) affect the
        # written document only; existing YAMLs above never reach this point.
        if out_overrides:
            cfg1["out"] = {**dict(cfg1["out"]), **out_overrides}
        conf_, ignored_keys = to_omegaconf.to_omegaconf_merge_compatible(cfg1, schema.Config)
        conf_ = _sorted_mapping(conf_)
        lf.debug("Saving {} config: {} to {}", pcid, file_name, dir_cfg_proc)
        if ignored_keys:
            lf.debug('Removed fields "{}" not in Config', ignored_keys)

        # Lazy dir creation — only when a YAML is actually written.
        from tcm.cli import safe_cfg_dir

        safe_cfg_dir(dir_cfg_proc)
        _write_run_yaml(dir_cfg_proc / file_name, conf_, newly_generated=True)
    return out_dicts


def find_stale_cfgs(
    cfgs_existed: dict[str, list[str]],
    dir_cfgs: Path,
) -> dict[str, list[str]]:
    """Return pcids → stale YAML stems whose ``input.path`` file is missing.

    A config is **not** marked stale when the raw NC log has a ``fileName``
    entry matching the missing source file — the data can still be loaded
    from the raw NC fast-path.

    :param cfgs_existed: ``{pcid: [cfg_stems]}`` from :func:`get_existed_cfgs`.
    :param dir_cfgs: directory containing YAML config files.
    :returns: ``{pcid: [stale_stem, …]}`` — only pcids with at least one stale config.
    """
    ry = _ry(write=False)

    def _path_exists(p_str: str) -> bool:
        return input_path_exists(p_str)

    stale: dict[str, list[str]] = {}
    for pcid, stems in cfgs_existed.items():
        for stem in stems:
            if format.is_explicit_only_stem(stem):
                continue  # explicit-only config (calib/backup/original)
            yaml_path = dir_cfgs / f"{stem}.yaml"
            if not yaml_path.is_file():
                stale.setdefault(pcid, []).append(stem)
                continue
            try:
                with yaml_path.open(encoding="utf-8") as fp:
                    cfg_yaml = ry.load(fp)
                cfg_in = (cfg_yaml or {}).get("input") if isinstance(cfg_yaml, Mapping) else None
                cfg_path = cfg_in.get("path") if isinstance(cfg_in, Mapping) else None
                if not cfg_path:
                    lf.warning("Config {} for {}: missing input.path — treated as stale", stem, pcid)
                    stale.setdefault(pcid, []).append(stem)
                    continue
                if not _path_exists(str(cfg_path)):
                    if _raw_nc_has_source(Path(str(cfg_path).split(".zip/")[0].split(".7z/")[0]), pcid):
                        lf.debug("Config {} for {}: text absent but raw NC has log entry", stem, pcid)
                        continue
                    lf.debug("Config {} for {} references non-existent {}", stem, pcid, cfg_path)
                    stale.setdefault(pcid, []).append(stem)
            except Exception:
                lf.debug("Skipping stale check for {} (load error)", stem, exc_info=True)
    return stale


def raw_nc_for_probe(raw_nc: Path, pcid: str) -> Path | None:
    """*raw_nc* when it holds the current *pcid* probe group, else ``None``.

    This is the one probe-membership call shared by the stage tree and the plot;
    a raw archive may be shared by several probes, so file existence alone is
    not enough.
    """
    raw_nc = Path(raw_nc)
    if not raw_nc.is_file():
        return None
    from tcm._xr import storage

    tbl = format.pcid_to_raw_name(pcid)
    return raw_nc if storage.has_time_group(raw_nc, tbl) else None


def raw_nc_for_source(source_path: Path, pcid: str) -> Path | None:
    """Existing raw NC for *source_path* holding the current *pcid* probe."""
    try:
        raw_nc = paths.PathLayout(source_path).raw_db
    except ValueError, OSError:
        return None
    return raw_nc_for_probe(raw_nc, pcid) if raw_nc else None


def _raw_nc_has_source(source_path: Path, pcid: str) -> bool:
    """Whether :func:`raw_nc_for_source` finds the probe in an existing raw NC."""
    return raw_nc_for_source(source_path, pcid) is not None


def _deep_merge(target: MutableMapping, patch: Mapping) -> None:
    """Merge *patch* into *target* recursively (lists/scalars overwrite).

    A :data:`RESET` value deletes the key; an absent key stays a no-op.
    """
    for k, v in patch.items():
        if v is RESET:
            target.pop(k, None)
        elif isinstance(v, Mapping) and isinstance(target.get(k), MutableMapping):
            _deep_merge(target[k], v)
        else:
            target[k] = v


def _plain_coef_value(value: Any) -> Any:
    """Normalize numpy arrays/scalars to plain Python values for comparison."""
    if hasattr(value, "tolist") and getattr(value, "ndim", 0) > 0:
        return value.tolist()
    if hasattr(value, "item") and not isinstance(value, (list, dict, str, bytes)):
        return value.item()
    return value


def coef_default(key: str) -> Any:
    """Schema default for a coefficient key (``None`` for unknown keys)."""
    fld = schema.ConfigInCoefs_InclProc.__dataclass_fields__.get(key)
    return to_omegaconf.get_field_default(fld) if fld is not None else None


def _is_zero_matrix(value: Any) -> bool:
    """True for a fully-zero 3×3 matrix (``P_t`` all-zero means unset)."""
    rows = _plain_coef_value(value)
    return (
        isinstance(rows, list)
        and len(rows) == 3
        and all(isinstance(row, (list, tuple)) and len(row) == 3 for row in rows)
        and not any(entry for row in rows for entry in row)
    )


def is_default_coef(key: str, value: Any) -> bool:
    """Whether *key*/*value* is semantically unset and can be omitted.

    ``dates`` is empty, ``date`` is ``None``, ``P_t`` is ``None`` or an all-zero
    3×3 matrix (so legacy ``P``/``PBattery``/``PTemp`` stay effective); other
    keys compare against :class:`ConfigInCoefs_InclProc` defaults with numpy
    values normalized to plain Python.
    """
    if key == "dates":
        return not value
    if key == "date":
        return value is None
    if key == "P_t":
        return value is None or _is_zero_matrix(value)
    fld = schema.ConfigInCoefs_InclProc.__dataclass_fields__.get(key)
    if fld is None:
        return False
    return _plain_coef_value(value) == _plain_coef_value(to_omegaconf.get_field_default(fld))


def filter_default_coefs(coefs: Mapping[str, Any] | None) -> dict[str, Any]:
    """Drop coefficient entries whose value is semantically the schema default.

    Unknown keys (overrides) are kept.  ``dates`` markers for dropped
    coefficients are dropped too — otherwise stale timestamps would round-trip
    forever; ``date`` is omitted when ``None``.
    """
    if not coefs:
        return {}
    dropped: set[str] = set()
    result: dict[str, Any] = {}
    for k, v in coefs.items():
        if k in ("dates", "date", "path"):
            continue
        if is_default_coef(k, v):
            dropped.add(k)
        else:
            result[k] = v
    if dates := coefs.get("dates"):
        kept = {k: v for k, v in dates.items() if k not in dropped}
        if kept:
            result["dates"] = kept
    if "date" in coefs and not is_default_coef("date", coefs["date"]):
        result["date"] = coefs["date"]
    return result


def update_run_yaml(
    yaml_path: Path,
    patch: dict[str, object],
    *,
    backup: bool | str = True,
    newly_generated: bool = False,
    target_path: Path | None = None,
) -> bool:
    """Deep-merge *patch* into the run YAML at *yaml_path* (round-trip safe).

    Single write path for all GUI/pipeline edits: reads the YAML, merges only
    the given keys (other sections and comments preserved), and writes through
    :func:`_write_run_yaml` so an unchanged result neither rewrites nor backs up.
    A :data:`RESET` patch value removes the corresponding key.

    :param yaml_path: Path to existing run YAML (created if missing).
    :param patch: Nested mapping, e.g. ``{"input": {"coefs": {...}}, "out": {...}}``.
    :param backup: Whether to back up the pre-write state on an actual change;
        a string selects the backup suffix word (see :func:`_write_run_yaml`).
    :param newly_generated: Newly generated configs use the ``- original``
        backup suffix by default.
    :param target_path: Write the merged result here instead of *yaml_path*
        (the backup still captures *yaml_path*).  Used to retarget a freshly
        generated config to its edited date prefix without a second rename of
        the locked destination.
    :returns: True when the file was written, False for a no-op.
    """
    yaml_path = Path(yaml_path)
    target_path = Path(target_path) if target_path is not None else yaml_path
    if target_path != yaml_path and target_path.exists():
        lf.warning("Retarget target {} exists — keeping {}", target_path.name, yaml_path.name)
        return False
    ry = _ry(write=False)
    existing: dict[str, Any] = {}
    if yaml_path.exists():
        try:
            with yaml_path.open("r", encoding="utf-8") as f:
                existing = ry.load(f) or {}
        except Exception:
            lf.warning("Could not read {} — creating fresh", yaml_path.name)

    patch = dict(patch)
    if isinstance(patch.get("input"), dict) and isinstance(patch["input"].get("coefs"), dict):
        patch["input"] = dict(patch["input"])
        patch["input"]["coefs"] = filter_default_coefs(patch["input"]["coefs"])
    _deep_merge(existing, _compat_with_reset(patch))

    if target_path == yaml_path:
        written = _write_run_yaml(yaml_path, existing, backup=backup, newly_generated=newly_generated)
    else:
        # Back up the source before writing the retargeted live config; the
        # backup keeps the old stem (see _backup_before_write).
        current = yaml_path.read_text(encoding="utf-8") if yaml_path.is_file() else None
        backup_path = (
            _backup_before_write(
                yaml_path,
                current,
                newly_generated=newly_generated,
                backup_name=backup if isinstance(backup, str) else None,
            )
            if backup and current
            else None
        )
        try:
            written = _write_run_yaml(target_path, existing, backup=False)
        except Exception:
            # The backup rename may have moved the source away; restore it so a
            # failed retarget does not lose the live config.
            if backup_path is not None and backup_path.exists() and not yaml_path.exists():
                _retry_permission(functools.partial(backup_path.rename, yaml_path), attempts=20)
            raise
        # The backup rename usually moves the source away; a content-copy
        # fallback leaves it behind, so drop it to avoid duplicate live configs.
        if yaml_path.exists() and not _retry_permission(functools.partial(yaml_path.unlink), attempts=20):
            lf.warning("Could not remove retargeted source {}", yaml_path.name)
    if written:
        lf.info("Updated {} in {}", sorted(patch), target_path.name)
    return written


def stamp_coef_dates(dates: Mapping[str, Any] | None, now_iso: str | None = None) -> dict[str, str]:
    """Convert coefficient date markers to full-second ISO timestamps.

    Preserve existing non-empty date strings; replace truthy non-string markers
    (notably ``prepare_coefs``' ``True`` changed flags) with *now_iso*. Falsy
    entries are omitted because they carry no calibration timestamp.
    """

    now_iso = now_iso or datetime.now().replace(microsecond=0).isoformat()
    return {k: (v if isinstance(v, str) and v else now_iso) for k, v in (dates or {}).items() if v}


def update_coefs_in_run_yaml(
    yaml_path: Path,
    coefs_changed: dict[str, object],
    dates: Mapping[str, Any] | None = None,
    date: str | None = None,
    *,
    consume_calib: bool = True,
    backup: bool | str = True,
    newly_generated: bool = False,
) -> bool:
    """Merge changed coefficients into run YAML and consume one-shot calib.

    Writes only the supplied (non-default-filtered) coefficients, then drops
    ``input.calib`` when *consume_calib* is True — even for an otherwise empty
    change set, so calibration retirement can clear triggers without coefs.
    All calib fields are one-shot: ``g0xyz``/``time_ranges_*`` recompute
    ``Rz``/``azimuth_shift_deg`` idempotently, while ``azimuth_add``/
    ``coordinates`` re-add on top of stored ``azimuth_shift_deg`` every run
    (accumulation).  Clearing the whole block after a successful write prevents
    both staleness and double-apply; failed runs keep triggers.

    Changed coefficients are timestamped through ``input.coefs.dates``, and
    ``input.coefs.date`` records the latest calibration timestamp.

    :param yaml_path: Path to existing run YAML (created if missing).
    :param coefs_changed: Mapping of coef_name → numpy array/scalar values.
    :param dates: Optional per-coefficient date markers; ``True`` becomes now.
    :param date: Optional overall calibration timestamp.
    :param consume_calib: Drop ``input.calib`` after the write (default True).
    :param backup: Backup policy or suffix word (see :func:`_write_run_yaml`).
    :param newly_generated: Newly generated configs use the ``- original``
        backup suffix by default.
    :returns: True when the file was written, False for a no-op.
    """
    merged_coefs = dict(coefs_changed or {})
    if isinstance(merged_coefs.get("dates"), Mapping):
        # Normalize markers embedded by older callers alongside explicit date arguments.
        merged_coefs["dates"] = stamp_coef_dates(merged_coefs["dates"])
    if dates is not None and (stamped_dates := stamp_coef_dates(dates)):
        old_dates = merged_coefs.get("dates")
        merged_coefs["dates"] = {**(old_dates if isinstance(old_dates, Mapping) else {}), **stamped_dates}
    if date:
        merged_coefs["date"] = date
    merged_coefs = filter_default_coefs(merged_coefs)

    yaml_path = Path(yaml_path)
    ry = _ry(write=False)
    existing: dict[str, Any] = {}
    if yaml_path.exists():
        try:
            with yaml_path.open("r", encoding="utf-8") as f:
                existing = ry.load(f) or {}
        except Exception:
            lf.warning("Could not read {} — creating fresh", yaml_path.name)

    if merged_coefs:
        _deep_merge(existing, _compat_with_reset({"input": {"coefs": merged_coefs}}))
    consumed = bool(
        consume_calib
        and isinstance(existing.get("input"), Mapping)
        and existing["input"].pop("calib", None) is not None
    )
    if not merged_coefs and not consumed:
        return False
    written = _write_run_yaml(yaml_path, existing, backup=backup, newly_generated=newly_generated)
    if consumed:
        lf.info("Consumed input.calib in {}", yaml_path.name)
    if written:
        lf.info("Updated {} in {}", ["input"], yaml_path.name)
    return written
