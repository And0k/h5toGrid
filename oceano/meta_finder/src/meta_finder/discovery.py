"""File discovery for instruments registered in :mod:`meta_finder.instruments`.

Discovery owns shallow and recursive scans, archive composites, corrected-over-raw
suppression and probe grouping.  Instrument-specific naming is delegated to the
provided spec (TCM by default), so this module never imports ``tcm``.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path, PurePosixPath

from data_layout import ancestors as dla
from data_layout import archive_paths as layout_ap
from data_layout import constants as dlc
from utils import log_init
from utils import paths as upaths

from . import utils_sys
from .file_finder import find_device_dirs, find_raw_files_recursive, is_valid_device_dir
from .instruments import tcm as tcm_instrument

lf = log_init.LoggingStyleAdapter(__name__)

_DIR_DEFAULT_REGEX = r"i.*[0-9]+\.txt"
_DEFAULT_EXTS = set(dlc.text_exts) | set(dlc.binary_exts)


def _glob_to_regex(s: str) -> str:
    """Convert a simple glob to regex, escaping literal dots."""
    s = s.replace(".", r"\.")
    s = re.sub(r"\?", ".", s)
    return re.sub(r"\*", ".*?", s)


def _pattern_to_regex(name: str) -> str:
    """Interpret *name* as glob or regex (see CLI path-pattern contract)."""
    try:
        re.compile(name)
    except re.error:
        return _glob_to_regex(name)
    if "|" in name or (name.startswith("(") and name.endswith(")")):
        return name
    dot_pos = name.rfind(".")
    if dot_pos > 0 and name[dot_pos - 1] != "\\":
        return _glob_to_regex(name)
    return name


def _is_corr_name(name: str) -> bool:
    """A corrected file carries ``@`` in its stem, optionally after a date prefix (``221103_0752@``)."""
    return "@" in PurePosixPath(name).stem


def _strip_at(rel: PurePosixPath) -> PurePosixPath:
    """Drop everything before ``@`` in the final component (corrected date prefix included)."""
    name = rel.name
    tail = name.split("@", 1)[1] if "@" in name else ""
    return rel.with_name(tail) if tail else rel


def _matches_rel(ptn: re.Pattern, rel: PurePosixPath) -> bool:
    """Match *ptn* against a relative path (or basename when it has no ``/``)."""
    if "/" in ptn.pattern:
        targets = [rel.as_posix()]
        stripped = _strip_at(rel).as_posix()
    else:
        targets = [rel.name]
        stripped = _strip_at(rel).name
    if stripped != targets[0]:
        targets.append(stripped)
    if any(ptn.search(v) for v in targets):
        return True
    if rel.suffix.lower() in dlc.binary_exts:
        return any(ptn.search(PurePosixPath(v).with_suffix(".txt").as_posix()) for v in targets)
    return False


def _entry_rel_to_root(dir_archive: Path, rel: PurePosixPath, root: Path) -> PurePosixPath | None:
    """Relative POSIX path of a ``find_raw_files_recursive`` entry under *root*."""
    try:
        base = Path(dir_archive).resolve()
        if base.is_dir():
            return PurePosixPath((base / rel).relative_to(root).as_posix())
        rel_base = base.relative_to(root)
        # The archive itself may be the root (directory-like scan): inner path only.
        return rel if not rel_base.parts else PurePosixPath(rel_base.as_posix() + "/" + rel.as_posix())
    except (OSError, ValueError):
        return None


def _name_for_mod(path: Path) -> str:
    """Inner filename for archive composites, otherwise the ordinary name."""
    if layout_ap.is_archive_composite(path) and (split := layout_ap.split_archive_path(path)):
        return split[1].name
    return path.name


def _group_by_identity(
    raw_files: list[tuple[tuple[str, int], Path, bool]], instrument, trigger
) -> dict[tuple[str, int], list[Path]]:
    """Group files by probe, suppressing raw files with corrected counterparts."""
    by_identity: dict[tuple[str, int], list[Path]] = defaultdict(list)
    corr_stems = {
        instrument.mod_name(_name_for_mod(f), add_prefix="")[1].stem.lower()
        for _, f, is_corr in raw_files
        if is_corr
    }
    for identity, f, is_corr in raw_files:
        if is_corr:
            by_identity[identity].append(f)
        elif instrument.mod_name(_name_for_mod(f), add_prefix="")[1].stem.lower() not in corr_stems:
            by_identity[identity].append(f)
    n_suppressed = sum(1 for _, _, is_corr in raw_files if not is_corr) - sum(
        1 for files in by_identity.values() for f in files if not _is_corr_name(_name_for_mod(f))
    )
    lf.info(
        "Files for {:d} probe{:s} found ({:d} raw suppressed by corrected counterparts) via recursive scan "
        "(trigger={}):\n{:s}",
        len(by_identity),
        "" if len(by_identity) == 1 else "s",
        n_suppressed,
        trigger,
        "\n".join(
            "{}{}: {}".format(m, n, ", ".join(f.as_posix() for f in files))
            for (m, n), files in by_identity.items()
        ),
    )
    return dict(by_identity)


def search_csv_files_recursive(
    parent: Path,
    ptn: re.Pattern,
    *,
    trigger: Path | str | None = None,
    allowed_exts=None,
    instrument=None,
) -> dict[tuple[str, int], list[Path]]:
    """Recursive discovery grouped by probe identity.

    Shallow misses are filtered through ``meta_finder.file_finder`` device
    dirs; zip/7z members are enumerated without extraction and stored as
    composite paths.  ``allowed_exts`` gates H5/NC when the caller's I/O policy
    forbids them.
    """
    parent = Path(parent).expanduser().resolve()
    trigger = trigger if trigger is not None else parent
    instrument = instrument or tcm_instrument
    allowed = set(allowed_exts) if allowed_exts is not None else _DEFAULT_EXTS
    if not parent.exists():
        raise FileNotFoundError(
            f"No input files found matching {parent}: path does not exist (trigger={trigger})"
        )

    lf.debug("Recursive scan: trigger={} parent={} ptn=/{} /", trigger, parent, ptn.pattern)
    name_ptn = ptn if "/" not in ptn.pattern else None

    entries: list[tuple[Path, PurePosixPath]] = []
    raw_anc = dla.find_raw_dir(parent) if parent.is_dir() else None
    if parent.is_file():
        # Archive file as a directory-like root: members are the entries, filtered
        # by the same name pattern as loose files in a directory.
        entries = [
            (parent, item["rel_path"]) for item in utils_sys.gen_from_archive(parent) if not item["is_folder"]
        ]
    elif raw_anc is not None and raw_anc.resolve() != parent.resolve():
        scoped = parent.resolve().relative_to(raw_anc.resolve())
        _scoped_parts = scoped.parts
        _raw_resolved = raw_anc.resolve()
        for dir_archive, rel in find_raw_files_recursive(raw_anc, name_ptn):
            try:
                dir_rel = Path(dir_archive).resolve().relative_to(_raw_resolved)
            except ValueError:
                continue
            if dir_rel.parts[: len(_scoped_parts)] == _scoped_parts:
                entries.append((dir_archive, rel))
    elif parent.is_dir() and parent.name.lower() == dlc.raw_dir.lower():
        entries = find_raw_files_recursive(parent, name_ptn)
    else:
        try:
            device_dirs = find_device_dirs(parent)
        except Exception as exc:
            lf.debug("find_device_dirs failed for {}: {}", parent, exc, exc_info=True)
            device_dirs = []
        if device_dirs:
            for device_dir in device_dirs:
                raw = Path(device_dir) / dlc.raw_dir
                if raw.is_dir():
                    raw_entries = find_raw_files_recursive(raw, name_ptn)
                    entries.extend(raw_entries)
                    if not raw_entries:
                        lf.info(
                            "Anchor {} has no files matching /{}/ — skip (trigger={})",
                            raw,
                            ptn.pattern,
                            trigger,
                        )
                else:
                    lf.info("Device dir {} has no _raw — skip (trigger={})", device_dir, trigger)
            lf.debug(
                "Cruise-scoped scan via meta_finder: {} device dirs → {} entries (trigger={})",
                len(device_dirs),
                len(entries),
                trigger,
            )
        elif is_valid_device_dir(parent) and (Path(parent) / dlc.raw_dir).is_dir():
            entries = find_raw_files_recursive(Path(parent) / dlc.raw_dir, name_ptn)
        else:
            raise FileNotFoundError(
                f"No input files found matching {parent} (recursive, no device dirs) from "
                f"trigger={trigger}; pattern /{ptn.pattern}/, allowed {sorted(allowed)}"
            )

    entries = [(da, rel) for da, rel in entries if rel.suffix.lower() in allowed]
    entries = [
        (da, rel)
        for da, rel in entries
        if (rel_root := _entry_rel_to_root(da, rel, parent)) is not None and _matches_rel(ptn, rel_root)
    ]
    if not entries:
        raise FileNotFoundError(
            f"No input files found matching {parent} (recursive) from trigger={trigger}; "
            f"pattern /{ptn.pattern}/, allowed {sorted(allowed)}"
        )

    lf.debug("Recursive scan: {} candidate entries under {} trigger={}", len(entries), parent, trigger)
    raw_files: list[tuple[tuple[str, int], Path, bool]] = []
    for dir_archive, rel in entries:
        composite = (
            dir_archive / rel if dir_archive.is_dir() else Path(dir_archive.as_posix() + "/" + rel.as_posix())
        )
        if identity := instrument.probe_from_name(rel.stem.lower()):
            raw_files.append((identity, composite, _is_corr_name(rel.name)))
        else:
            lf.debug("Skipping %s — probe_from_name failed for %s", composite, rel.name)
    if not raw_files:
        raise FileNotFoundError(
            f"No input files found matching {parent} (no probe identity) from trigger={trigger}; "
            f"pattern /{ptn.pattern}/, allowed {sorted(allowed)}"
        )
    return _group_by_identity(raw_files, instrument, trigger)


def search_csv_files(
    path_in: Path | upaths.PathPattern,
    *,
    trigger: Path | str | None = None,
    allowed_exts=None,
    instrument=None,
) -> dict[tuple[str, int], list[Path]]:
    """Discover probe files by scanning a root with a relative filename pattern.

    Concrete files are literal; a directory uses the default TCM pattern.
    Shallow entries are tried first, then recursive discovery handles deep and
    archive members.  H5/NC inclusion follows *allowed_exts*.
    """
    instrument = instrument or tcm_instrument
    if isinstance(path_in, tuple):
        root, rel_pattern = path_in
        trigger = trigger if trigger is not None else root
    else:
        raw_in = Path(path_in)
        trigger = trigger if trigger is not None else path_in
        if layout_ap.is_archive_composite(raw_in):
            split = layout_ap.split_archive_path(raw_in)
            if split is None or not split[0].expanduser().is_file():
                raise FileNotFoundError(f"Archive not found for {path_in} (trigger={trigger})")
            if identity := instrument.probe_from_name(raw_in.stem.lower()):
                lf.info("Archive composite input {} → probe {}", raw_in, identity)
                return {identity: [Path(path_in)]}
            raise FileNotFoundError(
                f"No input files found matching {path_in} (no probe identity) (trigger={trigger})"
            )
        if raw_in.is_file() and utils_sys.is_archive(raw_in):
            # Concrete archive file is a directory-like root: its members are scanned
            # with the default data pattern, whatever the archive suffix.
            lf.info("Archive input {} → directory-like root", raw_in)
            root, rel_pattern = raw_in, ""
        else:
            root, rel_pattern = upaths.split_user_path_pattern(path_in)

    parent = Path(root).expanduser().resolve()
    regex_str = _pattern_to_regex(rel_pattern) if rel_pattern else _DIR_DEFAULT_REGEX
    lf.debug("Pattern '{}' => regex /{}/i", rel_pattern or "<directory>", regex_str)
    ptn = re.compile(regex_str, re.IGNORECASE)
    lf.debug(
        "search_csv_files trigger={} parent={} exists={} is_dir={} ptn=/{} /",
        trigger,
        parent,
        parent.exists(),
        parent.is_dir(),
        ptn.pattern,
    )
    if not parent.exists():
        raise FileNotFoundError(
            f"No input files found matching {path_in}: path does not exist (trigger={trigger})"
        )

    allowed = set(allowed_exts) if allowed_exts is not None else _DEFAULT_EXTS
    if parent.is_file():
        # Concrete archive root: no shallow level, its members are the entries
        return search_csv_files_recursive(
            parent, ptn, trigger=trigger, allowed_exts=allowed_exts, instrument=instrument
        )
    raw_files: list[tuple[tuple[str, int], Path, bool]] = []
    try:
        shallow_entries = sorted(parent.iterdir())
    except OSError as exc:
        raise FileNotFoundError(
            f"No input files found matching {path_in}: cannot list {parent}: {exc}"
        ) from exc
    for f in shallow_entries:
        if not f.is_file() or f.suffix.lower() not in allowed:
            continue
        is_corrected = _is_corr_name(f.name)
        match_name = _strip_at(PurePosixPath(f.name)).name if is_corrected else f.name
        if not (ptn.match(match_name) or ptn.match(f.name)):
            continue
        if identity := instrument.probe_from_name(f.stem.lower()):
            raw_files.append((identity, f, is_corrected))
        else:
            lf.debug("skip non-probe {} (ptn /{}/) in shallow scan trigger={}", f.name, ptn.pattern, trigger)

    if raw_files:
        by_identity = _group_by_identity(raw_files, instrument, trigger)
        lf.debug("search_csv_files trigger={} shallow hit: {} probes", trigger, len(by_identity))
        return by_identity

    lf.debug(
        "No files shallow — scanning subdirectories recursively via meta_finder in {} (trigger={})",
        parent,
        trigger,
    )
    return search_csv_files_recursive(
        parent, ptn, trigger=trigger, allowed_exts=allowed_exts, instrument=instrument
    )
