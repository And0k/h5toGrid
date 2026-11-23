"""Recursive discovery for tcm — rglob + archive, reused via meta_finder.

This module holds the ``rglob`` / archive logic so :mod:`tcm.csv_load`
stays thin and under the 1500-line limit (AGENTS.md).  Archive members are
stored as composite :class:`Path` ``archive.as_posix() + "/" + rel.as_posix()``
(``"/"`` not ``"!"``) — readers split at the archive suffix and delegate to
``meta_finder.utils_sys`` without extraction.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path, PurePosixPath

from utils import log_init

from tcm import _constants, format, paths, policy
from tcm.format_loaded import mod_name

lf = log_init.LoggingStyleAdapter(__name__)

# Reuse canonical archive set — mirrors meta_finder.config.extensions_archive.
_ARCHIVE_EXTS = _constants.ARCHIVE_EXTS


def is_archive_composite(path: Path) -> bool:
    """Return True when *path* contains an archive suffix (``.zip/.7z``) + ``/``."""
    posix = path.as_posix().lower()
    return any(f"{ext}/" in posix for ext in _ARCHIVE_EXTS)


def split_archive_path(path: Path) -> tuple[Path, PurePosixPath] | None:
    """Split composite ``archive/inner`` path at first archive suffix.

    :param path: composite path ``…/archive.zip/inner/file.txt``.
    :return: ``(archive_path, rel_posix)`` or ``None`` when not composite.
    """
    posix = path.as_posix()
    lower = posix.lower()
    for ext in sorted(_ARCHIVE_EXTS):
        needle = ext + "/"
        idx = lower.find(needle)
        if idx != -1:
            archive_str = posix[: idx + len(ext)]
            rel_str = posix[idx + len(ext) + 1 :]
            if rel_str:
                return Path(archive_str), PurePosixPath(rel_str)
    return None


def _strip_at(rel: PurePosixPath) -> PurePosixPath:
    """Remove a leading ``@`` from the final filename component."""
    name = rel.name
    return rel.with_name(name[1:]) if name.startswith("@") and len(name) > 1 else rel


def _matches_rel(ptn: re.Pattern, rel: PurePosixPath) -> bool:
    """Match *ptn* against a relative path (or basename when it has no ``/``)."""
    # A pattern without a separator targets the filename only; otherwise
    # directory names such as ``subdir/`` would satisfy probe prefixes (e.g.
    # ``i.*\.txt`` matching the ``i`` in "subdir").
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
    # H5/NC fallback: a text pattern such as ``i.*\.txt`` also discovers
    # binary members by their stem.
    if rel.suffix.lower() in _constants.EXT_BINARY:
        for v in targets:
            if ptn.search(PurePosixPath(v).with_suffix(".txt").as_posix()):
                return True
    return False


def _entry_rel_to_root(dir_archive: Path, rel: PurePosixPath, root: Path) -> PurePosixPath | None:
    """Relative POSIX path of a ``find_raw_files_recursive`` entry under *root*."""
    try:
        base = Path(dir_archive).resolve()
        if base.is_dir():
            return PurePosixPath((base / rel).relative_to(root).as_posix())
        return PurePosixPath(base.relative_to(root).as_posix() + "/" + rel.as_posix())
    except (OSError, ValueError):
        return None


def search_csv_files_recursive(
    parent: Path,
    ptn: re.Pattern,
    *,
    trigger: Path | str | None = None,
) -> dict[tuple[str, int], list[Path]]:
    """Recursive discovery (text + archive text, H5 when policy allows) grouped by probe.

    Shallow miss fallback: filtered via ``meta_finder.find_device_dirs``
    (``ptn_device_dir_search`` + ``is_valid_device_dir`` + ``ptn_dir_exclude``).
    ``DOC/GRIDDING`` etc. are excluded because they fail the device filter.
    Per valid ``_raw`` enumerates via :func:`meta_finder.file_finder.find_raw_files_recursive`
    (zip+7z via ``utils_sys.gen_from_archive``). No unfiltered ``rglob``.

    :param parent: root directory to search recursively (already resolved).
    :param ptn: compiled regex matched against each entry's path relative to
        *parent* (or its basename when the pattern has no ``/``).
    :param trigger: original user-supplied path for traceability.
    :return: ``{(model, number): [Path, …]}`` grouped, deduped (``@`` wins).
    :raises FileNotFoundError: when no probe files match (includes trigger).
    """
    parent = Path(parent).expanduser().resolve()
    _trigger = trigger if trigger is not None else parent
    if not parent.exists():
        raise FileNotFoundError(f"No input files found matching {parent} (trigger={_trigger})")

    lf.debug("Recursive scan: trigger={} parent={} ptn=/{} /", _trigger, parent, ptn.pattern)
    # Name prefilter is enough when the pattern targets a basename; a pattern
    # with directories must see all entries to match rel.as_posix().
    name_ptn = ptn if "/" not in ptn.pattern else None

    try:
        from meta_finder.file_finder import find_device_dirs, find_raw_files_recursive, is_valid_device_dir
    except Exception as exc:  # pragma: no cover — meta_finder not installed
        raise FileNotFoundError(
            f"No input files found matching {parent} (recursive: meta_finder unavailable: {exc}) from trigger={_trigger}"
        ) from exc

    entries: list[tuple[Path, PurePosixPath]] = []
    # If the input sits inside a ``_raw`` directory (subfolder selected by the
    # user), scope the recursive scan to that subfolder instead of fanning out
    # to the whole ``_raw`` (or to sibling device dirs). The enclosing ``_raw``
    # is the anchor; entries are filtered to the selected relative prefix.
    raw_anc = paths.find_dir_raw(parent) if parent.is_dir() else None
    scoped: Path | None = None
    if raw_anc is not None and raw_anc.resolve() != parent.resolve():
        scoped = parent.resolve().relative_to(raw_anc.resolve())
        all_entries = find_raw_files_recursive(raw_anc, name_ptn)
        _scoped_parts = scoped.parts
        _raw_resolved = raw_anc.resolve()
        entries = []
        for da, rel in all_entries:
            try:
                da_rel = Path(da).resolve().relative_to(_raw_resolved)
            except ValueError:
                continue
            # ``find_raw_files_recursive`` stores the loose file's immediate
            # parent in ``da`` (not the raw root), so scope by the entry's
            # location rather than by ``rel`` (which is just the filename).
            if da_rel.parts[: len(_scoped_parts)] == _scoped_parts:
                entries.append((da, rel))
    elif parent.is_dir() and parent.name.lower() == _constants.RAW_DIR_NAME.lower():
        entries = find_raw_files_recursive(parent, name_ptn)
    else:
        # Cruise root / device parent — filtered device dirs, no unfiltered rglob
        try:
            device_dirs = find_device_dirs(parent)
        except Exception as exc:
            lf.debug("find_device_dirs failed for {}: {}", parent, exc, exc_info=True)
            device_dirs = []
        if device_dirs:
            for dd in device_dirs:
                raw = Path(dd) / _constants.RAW_DIR_NAME
                if raw.is_dir():
                    raw_entries = find_raw_files_recursive(raw, name_ptn)
                    entries.extend(raw_entries)
                    if not raw_entries:
                        lf.info(
                            "Anchor {} has no files matching /{}/ — skip (trigger={})",
                            raw,
                            ptn.pattern,
                            _trigger,
                        )
                else:
                    lf.info("Device dir {} has no _raw — skip (trigger={})", dd, _trigger)
            lf.debug(
                "Cruise-scoped scan via meta_finder: {} device dirs → {} entries (trigger={})",
                len(device_dirs),
                len(entries),
                _trigger,
            )
        elif is_valid_device_dir(parent) and (Path(parent) / _constants.RAW_DIR_NAME).is_dir():
            # Parent itself is a device dir (e.g. ``251201_ABP64@i,t-chain``)
            raw = Path(parent) / _constants.RAW_DIR_NAME
            entries = find_raw_files_recursive(raw, name_ptn)
        else:
            raise FileNotFoundError(
                f"No input files found matching {parent} (recursive, no device dirs) from trigger={_trigger}"
            )
    # Gate H5/NC by effective policy (meta_finder may still return them).
    allowed = policy.effective_data_exts()
    # Keep only allowed data extensions; archives already filtered to text members.
    entries = [(da, rel) for da, rel in entries if rel.suffix.lower() in allowed]
    # Match the pattern against the path relative to the selected root — not
    # just the basename, so composites may target subdirectories.
    matched: list[tuple[Path, PurePosixPath]] = []
    for da, rel in entries:
        if (rel_root := _entry_rel_to_root(da, rel, parent)) is not None and _matches_rel(ptn, rel_root):
            matched.append((da, rel))
    entries = matched
    if not entries:
        raise FileNotFoundError(f"No input files found matching {parent} (recursive) from trigger={_trigger}")

    lf.debug("Recursive scan: {} candidate entries under {} trigger={}", len(entries), parent, _trigger)

    # Build (identity, composite_path, is_corrected) triples
    raw_files: list[tuple[tuple[str, int], Path, bool]] = []
    for dir_archive, rel in entries:
        # Composite path for YAML ``input.path`` — "/" separator, not "!"
        if dir_archive.is_dir():
            composite = dir_archive / rel
        else:
            composite = Path(dir_archive.as_posix() + "/" + rel.as_posix())
        is_corrected = rel.name.startswith("@")
        # probe_from_name handles "@" prefix via [^iw]* consuming it
        identity = format.probe_from_name(rel.stem.lower())
        if identity:
            raw_files.append((identity, composite, is_corrected))
        else:
            lf.debug("Skipping %s — probe_from_name failed for %s", composite, rel.name)

    if not raw_files:
        raise FileNotFoundError(
            f"No input files found matching {parent} (no probe identity) from trigger={_trigger}"
        )

    # Group by identity; per-file pairing via canonical stem (mod_name normalization)
    by_identity: dict[tuple[str, int], list[Path]] = defaultdict(list)
    corr_stems: set[str] = set()
    for _, f, is_corr in raw_files:
        if is_corr:
            # For archive composites, mod_name should see inner filename only
            name_for_mod = split_archive_path(f)[1].name if is_archive_composite(f) else f.name
            _, p = mod_name(name_for_mod, add_prefix="")
            corr_stems.add(p.stem.lower())

    for identity, f, is_corr in raw_files:
        if is_corr:
            by_identity[identity].append(f)
        else:
            name_for_mod = split_archive_path(f)[1].name if is_archive_composite(f) else f.name
            _, p = mod_name(name_for_mod, add_prefix="")
            if p.stem.lower() not in corr_stems:
                by_identity[identity].append(f)

    n_suppressed = sum(1 for _, _, is_corr in raw_files if not is_corr) - sum(
        1
        for ff in by_identity.values()
        for f in ff
        if not (split_archive_path(f)[1].name if is_archive_composite(f) else f.name).startswith("@")
    )
    lf.info(
        "Files for {:d} probe{:s} found ({:d} raw suppressed by corrected counterparts) via recursive scan (trigger={}):\n{:s}",
        len(by_identity),
        "" if len(by_identity) == 1 else "s",
        n_suppressed,
        _trigger,
        "\n".join(
            "{}{}: {}".format(m, n, ", ".join(f.as_posix() for f in ff)) for (m, n), ff in by_identity.items()
        ),
    )
    return dict(by_identity)
