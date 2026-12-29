"""Diagnose why a user-supplied input path yields no TCM data.

Pure (no GUI): the GUI worker and the CLI pipeline share the same English
wording, so a failure reads identically in both; the GUI adds its localized
stage prefix and hides the exception type for
:class:`utils.errors.UserInputError`.

Only provable causes are reported.  When nothing specific can be said
(``None``), the caller keeps the discovery message, which already states the
scanned root, the name pattern and the allowed extensions.  The ``_raw``
anchor is deliberately never blamed: :func:`tcm.paths.find_dir_raw_absolute`
always resolves an anchor (nearest ``_raw`` or the fallback directory), so
"not under _raw" is not a truthful refusal reason.
"""

from __future__ import annotations

from pathlib import Path

from data_layout import archive_paths as layout_ap
from data_layout import constants as dlc
from meta_finder import utils_sys

from tcm import _constants, format, policy

# Processed-output name fragments (``*.proc.nc``, ``*.proc_Avg.nc``,
# ``*.proc_noAvg.nc``, legacy ``*.proc.h5``): pipeline products, never raw
# sources.  ``.raw.nc`` (the raw archive) stays a valid input.
_PROCESSED_SUFFIXES = frozenset(
    f".{sfx}".lower()
    for sfx in (dlc.TCM_DB_SUFFIX_PROC, dlc.TCM_DB_SUFFIX_PROC_AVG, dlc.TCM_DB_SUFFIX_PROC_NOAVG)
)

_TEXT_EXTS = ", ".join(sorted(_constants.EXT_CSV))


def _processed_marker(p: Path) -> str | None:
    """Processed-output suffix present in *p*'s name (``.proc`` family), if any."""
    return next((s for s in map(str.lower, p.suffixes) if s in _PROCESSED_SUFFIXES), None)


def check_unsupported(path: str | Path) -> str | None:
    """Immediate binary precheck: an NC/HDF5 input this build cannot read at all.

    Only the I/O policy gate qualifies: without HDF5 libraries (or with
    ``control.execution.use_h5=off``) nothing can open the file, so failing before any
    scan is always right.  Processed outputs are *not* refused here — combine
    flows legitimately consume ``.proc_noAvg.nc`` / ``.proc_Avg.nc`` as inputs.

    :param path: user-supplied input path (file, directory or pattern root).
    :return: English one-line reason, or ``None`` when the input may proceed.
    """
    p = Path(path).expanduser()
    # Only a real file can be an NC/HDF5 input: directories and name patterns
    # keep their suffix but are resolved by discovery instead.
    if not p.is_file() or p.suffix.lower() not in _constants.EXT_BINARY:
        return None
    if (pol := policy.io()).h5:
        return None
    return (
        f"NC/HDF5 input is not supported here ({pol.reason}): {p.name} — "
        f"this build handles text ({_TEXT_EXTS}) and archives with it"
    )


def explain(path: str | Path, *, pattern: str = "") -> str | None:
    """Best provable reason *path* yields no TCM data.

    :param path: concrete input the user pointed at (file, archive member or
        directory).
    :param pattern: relative name pattern used by discovery, quoted for
        archive hints (``<default>`` when empty).
    :return: English one-line reason, or ``None`` when nothing specific is
        provable and the caller should keep the discovery message.
    """
    p = Path(path).expanduser()
    # Archive member path: the member is not a filesystem file, so existence
    # splits at the archive boundary instead of ``p.exists()``.
    if (split := layout_ap.split_archive_path(p)) is not None:
        dir_archive, rel = split
        if not dir_archive.exists():
            return f"archive not found: {dir_archive}"
        return f"archive member not found or unreadable: {rel.as_posix()} in {dir_archive.name}"
    if not p.exists():
        return f"path does not exist: {p}"
    if not p.is_file():
        return None  # a directory miss is fully described by the discovery message
    if (reason := check_unsupported(p)) is not None:
        return reason
    suffix = p.suffix.lower()
    has_identity = format.probe_from_name(p.stem.lower()) is not None
    if suffix in _constants.EXT_BINARY:
        if (marker := _processed_marker(p)) is not None:
            return (
                f"processed output ({marker}), not a raw input: {p.name} — "
                f"use its source data or the *.{dlc.TCM_DB_SUFFIX_RAW}.nc archive"
            )
        return None if has_identity else f"no probe identity in the name (expected i<number>): {p.name}"
    if suffix in _constants.EXT_CSV:
        return None if has_identity else f"text data file without probe identity in the name: {p.name}"
    if utils_sys.looks_text(p):
        return (
            f"text file of unknown type, not a TCM data file: {p.name} (configs are opened via a .yaml path)"
        )
    if utils_sys.is_archive(p):
        return f"archive is readable but holds no probe data matching /{pattern or '<default>'}/: {p.name}"
    return (
        f"unknown type '{suffix or '<none>'}': {p.name} is not a known text data file and no "
        f"archive backend could open it (libarchive: {utils_sys.HAS_LIBARCHIVE}, "
        f"py7zr: {utils_sys.py7zr is not None})"
    )
