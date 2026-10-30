"""Filesystem discovery for binary (HDF5/MAT/NC) data files."""

from __future__ import annotations

import logging
import re
from pathlib import Path, PurePath
from typing import Dict, List, Optional, Tuple

from data_layout import constants as dlc

from .. import config
from ._backends import H5PY_AVAILABLE
from .pytables_fallback import tables_available

logger = logging.getLogger(__name__)

# Category priority: processed variants before raw. Format rank is applied
# separately by callers, so NC wins within a category without changing the
# processed-before-raw contract.
_CATEGORY_PRIORITY = {
    dlc.TCM_DB_SUFFIX_PROC_NOAVG: 2,
    dlc.TCM_DB_SUFFIX_PROC_AVG: 3,
    dlc.TCM_DB_SUFFIX_PROC: 4,
    dlc.TCM_DB_SUFFIX_RAW: 5,
}
_HDF5_CONTAINERS = frozenset({".h5", ".hdf5"})
_NC_CONTAINERS = frozenset(dlc.nc_exts)
_MAT_CONTAINERS = frozenset({".mat"})
_BINARY_CONTAINERS = _HDF5_CONTAINERS | _NC_CONTAINERS | _MAT_CONTAINERS
_SEARCH_SUBDIRECTORIES = ("h5", "nc")
_CATEGORY_BY_LOWER_NAME = {name.lower(): name for name in _CATEGORY_PRIORITY}


def _is_excluded_by_dir_patterns(name: str) -> bool:
    """Whether *name* matches configured directory/file exclusion patterns."""
    return any(re.search(pattern, name) for pattern in config.ptn_dir_exclude)


def _suffixes(path: PurePath) -> Tuple[str, ...]:
    """Lowercase suffixes for *path* (``PurePath`` accepts strings too)."""
    return tuple(suffix.lower() for suffix in PurePath(path).suffixes)


def _category_from_suffixes(suffixes: Tuple[str, ...]) -> Optional[str]:
    """Innermost recognized TCM category in *suffixes* (``.proc_noAvg`` etc)."""
    return next(
        (
            _CATEGORY_BY_LOWER_NAME[suffix[1:].lower()]
            for suffix in reversed(suffixes[:-1])
            if suffix[1:].lower() in _CATEGORY_BY_LOWER_NAME
        ),
        None,
    )


def get_binary_type_and_priority(file_path: Path | PurePath | str) -> Tuple[str, int]:
    """Classify a binary path as ``(category, category-priority)``.

    ``.h5``/``.hdf5`` and ``.nc`` share categories; ``.mat`` is always raw.
    A binary container without a recognized category is raw, whether it lives
    under ``_raw`` or has a ``.raw`` stem. Category priority is format-neutral;
    callers add an NC-before-H5 rank inside the same category.
    """
    path, suffixes = PurePath(file_path), _suffixes(PurePath(file_path))
    if not suffixes or suffixes[-1] not in _BINARY_CONTAINERS:
        raise ValueError(f"File is not a binary file: {file_path}")
    if category := _category_from_suffixes(suffixes):
        return category, _CATEGORY_PRIORITY[category]
    if suffixes[-1] in _MAT_CONTAINERS:
        return dlc.TCM_DB_SUFFIX_RAW, 6
    return dlc.TCM_DB_SUFFIX_RAW, _CATEGORY_PRIORITY[dlc.TCM_DB_SUFFIX_RAW]


def _is_valid_hdf5_file(
    file_path: Path,
    bad_stem_ends: Tuple[str, ...] = ("not_sorted", "-", "~", "psd"),
    bad_string: str = "копия",
) -> bool:
    """Whether *file_path* is a supported, non-excluded binary data file."""
    return (
        file_path.is_file()
        and file_path.suffix.lower() in config.extensions_binary
        and not file_path.stem.lower().endswith(bad_stem_ends)
        and bad_string not in file_path.name
        and not _is_excluded_by_dir_patterns(file_path.name)
    )


def _categorize_hdf5_file(file_path: Path) -> Optional[str]:
    """Map a binary filename to ``proc_noAvg``/``proc_Avg``/``proc``/``raw``."""
    return (
        category
        if (suffixes := _suffixes(file_path))
        and suffixes[-1] in _BINARY_CONTAINERS
        and (category := _category_from_suffixes(suffixes) or dlc.TCM_DB_SUFFIX_RAW)
        else None
    )


def _iter_hdf5_search_directories(device_dir: Path):
    """Yield ``(directory, treat_everything_as_raw)`` binary search roots."""
    yield device_dir, False
    if not device_dir.is_dir():
        return
    subdir_pattern = re.compile(rf"\b(?:{'|'.join(_SEARCH_SUBDIRECTORIES)})\b", re.IGNORECASE)
    for entry in sorted(device_dir.iterdir(), key=lambda candidate: candidate.name.lower()):
        if not entry.is_dir() or _is_excluded_by_dir_patterns(entry.name):
            continue
        if entry.name == dlc.raw_dir:
            yield entry, True
            yield from (
                (subentry, True)
                for subentry in sorted(entry.iterdir(), key=lambda candidate: candidate.name.lower())
                if subentry.is_dir()
                and not _is_excluded_by_dir_patterns(subentry.name)
                and subdir_pattern.search(subentry.name)
            )
        elif subdir_pattern.search(entry.name):
            yield entry, False


def category_priority(category: str) -> int:
    """Category priority (lower wins); unknown categories sort after raw."""
    return _CATEGORY_PRIORITY.get(category, max(_CATEGORY_PRIORITY.values()) + 1)


def format_rank(path: Path) -> int:
    """NC before H5/MAT within one category (category priority dominates)."""
    return 0 if path.suffix.lower() in config.extensions_nc else 1


def find_binary_files(device_dir: Path) -> Dict[str, List[Path]]:
    """Find binary files grouped by TCM category in priority order.

    ``_raw`` contents are always raw; elsewhere the filename decides. Each
    category list is deterministically ordered with NC before H5/MAT.
    """
    result: Dict[str, List[Path]] = {
        dlc.TCM_DB_SUFFIX_PROC_NOAVG: [],
        dlc.TCM_DB_SUFFIX_PROC_AVG: [],
        dlc.TCM_DB_SUFFIX_PROC: [],
        dlc.TCM_DB_SUFFIX_RAW: [],
    }
    if not H5PY_AVAILABLE and not tables_available():
        logger.debug("No binary backend available — skipping binary discovery in %s", device_dir)
        return result
    for search_dir, is_raw_dir in _iter_hdf5_search_directories(device_dir):
        if not search_dir.is_dir():
            continue
        for file_path in sorted(search_dir.iterdir(), key=lambda candidate: candidate.name.lower()):
            if not _is_valid_hdf5_file(file_path):
                continue
            category = dlc.TCM_DB_SUFFIX_RAW if is_raw_dir else _categorize_hdf5_file(file_path)
            if category:
                result[category].append(file_path)
    return {
        category: sorted(paths, key=lambda path: (format_rank(path), path.name.lower()))
        for category, paths in result.items()
    }


def extract_averaging_seconds_from_group(h5group: str) -> Optional[int]:
    """Extract ``bin{N}s`` averaging seconds from a group/table name."""
    return (
        int(seconds)
        if (match := re.search(r"bin(\d+)", h5group, re.IGNORECASE)) and (seconds := match.group(1))
        else None
    )


# Compatibility aliases for the pre-split private helper names.
_is_valid_binary_file = _is_valid_hdf5_file
_categorize_binary_file = _categorize_hdf5_file
_iter_binary_search_directories = _iter_hdf5_search_directories
get_h5_type_and_priority = get_binary_type_and_priority
