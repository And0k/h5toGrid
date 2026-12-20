"""
High-level data processing orchestration for TCM Metadata Processor.
"""

import logging
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path, PurePath

from . import config
from .binary_processor import get_binary_type_and_priority

logger = logging.getLogger(__name__)

# Historical entry point; classification lives in binary_processor.discovery.
get_h5_type_and_priority = get_binary_type_and_priority


def sort_input_dirs(path):
    stem = path.name.split(".")[0]  # базовое имя без расширения
    suffix = path.suffix
    # Задаем приоритет: папка < .zip < .7z
    priority = {"": 0, ".zip": 1, ".7z": 2}.get(suffix, 0)
    return (stem, priority)


def _is_raw_source(parent_path: Path, rel_path: PurePath) -> bool:
    """Check whether a data source path points to raw (unprocessed) data."""
    return (
        "_raw" in parent_path.parts
        or parent_path.stem.startswith("_raw")
        or parent_path.stem.endswith("_raw")
        or "_raw" in str(rel_path).lower()
    )


def sort_data_paths(paths_meta: dict, devices_needed: set) -> list:
    """Sort data sources by a three-level priority scheme.

    Priority levels (highest to lowest):
      1. **Raw vs processed**: processed data (text_output, .proc.h5) comes before
         raw data (_raw dirs, raw .h5/.mat). This ensures we prefer already
         extracted/processed files over raw instrument dumps.
      2. **Averaging interval**: 2 s bin is optimal for text files. Priority
         decreases with distance from 2 s — both coarser (300 s) and finer (< 2 s)
         bins rank lower. For HDF5 files, averaging ≤ 2 s is treated as equal to
         2 s (high-resolution HDF5 data is as good as 2 s bin). Files without
         explicit averaging use the configured default (2.0001 s).
      3. **Source type**: among files with same raw/processed level and same
         averaging distance, prefer directories > archives > proc HDF5 > raw HDF5.

    After these three levels, ties are broken by:
      4. Specificity (dedicated files beat combined / wildcard files).
      5. Number of devices in filename (fewer is better).
      6. Number of unmatched devices (fewer is better).
    """

    # The optimal bin size — closest to this value wins for text files.
    _OPTIMAL_BIN_S = 2.0

    def sort_key(item):
        (parent_path, rel_path), dataname_metadata = item
        if not isinstance(parent_path, PurePath) or not isinstance(rel_path, PurePath):
            raise ValueError(
                f"(parent_path, rel_path)=({parent_path} {rel_path}) must be of (Path, PureFile) type!"
            )

        # Level 1: raw (True=1) vs processed (False=0). Processed first.
        is_raw = _is_raw_source(parent_path, rel_path)

        # Level 2: averaging interval — distance from optimal 2 s bin
        avg_interval = dataname_metadata.get("averaging_interval", config.default_text_file_averaging)
        if avg_interval is None:
            avg_interval = config.default_text_file_averaging
        try:
            avg_interval = float(avg_interval)
        except (TypeError, ValueError):
            avg_interval = float(config.default_text_file_averaging)

        # Level 3: source type priority (within the same raw/processed level)
        container_suffix = parent_path.suffix.lower()
        is_binary = container_suffix in config.extensions_binary
        if is_binary:
            _, priority = get_binary_type_and_priority(parent_path)
        else:
            if not rel_path.name:
                raise ValueError(
                    f"Empty rel_path is not allowed: dir_path={parent_path}, rel_path={rel_path}"
                )
            if container_suffix and container_suffix not in config.extensions_text:
                # Any extensioned non-text container is an archive (backends decide by content)
                priority = 9 if is_raw else 1  # raw archives lowest; text_output archives above binary
            else:
                priority = 8 if is_raw else 0  # raw dirs low; text_output dirs highest

        # For binary files, averaging ≤ 2 s is equivalent to 2 s (high-res is as good as bin2s).
        # For text files, distance from 2 s in either direction lowers priority.
        if is_binary and avg_interval <= _OPTIMAL_BIN_S:
            avg_distance = 0.0
        else:
            avg_distance = abs(avg_interval - _OPTIMAL_BIN_S)

        filename_devices = set(dataname_metadata.get("devices", []))

        # Level 4: specificity — combined files (wildcards) are lower priority
        is_combined = any(d in filename_devices for d in ("*", "i", "w", "p"))

        # Level 5: number of devices in filename (fewer is better)
        num_devices = len(filename_devices)

        # Level 6: number of unmatched devices (fewer is better)
        unmatched_devices_count = len(filename_devices - devices_needed)

        # binary format rank: NC (0) before H5/MAT (1) within the same category
        binary_format_rank = 0 if container_suffix in config.extensions_nc else 1
        return (
            is_raw,
            avg_distance,
            priority,
            binary_format_rank,
            is_combined,
            num_devices,
            unmatched_devices_count,
        )

    sorted_items = sorted(paths_meta.items(), key=sort_key)
    return sorted_items
