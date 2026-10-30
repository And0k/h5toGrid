"""High-level binary metadata orchestration (category-ordered, NC-aware)."""

import logging
from pathlib import Path
from typing import Any, Dict, List

from data_layout import constants as dlc

from .. import config
from . import coef, devices, discovery, time_ranges

logger = logging.getLogger(__name__)


def _process_proc_binary_file(
    h5_file_path: Path,
    dev_ids_list: List[str],
    extract_time_info: bool,
    device_results: Dict[str, Any],
) -> None:
    """Process legacy combined ``.proc.h5`` files (devices encoded in columns)."""
    try:
        for table_path in devices.iter_table_paths(h5_file_path):
            if table_path.parent.name.startswith("log"):
                continue
            table_device_ids = devices.extract_device_ids_from_binary_table_columns(
                h5_file_path, str(table_path)
            )
            if extract_time_info:
                ids_for_extraction = dev_ids_list or table_device_ids
                combined = time_ranges.extract_time_ranges_from_binary_combined(
                    h5_file_path, str(table_path), ids_for_extraction
                )
                for device_id, device_time_range in combined.items():
                    if device_time_range and (not dev_ids_list or device_id in dev_ids_list):
                        time_ranges.add_device_result(
                            device_results, device_id, h5_file_path, table_path.parent, device_time_range
                        )
            else:
                for device_id in table_device_ids:
                    if not dev_ids_list or device_id in dev_ids_list:
                        time_ranges.add_device_result(
                            device_results, device_id, h5_file_path, table_path.parent, None
                        )
    except Exception as exc:
        logger.error("Error reading combined binary file %s: %s", h5_file_path, exc)


def _process_standard_binary_file(
    h5_file_path: Path,
    category: str,
    dev_ids_list: List[str],
    extract_time_info: bool,
    device_results: Dict[str, Any],
) -> None:
    """Process group-per-device files (all NC plus standard HDF5/MAT)."""
    try:
        for device_id, group_paths in devices.extract_devices_from_binary_groups(h5_file_path).items():
            if dev_ids_list and device_id not in dev_ids_list:
                continue
            for group_path in group_paths:
                time_range = (
                    time_ranges.extract_time_range_from_binary_table(h5_file_path, group_path)
                    if extract_time_info
                    else None
                )
                if extract_time_info and not time_range:
                    continue
                averaging_interval = (
                    discovery.extract_averaging_seconds_from_group(group_path.name)
                    if category == dlc.TCM_DB_SUFFIX_PROC_AVG
                    else None
                )
                time_ranges.add_device_result(
                    device_results, device_id, h5_file_path, group_path, time_range, averaging_interval
                )
            if dev_ids_list and all(device_id in device_results for device_id in dev_ids_list):
                break
    except Exception as exc:
        logger.warning("Error reading binary file %s: %s", h5_file_path, exc)


def extract_metadata_from_binary(
    device_dir: Path, dev_ids: List[str] | None = None, extract_time_info: bool = True
) -> Dict[str, Any]:
    """Extract device paths/time edges from binary files in category order."""
    if not config.extract_hdf5_times:
        return {}
    logger.debug(
        "Trying binary files for %s",
        "time range extraction" if extract_time_info else "device and path discovery",
    )
    files_by_type = discovery.find_binary_files(Path(device_dir))
    logger.debug("Found binary files: %s", files_by_type)
    device_results: Dict[str, Any] = {}
    dev_ids_list = dev_ids or []
    for category, file_paths in files_by_type.items():
        for file_path in file_paths:
            logger.debug("Trying binary file %s for type %s", file_path, category)
            if category == dlc.TCM_DB_SUFFIX_PROC and file_path.suffix.lower() != ".nc":
                _process_proc_binary_file(file_path, dev_ids_list, extract_time_info, device_results)
            else:
                _process_standard_binary_file(
                    file_path, category, dev_ids_list, extract_time_info, device_results
                )
            if dev_ids_list and all(device_id in device_results for device_id in dev_ids_list):
                return device_results
    return device_results


def extract_raw_binary_metadata(
    device_dir: Path, dev_ids: List[str], raw_hdf5_cols: set
) -> Dict[str, Dict[str, str]]:
    """Extract raw-resolution metadata (``proc_noAvg`` and ``raw`` only)."""
    logger.debug("Extracting raw binary metadata %s for devices %s", raw_hdf5_cols, dev_ids)
    files_by_type = discovery.find_binary_files(Path(device_dir))
    logger.debug("Found binary files by type: %s", files_by_type)
    raw_files = files_by_type[dlc.TCM_DB_SUFFIX_PROC_NOAVG]
    raw_files.extend(files_by_type[dlc.TCM_DB_SUFFIX_RAW])
    results = {dev_id: {} for dev_id in dev_ids}
    for dev_id in dev_ids:
        if "coef_date" in raw_hdf5_cols:
            coef_dates = coef.extract_coef_dates_from_raw_binary_files(raw_files, [dev_id])
            if dev_id in coef_dates:
                results[dev_id]["coef_date"] = coef_dates[dev_id]
        if "raw_date_range" in raw_hdf5_cols:
            index_ranges = time_ranges.extract_time_range_from_binary_index(
                {
                    dlc.TCM_DB_SUFFIX_PROC_NOAVG: files_by_type[dlc.TCM_DB_SUFFIX_PROC_NOAVG],
                    dlc.TCM_DB_SUFFIX_RAW: files_by_type[dlc.TCM_DB_SUFFIX_RAW],
                },
                [dev_id],
            )
            if dev_id in index_ranges:
                results[dev_id]["time_raw_st"], results[dev_id]["time_raw_en"] = index_ranges[dev_id]
    return results
