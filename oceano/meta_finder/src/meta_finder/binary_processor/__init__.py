"""Binary (HDF5/MAT/NC) metadata processing package."""

from ._backends import H5PY_AVAILABLE
from .discovery import (
    _is_excluded_by_dir_patterns,
    _is_valid_hdf5_file,
    _categorize_hdf5_file,
    _iter_hdf5_search_directories,
    find_binary_files,
    extract_averaging_seconds_from_group,
    get_binary_type_and_priority,
)
from .reader import (
    list_root_groups,
    extract_time_range_from_h5py_table,
)
from .pytables_fallback import _extract_time_range_from_table_path
from .timestamps import (
    to_datetime_str,
    _convert_timestamps,
    _convert_single_timestamp,
    _convert_numeric_timestamp_fallback,
    _convert_nanosecond_timestamp,
    _convert_numpy_datetime,
    _convert_matlab_serial_date,
    _validate_and_format_date,
)
from .devices import (
    extract_devices_from_binary_groups,
    extract_device_ids_from_binary_table_columns,
)
from .time_ranges import (
    extract_time_range_from_binary_table,
    extract_time_ranges_from_binary_combined,
    extract_time_range_from_binary_index,
    add_device_result,
)
from .coef import (
    extract_coef_date_from_binary,
    extract_coef_dates_from_raw_binary_files,
)
from .metadata import (
    extract_metadata_from_binary,
    extract_raw_binary_metadata,
    _process_proc_binary_file,
    _process_standard_binary_file,
)

# Backward-compatible aliases (old names)
find_hdf5_files = find_binary_files
extract_time_range_from_hdf5_table = extract_time_range_from_binary_table
extract_time_ranges_from_hdf5_combined = extract_time_ranges_from_binary_combined
extract_time_range_from_hdf5_index = extract_time_range_from_binary_index
extract_metadata_from_hdf5 = extract_metadata_from_binary
extract_raw_hdf5_metadata = extract_raw_binary_metadata
extract_coef_date_from_hdf5 = extract_coef_date_from_binary
extract_coef_dates_from_raw_hdf5_files = extract_coef_dates_from_raw_binary_files
extract_averaging_seconds_from_h5group = extract_averaging_seconds_from_group
extract_devices_from_hdf5_groups = extract_devices_from_binary_groups
extract_device_ids_from_hdf5_table_columns = extract_device_ids_from_binary_table_columns

extract_all_coef_dates_from_hdf5_files = extract_coef_dates_from_raw_binary_files
