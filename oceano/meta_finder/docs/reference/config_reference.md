# Configuration Reference

Authoritative spec for all configuration fields. Defined in [`config.py`](../../src/meta_finder/config.py) (`Config` dataclass).

## `top_search_dirs`

List of directories to search for cruise data.

- **Type:** `tuple[Path, ...]`
- **Default:** hardcoded paths (usually not what you want — specify explicitly or use `--input-dirs`)
- **CLI:** `--top-search-dirs`

## `input_dirs`

Specific cruise/device directories to process, overriding `top_search_dirs`.

- **Type:** `Optional[List[Path]]`
- **Default:** `None`
- **CLI:** `--input-dirs`

When set, the listed directories are treated as cruise/device directories instead of
searching `top_search_dirs`.

## `create_info_files`

Whether to create or update `info_devices@meta_finder.yaml` files.

- **Type:** `bool`
- **Default:** `False`
- **CLI:** `--create-info-files` / `--no-create-info-files`

When True, the program scans cruise directories for device subdirectories, discovers devices from text_output files, _raw directories, or HDF5 files, and creates/updates `info_devices@meta_finder.yaml` with default "?" values for missing metadata.

## `from_data`

Whether to extract metadata from data files.

- **Type:** `bool`
- **Default:** `True`
- **CLI:** `--from-data` / `--no-from-data`

When True, extracts metadata (time ranges, device info, etc.) from data files and combines with existing info-file metadata. When False, only uses metadata from existing info-files without extracting from data files.

## `extract_hdf5_times`

Whether to extract time metadata from binary files following the category priority.

- **Type:** `bool`
- **Default:** `True`
- **CLI:** `--extract-hdf5-times`

The historical flag name covers HDF5, MAT, and NC sources. When text_output
files are not available, category order is used; NC outranks H5/MAT within the
same category.

Binary metadata requires the optional `h5py` backend. `pytables` is only the
fallback for legacy HDF5/MAT datetime/index layouts; NC never uses PyTables.
Without either backend the setting is ignored and binary discovery is skipped.

## `extract_hdf5_coef_dates`

Whether to extract coefficient dates from binary files.

- **Type:** `bool`
- **Default:** `False`
- **CLI:** `--extract-hdf5-coef-dates`

The historical flag name covers HDF5, MAT, and NC sources.

## `max_burst_time_detection`

Maximum time in seconds for burst detection analysis.

- **Type:** `int`
- **Default:** `10800` (3 hours)
- **CLI:** `--max-burst-time-detection`

The code reads lines 1 and 20 to calculate time interval, then computes how many lines are needed to cover this time span.

## `default_text_file_averaging`

Default averaging value for text files that don't specify averaging.

- **Type:** `float`
- **Default:** `2.0001`
- **CLI:** `--default-text-file-averaging`

Files without averaging information in their names are treated as having this value, allowing them to be sorted normally. The value 2.0001 is slightly lower priority than 2s files.

## `ptn_dir_exclude`

Regex patterns for directories and HDF5 files that are skipped during processing.

- **Type:** `list[str]`
- **Default:** `[r".*-(?:\.|$)", "^bad$", "^test[^.]*$"]`
- **CLI:** `--ptn-dir-exclude`

Entries matching any pattern are skipped.

## `device_dir_pattern`

Composite regex for identifying standard device directories. This is a derived
pattern, not a standalone config field; it is built in `Config.__post_init__`
from `ptn_device_dir_keywords` and `ptn_device_dir_sep`.

- **Type:** `str`
- **Default:** compiled from `ptn_device_dir_keywords` and `ptn_device_dir_sep`
- **CLI:** none; customize `--ptn-device-dir-keywords` and `--ptn-device-dir-sep`

Matches device keywords (`inclinometer`, `incl`, `tcm`, `wavegauge`, `wave_gauge`, `pres`, `@i[0-9]`) or device types (`i`, `w`, `incl`, `wg`) after separators (`_`, `@`, `#`, digits, `-`). Device types require comma, semicolon, or end-of-string anchor.

## `ptn_device_dir_keywords`

Device-directory keyword regex used to find device directories within cruise
directories and to select GPX files with such keywords.

- **Type:** `str`
- **Default:** `r"inclinometers?|incl|tcm|wave_?gau?ges?|pressure|pres|@i[0-9]?"`
- **CLI:** `--ptn-device-dir-keywords`

## `ptn_device_dir_sep`

Separator regex before device names in device directories.

- **Type:** `str`
- **Default:** `r"(?:[_+-]?[@#]|^_)"`
- **CLI:** `--ptn-device-dir-sep`

The code also searches directories that begin directly with a device name without
a separator.

## `ptn_device_type`

Regex for matching the device type only, without model or number.

- **Type:** `str`
- **Default:** `data_layout.device_ids.device_type_pattern`
- **CLI:** `--ptn-device-type`

Matches patterns such as `i`, `w`, `incl`, `wg`. Used as a building block for
other device patterns.

## `ptn_device_model`

Regex for matching an optional device-model suffix.

- **Type:** `str`
- **Default:** `data_layout.device_ids.device_model_pattern`
- **CLI:** `--ptn-device-model`

Matches `b` (bottom), `p` (pressure), or an empty string. Used as a building
block for other device patterns.

## `ptn_device_num`

Regex for matching a device number.

- **Type:** `str`
- **Default:** `data_layout.device_ids.device_num_pattern`
- **CLI:** `--ptn-device-num`

Matches one or more digits. Used as a building block for other device patterns.

## `ptn_devices_groups_part`

Flexible regex for matching device IDs in text-output filenames.

- **Type:** `str`
- **Default:** constructed in `Config.__post_init__` from the type/model/number building blocks
- **CLI:** `--ptn-devices-groups-part`

Handles single devices, comma-separated lists, ranges, and complex patterns
including multiple device types (for example `i3,5,9,w1-6`).

## `ptn_search_gpx`

Pattern for filtering GPX navigation files.

- **Type:** `str`
- **Default:** `""` (uses `ptn_device_id`, so all matching GPX files are preferred)
- **CLI:** `--ptn-search-gpx`

If empty, all GPX files are included. If set, only GPX files matching the
pattern are included.

## `output_format`

Output formats to generate.

- **Type:** `List[str]`
- **Default:** `["tsv"]`
- **CLI:** `--output-format`

## `output_dir`

Output directory for generated files.

- **Type:** `Optional[Path]`
- **Default:** `None` (uses "meta" directory relative to the current working directory)
- **CLI:** `--output-dir`

## `overwrite_bad_devs_in_info_files`

Controls selective updating of individual device entries in info files.

- **Type:** `bool`
- **Default:** `True`
- **CLI:** `--overwrite-bad-devs-in-info-files`

Only devices with all empty values ("?", "-", or "") get updated with new information, while preserving existing non-placeholder values and device order.

## `raw_hdf5_cols`

Set of columns to trigger extraction of corresponding info from raw binary files.

- **Type:** `set`
- **Default:** `{"coef_date", "raw_date_range"}`
- **CLI:** `--raw-hdf5-cols`

Options: "coef_date", "raw_date_range". The historical field name covers
HDF5, MAT, and NC files under `_raw/`.

## `extensions_text`

Supported text data-file extensions.

- **Type:** `set`
- **Default:** `set(data_layout.constants.text_exts)`
- **CLI:** `--extensions-text`

## `extensions_archive`

Archive suffix hints. Any other file that is not a known data type is probed by content through the available backends (libarchive, py7zr), so 7z/rar/tar/… work without being listed here.

- **Type:** `set`
- **Default:** `set(data_layout.constants.archive_exts)`
- **CLI:** `--extensions-archive`

## `extensions_hdf5`

Supported HDF5/MAT extensions.

- **Type:** `set`
- **Default:** `set(data_layout.constants.hdf5_exts)`
- **CLI:** `--extensions-hdf5`

## `extensions_nc`

Supported NC extensions.

- **Type:** `set`
- **Default:** `set(data_layout.constants.nc_exts)`
- **CLI:** `--extensions-nc`

## `extensions_binary`

Computed union of `extensions_hdf5` and `extensions_nc`.

- **Type:** `set`
- **Default:** `extensions_hdf5 | extensions_nc`
- **CLI:** none

Canonical values live in
[Binary extensions and TCM DB suffixes](../../../../shared/data_layout/docs/layout.md#binary-extensions-and-tcm-db-suffixes).

## `logging_level`

Global logging level setting.

- **Type:** `Union[str, int]`
- **Default:** `INFO` (20)
- **CLI:** `--logging-level`

Can be specified as a string (DEBUG, INFO, WARNING, ERROR, CRITICAL) or numeric value.

## `cache_files_number`

Cache configuration for file reading to minimize redundant file access.

- **Type:** `int`
- **Default:** `2000`
- **CLI:** `--cache-files-number`

## `temp_dir`

Temporary directory settings.

- **Type:** `Optional[Path]`
- **Default:** `None` (defaults to `src/meta_finder/temp`)
- **CLI:** `--temp-dir`

## Metadata file fields

The metadata file fields and their array indices are defined in [`io_info_files.py`](../../src/meta_finder/io_info_files.py) (`info_devices_field_names_extended`). See [Array element order](io_formats.md#array-element-order) in the Input / Output Format Specification for the full field table.

## See also

- [Configuration Guide](../user_guide/configuration.md)
- [Input / Output Format Specification](io_formats.md)
filePath">
C:\Work\Python\AB_SIO_RAS\h5toGrid\oceano\meta_finder\docs\reference\config_reference.md