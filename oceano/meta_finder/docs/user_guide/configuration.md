# Configuration Guide

The program uses a dataclass-based configuration system with command-line arguments.
For the exact configuration field spec, see [Configuration Reference](../reference/config_reference.md).
For implementation details, see [CLI Internals](../project_developer_guide/CLI.md).

## Key configuration parameters

- [`top_search_dirs`](../reference/config_reference.md#top_search_dirs): List of directories to search for cruise data (hardcoded default usually is not what you want: specify explicitly or override with `--input-dirs`)
- [`input_dirs`](../reference/config_reference.md#input_dirs): Specifies cruise/device directories to process, overriding `top_search_dirs` (default: None). Useful for debugging specific cruise directories.
- [`create_info_files`](../reference/config_reference.md#create_info_files): Whether to create or update `info_devices@meta_finder.yaml` files (default: False)
- [`from_data`](../reference/config_reference.md#from_data): Whether to extract metadata from data files. When True, extracts metadata (time ranges, device info, etc.) from data files and combines with existing metadata. When False, only uses metadata from existing metadata files (default: True)
- [`extract_hdf5_times`](../reference/config_reference.md#extract_hdf5_times): Whether to extract time metadata from binary files following the category priority (when text_output files are not available). The historical flag name covers HDF5, MAT, and NC sources (default: True)
- [`extract_hdf5_coef_dates`](../reference/config_reference.md#extract_hdf5_coef_dates): Whether to extract coefficient dates from binary files (default: False)
- Binary metadata needs the optional `h5py` backend. `pytables` is only the fallback for old HDF5/MAT datetime/index layouts; NC never uses PyTables. Without either backend, binary discovery is skipped.
- [`max_burst_time_detection`](../reference/config_reference.md#max_burst_time_detection): Maximum time in seconds for burst detection analysis (default: 10800 = 3 hours). The code reads lines 1 and 20 to calculate time interval, then computes how many lines are needed to cover this time span.
- [`default_text_file_averaging`](../reference/config_reference.md#default_text_file_averaging): Default averaging value for text files that don't specify averaging (default: 2.0001 seconds to treat them lower priority files for extracting time than files with, usually sufficient, 2s averaging)

## Pattern and discovery parameters

- [`ptn_dir_exclude`](../reference/config_reference.md#ptn_dir_exclude): Regex patterns for directories and HDF5 files skipped during processing (default: `[".*-(?:\\.|$)", "^bad$", "^test[^.]*$"]`)
- [`device_dir_pattern`](../reference/config_reference.md#device_dir_pattern): Composite regex for identifying standard device directories, built from `ptn_device_dir_keywords` and `ptn_device_dir_sep`
- Pattern building blocks and GPX filtering: [`ptn_device_dir_keywords`](../reference/config_reference.md#ptn_device_dir_keywords), [`ptn_device_dir_sep`](../reference/config_reference.md#ptn_device_dir_sep), [`ptn_device_type`](../reference/config_reference.md#ptn_device_type), [`ptn_device_model`](../reference/config_reference.md#ptn_device_model), [`ptn_device_num`](../reference/config_reference.md#ptn_device_num), [`ptn_devices_groups_part`](../reference/config_reference.md#ptn_devices_groups_part), [`ptn_search_gpx`](../reference/config_reference.md#ptn_search_gpx)

## Other configuration parameters

- [`output_dir`](../reference/config_reference.md#output_dir): Output directory for generated files (default: None, which uses the "meta" directory relative to the current working directory)
- [`raw_hdf5_cols`](../reference/config_reference.md#raw_hdf5_cols): Set of columns to trigger extraction of corresponding info from raw binary files (from `_raw/*.h5`, `_raw/*.hdf5`, `_raw/*.mat`, and `_raw/*.nc`). The historical field name covers binary sources. Options include "coef_date" and "raw_date_range" (default: `{"coef_date", "raw_date_range"}`)
- [`logging_level`](../reference/config_reference.md#logging_level): Global logging level setting. Can be specified as a string (DEBUG, INFO, WARNING, ERROR, CRITICAL) or numeric values (default: INFO, which is 20)
- [`output_format`](../reference/config_reference.md#output_format): Output formats to generate (default: `["tsv"]`)
- [`overwrite_bad_devs_in_info_files`](../reference/config_reference.md#overwrite_bad_devs_in_info_files): Controls selective updating of individual device entries in info files: only devices with all empty values ("?", "-", or "") get updated with new information, while preserving existing non-placeholder values; preserves the order of devices in `info_devices@meta_finder.yaml` during updates (default: True)
- [`cache_files_number`](../reference/config_reference.md#cache_files_number): Cache configuration for file reading to minimize redundant file access (default: 2000)
- [`temp_dir`](../reference/config_reference.md#temp_dir): Temporary directory settings. If not specified, defaults to `src/meta_finder/temp` (default: None)
- Extension sets: [`extensions_text`](../reference/config_reference.md#extensions_text), [`extensions_archive`](../reference/config_reference.md#extensions_archive), [`extensions_hdf5`](../reference/config_reference.md#extensions_hdf5), [`extensions_nc`](../reference/config_reference.md#extensions_nc), [`extensions_binary`](../reference/config_reference.md#extensions_binary)

All configuration parameters can be set via command-line arguments, with optional support for loading from a JSON config file using the `--config` option.

## Two-Run Requirement

When processing cruise directories for the first time (or when `info_devices@meta_finder.yaml` files don't exist), the program performs device discovery from data files and creates YAML files with placeholder values. However, **time data extraction only occurs for devices that are already listed in existing YAML metadata files** to review and manually edit device lists before time extraction.

This means you typically need to run the program **twice**:

1. **First run** (with `--create-info-files --no-from-data`):
   - Discovers all devices from data files (text_output, _raw, HDF5)
   - Creates `info_devices@meta_finder.yaml` files with all discovered devices
   - Devices have placeholder values ("?") for time fields

2. **Second run** (with `--create-info-files`):
   - Reads existing `info_devices@meta_finder.yaml` files
   - Extracts time data from data files for devices listed in YAML
   - Updates devices with actual time ranges (time_st, time_en, burst_dt, bursts_t)
   - Preserves all other metadata from the first run

## See also

- [CLI Guide](cli.md)
- [Input / Output Guide](input_output.md)
- [Processing Guide](processing.md)
- [Configuration Reference](../reference/config_reference.md) — exact config field spec
filePath">
C:\Work\Python\AB_SIO_RAS\h5toGrid\oceano\meta_finder\docs\user_guide\configuration.md