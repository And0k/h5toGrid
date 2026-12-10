# Testing the meta_finder Suites

Suite layout, conftest contracts, and per-area workflow coverage.
Companion pages: [CLI Internals](CLI.md) (pipeline under test) ·
[Discovery and instrument registry](discovery_and_instruments.md) (shared scanner/name parser).

Run from the repository root:

```powershell
pixi run -e default python -m pytest oceano/meta_finder/tests -q
```

meta_finder has one suite directory (`oceano/meta_finder/tests/`) and no suite
markers: select the owning file or a keyword instead of a marker. Only
`test_*.py` is collected; the `debug_*`, `demo_*`, `verify_*`, `check_*` scripts
beside them are manual scratch tools.

## Test suites

### Discovery, naming and file finding

- Shallow/recursive/archive discovery → `test_discovery.py`, `test_nested_archive_discovery.py`
- Directory filtering → `test_excluded_dirs.py`, `test_excluded_dirs_integration.py`
- File finder fixes → `test_file_finder_fix.py`, `test_file_finder_gpx_filtering.py`
- Device extraction → `test_device_extraction.py`, `test_device_extraction_from_nested_subdirs.py`,
  `test_text_output_subdirectory_device_extraction.py`, `test_subdirectory_device_fallback.py`,
  `test_subdirectory_pre_extraction.py`, `test_skip_invalid_filenames.py`
- Name parsing/normalization → `test_parse_filename_patterns.py`, `test_device_id_normalization_fix.py`,
  `test_duplicate_device_id_fix.py`, `test_duplicate_device_id_fix_simple.py`,
  `test_setup_name_at_comment_separator.py`, `test_process_info_device_file_with_star.py`,
  `test_extract_cruise_name.py`, `test_instruments_tcm_naming.py`
- Pattern interpretation → `test_pattern.py`, `test_pattern_strict_relaxed_split.py`

### Text reading and time extraction

- Unified edge reader → `test_extract_time_info_unified.py`
- Split-by-time file groups → `test_split_files_processing.py`, `test_split_files_archive_processing.py`
- First/last selection mask → `test_dated_pattern_filter.py`
- Combined files → `test_combined_file_processing.py`
- Row parsing → `test_datetime_parsing_iso8601_tz.py`, `test_raw_file_no_header.py`,
  `test_line_numbers.py`, `test_line_number_issue_reproduction.py`
- Burst detection → `test_averaging_logic.py`, `test_burst_detection_edge_cases.py`
- Shared CSV edges → `test_shared_edges.py`
- Bad inputs → `test_none_type_iterable_error.py`

### Binary metadata (HDF5/MAT/NC)

- Readers and priority → `test_binary_processor_nc.py`, `test_binary_processor_h5py.py`,
  `test_binary_processor_timestamps.py`
- Time/coef extraction → `test_hdf5_date_extraction.py`, `test_hdf5_coef_date_extraction.py`,
  `test_hdf5_coef_date_string_fix.py`, `test_hdf5_timestamp_conversion_issue.py`
- Fallback and skip logic → `test_hdf5_fallback.py`, `test_hdf5_fallback_time_metadata.py`,
  `test_hdf5_skip_logic.py`, `test_hdf5_exclusion.py`
- Integration → `test_hdf5_raw_metadata_integration.py`, `test_hdf5_file_discovery_for_sorting.py`,
  `test_json_metadata_preservation_with_hdf5_extraction.py`, `test_hdf5_real_files.py` (real data)

### Metadata files and multiple intervals

- JSON/YAML metadata reading → `test_extract_metadata_from_json_to_dict.py`,
  `test_metadata_extractor_json_meta_list_to_dict.py`, `test_metadata_file_search_priority.py`
- Intervals → `test_multiple_intervals_handling.py`, `test_simplified_intervals.py`,
  `test_yaml_intervals_fix.py`, `test_yaml_underscore_suffix_grouping.py`
- Preservation and writing → `test_yaml_content_preservation.py`, `test_yaml_order_preservation.py`,
  `test_yaml_writing.py`, `test_yaml_metadata_in_tsv_outputs.py`

### Collection pipeline and output

- Orchestration → `test_collect_new_implementation.py`, `test_collect_main_command_output_generation.py`,
  `test_full_pipeline.py`, `test_data_processor_full_pipeline_combined_comments.py`
- Path sorting → `test_data_path_sorting_consistency.py`, `test_sort_archive_vs_directory_averaging.py`,
  `test_data_paths_structure_fix.py`
- Comments and info files → `test_concatenate_additional_comments.py`, `test_create_info_files_unit.py`
- TSV writers → `test_file_writer_write_metadata_table_cruise_name.py`,
  `test_file_writer_writes_extended_fields.py`

### CLI, help and logging

`test_command_line_args.py`, `test_help_command.py`, `test_interactive_config.py`,
`test_logging_level_conversion.py`, `test_logging_line_numbers.py`,
`test_logging_line_numbers_reproduction.py`, `test_logging_no_side_effects.py`,
`test_enhanced_logging.py`, `test_original_content_logging.py`, `test_list_strip_error.py`.

### Real data

`test_ai55_production.py`, `test_run_real_data_tests_with_log_check.py` need production
datasets and skip when they are absent (see [External-data quarantine](#external-data-quarantine)).

## Conftest contracts

`tests/conftest.py` provides:

- `binary_files` — synthetic HDF5/NC fixtures built by `tests/binary_fixtures.py`
  (compound tables, CF time groups, coef metadata, legacy PyTables tables).
- `test_output_dir` (session) / `temp_test_dir` (per test) — temporary output roots,
  removed at session end; data is synthetic under `tmp_path`.
- `create_test_device_structure` / `create_test_cruise_structure` — reusable
  device/cruise directory trees with `info_devices` files and `text_output`/`_raw`
  subdirectories.

## Oracle ranking

When a test disagrees with the implementation, the contract wins in this order:
`binary_functionality.md`, then the `to_datetime_str` docstring/contract in
`binary_processor/timestamps.py`, then `shared/data_layout/docs/layout.md`.
Change the test only when the code matches the contract; otherwise file the
deviation as a product bug and fix the code.

## External-data quarantine

Tests needing datasets absent from a clean machine (for example
`D:/WorkData/BalticSea`) must `pytest.skip` with the missing path in the reason
and point at their synthetic replacement in `test_binary_processor_*.py`.
Quarantined tests keep their assertions so they still verify behavior wherever
the dataset exists.
