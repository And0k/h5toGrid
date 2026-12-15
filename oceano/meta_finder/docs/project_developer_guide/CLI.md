# CLI Internals

## Module Architecture

```text
src/meta_finder/
├── __init__.py
├── config.py              ← Configuration settings, CLI arguments, constants
├── collect.py             ← Main application entry point, process_all_metadata()
├── discovery.py           ← Shallow-first + recursive data-file discovery
├── file_finder.py         ← File discovery in directory structures
├── metadata_extractor.py  ← Metadata extraction from YAML/JSON and GPX files
├── data_processor.py      ← High-level data processing orchestration
├── data_proc_funcs.py     ← Specific file processing functions (time extraction)
├── probe.py               ← Staged read-once probe contract for Scan/UI
├── file_writer.py         ← Output file generation (TSV)
├── binary_processor/      ← HDF5/MAT/NC metadata extraction
│   ├── discovery.py         ← Extension/category rules and ranking
│   ├── reader.py            ← h5py primary reader
│   ├── pytables_fallback.py ← Legacy HDF5/MAT fallback
│   ├── timestamps.py        ← CF/legacy timestamp conversion
│   ├── devices.py           ← Device IDs from groups/columns
│   ├── time_ranges.py       ← Group/combined time edges
│   ├── coef.py              ← Coef-date candidates
│   └── metadata.py          ← Category-ordered orchestration
├── instruments/           ← Instrument registry (tcm.py = canonical TCM spec)
├── io_info_files.py       ← YAML/JSON info file I/O
├── parse_data_file_name.py ← Filename parsing and device ID normalization
├── parse_cruise_dir_name.py ← Cruise directory name parsing and dataset naming
├── create_info_files.py   ← info_devices@meta_finder.yaml creation/updating
├── similarity.py          ← vendored hierarchical folder-name similarity (no external deps)
├── post_processing/       ← formally integrated utilities (shipped in wheel)
│   ├── path_checker.py      ← TSV path availability + renamed-folder mapping
│   ├── path_checker_main.py ← `check-paths` CLI (`python -m meta_finder.post_processing.path_checker_main`)
│   └── check_device_dirs.py ← device-dir availability report + symlink hierarchy (`check-device-dirs`)
├── utils_sys.py           ← System-level utilities for archive processing
└── README.md              ← Package pointer to docs/
```

## Entry point

`collect.py` — main entry point using `argparse` for CLI parsing.

### CLI

```bash
# Process all cruise directories
pixi run collect

# Process specific cruise/device directories
pixi run collect --input-dirs "B:/Cruises/BalticSea/250415_ABP60"

# Create/update info_devices@meta_finder.yaml files
pixi run collect --create-info-files --no-from-data

# Extract time metadata from data files
pixi run collect --create-info-files

# Interactive mode
pixi run collect --interactive
```

### Flow

1. `config.get_config()` → `main(**kwargs)`
2. `main()` workflow:
   - `file_finder.discover_device_dirs()`
   - `collect.process_all_metadata()`
     - `collect.get_absent_meta()`
       - `file_finder.extract_devices_from_text_output()`
       - `collect.get_all_data_files_for_device_dir()`
       - `collect.add_all_data_paths()`
     - `collect.update_device_metadata_with_time_info()`
       - `collect.get_prioritized_data_sources_for_time_extraction()`
       - `collect.extract_time_metadata_from_prioritized_sources()`
   - `file_writer.write_output_files()`

### Programmatic API

```python
from meta_finder.collect import main

main(
    top_search_dirs=[Path("B:/Cruises/BalticSea")],
    create_info_files=True,
    from_data=True,
)
```

## Key Functions

Implementation details for the processing pipeline described in [Processing Guide](../user_guide/processing.md).

### File discovery

- `file_finder.find_cruise_directories(top_search_dirs)` — Finds all cruise directories in the specified search directories.
- `file_finder.find_device_dirs(cruise_dir)` — Finds device subdirectories in a cruise directory.
- `file_finder.extract_devices_from_text_output(text_output_dir)` — Extracts device IDs from data file names or content.
- `file_finder.discover_datafiles_for_all_dev_in_dev_dir(device_dir)` — Discovers data files for all devices in a device directory.

### Metadata extraction

- `metadata_extractor.read_metadata_files_to_dict(json_path)` — Extracts metadata from metadata files in priority order: `info_devices@meta_finder.yaml`, `info_devices.yaml`, or `info_devices.json`.
- `data_proc_funcs.read_file_lines_universal(dir_archive, rel_path, max_lines=None, ...)` — Head/tail line sampling for one file or a split-by-time group (first file's head + last file's tail). Group matching uses the dated-prefix mask (`_build_dated_mask_pattern`, case-insensitive); a name without a dated prefix falls back to a case-insensitive exact match, because the filesystem returns the stored spelling (`@i_79.TXT` for a requested `@i_79.txt`).
- `data_proc_funcs.extract_time_info_from_text_file(dir_archive, rel_path, averaging_interval)` — Extracts start, end time from text data file. Also extracts burst information when averaging interval is provided.
- `data_proc_funcs.extract_time_ranges_from_combined_file(file_path, device_ids)` — Extracts time ranges for each device from combined data file.
- `binary_processor.extract_time_range_from_binary_table()` — Extracts time metadata from binary groups/tables.

**Key contract:** `parse_datetime_from_row` is format self-detecting: raw inclinometer time columns (Year,Month,Day,H[,M,S]) are rescued **before** the Excel/MATLAB serial fallback even without a `_raw` ancestor on the path (arbitrary scan dirs) — plausibility-gated (≥6 fields, integer year 1850–2200, calendar-valid) so ordinary numeric rows stay serial/garbage. A row that looks like a full Y,M,D,… tuple with a plausible year but an invalid calendar value (month 13, empty/garbled field) returns `None` instead of falling into the serial conversion. Without the rescue the bare first column (year `2000`) converted as an Excel serial → `1905-06-22` and the probe loaded nothing (`test_extract_time_info_unified.py::test_raw_columns_outside_raw_dir`).

Time spans used for edge validation and `input.time_ranges` come from `csv_io.time_corr.robust_span` (median ± k·MAD envelope), so shifted sections and garbage years cannot widen them; a big back-shifted section of a file is committed as separate corrected parts (`csv_io.time_corr.split_sections`).

### Data processing

- `data_processor.sort_data_paths(data_paths, device_ids)` — Sorts data paths by priority for time extraction.
- `binary_processor.get_binary_type_and_priority(file_path)` — Determines the TCM category and priority of a binary file; `data_processor` delegates to it.
- `collect.get_absent_meta(meta_in, device_dir, ...)` — Creates content for saving metadata files.
- `collect.process_all_metadata(cruise_and_its_dev_dirs, ...)` — Main function for processing all metadata.

### File writing

- `file_writer.write_files_list(json_metadata, out_path, write_1st_paths)` — Writes list of all collected paths to `{yymmdd_HHMM}_files_TCM.tsv`.
- `file_writer.write_metadata_table(metadata_list, meta_tcm_path, write_1st_paths)` — Writes metadata table to `{yymmdd_HHMM}_meta_TCM.tsv`.

### Info files and post-processing

- `io_info_files.read_metadata_file(file_path)` / `write_metadata_file(device_dir, info_file, content)` — YAML/JSON metadata I/O; values are stored in the metadata-array layout and device order is preserved on update.
- `create_info_files.update_devices_meta_file(device_dir, content)` — Merges discovered devices into `info_devices@meta_finder.yaml`, keeping non-placeholder values.
- `similarity.hierarchical_weighed_similarity(s1, s2)` — Vendored hierarchical folder-name similarity used by `post_processing`; no external dependencies.
- `post_processing/` ships the `check-paths` and `check-device-dirs` CLIs — see [Path Availability Checker](../../src/meta_finder/post_processing/README.md).

### Helper functions

- `parse_data_file_name.parse_filename_for_metadata(filename)` — Parses filename to extract device ID and averaging interval.
- `parse_data_file_name.normalize_device_id(device_id)` — Normalizes device ID (removes underscores, lowercases, etc.).
- `parse_cruise_dir_name.add_dataset_name(device_dir, cruise_dir, ...)` — Builds a unique dataset name from cruise and device directory names.
- `utils_sys.read_first_last_lines(archive_path, inner_file, skip_header)` — Reads first and last lines of a file inside ZIP or 7z archive.

## Data structures

The internal data structure organizes information as follows:

```python
cruise_path: {
    path of metadata file found: {
        device_name: {
            "data_paths": {(text_output_dir_path, data_file_relative_path): dataname_metadata},
            "gpx": (path to device gpx dir or cruise gpx dir),
            **metadata_from_json
        }
    }
}
```

where:
- `dataname_metadata` — metadata extracted from text output data file name
- `(text_output_dir_path, data_file_relative_path)` — keys sorted with described priority

## See also

- [Getting Started](../user_guide/getting_started.md)
- [Processing Guide](../user_guide/processing.md)
- [Discovery and instrument registry](discovery_and_instruments.md)
- [Testing the meta_finder Suites](testing.md)
- [Workflow Tree](workflow_tree.md)
