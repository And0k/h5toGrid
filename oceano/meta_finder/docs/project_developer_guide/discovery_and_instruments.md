# Discovery and instrument registry

`meta_finder` owns discovery and instrument identity. `tcm` consumes these APIs; it
does not keep its own scanner or name parser.

## Discovery

`meta_finder.discovery.search_csv_files(path_in, *, trigger=None, allowed_exts=None,
instrument=None)` accepts a concrete file, glob/regex, GUI multi-file composite or
`PathPattern` `(root, relative_pattern)`.

- Shallow entries are scanned first, then `search_csv_files_recursive` filters device
  directories through [`file_finder`](../../src/meta_finder/file_finder.py) and enumerates
  each `_raw` without an unfiltered `rglob`.
- Archive members are returned as composite paths (`archive.zip/inner/file.txt`) and are
  read without extraction.
- `allowed_exts` gates H5/NC by the caller's I/O policy; omit it for the default text +
  binary set.
- Corrected (`@`) files suppress their raw counterparts per probe identity.

`search_csv_files_recursive` uses `data_layout.archive_paths` for composite detection and
`utils.paths.split_path_pattern` for GUI path composites. Both helpers are shared with
other packages.

## Instrument registry

`meta_finder.instruments.tcm` is the canonical TCM specification:

- `parse_name` / `probe_from_name` — one parser for source names and globs.
- `mod_name` — corrected filename normalization.
- `column_formats` — `ColumnFormats` used by `csv_io.formats`.
- `loaded_tcm` / `loaded_corr` — TCM row loaders.

`meta_finder.instruments.get_instrument(name)` returns a registered spec. TCM is the only
registered instrument; adding another instrument means adding a module with the same
contract (`column_formats`, `parse_name`, `probe_from_name`, `mod_name`,
`format_parts_select`, `loaded_row`).

## Shared CSV layer

`shared/csv_io` is instrument-agnostic:

- `formats.py` — column detection and pandas/numpy reader configuration.
- `read.py` — edge extraction, `read_csv_io` (loose metadata reads) and `csv_process`.
- `correct.py` — regex-based raw-file correction.
- `time_corr.py` — time correction and diagnostics.

`csv_io` must not import `tcm` or `meta_finder`. Instrument behavior reaches it through
parameters supplied by `meta_finder` or `tcm`.
