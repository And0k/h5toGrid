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
- Archive members are returned as composite paths (`archive/inner/file.txt`) and are
  read without extraction; archives are recognized by content through the available
  backends (zip, 7z, rar, tar, …), and text files are never unpacked.
- `allowed_exts` gates H5/NC by the caller's I/O policy; omit it for the default text +
  binary set.
- Corrected (`@`) files suppress their raw counterparts per probe identity.

`search_csv_files_recursive` uses `data_layout.archive_paths` for composite detection and
`utils.paths.split_path_pattern` for GUI path composites. Both helpers are shared with
other packages.

## Instrument registry

`meta_finder.instruments.tcm` is the canonical TCM specification:

- `parse_name` / `probe_from_name` — one parser for source names and globs.
- `mod_name` / `has_probe_number` — corrected filename normalization; a name
  without a probe number is not a probe, so corrected-name helpers leave it alone.
- `column_formats` — `ColumnFormats` used by `csv_io.formats`.
- `loaded_tcm` / `loaded_corr` — TCM row loaders.

`meta_finder.instruments.get_instrument(name)` returns a registered spec. TCM is the only
registered instrument; adding another instrument means adding a module with the same
contract (`column_formats`, `parse_name`, `probe_from_name`, `mod_name`,
`format_parts_select`, `loaded_row`).

## Shared CSV layer

`shared/csv_io` is instrument-agnostic:

- `formats.py` — column detection and pandas/numpy reader configuration
  (`select_header_and_data_lines`, `format_parts_select_from_header`,
  `config_text_params_from_parts` reuse one head sample).
- `read.py` — edge extraction, `read_csv_io` (loose metadata reads) and `csv_process`;
  `read_csv_io(..., return_scan_stats=True)` returns `CsvScanStats` (canonical
  columns, `skiprows`, file size and the same 1 MB newline sample used by
  `tcm.csv_load.estimate_n_chunks`).
- `correct.py` — regex-based raw-file correction.
- `time_corr.py` — time correction and diagnostics.

## Scan probe

`meta_finder.data_proc_funcs.probe_text_file(path, ...) -> TextFileProbe` is the
single scan-side sample: loose TCM files go through `read_csv_io` (edges,
canonical columns and density), archive/generic files fall back to the line
parser plus a head header sample.  The shared-reader path no longer runs a
second generic header probe; its stats already carry the mapped layout.
An optional `on_stage(desc, done, total)` callback reports the head/burst
sample (`stage.probe_metadata`) and the inverted-edge full-span repair
(`stage.file_repair`) without coupling `meta_finder` to the GUI.

Burst detection reuses timestamps already parsed by the plot loader:
`publish_burst_times(path, times_ns)` stores the first chunk under the exact
file version `(resolved path, mtime_ns, size)`, and
`_extract_burst_info_from_lines(..., times_ns=...)` consumes them instead of
re-parsing the head.  Without a published chunk the bounded head sample is
unchanged; a changed file version never reuses stale timestamps.

The inversion repair (`_full_span_time_minmax`) is single-flight per file
version and session: scan and plot probes of the same file share one full scan
(`full_span_cached`), and concurrent probes wait instead of duplicating it.
`tcm.csv_load` consumes it through `columns_from_text_probe`,
`planned_chunks_from_probe` and the exact-loose-file fallbacks
`scan_columns_for_path` / `planned_chunks_for_path`.

`meta_finder.probe` adds the staged contract used by Scan/UI:
`ProbeSnapshot` splits `layout` / `columns` / `edges` / `burst` into independent
`StageOutcome`s; `snapshot_from_text_probe` maps the legacy flat probe without
re-reading, `probe_path` is the one-call adapter, and `read_probe_sample` owns
the bounded `FileSample` head/tail/density window.  A failed burst therefore
leaves columns and edges available to the GUI.

`csv_io` must not import `tcm` or `meta_finder`. Instrument behavior reaches it through
parameters supplied by `meta_finder` or `tcm`.
