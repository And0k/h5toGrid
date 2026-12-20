# meta_finder Integration

Comprehensive map of every `meta_finder` capability reused by `tcm`.
User-facing summary: [Organizing TCM data and metadata per setup](../user_guide/meta_finder.md).

## Reused functions

| `meta_finder` function | Module | Purpose in `tcm` | Called from |
|---|---|---|---|
| `find_device_dirs(root)` | `file_finder.py` | Filtered 1-level device-dir enumeration (`ptn_dir_exclude` + `ptn_device_dir_search` + `is_valid_device_dir`) | `tcm/anchors.py`, `meta_finder.discovery` |
| `is_valid_device_dir(dir)` | `file_finder.py` | Validity gate: `_raw/`/`text_output/` subdir or `*_raw.*` archive readable by a backend (content check) | `tcm/anchors.py`, `meta_finder.discovery` |
| `find_raw_files_recursive(raw, ptn)` | `file_finder.py` | Per-anchor file enumeration incl. archives via `utils_sys.gen_from_archive` | `meta_finder.discovery` |
| `extract_time_info_from_path(path, averaging_interval, …)` | `data_proc_funcs.py` | Single loose/archive time-range + burst source for `input.time_ranges` and burst overlay; loose TCM edges use shared `csv_io.read_csv_io`, archive/generic files keep the line parser | `tcm/scan_probe.py`, `tcm/bursts.py`, `tcm_gui` |
| `read_file_lines_universal(dir, rel, …)` | `data_proc_funcs.py` | Head/tail line sampling (lines 1 & 20 for interval estimate); optional `encoding`/`sep`/`skip_header` hints | via `extract_time_info_…` |
| `parse_datetime_from_row` | `data_proc_funcs.py` | Row timestamp parsing for edges, interval estimate, burst gaps (raw 6-col / ISO / `+HHMM` fix / serial fallback) | via `extract_time_info_…` |
| `_run_edge` / `_validated_tail_line` | `data_proc_funcs.py` | Timestamp-validated edge tolerance: top-50 window scanned in reverse, bottom-10 forward, contiguous-run semantics | via `extract_time_info_…` |
| `read_zip_member_head_tail` / `decode_bytes` | `utils_sys.py` | Single-pass ZIP member streaming without extraction; `utf-8-sig` → `cp1251` → `utf-8` decode order | via archive tail/head reads |
| `open_archive_member` / `read_archive_member_bytes` | `utils_sys.py` | Non-extracting binary stream / bytes for one archive member (libarchive → ZIP → py7zr) | `tcm/csv_load.py` |
| `read_metadata_file` / `write_metadata_file` | `io_info_files.py` | `info_devices.yaml`/`.json` I/O | `tcm/bursts.py` |
| `_merge_device_metadata` | `create_info_files.py` | Non-destructive merge of burst autofill into existing metadata | `tcm/bursts.py` |
| `gen_from_archive` | `utils_sys.py` | Archive member listing without extraction | via `find_raw_files_recursive` |
| `config.extensions_*`, `ptn_*` | `config.py` | Extension sets (archive suffix hints, text, HDF5/MAT, NC) and device patterns — imported, never copied | `meta_finder.discovery`, `tcm/anchors.py` |
| `binary_processor.list_root_groups` | `binary_processor/reader.py` | Shared binary root-group listing for table discovery | `tcm/config_yaml.py` |
| `binary_processor.extract_time_range_from_binary_table` | `binary_processor/time_ranges.py` | Shared binary time edges for generated `input.time_ranges` | `tcm/scan_probe.py` |
| `discovery.search_csv_files` / `search_csv_files_recursive` | `discovery.py` | Shallow-first + recursive grouped discovery, corrected-over-raw suppression, `allowed_exts` policy gate | `tcm/config_yaml.py`, `tcm/csv_load.py` |
| `instruments.tcm` | `instruments/tcm.py` | Canonical name parser, `probe_from_name`, `mod_name`, column formats and row loaders | discovery, `tcm/format.py`, `tcm/csv_load.py`, `tcm/config_yaml.py`, `tcm/scan_probe.py` |
| `binary_processor.extract_coef_date_from_binary` | `binary_processor/coef.py` | Shared NC coef-date resolution | `tcm/_xr/coefs.py`, `tcm/incl_calc/coefs.py` |

Single sources: `tcm/anchors.py::collect_anchors` (anchor collection),
`meta_finder.discovery.search_csv_files` (file enumeration/grouping),
`tcm/bursts.py` (GET on scan / WRITE on run). No unfiltered `rglob`
anywhere on the discovery path.

## Configuring search patterns

Device discovery patterns ([`device_dir_pattern`](../../../meta_finder/docs/reference/config_reference.md#device_dir_pattern), [`ptn_device_dir_keywords`](../../../meta_finder/docs/reference/config_reference.md#ptn_device_dir_keywords),
[`ptn_device_dir_sep`](../../../meta_finder/docs/reference/config_reference.md#ptn_device_dir_sep)) and extension sets (`extensions_archive`, `extensions_text`,
`extensions_hdf5`) are defined in
[meta_finder config.py](../../../meta_finder/src/meta_finder/config.py) and
imported by `tcm`. To customize which directories are recognized as device
directories or which file extensions are processed, see
[meta_finder config reference](../../../meta_finder/docs/reference/config_reference.md#device_dir_pattern)
and override via `meta_finder`'s CLI (`--ptn-device-dir-keywords` / `--ptn-device-dir-sep`) or Hydra config.

## Data flow

```text
input.path (cruise root | device dir | _raw | file)
  → meta_finder.discovery.search_csv_files (shallow iterdir, trigger-logged)
  → miss + dir ⇒ search_csv_files_recursive
      → find_device_dirs ⇒ per-_raw find_raw_files_recursive
      ⇒ {(model, number): [loose | archive-composite paths]}
  → config_yaml.gen_metadata / scan_probe.probe_loose_cfgs: one shared probe per loose
      TCM file, extract_time_info_from_path per archive member, or one shared binary edge
      call per binary group ⇒ input.time_ranges +
      burst_dt/bursts_t; loose TCM edges come from shared csv_io, archive members stay
      line-based, no temporary extraction
  → save_config_to_yaml → {yymmdd_hhmm}@pcid[-comment].yaml
  → scan_probe.sync_yamls_devmeta_and_hydra (info_devices time fill)
  → bursts.fill_missing_bursts on Run (indices 8–9) — persisted BEFORE
      data compute so a cancelled/failed run still saves autofilled bursts;
      failure is logged and never blocks processing (Scan stays read-only)
```

## Contracts reused verbatim

- Archive suffix hints from the stdlib unpackers (`config.extensions_archive` ↔
  `tcm._constants.ARCHIVE_EXTS`); archives of any other readable format (7z, rar, tar, …)
  are recognized by content in `meta_finder.utils_sys`, and text files are never unpacked.
- Directory exclusion `.*-(?:\.|$)`, `^bad$`, `^test[^.]*$`.
- Device keywords `inclinometers?|incl|tcm|wave_?gau?ges?|pressure|pres|@i[0-9]?`
  plus device-id suffix grammars (complex `i3,5,9,w1-6`, ranges, parentheses).
- Metadata array layout `[point, sea_depth, h_above, symbol, lat, lon,
  time_st, time_en, burst_dt, bursts_t, comment, …]`; file priority
  `info_devices@meta_finder.yaml` > `info_devices.yaml` > `.json`.
- Leading-space device IDs mean "not collected yet" — skipped by
  `read_metadata_file` and the veusz `load_file_meta` path.
- Full specs: [meta_finder I/O formats](../../../meta_finder/docs/reference/io_formats.md),
  [meta_finder config reference](../../../meta_finder/docs/reference/config_reference.md).

## Log origins (tcm-visible)

| Message | Origin | Level |
|---|---|---|
| `Have read lines (max: …) from …` | `data_proc_funcs.read_file_lines_universal` | INFO (burst path) |
| `Skipped N/M bad lines, …` | `data_proc_funcs._extract_burst_info_from_lines` | INFO |
| `Edge span [...] contradicts parsed rows [...] ⇒ using repaired [...]` | `data_proc_funcs._repair_edges_with_span` | WARNING — an edge row is implausible against the parsed rows; the parsed span is used |
| `replacing N unparseable timestamp(s) with previous` / `leaving N out-of-range timestamp(s) empty …` | `meta_finder.instruments.tcm._ns_index` | WARNING — unparseable values fill forward; values outside `datetime64[ns]` stay `NaT` and are dropped by `input.time_ranges` |
| `Time extraction is not successful from …` | `data_proc_funcs.extract_time_info_from_text_file` | WARNING — no time range could be extracted; loose TCM files try the shared CSV reader first, then the line parser; tcm logs `Time extraction failed for … (unified reader)` per file |
| `Found N _raw anchors …` / `Anchor … has no files …` | `tcm/anchors.py`, `meta_finder.discovery` | INFO |

`tcm`-side rows: [Console Messages](../user_guide/console_messages.md).

## Implementation sources

- [`anchors.py`](../../src/tcm/anchors.py),
  [`bursts.py`](../../src/tcm/bursts.py),
  [`config_yaml.py` (archive branch)](../../src/tcm/config_yaml.py),
  [`discovery.py`](../../../meta_finder/src/meta_finder/discovery.py),
  [`instruments/tcm.py`](../../../meta_finder/src/meta_finder/instruments/tcm.py)
- [`file_finder.py`](../../../meta_finder/src/meta_finder/file_finder.py),
  [`data_proc_funcs.py`](../../../meta_finder/src/meta_finder/data_proc_funcs.py),
  [`config.py`](../../../meta_finder/src/meta_finder/config.py),
  [`binary_processor/`](../../../meta_finder/src/meta_finder/binary_processor/)
