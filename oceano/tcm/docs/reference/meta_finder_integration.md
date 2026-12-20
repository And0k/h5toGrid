# meta_finder Integration

`tcm` reuses `meta_finder.binary_processor` for binary metadata; TCM keeps
xarray loading, coefficient-array parsing, and persistence.

## Shared binary behavior

- Extension/category sets come from the shared data-layout constants; see
  [Binary extensions and TCM DB suffixes](../../../../shared/data_layout/docs/layout.md#binary-extensions-and-tcm-db-suffixes).
- TCM NC discovery uses the same filename categories and NC-before-H5 ranking as
  [Binary Functionality (HDF5/MAT/NC)](../../../meta_finder/docs/project_developer_guide/binary_functionality.md).
- `_discover_tables()` lists binary root groups through the shared reader.
- Binary config generation sets `input.time_ranges` from shared binary edges, so
  the later device-metadata sync leaves complete generated configs untouched.
- NC coef-date resolution uses the shared binary coef reader.
- `h5py` is the primary reader and is optional for the core package; `pytables`
  is only the fallback for old HDF5/MAT datetime/index layouts. NC never uses
  PyTables. `tcm_proc`/noh5 builds omit both backends and skip binary metadata.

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
- Full specs: [meta_finder I/O formats](../../../meta_finder/docs/reference/io_formats.md),
  [meta_finder config reference](../../../meta_finder/docs/reference/config_reference.md).

`tcm`-side rows: [Console Messages](../user_guide/console_messages.md).
