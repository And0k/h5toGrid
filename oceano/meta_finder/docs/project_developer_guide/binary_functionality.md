# Binary Functionality (HDF5/MAT/NC)

Analysis and documentation of HDF5/MAT/NC metadata extraction in meta_finder.

## Overview

The binary reader extracts time-range information, device identities, and
coefficient dates from HDF5, MATLAB, and NetCDF sources. HDF5, HDF5-based
MAT, and NC4 files share one h5py reader; PyTables remains only as a legacy
fallback for HDF5/MAT layouts that h5py cannot interpret.

## Supported file types

| Type | Category priority | Description |
|------|-------------------|-------------|
| `proc_noAvg` | 2 | Processed data without averaging |
| `proc_Avg` | 3 | Device groups named with averaging bins |
| `proc` | 4 | Combined HDF5 tables with device columns |
| `raw` | 5 | Raw HDF5/NC files |
| `raw` MAT | 6 | Raw MATLAB files |

Within the same category, NC is ranked before H5/MAT. Category priority still
dominates: processed sources outrank raw sources.

## Discovery

Binary discovery searches the device directory, `_raw`, and subdirectories
whose names contain the whole word `h5` or `nc`. Every file in `_raw` is raw;
elsewhere the filename decides the category. Files whose names match directory
exclusion patterns, unfinished-file markers, or copies are ignored.

The canonical extension sets live in
[`shared/data_layout`](../../../../shared/data_layout/docs/layout.md):

- HDF5/MAT: `.h5`, `.hdf5`, `.mat`
- NC: `.nc`
- binary: HDF5/MAT plus NC
- archives: suffix hints from the stdlib unpackers; other formats are recognized by content

## TCM NC layout

```text
raw NC:        /{raw_group}/time        CF float64 seconds, /{raw_group}/coef, /{raw_group}/logFiles
proc noAvg NC: /{pcid}/time
proc Avg NC:   /{pcid}bin{N}s/time
proc NC:       /{pcid}/time             (combined file is group-per-probe)
```

`time` may be a `datetime64` dataset or numeric CF seconds with `units` and
`calendar` attributes. There is no `/table` dataset in NC; group paths resolve
through the group’s `time` dataset.

## Device extraction

Device IDs are extracted from root-level binary group names with the shared
filename/device parser. `param_spans` and `logFiles` are metadata groups, not
devices. Combined legacy `.proc.h5` tables use device suffixes in column names.

## Time range extraction

Only the first and last values of a time series are read:

1. Resolve the group or table path.
2. Find the direct `time` dataset, compound `table` time field, or a time-like dataset.
3. Decode CF units as UTC wall-clock time; decode legacy numeric timestamps with the historical magnitude rules on the UTC basis (zoneless values are treated as UTC).
4. Return `(start, end, burst_dt, bursts_t)`, with burst placeholders `-`.

PyTables is used only when h5py cannot find or interpret a time column in a
legacy `.h5`, `.hdf5`, or `.mat` file. NC never uses PyTables.

Both backends are optional at package level: `h5py` is the primary extra,
`pytables` is the fallback extra. Without either, `binary_processor` remains
importable and returns empty results, which keeps TSV-only tcm builds working.

## Coefficient extraction

`/{group}/coef` resolves in this order:

1. `date` group attribute.
2. `date` dataset.
3. Legacy MATLAB-serial `TimeProcessed`.
4. `Vabs0.timestamp` attribute.

## Implementation

- `binary_processor/discovery.py` — extension/category rules and NC-aware ranking.
- `binary_processor/reader.py` — h5py primary reader for time edges and root groups.
- `binary_processor/pytables_fallback.py` — legacy HDF5/MAT table fallback.
- `binary_processor/timestamps.py` — shared CF/legacy timestamp conversion.
- `binary_processor/devices.py` — device IDs from groups and combined columns.
- `binary_processor/time_ranges.py` — group and combined-table time edges.
- `binary_processor/coef.py` — coef-date candidates.
- `binary_processor/metadata.py` — category-ordered metadata orchestration.
- `data_processor.py` — delegates classification to `binary_processor`.
- `collect.py` — orchestrates extraction through prioritized sources.

## See also

- [Binary extensions and TCM DB suffixes](../../../../shared/data_layout/docs/layout.md#binary-extensions-and-tcm-db-suffixes)
- [Input / Output Format Specification](../reference/io_formats.md#binary-formats)
- [Testing the meta_finder Suites](testing.md)
