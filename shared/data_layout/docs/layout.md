# Data layout — canonical directory and date conventions

This document is the single source for directory roles and dated-directory
conventions shared by `meta_finder`, `tcm`, `shared/veusz_helpers`,
`oceano/ctd` (`ctd2odv`) and `shared/data_layout`.

## Directory standards

| Standard | Cruise dir | Device / probe dir | Raw input | Exported / text | Processed output |
|---|---|---|---|---|---|
| TCM / meta_finder / Veusz | `261006_ANS62` | `261015@i76,77`, `inclinometer/...`, `meteo` | `_raw` | `text_output` | sibling DBs, `meteo` |
| CTD current | `2025-06-20_ABP61` | `CTD/SST48` | `RAW` (binary) | `Exported` (text) | `Clear`, `Clear/separate_stations` |
| CTD legacy | `240101_ABP54` | `CTD_SST48` | `_raw` | (same as raw) | `Clear` |
| Veusz stub | nearest dated ancestor | device dir above `_raw` / `vsz` / `txt` | `_raw`, `vsz`, `txt` | DB siblings | DB siblings |

Incoming (unsorted) data live in `_incoming`.

## Date formats

A dated directory starts with one of:

- `YYMMDD...` — six digits, full date
- `YYMM...` — four digits, month only
- `YYYY-MM[-DD]...` — ISO date, optional day

Ranges are carried in `rest`, e.g. `2024-03-25..26_Nord`,
`2024-01..12_D6`, `2024-01..2025-12_D6`.

## Cruise / device resolution

For any device or probe directory:

```
cruise = nearest dated ancestor excluding the device directory itself
if no dated ancestor exists:
    cruise = the device directory itself
```

Container directories (`inclinometer`, `CTD`, `meteo`, `RAW`, `Exported`,
`Clear`, ...) are ordinary intermediate directories. No device-keyword list is
needed for cruise resolution.

## Binary extensions and TCM DB suffixes

Canonical extension sets and TCM database suffix names live in
`data_layout.constants`:

| Set | Values |
|-----|--------|
| `text_exts` | `.txt`, `.tsv`, `.csv` |
| `hdf5_exts` | `.h5`, `.hdf5`, `.mat` |
| `nc_exts` | `.nc` |
| `binary_exts` | HDF5/MAT plus NC |
| `output_exts` | `.xlsx`, `.npz`, `.vsz` — our own outputs, never archive sources |
| `archive_exts` | Suffix hints advertised by the stdlib unpackers (`zip`/`tar` family), derived at import — other formats (7z, rar, …) are recognized by content via `meta_finder.utils_sys` |

| TCM suffix name | Filename fragment |
|-----------------|-------------------|
| `raw` | `.raw` |
| `proc_noAvg` | `.proc_noAvg` |
| `proc_Avg` | `.proc_Avg` |
| `proc` | `.proc` |

Consumers link here instead of repeating these sets.

## Role constants

See `data_layout.constants`. Matching is case-insensitive; role sets are stored
lowercase. Wrapper stripping (`data_layout.ancestors.resolve_device_dir`) removes
chains of `_raw`, `RAW`, `Exported`, `text_output`, `Clear`,
`separate_stations`, `vsz` and `txt` from a path.

## Device IDs

`data_layout.device_ids.normalize_device_id` implements the shared
`{letters}{number}` normalization. `meta_finder` keeps its user-configurable
regex but delegates the algorithm.
