# Input / Output Guide

Practical guide to what goes in and what comes out.
For the exhaustive format specification, see [I/O Formats Reference](../reference/io_formats.md).

## Input formats

The pipeline accepts three input formats, auto-detected from file extension:

| Extension | What happens |
|-----------|-------------|
| `.txt`, `.csv` | CSV loading with header auto-detection |
| `.raw.nc` | Native xarray read; coefficients from `/{tbl}/coef/` group |
| `.raw.h5` | HDF5 read via pytables; coefficients from `/{tbl}/coef/` group |

Both `.raw.nc` and `.raw.h5` carry embedded coefficients — the processing
pipeline runs identically regardless of input format. `.raw.h5` requires
pytables (`TABLES_AVAILABLE`).

Text inputs are sanitised before loading: the raw file is replaced by its `@`-prefixed sibling
(head normalised — last ≤2 other pre-data records, a `corrected {date}` marker replacing corrupted
pre-data rows, then the original or a synthetic column header; malformed lines removed) and
`<original stem>(@name).diff` holds the undo patch of changed
lines.  A healthy file is only renamed.  Details:
[CSV correction](../reference/io_formats.md#csv-correction).

When a path yields no data, the scan reports the first provable cause instead of a bare
"no input files found": missing path, NC/HDF5 unsupported in this build, processed output
instead of a raw input, filename without probe identity, unknown file type, or an archive
without probe data.  The `_raw` anchor is never blamed.  Full condition table:
[Input diagnosis](../reference/io_formats.md#input-diagnosis).

## Probe identity (pcid)

Each probe is identified by a canonical string (`pcid`) that links raw data,
coefficients, config, and output:

- `i01` — inclinometer probe 01
- `i_p02` — inclinometer model-p probe 02
- `w01` — wave probe 01

The pcid maps bidirectionally to config YAML stems (`@i_01`) and raw data
filenames; when saving to NetCDF4/HDF5 it maps to the table name (`incl01`).

### File naming rules

The pipeline derives pcid from the filename:

1. The first `i` or `w` (case-insensitive) is the **probe type**
2. Instrument-name suffixes (`nkl`, `ncl`) are consumed but ignored
3. Model letter: `p`, `b`, `d` (or none)
4. Probe number: leading zeros stripped, re-padded to ≥2 digits
5. Everything after the number is a **comment suffix** — stripped for identity

**Normalization examples** (all resolve to the same probe `i90`):

| Filename | pcid |
|----------|------|
| `INKL_090.TXT` | `i90` |
| `I_090.TXT` | `i90` |
| `i90.txt` | `i90` |
| `30967_i90.txt` | `i90` |
| `INKL_090_переход.TXT` | `i90` |

**Key rules**:
- Leading zeros are ignored: `090`, `0090`, `90` all → `i90`
- Comment suffixes don't affect identity: `_переход`, `_v_trube` are stripped
- Model letter is significant: `i_p05` ≠ `i05`
- `@`-prefixed files match identically: `@i_01.txt` = `i_01.txt`

**Verification**: run with `control.execution.return_="<cfg_from_args>"` to see which
pcid/table the pipeline assigns without processing.

## Directory layout (cruises → device dirs → `_raw`)

```text
<cruise root>/                 ← e.g. B:\Cruises\BalticSea
└── YYMMDD_name/               ← cruise dir (dated prefix)
    └── <device dir>/          ← keyword (inclinometer/incl/tcm/…) or id suffix (@i…)
        └── _raw/              ← raw files, _raw archive (zip/7z/rar/…), cfg_proc/run
```

A device dir is valid only with `_raw/` (or `text_output/`) or an archive;
`DOC`, `GRIDDING`, `CTD_…`, `bad`, `test…`, `*-` names are excluded. A parent
with several anchors is listed in the path dropdown (first auto-selected).
Full rules: [Organizing TCM data and metadata per setup](meta_finder.md).

## Output files

| File | Contents |
|------|----------|
| `*.raw.nc` | Raw data + calibration coefficients (incremental append) |
| `*.proc_noAvg.nc` | Non-averaged processed output (per-probe groups) |
| `*.proc_Avg.nc` | Binned processed output (per-probe groups for each bin) |
| `*.proc.nc` | Combined multi-probe output (probe dimension) + combined TSV |
| `text_output/{timestamp}@{pcid}.tsv` | Tab-separated text exports (per-probe, binned only) |

Per-probe binned data → `*.proc_Avg.nc` (one group per pcid per bin interval).
When multiple probes are processed in one run, combined groups (with a `probe`
dimension) → `*.proc.nc`. Non-averaged (`dt_bin=0`) data is never combined.

Auxiliary channels ``Battery`` and pressure-sensor temperature-compensation ``TempP`` (
legacy header: ``TP``/``TemprPress``) are loaded from raw CSV/TXT but **excluded from all
processed/binned outputs and TSV exports** — they live in ``*.raw.nc`` only.  ``TempP`` is
the temperature input of the ``P_t`` pressure polynomial when present (``Temp``
otherwise).  See
[Auxiliary columns handling](../reference/io_formats.md#auxiliary-columns-handling).

## Veusz entry-points (opt-in via `write.veusz`)

`write.veusz` is a boolean group (`raw`/`proc`/`diagnostics`, all `false` = off); the
GUI renders it as one row of checkboxes. 449 B `*.vsz` stubs (behavior in
`veusz_helpers` loader/drawers, names carry the options):

- `vsz/@{pcids}.vsz` — full-range combined `*.proc.nc` (drawer draws all `*_bin{N}s` groups found).
- `_raw/vsz(range=1D)/{yymmdd_HHMM}@{pcid}.vsz` — 1D window at start/end of each input file, per probe
  (binning on the fly via `~drawer@i.vsz`); `…_diagnostics.vsz` siblings use `~drawer@i_diagnostics.vsz`.
- `_raw/vsz(range=full)/{yymmdd_HHMM}d{N}@{pcid}.vsz` — full-range raw with stride `d{N}` (slicing in
  `ImportFile*`, `N = ceil(n/500_000)`), written only when the probe exceeds 500k points.

GUI-saved (large) `*.vsz` are never overwritten. Field contract:
[Configuration Schema](../reference/config_reference.md#writeveusz).

## See also

- [Input / Output Format Specification](../reference/io_formats.md) — full format contracts
- [Excel Calculator Workbook](excel_calculator.md) — XLSX formula workbook, Power Query defaults, slow embed warning
- [Configuration Guide](configuration.md) — config system, YAML editing
- [Processing Guide](processing.md) — pipeline stages, binning, combined output
