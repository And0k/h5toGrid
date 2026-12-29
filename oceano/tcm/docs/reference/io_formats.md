# Input / Output Format Specification

Authoritative contracts for data formats accepted and produced by the pipeline.
Implementation: [`_xr/io.py`](../../src/tcm/_xr/io.py) (`load_raw`),
[`_xr/dataset.py`](../../src/tcm/_xr/dataset.py) (`open_nc`, `open_csv_chunks`),
[`format.py`](../../src/tcm/format.py) (probe identity).

## Input formats

`load_raw()` is the single entry point for all input. Format is auto-detected
from the `raw.path` suffix. Extension sets are sourced from the shared data-layout
constants (see [`_constants.py`](../../src/tcm/_constants.py) and
[Binary extensions and TCM DB suffixes](../../../../shared/data_layout/docs/layout.md#binary-extensions-and-tcm-db-suffixes)).


| Extension | Backend | Coefs source | Notes |
|-----------|---------|-------------|-------|
| `.txt`, `.csv`, `.dat` | `open_csv_chunks()` | `None` (separate `coefficients.path`) | Chunked `pd.read_csv`; progressive concat |
| `.raw.nc`, `.nc`, `.nc4` | `open_nc()` | `/{tbl}/coef/` group | `xr.open_dataset(group=tbl)` — native xarray |
| `.raw.h5`, `.h5`, `.hdf5` | `open_hdf5()` | `/{tbl}/coef/` group | `pd.HDFStore` → `DataFrame` → `xr.Dataset.from_dataframe()`; requires `TABLES_AVAILABLE` |

Both NC and HDF5 extract coefficients from `/{tbl}/coef/` within the same file.
All downstream processing is format-agnostic — `load_raw()` returns
`(ds_raw, coefs_from_file)` regardless of source.

Archive members can be addressed directly as composite paths
`…/archive.zip/inner/@i_058.TXT`. Any archive suffix works (zip, 7z, rar, tar, …):
archives are recognized by content through the available backends
(`meta_finder.utils_sys`, libarchive first), not by a fixed extension list.
They are read through `meta_finder.utils_sys.open_archive_member` without
unpacking the archive; raw members are processed as-is (no correction) and
binary members are rejected. Passing the archive file itself (`…/data.rar`)
scans its whole content like a directory; a composite path selects one inner file.

For metadata-discovery binary layouts (root groups, time datasets, and TCM
categories), see
[Binary Functionality (HDF5/MAT/NC)](../../../meta_finder/docs/project_developer_guide/binary_functionality.md);
this page does not duplicate that layout.

### Input diagnosis

When a path yields no data, [`input_diagnosis.explain()`](../../src/tcm/input_diagnosis.py)
names the first provable cause instead of a generic miss:

| Condition | Message core |
|-----------|--------------|
| path missing (or archive / member missing) | `path does not exist` / `archive not found` / `archive member not found or unreadable` |
| NC/HDF5 suffix, I/O policy forbids binary | `NC/HDF5 input is not supported here ({policy reason})` |
| NC/HDF5 processed output (`.proc`, `.proc_Avg`, `.proc_noAvg`) | `processed output …, not a raw input` |
| NC/HDF5 without probe identity | `no probe identity in the name (expected i<number>)` |
| text data suffix without probe identity | `text data file without probe identity in the name` |
| unknown suffix, text content | `text file of unknown type, not a TCM data file` |
| unknown suffix, readable archive | `archive is readable but holds no probe data matching /{pattern}/` |
| otherwise | `unknown type '{suffix}' … no archive backend could open it` |

The `_raw` anchor is never blamed: [`paths.find_dir_raw_absolute()`](../../src/tcm/paths.py)
always resolves an anchor (nearest `_raw` or the fallback directory), so "not under
`_raw`" would not be a truthful reason.  [`check_unsupported()`](../../src/tcm/input_diagnosis.py)
fails NC/HDF5 input the policy cannot read before any scan; processed NC outputs are
not refused there because combine flows consume them as inputs.

### CSV/TXT

Chunked loading via `csv_load.load_from_csv_gen()` (streaming
`pd.read_csv(chunksize=blocksize)`). Each chunk is converted to `xr.Dataset`
by `open_csv_chunks()` and progressively concatenated in `load_raw()` — each
chunk is released after merge.

Header auto-detection via `csv_load.format_parts_select_raw(file_path)`;
falls back to `format_parts_select(text_type)`. Override via `raw.text_type`.

#### Required columns

| Probe type | `text_type` | Required columns | Optional |
|------------|:-----------:|------------------|----------|
| Inclinometer | `i`, `b` | `Ax, Ay, Az, Mx, My, Mz` | `Battery, Temp` |
| Pressure | `p`, `d` | `Ax, Ay, Az, Mx, My, Mz, P_counts` | `Battery, Temp` |
| Wave gauge | `w` | `Battery, Temp` | — |

#### Text type → column layout

| `text_type` | Columns read |
|-------------|-------------|
| `i`, `b`, `""` | `[Ax, Ay, Az, Mx, My, Mz, Battery, Temp]` |
| `p`, `d` | `[Ax, Ay, Az, Mx, My, Mz, P_counts, Battery, Temp]` |
| `w` | `[Battery, Temp]` (no inertial sensors) |

#### Correction and recovered record parameters {#csv-correction}

This section is the canonical contract for text correction and for the two
different things called “metadata”:

- **Record parameters recovered from the file** — probe statistics restored by
  reading the data file itself: detected header, `skiprows`, column count and
  dtype layout, first/last timestamps (time edges / min–max span), burst
  estimates and the 1 MB density sample. They are the source of the default
  `raw.time_ranges` written at Scan.
- **Setup metadata** — `info_devices.yaml/.json` for the deployment. It is a
  fallback for absent `raw.time_ranges` ends only: explicit run-YAML values and
  values edited directly in the sheet are never overwritten by sync. For a
  newly generated identity the sheet may overlay setup endpoints on the held
  record-parameter default; ordinary sync fills only missing ends.

The cleaner itself is specified in
[csv_io.clean](../../../../shared/csv_io/docs/clean.md); corrected names are
specified under [Corrected file naming](#corrected-file-naming) below.

Correction is a property of reading (`csv_load.resolve_csv_source()`):

```text
resolve_csv_source(path)
  @ exists                     -> (@, @, read_as_is=True): parse as-is
  @ missing, raw sibling       -> (raw, canonical @, False): clean on read
  archive composite + flat     -> read flat corrected member
  archive composite + zero diff-> read packed member as-is (already processed)
  archive composite, neither   -> clean composite, materialise flat + diff
```

The probe (`probe_text_file` → `read_csv_io`) recovers record parameters and
may perform correction in the same pass:

```text
probe loose text file
  corrected @ exists           -> read @ as-is; no ordinary re-clean
  no @ and size <= 1 MB sample -> clean_csv commits @ once;
                                  CsvScanStats(path=@, corrected=True);
                                  burst detection continues on @
  no @ and size > 1 MB         -> edge read only; correction deferred
  probe edges inverted/unusable-> repair once (see below), then re-probe
```

Probe-triggered repair is the same correction as the Run read: a raw source is
cleaned with edge drops/parts, an existing `@` is refiltered into the same
undo diff (`csv_io.clean.refilter_csv` +
`tcm.repair.commit_data_edges`). The probe is then repeated on the result; a
file version whose repair changed nothing is remembered, so the loop does not
repeat. If the scan-time clean itself fails, the probe falls back to the edge
read and correction is retried by the later guarded/full read.

At Run/plot time `csv_read_gen` applies the resolved source:

- `Mode.FULL` (Run): `clean_chunks` parses and commits `@` + diff in one
  stream; the raw is removed. `Fmt` is built from recovered record parameters
  (`n_head` = first data line, head replacement/`keep_head`, `ncols`, allowed
  numeric bytes, row regex).
- `Mode.GUARDED` (plot paging): one caller-shaped read; a clean slice writes
  nothing, parse damage triggers one full clean and the read repeats on `@`.
- Existing `@`: ordinary reads take the read-only fast path and are never
  rewritten. Only a detected defect (inverted edges, a long inversion run, or
  a read error) demotes that exact `(path, mtime, size)` version to
  `Verdict.NEEDS_REPAIR`; the next read refilters it into the same diff.

Setup metadata never feeds correction: it does not determine header, `ncols`
or `Fmt`. Record parameters do feed correction, and a correction performed by
the probe feeds the remaining probe steps (burst detection reads the created
`@`). The header guard truncates a detected header that is wider than the
first data row; when no header matches, the `text_type` default layout is
used as-is, so a wrong default still yields a wrong `ncols`.

Head normalisation at correction (`meta_finder.instruments.tcm.clean_head`,
mechanism [`Fmt.head_lines`](../../../../shared/csv_io/docs/clean.md#replacing-the-head-fmthead_lines)):
the lines before the first row matching the load regex are classified —
`HEADER` (data-row width, every field letter-led), `DATA_LIKE` (≥6 fields,
first not letter-led, majority of fields not letter-led — corrupted data
rows; width may differ when separators themselves are corrupted), `OTHER`
(the rest).
The clean head is the last ≤2 `OTHER` lines plus a `corrected {correction
date}` line (iff a `DATA_LIKE` row existed or `OTHER`+header would be a
single line, so ≥2 head lines always) plus the original `HEADER` (earlier
identical copies of it dropped; a different earlier header counts as
`OTHER`) — or a synthetic header built from the load layout (`(text)`
stripped) when none matched, refused with a WARNING when the layout width
disagrees with the data row. A corrected file therefore detects its own header on the next load
instead of repeating the `text_type` default-columns fallback. An existing
`@` is never rewritten for this: a defective head there is fixed by
restoring the raw from its diff (`patch -R` / `restore_csv`) and re-reading
it.

### Raw NC

`open_nc()` calls `xr.open_dataset(path, group=tbl, engine="netcdf4")`.
Coefficients are read from `/{tbl}/coef/` group hierarchy (see
[Coefficient NC storage](#coefficient-nc-storage)).

### Raw HDF5

`open_hdf5()` opens via `pd.HDFStore`, reads the table into a `DataFrame`,
then converts to `xr.Dataset.from_dataframe()`. Coefficients are read from
`/{tbl}/coef/` group (same layout as NC). Requires `pytables`
(`TABLES_AVAILABLE` must be `True`).

## File name parsing

`format.parse_name(name)` in [`format.py`](../../src/tcm/format.py) extracts
probe identity parts. Three regex steps (first match wins):

1. **Regular stems**: `[^iw]*(i|w)(nkl|ncl|_?)(b|d|p|)_?0*(\d{1,4})(?P<comment>.*)`
   — The first `i`/`w` is the **probe type** (not a prefix). `nkl`/`ncl` and
   `_` after the type are consumed but ignored (instrument-name suffix).
   Leading zeros before the number are consumed by `0*`. `comment` captures
   everything after the number.
2. **Glob patterns**: broader model capture with `chars3` for glob reconstruction.
3. **Fallback**: `voln_v*` → wave gauge.

### Normalization rules

1. Everything before the first `i`/`w` (case-insensitive) is ignored
   (e.g. `30967_i90.txt` → prefix `30967_` stripped)
2. Common instrument-name suffixes after the type letter (`nkl`, `ncl`) are
   consumed but ignored
3. Model letter after type: `p`, `b`, `d` (or none for plain inclinometers)
4. Probe number: leading zeros stripped, then re-padded to ≥2 digits
   (`090` → `90`, `001` → `01`)
5. Everything after the number is a **comment suffix** — stripped for identity,
   preserved in corrected filename
6. Table name = `incl` + model + number (e.g. `i_p05` → `incl_p05`)

### Normalization examples

| Filename | consumed prefix | type | suffix | model | number | comment | pcid |
|----------|----------------|------|--------|-------|--------|---------|------|
| `INKL_090_переход.TXT` | — | `i` | `nkl_` | — | `90` | `_переход` | `i90` |
| `30967_i90.txt` | `30967_` | `i` | — | — | `90` | — | `i90` |
| `INKL_P05_0_v_trube.TXT` | — | `i` | `nkl_` | `p` | `5` | `_0_v_trube` | `i_p05` |

### Key naming rules

- Leading zeros in probe numbers are **ignored**: `090`, `0090`, and `90` all
  resolve to pcid `i90`
- **Comment suffix** (everything after the number, e.g. `_переход`, `_v_trube`)
  does not affect probe identity. Two files with the same number but different
  comments share the same pcid and coefficients
- **Model letter** (`p`, `b`, `d`) is significant: `i_p05` and `i05` are
  **different** probes with different coefficient files
- Corrected files (prefixed with `@`) are matched identically — `@i_01.txt`
  and `i_01.txt` resolve to the same probe. The `@` prefix is stripped before
  matching

### Corrected file naming

[`corrected_name()`](../../../meta_finder/src/meta_finder/instruments/tcm.py) normalizes raw filenames to
`{yymmdd_HHMM}@{type}_{model}{number}-{comment}.{ext}` where the prefix is the start of the file's first
kept row (the run YAML prefix instead follows its `raw.time_ranges[0]`: the data default when
untouched, the user's crop after an edit) — leading zeros stripped
(`INKL_090` → `240715_1012@i_90.TXT`), trailing suffix preserved as `-comment`
(`INKL_P05_0_v_trube` → `240715_1012@i_p5-0_v_trube.TXT`).  A legacy `@i_90.txt`
without a prefix is still recognized.  Because one probe can own several source
files, the corrected counterpart of a file is resolved specifically
([`corrected_for()`](../../../meta_finder/src/meta_finder/instruments/tcm.py)):
exact spelling, then the same date prefix, then the only file of the probe core;
several prefixes without an exact/prefix hit are ambiguous and never guessed
(the config picks the file).  Names without a probe number are not probe files:
`corrected_name()` returns them unchanged and `corrected_for()` finds nothing
(`has_probe_number()`), so a directory bookkeeping file like `info_devices.yaml`
is never normalized or parsed as a probe.

Archive members are materialised under the flat archive directory
`_raw/{archive name}-{inner dirs}/` (root members: `_raw/{archive name}-/`), the
corrected file keeping its canonical probe name (e.g.
`_raw/251201-time_range=10days.rar-Инклинометры/@i_60.txt`); its undo diff lives
beside it. Discovery maps every `{archive name}-*` entry back to its archive, so
a materialised tree is never a new source.

When a large later block of the file has its clock moved back, the corrected
output is split: `221103_0752@i_b28.txt` + `221003_0752@i_b28.part2.txt`, each part
standing alone (same header, its rows) with its own
`INKL_B28(221003_0752@i_b28.part2.txt).diff`.  Restoring every part in order
reproduces the original file.  A small shifted tail (a few corrupt rows) is an
outlier, not a part.

The corrected stem is **not** the canonical pcid (`i_90`, `i_p5` vs `i90`,
`i_p05`: `_` always present, number unpadded) — normalize via
`to_pcid_from_name(stem_to_pcid(stem))` before comparing.

Correction ([`csv_io.clean`](../../../../shared/csv_io/docs/clean.md)) replaces the raw text file
with its `@` sibling: the head is normalised (see [Correction and recovered
record parameters](#csv-correction)), and changed lines leave
`<original stem>(@name).diff` beside it (a unified undo patch; `.diff` is not a discoverable data
extension).  The raw file is removed, not kept as a backup.

### pcid ↔ raw table name

[`to_pcid_from_name()`](../../src/tcm/format.py) normalizes any name form
(filename stem, raw table, output column) to the canonical pcid;
[`pcid_to_raw_name()`](../../src/tcm/format.py) maps the canonical pcid to
the raw/noAvg DB table name: `incl` + model + number (the `_` separator
dropped), wave gauges unchanged. Per-probe coef file in `yaml_export/` is
named after the raw table — `{raw_table}.yaml` (inclinometers only; wave
gauges have no coefs).

Config and coefs search compares **canonical pcids only**: any corrected-file
stem normalizes first (`i_90` ≡ `i90`, `i_1` ≡ `i01`), while the comment
suffix stays significant where copies must remain distinguishable
([`format.pcid_key()`](../../src/tcm/format.py) — comment separators/case
normalized, so `INKL_P05_маг.TXT` matches `@i_p05-маг.yaml`).

### Which YAML names are discovered and used {#config-file-matching}

A run YAML is processed only when **both** hold:

1. Normalized YAML name matches the normalized input file name:
   `format.pcid_key(yaml_stem) == format.pcid_key(Path(raw.path).stem)` —
   `pcid_key` strips any `{prefix}@` part, lowercases, and applies
   `format.parse_name` to yield `(pcid, comment)`.  Both the pcid and the
   normalized `{comment}` must match, so `-backup…` / `-original…` / renamed /
   comment-less stems of one probe do not cross-match files of another comment.
2. the `raw.path` file exists. Else the YAML considered *stale* and ignored with a WARNING.

For text sources, generated configs store the precorrected `@`-prefixed file in
`raw.path` whenever that corrected sibling exists or can be generated; raw
source names are therefore not retained as the run input once correction succeeds.

An explicitly selected config (for example a `-calib` / `-backup…` / `-original…` file passed
directly) skips only the stem↔path identity check; it must still point at an existing
`raw.path`.

When `raw.path` selects concrete files (including the GUI composite
`parent/(sub1/@i_66\.TXT|sub2/@i_70\.TXT)` built from a multi-file Browse),
matching uses each literal **relative** path under the common root. Filename
matching is **counterpart-aware**: the stored name and its corrected/raw
spelling compare equally via [`mod_name()`](../../../meta_finder/src/meta_finder/instruments/tcm.py)
(`I_070.TXT` ≡ `@i_70.TXT`). A pre-existing config backed by the raw source is
therefore kept when the user selects the corrected file, instead of being
silently dropped by the literal filename filter.

Stale configs are **never deleted** — regeneration overwrites only same-name
files; explicit-only copies and identity-mismatched YAMLs stay on disk.

Discovery rules (single source of truth): see the table below.  Whitespace is
**not** a discovery criterion — accidental spaces neither hide a file nor force
users to insert spaces; a space-named copy may be discovered and is skipped at
use time because its `{comment}` differs.  The only comment-based exclusions
are the explicit-only markers `-calib`, `-backup…`, `-original…` (at the end of
the comment, with an optional numeric suffix; an existing comment may precede
them — `press - backup…`).  A run YAML must contain the `@` delimiter of the documented
name `{yymmdd_hhmm}@{probe}[-{comment}].yaml`; a stem without `@`
(`i_p01.yaml`, `000101_0000-i_p01.yaml`) is **ignored**.  A stem fully
wrapped in parentheses (the GUI Run-trigger shape `(stem1|stem2)`) is ignored
too; parentheses inside a probe comment (`i_p05-zeroing(tube)`) remain
legitimate.  The `@{probe}` part is validated against `meta_finder`'s device
grammar in file context (ranges off): a `-{comment}` tail after the probe
number always starts the comment — `i_p11-1` and `i_p1-2` name probes 11 and 1
with comments `1` and `2`.  Ranges exist only in group contexts (directory and
HDF5-group names like `ip11-19`), never in raw file names.


Everything else is **ignored with a WARNING and never deleted**:

| Case | Example | Detection | Handling |
|---|---|---|---|
| ignored stem (missing `@`, whole-stem parentheses) | `i_p01.yaml`, `000101_0000-i_p01.yaml`, `(000101_0000-i_p01).yaml` | `is_ignored_config_stem()`: no `@`, or stem starts with `(` and ends with `)` | excluded from discovery (`get_existed_cfgs`) — non-canonical name / GUI Run-trigger artifact: not counted, never processed, never deleted; it does not suppress regeneration. Parentheses inside a probe comment (`i_p05-zeroing(tube).yaml`) are kept |
| explicit-only marker (`-calib`, `-backup…`, `-original…`, optional numeric suffix; may follow an existing comment) | `@i_p05-calib.yaml`, `@i_p01-backup260908_1502.yaml`, `@i_p05-press - backup261119_0147.yaml` | `format.is_explicit_only_stem()` (`format.is_calibration_stem()` for the `calib` marker) | excluded by default (`include_temporary=False`); processed only when explicitly selected; the skip is DEBUG (no "manual copy?" warning) |
| stem identity ≠ `raw.path` | `@i_01_backup.yaml` → `INKL_P01.TXT` | `pcid_key` mismatch | skipped (WARNING "manual copy?"); binary inputs compare against the pinned table name instead of the multi-probe file stem |
| stale / orphan | `260625_1708@i_p5-0_v_trube.yaml` → missing file | `find_stale_cfgs()` (path missing, or no usable `raw.path`) | not deleted; excluded from processing, orphan WARNING |

Stale configs are **never deleted**: a regenerated config overwrites only a
file of exactly the same name (`open(mode="w")`); stale / copy / mismatched
YAMLs of other names stay on disk — removal is the user's decision.
Regeneration dedup is canonical-identity keyed
([`save_config_to_yaml()`](../../src/tcm/config_yaml.py)): **any** valid config
of the same `(pcid, comment)` identity suppresses generation, regardless of its
source path. A genuinely different file of one probe must carry its own comment
in the data filename to be kept as a second source. When several discovered
sources share one identity and no config exists yet, the best source wins —
NC over H5 over text, then the shortest breadth path — and the losers are
skipped with a WARNING. Sources under a `diagnostics/` directory are outputs
and never receive configs. Multi-probe H5/NC files generate one
`date@probe-comment.yaml` per table.

| Canonical pcid | Raw table | `yaml_export/` coef file |
|--------|-----------|--------------------------|
| `i90` | `incl90` | `incl90.yaml` |
| `i_p05` | `incl_p05` | `incl_p05.yaml` |
| `w01` | `w01` | — |

## Coefficient source priority

Highest to lowest:

1. `coefficients` in the per-probe YAML — probe-specific calibration
2. `coefficients.path` — shared HDF5 or YAML coefficient file (explicit only;
   unset by default — the bundled `tcm/cfg/coef/` library is **not** searched
   implicitly, point `path` at it explicitly for standalone use)
3. Defaults from the configuration dataclass

A raw-NC embedded coef group forms a data-file layer under the run-config
leaves (config values that differ from their schema defaults win over the
embedded copy; untouched leaves keep the embedded calibration).

Implementation: [`incl_calc.coefs.get_coefs_from_cfg()`](../../src/tcm/incl_calc/coefs.py)
searches only the explicit `coefficients.path` document, driven by
[`scan_probe.prep_cfg_for_probe()`](../../src/tcm/scan_probe.py). An explicit
path that does not contain the probe logs a WARNING (genuinely unexpected);
with no path set, resolution is silent.

### YAML float format and write policy

Run YAMLs are read and written with ruamel **round-trip** mode
(`typ="rt"`): comments, quoting, key order and untouched scalar text survive
every read-modify-write. There is no significant-digit rounding. Newly computed
values use the full float64 round-trip representation; values already present on
disk keep their exact source text.

Writes go through one layer
([`config_yaml._write_run_yaml()`](../../src/tcm/config_yaml.py)):

1. serialize first, then compare with the current file text;
2. equal text → DEBUG no-op, no write and no backup;
3. otherwise back up the pre-write text (latest `… - backup…` / `… - original…`
   is reused only when it already equals that text; distinct pre-write states
   get distinct minute-stamped backups, `original` for a newly generated config
   and `backup` for a pre-existing one) and replace the file atomically via a
   same-directory temp file.

Generated configs are written with recursively **sorted keys**; existing files
keep their order. Default-valued coefficients, empty `dates`, `None` `date` and
an all-zero `P_t` matrix are omitted, together with date markers of dropped
coefficients. A `RESET` patch value deletes the key.

### Coefficient NC storage

Coefs are stored in `/{tbl}/coef/` groups within `*.raw.nc` files:

```text
├─ G
│  ├─ A  (3×3 float64)        — accelerometer gain
│  └─ C  (3 float64)          — accelerometer offset
├─ H
│  ├─ A  (3×3 float64)        — magnetometer gain
│  ├─ C  (3 float64)          — magnetometer offset
│  └─ azimuth_shift_deg (1 float64) — azimuth correction
│
├─ Vabs0 (5 float64)           — trigonometric-series velocity coefs
├─ kVabs_switch_to_linear (1 float64) — extreme tilt angle° (Θ_last, linear-tangent start)
├─ calc_version (string attr)  — velocity method, e.g. `trigonometric(incl)`
├─ P_t   (3×3 float64)         — pressure-temperature polynomial (optional)
├─ i     (1 int)               — probe serial number
└─ date  (string attr)         — calibration date
```

Numeric scalars are stored as 1-elem datasets (never 0-d); strings are stored as
group attributes. On read, 1-elem numeric datasets collapse to Python scalars
(`_decode_scalar()`), so the in-memory coefficient form matches the YAML form.

6-element `Vabs0` files are split on load — the last element becomes
`kVabs_switch_to_linear` when unset — see [§Velocity computation](../methodology/velocity.md).

Write: `save_coefs_to_nc()` in [`_xr/coefs.py`](../../src/tcm/_xr/coefs.py) —
converts raw coefs dict to flat `{h5_path: value}` via `_coefs_to_h5_dict()`,
then delegates the h5py write to `h5inclinometer_coef.h5copy_coef()`.
Read: `load_coefs_from_nc()` — traverses `/{tbl}/coef/` group hierarchy.
Both are idempotent (overwrite in-place).

## Output files

All paths resolved by [`paths.PathLayout`](../../src/tcm/paths.py) from structural
anchors (`proc_dir`, `raw_dir`). The data directory serves as the working root.

### Directory layout

Above every `_raw/` sits the cruise/device hierarchy discovered via
`meta_finder` (`find_device_dirs` + `is_valid_device_dir`): cruise root →
dated cruise dirs → device dirs (keyword or `@id` suffix) → `_raw/`.
Excluded: `DOC`/`GRIDDING`/`CTD_…` (no keyword/id match), `bad`, `test…`,
`*-`. Full user-facing rules:
[user_guide/meta_finder.md](../user_guide/meta_finder.md); function map:
[meta_finder Integration](meta_finder_integration.md). For the exact I/O
structures (text/HDF5 column layouts, metadata YAML, time formats) see
[meta_finder I/O formats](../../../meta_finder/docs/reference/io_formats.md);
to customize search patterns see
[meta_finder config reference](../../../meta_finder/docs/reference/config_reference.md#device_dir_pattern).

```text
data_dir/
├── _raw/               ← raw data and its processing config anchor dir (conventional name; any name works)
│   ├── i_01.txt        ← raw files (original)
│   ├── @i_01.txt       ← raw files (corrected, auto-generated)
│   ├── cfg_proc/       ← Hydra config directory
│   │   ├── config.yaml ← optional primary config
│   │   ├── run/        ← per-probe YAML configs
│   │   └── log/        ← program and hydra logs
│   ├── *.raw.nc        ← raw data archive
│   ├── text_output/    ← TSV output
│   ├── *.proc_noAvg.nc ←
│   ├── *.proc_Avg.nc   ← NC output
│   └── *.proc.nc       ←
```

### Output NC files

| File | Contents | Groups |
|------|----------|--------|
| `*.raw.nc` | Raw data + calibration coefficients (incremental append) | `/{tbl}/`, `/{tbl}/coef/`, `/{tbl}/logFiles/`, `/{tbl}/param_spans/` |
| `*.proc_noAvg.nc` | Non-averaged processed output | `/{pcid}/` per probe |
| `*.proc_Avg.nc` | Binned processed output | `/{pcid}bin{N}s/` per probe per bin |
| `*.proc.nc` | Combined multi-probe output (probe dimension) | `/{probe_type}_bin{N}s/` |

Per-probe binned data is written to `*.proc_Avg.nc` (one group per pcid per
bin interval). Non-averaged (`dt_bin=0`) data lives in `*.proc_noAvg.nc`.
The raw archive target is `raw.save.raw_db_path`; the three processed
files default from `write.nc.not_joined_db_path` / `avg_db_path` / `db_path`
through `PathLayout`.

### Combined multi-probe output

When multiple probes are processed in one run, `_combine_probes()` reads from
`*.proc_Avg.nc` and writes combined groups (with a `probe` dimension) to
`*.proc.nc`. Only **distinct** pcids are combined — multiple stems for the
same pcid are deduplicated via `dict.fromkeys()`.
Non-averaged (`dt_bin=0`) data is **never combined**.

| Output | Group | Content |
|--------|-------|---------|
| `*.proc.nc` | `/{probe_type}_bin{N}s/` | All probes, binned, `probe` dim |
| TSV | `{ts}bin{N}s@{pcid1},{pcid2}.tsv` | Combined tab-separated text |

### Output TSV files

| File | Contents |
|------|----------|
| `text_output/{timestamp}@{pcid}.tsv` | Per-probe, binned only |
| `text_output/{timestamp}bin{N}s@{pcid}.tsv` | Per-probe, specific bin |
| `text_output/{timestamp}bin{N}s@{pcid1},{pcid2}.tsv` | Combined multi-probe |

Minimum bin size for TSV export: `processing.binning.dt_bins_min_save_text` (default 1 s).
`dt_bin=0` (no-avg) is skipped when threshold > 0.

### Auxiliary columns handling

``Battery`` and ``TempP`` (pressure-sensor temperature-compensation channel, legacy header
``TP``/``TemprPress``) are **loaded from raw CSV/TXT but excluded from all processed/binned
outputs and TSV exports**.  They live in ``*.raw.nc`` for completeness, but are dropped just
before every processed NC write and TSV export.

Alias resolution (``TemprPress``, ``TP``) maps straight to ``TempP`` so carriage is transparent
for files that report that column.

| Output | Battery/TempP |
|--------|:---:|
| ``*.raw.nc`` | **kept** (raw archive) |
| ``*.proc_noAvg.nc`` / ``*.proc_Avg.nc`` / ``*.proc.nc`` | **not saved** |
| ``*.tsv`` | **not saved** |

Drop is unconditional — there is currently no per-probe opt-in; if ``Temp`` or ``Pressure``
should be excluded, use ``write.tsv.text_columns`` for TSV or drop them upstream (e.g. by not
providing ``P_t`` / by not loading the column at all via a custom ``text_type``).

### `write.tsv.text_columns` saving policy

`write.tsv.text_columns` filters which columns appear in TSV output. Empty (default)
writes **all available** columns for the given output type.

| Column | Per-probe TSV | Combined TSV | Notes |
|--------|:---:|:---:|-------|
| `v` | yes | yes | North velocity component |
| `u` | yes | yes | East velocity component |
| `Vabs` | yes | — | On-the-fly from `v`/`u`; requires `kVabs != None` |
| `Vdir` | yes | — | On-the-fly from `v`/`u`; requires `kVabs != None` |
| `inclination` | yes | — | Sensor tilt angle (degrees) |
| `Pressure` | yes | yes | When the source has a pressure column (zero without `P_t`) |
| `Temp` | yes | yes | Temperature (if present in raw data) |

For combined multi-probe TSV, each probe's columns are interleaved per-probe:
`v_i01, u_i01, v_i02, u_i02, ...` (axis=1 concatenation; no inclination).

### On-disk encoding

All NC write paths apply:

1. **`_downcast_float32(ds)`** — `float64` → `float32` for every data variable.
   Coordinates left unchanged.
2. **`_compression_encoding(ds)`** — `zlib=True, complevel=9, shuffle=True,
   fletcher32=True, dtype="float32"` for every numeric data variable.
   String/datetime variables excluded.

No `scale_factor` / `add_offset` is set — avoids implicit dtype change on read.

### On-disk time encoding

CF-standard `float64 seconds since 1970-01-01` with calendar
`proleptic_gregorian`. Effective resolution: ~100 ns for current timestamps.

| On-disk | In-memory | Encoder | Decoder |
|---------|-----------|---------|---------|
| `float64` seconds, attr `units="seconds since 1970-01-01"` | `datetime64[ns]` | `_dt_ns_to_cf()` | `_cf_to_dt_ns()` |

### Log table

`/{tbl}/logFiles` group in the NC4 file:

| Variable | On-disk | In-memory | Description |
|----------|---------|-----------|-------------|
| `Date0` (dim) | `float64` s | `datetime64[ns]` | start time of data chunk |
| `fileName` | `S255` | `str` | source file name |
| `fileChangeTime` | `float64` s | `datetime64[ns]` | source file mtime |
| `DateEnd` | `float64` s | `datetime64[ns]` | end time of data chunk |
| `DateProc` | `float64` s | `datetime64[ns]` | processing timestamp |
