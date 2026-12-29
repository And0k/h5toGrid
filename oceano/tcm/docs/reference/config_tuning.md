# Config Tuning — Decision Tables & Behavior

Decision tables, behavior tuning, and YAML examples for the processing pipeline.
Field definitions are in [Configuration Schema and Device Metadata Reference](config_reference.md); implementation
internals are in [CLI Internals](../project_developer_guide/CLI.md); the stage
sequence these options branch is in
[Processing Guide §Pipeline flow](../user_guide/processing.md#pipeline-flow-per-config-run_processing).

## Phase-stopping

`control.execution.return_` controls how far the pipeline runs before stopping:

| Value | Stops after | Output produced |
|-------|-------------|-----------------|
| `'<end>'` (default) | Full processing | All NC + TSV |
| `'<gen_names_and_log>'` | Reserved — no phase matches it; the pipeline runs to the end | — (use `'<cfg_from_args>'` for config generation) |
| `'<saved_coefs>'` | Coef persistence only | Zeroing/azimuth → save coefs, stop before processing |
| `'<saved_raw>'` | Coef persistence + raw NC save | `*.raw.nc` with coefs + log |
| `'<saved_noavg>'` | noAvg NC write | `*.proc_noAvg.nc` with per-probe groups |
| `'<saved_all>'` | All binned NC writes | Per-probe groups written; combined output skipped |
| `'<plot>'` | Raw + coefs + `physical.plot_bundle` (no writes) | Raw/computed display channels for the GUI; `control.plot` selects the output source |
| `'<cfg_from_args>'` | Config composition | Config dict returned |

**Typical use**: debug partial output without waiting for full processing.
For example, `control.execution.return_='<saved_raw>'` to verify raw data ingestion.

### Persisted-output plot source

A normal Run never builds plot arrays.  After `Write`, `tcm.persist` publishes
only `RunPlotMeta` (processing signature, noAvg NC path/group, row count,
unavailability reason).  The plot legend selects one source at a time:

| Source | Shown channels |
|--------|----------------|
| `raw` | Raw channels of the current base page. |
| `live calc` | Computed channels of the current base page. |
| output file name | Processed channels from `{write.nc.not_joined_db_path}` (`pcid` group), when the file exists. |

`control.plot.run_overlay` gates the output entry:

| `control.plot.run_overlay` | Behavior |
|----------------------------|----------|
| `off` | Never offer the persisted output. |
| `auto` (default) | Offer it only when available RAM ≥ estimated window + `control.plot.run_overlay_min_free_mb`; otherwise show the reason. |
| `on` | Offer it and bypass the RAM guard (explicit user choice, logged). |

The output source reads only the visible time window, decimates it in a worker,
and keeps one bounded page in a cache separate from the base pager.  Switching
sources preserves pan/zoom and limits where the channel set allows.  When the
processing signature is equal, the post-Run refresh does not force a source
switch or redraw.  With `control.execution.use_h5=off` (or a build without HDF5) no output
is offered or read; the base CSV plot keeps working.

> **When h5py is unavailable**: `<saved_raw>` persists coefs to NC when h5py is
> available, or to the run YAML otherwise. Raw data cannot be saved to NC without
> pytables, but coef changes ARE written regardless. Coefficients always overwrite
> in-place; `write.nc.overwrite_db` does NOT affect coef persistence — it only controls
> whether processed outputs (noAvg/binned) are re-generated when the time range is
> already covered. See [Updating Coefficients via
> Zeroing](../user_guide/configuration.md#updating-coefficients-via-zeroing) for
> the coef persistence matrix.

## Time correction modes

`raw.time_correction.mode` controls how the pipeline handles integer-second timestamps:

| Mode | Behavior |
|-------|----------|
| `snap` (default) | **Snap-to-grid**: detects sampling frequency from data, assigns regular sub-second timestamps (e.g. 100 ms at 10 Hz). Backward jumps and spikes are removed first; surplus samples are spread forward on the grid, and only samples that cannot be placed within 1 s of their floored label are dropped (trim + outlier steps), then the clean subset is snapped. Fractional grid rates (e.g. 5.001 Hz) are allowed and usually eliminate drops; `fs_rounding` limits the allowed frequency variants. |
| `mask` | **Mask-only**: removes backward/spike samples via `b_ok` mask but does NOT snap. For integer-second N Hz data, N-1 samples per second are removed → collapses to 1 Hz. The kept index stays unique: exact duplicate timestamps (a forward spike equal to a later good row) keep the first occurrence only. |
| `off` | Skips time correction entirely — no mask, no snap. |
| `cleanup` | Runs full outlier pipeline (trim + spike + backward removal) but timestamps unchanged. Non-monotone positions masked. |
| `interpolate_dup` | Display mode: keeps every row and spreads equal timestamps. |

Legacy values (`True`, `'increase'`, `None`, `False`, `"delete_inversions"`, `"interpolate_dup_time"`)
are migrated to these names by `tcm.config_migrate`; the field definitions are in
[§`raw.time_correction`](config_reference.md#loadtime_correction).

**Cross-chunk grid.** During chunked load the first successfully estimated frequency is locked for the
whole probe, and every chunk/segment snaps to `GRID_ORIGIN_NS` (epoch), so their grid nodes coincide.
`fs_rounding` controls the standard-vs-precise compromise: `1` Hz with the 3σ lower confidence bound
gives a common standard integer grid for instrument comparison; `0.001` (or `3`, decimal places) keeps
a precise fractional grid. Without locking, per-chunk estimates would give different fractional-grid
phases and ALARM batches. A new probe re-estimates; edge scans never lock.

**Determined frequency persistence.** After a probe load the per-chunk estimates are collected and a
robust median is rounded with `fs_rounding`. It is logged (`Determined fs=...`); in the GUI it is pushed
into the tksheet `raw.time_correction.fs` cell and appended to the metadata comment as
`Calculated fs=..., processed fs=...` (idempotent), so closing the sheet asks the user to apply it.
Outside the GUI only the warning is emitted. If the determined value differs from the grid used in the
run, or from an explicitly set `raw.time_correction.fs`, a warning is logged; the re-run then loads it
and snaps on that grid without re-estimating.

**Config fields affecting time correction** (from `raw.time_correction`):

| Field | Default | Effect on `_correct_time` |
|-------|---------|---------------------------|
| `mode` | `'snap'` | Snap-to-grid vs mask-only vs cleanup vs off |
| `dt_interp_between` | `1.5s` | Minimum gap to detect a real hole (vs jitter within a segment) |
| `outlier_threshold_s` | `0.6s` | Spike/backward detection threshold |
| `fs_rounding` | `2` | Allowed frequency precision; estimate ceils up. `>1`=decimal places, `0<v≤1`=Hz step, `0`/`None`=exact. Fractional grids are kept. |
| `fs` | `null` | Locked frequency (Hz); overrides the estimate. The GUI offers the determined value in the tksheet; outside the GUI only a warning is logged. |

See [§Time correction](../project_developer_guide/CLI.md#time-correction) for the correction pipeline internals,
diagnostics bitmask, and edge-row detection behavior.

## Inverted time_ranges

A `time_ranges` pair with `start > end` matches nothing (`t >= s & t < e` is
empty), so keeping it would silently filter 100% of the data out. Behavior:

| Condition | Behavior |
|-----------|----------|
| Scan finds inverted extraction pair (non-monotonic file) | **Warning** + the corrected file is created (raw) or refiltered (existing `@`) once, short edge runs going into the undo diff, and the probe is repeated on it — the data is never scanned just for a span (`full_span=False`). Callers of `meta_finder` that keep the default still repair to a robust span (median ± k·MAD envelope, `csv_io.time_corr.robust_span`) from the extractor's full scan |
| Scan finds inverted pair with no readable file (metadata sync, unreadable file) | **Warning/error**, pair kept verbatim — `main_init` strips it at Run so the probe degrades to a full load |
| Inverted pair still reaches load (e.g. hand-edited YAML) | **Warning** (`Inverted time_ranges ... ignored ... — full-file load`) + pair dropped; actual file min/max logged after load |
| One CSV chunk entirely outside `time_ranges` (chunked load, `raw.blocksize`) | **Info** (`Skipping empty chunk (all outside time range): ...`) + chunk skipped; later chunks continue normally |
| Every CSV chunk outside `time_ranges` | **Error** (`No time selected: all N points outside ...`) raised after the last chunk — the refusal is kept for a genuinely misconfigured window |
| Full load still yields no data (`None` or 0 rows) | **Error** (`No data loaded for {pcid} — processing aborted`) → probe marked **failed**, never `ok` |

Open bounds (`None`/`NaT`) are never inverted and pass through unchanged.

## Auto-filled time_ranges

Edges come from the file's outermost rows, so a misread year can make the generated window exclude the real data. Before `raw.time_ranges` is written at Scan:

| Condition | Behavior |
|-----------|----------|
| Edge outside the span of parsed data rows by more than a month | **Warning** (`Edge span [...] contradicts parsed rows [...] ⇒ using repaired [...]`) + the parsed span wins (kept one month of slack outside it); a later end is kept because the parsed sample may be truncated |
| End edge after the current time | **Warning** (`Extracted end ... is in the future ⇒ capped to now`) + end capped to now (the default upper bound) |
| Both edges after the current time | **Error** (`... entirely in the future ... - ignored`) + no `time_ranges` written (full load) |
| Timestamp outside `datetime64[ns]` (year < 1677 or > 2262) | **Warning** (`leaving N out-of-range timestamp(s) empty`) + row keeps `NaT` and is dropped by the range/NaN path; unparseable values still forward-fill (`replacing N ...`) |

## Self-correction of a generated window

Canonical correction/record-parameter contract:
[Correction and recovered record parameters](io_formats.md#csv-correction).
This section records only the window consequences of that contract.

If a load finds the **whole input** outside `raw.time_ranges` and the config is still
scan-generated (no `- backup`/`- original` YAML sibling), the YAML is rewritten from the data span
(`time_ranges [...] corrected to [...] (no backup)`) and the load
retried once.  An edited config is never rewritten: it gets a warning and the usual refusal.  A raw
file that is split into parts (big back-shifted section) is read part by part, each with its own
clock correction.  A short edge run outside the file's consensus span is dropped from the
corrected file and kept in the undo diff, so the corrected edges stay ordered and the repair is
not repeated.

A corrected `@` file is trusted by name until a defect is actually seen (inverted edges, an
inversion run longer than the `1000`-row constant, or a pandas read error); the undo diff is its
lineage record, not a precondition for trust.  A demoted file is repaired by
`csv_io.clean.refilter_csv`, which merges the new removals into the **same** undo diff;
`tcm.repair.commit_data_edges` then renames the `@` file and its diff from the data's own
first row and keeps the run YAML consistent: `raw.path` always follows the data, while the
stored window and the YAML's own date prefix change only when that window was still the auto
default (a user crop is left alone) — no `@…-1` copy is created.  The trust verdict is cached per
`(path, mtime, size)`, so a rewritten file is trusted again.  Long inversion sections are split
into parts (each with its own YAML); numbered suffixes are reserved for date-prefix renames and
real split collisions.

A probe that cannot order inverted edges produces the corrected file once instead of scanning the
data: a raw source is cleaned exactly like the Run read (short edge runs dropped into the undo diff
via `tcm.repair.edge_ranges`, big back-shifted sections split into parts), an existing `@` is
refiltered by `tcm.repair.repair_source`, and the probe is repeated on the result.  A short edge run
is dropped; a longer run is a regime change and is left intact with an error (`long edge run(s) …
outside the consensus span`) so the file is split into parts instead of losing data.  The corrected
file therefore exists after Scan, and Run reads it as-is without repeating the correction.

> In the GUI, ``raw.time_ranges`` / ``coefficients.corrections.*.time_ranges_*`` date cells
> are validated live (``check: "sorted"``, same error color as a non-existent
> ``raw.path``): a cell that is **unparseable** (not ISO / dd.mm.yyyy) or
> breaks ascending order is red-flagged — fix it before Run.  Run is gated on
> parseable ``raw.time_ranges*`` rows (`ConfigSheet.is_dates_valid`): the
> GUI writes every date cell in canonical ISO ``T``-form
> (``2024-01-15T10:30:00``, see `sheet.patch.build_patch` / `iso_secs`), and
> a row holding an unparseable cell is skipped with a warning (stored YAML
> value kept) — a mixed space/`T` list would otherwise crash
> `pd.to_datetime` at load.

## Config filtering

Two parameters control which run YAMLs are processed, both using the same
glob/regex auto-detection as `raw.path` discovery.  The key distinction:
**CLI values** may be patterns; **YAML stored values** are always resolved
absolute paths to concrete data files.

| Parameter | Source | Filters against | When set | Config generation |
|-----------|--------|-----------------|----------|-------------------|
| `raw.path` (directory, e.g. `_raw/subdir`) | CLI/GUI search path | YAML's resolved `raw.path` **location under the dir** (archive → archive file) | Only YAMLs whose data lives under the entered dir are kept (sibling `h5-old` orphans stay out) | **Runs normally** — generates configs for source files under the dir |
| `raw.path` (not directory) | CLI pattern (glob/regex/concrete) | YAML's resolved `raw.path` **filename + parent-dir containment** | After generation, only YAMLs whose filename matches **and** whose data lives under the pattern parent are kept | **Runs normally** — generates configs for source files matching the pattern |
| `raw.path` ending in `.yaml` | CLI/GUI path: concrete YAML or glob/regex before `.yaml` | YAML **filename stem** (a full-name match also works) | Only existing YAMLs whose stem matches are processed; retired `-calib` configs become selectable | **Skipped entirely** — no new configs are created |

When `raw.path` selects YAMLs, the stem filter applies on top of data-path scoping.

**Dry-run**: combine with `control.execution.return_=<cfg_from_args>` to list matching
configs without processing any data:

```bash
# List all configs (no generation, no processing)
python scripts/tcm_proc.py "_raw" control.execution.return_=<cfg_from_args>

# List configs matching a data file pattern (generation runs, then filter)
python scripts/tcm_proc.py "_raw/@i_p5*.TXT" control.execution.return_=<cfg_from_args>

# List configs whose YAML stem matches a pattern (no generation)
python scripts/tcm_proc.py "_raw/cfg_proc/run/(*@i_p5*).yaml" control.execution.return_=<cfg_from_args>
```

## Pattern interpretation

`raw.path` is automatically classified as **glob** or **regex**:

| Condition | Mode | Example input | Effective regex |
|-----------|------|---------------|-----------------|
| Invalid regex (compilation fails) | glob | `*[0bdp]*.txt` | `.*?[0bdp].*?\.txt` |
| Valid regex, extension dot **unescaped** | glob | `file?.txt` | `file.\.txt` |
| Valid regex with `|` or `(...)` wrapper | regex | `(a\|b).txt` | `(a\|b).txt` |
| Valid regex, extension dot **escaped** (`\.`) | regex | `i.*\.txt` | `i.*\.txt` |
| `path` is a directory | default regex `i.*\.txt` | `_raw/` | `i.*\.txt` |
| Existing concrete file | literal | `_raw/INKL_P05_zeroing(tube).TXT` | `INKL_P05_zeroing\(tube\)\.TXT` |
| Multi-file composite | literal alternatives over relative paths | `_raw/(sub1/a.TXT\|sub2/b.TXT)` | `(?:sub1/a\.TXT\|sub2/b\.TXT)` |

The "extension dot" is the last `.` before a suffix containing no further dots.
Glob conversion: `*` → `.*?`, `?` → `.`, all dots → `\.` (all case-insensitive).

Discovery uses `(root, rel_pattern)`: the root is the filesystem directory and the
pattern is matched against `rel.as_posix()`, so it may include subdirectories.
The pattern is never passed through `Path`; concrete files and GUI multi-selections
use `re.escape` for each literal relative path.

**Directory mode**: when `path` points to a directory, the default regex `i.*\.txt`
matches any inclinometer `.txt` file. Corrected `@`-prefixed files are always found
independently — `@?i.*\.txt` and `i.*\.txt` produce identical results because the
`@` prefix is stripped before pattern matching.

See [§Discovery](../project_developer_guide/CLI.md#discovery) for the implementation in
`utils.paths.split_user_path_pattern()` and `csv_load._pattern_to_regex()`.

## Column order

Output columns follow this ordering:

```text
v, u, inclination                          ← persisted in NC (velocity/direction group)
Temp, Pressure, Battery, ...               ← remaining sensor variables
```

Per-probe TSV appends `Vabs`/`Vdir` on the fly after the persisted variables:

```text
Time, v, u, inclination, Temp, Pressure, Vabs, Vdir
```

`Battery` and `TempP` are removed before processed NC and TSV writes; combined
TSV keeps only `v` and `u` per probe.

**Vabs/Vdir save policy**:

| Output | Vabs/Vdir | inclination |
|--------|-----------|-------------|
| NC files (`*.proc_noAvg.nc`, `*.proc_Avg.nc`, `*.proc.nc`) | **not saved** | saved |
| Per-probe TSV | computed on-the-fly from `v`/`u` | saved |
| Combined TSV (`@joined.tsv`) | **not saved** | **not saved** |

`Vabs = hypot(v, u)`, `Vdir = degrees(arctan2(u, v))` — exact inverse of
`polar2dekart`.  The on-the-fly computation is in `physical.add_vabs_vdir()`.

### Available `write.tsv.text_columns` values

`write.tsv.text_columns` filters which columns appear in TSV output.  Empty (default)
writes **all available** columns for the given output type.  Columns listed
but absent from a particular output are silently skipped.

| Column | Per-probe TSV | Combined TSV | Notes |
|--------|:---:|:---:|-------|
| `v` | ✓ | ✓ | North velocity component |
| `u` | ✓ | ✓ | East velocity component |
| `Vabs` | ✓ | — | On-the-fly from `v`/`u`; requires `kVabs ≠ None` |
| `Vdir` | ✓ | — | On-the-fly from `v`/`u`; requires `kVabs ≠ None` |
| `inclination` | ✓ | — | Sensor tilt angle (degrees) |
| `Pressure` | ✓ | ✓ | When the source has a pressure column (zero without `P_t`) |
| `Temp` | ✓ | ✓ | Temperature (if present in raw data) |

Example: `text_columns: [v, u, Vabs, Vdir]` — produces four columns in
per-probe TSV; in combined TSV only `v` and `u` appear (Vabs/Vdir skipped).

For combined multi-probe TSV, each probe's columns are interleaved per-probe:
`v_i01, u_i01, v_i02, u_i02, ...` (axis=1 concatenation; no inclination).

## Text type → column layout

`raw.text_type` determines which columns are read from raw CSV files:

| `text_type` | Columns read |
|-------------|-------------|
| `i`, `b`, `""` | `[Ax, Ay, Az, Mx, My, Mz, Battery, Temp]` |
| `p`, `d` | `[Ax, Ay, Az, Mx, My, Mz, P_counts, Temp, TempP, Battery]` |
| `w` | `[P_counts, Temp, TempP, Battery]` (no inertial sensors) |

Auto-detected from the file header via `csv_load.format_parts_select_raw(file_path)`;
falls back to `format_parts_select(text_type)` when auto-detection fails.
`text_type` is the probe type letter (first character of pcid);
`raw.text_type` only affects scan/column discovery, not loading.

## Re-run behavior

On re-processing the same input data, each NC output type handles idempotency
differently:

| Output | Dedup mechanism | Re-run effect |
|--------|----------------|---------------|
| `*.raw.nc` | Log table (`check_file_vs_log`) | **SKIP** — same fileName + mtime → no write |
| `*.proc.nc` (binned) | `store_processed_incremental` (time-range containment) | **SKIP** — new range ⊂ existing → no write |
| `*.proc_noAvg.nc` | `store_processed_incremental` (time-range containment) | **SKIP** — new range ⊂ existing → no write |
| Combined groups | `_combine_probes` → `store_processed(mode="a")` | **Overwrite** — always rewrites from per-probe groups |

Skip outcomes are reported once per probe in the `Write` stage-done line
(`saved`/`skipped`/`raw`), not as per-bin warnings
([write completion messages](../user_guide/console_messages.md#write-completion-messages)).

Time-range containment uses `ex_ns.min()`/`ex_ns.max()` (not `[0]`/`[-1]`)
because time may be unsorted when multiple stems are appended in discovery order.

### Incremental append positions

When appending data to an existing NC group, the position of new data relative
to existing data determines the write strategy:

| Position | Condition | Write strategy |
|----------|-----------|----------------|
| `AFTER` | `new_min > ex_max` | h5py `resize()` — O(1), no re-read |
| `BEFORE` | `new_max < ex_min` | `_prepend_nc_group()` — h5py resize + chunkwise shift, O(chunk) memory |
| `CONTAINED` | `new_min >= ex_min && new_max <= ex_max` | skip (no write) |
| `OVERLAP_TAIL` | `new_max > ex_max && new_min <= ex_max` | trim new via `ex_ns[-1]` + `_append_to_nc_group()`, O(new) memory |
| `OVERLAP_HEAD` | `new_min < ex_min && new_max <= ex_max` | trim new + `_prepend_nc_group()`, O(chunk) memory |

**Key behavior**: existing data is never modified. On overlap, the new data's
overlapping portion is trimmed and a warning is logged.

### Log-based dedup

`check_file_vs_log(cur, existing_log)` returns a 3-way decision controlling
how a source file is appended:

| Decision | Condition | Action |
|----------|-----------|--------|
| `SKIP` | same `fileName`, `cur.fileChangeTime ≤ existing` | Skip entirely — file not modified |
| `RESUME` | same `fileName`, `cur.fileChangeTime > existing` | Append only tail after existing last time — file was updated |
| `NEW_FILE` | no matching `fileName` in log | Full position compare + append (see [Incremental append positions](#incremental-append-positions)) |

**RESUME details**: when the same source file was updated (newer mtime),
only data after the existing last timestamp is appended. The log is updated
with two rows: original start and new tail end (both with the new
`fileChangeTime`).

### `/param_spans/{tbl}` interval table

Every processed NC file stores processing parameters as an HDF5 sibling group
`/param_spans/{tbl}`.  Each processing run appends a new interval; duplicate
params are not recorded.

The interval table has:

- coord `start` (`datetime64[ns]`) — interval boundaries
- var `params` (str) — sorted key=value text per interval
- var `meta` (str JSON) — metadata per interval

Interval *i* covers `[start[i], start[i+1])` or `[start[i], ∞)` if last.
Written **after** the data write so the NC file already exists.

On re-run with data already covered, only the **latest** interval entry is
compared to the current value (ignoring `raw.time_ranges` lines) — a
mismatch raises `ValueError` with a unified diff.

The params text is built by `_build_filter_params_text()` (`_proc_common.py`)
and contains **all** resolved parameters that affect processed output, sorted
by key:

| Prefix | Source | Config section | Fields |
|--------|--------|----------------|--------|
| `processing.nan_out.` | Process-stage NaN-out thresholds | `processing.nan_out` (`NanOutConfig`) | `min.<var>`, `max.<var>` |
| `processing.pressure.` | Pressure burst cleanup | `processing.pressure` | `bad_p_at_bursts_starts_period` |
| `raw.` | Raw-stage window / thresholds | `raw` (`ConfigRaw`) | `time_ranges`, `min.<var>`, `max.<var>` |
| `processing.binning.` | Raw-binning threshold | `processing.binning` | `dt_min_binning_proc` |
| `coef.` | Prepared coefficients | `coefs` dict (post `prepare_coefs()`) | All keys except `dates`, `Rz`; default-valued entries are filtered on write |
| `schema_version` | Param text schema version | — | `2` |

The comparison on skip strips `raw.time_ranges` lines before comparing —
so changing only the time window (e.g. narrowing `time_ranges`) does NOT
trigger a `ValueError`; only filter or coefficient changes do.  The full
(including `raw.time_ranges`) text is still stored for diagnostic purposes.

**Example** `/param_spans/{tbl}` with two intervals:

| `start` | `params` |
|---|---|
| `2024-01-15T10:00:00` | `coef.Ag=[[1. 0. 0.] ...]` · `processing.nan_out.max.Ax=5` · `raw.time_ranges=[…]` |
| `2024-02-01T09:30:00` | `coef.Ag=[[1. 0. 0.] ...]` · `processing.nan_out.max.Ax=5` · `raw.time_ranges=[…]` |

## `overwrite_db` behavior

| `overwrite_db` | Params changed? | `time_ranges` vs existing | Behavior |
|:---:|:---:|:---:|---|
| `append` | No | subset | **Skip NC** — export TSV only |
| `append` | No | extends | **Append** — append new tail only |
| `append` | Yes | extends | **Append + warn** — keep existing, append new |
| `append` | Yes | contained | **Error** — suggest `write.nc.overwrite_db=splice` |
| `splice` | — | subset | **Splice** — keep outside, replace inside with reprocessed |
| `splice` | — | extends | **Splice** — keep outside, replace/append inside |
| `splice` | — | None | **Splice** — reprocess all from source |
| `trim` | — | subset | **Trim** — delete outside `time_ranges`, no reprocessing |
| `trim` | — | extends | **Trim + append** — trim existing, process/append new |
| `export` | — | any | **Export only** — block NC writes, export TSV |

### Absent text files

When the text file referenced by `raw.path` no longer exists on disk, the
pipeline can still load from `*.raw.nc` via the **raw NC fast-path** — provided:

1. `*.raw.nc` exists and its time range covers `time_ranges`, AND
2. the NC's `/{tbl}/logFiles` group contains a `fileName` entry matching
   the source file (`{parent_dir_name}/{stem}` format, first 255 chars).

When both conditions hold, configs are **not** marked stale and the pipeline
loads `ds_raw` + coefs from `*.raw.nc` as if the text file were present.
Phase 4 (raw NC save) is skipped since the data already resides in the NC.

If neither the text file nor a matching raw NC log entry exists, the config is
marked stale and `FileNotFoundError` is raised during processing (caught by
`process_loading_yaml`).

## Per-file run YAMLs (`@package _global_`)

Each source file gets its own YAML at `cfg_proc/run/{source_stem}.yaml`, starting with
`# @package _global_` so Hydra merges it into the top-level Config.

```yaml
# @package _global_
raw:
  path: "/abs/path/to/@i_01.txt"
  tables: ["incl01"]
coefficients:
  Ag: [[1,0,0],[0,1,0],[0,0,1]]
processing:
  binning:
    dt_bins: [0, 2, 600]
write:
  tsv:
    text_path: "text_output"
```

Override any top-level section (`raw`, `coefficients`, `processing`, `write`, `control`). The
`# @package _global_` directive tells Hydra to merge this YAML's contents at the Config root rather
than under a `run` namespace.

Minimal viable config, azimuth calibration, and filter expansion are
documented in [the configuration guide](../user_guide/configuration.md).

