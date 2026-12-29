# Configuration Schema and Device Metadata Reference

The typed configuration model lives in [`tcm/config/`](../../src/tcm/config/__init__.py): one set of
dataclasses is simultaneously the YAML/CLI contract, the pipeline's input model, the GUI tree and the
container for linked parameter documents.  The dotted headings below are the GUI help keys
([`_help.py`](../../src/tcm_gui/_help.py) parses them into tooltips), so every path shown in the tree
has its section here.

## CLI keys outside the typed configuration (not in YAML)

Accepted as Hydra overrides only: `+` keys add a value the schema does not declare, so they are never
written to a run YAML and never rendered in the GUI tree.  Old override spellings are rejected with the
new path in the error message.

| Field | Purpose |
|-------|---------|
| `path_field` = — | Data/config search path — required first CLI argument (optional for the GUI, where the search field sets it)[↓](#path_field) |
| `+ids` = `None` | Run-level probe selection, e.g. `+ids=[i01,i_p02]`. Popped before typed conversion: only a run-level override can select probes, since per-probe YAMLs merge after selection. |
| `+raw.skiprows` = `0` | Rows skipped before the data area when reading a text source (reader override, never persisted). |
| `+raw.b_correct_raw` = `True` | Correct raw text into its `@` sibling on read; `False` reads guarded without creating `@` (reader override). |
| `+raw.path_save_diagnostics` = `'diagnostics'` | Directory under `cfg_proc/` for time-correction diagnostic NPZ/plots; empty disables them (reader override). |
| `+coefficients.PTemp` = — | Pressure-sensor temperature linear correction (`y = PTemp[0] + PTemp[1]·x`, default identity) for the `T`/`Tp` channels and pressure compensation; may also arrive from the coefficient file. Not a model field — flat passthrough to the coefficient dict (override only, never persisted). |
| `+raw.min_date` = `None` | Processing interval start, merged into `raw.time_ranges` when no start is set there. |
| `+raw.max_date` = `None` | Processing interval end, merged into `raw.time_ranges` when no end is set there. |
| `hydra.verbose` = `'INFO'` | Hydra framework verbosity: only `DEBUG` has an effect (enables Hydra's verbose output); it does not set the pipeline logger level. |

### `path_field`

Search path for raw data / their processing configs.

#### Detailed
Processing configurations will be created, if they don't already exist, in the `cfg_proc/run/` subdirectory.
Output files will be in the directory above (if the `_raw` subdirectory is in the path, then above it).

##### Important

Enter the absolute path to the:
- **directory** to search for data with the glob `*i*.txt`, or
- raw file(s) via **glob** (`*i*.txt`) / **regex** (`i.*\.txt`) of file-names, or
- config(s) (must end in **`.yaml`**) — load ready configs directly from the `cfg_proc/run/` subfolder

Expected [input data layout](io_formats.md#directory-layout):
```text
├── _raw\            ← raw data (`.txt`/`.csv`/`.h5`/`.nc`) — REQUIRED
│   └── cfg_proc\
│       └── run\     ← per-probe YAML configs (auto-generated on first scan)
```

## Configuration files and the stage model {#yaml-file-and-command-line-configuration-fields-typed-configuration-via-hydraomegaconf}

Run configurations live at `cfg_proc/run/{yymmdd_hhmm}@{pcid}[-{comment}].yaml` inside the raw data
directory, and every file starts with `# @package _global_` so Hydra merges it into the top-level
`Config`.  Here:
- `yymmdd_hhmm` — timestamp from `raw.time_ranges[0]` (the data window is written there when
  empty, so an untouched config shows the data start; a user crop overrides it). The corrected **data**
  file name always uses its own first row instead (absent when not found);
- pcid — canonical identificator, e.g. `i3.txt` → `i03`;
- `-comment` — the source-name part after the pcid (case and `-`/`_` separators normalized:
  `INKL_P05_маг.TXT` → `-маг`) — multiple files of one probe get distinct, collision-free names.
- `@` is **mandatory**: a YAML whose stem lacks it (`i03.yaml`, `000101_0000-i03.yaml`) is ignored,
  even when the pcid would match.
- to **ignore** a YAML reliably, use an explicit-only marker (`-calib`, `-backup…`, `-original…`)
  or wrap the whole stem in parentheses (`(@i03).yaml`); ignored files are not processed and
  never deleted.  Whitespace is not a discovery criterion.

To be applied, a YAML name should match the raw data file name (stem). Full rules:
[Which YAML names are discovered and used](io_formats.md#config-file-matching).

The top-level sections follow pipeline order; a setting has exactly one owner:

| Document | Model | Serialized as |
|---|---|---|
| Run config | `tcm.config.Config` — `raw`, `coefficients`, `processing`, `write`, `control` | run YAML |
| Linked parameter documents | `ExtensionsConfig` — `calibration` (shared with the calibration CLI and the `cfg_proc/calib/{pcid}.yaml` sidecar), future `spectrum` | never in the run YAML |
| Device deployment metadata | `MetadataDocument` — `path` + ordered intervals (`station`, 11-value array) | `info_devices.yaml` sidecar |

## `raw` — Data source, time correction and raw archive {#input--data-source--its-initial-processing-parameters}

Raw-stage settings mirror the runtime operations Read → Time correction → Merge → Save.  The source
fields describe the read of one source (identity, processing window, raw-stage DROP bounds and the
streaming chunk size), `time_correction` owns the clock, `merge` (batch concatenation) has no settings,
and `save` owns the raw archive and the coefficient documents.

| Field = Default | Purpose |
|-----------------|---------|
| `path` = `None` | Absolute path to the data file. Determines probe identity (pcid)[↓](#inputpath) |
| `tables` = `['incl*']` | Table groups in binary (NC/HDF5) input; glob allowed (`incl*` = all inclinometer groups). Auto-derived from the filename for text input. |
| `pcid_override` = `''` | Override the probe id (pcid) derived from the input filename when generating per-probe configs. Empty = derive from `raw.path`. |
| `text_type` = `None` | Column layout variant (`i`, `p`, `b`, `d`, `w`) used by scan/column discovery. Loading derives the probe type from the pcid filename letter. |
| `blocksize` = `500000` | Streaming read chunk size (rows per CSV chunk) — the per-chunk memory bound. |
| `time_ranges` = `None` | Processing time window `[start, end, …]` in ISO format. Auto-filled from the data on first run (edges validated against the parsed rows and capped at the current time) — narrow it to process the needed period, give several pairs to skip the gaps between them[↓](#inputtime_ranges) |
| `min` = `{}` | Hard lower bounds on raw sensor values. Rows outside bounds are **removed entirely** (not just NaN'd). `M` expands to `Mx`/`My`/`Mz`[↓](#input-min-max) |
| `max` = `{}` | Hard upper bounds on raw sensor values. Same `M` expansion as `min`[↓](#loadreadmax) |
| `dt_hole_warning` = `600` | Alert threshold for data gaps (seconds). Gaps larger than this trigger a warning. `None` disables. |
| `time_correction` | Clock offset, timestamp policy and sampling frequency[↓](#loadtime_correction) |
| `save` | Raw archive and coefficient documents[↓](#rawsave) |

### `raw.path` {#inputpath}

Absolute path to the data file.  The filename **determines probe identity** (pcid):
the pipeline extracts the leading type letter (`i` for inclinometer, `w` for wave gauge),
an optional model letter (`p`, `b`, `d`), and the probe number — e.g. `i_01.txt` → pcid
`i01`, `i_p05_data.txt` → pcid `i_p05`.  A wrong filename maps to the wrong table and
wrong coefficients.

#### Detailed
Name files correctly from the start: the **probe identifier** (pcid) selects the coefficients and the
output suffixes. It is extracted from the leading part of the file name up to the number (characters
`_`/`-` allowed), and consists of the type (`i` — inclinometer, `w` — wave gauge), an optional model
letter (`p`, `b`, `d`) and the probe number.
Files generated with an `@{pcid}` prefix are copies of rows from the original files that passed the
format check; on processing they are taken automatically instead of the analogous files without the
prefix. Example: pcid(`INKL_P05_Press.TXT`) = pcid(`@i_p5`) = `i_p05`.

### `raw.time_ranges` {#inputtime_ranges}

Limit data processing to one or more time windows. New configs are generated
from data edge rows only; when the GUI loads a config newly generated by Scan,
it overlays the first value and the last pair's second value with existing
`info_devices` metadata edges, while the data-edge window stays the hidden
default.

#### Detailed
Pairwise list `[start, end]`: (`[n1, k1, n2, k2, ...]`) of disjoint intervals in ISO format. New configs get their window from the outermost data rows; on Scan, missing ends are then filled from `info_devices` metadata (existing ends are never overwritten). In the GUI, config/metadata values are shown normally while the data-edge window stays the hidden default. Narrow — to process the desired period, specify multiple — for gaps between them.

- The interval end is processed inclusively. If the end of the pair is not specified, everything up to the end is taken.

- In the GUI, a data-derived window is the default window (blue) when it exists; `info_devices` metadata is the fallback when no data window is known. Deleting values and pressing `Enter` (or double-clicking an empty cell) restores the default; deleting and clicking away keeps the cells empty.

- When working with NetCDF, when there is already data (re-run), only new data will be appended:
a changed processing parameter inside an already-written window raises unless you
explicitly reprocess with `write.nc.overwrite_db=splice`; extending the window appends
with a warning. [Re-run behavior](config_tuning.md#re-run-behavior).

### `raw.min` {#input-min-max}

Hard lower bound on raw sensor values — raw-stage **DROP**: entire rows outside
are removed. If you need to preserve lines, use `processing.nan_out.min`/`max`.

> The shorthand `M` for `Mx`, `My`, `Mz` is automatically expanded at config compose time (can be used on the command line or in yaml configuration). If individual axes are also specified, they take precedence.

```yaml
raw:
  max: {M: 500, Mx: 500, My: 400}   # M → Mx/My/Mz = 500; explicit Mx/My win
```

### `raw.max` {#loadreadmax}

Upper mirror of `min` — same raw-stage **DROP** and `M` expansion.

Scan seeds an empty `raw.min` / `raw.max` with one empty (unset) leaf per
canonical data column reported by `meta_finder.data_proc_funcs.probe_text_file`
(`raw.min.Ax`, `raw.max.Mx`, …).  Empty leaves are placeholders only: they
are excluded from the dirty snapshot and from
`config_yaml.update_run_yaml` patches, so a scan never writes them to YAML.
User-entered values win over the seeded leaves.

## `raw.time_correction` {#loadtime_correction}

Clock and sampling-frequency correction: `dt_from_utc` (or its `date_to_from` sugar) shifts instrument
time to UTC, `mode` selects the timestamp policy, and the remaining fields tune spike detection, burst
gaps and the sampling frequency.

| Field = Default | Purpose |
|-----------------|---------|
| `dt_from_utc` = `0` | Offset from UTC in seconds (positive = instrument ahead of UTC)[↓](#input-dt-from-utc) |
| `date_to_from` = `None` | Two timestamps of one moment `[true, instrument]` → sugar for `dt_from_utc`. Fill when the instrument clock is off. |
| `mode` = `'snap'` | Timestamp policy: `snap`, `cleanup`, `interpolate_dup`, `mask`, `off`[↓](#loadtime_correctionmode) |
| `outlier_threshold_s` = `0.6` | Spike detection sensitivity (seconds). Lower = stricter. Samples deviating more than this from neighbors are flagged. |
| `dt_interp_between` = `1.5` | Minimum gap (seconds) to distinguish a real data hole from jitter within a burst. |
| `fs` = `None` | Locked sampling frequency (Hz). When set, overrides the estimate. The GUI offers the determined value in the tksheet for the user to apply; outside the GUI only a warning is logged. |
| `fs_rounding` = `2` | Allowed sampling-frequency precision: the estimate is ceiled **up** to it (higher grid rate ⇒ fewer unplaceable samples). `>1` = decimal places, `0<v≤1` = Hz step, `0`/`None` = exact. Fractional grids are kept. |

### `raw.time_correction.dt_from_utc` {#input-dt-from-utc}
#### Detailed

Offset from UTC in seconds:

- positive when the instrument clock is ahead of UTC (subtracted from instrument timestamps to obtain UTC).
- same effect can be achieved with `date_to_from`.
- Time metadata in NetCDF4 (`.nc`) implies UTC, as it follows [CF Conventions](https://cfconventions.org/cf-conventions/cf-conventions.html). If timestamps are not converted to UTC, subsequent data interpretation may be ambiguous.

### `raw.time_correction.mode` {#loadtime_correctionmode}

Timestamp policy.  Legacy spellings (`True`, `'increase'`, `'delete_inversions'`,
`'interpolate_dup_time'`, `None`, `False`) are migrated once by `tcm.config_migrate`;
full behavior tables: [Time correction modes](config_tuning.md#time-correction-modes).

| Mode | Behavior |
|------|----------|
| `snap` (default) | Snap to the sub-second grid: estimate `fs`, spread surplus samples forward, drop only unplaceable ones. |
| `cleanup` | Full outlier pipeline (trim + spike + backward removal) but keep timestamps. |
| `interpolate_dup` | Display mode: keep every row, spread equal timestamps. |
| `mask` | No snap; mask non-monotone samples only. |
| `off` | Skip time correction entirely. |

## `raw.save`

Persistence targets of the Raw stage.

| Field = Default | Purpose |
|-----------------|---------|
| `raw_db_path` = `None` | Raw data archive (`.raw.nc`) written by the pipeline — unprocessed readings plus calibration coefficients for later reprocessing. |
| `db_paths` = `[]` | Coefficient documents written by the calibration entry point ([Calibration](../python_developer_guide/calibration.md)) — each path receives the calibrated NC coefficient groups. |

## `coefficients` — Calibration coefficients {#inputcoefs--calibration-coefficients}

Coefficients-stage settings: coefficient leaves are direct children
(`Ag`/`P_t`/…), the velocity group `Vabs` nests `k`/`switch_to_linear`/`version`, `path` is the
coefficient source and `corrections` groups the one-shot calibration triggers.  When a configuration is generated the values are copied into it from the
coefficient source; on first run for a probe they are loaded from the calibration file.
`dates` is hidden metadata behind the GUI date cells.  The optional Fit operation is the calibration
extension ([§`extensions.calibration`](#extensionscalibration)).

| Field = Default | Purpose |
|-----------------|---------|
| `path` = *(unset)* | Coefficient document — a directory of per-probe YAMLs or a single HDF5/NC/YAML file; unset = no document search (run-config leaves + defaults)[↓](#inputcoefs_path) |
| `Ag` = `[[1.73e-3,0,0],[0,1.73e-3,0],[0,0,1.73e-3]]` | Accelerometer scale matrix (3×3): `G = Ag @ (Axyz − Cg)` |
| `Cg` = `[10, 10, 10]` | Accelerometer bias vector |
| `Ah` = Identity | Magnetometer scale matrix (3×3): `H = Ah @ (Mxyz − Ch)` |
| `Ch` = `[10, 10, 10]` | Magnetometer bias vector |
| `Rz` = Identity | Rotation matrix aligning the sensor Z axis with the vertical; see [Rz](../methodology/velocity.md#vertical-alignment-r_z) |
| `azimuth_shift_deg` = `180` | Azimuth° correction added to the resulting direction; u and v are recalculated from it[↓](#inputcoefsazimuth_shift_deg) |
| `Vabs` | Velocity magnitude `Vabs(inclination)` group: series `k`, linear-switch angle, method `version`[↓](#coefficients-vabs) |
| `P_t` = `None` | Pressure–temperature 2-D polynomial for `p`-type probes[↓](#inputcoefsp_t) |
| `corrections` | One-shot zeroing/azimuth/auto-fit triggers[↓](#inputcalib) |
| `dates` | Per-component and overall calibration dates (rendered as coefficient cell dates, not rows) |

### Detailed
At generation time the coefficients are copied into the run YAML from the coefficient source (stored in
`coefficients.path` when set; unset by default — no implicit document search).  Scalar coefs are stored as
1-element NC datasets and read back as Python scalars; default-valued coefs are filtered on write.
Resolution priority (own config > `coefficients.path` file >
dataclass defaults): see [§Coefficient source priority](io_formats.md#coefficient-source-priority).

### `coefficients.path` {#inputcoefs_path}

Coefficient source — a directory of per-probe YAMLs or a single YAML file. Or NetCDF/HDF5: the group {g} matching the probe is selected.

#### Detailed

Path to the coefficient document. It must contain the coefficients of `coefficients`. Possible:

- single coefficient source file: HDF5 (`.h5`), NetCDF4 (`.nc`) or coefficient YAML config (`.yaml`).
- directory of per-probe YAMLs must contain files `{g}.yaml`, where {g} is the probe identifier (`incl_{model#}.yaml`)
- missing/incorrect path — allowed if all required parameters are already set manually (they have priority over file data); no other document is searched implicitly: [priority chain](io_formats.md#coefficient-source-priority).

### `coefficients.azimuth_shift_deg` {#inputcoefsazimuth_shift_deg}

#### Detailed
The azimuth offset can also be redefined from tilt data in a known direction during
`coefficients.corrections.azimuth.time_ranges` — see
[the configuration guide](../user_guide/configuration.md).
By default it is close to 180° to compensate for the magnetometer sign inversion (which we always perform).
See [azimuth_shift_deg](../methodology/velocity.md#azimuth-shift-psi_textshift).

### `coefficients.P_t` {#inputcoefsp_t}

Temperature-compensated pressure polynomial — converts raw pressure counts and
temperature into physical pressure.

#### Detailed
2-D polynomial `polyval2d(u, t, P_t)` in raw pressure counts `u`
(`P`/`P_counts`) and temperature `t` (`TempP`, or `Temp` when `TempP` is absent);
`P_t[i][j]` multiplies `u^i·t^j` (six coefficients of total degree ≤ 2). Computed
pressure is as calibrated — referenced to standard atmospheric pressure
P0 = 10.1325 dbar. Formula and provenance:
[§Pressure computation](../methodology/pressure.md).

An all-zero 3×3 matrix is treated as **unset**, exactly like `None`: it is
omitted on write.

## `coefficients.Vabs` {#coefficients-vabs}

Velocity magnitude `Vabs(inclination)` group — theory and formulas:
[§Velocity computation](../methodology/velocity.md).

| Field = Default | Purpose |
|-----------------|---------|
| `k` = `[10, −10, −10, −3, 3]` | Trigonometric-series coefficients of `Vabs(inclination)`, formula (3)[↓](#coefficients-vabs-k) |
| `switch_to_linear` = `70` | Extreme tilt angle° (Θ_last) where the velocity curve switches to the linear tangent[↓](#coefficients-vabs-switch_to_linear) |
| `version` = `'trigonometric(incl)'` | Velocity calculation method. `trigonometric(incl)` (formulas (1)–(3)) is standard; other variants are experimental[↓](#coefficients-vabs-version) |

### `coefficients.Vabs.k` {#coefficients-vabs-k}

#### Detailed
Trigonometric-series coefficients of the load function $`f(\Theta)`$ in formula (3) —
see [§Speed magnitude](../methodology/velocity.md#speed-magnitude).

### `coefficients.Vabs.switch_to_linear` {#coefficients-vabs-switch_to_linear}

#### Detailed
Extreme tilt angle° ($`\Theta_{last}`$): beyond it the $`V(\Theta)`$ curve continues
as the linear tangent at $`\Theta_{last}`$ — see
[§Beyond the maximum tilt](../methodology/velocity.md#beyond-the-maximum-tilt-of-the-calibration-data).

### `coefficients.Vabs.version` {#coefficients-vabs-version}

#### Detailed
Velocity calculation method: `trigonometric(incl)` is standard; other variants are
experimental — see [§Speed magnitude](../methodology/velocity.md#speed-magnitude).

## `coefficients.corrections` — One-shot corrections {#inputcalib}

One-shot coefficient corrections applied during preparation.  Active content (`auto_fit`, `g0xyz`,
`zeroing.time_ranges`, `azimuth.time_ranges`, `coordinates`, non-zero `azimuth_add`) runs as a
calibration config; after a successful write the updated coefficients are persisted to the normal
config, the triggers are cleared, and the old config is renamed with the `-calib` comment.  Retired
`-calib` configs are explicit-only for discovery.

| Field = Default | Description |
|-----------------|-------------|
| `auto_fit` = `False` | Link the probe to its calibration parameter document and run the Fit operation[↓](#coefficientscorrectionsauto_fit) |
| `zeroing` = see below | Vertical-alignment trigger: `g0xyz` or plumb windows[↓](#coefficientscorrectionszeroing) |
| `azimuth` = see below | Azimuth trigger: known-direction windows, station coordinates, manual offset[↓](#coefficientscorrectionsazimuth) |

### Detailed
Calibration adjustments can be made during the processing stage — either based on data or, if loading
data is not required (for `g0xyz`, `coordinates`, `azimuth_add`), before that stage — from the GUI using
the toggles to the right of the values. Applying these changes also clears the triggers and updates the
dates of the modified coefficients to the current date.

> The corrections block is a one-shot trigger: it is consumed only when the changed coefficients are
> successfully persisted (to the NC source, `raw.save.raw_db_path`, or the run YAML). Failed
> runs keep the trigger for retry; where the updated coefficients are written depends on the input
> source and h5py availability — see the
> [persistence matrix](../user_guide/configuration.md#coefficient-persistence).

### `coefficients.corrections.auto_fit`

Links this probe to the calibration parameter document (`extensions.calibration`, sidecar
`cfg_proc/calib/{pcid}.yaml`) and inserts the `Fit` operation into the Coefficients stage.
Cleared after a successful coefficient write.

## `coefficients.corrections.zeroing`

Vertical alignment: a known accelerometer vector or the intervals the instrument hangs plumb.

| Field = Default | Description |
|-----------------|-------------|
| `g0xyz` = `None` | Accelerometer vector `[Ax, Ay, Az]` at zero flow; manual or auto-filled from `zeroing.time_ranges`; recomputes `Rz`[↓](#inputcalibg0xyz) |
| `time_ranges` = `[]` | Intervals the instrument hangs plumb; updates [`Rz`](../methodology/velocity.md#vertical-alignment-r_z)[↓](#inputcalibzeroing-time_ranges) |

### `coefficients.corrections.zeroing.g0xyz` {#inputcalibg0xyz}

#### Detailed
Accelerometer vector `[Ax, Ay, Az]` (raw or normalized) that you measured while the flow
velocity was zero. When `zeroing.time_ranges` is set, it is filled automatically with the
means of `Ax`, `Ay`, `Az` over those intervals. Specify it to recompute and replace
`coefficients.Rz`, which should bring the components to `Gx≈Gy≈0`.

### `coefficients.corrections.zeroing.time_ranges` {#inputcalibzeroing-time_ranges}

#### Detailed
Specify the interval(s) when the device is vertical. The accelerometer vector averaged over these
intervals (alternatively, [`g0xyz`](#inputcalibg0xyz)) is used to calculate the rotation matrix `Rz`,
which is used for the calculations instead of the current one.

## `coefficients.corrections.azimuth`

Azimuth calibration: known-direction tilt windows, station coordinates (magnetic declination) and a
manual offset.

| Field = Default | Description |
|-----------------|-------------|
| `time_ranges` = `[]` | Intervals where the instrument was tilted in a known direction; the azimuth shift is calibrated from mag+accel unit vectors[↓](#inputcalibazimuth-time_ranges) |
| `coordinates` = `None` | Station `[Lat, Lon]` — enables magnetic declination correction (true-north velocity directions)[↓](#inputcalibcoordinates) |
| `azimuth_add` = `0` | Add to the **azimuth offset** ([`azimuth_shift_deg`](../methodology/velocity.md#azimuth-shift-psi_textshift), °)[↓](#inputcalibazimuth_add) |

```yaml
coefficients:
  corrections:
    zeroing:
      time_ranges: ["2026-06-25T17:23:30", "2026-06-25T17:25:00"]
    azimuth:
      time_ranges: ["2026-06-25T17:23:30", "2026-06-25T17:25:00"]
      coordinates: [54.70, 20.51]   # Kaliningrad
      azimuth_add: 2.5             # manual fine-tune
```

### `coefficients.corrections.azimuth.time_ranges` {#inputcalibazimuth-time_ranges}

Intervals where the instrument was tilted in a **known direction** — the pipeline
computes [azimuth_shift_deg](../methodology/velocity.md#azimuth-shift-psi_textshift), °.

#### Detailed
`time_ranges` specifies the time intervals during which the device was **tilted in a known
direction** (e.g., a known northward tilt) for **azimuth calibration**. The
[azimuth shift $\psi$](../methodology/velocity.md#azimuth-shift-psi_textshift) is calculated based on
the average tilt direction during these intervals (using the existing `azimuth_shift_deg` value). Then,
by adding `azimuth_add` (manual offset) and magnetic declination (derived from
`azimuth.coordinates`, if specified), the `azimuth_shift_deg` coefficient is updated
([Updating coefficients via zeroing](../user_guide/configuration.md#updating-coefficients-via-zeroing)).
Subsequently, all data within the specified `raw.time_ranges` intervals are processed using the
new `azimuth_shift_deg` coefficient.

### `coefficients.corrections.azimuth.coordinates` {#inputcalibcoordinates}

Station `[Lat, Lon]` in decimal degrees — enables magnetic declination
correction, converting velocity directions from magnetic to true north.
Declination is evaluated for the current date at the station location.

#### Detailed
Magnetic declination° is calculated for the station location at the current date
(via [pygeomag](https://pygeomag.readthedocs.io/en/latest/)). It is added (together with
`azimuth.azimuth_add`) to the current
[`azimuth_shift_deg`](#inputcoefsazimuth_shift_deg) (and updates the current configuration) before
data processing.

### `coefficients.corrections.azimuth.azimuth_add` {#inputcalibazimuth_add}

#### Detailed
`azimuth_add` — manual offset°, added to the **azimuth offset** (the calibration coefficient
[azimuth_shift_deg](../methodology/velocity.md#azimuth-shift-psi_textshift)) together with the
magnetic declination from `azimuth.coordinates` — the application order is described in
[`azimuth_shift_deg`](#inputcoefsazimuth_shift_deg).

## `coefficients.dates`

Per-component and overall calibration dates.  Hidden from the tree: rendered as the date cells of the coefficient rows.

| Field = Default | Description |
|-----------------|-------------|
| `dates` = `{}` | Per-component calibration dates (`{coef name: ISO date}`) |
| `date` = `None` | Overall calibration date (latest of the component dates) |

## `processing` — Process-stage thresholds {#filter--process-stage-quality-thresholds}

Process-stage settings for the runtime operations NaN out → Binning raw → Velocity → Pressure → Binning calc.

| Field = Default | Purpose |
|-----------------|---------|
| `nan_out` | Thresholds whose exceeded readings become NaN (rows kept)[↓](#processingnan_out) |
| `binning` | Averaging bins and the raw-binning threshold[↓](#processingbinning) |
| `pressure` | Pressure burst cleanup[↓](#processingpressure) |

`processing.nan_out` is **process-stage**: values exceeding thresholds become NaN (rows
**kept**, not dropped).  Contrast with `raw.min`/`max` — **raw-stage DROP**
that removes entire rows.  Same key names may appear in both namespaces with
different semantics.

## `processing.nan_out`

| Field = Default | Purpose |
|-----------------|---------|
| `min` = `{}` | Lower thresholds: readings below the threshold become NaN (rows kept). |
| `max` = `{'g_minus_1': 1, 'h_minus_1': 8}` | Upper thresholds: readings above the threshold become NaN (rows kept)[↓](#filtermax) |

### `processing.nan_out.max` {#filtermax}

Upper bounds on process-computed columns — values beyond become NaN (rows kept).

#### Detailed
Threshold keys address process-computed columns: `g_minus_1 = ∥Gxyz∥ − 1`
(gravity magnitude deviation), `h_minus_1 = ∥Hxyz∥ − 1` (magnetic magnitude
deviation); `M` expands to `Mx`/`My`/`Mz` exactly as in `raw.min`/`max`.

## `processing.binning`

Time-averaging bins.

| Field = Default | Purpose |
|-----------------|---------|
| `dt_min_binning_proc` = `2` | Threshold (s) splitting raw-side from processed-side binning[↓](#processingbinningdt_min_binning_proc) |
| `dt_bins` = `[0, 2, 600, 3600, 7200]` | Time averaging bins (seconds). `0` = full resolution. Multiple values produce separate outputs (e.g. `[0, 600, 3600]` = full + 10 min + 1 h). |
| `dt_bins_min_save_text` = `1` | Minimum averaging bin (s) for the text export (`*.TSV`). Full-resolution data is saved only when this is 0 or None. |

### `processing.binning.dt_min_binning_proc`

Threshold (seconds, default `2`) that splits the binning path.  Positive bins
at/below it are binned on raw data and advance the **Binning raw** stage-tree
row.  Larger bins are averaged **after** the velocity/pressure computations, in
their own **Binning calc** pass (`binning_calc`); the pressure computation is one
of those post-binning computations, not the owner of the averaging.  The
stage-tree subplan omits **Binning raw** when no positive bin falls at/below this
threshold — stage order and both binning paths:
[Processing Guide §Pipeline stages](../user_guide/processing.md#pipeline-stages).

## `processing.pressure`

| Field = Default | Purpose |
|-----------------|---------|
| `bad_p_at_bursts_starts_period` = `None` | Pressure burst cleanup period in pandas format (e.g. `'1h'`). Nulls the first 2 samples of each period group to remove startup artifacts. Empty disables. |

## `write` — Output configuration {#out--output-configuration}

Write-stage settings for the runtime operations NC → TSV → Combine.

| Field = Default | Purpose |
|-----------------|---------|
| `nc` | Processed database family and its overwrite policy[↓](#writenc) |
| `tsv` | Text export targets[↓](#writetsv) |
| `veusz` | Veusz entry-point stub opt-ins[↓](#writeveusz) |

`combine` has no settings of its own: it is derived from `write.nc.db_path` plus positive bins.

## `write.nc`

NetCDF targets; all paths are default-resolved by `PathLayout` when unset.

| Field = Default | Purpose |
|-----------------|---------|
| `not_joined_db_path` = `None` | Per-probe full-resolution output (`.proc_noAvg.nc`) — every sample preserved. |
| `avg_db_path` = `None` | Per-probe binned output (`.proc_Avg.nc`) — one group per bin size, probes stacked along the `probe` dimension. |
| `db_path` = `None` | Combined multi-probe output (`.proc.nc`) — all probes merged along a `probe` dimension. |
| `overwrite_db` = `'append'` | NC overwrite strategy: `append` (safe), `splice`, `trim` or `export`[↓](#outoverwrite_db) |

### `write.nc.overwrite_db` {#outoverwrite_db}

Controls how the pipeline handles existing processed output when re-running.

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

A re-run of the computation (when NetCDF read/write available) with changed parameters inside a
previously written window goes through `splice` only.
Full contract (append positions, log-based dedup) —
[re-run behavior](config_tuning.md#re-run-behavior).

## `write.tsv`

Text export.

| Field = Default | Purpose |
|-----------------|---------|
| `text_path` = `'text_output'` | Directory for TSV output files. Created automatically if missing. |
| `text_date_format` = `'%Y-%m-%d %H:%M:%S.%f'` | Date format string for TSV timestamps. |
| `text_columns` = `[]` | Filter which columns appear in TSV output. Empty = all available. Columns listed but absent from a particular output are silently skipped. |
| `split_period` = `None` | Split output into time blocks (e.g. `'1D'` = daily files; pandas offset alias). Empty/None = single continuous output. |
| `b_overwrite_text` = `True` | Overwrite existing TSV files. Set `False` to keep previous exports. |

## `write.veusz`

Veusz entry-point opt-ins — one bool per target; all `False` = disabled. The GUI renders one checkbox
per field in a single row.

| Field = Default | Purpose |
|-----------------|---------|
| `raw` = `False` | `raw` → `_raw/vsz(range=1D)/{yymmdd_HHMM}@{pcid}.vsz` start/end windows + `vsz(range=full)/…d{N}.vsz` when >500k pts |
| `proc` = `False` | `proc` → `vsz/@{pcids}.vsz` combined full-range |
| `diagnostics` = `False` | `diagnostics` → `…_diagnostics.vsz` siblings for `~drawer@i_diagnostics.vsz` |

Binning/drawing stays in the `veusz_helpers` loader/drawers.

## `control` — Runtime flags {#program--runtime-flags}

Cross-stage run control — not a stage of the pipeline.

| Field = Default | Purpose |
|-----------------|---------|
| `execution` | How far to run and which binary backend to use[↓](#controlexecution) |
| `plot` | Persisted-output plot source policy[↓](#controlplot) |

## `control.execution`

| Field = Default | Purpose |
|-----------------|---------|
| `return_` = `'<end>'` | How far to run the processing (e.g. `'<saved_raw>'` — to verify the raw data ingestion). See [Phase-stopping](config_tuning.md#phase-stopping)[↓](#controlexecutionreturn_) |
| `use_h5` = `'auto'` | Binary I/O policy. `auto` = use if available, skip silently. `off` = disable NC/HDF5. `require` = error if unavailable. `prefer` = warn and fall back. Resolved by [`tcm.policy.IOPolicy`](../../src/tcm/policy.py). |

### `control.execution.return_`

#### Detailed
| `return_` value | Stops after | Typical use |
|:---|:---|:---|
| `<cfg_from_args>` | Config composition (no I/O) | Scan input, generate missing configs |
| `<saved_coefs>` | Coef persistence only | Zeroing/azimuth → save coefs, stop |
| `<saved_raw>` | Raw NC save | Verify raw ingestion |
| `<saved_noavg>` | No-avg output | Diagnostic without full binning |
| `<saved_all>` | All binned NC writes | Skip combined output |
| `<plot>` | Raw + coefs + `plot_bundle` | Interactive GUI plotting without writes |
| `<end>` (default) | Full pipeline | Normal processing |

Any other value (e.g. the legacy `<gen_names_and_log>`) matches no phase and runs to the end.

## `control.plot`

| Field = Default | Purpose |
|-----------------|---------|
| `run_overlay` = `'auto'` | Persisted-output source policy for the plot selector: `off` never offers the output file; `auto` offers it when the RAM guard passes; `on` bypasses the guard. The output entry reads only the visible window from the persisted noAvg NC and is the default when available. |
| `run_overlay_min_free_mb` = `512` | Free-RAM reserve required by `auto` in addition to the estimated output window. |

## `extensions` — Per-entry-point parameter documents {#proc--per-entry-point-processing-parameters-optional}

Runtime composition of documents linked to a probe (`ExtensionsConfig`): never serialized in the run
YAML, rendered under its own root by the same model walker.  The calibration document is shared by the
GUI sidecar (`cfg_proc/calib/{pcid}.yaml`), the calibration CLI and the probe's `Fit` operation; the
spectrum document is a placeholder whose fields are real but whose port is deferred.

### `extensions.calibration`

Calibration parameter document (`CalibrationConfig`): channel selection, raw-stage overrides, despiking and the fit.

#### `extensions.calibration.channels`

Sensor channel groups to fit (`M` magnetometer, `A` accelerometer); default both.

#### `extensions.calibration.data`

Load-stage overrides for the calibration only; `None` inherits the run config.

##### `extensions.calibration.data.time_ranges`

Processing window override for the calibration read.

##### `extensions.calibration.data.min`

Lower DROP bound override for the calibration read.

##### `extensions.calibration.data.max`

Upper DROP bound override for the calibration read.

##### `extensions.calibration.data.tables`

Binary table groups override for the calibration read.

##### `extensions.calibration.data.text_type`

Text column-layout override for the calibration read.

##### `extensions.calibration.data.mode`

Timestamp-policy override (`raw.time_correction.mode`).

##### `extensions.calibration.data.dt_from_utc`

Clock-offset override in seconds.

#### `extensions.calibration.despike` {#calibration-filter-extensions-filtercalib}

Per-channel despiking of the calibration data.

##### `extensions.calibration.despike.apex`

Shared apex despike defaults for every axis.

###### `extensions.calibration.despike.apex.blocks`

Apex despike block sizes (default `[21, 7]`).

###### `extensions.calibration.despike.apex.offsets`

Apex despike offset thresholds (default `[1.5, 2]`).

###### `extensions.calibration.despike.apex.std_smooth_sigma`

Apex despike smoothing sigma (default `4`).

##### `extensions.calibration.despike.A`

Per-axis accelerometer overrides.  `A.x`, `A.y`, `A.z` are each an `ApexConfig`; `None` inherits the
apex default.

###### `extensions.calibration.despike.A.x`

X-axis override.  Its leaves mirror `apex` (`blocks`, `offsets`, `std_smooth_sigma`) and have no
separate sections.

###### `extensions.calibration.despike.A.y`

Y-axis override, same fields and inheritance as `A.x`.

###### `extensions.calibration.despike.A.z`

Z-axis override, same fields and inheritance as `A.x`.

##### `extensions.calibration.despike.M`

Per-axis magnetometer overrides, same shape and inheritance as `A`.

###### `extensions.calibration.despike.M.x`

X-axis override, same fields and inheritance as `A.x`.

###### `extensions.calibration.despike.M.y`

Y-axis override, same fields and inheritance as `A.x`.

###### `extensions.calibration.despike.M.z`

Z-axis override, same fields and inheritance as `A.x`.

##### `extensions.calibration.despike.limits`

Process-stage thresholds applied before fitting (rows kept, values NaN'd).

###### `extensions.calibration.despike.limits.min`

Lower threshold override.

###### `extensions.calibration.despike.limits.max`

Upper threshold override (same vocabulary as `processing.nan_out`).

###### `extensions.calibration.despike.limits.bad_p_at_bursts_starts_period`

Pressure burst cleanup override for the calibration data.

#### `extensions.calibration.fit`

The `Fit` operation: robust or legacy rejection, diagnostics and plots.

##### `extensions.calibration.fit.robust`

Robust (MAD) Li-Griffiths fit parameters.

###### `extensions.calibration.fit.robust.robust`

Use the robust fit (default `True`); `False` selects the legacy distance-threshold schedule.

###### `extensions.calibration.fit.robust.weighted`

Weighted fit for uneven angular coverage (robust path only).

###### `extensions.calibration.fit.robust.mad_threshold`

MAD multiplier for outlier rejection (4 ≈ 2.7σ).

###### `extensions.calibration.fit.robust.n_iterations`

Number of fit/reject iterations.

###### `extensions.calibration.fit.robust.field_magnitude`

Known reference magnitude (IGRF for `M`, gravity for `A`); `1.0` = unit sphere.

##### `extensions.calibration.fit.plots`

Diagnostic figure projections.

###### `extensions.calibration.fit.plots.calibration_projection`

Projection of the ellipsoid-fit figure (`sphere` or `mollweide`).

###### `extensions.calibration.fit.plots.coverage_projection`

Projection of the coverage figure (`sphere` or `mollweide`).

##### `extensions.calibration.fit.legacy_rejection`

Progressive distance-threshold schedule used when `robust=False`.

###### `extensions.calibration.fit.legacy_rejection.dist_outliers_max_pct`

Maximum outlier percentage accepted per pass.

###### `extensions.calibration.fit.legacy_rejection.dist_check_range`

Distance-threshold search range.

###### `extensions.calibration.fit.legacy_rejection.dist_check_steps`

Number of threshold steps in the search range.

### `extensions.spectrum`

Spectrum extension placeholder: the window and band fields are real, the port is deferred.

#### `extensions.spectrum.windows`

Spectral windowing parameters.

##### `extensions.spectrum.windows.overlap`

Fractional window overlap (default `0.5`).

##### `extensions.spectrum.windows.time_intervals_center`

Window center times; `None` = every window of the record.

##### `extensions.spectrum.windows.dt_interval`

Window length as a pandas period alias; `None` = one window.

#### `extensions.spectrum.bands`

Frequency band limits (Hz).

##### `extensions.spectrum.bands.fmin`

Lower band edge; `None` = no lower limit.

##### `extensions.spectrum.bands.fmax`

Upper band edge; `None` = no upper limit.

## `metadata` — Device deployment metadata (per-probe `info_devices.yaml`) {#metadata--device-deployment-metadata-per-probe-infodevicesyaml}

Fields describe the instrument deployment and are saved to `info_devices.yaml` above the
raw data directory — the journal accompanying the data.  The editor model is
`MetadataDocument`: `path` plus ordered `MetadataInterval` entries (`station` and an 11-value array,
stored unchanged; `time_range` reads indices 6–7).

| Field = Default | Indices | Purpose |
|-----------------|---------|---------|
| `point` = `?` | 0 | Station point identifier |
| `symbol` = `?` | 3 | Modification / instrument symbol (e.g. `↟`) |
| `sea_depth` = `?` | 1 | Sea depth (m) |
| `h_above` = `?` | 2 | Height above bottom (m) |
| `lat` = `?` | 4 | Latitude, decimal degrees |
| `lon` = `?` | 5 | Longitude, decimal degrees |
| `time_range` = `?` | 6, 7 | The start and end of the correct operation of the device at the station[↓](#metadatatime_range) |
| `burst_dt` = `?` | 8 | Duration of the active (continuous) recording (s) when working with interruptions |
| `bursts_t` = `?` | 9 | Recording start period (s) when working with interruptions |
| `comment` = `?` | 10 | Free-form comment |


### Detailed

[Device deployment metadata](../user_guide/meta_finder.md#device-metadata-file), stored in `info_devices.yaml` as an 11-element array or less: a trailing NaN after the 8th element is not written. `?, -, "", ~` are equivalent to NaN, written in YAML as `~`. GUI write-back keeps the loaded scalar types of unchanged cells (an integer `point` or quoted numeric text is not coerced); numeric fields accept `NaN`/`inf`, while free-form fields stay text.

`?, -, "", ~` are equivalents of missing data (NaN — written to YAML as `~`; an all-NaN tail after the 8th element is not written at all).

> In the GUI the rows are paired: `point, symbol | sea depth, h_above | lat, lon | time_range | burst_dt/t | comment`. You can specify your own save path, not the one from which metadata is loaded when searching for data.
>
> **Several deployment intervals** (nested `info_devices.yaml` entry — *Multiple intervals* in the [meta_finder I/O formats](../../../meta_finder/docs/reference/io_formats.md)) render the paired rows under autonumbered **`setup`** sublevels (`0`, `1`, …), each labelled by its station key; a single interval stays flat (no `setup` level is shown).

### `metadata.time_range`

#### Detailed
Does not affect the current processing interval — a record for the deployment journal
`info_devices.yaml` only.
On data scan only: unset elements of `time_range` ↔ `raw.time_ranges[[0,-1]]` are bidirectionally synced. When the `raw.time_ranges` in the config file is
unset or incomplete, its missing ends are updated from this record. For a config
newly generated by Scan, the GUI overlays its first value and last pair's second
value with existing record edges without making them the default. Details —
[deployment metadata](../user_guide/meta_finder.md#tcm-gui-editor-for-metadata-records).

### `metadata.path` — shown in the GUI

The path for saving the metadata on *`Run`*.

#### Detailed
By default, changes will be saved on *`Run`* of the processing to the same location they were downloaded from. Don't change the path if you want to save metadata changes in the file that is automatically loaded during scan: `info_devices.yaml` in same directory as the raw data directory (`_raw`).

## See also
> **Behavior tuning** (phase-stopping, time correction modes, column order,
> `overwrite_db`, azimuth calibration, YAML examples) — in [config tuning](config_tuning.md).
> **Run YAML write path** (patches, backups, calibration retirement) — in [Run YAML Write Path](config_yaml.md).
> **I/O formats** (coefficient documents, NC storage, output files) — in [Input / Output Format Specification](io_formats.md).
> Internals — in [CLI internals](../project_developer_guide/CLI.md).

