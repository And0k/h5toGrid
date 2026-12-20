# Configuration Schema and Device Metadata Reference

## CLI keys outside the typed configuration (not in YAML)

| Field | Purpose |
|-------|---------|
| `path_field` = — | Data/config search path — required first CLI argument (optional for the GUI, where the search field sets it)[↓](#path_field) |
| `+input.min_date` = `None` | Processing interval start (an alternative to the `input.time_ranges` start — merged with it when that is set too). |
| `+input.max_date` = `None` | Processing interval end (an alternative to the `input.time_ranges` end — merged with it when that is set too). |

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

## YAML file and command-line configuration fields (typed configuration via Hydra/OmegaConf)

All fields are defined in [`tcm/schema.py`](../../src/tcm/schema.py) via the `Config` dataclass and registered groups
(`input`, `out`, `filter`, `program`).

## `input` — Data source & its initial processing parameters

| Field = Default | Purpose |
|-----------------|---------|
| `path` = — | Absolute path to the data file. Determines probe identity (pcid)[↓](#inputpath) |
| `tables` = `['incl*']` | Table groups in binary (NC/HDF5) input; glob allowed (`incl*` = all inclinometer groups). Auto-derived from the filename for text input. |
| `ids` = `None` | Process only these probe IDs (e.g. `[i01, i_p02]`). Re-run a single problematic probe without touching others. |
| `text_type` = `None` | Column layout variant (`i`, `p`, `b`, `d`, `w`) used by scan/column discovery. Loading derives the probe type from the pcid filename letter. |
| `text_line_regex` = `None` | Custom regex for raw text line parsing. Only needed when auto-detection fails on unusual file formats. |
| `coefs` = see [§coefs](#inputcoefs--calibration-coefficients) | Calibration coefficients and its metadata. Loaded from the calibration file on first run for a specific probe. |
| `date_to_from` = `None` | Two timestamps of one moment — [true, instrument reading]: the difference becomes the clock offset `dt_from_utc`. Fill when the instrument clock is off. |
| `dt_from_utc` = `0` | Offset from UTC in seconds. |
| `time_ranges` = `None` | Processing time window `[start, end, …]` in ISO format. Auto-filled from the data on first run (edges validated against the parsed rows and capped at the current time) — narrow it to process the needed period, give several pairs to skip the gaps between them[↓](#inputtime_ranges) |
| `min` = `{}` | Hard lower bounds on raw sensor values. Rows outside bounds are **removed entirely** (not just NaN'd). `M` expands to `Mx`/`My`/`Mz`[↓](#input-min-max) |
| `max` = `{}` | Hard upper bounds on raw sensor values. Same `M` expansion as `min`[↓](#inputmax) |
| `corr_time_mode` = `True` | Integer-second timestamp handling: `True`/`'increase'` = snap to sub-second grid, `None`/`False` = mask-only (no snap; exact duplicate timestamps keep the first occurrence), `"delete_inversions"` = full outlier cleanup but keep timestamps. |
| `corr_time_outlier_threshold_s` = `0.6` | Spike detection sensitivity (seconds). Lower = stricter. Samples deviating more than this from neighbors are flagged. |
| `dt_interp_between` = `1.5` | Minimum gap (seconds) to distinguish a real data hole from jitter within a burst. |
| `dt_hole_warning` = `600` | Alert threshold for data gaps (seconds). Gaps larger than this trigger a warning. `None` disables. |
| `fs` = `null` | Locked sampling frequency (Hz). When set, overrides the estimate. The GUI offers the determined value in the tksheet for the user to apply; outside the GUI only a warning is logged. |
| `fs_rounding` = `2` | Allowed sampling-frequency precision: the estimate is ceiled **up** to it (higher grid rate ⇒ fewer unplaceable samples). `>1` = decimal places, `0<v≤1` = Hz step, `0`/`None` = exact. Fractional grids are kept. |

Only `coefs` carries the calibration block; all fields have schema defaults.
Field types: [`ConfigIn_InclProc` dataclass](../../src/tcm/schema.py)
(load-stage + calib: `ConfigInCalib_InclProc`).


This fields can be passed through CLI directly or through YAML configs, that live at `cfg_proc/run/{yymmdd_hhmm}@pcid[-comment].yaml` inside the raw data directory. Here:
- `yymmdd_hhmm` — timestamp from `input.time_ranges[0]` (the data window is written there when empty, so an untouched config shows the data start; a user crop overrides it). The corrected **data** file name always uses its own first row instead (absent when not found);
- pcid — canonical identificator, e.g. `i3.txt` → `i03`;
- `-comment` — the source-name part after the pcid (case and `-`/`_` separators normalized:
  `INKL_P05_маг.TXT` → `-маг`) — multiple files of one probe get distinct, collision-free names.
- `@` is **mandatory**: a YAML whose stem lacks it (`i03.yaml`, `000101_0000-i03.yaml`) is ignored,
  even when the pcid would match.
- to **ignore** a YAML reliably, use an explicit-only marker (`-calib`, `-backup…`, `-original…`)
  or wrap the whole stem in parentheses (`(@i03).yaml`); ignored files are not processed and
  never deleted.  Whitespace is not a discovery criterion.
To be applied YAML name should match raw data file name (stem). Full rules:
[Which YAML names are discovered and used](io_formats.md#config-file-matching).


Every run configuration YAML starts with `# @package _global_` so Hydra merges it into the top-level Config.


### `input.path`
Absolute path to the data file.  The filename **determines probe identity** (pcid):
the pipeline extracts the leading type letter (`i` for inclinometer, `w` for wave gauge),
an optional model letter (`p`, `b`, `d`), and the probe number — e.g. `i_01.txt` → pcid
`i01`, `i_p05_data.txt` → pcid `i_p05`.  A wrong filename maps to the wrong table and
wrong coefficients.



### `input.time_ranges`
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
explicitly reprocess with `out.overwrite_db=splice`; extending the window appends
with a warning. [Re-run behavior](config_tuning.md#re-run-behavior).


### `input.dt_from_utc` {#input-dt-from-utc}
#### Detailed

Offset from UTC in seconds:

- positive when the instrument clock is ahead of UTC (subtracted from instrument timestamps to obtain UTC).
- same effect can be achieved with `date_to_from`.
- Time metadata in NetCDF4 (`.nc`) implies UTC, as it follows [CF Conventions](https://cfconventions.org/cf-conventions/cf-conventions.html). If timestamps are not converted to UTC, subsequent data interpretation may be ambiguous.


### `input.min` {#input-min-max}
Hard lower bound on raw sensor values — load-stage **DROP**: entire rows outside
are removed. If you need to preserve lines, use `filter.min`/`max`.

> The shorthand `M` for `Mx`, `My`, `Mz` is automatically expanded at config compose time (can be used on the command line or in yaml configuration). If individual axes are also specified, they take precedence.

```yaml
input:
  max: {M: 500}           # → Mx=500, My=500, Mz=500
  max: {Mx: 500, My: 400} # explicit overrides M for Mx, My; Mz=500 from M
```

### `input.max`
Upper mirror of `min` — same load-stage **DROP** and `M` expansion.

Scan seeds an empty `input.min` / `input.max` with one empty (unset) leaf per
canonical data column reported by `meta_finder.data_proc_funcs.probe_text_file`
(`input.min.Ax`, `input.max.Mx`, …).  Empty leaves are placeholders only: they
are excluded from the dirty snapshot and from
`config_yaml.update_run_yaml` patches, so a scan never writes them to YAML.
User-entered values win over the seeded leaves.

### `input.dt_min_binning_proc`
Threshold (seconds, default `2`) that splits the binning path.  Positive bins
at/below it are binned on raw data and advance the **Binning raw** stage-tree
row; larger bins are binned after velocity/pressure and are charged to the
**Pressure** pass.  The stage-tree `proc` subplan omits **Binning raw** when no
positive bin falls at/below this threshold — stage order and both binning paths:
[Processing Guide §Pipeline stages](../user_guide/processing.md#pipeline-stages).

## `input.coefs` — Calibration coefficients
### Detailed
When generating the configuration, they are copied to it from the coefficients file (the source is written to `input.path': by default, from the program directory)


### Table. Parameters and metadata of coefficients

| Field = Default | Physical meaning |
|-----------------|------------------|
| `Ag` = `[[1.73e-3,0,0],[0,1.73e-3,0],[0,0,1.73e-3]]` | Accelerometer scale matrix: `G = Ag @ (Axyz − Cg)` |
| `Cg` = `[10, 10, 10]` | Accelerometer bias vector |
| `Ah` = Identity | Magnetometer scale matrix: `H = Ah @ (Mxyz − Ch)` |
| `Ch` = `[10, 10, 10]` | Magnetometer bias vector |
| `Rz` = Identity | Sensor-to-instrument alignment rotation matrix for aligning the sensor's Z-axis with the vertical. See [Rz](../methodology/velocity.md#vertical-alignment-r_z) for the mathematical definition. |
| `kVabs` = `[10, −10, −10, −3, 3]` | Trigonometric-series coefs of `Vabs(inclination)`, formula (3) — see [§Velocity computation](../methodology/velocity.md) |
| `P_t` = `None` | Pressure–temperature 2‑D polynomial for `p`‑type probes; when set it supersedes `P`/`PBattery`/`PTemp`[↓](#inputcoefsp_t) |
| `P` = `[0, 1]` | Auxiliary sensor #1 linear correction: `y = P[0] + P[1]·x` |
| `PBattery` = `[0, 1]` | Battery voltage linear correction |
| `PTemp` = `[0, 1]` | Temperature linear correction |
| `azimuth_shift_deg` = `180` | Azimuth° correction: will be added to the resulting direction, and u and v are recalculated based on it [↓](#inputcoefsazimuth_shift_deg) — see [azimuth_shift_deg](../methodology/velocity.md#azimuth-shift-psi_textshift) |
| `dates` = `{}` | Per‑component calibration dates |
| `date` = `None` | Overall calibration date |
| `path` = `tcm/cfg/coef/calibration.h5` (`yaml_export/` when HDF5 is unavailable) | Coefficient source — a directory of per-probe YAMLs or a single HDF5/NC/YAML file[↓](#inputcoefs_path) |
| `kVabs_switch_to_linear` = `70` | Extreme tilt angle° (Θ_last) where the velocity curve switches to the linear tangent [§Velocity computation](../methodology/velocity.md). |
| `calc_version` = `'trigonometric(incl)'` | Velocity calculation method. `trigonometric(incl)` (formulas (1)–(3)) is standard; other variants are experimental — see [§Velocity computation](../methodology/velocity.md). |

Field types and shapes: [`ConfigInCoefs_InclProc` dataclass](../../src/tcm/schema.py). Scalar coefs are stored as 1-elem NC datasets and read back as Python scalars; default-valued coefs are filtered on write.
`P`, `PBattery` and `PTemp` are legacy coefficients kept for file compatibility: the xr-native pipeline computes pressure from `P_t` only.
Resolution priority (own config > `input.coefs.path` file > bundled `yaml_export/` >
dataclass defaults): see [§Coefficient source priority](io_formats.md#coefficient-source-priority).

### `input.coefs.azimuth_shift_deg`

#### Detailed
The azimuth offset can also be redefined based on tilt data in a known direction during `input.calib.time_ranges_azimuth` — see [the configuration guide](../user_guide/configuration.md).
By default, it is close to 180° to compensate for the magnetometer sign inversion (which we always perform).

### `input.coefs.P_t`
Temperature-compensated pressure polynomial — converts raw pressure counts and
temperature into physical pressure.

#### Detailed
2-D polynomial `polyval2d(u, t, P_t)` in raw pressure counts `u`
(`P`/`P_counts`) and temperature `t` (`TempP`, or `Temp` when `TempP` is absent;
corrected by `PTemp`); `P_t[i][j]` multiplies
`u^i·t^j` (six coefficients of total degree ≤ 2). Computed pressure is as
calibrated — referenced to standard atmospheric pressure P0 = 10.1325 dbar.
Formula and provenance: [§Pressure computation](../methodology/pressure.md).

An all-zero 3×3 matrix is treated as **unset**, exactly like `None`: it is
omitted on write and does not suppress the legacy `P`/`PBattery`/`PTemp`
coefficients.

#### Calibration triggers
`input.calib` is a one-shot block. Active content (`g0xyz`, `time_ranges_zeroing`,
`time_ranges_azimuth`, `coordinates`, non-zero `azimuth_add`) runs as a
calibration config; after a successful write the coefficients are persisted to
the normal config, the triggers are cleared, and the old config is renamed with
the `-calib` comment. Retired `-calib` configs are explicit-only for discovery.


### `input.coefs.path` {#inputcoefs_path}
Coefficient source — a directory of per-probe YAMLs or a single YAML file. Or NetCDF/HDF5: the group {g} matching the probe is selected.

#### Detailed

Path to the configuration file. Must contain `input.coefs` coefficients. Possible:

- single coefficient source file: HDF5 (`.h5`), NetCDF4 (`.nc`) or coefficient YAML config (`.yaml`).
- directory of per-probe YAMLs must contain files `{g}.yaml`, where {g} is the probe identifier (`incl_{model#}.yaml`)
- missing/incorrect path — allowed if all required parameters are already set manually (they have priority over file data), another attempt will be made to find the needed coefficients from the bundled `yaml_export/`: [priority chain](io_formats.md#coefficient-source-priority).


## `input.calib` — Process-stage calibration correction

Recalibration: updates the current coefficients in `input.coefs`, after which
the values in `calib` are cleared.
### Detailed
Calibration adjustments can be made during the processing stage — either
based on data or, if loading data is not required (for `g0xyz`,
`coordinates`, `azimuth_add`), before that stage — via the GUI by using the
toggles located to the right of the values.
Applying these changes also removes the `input.calib` values and updates the
dates of the modified `input.coefs` coefficients to the current date.


> The `input.calib` block is a one-shot
> trigger: it is consumed only when the changed coefficients are successfully
> persisted (to the NC source, `raw_db_path`, or the run YAML). Failed runs keep
> the trigger for retry; Where the updated coefficients are written depends on the input source
> and h5py availability — see the [persistence matrix](../user_guide/configuration.md#coefficient-persistence).


### Table: Re-calibration methods

| Field = Default | Description |
|-----------------|------------------|
| `g0xyz` = `None` | Accelerometer vector `[Ax, Ay, Az]` when the device was hanging vertically. Set to compute and override `Rz`[↓](#inputcalibg0xyz) |
| `time_ranges_zeroing` = `[]` | Intervals the instrument hangs plumb. Updates the coefficient [Rz](../methodology/velocity.md#vertical-alignment-r_z), aligning the sensor Z-axis with gravity [↓](#inputcalibtime_ranges_zeroing) |
| `time_ranges_azimuth` = `[]` | Intervals where the instrument was tilted in a known direction. Pipeline calibrates the azimuth shift ([azimuth_shift_deg](../methodology/velocity.md#azimuth-shift-psi_textshift)) from mag+accel unit vectors[↓](#inputcalibtime_ranges_azimuth) |
| `coordinates` = `None` | Station `[Lat, Lon]` — enables magnetic declination correction (true-north velocity directions)[↓](#inputcalibcoordinates) |
| `azimuth_add` = `0` | Add to the **azimuth offset** (calibration coefficient [azimuth_shift_deg](../methodology/velocity.md#azimuth-shift-psi_textshift), °)[↓](#inputcalibazimuth_add) |

### Configuration example

```yaml
input:
  calib:
    time_ranges_zeroing: ["2026-06-25T17:23:30", "2026-06-25T17:25:00"]
    time_ranges_azimuth: ["2026-06-25T17:23:30", "2026-06-25T17:25:00"]
    coordinates: [54.70, 20.51]   # Kaliningrad
    azimuth_add: 2.5              # manual fine-tune
```

Field types: [`ConfigInCalib_InclProc` dataclass](../../src/tcm/schema.py).
Applied by [`tcm._xr.coefs.prepare_coefs`](../../src/tcm/_xr/coefs.py).


### `input.calib.g0xyz`

#### Detailed
Accelerometer vector `[Ax, Ay, Az]` (raw or normalized). Specify this to recalculate and replace [Rz](../methodology/velocity.md#vertical-alignment-r_z), which will substitute the coefficient (`input.coefs.Rz`). If provided, `time_ranges_zeroing` will be ignored.


### `input.calib.time_ranges_zeroing`

#### Detailed
Specify the interval(s) when the device is vertical. The accelerometer vector averaged over these intervals (alternatively, [`input.calib.g0xyz`](#inputcalibg0xyz)) will be used to calculate the rotation matrix `Rz`, which will be used for calculations instead of current one

### `input.calib.time_ranges_azimuth`
Intervals where the instrument was tilted in a **known direction** — pipeline
computes [azimuth_shift_deg](../methodology/velocity.md#azimuth-shift-psi_textshift), °

#### Detailed
`time_ranges_azimuth` specifies the time intervals during which the device was **tilted in a known direction** (e.g., a known northward tilt) for **azimuth calibration**. The [azimuth shift $\psi$](../methodology/velocity.md#azimuth-shift-psi_textshift) is calculated based on the average tilt direction during these intervals (using the existing `azimuth_shift_deg` value). Then, by adding `azimuth_add` (manual offset) and magnetic declination (derived from `calib.coordinates`, if specified), the `azimuth_shift_deg` coefficient is updated ([Updating coefficients via zeroing](../user_guide/configuration.md#updating-coefficients-via-zeroing)). Subsequently, all data within the specified `input.time_ranges` intervals are processed using the new `azimuth_shift_deg` coefficient.

### `input.calib.coordinates`
Station `[Lat, Lon]` in decimal degrees — enables magnetic declination
correction, converting velocity directions from magnetic to true north.
Declination is evaluated for the current date at the station location.

#### Detailed
Magnetic declination° is calculated for the station location at the current date
(via [pygeomag](https://pygeomag.readthedocs.io/en/latest/)). Will be added (along with `input.calib.azimuth_add`) to the [`input.coefs.azimuth_shift_deg`](#inputcoefsazimuth_shift_deg) (and updates the current configuration) before data processing.


### `input.calib.azimuth_add`

#### Detailed
`azimuth_add` — manual offset°, is added to the **azimuth offset** (calibration coefficient [azimuth_shift_deg](../methodology/velocity.md#azimuth-shift-psi_textshift) (along with `input.calib.coordinates` — see order in [`input.coefs.azimuth_shift_deg`](#inputcoefsazimuth_shift_deg)).


## `out` — Output configuration

| Field = Default | Purpose |
|-----------------|---------|
| `db_path` = `None` | Combined multi-probe output (`.proc.nc`) — all probes merged along a `probe` dimension. |
| `avg_db_path` = `None` | Per-probe binned output (`.proc_Avg.nc`) — one group per bin size, probes stacked along the `probe` dimension. |
| `not_joined_db_path` = `None` | Per-probe full-resolution output (`.proc_noAvg.nc`) — every sample preserved. |
| `raw_db_path` = `None` | Raw data archive (`.raw.nc`) — unprocessed readings + calibration coefficients for later reprocessing. |
| `table` = `''` | Override the probe id (pcid) derived from the input filename when generating per-probe configs. Empty = derive from `input.path`. |
| `dt_bins` = `[0, 2, 600, 3600, 7200]` | Time averaging bins (seconds). `0` = full resolution. Multiple values produce separate outputs (e.g. `[0, 600, 3600]` = full + 10 min + 1 h). |
| `dt_bins_min_save_text` = `1` | Minimum averaging bin (s) for the text export (`*.TSV`). Full-resolution data is saved only when this is 0 or None. |
| `split_period` = `''` | Split output into time blocks (e.g. `'1D'` = daily files). Empty = single continuous output. |
| `vsz_targets` = `{raw: false, proc: false, diagnostics: false}` | Boolean opt-in group for Veusz entry-point stub generation (`raw` → `_raw/vsz(range=1D)/{yymmdd_HHMM}@{pcid}.vsz` start/end windows + `vsz(range=full)/…d{N}.vsz` when >500k pts; `proc` → `vsz/@{pcids}.vsz` combined full-range; `diagnostics` → `…_diagnostics.vsz` siblings for `~drawer@i_diagnostics.vsz`). All `false` = disabled; the GUI renders one checkbox per field in a single row. Binning/drawing stays in `veusz_helpers` loader/drawers. |
| `text_path` = `'text_output'` | Directory for TSV output files. Created automatically if missing. |
| `text_date_format` = `'%Y-%m-%d %H:%M:%S.%f'` | Date format string for TSV timestamps. |
| `text_columns` = `[]` | Filter which columns appear in TSV output. Empty = all available. Columns listed but absent from a particular output are silently skipped. |
| `b_all_to_one_col` = `False` | **Not implemented** in the xr-native pipeline (legacy): combined multi-probe TSV always interleaves probes by columns. |
| `b_overwrite_text` = `True` | Overwrite existing TSV files. Set `False` to keep previous exports. |
| `b_split_by_time_ranges` = `False` | **Not implemented** in the xr-native pipeline (legacy). |
| `b_del_temp_db` = `False` | **Not implemented** in the xr-native pipeline (legacy HDF5 temp-store removal). |
| `overwrite_db` = `None` | NC overwrite strategy. `None` = append-only (safe). `"splice"` = replace overlapping, keep rest. `"trim"` = delete outside `time_ranges`. `"export"` = TSV only, no NC writes. See [§overwrite_db](#outoverwrite_db)[↓](#outoverwrite_db) |

Field types: [`ConfigOut_InclProc` dataclass](../../src/tcm/schema.py).

### `out.overwrite_db`

Controls how the pipeline handles existing processed output when re-running.

| `overwrite_db` | Params changed? | `time_ranges` vs existing | Behavior |
|:---:|:---:|:---:|---|
| `None` | No | subset | **Skip NC** — export TSV only |
| `None` | No | extends | **Append** — append new tail only |
| `None` | Yes | extends | **Append + warn** — keep existing, append new |
| `None` | Yes | contained | **Error** — suggest `out.overwrite_db=splice` |
| `"splice"` | — | subset | **Splice** — keep outside, replace inside with reprocessed |
| `"splice"` | — | extends | **Splice** — keep outside, replace/append inside |
| `"splice"` | — | None | **Splice** — reprocess all from source |
| `"trim"` | — | subset | **Trim** — delete outside `time_ranges`, no reprocessing |
| `"trim"` | — | extends | **Trim + append** — trim existing, process/append new |
| `"export"` | — | any | **Export only** — block NC writes, export TSV |

A re-run of the computation (when NetCDF read/write available) with changed parameters inside a
previously written window goes through `"splice"` only.
Full contract (append positions, log-based dedup) —
[re-run behavior](config_tuning.md#re-run-behavior).

## `filter` — Process-stage quality thresholds

`filter` is **process-stage**: values exceeding thresholds become NaN (rows
**kept**, not dropped).  Contrast with `input.min`/`max` — **load-stage DROP**
that removes entire rows.  Same key names may appear in both namespaces with
different semantics; where each threshold runs in the process sequence:
[Processing Guide §Pipeline stages](../user_guide/processing.md#pipeline-stages).

| Field = Default | Purpose |
|-----------------|---------|
| `min` = `{}` | Lower thresholds: readings below the threshold become NaN (rows kept). |
| `max` = `{'g_minus_1': 1, 'h_minus_1': 8}` | Upper thresholds: readings above the threshold become NaN (rows kept)[↓](#filtermax) |
| `bad_p_at_bursts_starts_period` = `''` | Pressure burst cleanup period in pandas format (e.g. `'1h'`). Nulls the first 2 samples of each period group to remove startup artifacts. Empty disables. |

Field types: [`ConfigFilter_InclProc` dataclass](../../src/tcm/schema.py).

### `filter.max`
Upper bounds on process-computed columns — values beyond become NaN (rows kept).

#### Detailed
Threshold keys address process-computed columns: `g_minus_1 = ∥Gxyz∥ − 1`
(gravity magnitude deviation), `h_minus_1 = ∥Hxyz∥ − 1` (magnetic magnitude
deviation); `M` expands to `Mx`/`My`/`Mz` exactly as in `input.min`/`max`.

### Calibration filter extensions (`filter/calib`)

When the calibration entry point uses `filter: calib`, the filter group adds
typed despike overrides:

| Field | Type | Purpose |
|-------|------|---------|
| `blocks` | `List[int]` | Apex despike block sizes (default `[21, 7]`) |
| `offsets` | `List[float]` | Apex despike offset thresholds |
| `std_smooth_sigma` | `float` | Apex despike smoothing sigma |
| `A` | `ConfigFilterChannel` | Per-axis overrides for accelerometer |
| `M` | `ConfigFilterChannel` | Per-axis overrides for magnetometer |
| `no_works_noise` | `Dict[str, float]` | **Reserved** — not read by the pipeline |

## `proc` — Per-entry-point processing parameters (optional)

`proc` is an **optional** group per entry point. Not used in usual processing.

| Entry point | `proc` option | Dataclass | Purpose |
|-------------|--------------|-----------|---------|
| Calibration | `calib` | `ConfigProcCalib` | Maps to `PipelineConfig` fields |
| Spectrum | `spectrum` | `ConfigProcSpectrum` | **Reserved** — spectrum module not ported yet |

## `program` — Runtime flags

| Field = Default | Purpose |
|-----------------|---------|
| `b_interact` = `False` | Legacy CSV/post-processing flag — not read by the xr-native pipeline. |
| `log` = `''` | Log file base for the legacy post-processing entry points only; in the xr-native pipeline the log path derives from `program.return_`. |
| `verbose` = `'INFO'` | Hydra framework verbosity: only `DEBUG` has an effect (enables Hydra's verbose output); it does not set the pipeline logger level. |
| `use_h5` = `'auto'` | Binary I/O policy. `auto` = use if available, skip silently. `off` = disable NC/HDF5. `require` = error if unavailable. `prefer` = warn and fall back. Resolved by [`tcm.policy.IOPolicy`](../../src/tcm/policy.py). |
| `return_` = `'<end>'` | How far to run the processing (e.g. `'<saved_raw>'` — to verify the raw data ingestion). See [Phase-stopping](config_tuning.md#phase-stopping). |
| `plot` = `None` | Plot-window request for `return_='<plot>'`: `time_start`/`time_end`, `max_points` (display budget), `page_rows` (CSV page / NC chunk), `anchor` (`start`/`center`/`end`). Loads + computes, writes nothing. |
| `plot.run_overlay` = `'auto'` | Persisted-output source policy for the plot selector: `off` never offers the output file; `auto` offers it when the RAM guard passes; `on` bypasses the guard. The output entry reads only the visible window from the persisted noAvg NC and is the default when available. |
| `plot.run_overlay_min_free_mb` = `512` | Free-RAM reserve required by `auto` in addition to the estimated output window. |

Field types: [`ConfigProgram` dataclass](../../src/tcm/schema.py).

### `program.return_`

#### Detailed
| `return_` value | Stops after | Typical use |
|:---|:---|:---|
| `<cfg_from_args>` | Config composition (no I/O) | Scan input, generate missing configs |
| `<saved_coefs>` | Coef persistence only | Zeroing/azimuth → save coefs, stop |
| `<saved_raw>` | Raw NC save | Verify raw ingestion |
| `<saved_noavg>` | No-avg output | Diagnostic without full binning |
| `<saved_all>` | All binned NC writes | Skip combined output |
| `<plot>` | Load + coefs + `plot_bundle` | Interactive GUI plotting without writes |
| `<end>` (default) | Full pipeline | Normal processing |

`<gen_names_and_log>` exists in the enum but is reserved: no pipeline phase matches it.

## `metadata` — Device deployment metadata (per-probe `info_devices.yaml`)

Fields describe the instrument deployment and are saved to `info_devices.yaml` above the
raw data directory — the journal accompanying the data.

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
On data scan only: unset elements of `time_range` ↔ `input.time_ranges[[0,-1]]` are bidirectionally synced. When the `input.time_ranges` in the config file is
unset or incomplete, its missing ends are updated from this record. For a config
newly generated by Scan, the GUI overlays its first value and last pair's second
value with existing record edges without making them the default. Details —
[deployment metadata](../user_guide/meta_finder.md#tcm-gui-editor-for-metadata-records).

### `metadata.path` — shown in the GUI
The path for saving the metadata on *`Run`*


#### Detailed
By default, changes will be saved on *`Run`* the processing to the same location they were downloaded from. Don't change the path if you want to save metadata changes in the file that is automatically loaded during scan: `info_devices.yaml` in same directory as the raw data directory (`_raw`).

## See also
> **Behavior tuning** (phase-stopping, time correction modes, column order,
> `overwrite_db`, azimuth calibration, YAML examples) — in [config tuning](config_tuning.md).
> Internals — in [CLI internals](../project_developer_guide/CLI.md).