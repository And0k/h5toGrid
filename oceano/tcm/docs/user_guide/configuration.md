

# Configuration Guide

The pipeline is configured through a layered YAML system built on
[Hydra](https://hydra.cc/) and OmegaConf. This guide covers the practical
aspects of editing configuration. For the exhaustive field reference, see
[Config Reference](../reference/config_reference.md). For behavior decision
tables, see [Config Tuning](../reference/config_tuning.md).

## Config system overview

Five configuration groups control the pipeline, following stage order plus cross-stage run control (`metadata` is a GUI-only per-probe device file, not a `Config` group — see [Reference](../reference/config_reference.md#metadata--device-deployment-metadata-per-probe-infodevicesyaml)):

| Group | What it controls | Key fields |
|-------|------------------|------------|
| `metadata` | Device deployment (GUI only, `info_devices.yaml` per probe) | `path, point, symbol, sea_depth, h_above, lat, lon, time_range, burst_dt, bursts_t, comment` |
| `raw` | Source read, time window, clock correction, raw archive | `path`, `time_ranges`, `time_correction`, `save` |
| `coefficients` | Calibration coefficients and their persistence | `corrections`, `dates` |
| `processing` | Quality thresholds, binning, pressure cleanup | `nan_out`, `binning`, `pressure` |
| `write` | Output targets, text export, Veusz stubs | `nc`, `tsv`, `veusz` |
| `control` | Runtime behavior | `execution`, `plot` |

Probe selection (`ids`) is an override-only root key, not a YAML field: pass `+ids=[i01,i_p02]` on the command line ([CLI keys outside the typed configuration](../reference/config_reference.md#cli-keys-outside-the-typed-configuration-not-in-yaml)).

Configuration is resolved by merging (highest priority last):

1. Bundled defaults (dataclass definitions)
2. `cfg_proc/config.yaml` — optional primary config (overrides bundled defaults)
3. `cfg_proc/run/@{pcid}.yaml` — per-probe YAMLs (override any top-level field)
4. CLI overrides — applied during config composition

## Per-probe YAML files

Each probe's config lives in `cfg_proc/run/{prefix}@{pcid}-{comment}.yaml`.

- The `{prefix}` (e.g. `260624_1730`) is auto-generated from the data's first
  timestamp. If no timestamp is available, the file is simply `@{pcid}.yaml`.
- Everything before the **last** `@` is metadata — ignored for probe identity.
  The `-{comment}` suffix after the pcid stem is also stripped.
- So `@i_01.yaml`, `260624_1730@i_01.yaml`, `@i_01-extra.yaml` all resolve to
  the same probe `i01`.
- The YAML stem is built from the **canonical pcid**, not the raw filename:
  archive member `i3.txt` becomes `i03`, `I_P01_001.txt` becomes `i_p01`.
  The `-{comment}` suffix is the source-name part after the pcid with
  separators normalized (`i_p05-press.TXT` and `INKL_P05_Press.TXT` both →
  `@i_p05-press.yaml`) — files of one probe get distinct config names.
- `processing.run` handles exactly **one** `_raw` anchor. A parent directory
  with several anchors is resolved first via anchor discovery
  (`tcm.anchors.collect_anchors`); the GUI lists the anchors in the path
  field dropdown and runs on the selected one — see
  [Organizing TCM data and metadata per setup](meta_finder.md).

Configs are auto-generated from file discovery and **never overwritten** on
subsequent runs — only missing configs are created, and stale ones (whose
`raw.path` references a deleted file) are regenerated.

**`raw.path` is the real link** between a YAML and its source data file.
The YAML filename is metadata only — the pipeline reads `raw.path` to locate
the data, not the YAML name.

**Deduplication**: when regenerating configs, the pipeline checks if an
existing YAML of the same canonical identity — pcid + comment — already has a
valid `raw.path`. If so, no new YAML is created. A valid config of a
different identity pointing at the same file (renamed/comment-less stem) does
not block the correctly-named YAML. **Configs are never auto-deleted**: a
regenerated config overwrites only a file of the same name; stale configs
(`raw.path` references a deleted file) and copies are kept on disk and
reported as ignored — see the
[matching contract](../reference/io_formats.md#config-file-matching).

## Minimal viable config

The simplest useful per-probe YAML:

```yaml
# @package _global_
raw:
  path: "/abs/path/to/@i_01.txt"
  time_ranges: ["2023-01-15T10:00:00", "2023-01-15T14:30:00"]
coefficients:
  Ag: [[0.00173,0,0],[0,0.00173,0],[0,0,0.00173]]
  Cg: [10,10,10]
processing:
  binning:
    dt_bins: [0, 2, 600]
write:
  tsv:
    text_path: "text_output"
```

The `# @package _global_` directive tells Hydra to merge this YAML at the
Config root rather than under a `run` namespace. Without it, the fields would
be nested under `run.raw.*` instead of `raw.*`.

Typical user edits: replace default `Ag`/`Cg` coefficients with actual
calibration values, narrow `raw.time_ranges` to the deployment period,
set `coefficients.corrections.azimuth.coordinates` for magnetic
declination correction.

## Filter expansion (M shorthand)

`raw.min`/`max` (raw-stage DROP) and `processing.nan_out.min`/`max` (process-stage NaN-out)
both support `M` as a shorthand that expands to `Mx`, `My`, `Mz`
(the stage at which each threshold runs is in
[Processing Guide §Pipeline stages](processing.md#pipeline-stages)):

```yaml
raw:
  max:
    M: 5       # equivalent to Mx: 5, My: 5, Mz: 5
processing:
  nan_out:
    min:
      M: 0.001   # equivalent to min.Mx: 0.001, min.My: 0.001, min.Mz: 0.001
```

This avoids repeating the same threshold for all three magnetometer axes.

## Calibration coefficients

### `coefficients.azimuth_shift_deg`
Corrects the **tilt direction** (azimuth of the inclinometer's
lean) from sensor coordinates to geographic coordinates. Default is `180°` to
compensate the magnetometer sign inversion which program always applied at load time.

### `coefficients.Ag, Cg, Ah, Ch`
Coefficients to find 3D vector of magnetic (h) and gravitation (g) fields in sensor coordinates: the magnetometer determines North direction, the accelerometer defines the tilt plane.

### Calibration procedure

1. **Lab** (ellipsoid fit) — requires full environment (scipy, h5py):
   run `calibration.run.run_calibration` on magnetometer + accelerometer data
   → yields `Ag, Cg, Ah, Ch`.

2. **Tilt zeroing** (`coefficients.corrections.zeroing.time_ranges`) — instrument hangs plumb, data
   recorded → computes `Rz` (rotation matrix aligning sensor Z with gravity —
   see [§Vertical alignment](../methodology/velocity.md#vertical-alignment-r_z)).

3. **Velocity calibration** (in tank/flume) — determines `Vabs.k` (inclination-
   to-velocity polynomial).

4. **Azimuth calibration** (`coefficients.corrections.azimuth.time_ranges`) — instrument tilted in a
   **known direction** (e.g. known to be tilted Northward), data recorded.
   Pipeline computes azimuth shift and writes `azimuth_shift_deg` to YAML —
   see [§Azimuth shift](../methodology/velocity.md#azimuth-shift-psi_textshift) for
   how the offset is applied to the sensor-frame azimuth at read time.

### YAML configuration

```yaml
# All calibrations at once:
raw:
  time_ranges: ["2026-06-25T17:23:30", "2026-06-25T17:25:00"]           # data filter
coefficients:
  azimuth_shift_deg: 180   # default (compensates magnetometer inversion)
  corrections:
    zeroing:
      time_ranges: ["2026-06-25T17:23:30", "2026-06-25T17:25:00"]   # Rz
    azimuth:
      time_ranges: ["2026-06-25T17:23:30", "2026-06-25T17:25:00"]   # azimuth_shift_deg
      coordinates: [54.70, 20.51]   # Kaliningrad (magnetic declination)
      azimuth_add: 2.5             # manual fine-tune
```

**Layering**: `azimuth_add` (manual offset, degrees) and `coordinates` + `data_date`
(magnetic declination via [pygeomag](https://pygeomag.readthedocs.io/en/latest/)) are applied **on top of**
the data-computed azimuth.

## Updating coefficients via zeroing

Two independent zeroing operations, each with its own time window:

| Parameter | What | How | Writes |
|---|---|---|---|
| `coefficients.corrections.zeroing.time_ranges` | Tilt rotation | `orientation.zeroing_rotation()` on accelerometer data | `Rz` ([§Vertical alignment](../methodology/velocity.md#vertical-alignment-r_z)) |
| `coefficients.corrections.azimuth.time_ranges` | Tilt direction azimuth | `orientation.azimuth_shift()` on mag+accel unit vectors | `azimuth_shift_deg` ([§Azimuth shift](../methodology/velocity.md#azimuth-shift-psi_textshift)) |

The azimuth computation uses calibrated unit vectors only (no velocity/magnitude
calculation), so it does not depend on `kVabs` or inclination-to-magnitude
coefficients.

### Zeroing with `g0xyz`

Instead of computing `Rz` from a data interval, you can supply `g0xyz` — the raw
accelerometer vector `[Ax, Ay, Az]` measured when the instrument was at zero tilt:

```yaml
coefficients:
  corrections:
    zeroing:
      g0xyz: [100.5, 50.2, 980.1]   # raw accelerometer at zero tilt
```

When `g0xyz` is set, it **overrides** any existing `Rz` in the coefficients.

In the GUI the two fields are linked: setting `zeroing.time_ranges` (by typing
or by clicking the plot) immediately fills `g0xyz` with the `Ax`/`Ay`/`Az`
means over that interval from the loaded data — shown blue, as defaults —
while editing `g0xyz` by hand resets `time_ranges`, since the vector then no
longer belongs to that window. Applying the `g0xyz` checkbox consumes both
settings — the new `Rz` cannot change the raw data, so nothing is recomputed;
instead the journal reports the check over the window (Θ and mean `Gx`/`Gy`
before vs after calibration, warning when they did not shrink toward
`Gx≈Gy≈0`).

| Method | Input | What it computes | Typical use |
|--------|-------|-----------------|-------------|
| `coefficients.corrections.zeroing.g0xyz` | Single raw accel vector at known zero tilt | Rotation to align sensor Z with gravity | Lab calibration, known plumb reference |
| `coefficients.corrections.zeroing.time_ranges` | Data interval with instrument at rest | Mean tilt rotation from multiple samples | Field zeroing, post-deployment correction |
| `coefficients.corrections.azimuth.time_ranges` | Data interval at known tilt direction | Azimuth shift from mag+accel unit vectors | Field azimuth calibration |

### Coefficient persistence

`coefficients.corrections` triggers are one-shot: after the pipeline (or GUI instant-apply
+ Run) computes `Rz` / `azimuth_shift_deg`, the coefficients are written to the
normal config, the trigger block is consumed, and the config that carried it is
retired as `…-calib.yaml`. Only the normal config's `coefficients` persist.
Failed runs keep triggers for retry and do not abort data processing.
`azimuth_add` / `coordinates` are consumed too (they would otherwise re-add on
top of the stored shift every run).

`-calib` configs are explicit-only for discovery. To hide a config from a Scan,
rename it with a `-calib` comment; rename it back to restore it. Backups use the
marker form `<stem> - backup<yymmdd_HHMM>.yaml` for pre-existing configs and
`<stem> - original<yymmdd_HHMM>.yaml` for newly generated ones, and are never
treated as configs. A write whose serialized text is unchanged produces neither
a file change nor a backup.

Where updated coefs are persisted depends on the input source and environment. Successful
pipeline YAML writes also stamp the changed entries in `coefficients.dates.dates` and set
`coefficients.dates.date` to the latest calibration timestamp; unchanged entries keep their existing
dates.

| Source | h5py available | Updated coefs → |
|--------|:---:|-----------------|
| CSV/TXT | Yes | `*.raw.nc` file (`/{tbl}/coef/` group) |
| NC/HDF5 | Yes | Source NC file (overwritten in-place) |
| Any | No | Run YAML (`cfg_proc/run/@i_01.yaml` under `coefficients`) |
| Any | Yes | Run YAML is **mirrored** whenever one exists (keeps the config readable) |

When no write target exists the pipeline logs a warning and keeps the change
in memory only; the `corrections` triggers are then **not** consumed.
`write.nc.overwrite_db`
controls processed-output regeneration — it does **not** affect coefficient
persistence.

When coefs are written to NC, the log shows how many datasets were overwritten:
```
Coefs saved to ...//incl01: 12 datasets (2 overwritten)
```

A successful YAML write logs a timestamped backup, trigger consumption, and the
update itself:
```
Backup created: @i_01 - backup260909_0121.yaml
Consumed coefficients.corrections in @i_01.yaml
Updated ['coefficients'] in @i_01.yaml
```
The `Coefs prepared for …` status also names one-shot work (e.g. `with manual
azimuth adjustment (azimuth_add/coordinates)`), so `azimuth_add` no longer hides
behind `no zeroing/azimuth adjustments`.

If `coefficients.corrections` is still in the YAML after a run, check: (1) the inspected file
is the processed stem (the log names it: `probe … (from "….yaml")`); (2) a
` - backup…` / ` - original…` sibling exists next to it; (3) the log has the
three lines above.
A leftover trigger re-applies on the next run — `azimuth_add` / `coordinates`
accumulate on top of the stored shift every run they survive.

### Typical zeroing workflow

```bash
# From text CSV — generates config, computes Rz, proceeds with processing
tcm_proc.exe "_raw/*i*.txt" \
  'coefficients.corrections.zeroing.time_ranges=["2026-06-25T17:23:30","2026-06-25T17:25:00"]' \
  'raw.time_ranges=["2026-06-25T17:23:30","2026-06-25T17:25:00"]'

# Zeroing-only (compute Rz, persist coefs, stop — no data processing):
tcm_proc.exe "_raw/*i*.txt" \
  'coefficients.corrections.zeroing.time_ranges=["2026-06-25T17:23:30","2026-06-25T17:25:00"]' \
  'raw.time_ranges=["2026-06-25T17:23:30","2026-06-25T17:25:00"]' \
  'control.execution.return_="<saved_coefs>"'
```

## Coefficient resolution priority

Defined in [Config Reference §`coefficients`](../reference/config_reference.md#inputcoefs--calibration-coefficients)
(`#### Detailed` block). From highest to lowest:

1. `coefficients` in the per-probe YAML
2. `coefficients.path` — shared coefficient file (explicit only, unset by default)
3. Dataclass defaults

## See also

- [Configuration Schema and Device Metadata Reference](../reference/config_reference.md) — all YAML fields with descriptions
- [Config Tuning — Decision Tables & Behavior](../reference/config_tuning.md) — behavior decision tables, overwrite_db
- [Processing Guide](processing.md) — pipeline stages, zeroing workflow
- [Input / Output Format Specification](../reference/io_formats.md) — coefficient source priority, NC storage
