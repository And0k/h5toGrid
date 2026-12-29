# Processing Guide

How the `processing.run` entry point turns raw data into NetCDF/TSV output:
entry points → per-config pipeline → the parameters that branch it. Each step
links to the authoritative contract instead of restating it
([Config Tuning](../reference/config_tuning.md) for decision tables,
[Configuration Guide](configuration.md) for setup, [Config Reference](../reference/config_reference.md)
for field definitions, [CLI Internals](../project_developer_guide/CLI.md) for implementation).

## Entry points

- **`processing.run`** — data-directory path: discover source files, generate
  missing/stale YAMLs, filter, then dispatch each config to `run_processing`.
  The `raw.path` value selects the mode:
  - **directory / glob / regex** → discover files and generate configs
  - **`…/(stem).yaml`** → process only existing configs matching the stem filter,
    skipping generation ([Config filtering](../reference/config_tuning.md#config-filtering))
  - **concrete data file** → match against each YAML's resolved `raw.path`
- **`processing.run_processing`** — one per-probe YAML config; runs the flow below.
  Also the direct entry for programmatic calls, e.g.
  `cli.call_in_raw_dir(processing.run, raw={"path": "<dir>/cfg_proc/run/(<stem>).yaml"})`
  ([usage examples](../python_developer_guide/examples.py)).
- **`calibration.run.run_calibration`** — lab ellipsoid fit producing
  `Ag`/`Cg`/`Ah`/`Ch`; a **separate pipeline** writing to HDF5 only —
  [Calibration developer guide](../python_developer_guide/calibration.md).
- **Binary input** (`.nc`/`.h5`): a full run calls `run_processing` per table,
  skipping discovery, config generation, and setup-metadata sync entirely.
  A GUI Scan (`return_=<cfg_from_args>`) instead runs the shared sweep above:
  every probe with a table in the file gets a tab — its best existing config
  (the binary file itself first, then its txt original), generated when absent.

## Pipeline flow (per config, `run_processing`)

1. **Resolve probe identity** — `pcid` from the `raw.path` stem or `raw.tables[0]`
   ([`raw.path`](../reference/config_reference.md#inputpath)).
2. **Phase 1 — Raw** — chunked CSV parse + time correction, or direct NC/HDF5.
   Raw text files are first sanitised into `@`-files
   ([CSV correction](../reference/io_formats.md#csv-correction)).
   *Branches*: [time-correction mode](#time-correction-mode), raw-NC fast-path.
3. **Phase 2 — Compute coefs** — `prepare_coefs()` turns `coefficients.corrections` + raw data
   into `Rz` / `azimuth_shift_deg` ([Calibration & coefficients](#calibration--coefficients)).
4. **Phase 3 — Persist coefs** — changed `coefficients` written to NC and/or run YAML;
   the `corrections` triggers are consumed ([Coefficient persistence](#coefficient-persistence)).
5. **Phase 4 — Process** — `_xr.physical.process()`: raw-side binning, then apply
   `Ag`/`Cg`/`Ah`/`Ch`/`Rz`, `v_abs_from_incl(kVabs)`, pressure `P_t`, and finally
   the averaging of the computed channels (`binning_calc`)
   ([Pipeline stages](#pipeline-stages)).
6. **Phase 5 — Persist outputs** — raw/noAvg/binned NC + TSV, governed by
   [`write.nc.overwrite_db`](#overwrite_db-mode) and
   [re-run behavior](../reference/config_tuning.md#re-run-behavior). The phase
   closes with one `Persisted …` or `No new output …` line carrying saved paths
   and skipped reasons ([write completion messages](console_messages.md#write-completion-messages)).
7. **Phase 6 — Combine** — `_combine_probes()` merges per-probe groups along `probe`
   ([Combined multi-probe output](#combined-multi-probe-output)).

### Pipeline stages

Inside `physical.process()`:

1. **NaN out** — NaN-out above `processing.nan_out.min`/`max` (rows kept), unlike
   `raw.min`/`max` which DROP rows at load.
2. **Binning raw** — `resample(time=dt_bin).mean()` for positive bins at/below
   `processing.binning.dt_min_binning_proc`.
3. **Velocity** — apply `Ag`/`Cg`/`Ah`/`Ch`; velocity from inclination (`kVabs`);
   polar → Cartesian. Order: `Rz` → `fG(Ag,Cg)` → `fInclination` →
   `v_abs_from_incl(kVabs)` → `azimuth_shift_deg` → `polar2dekart`.
4. **Pressure** — 2-D polynomial (`P_t`) + burst filtering (the nulled-point
   count is logged).
5. **Binning calc** (`binning_calc`) — the averaging of the already computed
   channels: `resample(time=dt_bin).mean()` with a valid-sample NaN threshold for
   the larger bins.  Large time intervals are binned **after** the
   velocity/pressure computations; the pressure computation is one of those
   post-binning computations, not the owner of the averaging.  `Velocity`/`Pressure`
   count every output dataset, including noAvg.

The GUI stage tree nests these operations under the per-probe logical stages
`raw → coefs → proc → write`; the full stage/substage table and progress
contract are in [CLI Internals §Stage context](../project_developer_guide/CLI.md#stage-context-stage_ctxpy).

### Fast paths

- **Raw NC** — text source + `*.raw.nc` covers `time_ranges` + matching `fileName`
  log entry → load data/coefs from NC, skip parsing and the raw-NC write
  ([absent text files](../reference/config_tuning.md#absent-text-files)).
- **Trim** — `write.nc.overwrite_db="trim"` + `time_ranges` ⊂ existing → trim, re-export TSV,
  no reprocessing.

## Parameters that branch the pipeline

- `control.execution.return_` — stop at a checkpoint (config → coefs → raw → noAvg → all → full):
  [Phase-stopping](../reference/config_tuning.md#phase-stopping).
- `write.nc.overwrite_db` — how existing NC is reused on re-run:
  [overwrite_db behavior](../reference/config_tuning.md#overwrite_db-behavior).
- `raw.time_correction.mode` — timestamp policy:
  [Time correction modes](#time-correction-mode).
- `raw.path` ending in `.yaml` — skip generation, process existing configs:
  [Config filtering](../reference/config_tuning.md#config-filtering).
- `+ids` — restrict to the listed probes (override-only root key, e.g. `+ids=[i01,i_p02]`).
- h5py availability (`policy.io().h5`) — where computed coefs can be persisted:
  [Coefficient persistence](#coefficient-persistence).
- `write.nc.overwrite_db="export"` — block NC writes, TSV only.

## Calibration & coefficients

### `coefficients.corrections` → `coefficients` {#coefficientspreparecorrections--coefficientsprepare}

`coefficients.corrections` fields are **user triggers**; `prepare_coefs()` (`_xr/coefs.py`)
computes the coefficients from raw data:

| `coefficients.corrections` | Computes | Depends on |
|---------------|----------|------------|
| `g0xyz` | `Rz` | raw accel vector at known zero tilt; overrides file/data `Rz` |
| `zeroing.time_ranges` | `Rz` | mean accelerometer tilt over the window |
| `azimuth.time_ranges` | `azimuth_shift_deg` | calibrated mag+accel unit vectors (no `Vabs.k` dependency) |
| `coordinates` | declination added to `azimuth_shift_deg` | `pygeomag` at station/date |
| `azimuth_add` | manual offset added to `azimuth_shift_deg` | user degrees |

Computation order: base `azimuth_shift_deg` → `azimuth.time_ranges` override →
layer `azimuth_add`/`coordinates` → `zeroing.time_ranges` `Rz` (or `g0xyz` override).
Layering and formulas: [Updating coefficients via zeroing](configuration.md#updating-coefficients-via-zeroing),
[velocity methodology](../methodology/velocity.md#azimuth-shift-psi_textshift).

### Coefficient persistence

`coefficients.corrections` triggers are **one-shot**: after changed coefficients are successfully
written to the normal config, the block is **consumed**, and the config that carried
the triggers is retired as `…-calib.yaml`. Only the normal config's `coefficients`
persist. Changed entries are stamped into `coefficients.dates`; the overall date
becomes the latest calibration timestamp. If the normal-YAML write fails, the
calibration config and its triggers stay for retry and data processing continues.

`-calib` configs are explicit-only: a normal Scan ignores them. To hide a config,
rename it with a `-calib` comment; rename it back to restore it.

| Source | h5py | Updated coefs → |
|--------|:---:|-----------------|
| NC/HDF5 | yes | source NC, in-place |
| NC/HDF5 | no | run YAML `coefficients` |
| CSV/TXT | yes | `*.raw.nc` + mirrored to run YAML |
| CSV/TXT | no | run YAML `coefficients` |

Failed runs (no changed coefs, or no write target) keep the trigger for retry.
Full rules, logs, and backup naming: [Configuration §Coefficient persistence](configuration.md#coefficient-persistence).

**GUI instant-apply**: `g0xyz`, `coordinates`, `azimuth_add` carry a ☑ that computes
the same `prepare_coefs` result in memory; the YAML syncs on Run —
[GUI Guide §Edit coefficients](gui.md#2-edit-coefficients).

## Time correction mode

`raw.time_correction.mode` selects the timestamp policy: `snap` (default),
`cleanup`, `interpolate_dup`, `mask`, or `off`; legacy spellings are migrated once by
`tcm.config_migrate`. Fields and behavior:
[Config Tuning §Time correction modes](../reference/config_tuning.md#time-correction-modes).

[`raw.time_correction.dt_from_utc`](../reference/config_reference.md#input-dt-from-utc) — offset from UTC in seconds, or derive it from a known moment with `date_to_from`.

## `overwrite_db` mode

`"append"` (extend only, default), `"splice"` (reprocess inside `time_ranges`), `"trim"` (delete
outside, no reprocess), `"export"` (TSV only). Decision matrix:
[Config Tuning §overwrite_db behavior](../reference/config_tuning.md#overwrite_db-behavior).

## Combined multi-probe output

- `*.proc.nc` gains `/{probe_type}_bin{N}s/` groups with a `probe` dimension;
  combined TSV is `{ts}bin{N}s@{pcid1},{pcid2}.tsv`.
- Only **distinct** pcids combine; `dt_bin=0` is per-probe only; combined groups
  always overwrite.
- Every combine outcome is logged at INFO: skip
  (`Combine skipped — write.nc.db_path not configured` / `… no positive processing.binning.dt_bins (noAvg is per-probe only)` /
  `… avg file … not found`), start with the target file (`Combine N probes → …proc.nc`),
  and completion with counts (`Combine complete: N bin group(s) merged, M combined TSV → …proc.nc`);
  a combine failure is logged (`Combine failed`) but never hides the `[# Done]` terminal boundary.
- In the GUI, the sheet rows `write.nc.db_path` / `write.nc.avg_db_path` / `processing.binning.dt_bins`
  tint with the warning color while their values disable combined output and the
  reason is logged: `Combine disabled — …`. Before Scan no generated target is
  resolvable, so an empty `write.nc.*_path` is the expected default with no warning.
  Full mode pre-fills it with the generated default (`*.proc.nc` /
  `*.proc_Avg.nc`) whenever the run can need the file (positive `dt_bins`,
  binary output on); clearing that value once the data path is known warns that
  the combined output file will not be written (localized reason).
  In noh5 builds binary output is off, so empty `db_path`/`avg_db_path` rows are
  expected and carry no warning; a filled (leftover) hdf5 path warns as unused.
  `dt_bins=[0]` needs no combined/avg file, so those rows stay empty by design
  and only the bins row warns; an explicit `null` with needed files keeps the
  warning. Clearing a `write.nc.*_path` cell writes that `null` (disable), while a
  cell left at its generated default is not persisted — run YAMLs stay
  overrides-only.

## See also

- [Configuration Guide](configuration.md) — config system, per-probe YAML
- [Config Tuning](../reference/config_tuning.md) — behavior decision tables
- [Config Reference](../reference/config_reference.md) — YAML field definitions
- [CLI Guide](cli.md) · [GUI Guide](gui.md) — task-oriented usage
