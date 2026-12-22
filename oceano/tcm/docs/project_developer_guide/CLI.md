# CLI Internals

For the discovery pipeline (cruise/device directory enumeration, metadata I/O)
that `tcm` reuses from `meta_finder`, see
[meta_finder Integration](../reference/meta_finder_integration.md) and
[meta_finder CLI Internals](../../../meta_finder/docs/project_developer_guide/CLI.md).

## Module Architecture

```
scripts/tcm_proc.py          ← thin CLI entry point (calls cli.call_in_raw_dir(processing.run))
tcm/
    cli.py                  ← parse_data_path, _build_hydra_argv, _prepare_overrides, safe_cfg_dir,
                              hydra_main, call_in_raw_dir, process_loading_yaml, main_init,
                              sugar_expand_m, sugar_condense_lim_date, as_filename,
                              AnsiStrippedFormatter, _setup_file_handler
    processing.py           ← run() orchestrator, run_processing(), _load_batch(), _process_and_persist(),
                              _combine_probes(), _merge_groups_to_combined()
                              process_inmemory(), _dt_bins, _dt_min_save, _output_nc_paths,
                              _text_date_fmt, _build_filter_params_text,
                              _read_run_params (reads latest from ``/param_spans/{tbl}``),
                              _time_ranges_in_nc, _trim_all_nc, _export_tsv_from_nc,
                              _load_raw_nc_if_covered
    schema.py               ← Hydra structured config dataclasses + ConfigStore registration
    policy.py               ← h5 availability policy (IOPolicy), based on preferences (UseH5) and H5_AVAILABLE
    config_yaml.py          ← gen_metadata(), save_config_to_yaml(), stale detection,
                              get_existed_cfgs, find_stale_cfgs, update_coefs_in_run_yaml,
                              has_run_yamls, _discover_tables
    scan_probe.py           ← per-scan probe cache, prep_cfg_for_probe, corrected source path,
                              probe_loose_cfgs, sync_yamls_devmeta_and_hydra
    metadata.py             ← device metadata I/O (get_path_in_parents, load_file_meta, extract_devices_info)
                              extracted from veusz_helpers.common.metadata (no Veusz dependency)
    csv_load.py             ← CSV file discovery (search_csv_files), source resolution (resolve_csv_source),
                              pattern interpretation (_pattern_to_regex, _glob_to_regex),
                              chunked loading (load_from_csv_gen, open_csv_chunks)
    format.py               ← probe identity mapping (pcid, pcid_from_parts, parse_name, stem_to_pcid,
                              to_pcid_from_name, probe_from_name, normalize_probes, pcid_key, ident_str)
    input_diagnosis.py      ← provable reasons for a failed input (check_unsupported, explain) shared by
                              the GUI worker and processing.run; never blames the _raw anchor
    paths.py                ← PathLayout — declarative, lazy path resolver; find_dir_raw, _fallback_anchor,
                              find_dir_raw_absolute
    _constants.py           ← RAW_DIR_NAME, version info, optional-dependency flags
    to_omegaconf.py         ← to_omegaconf_merge_compatible, to_omegaconf_compatible_types
    ../../shared/utils/init.py           ← type_fix, ini2dict, Ex_nothing_done,
                              standard_error_info, this_prog_basename, call_with_valid_kwargs
    ../../shared/utils/log_init.py       ← LoggingStyleAdapter ({}`-style `lf` used across the package)
    ../../shared/utils/logging_config.py ← setup_logging/colored_formatter/load_yaml_logging (handler layer)
    stage_ctx.py            ← context-var driven state tracking: set_probe/set_stage/set_sublevel/tick,
                              boundary marks (## / ###), StageContextFilter, progress bar positioning
    incl_calc/
        coefs.py            ← coefficient loading/preparation, get_coefs(), get_coefs_from_cfg(),
                              load_coefs(), get_coef_azimuth_shift, mag_dec
        calc.py             ← pure numpy math kernels (Layer 0): fG, v_abs_from_incl, polar2dekart
    _xr/
        coefs.py            ← NC coefs I/O + prepare_coefs (zeroing, azimuth), save_coefs_to_nc,
                              load_coefs_from_nc, coef_zeroing_rotation_from_data, coef_azimuth_from_data,
                              get_coef_zeroing_matrix
        physical.py         ← velocity/pressure/binning pipeline (process())
        storage.py          ← netCDF persistence (incremental append, log table, dim scales,
                              splice_group, trim_group_to_range)
        calc.py             ← xr.apply_ufunc wrappers around incl_calc/calc.py
        dataset.py          ← open_csv_chunks, open_nc, merge_probes
        io.py               ← load_raw (single entry point), ds_to_csv, open_hdf5
        filters.py          ← data quality filter application (filter_drop_rows, filter_nan_out,
                              apply_load_time_ranges, warn_on_holes)
        calibration/        ← standalone calibration pipeline
            calibrate.py    ← ellipsoid fitting (Li & Griffiths quadric-form, pure numpy)
                            ← weighted fit via moments.py for uneven angular coverage
            moments.py      ← sample-weighting scheme for Li-Griffiths fitting
            spatial_binning.py ← 3-D bin avg on sphere (θ+φ), replaces azimuth-only bin_avg
            filtering.py    ← per-channel despiking (despike_channels)
            pipeline.py     ← iterative fit→reject loop (calibrate_pipeline)
            visualization.py← 3-D ellipsoid / channel diagnostic plots
            run.py          ← entry point: run_calibration() programmatic API + CLI via main()
            orientation.py   ← zero-tilt zeroing, heading reference, azimuth_shift

### Module Boundary Rules

- Functions inside each namespace use clean names (folder is the namespace)
- `incl_calc/calc.py` — pure numpy kernels (Layer 0)

### Unified loading

`_xr/io.py::load_raw()` is the single entry point for all input formats.
Both `processing.run_processing` (single-file mode) and
`calibration.run.run_calibration` delegate to it — no format-specific
code outside `load_raw`:

    .nc / .nc4  →  _xr/dataset.open_nc()      (group-based, coefs from /{tbl}/coef/)
    .h5 / .hdf5 →  _xr/io.open_hdf5()         (pandas HDFStore, coefs via load_coefs)
    .txt / .csv →  _xr/dataset.open_csv()      (csv_load pipeline, no embedded coefs)
```

CSV path: chunks are loaded via `csv_load.load_from_csv_gen()` (streaming
`pd.read_csv(chunksize=blocksize)`), converted to `xr.Dataset` per chunk by
`open_csv_chunks()`, and **progressively concatenated** in `load_raw()` — each
chunk is released after merge instead of accumulating all frames.

### Directory resolution

Two-layer architecture in `tcm/paths.py`:

**Layer 1 — Anchor discovery** (stateless functions):

| Function | Purpose | Returns |
|----------|---------|---------|
| `find_dir_raw(path_in)` | Walk ancestors for `_raw/` (case-insensitive) | `_raw/` dir or `None` |
| `_fallback_anchor(path_in)` | The single no-`_raw` fallback rule: deepest dir; inside `cfg_proc/` → `cfg_proc.parent` | anchor dir (always valid) |
| `find_dir_raw_absolute(path_in)` | CLI bootstrap anchor (`os.chdir`, `cfg_proc/` search): pure resolver, delegates to `_fallback_anchor` | `_raw/` dir or fallback (always valid, never `None`) |

`find_dir_raw_absolute` resolution:
1. `find_dir_raw` → `_raw/` ancestor found → return it
2. Not found → anchor = *path_in* if directory else its parent (no logging — `cli.call_in_raw_dir` emits at most one user notice per directory per process, via `_warn_nonstandard_dir`)
3. Anchor inside `cfg_proc/` → `cfg_proc`'s parent (mirrors the `_raw` layout
   where configs live in the anchor's `cfg_proc/run`; a Run trigger
   `…/cfg_proc/run/(stems).yaml` built by `tcm_gui.worker._run` must anchor
   above `cfg_proc`, else Run finds 0 configs — regression guard:
   `test_path_resolution.py::test_fallback_inside_cfg_proc_anchors_above_it`,
   `test_run_pipeline.py::TestRunDirWithoutRaw`)

**Layer 2 — Output paths** (`PathLayout`):
Uses Layer 1 primitives internally for anchor detection — never re-implements
ancestor scanning.  `PathLayout._resolve_anchors` applies this order:
1. `find_dir_raw` → `_raw/` found: `raw_dir = _raw`, `proc_dir = parent`
2. `.proc`/`.proc_noAvg` suffix: `proc_dir = parent`, `raw_dir = parent/_raw`
3. Fallback: `_fallback_anchor` plays the `_raw` role — `raw_dir = anchor`,
   `proc_dir = anchor.parent` (same function Layer 1 uses; no divergence possible)

**Output placement rule** — anchor vs its parent, one convention for all
writers (`PathLayout`, `bursts.fill_missing_bursts`, GUI `_write_metadata`,
`sync_yamls_devmeta_and_hydra`): raw files, `cfg_proc/` and `raw_db` (`.raw.nc`)
stay INSIDE the anchor; `info_devices.yaml`, `text_output/` and proc DBs
(`.proc.nc` family) are SIBLINGS in `anchor.parent`. Proc DBs of devices under
one deployment dir share the file: each probe writes its own group/table
(time-scoped append via `_xr/storage.py::append_to_nc`), never a per-device file.
Regression guard: `test_path_resolution.py::TestPathLayoutFallback`,
`test_bursts.py::TestFillMissingBursts::test_fallback_anchor_writes_sibling`.

**Single-anchor `processing.run` + anchor discovery** (`tcm/anchors.py`,
`meta_finder.discovery`): `run(cfg)` handles exactly one `_raw`. A parent directory
(e.g. cruise root) with N anchors raises `FileNotFoundError` with a hint to
call `anchors.collect_anchors(path_in, dir_raw)` — filtered via
`meta_finder.file_finder.find_device_dirs` + `is_valid_device_dir`, no
unfiltered `rglob`, no file reads. File/glob triggers are rejected before
`find_device_dirs` and without logging (non-directory is an expected branch),
so a source file is never reported as a non-directory cruise root. The GUI worker probes
`meta_finder.discovery.search_csv_files` shallow-first, emits `scan_list` for N anchors
(parent trigger logged at every layer via `trigger=`), auto-selects the
first anchor for tab-fill, and exposes all anchors in the path field's
inherent numbered dropdown. `config_yaml.gen_metadata` derives
`time_ranges` TCM-first (edge rows, including archive members via temp
extraction) and overlays `meta_finder` burst gaps; failures stay at
`WARNING` — never hidden. YAML stems are canonical
`{yymmdd_hhmm}@pcid[-comment].yaml` (`i3.txt` → `i03`; comment = source-name
part after the pcid, separators `-`/`_` normalized — `INKL_P05_маг` → `-маг`).
Stale configs are never deleted — regeneration writes the canonical
`{yymmdd_hhmm}@pcid[-comment].yaml` alongside (same-name overwrite only);
dedup and the `process_loading_yaml` pre-filter match canonical identities
via `format.pcid_key` (pcid + comment, `i_p05-маг` ≡ `INKL_P05_маг`), so raw
device file names are first-class — see
[Config ↔ file matching contract](../reference/io_formats.md#config-file-matching).

## Entry point

`scripts/tcm_proc.py` — thin CLI caller using `@hydra.main`.

### CLI

```bash
# ── text files (discovery via cfg_proc/run/*.yaml) ──
# Process all discovered probes
python scripts/tcm_proc.py "_raw/*i*.txt"

# Override any config field
python scripts/tcm_proc.py "_raw/*i*.txt" 'input.ids=[i01,i_p02]'
python scripts/tcm_proc.py "_raw/*i*.txt" out.text_path=./results input.corr_time_mode=false

# Filter by data file (non-directory input.path → matches YAML's input.path)
python scripts/tcm_proc.py "_raw/@i01.TXT"

# Filter by YAML stem pattern (skip generation, use existing configs only)
python scripts/tcm_proc.py "_raw/cfg_proc/run/(*@i_p5*).yaml"

# Dry-run: list matching configs without processing
python scripts/tcm_proc.py "_raw/cfg_proc/run/(*).yaml" program.return_=<cfg_from_args>

# Drop-on-shortcut: Windows passes the raw path as sys.argv[1].
# Commas, backslashes, quotes in the path are handled automatically —
# input.path is injected directly into DictConfig via OmegaConf merge,
# bypassing Hydra's ANTLR override parser entirely.
```

**Binary inputs** (NC/HDF5) are processed via ``call_in_raw_dir()`` directly with
dict overrides — they skip the ``cfg_proc/run/`` discovery sweep:

```python
cli.call_in_raw_dir(
    processing.run,
    input={"path": "260624.raw.nc", "tables": ["incl_p05"],
           "time_ranges": ["2026-06-25T17:23:30", "2026-06-25T17:25:00"]},
)
```

### Flow

0. **Flag bypass**: when any ``-`` prefixed argument is present in ``sys.argv``,
   ``call_in_raw_dir`` delegates straight to :func:`hydra_main` without consuming
   positional args or resolving a data directory.  This covers all Hydra flags
   (``--help``, ``--cfg job``, ``--info``, ``--version``, ``--run``,
   ``--multirun``, …) — ``parse_data_path`` is skipped entirely so flag values
   like ``job`` (argument to ``--cfg``) are not mistakenly consumed as path
   segments.  When neither a positional path **nor** flags are present, a
   user-friendly usage error is printed (via ``_print_usage_error``).  When
   the resolved ``_raw/`` anchor does not exist on disk, the same helper prints
   an actionable message explaining what ``_raw/`` is and why it's needed.
1. `cli.parse_data_path(sys.argv)` → extract **first run of consecutive non-flag, non-`key=value` arguments** as the data path (joined with commas to reconstruct paths split by shell comma-handling, e.g. `@i,t-chain`), remaining CLI args returned unchanged
2. `paths.find_dir_raw_absolute(path_in)` → `data_dir` (verified to exist on disk)
3. `os.chdir(data_dir)` — all relative paths resolve against data directory
4. Build `sys.argv` for Hydra via `_build_hydra_argv(data_dir)`: only `--config-dir <data_dir>/cfg_proc` (if exists) — targets Hydra's **argparse** layer which natively handles commas, backslashes, colons, parentheses, brackets, braces, equals signs, and other ANTLR special characters. ``input.path`` is injected via ``_prepare_overrides()`` into the overrides dict, then merged into ``DictConfig`` by :func:`hydra_main` — the path string **never passes through Hydra's ANTLR override parser**.
5. `hydra_main(processing.run, config_name="config")` — if no dict overrides, uses `@hydra.main(config_name="config", config_path=pkg://tcm.cfg.cfg_proc)` to compose the full `Config`
   (logging, run.dir, resolvers all active). If dict overrides are provided, composes defaults first via `@hydra.main`, then merges overrides on top via `OmegaConf.merge`.
6. `processing.run(cfg)` — canonical orchestrator: discover → generate configs → filter → process.
   For binary inputs this step **branches**: calls ``run_processing`` directly per table,
   skipping the text-only config discovery/generation/sync chain.
   When ``input.path`` ends with ``.yaml``/``.yml``, config generation is **skipped**
   and ``path_in.stem`` becomes a filter matching YAML stems.  Example:
   ``<dir>/cfg_proc/run/(file1|file2).yaml`` → stem ``(file1|file2)`` → regex
   alternation.  When ``input.path`` is not a directory and has no ``.yaml``
   suffix, it acts as a filter: each YAML's stored **resolved** ``input.path``
   (always an absolute path to a concrete file, never a glob/regex) is matched
   against the CLI ``input.path`` pattern. Combined with
   ``program.return_=<cfg_from_args>``, this enables dry-run listing.

### Log output

The file handler is created inside ``_store`` (in ``cli.py``) — not by Hydra's
``colorlog.yaml`` — so the filename is derived from the composed config's
``program.return_`` via ``_setup_file_handler``:

| `program.return_` | Log filename |
|---|---|
| `<end>` (default) | `processing.log` |
| `<cfg_from_args>` | `processing-cfg_from_args.log` |
| `<gen_names_and_log>` | `processing-gen_names_and_log.log` |
| any other value | `processing-{sanitized}.log` |

The directory is `HydraConfig.get().run.dir` (resolved from
`cfg_proc/config.yaml`'s `hydra.run.dir: ./cfg_proc/log/${now:...}`).
``hydra.job.name`` (``"processing"``) is derived from the task function's
module via Hydra's ``@wraps``-unwrap chain (see ``cli.hydra_main`` docstring).

Since `os.chdir(data_dir)` is called before `@hydra.main`, all relative paths
resolve inside the data directory.
Hydra's own output (`config.yaml`, `overrides.yaml`) goes to the same directory.

**Logging level policy** (console = INFO, file = DEBUG):

| Level | Used for |
|-------|----------|
| `WARNING` | Anomalies requiring user attention: stale/orphan configs, time correction quality issues (non-monotone, alarm threshold exceeded), raw file correction needed |
| `INFO` | Pipeline milestones: discovery summary, config generation, coefs loaded per probe, data loaded, TSV/NC saved, final summary |
| `DEBUG` | Diagnostic detail: per-stem stale checks, existing time_ranges matches, bilateral spike timestamps, segment counts, snap RMS, per-file load progress |

Key conventions:
- **One consolidated warning** per probe for time correction quality (combines monotone count, spike %, alarm pts)
- **One INFO** per probe for coefs (path + date), not duplicate "Loaded N coefs" + "Coefs for {pcid}" messages
- **Stale config** detection logs per-stem details at DEBUG; the caller (`processing.run`) logs the summary set at WARNING
- **FileNotFoundError** in `process_loading_yaml` is caught separately with context about likely stale config

**Do not call `logging.basicConfig`** — `@hydra.main` applies `logging.config.dictConfig`
from `cfg_proc/hydra/job_logging/colorlog.yaml` (console handler only) before any task
function runs; the file handler is created by ``cli._setup_file_handler`` inside ``_store``.
Callers using `cli.call_in_raw_dir` inherit the same logging setup
(console: `StageColoredFormatter` — timestamp in the record's level colour, blue `name.funcName:lineno`,
stage-coloured prefix+body for stage starts, level colour for warnings;
GUI additionally shows stage starts with a green timestamp and bold green body;
file: `AnsiStrippedFormatter` with `asctime|name|levelname|message`).
Boundary records emitted by `stage_ctx` display the caller's module and function
(e.g. `processing.run_processing`); the stage name stays in the `[# …]` prefix.

> **Why `AnsiStrippedFormatter`?** Python ≥ 3.13 colours tracebacks natively via
> `traceback.print_exception(colorize=True)`.  `colorlog.ColoredFormatter` forwards
> this through `formatException(colorize=self._colorize())`, which returns `True`
> because Hydra instantiates it without a `stream` (bypasses the tty guard).
> ``logging`` caches the coloured text on ``record.exc_text`` so a later plain
> ``file`` handler inherits the raw `\033[35m` escapes into the log file.
> ``AnsiStrippedFormatter`` (in :mod:`tcm.cli`) strips the cache in
> ``format()`` before the ``file`` handler writes — console colours are untouched.

### Stage context (`stage_ctx.py`)

Centralised state tracking for three concerns — probe base/total/tick state that
would otherwise live inline in ``processing.py`` (``_probe_base``, ``_probe_total``, ``_tick_idx``,
``_frac``, ``_stage``) and manual prefix strings in ``cli.py`` ``lf.*`` calls:

1. **Log context** — contextvars inject prefix into every log record
2. **Boundary marks** — `##`/`###` headers in the file log for stage transitions
3. **Progress bar** — overall bar positioning (100 units per config, fraction per stage)

**Setters** (the single state entry point):

| Function | Called from | Updates |
|----------|-----------|---------|
| `set_probe(…, stem_idx=, n_cfgs_total=)` | `cli.process_loading_yaml` | probe context + progress base/total |
| `set_stage_plan(n_active)` | `processing.run_processing` | stage count for `tick()` fraction |
| `set_stage(num, name, details?, *args?)` | `processing.run_processing` | stage context + boundary mark + log |
| `set_sublevel(name, details?, *args?)` | loading loops, kernels | sublevel context + boundary mark |
| `set_work(n)` | `processing.run_processing` | declare sub-step count for current stage |
| `advance()` | `load_raw()`, `_load_batch()` | one sub-step within current stage |
| `tick(stage_name?)` | `processing.run_processing` | stage counter + progress bar |

```
cli.py:   set_probe("i90", stem_idx=1, n_cfgs_total=2, …)
          → probe_base=0, probe_total=200, context armed

processing.py:  set_stage_plan(6, [load, coefs, proc, NC, TSV])
                set_stage(1, "load", "Loading %s", path.name)
                # INFO:  [## Probe i90›Load] Loading @i90.TXT
                n_chunks = estimate_n_chunks(path, blocksize, skiprows)  # cheap 1 MB sample
                set_work(n_chunks)  # seed Chunk 0/N for this stage
                …
                # per CSV chunk (in load_raw / _load_batch):
                advance()  # advances overall fractionally + Chunk k/N
                …
                tick()  # counter→1, frac=17%, progress_overall=17/200
                set_stage(2, "coefs")
                …
                tick()  # counter→2, frac=33%, progress_overall=33/200
```

Every publish writes two sinks: `progress_stage` (bottom bar; tqdm/dask task
bars may overwrite it) and `progress_chunk` (stage tree; stage-owned only).
The chunk leaf belongs to the pass that set the counter — `Binning raw` counts
only bins binned from raw data, `Velocity`/`Pressure` own one pass per output
dataset, and each `NC`/`TSV` tick owns its save chunk.

Chunk numbers are 1-based pass numbers: `NC` runs `1..n_bins`, `TSV`
`1..n_tsv_bins` (only bins at/above `dt_bins_min_save_text`), `Binning raw`
counts positive bins at/below `input.dt_min_binning_proc`, and
`Velocity`/`Pressure` count every output dataset including noAvg.  Load chunk
counts are an estimate: `advance()` grows the denominator when the actual count
is higher, and `finalize_work()` clamps it to the completed count and republishes
the terminal pair after loading.  The Load `[# … done]` marker also carries that
count, so a 300 ms progress poll cannot leave the last chunk as `13/14` when the
next stage starts.
A finished exact pass that does not reach its denominator logs `ERROR` in the
probe context (`NC`/`TSV`/`Binning raw`/`Velocity`/`Pressure incomplete ...`),
so its tree node cannot stay green.

`set_sublevel` always emits a boundary record: with details that DEBUG line is
the record; without details a generic `Name` DEBUG line is emitted when the
sublevel changes.  A short detail-less step therefore cannot disappear from the
journal when the next setter overwrites the armed mark (`NaN out`,
`Velocity`).

**Boundary marks** in the file log (consumed by `StageContextFilter`, one per state change):

| Mark | Level | After |
|------|-------|-------|
| `[# Probe …]` | — | `set_probe` (rare — first `set_stage` usually carries identity) |
| `[## …›Stage]` | INFO | `set_stage` — always logged |
| `[### …›Sub]` | DEBUG | `set_sublevel` with details |
| `[# Done]` | INFO | `stage_ctx.finish(summary)` — last record, after combine |
| `[# … done]` | INFO | `stage_ctx.done(...)` — optional stage/substage close, counter optional |
| `[# Section]` | INFO | `stage_ctx.section(...)` / `begin_section` — non-probe grouping (see below) |
| `[prefix]` | WARNING+ | any record within a scope, no mark |

```
14:15:03|tcm.stage_ctx|INFO|[## Probe i90›Load] Loading @i90.TXT
14:15:04|tcm.stage_ctx|DEBUG|[### Probe i90›Load›Read] chunk 1/3
14:15:06|tcm.stage_ctx|DEBUG|[### Probe i90›Load›Time_corr] chunk 1/3
14:15:06|csv_io.time_corr|DEBUG|freq 5.02 Hz, rms 0.003
14:15:10|csv_io.time_corr|WARNING|[Probe i90›Load›Time correction] non-monotone: 12 pts
```

**Log prefix format**: `Probe {id}›Stage›Sub` — names only, no indexes or
totals.  The GUI `_overall_lbl` is the only indexed surface:
`N/T. Name` (e.g. `1/4. Load`), with `Chunk {k}/{N}` appended for chunked
work; a single sibling collapses to just its name.  Probe identity lives in
the search-path caption (`{pct}% Probe {id}`), never in the state line.

**Non-probe sections** group records by *controlling decision*, not by probe:
`stage_ctx.section(name, details, …)` opens a block (`Zoom`, `Pan`, …) and
appends to the active probe prefix, so `[## User›Zoom] box 80x80 px:
zoom X+Y` precedes the limits/page records it caused.  A page read is a
consequence and stays a plain INFO line inside the section.
`begin_section`/`end_section` span events longer than one call: the GUI opens
`User` after a Scan and after a Run ends, and closes it when either
starts, so plot gestures and tksheet edits nest under it as `[## …]`
sub-sections.  Sections are per-thread context, so the span never reaches the
Run worker; the journal's probe tree ignores them (the prefix never starts
with `Probe `).

| Scenario | Prefix |
|----------|--------|
| any probe count | `Probe i90›Load` |
| with sublevel | `Probe i90›Load›Read` |
| persistence pass | `Probe i90›Write›NC` |
| GUI state line (chunk) | `1/4. Load›1/3. Read›Chunk 2/10` |

**Stages** (per-probe, sequential; unique logical stages 1–4):

`[# Done]` is **not** a fifth stage: it is a run-level level-1 terminal
boundary emitted by `stage_ctx.finish(summary)` after the post-loop combine.
`journal.Reader` closes the last open stage/sublevel at that line, never
creates a `Done` probe or stage, and warns when the boundary is absent —
the restored last stage is then `interrupted`.

`stage_ctx.done(details, done_n=…, total=…)` writes the optional closing
boundary for the current stage or sublevel, e.g.
`[# Write›Combine done] 4 bin group(s) merged …` or
`[# Probe i90›Write›NC done 3/5]`.  Without a counter the row closes
immediately; with one the tree waits for `done_n == total`.  This is the
recommended place for the stage's final statistics: the line is INFO (visible
even when the stage's start is DEBUG) and the tree click loads the stage span
including it. A substage start with nothing beyond its title should log just
`...` at DEBUG (`set_sublevel(name, "...")`); put the final counts in one INFO
`done` line instead of repeating the title in every start record. A stage left
open at the terminal boundary is painted as an unclosed error.

| # | Name | Substages | Description |
|---|------|-----------|-------------|
| 1 | `load` | `read`, `time_correction`, `merge` | CSV chunked load + time correction |
| 2 | `coefs` | `prepare`, `save` | prepare_coefs + save (coefficients and the raw archive) |
| 3 | `proc` | `filter_nan_out`, `binning_raw`, `velocity`, `pressure` | physical.process; `binning_raw` only when raw-binned bins exist |
| 4 | `write` | `NC`, `TSV`, `combine` | per-bin persistence + post-loop combine |

`NC`/`TSV` tick once per dt_bin but map to the single logical `write` stage —
they are never top-level rows.  `combine` is a run-level `write` substage; the
GUI omits it from the plan when the Run has only one distinct probe (the pass
never fires).  When it does run, the phase keeps/restores a probe identity so
its `Write›Combine` boundary is journaled.
`tick(Stage.NC/TSV)` arms a `Write›NC`/`TSV` sublevel mark without emitting a
separate `## Write` boundary; `journal.Reader` opens the named parent stage at
that mark so the passes nest under `write`, never under the still-open `proc`.

**Progress bar**: `tick()` auto-increments an internal counter and computes
`frac = round(counter * 100 / n_active)`.  The absolute position is
`probe_base + frac` where `probe_base = (stem_idx - 1) * 100`.  The GUI
bridge (`progress_bridge`) is imported optionally (try/except) — no-op when
GUI is not installed.

**Stage plan accuracy**: `n_active` equals the count of ticks that actually
fire.  NC ticks fire for every bin (incl. noAvg, `dt_bin=0`); TSV ticks
fire only for bins where `dt_bin >= dt_bins_min_save_text` (default 1 s) —
noAvg (`dt_bin=0`) is skipped.  The plan counts
`_n_tsv_bins = sum(b >= _min_save_ts for b in dt_bins)` so the final tick of
the last probe reaches `frac=100` and the per-config rail fill completes.

**ProgressBank intra-stage sync**: multiple pipeline stages can map to the
same canonical bank stage (NC+TSV→"Save", weight=10).  Without sync,
`bank.stage_start("Save")` resets `inner=0` on each NC→TSV transition and
the per-config fill stalls at ~80%.  `tick()` solves this by pre-computing
per-canonical-stage tick counts from the stage plan (via `set_stage_plan(n, stages)`)
and feeding `bank.inner(tick, total)` with the intra-canonical fraction on
every tick — the fill advances smoothly through all 9 Save ticks (5 NC + 4 TSV)
to reach 100%.

**Fast-path tick completion** (h5-specific): when `overwrite_db` is `"export"`
or `"trim"`, `run_processing` returns early via `_fire_remaining_ticks()` —
firing PROC + NC×n_bins + TSV×n_tsv_bins after LOAD+COEFS.  Without this,
only 2/N ticks fire and progress stalls at `round(2*100/N)%`.  The same
applies to `SAVED_COEFS`/`SAVED_RAW` phase-stopping returns.  This is
h5-specific because `raw_nc_dispatch` (required for export/trim) is only
set when `raw_db_path` exists.

**Combine attribution detach** (h5-specific): the post-loop `combine` stage
fires `set_stage(0, COMBINE)` while `progress_bridge` attribution still
points at the last config — its `stage_desc("combine")` would re-run the
last config's already-`done` ProgressBank cell (`finish` fires per-config
in `process_loading_yaml`'s `finally`), regressing the fill ~1.0 → 0.8
forever.  `run()` calls `progress_bridge.set_cfg(None)` before combine (a
run-level phase, not per-config).  h5-specific because combine requires
`policy.io()` + netCDF4.

**QueueHandler**: the GUI's `log_bridge.QueueHandler` installs its own
`StageContextFilter` so `emit()` sees the prefixed message (boundary marks)
before freeze + dedup.

### Why `@hydra.main` and not Compose API

The pipeline uses `@hydra.main` (not `initialize_config_module` + `hydra.compose`)
because Compose API only provides config resolution — it does **not** set up the
Hydra runtime environment. The following features require `@hydra.main`:

- **Logging**: `@hydra.main` configures log handlers, `hydra.run.dir`, and
  `colorlog` — without it, nothing is logged (not even to console)
- **Resolvers**: `${now:...}`, `${hydra:job.name}`, `${hydra.job.num}` only
  work inside a running Hydra application
- **Runtime state**: `hydra.runtime.cwd`, output directory creation, sweep
  configuration — all require `@hydra.main` initialization
- **Validation**: MISSING-field checks and type validation happen at
  composition time inside `@hydra.main`, not in bare `compose()`

### Dict overrides via `hydra_main()`

`hydra_main()` supports passing a hierarchical dict as `overrides` that layers
**on top of** Hydra-composed defaults. This is used by calibration and other
entry points that need to inject config programmatically (not via CLI).
`call_in_raw_dir()` delegates to `hydra_main()` and propagates the task
function's return value (stashed in `cli._result` since `@hydra.main`
doesn't propagate returns).

When `overrides` is provided:
1. `@hydra.main` composes defaults normally (ConfigStore + `sys.argv`)
2. A wrapper intercepts the composed `DictConfig`, strips struct via
   `to_container` → `create`, then `OmegaConf.merge` the overrides on top
3. The merged config is passed to the task function

When `overrides` is `None` (default): standard `@hydra.main` path — composes
and dispatches with no modification.

### Per-probe YAML loading via `cli.process_loading_yaml()`

Per-probe configs (`cfg_proc/run/*.yaml` with `@package _global_`) are loaded
by `cli.process_loading_yaml()` — a shared loop over
`processing.run()` and the calibration pipeline. For each YAML:

```python
cfg_dc = OmegaConf.load(yaml_path)      # load per-probe YAML
cfg_dc = OmegaConf.merge(base_cfg, cfg_dc)  # merge on top of composed cfg
process_fun(cfg_dc)                      # call the processing function
```

This works because `base_cfg` from `@hydra.main` has **all** groups
(input, out, filter, program) fully resolved — no MISSING sentinels —
so the merge preserves defaults without manual fixups.

**Duplicate handling**: when multiple YAMLs resolve to the same pcid
(e.g. `@i_01.yaml` and `260613_1200@i_01.yaml`), `get_existed_cfgs` returns
`{pcid: [stem1, stem2]}` and `process_loading_yaml` iterates **all** stems.
Both `run_processing` calls write to the same output files — no data
duplication occurs because NC incremental append skips overlapping time
ranges (see [Re-run behavior](#re-run-behavior)). Coefs are written twice
(last YAML wins). Combined output deduplicates via `dict.fromkeys()`.

**Stem validation**: before calling `process_fun`, YAML stems are validated
against `input.path` — ignored-stem configs (missing `@`, or a whole-stem
parenthesized trigger; see `config_yaml.is_ignored_config_stem()`) and explicit-only
stems (see `config_yaml.is_explicit_only_stem()`) are excluded at discovery, then
canonical identities (`format.pcid_key()`) must agree. See
[Config-file matching](../reference/io_formats.md#config-file-matching).

### `call_in_raw_dir()` — entry point for non-processing pipelines

`call_in_raw_dir(fun, yaml_path=None, **kwargs)` bootstraps the Hydra
runtime for any entry point (calibration, etc.):

1. **Flag bypass**: when any ``-`` prefixed argument is present, delegates
   straight to ``hydra_main`` without consuming positional args or resolving
   a data directory.  ``parse_data_path`` is skipped entirely so flag values
   like ``job`` (argument to ``--cfg``) are not consumed as path segments.
2. Resolves `data_dir` from `input.path` (in kwargs or `sys.argv`).
   When **no** positional path was provided **and** no info flag is present,
   prints a user-friendly usage error via ``_print_usage_error`` instead of
   crashing with a cryptic ``FileNotFoundError``.
3. Verifies `data_dir` exists on disk; if not, ``_print_usage_error``
   explains what ``_raw/`` is and why it's needed.
4. `os.chdir(data_dir)` + injects `--config-dir <data_dir>/cfg_proc`
   (if exists) — targets Hydra's argparse layer (natively handles special chars)
5. Collects non-`hydra_main` kwargs as override dicts
6. Optionally loads a per-probe YAML via `yaml_path=` (merged as base;
   explicit kwargs win on top)
7. Calls `hydra_main(fun, overrides=...)`

```python
cli.call_in_raw_dir(
    run.main, config_name="config",
    yaml_path=path_db_raw.parent / "cfg_proc" / "run" / "230811_1622@i_p5-маг.yaml",
    input={"path": path_db_raw, "tables": tables_raw, "channels": ["M", "A"]},
    out={"db_paths": [db_in]},
)
```

**Merge order**: `yaml_path=` loads the YAML as **base**, then kwargs override
on top (`merge(yaml, kwargs)` → kwargs win).  This is the opposite of
`input.path` pointing to a `.yaml` file, where `process_loading_yaml` merges
the per-probe YAML **on top of** `base_cfg` (`merge(base, yaml)` → YAML wins).
Use `yaml_path=` when CLI overrides must take priority over the YAML (e.g.
calibration scripts overriding `input.tables`/`channels`).  Use
`input.path=<dir>/(stems).yaml` when the YAML's own values should be
authoritative.

The `yaml_path` param loads the YAML via `OmegaConf.load` and uses it as
the **base** for dict overrides — explicit `**kwargs` win on top via
`OmegaConf.merge`.

## Data structures

### pcid (Probe output Column ID)

Canonical probe identifier: `i{N:02d}`, `i_{model}{N:02d}`, or `w{N:02d}`.

| Example | Constructed by (`tcm/format.py`) |
|---------|---------------------------------|
| `i01` | `pcid_from_parts(type="i", model="", number=1)` |
| `i_p02` | `pcid_from_parts(type="i", model="p", number=2)` |
| `w01` | `pcid_from_parts(type="", model="w", number=1)` |

The inverse `pcid_to_raw_name()` maps `i01` → `incl01` (for HDF5/NC group names).

## Input routing

`processing.run_processing()` auto-detects format from `cfg.input.path` suffix
(via `_xr.io.load_raw()`):

| Suffix | Handler (`tcm/`) | Coefs source |
|--------|------------------|-------------|
| `.csv`, `.txt`, `.dat` | `_xr.dataset.open_csv_chunks()` | separate `coefs.path` file |
| `.h5`, `.hdf5` | `_xr.io.open_hdf5()` → `(ds, coefs)` | `/{tbl}/coef/` group in same file |
| `.nc`, `.nc4` | `_xr.dataset.open_nc()` → `(ds, coefs)` | `/{tbl}/coef/` group in same file |

Returns `(ds_raw, coefs_from_file)`. CSV yields `None` coefs; HDF5/NC extract
coefs from the file's `/{tbl}/coef/` group (see [Coefficient NC storage](#coefficient-nc-storage)).

File-level coefs are merged into config-sourced coefs in `run_processing()`
with config overrides winning on conflict.

## Discovery

Discovery is performed by `config_yaml.gen_metadata()`. `processing.run()` passes its new-source discovery map into `save_config_to_yaml(..., discovered=...)`, so generation reuses that single `meta_finder.discovery.search_csv_files()` result instead of scanning the tree twice. Calls without a precomputed map still scan internally.

### Path pattern classification

Pattern classification rules (glob vs regex auto-detection) are documented in
[CLI Reference §Pattern classification](../reference/cli.md#pattern-classification)
and [Config Tuning §Pattern interpretation](../reference/config_tuning.md#pattern-interpretation).

Implementation:

1. `utils.paths.split_user_path_pattern()` separates original user input into
   `(root, rel_pattern)` (`PathPattern = tuple[PurePosixPath, str]`):
   - a concrete file/directory resolves as such;
   - otherwise the **longest existing directory prefix** decides where the path
     part ends, so a `\` is a Windows separator only up to a real directory and a
     later `\` stays a regex escape (`...\I_058\.TXT` → root `...`, pattern
     `I_058\.TXT`); backslashes after the root are left untouched;
   - the pattern is never passed through `Path`.

   `utils.paths.split_path_pattern()` is the POSIX-only core used internally:
   only `/` separates, `\` is always regex text. `tcm.paths` does not re-export
   this API — import it from `utils.paths`.
2. `_pattern_to_regex()` classifies only the **relative pattern** text:
   `re.compile` failure → glob; `|` or whole `(...)` wrapper → regex; escaped
   extension dot → regex; otherwise glob.
3. The pattern is matched against `rel.as_posix()`; patterns without `/`
   target the basename, so directory names cannot satisfy probe prefixes.

The pattern string is never passed to `Path` — `re.escape` backslashes must
survive on Windows. `search_csv_files` accepts either a path/glob/regex or the
explicit `PathPattern` tuple `(root, rel_pattern)`; convert the root with
`Path(root)` at filesystem boundaries. Display/log code renders paths with
`utils.paths.path_str()` (POSIX separators; a `PathPattern` becomes `root/pattern`);
`\` belongs to regex text only.

### `search_csv_files(path_in)` → `{(model, number): [paths]}`

Scans `root` (or the concrete input path) for files matching the relative
pattern. Groups by `(model, number)` identity extracted via
`format.probe_from_name()`. When both `@`-prefixed (corrected) and raw versions
exist for the same identity, only the corrected version is returned.
On shallow miss in a directory, `meta_finder.discovery.search_csv_files_recursive`
enumerates per-anchor via `meta_finder.find_device_dirs` +
`find_raw_files_recursive` (archives included, `DOC`/`GRIDDING` excluded) —
full map: [meta_finder Integration](../reference/meta_finder_integration.md).
Recursive matching computes each entry's path relative to `root`, so
`subdir/file` alternatives work; a pattern without `/` is still matched
against the filename only.

The pattern is matched with `re.search` (not `re.match`), so the probe
identifier is located **after any prefix** — date stamps like
`130510_i_01.txt` in deep subfolders match the default `i.*\\.txt` even though
they don't start with `i`. This mirrors how `format.probe_from_name` skips
prefixes via `[^iw]*`.

### File pairing (corrected/raw)

Handled internally by `meta_finder.discovery.search_csv_files()`. When both `@`-prefixed
(corrected) and raw versions exist for the same probe identity, only the
corrected version is returned.  Matching uses canonical stem via
`meta_finder.instruments.tcm.mod_name()` — strips `@` prefix and normalises the name
(e.g. `INKL_P05_0_v_trube` → `i_p5-0_v_trube`).

Correction now happens on the first read (`resolve_csv_source` + `csv_read_gen`), so the
already-filtered list is passed through unchanged: `@` files are read as-is, raw files are
corrected into their canonical `@` sibling by that read.

### Input diagnosis

A discovery miss raises `FileNotFoundError` from `meta_finder.discovery` with the scanned
root, the pattern and the allowed extensions. `tcm.input_diagnosis` turns it into a
specific reason for the user:

- `check_unsupported(path)` runs **before** discovery (GUI worker and `processing.run`):
  an NC/HDF5 input that the I/O policy cannot read at all (`policy.io().h5` false) raises
  `utils.errors.UserInputError` immediately.  Processed NC outputs are not refused here —
  combine flows consume `.proc_noAvg.nc` / `.proc_Avg.nc` as inputs.
- `explain(path, pattern=…)` runs **on a miss** and returns the first provable cause
  (missing path/archive member, processed output, no probe identity, unknown text/type,
  readable archive without matching members), or `None` so the discovery message stands.

The `_raw` anchor is never blamed: `paths.find_dir_raw_absolute()` always resolves one
(nearest `_raw` or the `_fallback_anchor` directory), so "not under _raw" would be false.
`UserInputError` renders message-only in the GUI (`app/status.py::_error_short`).
Condition table: [Input diagnosis](../reference/io_formats.md#input-diagnosis).

### Multi-table discovery for HDF5/NC

When `cfg.input.tables` contains a glob pattern (e.g. `["incl*"]`),
`_discover_tables()` in `config_yaml.py` scans the HDF5/NC file for
top-level groups matching the pattern through shared
`meta_finder.binary_processor.list_root_groups`, expanding the glob to concrete
table names. Shared binary edges then populate generated `input.time_ranges`;
see [Binary Functionality (HDF5/MAT/NC)](../../../meta_finder/docs/project_developer_guide/binary_functionality.md).

## Config system

### Type conversion via `main_init()`

After Hydra composition, **every** entry point calls `cli.main_init(cfg)` which
converts the `DictConfig` to a plain `dict` with resolved types.  This is the
**single conversion point** — downstream code never needs to re-convert.

The conversion chain: `main_init` → `ini2dict` → `type_fix` (per key).
Key name-driven conversions by `type_fix` (`shared/utils` module `init.py`) see in `shared/utils/readme.md`.

After `ini2dict`, `main_init` also:
- Expands `M` shorthand → `Mx/My/Mz` in min/max dicts (`sugar_expand_m`)
- Merges `min_date`/`max_date` into `time_ranges` (`sugar_condense_lim_date`)
- Resolves output paths via `PathLayout` and copies them to the returned dict

**Downstream rule**: after `main_init`, `cfg` is a plain `dict` — use `[]` /
`.get()` access, never OmegaConf attribute access.

### Hydra search path

`cli.call_in_raw_dir()` adds `--config-dir <data_dir>/cfg_proc` (if exists) via Hydra's
argparse layer (bypasses ANTLR) so that per-project run YAMLs in `cfg_proc/run/`
are discoverable by Hydra.

- **Bundled config** — `tcm/cfg/cfg_proc/` package resolves `config.yaml` and
  structured config groups (input/out/filter/program) from the package
- **`{data_dir}/cfg_proc`** — per-project `run/*.yaml` on disk (searchpath override)

### Config generation via `gen_metadata()`

`config_yaml.gen_metadata(cfg, input_paths)`:
1. Locate CSV files for each input path and merges results. Logs `Discovered N
   probe(s) from {paths} (eager={bool})`. Raises `FileNotFoundError` when no files match
2. Probes each loose text file once (`scan_probe.probe_loose_cfgs` →
   `csv_load.probe_text_file`), caching the sample; archive/binary branches
   use their own readers
3. Loads coefficients via `scan_probe.prep_cfg_for_probe()`
4. Sets `cfg1["input"]["time_ranges"]` from edge-row timestamps (under `input`
   to survive `to_omegaconf_merge_compatible(cfg1, Config)` filtering). Edges are
   validated against the parsed-rows span and capped at the current time
   (`scan_probe.extracted_time_ranges`): a garbage or future edge never filters
   the real data out
5. Yields `(cfg1, (False, pcid, None))` per source file

`save_config_to_yaml()` collects `gen_metadata()` candidates and writes one
`date@probe-comment.yaml` per canonical identity `(pcid, comment)` with the
`# @package _global_` header. Its optional `out_overrides` mapping is applied
to each yielded `cfg1["out"]` just before writing — the GUI's simplified Scan
uses it to write full-resolution binning without touching the base config.
New identities take `time_ranges` from
`info_devices.yaml/.json` when available: **existing config > device metadata >
data-discovered edges**. Metadata is loaded lazily only when a new identity
needs it; generated keys are sorted; writes go through `_write_run_yaml`
(no-op without backup, exact float text).

**Identity suppression**: any valid existing config of the same identity
suppresses generation regardless of its source path. A genuinely different
file of one probe must carry its own comment in the data filename. Stale
configs do not suppress; a same-name stale file is repointed in place.

**Best source**: when several discovered sources share one identity and no
config exists, NC wins over H5 over text, then the shortest breadth path; the
losers are skipped with a WARNING. `diagnostics/` sources are outputs and are
ignored. Multi-probe H5/NC yields one config per table probe, and
`process_loading_yaml` validates binary configs against the pinned table name.

**Calibration retirement**: a run whose `input.calib` is active writes the
calibrated coefficients to the normal YAML, clears the one-shot triggers from
the retired copy, renames it with the `-calib` comment, and returns
`{old_stem: normal_yaml_path}` as the 5th element of the non-scan `run()`
result. `-calib` configs are explicit-only for discovery; a YAML write failure
keeps the triggers and never aborts data processing.

Edge-row data (≤ 4 time values) is too short for frequency estimation.
`time_corr()` detects this and skips `_correct_time()` entirely, avoiding
misleading "freq unknown → defaulting to 1Hz" warnings.

#### Linking run YAMLs to raw input files

Each run YAML is linked to a corrected raw input file through **two mechanisms**:

1. **YAML filename stem**: `save_config_to_yaml()` names the YAML as
   `{datestamp}@{corrected_stem}.yaml` — the stem after `@` matches the
   corrected input file stem.  The `datestamp` prefix metadata from
   `input.time_ranges[0]` is not used in processing, it is for user only.

2. **`input.path` inside the YAML**: `gen_metadata()` resolves the source
   path through `corrected_source_path()` and writes the canonical `@` name
   into `cfg1["input"]["path"]` (the file itself is created by the first read);
   `find_stale_cfgs()` validates it through `input_path_exists()`, which resolves
   `@`/raw pairs.

| Run YAML stem | Corrected input file | Raw input file | pcid |
|---|---|---|---|
| `260624_1255@i_p5-press` | `@i_p5-press.TXT` | `i_p05-press.TXT` | `i_p05` |
| `230811_1622@i_p5-маг` | `@i_p5-маг.TXT` | `i_p05-маг.TXT` | `i_p05` |
| `260625_1708@i_p5-0_v_trube` | `@i_p5-0_v_trube.TXT` | `i_p05_0_v_trube.TXT` | `i_p05` |
| `@i_p01-001` | `@i_p01-001.TXT` | `I_P01_001.txt` | `i_p01` |

**Bridging logic** (all in `format.py`):
- `stem_to_pcid(stem)` isolates the probe identity stripping `{prefix}@` and then `-{comment}` suffix.
- `probe_from_name(pcid_stem)` → `parse_name()` regex extracts `(model, number)`.

**Stem validation** (`processing.run()` → `cli.process_loading_yaml`):
ignored-stem configs (missing `@`, or a whole-stem parenthesized trigger) and explicit-only
stems are excluded first, then
YAML stem and `input.path` canonical identities must agree via
`format.pcid_key()` — skipped with one WARNING, never deleted. Full rules:
[Config-file matching](../reference/io_formats.md#config-file-matching).
The pre-filter runs before the stem comparison because raw device file names
(`INKL_P05_маг.TXT`) must match generated stems (`…@i_p05-маг.yaml`); a strict
`-`-comment comparison would skip freshly generated configs, yielding an empty
`collected` and no GUI tabs.

### Device-metadata `time_ranges` sync

After config generation, `processing.run()` calls
`scan_probe.sync_yamls_devmeta_and_hydra(dev_dir, dir_cfgs, cfgs_existed)`
to push `time_ranges` from `info_devices.yaml/.json` into any run YAML that
lacks them. Bidirectional: when device `time_range[6,7]` exists but
`input.time_ranges` is absent or has an empty end, that end is filled from
the device file (`[0]` or `[-1]` only — never overwrites existing ends).
Returns `SyncResult {stem: {status, meta_tr, existing_tr?}}` (`written/kept/broader`)
for the GUI scan path (`CFG_FROM_ARGS` 5th tuple element).

Initial generation itself is metadata-free (`save_config_to_yaml` uses only
data-discovered edges).  For identities generated in this scan, `run()` adds
`newly_generated: True` to their `SyncResult` entries; the GUI then overlays
the first `input.time_ranges` value and the last pair's second value with
`info_devices.time_range[6,7]` in the sheet (`ConfigSheet.load(newly_generated=…)`)
while keeping the data edges as the held default; Run persists the overlaid
endpoints to the run YAML (`_newly_generated_overlay` bypasses the clean-write
fast path).  Existing configs are never overlaid.

Idempotent; missing metadata file is EAFP (DEBUG, returns `None`).
Malformed YAML (e.g. tab characters) is caught at two levels:
`metadata.load_file_meta` catches `yaml.YAMLError` (WARNING + traceback →
`{}`), and `sync_yamls_devmeta_and_hydra`'s outer `except Exception` skips
the sync instead of crashing the pipeline. The GUI reuses the same device dir
(`paths.find_dir_raw_absolute(path).parent`) via `App._load_device_meta()`
(also for `metadata` path row + dirty-wins write) — see GUI Internals.

The sync function logs at INFO per probe:
```
  i90: info_devices [2025-12-04T18:00:19, 2026-03-12T22:11:03]
    written to 251204_1800@i_090.yaml          # written from metadata
```

When all configs already have time_ranges matching metadata, only the
`info_devices` line appears (per-stem "already configured" → DEBUG).
When a config's existing range is **broader** than metadata, a WARNING is
emitted showing the broader range — this signals a mismatch that may need
manual review (also `INVALID_FG` tint on that `time_ranges` row in the GUI).

Uses `tcm.metadata` — local extraction of `get_path_in_parents`,
`load_file_meta`, `extract_devices_info` from `veusz_helpers.common.metadata`.
`_load_devmeta_time_ranges` canonicalizes timestamps and applies the
inverted-pair policy for the sync path; generation stays metadata-free.
The original module's `vsz_func` dependency (Veusz registry access at import
time) made it unusable in the frozen distribution.

### `get_existed_cfgs(dir_cfgs)` → `{pcid: [stems, …]}`

Defined in `tcm/config_yaml.py`. Globs `*.yaml` in `dir_cfgs`, skips stems
rejected by `is_ignored_config_stem()` (missing `@`, or a whole-stem parenthesized trigger) or
`is_explicit_only_stem()` (unless `include_temporary`), derives
pcid from stem via `format.probe_from_name`, keeps all stems per pcid.

### `find_stale_cfgs(cfgs_existed, dir_cfgs)` → stale pcid set

Defined in `tcm/config_yaml.py`. Opens each YAML, reads `input.path`. If the
referenced file doesn't exist → pcid is stale. No `ProbeFiles` dependency —
checks YAML content directly. Per-stem details logged at DEBUG; the caller
(`processing.run`) logs the summary set at WARNING level. After regeneration,
`processing.run` re-checks and only warns about **still-stale** pcids that
are in `input.ids` — orphans not in `input.ids` are reported as skipped.

**Stale configs are never deleted** — only warned about.  The user decides
how to handle them (manual cleanup, re-pointing `input.path`, etc.).

### `has_run_yamls(dir_run)` → bool

Defined in `tcm/config_yaml.py`. Returns True when `cfg_proc/run/` contains
at least one YAML.

## Processing

### `processing.run(cfg)` — canonical orchestrator

Accepts a Hydra-composed `DictConfig` (from `@hydra.main`). All groups
(input, out, filter, program) are fully resolved — no MISSING sentinels.

**Binary inputs (NC/HDF5)**: if ``input.path`` suffix is non-text (``.nc``, ``.h5``, …),
config discovery/generation is **skipped** — ``run()`` calls ``run_processing()``
directly, once per ``input.tables`` entry (if present), or once inferring pcid from
path stem.  These files carry their own coefs (``/{tbl}/coef/`` group) and are not
part of the per-text-file config sweep.

**Text inputs (CSV/TXT)**: the full discovery pipeline runs as below.

1. **Config generation** (idempotent, **skipped when ``input.path`` ends with ``.yaml``**):
   ``config_yaml.save_config_to_yaml(cfg, ...)`` is called when:
   - Stale configs exist (source file deleted), OR
   - No configs exist, OR
   - New source files are found that have no config yet — detected via
     ``meta_finder.discovery.search_csv_files()`` for **both** wildcard mode and specific
     ``input.ids`` (when requested IDs lack configs but source data may exist).
     That same discovery map is forwarded to config generation, avoiding a
     second scan.
   After generation, orphan configs (no matching source file) produce a
   **warning only** — configs are never auto-deleted.
2. **Device-metadata sync** (**skipped when ``input.path`` ends with ``.yaml``**):
   `sync_yamls_devmeta_and_hydra(dir_raw.parent, dir_cfgs, cfgs_existed)`
   pushes `time_ranges` from `info_devices.yaml` into run YAMLs that lack them.
3. **Resolve which configs to process** (by `input.ids` or all).
   When specific IDs are requested and some have no config after discovery
   (source data truly absent), ``ValueError`` is raised — the error is now
   justified because config generation was already attempted in step 1.
4. **Filter by ``yaml_path``** (derived from ``input.path`` ``.yaml`` suffix):
   ``path_in.stem`` is matched against YAML stems using
   ``csv_load._pattern_to_regex()`` — only matching stems are kept.
5. **Filter by ``input.path``** (when not a directory **and no ``.yaml`` suffix**):
   the CLI ``input.path`` may be a glob/regex pattern; each YAML's stored
   ``input.path`` is always a **resolved absolute path** to a concrete file.
   The filter matches the CLI pattern against the YAML's resolved ``input.path``
   filename using ``csv_load._pattern_to_regex()``.  Raw and corrected filename
   counterparts are equivalent: ``meta_finder.instruments.tcm.mod_name()`` supplies both
   spellings (``I_070.TXT`` ≡ ``@i_70.TXT``), so a composite selection built
   from corrected files keeps configs backed by their raw sources.
6. `cli.process_loading_yaml(run_processing, base_cfg=cfg, dir_cfgs=..., cfgs=..., n_cfgs_existed=...)`
   — loads each YAML, merges on top of `cfg`, validates stem match, calls `run_processing(cfg_dc)`.
   Returns `(processed_pcids, failed_pcids, last_cfg)`.
7. Combined output: `_combine_probes()` merges per-probe groups with `probe`
   dim (if >1 probe). Every outcome is logged at INFO — skip reason
   (`out.db_path` unset / no positive `out.dt_bins` / avg file missing),
   start target (`Combine N probes → file`), completion counts
   (`Combine complete: …`); a failure is logged via `lf.exception` and
   swallowed so the `[# Done]` terminal boundary always prints (burst-write precedent).
8. Terminal log: `"[# Done] {n_ok} probes: {pcids} ok | {n_skipped} skipped ({pcids}) | {n_failed} failed ({pcids})"`
    Counting is by **distinct probe** for the ok/skipped lines (a probe that fails
    on one YAML but succeeds on another is considered successful); a probe that
    fails on every YAML contributes one entry per failed YAML attempt, and when a
    probe has several configs the config stems are listed instead of the bare
    probe id so duplicate configs are not collapsed into a vague entry.

### IO error recovery

`tcm.recovery.retry_recoverable` is the single retry policy shared by the CLI and
processing pipeline.  Transient `OSError` failures are retried at the operation
that failed, from inner to outer: load (`_load` in `run_processing`),
process/persist (`_process_and_persist`), then the whole probe
(`process_loading_yaml`).  Each boundary restarts only its own operation;
incremental storage skips already-covered groups, so completed bins are not
duplicated on retry.

The first failure logs a full traceback; later attempts log one line.  Backoff is
5, 10, 20, 40 minutes (the last delay repeats).  In the GUI the worker pauses on
`PauseGate` during backoff; Resume unblocks it immediately, and a resume within
`RECENT_RESUME_WINDOW_S` skips the first re-pause.  `FileNotFoundError`,
`NotADirectoryError`, `IsADirectoryError`, and non-IO exceptions keep the
existing skip semantics.

### `run_processing(cfg)` — single-file processing

1. Derive probe identity (pcid) and table name (tbl):
   - **Binary input** (NC/HDF5 suffix): pcid ← ``input.tables[0]`` via
     ``format.to_pcid_from_name()``, tbl ← ``tables[0]`` as-is.
     ``run()`` pins ``tables=[single_tbl]`` per call when iterating.
   - **Text input** (CSV/TXT): pcid ← path stem via ``format.stem_to_pcid()``
     → ``format.to_pcid_from_name()``, tbl ← ``pcid_to_raw_name(pcid)``.
2. Resolve output paths via `paths.PathLayout.from_cfg()` + `layout.apply_to_cfg(cfg.out)`
3. **Phase 1 — Load coefs**: `get_coefs_from_cfg()` + merge file coefs + HDF5 auto-migrate
   (extract coefs from `.raw.h5` if `.raw.nc` absent)
4. **Phase 2 — Calc/update coefs**: `prepare_coefs()` — zeroing rotation from
   `time_ranges_zeroing`, azimuth correction from `time_ranges_azimuth` (data-driven
   tilt direction) and/or `azimuth_add`/`coordinates` (manual/declination via WMM
   ([pygeomag](https://pygeomag.readthedocs.io/en/latest/)) at the station location for the current date)
5. **Phase 3 — Save coefs**: write changed coefs to NC file (NC source or raw_db_path)
   or run YAML (when h5py is unavailable). NC-source coefs overwrite in-place (bypasses data-skip guard).
   CSV+H5 sources always write coefs (idempotent via `save_coefs_to_nc`) — multiple
   probes may share one `*.raw.nc`, each needing its own `/{tbl}/coef/` group.
    Changed coefs are **always** mirrored to the run YAML when `yaml_path` exists
    (not just when h5py is unavailable) — keeps the config readable. Changed entries receive
    full-second ISO timestamps in `dates`, and the merged coefs' `date` becomes the latest
    timestamp. A successful YAML write consumes `input.calib`.  Before first modification,
   `update_coefs_in_run_yaml` creates a timestamped backup
    (` - backupYYMMDD_HHMM.yaml` — explicit-only marker (`-backup…`), so ignored for
    discovery unless explicitly selected; a newly generated config uses
    ` - originalYYMMDD_HHMM.yaml`);
    subsequent updates reuse the same backup.
6. **Phase 4 — Save data**: append raw data to `*.raw.nc` via `nc_incremental_update`
   (skip for NC sources **or** when raw NC fast-path was taken — see below).
   Runs after Phase 3 because coefs may be in the same NC file.
7. **Raw NC fast-path** (text source + `*.raw.nc` exists + ``time_ranges`` ⊆ existing):
   skip text parsing entirely — load ``ds_raw`` + coefs from ``*.raw.nc`` instead.
   Phase 4 save is also skipped (data already there).  Text files may be absent:
   when the source file is missing, the NC's ``/{tbl}/logFiles`` must contain a
   ``fileName`` entry matching the source (``{parent}/{stem}`` format) — prevents
   loading from an NC built from a different file.  Configs whose text file is
   absent but whose raw NC has a matching log entry are **not** marked stale.
   Helpers: ``_load_raw_nc_if_covered``, ``_source_file_in_nc_log``,
   ``config_yaml._raw_nc_has_source``.
8. **Trim fast-path** (``out.overwrite_db="trim"`` + ``time_ranges`` ⊆ existing):
   trim all NC files (raw, noavg, bins) to ``time_ranges`` via
   ``trim_group_to_range``, re-export TSV from NC, and return — no
   reprocessing needed.  When ``time_ranges`` extends existing, falls through
   to step 9 (append new data).  Helpers: ``_read_run_params``,
   ``_time_ranges_in_nc``, ``_trim_all_nc``, ``_export_tsv_from_nc``.
9. Process + persist via `_process_and_persist()` — passes `coef_zeroing_matrix`
   + `run_params_text` + `overwrite_db`
   to `_xr.physical.process()`

### Phase-stopping (`program.return_`)

Controls how far the pipeline runs before stopping. See `config_tuning.md`
(§Phase-stopping) for the complete decision table with return values.

`<cfg_from_args>` causes `main_init` to return the raw `DictConfig` before
type conversion — `run_processing` receives an unconverted config, so no data
is loaded and no output is written. `process_loading_yaml` still dispatches
to `run_processing` for each config (the early exit is inside `main_init`,
not before dispatch). Existing user-edited configs are **not** overwritten —
`save_config_to_yaml` is only called when configs are stale, missing, or new
source files appear (see `processing.run()` config generation block, ~lines 292–321).

`<saved_coefs>` stops `run_processing` after Phase 3 (coef persistence to
YAML with backup + NC), before Phase 4 (raw NC save) and data processing.
`<saved_raw>` stops `run_processing` after Phase 4 (coef persistence + raw
NC save). `<saved_noavg>` and `<saved_all>` stop after the corresponding
NC write in `_process_and_persist`.

`<plot>` stops after load + coef preparation, before Phase 3 — no coefs, raw
NC, processed NC/TSV or metadata are written. It builds
:func:`tcm._xr.physical.plot_bundle` and publishes the raw/computed channels
through the runtime plot sink/queue. :func:`tcm.processing.plot_processing` is
the headless parity wrapper; non-Run GUI paging calls
:func:`tcm._xr.plot.load_plot_page` directly (row-addressed for CSV, windowed
for NC/HDF5, decimated; no writes).  `program.plot` carries
`time_start`/`time_end`/`max_points`/`page_rows`/`anchor`; GUI row mode adds
`row_offset`/`row_count`/`preroll_rows` internally.

### Time correction

The inclinometer firmware timestamps at integer-second resolution via
`Y,M,D,H,M,S` columns. At 10 Hz sampling, 10 consecutive rows share the
same second (e.g. `2000,1,1,0,14,12`). `time_corr()` in `csv_io.time_corr`
(called inside `csv_load.load_from_csv_gen`) corrects this.

The correction pipeline (`_correct_time`):
1. Subset to in-range data — out-of-range data never enters HWM or bilateral
2. `_trim_overlong_runs` — fractional grids absorb surplus; only on an exact integer grid are unplaceable samples (> 1 s after label) dropped
3. `_bilateral_check` — isolated spikes (O(n) per iteration)
4. `_hwm_check` — sustained backward sections (O(n))
5. `_find_hole_edges` — segment boundaries on clean subset
6. `_snap_to_grid` — `g(k) = origin + k·dt_step` per segment

Three modes are available via `input.corr_time_mode` — see `config_tuning.md`
(§Time correction modes) for the mode decision table and config fields.

**Cross-chunk grid alignment.** During chunked CSV loading `csv_read_gen` sets
`_grid_state.align_chunks`; `_resolve_freq` estimates once and locks that grid frequency for every
chunk/file of the probe, and `_snap_to_grid` uses `GRID_ORIGIN_NS` (epoch) for every segment. Grid
nodes are therefore `k·dt_step` on one lattice across chunks and files. `fs_rounding` chooses the
compromise: `1` Hz with the 3σ lower confidence bound gives a standard integer grid for instrument
comparison; finer values (e.g. `0.001` or `3`) keep a precise fractional grid. A new probe
re-estimates; edge (`first_last_row`) scans never lock a frequency.

**Determined frequency persistence.** After a probe load the per-chunk estimates are collected and a
robust median is rounded with `fs_rounding` (`robust_freq`). It is logged; in the GUI it is pushed into
the tksheet `input.fs` cell and appended to the metadata comment as
`Calculated fs=…, processed fs=…` (idempotent), so closing the sheet asks the user to apply it. Outside
the GUI only the warning is emitted. A mismatch against the grid used in the run, or against an
explicitly set `input.fs`, logs a warning; the re-run then loads it and snaps on that grid without
re-estimating.

**Diagnostics bitmask** — `save_time_corr_diagnostics()` and
`plot_time_corr_diagnostics()` produce NPZ arrays (accumulated across chunks)
with action bitmask per sample:

| Bit | Constant | Meaning |
|-----|----------|---------|
| `0x01` | `DiagBit.TRIM` | Unplaceable sample dropped (> 1 s after floored label) |
| `0x02` | `DiagBit.SPIKE` | Bilateral outlier, dropped |
| `0x04` | `DiagBit.BACKWARD` | HWM backward section, dropped |
| `0x08` | `DiagBit.HOLE` | Data gap > dt_hole starts here |
| `0x10` | `DiagBit.ALARM` | Point-wise snap correction exceeds threshold |
| `0x20` | `DiagBit.NOT_MONO` | Non-monotone after snap, masked |
| `0x40` | `DiagBit.OUT_OF_RANGE` | Excluded by time_ranges |

### Diagnostics under chunked CSV loading

When `input.blocksize` is set (default 500 K), `csv_read_gen` feeds each chunk
through `csv_process` → `time_corr` independently.  Two mechanisms ensure the
diagnostics NPZ is a **single consolidated file** per probe rather than a
per-chunk overwrite:

1. **Append-merge** — `save_time_corr_diagnostics` checks if the target `.npz`
   already exists.  If so, it loads the existing arrays, offsets the new `index`
   by the stored `n` (cumulative series length), concatenates `index` / `action`
   / `dt_s`, and sums `n`.  `freq` / `rms_theory` keep the latest non-zero
   value (last chunk's estimate).

2. **Overlap exclusion** — `csv_process` prepends `t_prev` (the last
   `2·⌈fs⌉` samples from the previous chunk) to the current chunk's date for
   time-correction continuity.  This overlap is excluded from diagnostics via
   the `diag_first` parameter to `time_corr`, preventing duplicate events at
   chunk boundaries.

The per-chunk **plot** is skipped entirely.  Instead, `csv_read_gen` produces
a single final plot from the accumulated NPZ after all chunks are processed
(`t_obs_ns=None` → sample-index x-axis, correct for the merged multi-chunk
index offsets).

**Limitation**: `freq` and `rms_theory` in the merged NPZ reflect the *last*
chunk's estimate.  Since frequency is estimated independently per chunk
(~5.02 Hz ± 0.003 Hz typical), this is acceptable for diagnostic purposes.

### Empty chunks under `time_ranges`

A chunk whose every row falls outside `input.time_ranges` is **empty**, not a
fatal condition: `csv_read_gen` catches `NoTimeSelectedError` from
`csv_process`, logs `Skipping empty chunk (all outside time range)`, advances
`n_rows`, and continues with the next chunk.  `t_prev` is deliberately kept:
it also drives `diag_first` (overlap exclusion), so dropping it would make the
next chunk look like the first one and clear the accumulated diagnostics NPZ.
The refusal survives only at the
`load_from_csv_gen` level: when **no** chunk yields in-range data, it re-raises
the stored `NoTimeSelectedError`, so a misconfigured window still points at
`time_ranges` instead of the downstream `No data loaded` abort.  Chunk state
travels through the nested `_state` dict because `csv_read_gen(**cfg)` receives
a copy of the config mapping.

### Filter stages (load vs process)

Filtering is split into two distinct stages by namespace:

1. **Load-stage** (`input.min`/`input.max` + `input.time_ranges`) — rows **dropped**. Applied in `_xr/io.py::load_raw()` for **all** sources (NC/HDF5: `apply_load_time_ranges` + `filter_drop_rows`; CSV: `filter_drop_rows` only, time_ranges applied by `time_corr`).

   **Range mask end-bound semantics**: `input.time_ranges` end values are
   **inclusive** in the config (user specifies `"2026-07-20T09:55:05"` meaning
   "through that second").  Internally, `make_range_mask` converts to
   **exclusive**: whole-second ends get +1 s (`< 09:55:06` includes all
   sub-second data within that second), sub-second ends get +1 ns.  This
   prevents boundary data loss from CF float64 round-trip precision drift
   (~200 ns at current epoch) when re-reading NC files.
   `input.time_ranges` is parsed once at the boundary by
   `csv_io.time_corr.parse_time_ranges` into a flat `datetime64[ns]` array
   (`NaT` = open bound); `make_range_mask` and config checks see only that type,
   and `format_time_ranges` turns it back into ISO text for logs/YAML.

2. **Process-stage** (`filter.min`/`filter.max`) — values → NaN, rows **preserved**. Applied in `_xr/physical.py::process()` via `filter_nan_out()`. `bad_p_at_bursts_starts_period` NaN-out in `calc_pressure()`. `g_minus_1`/`h_minus_1` NaN-out in `calc_velocity()`.

### Filter expansion

`cfg.input.min`/`max` (load-stage DROP) and `cfg.filter.min`/`max` (process-stage NaN-out)
both support `M` as a shorthand for `Mx`, `My`, `Mz`. Expansion runs at compose time via
`_xr/filters.expand_m_shorthand()` — field semantics and YAML examples:
[§`input.min` / `input.max`](../reference/config_reference.md#input-min-max).

### Processing pipeline stages

`_xr/physical.py::process()` applies the following operations.  The stage-tree
order is `NaN out` → `binning_raw` (raw bins only) → `velocity` → `pressure`;
the actual binning call is raw-side for `0 < dt ≤ dt_min_binning_proc` and
processed-side for larger bins, where it is charged to that bin's `pressure` pass.
User-facing stage sequence and branch points:
[Processing Guide §Pipeline flow](../user_guide/processing.md#pipeline-flow-per-config-run_processing).

1. **NaN out** — NaN-out on raw columns where `cfg_filter.min`/`max` thresholds exceeded
2. **velocity** — calibration (`fG`/`fInclination`), `g_minus_1` NaN-out on computed `GsumMinus1`, `v_abs_from_incl(kVabs, calc_version)`, `h_minus_1` NaN-out on computed `HsumMinus1`, `polar2dekart`
3. **pressure** — `polyval2d` over `(u, t)`: `u` = `P`/`P_counts`, `t` = `Tp` (from `TempP`) else `T` (from `Temp`), both corrected by the `PTemp` linear triple in `temperature_channels()`; plus `bad_p_at_bursts_starts_period` (first-2-per-burst NaN-out; the removed count is logged)
4. **binning** — `resample(time=dt_bin).mean()` with NaN threshold on valid-sample count.  Raw-side binning advances `binning_raw`; processed-side binning advances the current `pressure` pass.  When data is large (≥ 100 K rows), a persistent `TqdmCallback` is registered in `process()` and passed to each `binning()` call; the dataset is chunked along `time` (1 M rows) and `.compute()` materialises the dask graph so task-level progress is shown in a single bar shared across all bins (`_RESAMPLE_CHUNK_N`, `tqdm_cb` parameter).

Coefficient application order (inside the velocity kernel, `calc_velocity()`):
`prepare_coefs` (zeroing rotation) → `fG(Ag,Cg)` → `fInclination` → `v_abs_from_incl(kVabs, calc_version)` → `azimuth_shift_deg` → `polar2dekart`

### Memory management

All calculations use float64 for full precision; data is downcast to float32
only at NC write time (`_downcast_float32` in `storage.py`).  Coefficients
(`/{tbl}/coef/` HDF5 group) are always stored as float64.

CSV loading is chunked (`input.blocksize`, default 500 K rows) to limit
per-chunk memory.  Chunks are progressively concatenated in `load_raw()`
and `_load_batch()` — each chunk is freed after merge, avoiding the
previous pattern of holding all frames + concat result simultaneously.

Before iteration starts, `estimate_n_chunks()` samples the first 1 MB of
each source file (counts `b'\n'` bytes, extrapolates total lines, divides
by `blocksize`) to seed `set_work()`.  Each processed chunk calls
`advance()` which advances the overall progress bar fractionally within the
current stage's allocation — so the bar moves smoothly instead of freezing
until all chunks complete.

Between probes, `gc.collect()` runs in `cli.process_loading_yaml()` to
release the previous probe's data before the next one loads.  On Windows,
HDF5 uses mandatory file locking — `ds_raw.load()` + `ds_raw.close()` is
called before h5py opens in append mode to release the read-only handle.

Rough per-chunk memory for CSV (float64, 6 data columns):
`500 K rows × 6 cols × 8 B ≈ 24 MiB` (data only, +DataFrame overhead).

### Column order

Output columns follow this ordering — see `config_tuning.md`
(§Column order) for the full specification including Vabs/Vdir save policy
(computed on-the-fly for per-probe TSV only; never persisted in NC
or combined TSV; `inclination` excluded from combined TSV).

### Text type → column layout

`csv_load.format_parts_select_raw(file_path)` auto-detects columns from the
file header. `format_parts_select(text_type)` is the fallback. The column
variants per `text_type` are documented in `config_tuning.md`
(§Text type → column layout).

### Output persistence

`_process_and_persist()` writes each bin result to shared NC files using
**per-probe groups** (not per-probe files). PathLayout resolves the paths
at the top of `run_processing()`.  Both incremental storage helpers return a
skip reason (empty on write); `run_processing` folds them into the closing
`Write` boundary as `Persisted …; saved: …; skipped: …` or
`No new output for …; skipped: …`, plus `; raw: …` for a skipped Phase 4.
Idempotent re-run skips are therefore INFO statistics, not warnings
([message patterns](../user_guide/console_messages.md#write-completion-messages)).
When the result dataset is still
dask-backed (e.g. the no-avg output), a per-bin `TqdmCallback` wraps the
NC write so `to_netcdf` triggers `.compute()` with task-level progress
(`processing.py` — `_is_dask` / `_nc_ctx` guard).

| dt_bin | Target file | Group | Example |
|--------|-------------|-------|---------|
| `0` (no-avg) | `not_joined_db_path` (`*.proc_noAvg.nc`) | `/{pcid}/` | `/i01/` |
| `>0` (binned) | `avg_db_path` (`*.proc_Avg.nc`) | `/{pcid}bin{bin_s}s/` | `/i01bin600s/` |

Combined output lives in `db_path` (`*.proc.nc`) — see
[Combined multi-probe output](#combined-multi-probe-output).

Fallback: when PathLayout fails (no `_raw/` ancestor), output goes to
`cfg.out.dir / @{pcid}.nc` — per-probe files only as last resort.

**CSV/TSV export**: each binned result (`dt_bin >= dt_bins_min_save_text`) is
exported to `{text_path}/{timestamp}{suffix}@{pcid}.tsv`.  Dev default:
threshold ≥ 1 s → no-avg (dt_bin=0) skipped.  **noh5 dist** default:
`dt_bins_min_save_text=0` → no-avg TSV enabled alongside 1 h bin.

**Logging directory**: configured in `cfg_proc/config.yaml` via
`hydra.run.dir: ./cfg_proc/log/${now:...}`. Since `os.chdir(data_dir)` is called
before `@hydra.main`, logs go to `{data_dir}/cfg_proc/log/{timestamp}/`.

Per-probe groups in `*.proc_Avg.nc`: each binned result is stored as a NetCDF4
group (`/{pcid}bin{bin_s}s/`) within a shared file. No-avg per-probe groups
live in `*.proc_noAvg.nc` (`/{pcid}/`). `_combine_probes()` reads from
`*.proc_Avg.nc`, concatenates along a `probe` dimension, and writes combined
groups to `*.proc.nc` (see below).

```python
ds_combined = xr.concat(per_probe_datasets, dim="probe").assign_coords(probe=pcids)
```

### Batch mode

A run YAML may contain a top-level `files` list. When present,
`run_processing()` iterates `cfg.files`, loads each, concatenates progressively,
and processes once. Implemented in `_load_batch()` (`tcm/processing.py`).

Multi-file concatenation trusts input file order — data flows through in the
order files are discovered (or listed in `cfg.files`). Chunks are freed after
each progressive `xr.concat` to limit peak memory. The NC incremental append
layer handles overlap/position logic downstream.

### Combined multi-probe output

When multiple probes are processed in one run, `_combine_probes()` in
`processing.py` reads per-probe binned groups from `*.proc_Avg.nc`, merges
them along a `probe` dimension, and writes combined groups to `*.proc.nc`.
Only **distinct** pcids are combined — multiple stems (source files) for
the same pcid are deduplicated via `dict.fromkeys()`. No-averaged
(`dt_bin=0`) data is **never combined** — per-probe only.
Skipped when `H5_AVAILABLE` is `False` (when h5py is unavailable).

See [Processing §Combined multi-probe output](../user_guide/processing.md#combined-multi-probe-output)
for the output format and group structure.

### Re-run behavior

On re-processing the same input data, each output type handles idempotency
differently:

| Output | Re-run behavior |
|--------|----------------|
| `*.raw.nc` | **SKIP** — same fileName + mtime detected via log table |
| `*.proc_Avg.nc` | **SKIP** — new time range ⊂ existing range |
| `*.proc_noAvg.nc` | **SKIP** — new time range ⊂ existing range |
| Combined groups | **Overwrite** — always rewrites from per-probe groups |

If processing parameters changed (coefs, filter thresholds), the pipeline
raises `ValueError` with a unified diff showing what changed. Pass
`out.overwrite_db=splice` to force reprocessing.

for the re-run decision matrix and [Config Tuning §overwrite_db behavior](../reference/config_tuning.md#overwrite_db-behavior)
for the full decision tables.

`overwrite_db="splice"` triggers :func:`splice_group` which keeps data outside
``[ds_new.time.min(), ds_new.time.max()]`` intact (head + tail) and replaces
the overlapping portion with reprocessed results.  TSV is read from NC after
splice (not from in-memory ``ds_out``) to include the preserved head/tail.

### Incremental update

`store_processed_incremental()` in `_xr/storage.py` checks if the target group
already has data covering the time range before writing. Skips if new data is
fully contained in existing range — avoids duplicates on re-run.  When
`filter_params` is provided, the function appends a new interval to
`/param_spans/{group}` **after** the data write (not as HDF5 attributes on the
data group).  On skip, the latest stored entry is compared to current params —
a `ValueError` is raised if they differ (unless `overwrite_db="splice"`).
See `config_tuning.md` (§Incremental append positions) for the position-aware
append strategy decision table and `config_tuning.md` (§Log-based dedup)
for the log-based skip/resume/new-file decision table.

Two primitives support the ``overwrite_db`` + ``time_ranges`` design:

- ``splice_group(nc_path, tbl, ds_new)`` — replaces the overlapping portion
  of *tbl* with *ds_new*, preserving head/tail outside the new time range.
  Uses boolean masking for robust boundary handling.
- ``trim_group_to_range(nc_path, tbl, time_start, time_end)`` — trims *tbl*
  to ``[time_start, time_end]``.  Deletes the group entirely when all data
  falls outside the window.

### `process_inmemory(ds, coefs, ...)` — standalone API

For callers/tests that already have a Dataset in hand. Defined in
`tcm/processing.py`. Pass-through to `_xr.physical.process` with optional
persistence.

## Raw NC storage

Raw data and coefficients are persisted in separate phases (see [run_processing](#run_processingcfg--single-file-processing)):

**Coefficient persistence (Phase 3)** — runs for ALL source types:
- **NC source**: changed coefs (from zeroing/azimuth) are written back to the
  source NC file directly.  Before writing, `ds_raw` is materialised into
  memory (`load()`) and the netCDF4 file handle released (`close()`) so h5py
  can open in append mode.  When coefs are unchanged, no memory is allocated
  and no file handle is touched.  `OSError` (e.g. file locked by another
  reader) is caught and logged as a warning — processing continues with the
  in-memory data.
- **CSV/HDF5 source + h5py**: all coefs written to `raw_db_path` NC via
  `save_coefs_to_nc` (after Phase 4).  Multiple probes may share one `*.raw.nc` —
  each gets its own `/{tbl}/coef/` group.  `save_coefs_to_nc` is idempotent:
  `h5copy_coef` handles both group creation and overwrite.  Before writing,
  `ds_raw.load()` + `ds_raw.close()` releases any lingering netCDF4 read handle
  (required for the autoload fast-path where `ds_raw` was loaded from the same
  `*.raw.nc`; no-op when Phase 4 already closed the handle).
- **When h5py is unavailable**: changed coefs written to the run YAML (`cfg_proc/run/*.yaml`)
  via `config_yaml.update_coefs_in_run_yaml()`.

**Data persistence (Phase 4)** — CSV/HDF5 sources only:
1. Checks `cfg.out.raw_db_path` — if absent, no raw NC storage
2. Releases xarray's netCDF4 read handle on the source Dataset (`ds_raw.load();
   ds_raw.close()`) before the h5py write — Windows HDF5 mandatory locking
   prohibits opening a file that already has a read-only handle.  Same pattern
   as the binary-source coef write guard (Phase 3).
3. Appends data via `nc_incremental_update()` (see [Incremental append (NC)](#incremental-append-nc))
4. Skips entirely for NC sources (data already in the file)

**HDF5 auto-migrate** (Phase 1b) — runs before `prepare_coefs`:
- If `*.raw.h5` exists but no `*.raw.nc`, extracts coefs from the HDF5 file
  via `incl_calc.coefs.load_coefs()` and merges them into the coefs dict
  before zeroing calculation. Migration is one-way — subsequent runs read
  from NC; the HDF5 file is preserved but no longer written to.

When coefs are written, the log distinguishes new from overwritten datasets:
```
Coefs saved to ...//incl01: 12 datasets (2 overwritten)
```

## Incremental append (NC)

`_xr/storage.py` — replaces the HDF5 `append_through_temp_db_gen` (temp file +
ptrepack). NC4 unlimited dimensions support native append — no temp file needed.

**Core principle: never re-sort**. Data is appended or prepended in the
order it arrives. If overlapping timestamps are detected, the new data
is **trimmed** (existing data always preserved) and a warning is logged.

### Position-aware append

`_time_range_overlap(new_min, new_max, ex_min, ex_max)` classifies where
new data lands relative to existing. The position classification and write
strategy are documented in `config_tuning.md` (§Incremental append positions).

All write strategies are **O(1) in existing data size** — no full-dataset
read or `xr.concat` is ever used:

- **AFTER / OVERLAP_TAIL**: trim new data using existing time range (already
  in hand from h5py), then `_append_to_nc_group()` (h5py resize + write).
  No existing data read needed — O(new_data) memory.
- **BEFORE / OVERLAP_HEAD**: `_prepend_nc_group()` — h5py resize + chunkwise
  shift of existing rows right, then write new rows at index 0.
  O(chunk) memory, where chunk default is 50 000 rows.
- **Resize fallback**: `_rebuild_and_append()` — when h5py `resize()` fails
  (non-extendable datasets), builds a new group with `maxshape=(None,)`,
  copies old data chunk-wise from h5py, then appends new data.
   O(chunk) memory.

`store_processed(mode='a', group=...)` delegates entirely to
``append_to_nc()`` — no ``to_netcdf(mode='a')`` attempt, no fallback chain.
This gives two properties out of the box:

1. **Extendable from the start** — ``_write_dataset_to_nc_group`` creates
   all datasets with ``maxshape=(None,)`` so ``_h5py_extend_group`` can
   resize them on subsequent appends without ``_rebuild_and_append``.
2. **Position-aware writes** — ``_Overlap`` (Allen's interval algebra)
   classifies the new data against the existing time range and only writes
   the non-overlapping head/tail, preventing duplicate timestamps.

**CF float64 dedup**: ``store_processed_incremental`` checks containment at
both nanosecond precision and CF float64 precision (seconds since epoch,
``float64`` ≈ 100 ns resolution at current epoch).  New timestamps that are
distinct at ns precision but collapse to the same ``float64``-second value
on disk are treated as contained — preventing duplicate time indices after
encoding.

### Combined group lifecycle

`_merge_groups_to_combined()` reads per-probe binned groups from
`*.proc_Avg.nc`, concatenates along a `probe` dimension, and writes the
combined result to `*.proc.nc` via ``to_netcdf(engine="netcdf4", mode="a")``.
On re-run:

1. **Skip** — `_combined_group_is_current(combined_path, per_probe_path, ...)`
   checks if the existing combined group is readable (h5netcdf validates
   dimension-scale metadata) and its time range covers all per-probe groups.
   Per-probe groups are read from *per_probe_path* (``.proc_Avg.nc``),
   **not** from *combined_path* (``.proc.nc``) — the two files are
   separate.  If everything is current, no write occurs.
2. **Delete + fresh write** — when the combined group is missing, unreadable,
   or its time range no longer covers all per-probe groups, it is deleted via
   ``delete_h5py_group()`` before writing.  Combined groups use ``to_netcdf``
   directly (not ``_write_dataset_to_nc_group``) to produce correct
   dimension-scale metadata for string coordinates like ``probe``.

After any h5py resize (`_h5py_extend_group`, `_prepend_nc_group`),
dimension scales (`make_scale`/`attach_scale`) are re-attached so
`xr.open_dataset(engine="netcdf4")` can read the group back.
Before the combine step, `ensure_dim_scales()` repairs scales across all
groups in a file — defensive against files corrupted by older runs.
It performs a **read-only pre-check** first: only opens in write mode
when scales are actually missing.  This prevents HDF5 metadata bloat
from redundant `attach_scale` calls (+736 bytes per file per call when
the scale was already attached).
The safety guard ``dset.shape[0] == n_time`` prevents attaching the ``time``
scale to datasets with a different first-axis length (e.g. a ``probe``
coordinate with 2 elements).
On Windows, HDF5 mandatory file locks can cause `OSError` when opening
a file whose netCDF4 handle was recently closed; `ensure_dim_scales`
catches both `RuntimeError` and `OSError` gracefully (warning + continue).

### Log-based dedup + resume

`check_file_vs_log(cur, existing_log)` in `_xr/storage.py` returns a 3-way
decision (SKIP, RESUME, NEW_FILE). The decision table is in
`config_tuning.md` (§Log-based dedup).

**RESUME mode** (`_resume_append()`): when the same source file was updated
(newer mtime), only data after the existing last timestamp is appended.
The log is updated with a **single row** per fileName (replacing the old row)
spanning the full range from original start to new tail end — keeps the log
idempotent and avoids precision drift from CF float64 round-trip.
The existing last timestamp is read as raw ``float64`` seconds from h5py
(no ns round-trip) for precision-faithful comparison.

**Overlap warning**: when new data overlaps existing data *and* the file
is a different source (not a resume), `append_to_nc()` logs a warning
and trims the overlapping portion of the new data — existing data is
never modified or removed.

### nc_incremental_update flow

`nc_incremental_update(ds_new, nc_path, tbl, file_meta)`:
1. Read existing log via `read_nc_log()` → `xr.Dataset`
2. `check_file_vs_log(cur, log)`:
   - `SKIP` → return `False`
   - `RESUME` → `_resume_append()` (trim tail + `_append_to_nc_group` + update log)
3. `NEW_FILE` → `_append_positional()`:
   - Read existing time range via h5py
   - `_time_range_overlap()` → classify position
   - On overlap: **warn** + trim new data
   - `append_to_nc()` → optimal write strategy per position
4. Append log record (one row per source file)

### h5py-only file I/O

All file operations in `append_to_nc()` and `_write_dataset_to_nc_group()`
use **h5py exclusively**. Mixing xarray's `to_netcdf` (netCDF4 backend) with
h5py on the same file within one process causes stale HDF5 file-handle entries
in xarray's LRU file-manager cache — the netCDF4 library fails with
`OSError: [Errno -103] NetCDF: Can't write file` or `OSError: Unable to
synchronously open file (file is already open for read-only)` when reopening
after h5py.

**Rule**: never hold an xarray/netCDF4 handle on a file while h5py opens it
for writing.  This applies to:

| Pipeline | Strategy | Code |
|----------|----------|------|
| Processing (Phase 3) | When `changed_coefs` is non-empty: `ds_raw.load()` + `ds_raw.close()` to release the read-only netCDF4 handle, then `save_coefs_to_nc` opens with h5py in append mode.  When coefs unchanged: no memory overhead, no file handle touched.  `OSError` caught and logged as warning. | ``processing.py`` Phase 3 |
| Processing (Phase 4) | Before `nc_incremental_update`: `ds_raw.load()` + `ds_raw.close()` to release the read-only handle (same pattern as Phase 3).  On Windows, HDF5 mandatory locking blocks ANY open (even read) when another handle exists. | ``processing.py`` Phase 4 |
| Processing (coefs write) | After Phase 4, before `save_coefs_to_nc`: `ds_raw.load()` + `ds_raw.close()` — required when `ds_raw` was loaded from the same `*.raw.nc` via the autoload fast-path (`_loaded_from_raw_nc`).  `load()`/`close()` are no-ops when Phase 4 already released the handle. | ``processing.py`` coefs write |
| Calibration (`run_calibration`) | Calls `ds.close()` before `h5copy_coef` writes to the **same** NC file | `calibration/run.py:241` |
| Storage (`append_to_nc`) | Uses h5py exclusively for writes; read via `autoclose=True` | `_xr/storage.py` |

The read step uses `xr.open_dataset(engine="netcdf4", autoclose=True)` to
release the netCDF4 handle immediately on context exit. The delete + write
steps use h5py only. Dimension scales are applied so `xr.open_dataset` can
read h5py-written groups back with proper dimension names.

### On-disk time encoding

All h5py time datasets (both data groups and log table) use CF-standard
encoding — defined once in `_xr/storage.py`:

```python
_EPOCH_NS: int = np.datetime64("1970-01-01", "ns").astype(np.int64)
_CF_TIME_UNITS = "seconds since " + str(...)
_CF_CALENDAR = "proleptic_gregorian"
```

| On-disk | In-memory | Encoder | Decoder |
|---------|-----------|---------|---------|
| `float64` seconds, attr `units="seconds since 1970-01-01"` | `datetime64[ns]` | `_dt_ns_to_cf()` | `_cf_to_dt_ns()` |

Datasets created with `maxshape=(None,)` along the time axis so
`_append_to_nc_group()` can `resize()` them for O(1) tail-appends.

_write_time_ds(grp, name, data)` writes the dataset + attributes in one call.
`_cf_to_dt_ns(raw, units)` is backward-compatible: it inspects dtype and handles
both CF `float64` seconds (parsing the epoch from the *units* string) and legacy
`int64` nanoseconds (from files written before this unification). This ensures
`store_processed_incremental`, `_read_nc_group_as_dataset`, `append_to_nc`, and
`read_nc_log` all decode identically.

#### Float64-seconds precision limit {#float64-seconds-precision-limit}

CF-standard `float64 seconds since 1970-01-01` has **~100 ns** effective
resolution for current timestamps (~1.76 × 10⁹ s uses 10 integer digits,
leaving 5–6 for the fraction).  Two `datetime64[ns]` values that differ
by < 100 ns are distinct in memory but **collapse to the same float64**
on disk.

This matters when `_snap_to_grid` produces timestamps differing by a
few nanoseconds (interpolation jitter at segment boundaries).  The
values are unique at `datetime64[ns]` precision so all in-memory
assertions pass, but the netCDF round-trip merges them into duplicates.

`store_processed_incremental` applies an **O(n) monotonicity dedup**
before writing: it checks `np.diff(float64_seconds) > 0` and drops
non-monotone positions.  This is the write-boundary guard.

The constant `storage.DT_CF_NS` (200 ns) is the single source of truth
for the CF encoding resolution.  It is used by:

- `store_processed_incremental`: monotonicity dedup before NC write
- `csv_io.time_corr._resolve_freq`: caps estimated frequency to
  `NS / DT_CF_NS` so that `_snap_to_grid` never produces a grid
  finer than the encoding can represent

### On-disk data encoding (dtype, compression)

All NC write paths apply two transforms before persisting:

1. **`_downcast_float32(ds)`** — `float64` → `float32` for every data variable.
   Coordinates (e.g. `time`) are left unchanged.  Float32 is sufficient for
   all measured geophysical data and halves on-disk size.

2. **`_compression_encoding(ds)`** — returns per-variable encoding dicts with
   `zlib=True, complevel=9, shuffle=True, fletcher32=True, dtype="float32"`
   for every numeric data variable.  String/datetime variables are excluded.

   For h5py-written groups (`_write_dataset_to_nc_group`, `_rebuild_and_append`),
   the equivalent h5py parameters are `compression="gzip", compression_opts=9,
   shuffle=True, fletcher32=True`.

No `scale_factor` / `add_offset` is ever set — avoids implicit dtype change on
read (xarray defaults to the on-disk dtype, not the scaled dtype).

### Battery variable

`Battery` is only relevant in raw NC files (`*.raw.nc`).  All processed
outputs (`store_processed`, `store_processed_incremental`, `save_netcdf`,
TSV export) strip it via `_drop_battery(ds)` before writing.  The raw
write paths (`store_raw`, `_write_dataset_to_nc_group` for raw incremental)
preserve Battery unchanged.

### Log table

`/{tbl}/logFiles` group in the NC4 file. Same on-disk encoding as data groups
(CF-standard float64 seconds):

| Variable | On-disk | In-memory | Description |
|----------|---------|-----------|-------------|
| `Date0` (dim) | `float64` s | `datetime64[ns]` | start time of data chunk |
| `fileName` | `S255` | `str` | source file name |
| `fileChangeTime` | `float64` s | `datetime64[ns]` | source file mtime |
| `DateEnd` | `float64` s | `datetime64[ns]` | end time of data chunk |
| `DateProc` | `float64` s | `datetime64[ns]` | processing timestamp |

`read_nc_log(nc_path, tbl)` → `xr.Dataset` with dim `Date0`.
`write_nc_log(nc_path, tbl, log)` — idempotent overwrite of the log group.
`keep_recorded_nc(cur_meta, log)` — xr-native dedup check.

## Path resolution

`paths.PathLayout` — declarative, lazily-evaluated path resolver (Layer 2).
Uses `find_dir_raw` and `_fallback_anchor` (Layer 1) for anchor detection.
Resolves output paths from structural anchors (`proc_dir`, `raw_dir`).

One device-dir rule for all writers (`PathLayout`, `bursts.fill_missing_bursts`,
GUI `_write_metadata`, `sync_yamls_devmeta_and_hydra`): raw files + `cfg_proc` +
`raw_db` live INSIDE the anchor; `info_devices.yaml`, `text_output/` and proc DBs
live in `anchor.parent` (proc DBs are shared per deployment dir — one file,
per-probe groups, time-scoped append). Regression: the digit/inclinometer
fallback in `PathLayout` set `proc_dir = anchor` (text output inside the data
dir while the GUI wrote `info_devices.yaml` to `anchor.parent`); the fix is the
shared `_fallback_anchor` in `paths.py` plus unconditional
`device_dir = dir_raw.parent` in `bursts.py`. Tests:
`test_path_resolution.py::TestPathLayoutFallback`,
`test_bursts.py::test_fallback_anchor_writes_sibling`.

### NC SCHEMA

```python
SCHEMA = {
    "raw_db":        ("raw_dir",  ".raw.nc",         True),
    "not_joined_db": ("proc_dir", ".proc_noAvg.nc",  True),   # per-probe no-avg
    "avg_db":        ("proc_dir", ".proc_Avg.nc",    True),   # per-probe binned
    "db":            ("proc_dir", ".proc.nc",        True),   # combined output
    "text":          ("proc_dir", "",                False),  # directory
}
```

Resolution hierarchy (`resolve(entity_name)`):
1. **Absolute path** — used as-is
2. **Relative path** — resolved relative to ``proc_dir``
3. **Auto-generation** — stem from ``RAW_DIR_NAME``-anchored directory + SCHEMA suffix

``db`` (``.proc.nc``) stores **combined** multi-probe groups only (probe
dimension). Per-probe binned groups live in ``avg_db`` (``.proc_Avg.nc``).
Per-probe no-avg groups live in ``not_joined_db`` (``.proc_noAvg.nc``).

`_constants.RAW_DIR_NAME` (`"_raw"`) is the single source of truth for the
raw-data directory name — all source and test code imports this constant
instead of hardcoding the string.

`select_input_db()` checks `.nc` first, falls back to `.h5` — enables
transparent migration from HDF5 to NC without config changes.

## CSV correction {#csv-correction}

For the user-facing description of input file handling, see
[Input / Output Guide](../user_guide/input_output.md).  The cleaner itself is documented in
[csv_io.clean](../../../../shared/csv_io/docs/clean.md).

Correction is a property of reading: `csv_load.resolve_csv_source(path) → (source, dest, read_as_is)`

- an existing `@` wins and is trusted: `(@, @, True)` ⇒ parsed as-is.  The undo diff is
  its lineage record, not a precondition for trust.  A defect (inverted edges, an
  inversion run longer than the `1000`-row constant, or a read error) demotes that
  exact file version for the session (`Verdict.NEEDS_REPAIR`) and the next read calls
  `csv_io.clean.refilter_csv` ⇒ the new removals merge into the **same** diff and
  `tcm.repair.commit_data_edges` renames the `@` file and its diff from the data's
  own first row; the run YAML's `input.path` follows, while its stored window and its
  own name move only if that window was still the auto default (a user crop stays);
  no `@…-1` copy is created.  The verdict is cached per `(path, mtime, size)`, so a
  rewritten file is trusted again;
- otherwise the raw is the source and `dest` is the canonical `@` name
  (`mod_name(name, add_prefix="@")`): `(raw, @, False)`; a config may reference
  `@` before it exists — the raw sibling is found and used;
- an archive composite resolves to its corrected member in the flat archive directory
  (`_raw/<archive name>-<inner dirs>/@i_60.txt`) when present; a zero-size
  `diff_path(composite, flat)` marks the packed member as processed (read it as-is); otherwise the
  composite is the source and the first read materialises the flat copy.  Discovery treats every
  `<archive name>-*` entry as a materialised output, never as a new source.

The scan (`probe_text_file` → `read_csv_io`) cleans a loose raw during the same
pass when it is no larger than the 1 MB density sample already read:
`clean_csv` commits `@` once and the scan returns
`CsvScanStats(path=@, corrected=True)`, so burst detection and Run then read
the corrected source instead of repeating the work.  An existing `@` is read
as-is and never cleaned again.

`csv_read_gen` then:

- `Mode.FULL` (Run): `csv_io.clean.clean_chunks(source, fmt=…, dest=dest, mode=FULL, time_of=…,
  split_time=…, **read_args)`.
  The same parse produces the loaded chunks and the committed `@`; the raw is
  removed.  The read is streamed: the frame is never held whole, `drop_at` sees only an edge
  buffer and the part boundaries are decided at EOF from the time column (`time_of` +
  `split_time` = `tcm_instrument.frame_time_ns` + `time_corr.split_sections`).  `Fmt(n_head=skiprows, keep_head=min(3, n_head) or None, ncols=…,
  allowed=numeric bytes, row=text_line_regex)` ⇒ a header/units line repeated in
  the data area is dropped by the byte rule and the `@` file keeps the standard
  3-row header.
- `Mode.GUARDED` (`b_correct_raw=False`, plot paging): one caller-shaped read; a
  clean slice writes nothing, damage triggers one full clean and the read is
  repeated on `@`.
- `@` inputs take the read-only fast path; only a detected defect repairs them (see above).
  Without a repair, dtype-rejected rows are dropped in memory with a warning.

Detection: `load_from_csv_gen` resolves each path, then calls
`config_text_params(text_type, source)` + `init_input_cols` per file.  Different
files in the same probe group may have different column counts (older 15-col vs
newer 16-col pressure probes); each file's layout is resolved independently.

### Header-vs-data column count guard

`format_parts_select_raw()` compares the header column count against the first
data row's column count.  When the header has more columns (e.g. a botched
correction stripped trailing columns from data), the header is truncated
to match the data.  This prevents `ValueError` in `init_input_cols` and
`ParserError` in pandas `read_csv`.

## Coefficient loading {#coefficient-loading}

For the coefficient source priority and user-facing description, see
[§Coefficient source priority](../reference/io_formats.md#coefficient-source-priority).

`incl_calc.coefs.get_coefs_from_cfg()` builds a three-tier fallback chain:
1. `input.coefs` in YAML (highest priority)
2. `coefs.path` (HDF5 `calibration.h5` or YAML directory)
3. Sibling `cfg/coef/yaml_export/` directory — **always** appended as final fallback
   (silently used in the noh5 distribution / `dist/tcm_proc` packaging where the `.h5` file was pruned)

The same chain is mirrored in `_xr/coefs.prep_cfg_for_probe()`.
HDF5 paths are gated on `H5_AVAILABLE` (`tcm._constants`) — when h5py is not
installed the h5 candidate is silently skipped (no message).  When h5py IS
installed but the file is missing, a WARNING is emitted (genuinely unexpected).
YAML loads log INFO only when loaded coefs contain **new** keys not already in
the user overrides; otherwise the load is logged at DEBUG.

`incl_calc/coefs.get_coefs()`:
- Merges from all sources; override keys from config win
- Converts lists to `np.float64`
- Computes `date` as max of all component dates
- Dispatches on file suffix: directory → YAML, `.yaml`/`.yml` → direct,
  `.nc` → `load_coefs_from_nc()` (lazy import), else → `h5py`
- **`P_t` supersedes `P`/`PBattery`/`PTemp`**: for pressure probes (`*p*`) the 2-D
  polynomial `P_t` replaces the scalar triples. When `P_t` is defined (loaded
  or overridden), the missing `P`/`PBattery`/`PTemp` defaults are silently ignored —
  no warning about "not redefined from current run config".

### Coefficient NC storage

Coefs are stored in `/{tbl}/coef/` groups within `*.raw.nc` files:

```
/{tbl}/coef/G/A   (3×3 float64)        — accelerometer gain
/{tbl}/coef/G/C   (3 float64)           — accelerometer offset
/{tbl}/coef/H/A   (3×3 float64)        — magnetometer gain
/{tbl}/coef/H/C   (3 float64)           — magnetometer offset
/{tbl}/coef/Vabs0 (6 float64)           — pressure calibration polynomial
/{tbl}/coef/H/azimuth_shift_deg (scalar)— azimuth correction
/{tbl}/coef/P_t   (3×3 float64)         — rotation matrix (optional)
/{tbl}/coef/i     (scalar int)          — probe serial number
/{tbl}/coef/date  (string attr)         — calibration date
```

Write: `save_coefs_to_nc(nc_path, tbl, coefs, pcid=)` in `_xr/coefs.py` —
converts raw coefs dict to flat `{h5_path: value}` via `_coefs_to_h5_dict()`,
then delegates the h5py write to `h5inclinometer_coef.h5copy_coef()`
(handles str/bool→dtype, shape mismatch→delete+recreate, NaN masking,
`timestamp` attrs, `True`→ISO-date in `dates`).
Read: `load_coefs_from_nc(nc_path, tbl)` — traverses
`/{tbl}/coef/` group hierarchy and reconstructs the coefs dict. Both are
idempotent (overwrite in-place).

Calibration writes coefs via `h5inclinometer_coef.h5copy_coef()`
which uses the same h5py approach. When the target NC file is already open
by xarray (e.g. loaded via `load_raw`), call `ds.close()` before writing —
see [h5py-only file I/O](#h5py-only-file-io).

### Coefs preparation (xr-native)

`_xr.coefs.prepare_coefs()`:
1. Accepts `coefs`, `ds_raw`, and keyword args mirroring `ConfigInCalib_InclProc`
   (`g0xyz`, `time_ranges_zeroing`, `time_ranges_azimuth`, `azimuth_add`,
   `coordinates`) plus `data_date` — passed from `processing.run_processing` as
   `**{k: v for k, v in calib.items() if v}`
2. Azimuth correction via `get_coef_azimuth_shift()` (if `azimuth_shift_deg` in coefs)
3. If `time_ranges_zeroing`: tilt zeroing → `coef_zeroing_rotation_from_data()` → `Rz`
4. If `time_ranges_azimuth`: tilt direction azimuth → `coef_azimuth_from_data()` → `azimuth_shift_deg`
   (uses `orientation.azimuth_shift()` on calibrated unit vectors, no kVabs dependency)
5. `get_coef_zeroing_matrix(**coefs)` — computes rotation from `g0xyz` (if set;
   the `input.calib.g0xyz` kwarg overrides any file-sourced value inside *coefs*)
   or returns existing `Rz` (if non-identity). `g0xyz` takes precedence.
6. Returns `(coefs_merged, coef_zeroing_matrix, dates, msg)`

`get_coef_zeroing_matrix(Rz, g0xyz, Ag, Cg)`:
- `g0xyz` set → `to_unit_vector(g0xyz.reshape(3,1), SensorCalibration(Cg, Ag))`
  then `rotate(zenith, [0,0,1])`. Returns `(R, "with new rotation to user defined zero point (g0xyz)")`.
- `g0xyz` unset, `Rz` non-identity → returns `(Rz, "")`.
- Both unset or `Rz` identity → returns `(None, "")`.

`g0xyz` from YAML arrives as flat `(3,)` array but
`to_unit_vector` expects `(3, N)`. The fix reshapes to `(3, 1)` before the call.
Without this, numpy broadcasting silently produces `(3, 3)` and the subsequent
`np.cross` in `rotate()` fails with "incompatible dimensions".

## File name parsing

For the user-facing naming rules and normalization examples, see
[§File name parsing](../reference/io_formats.md#file-name-parsing).

`format.parse_name(name)` in `tcm/format.py` extracts probe identity parts.
Three regex steps (first match wins):

1. **Regular stems**: `[^iw]*(i|w)(nkl|ncl|_?)(b|d|p|)_?0*(\d{1,4})(?P<comment>.*)`
   — The first `i`/`w` is the **probe type** (not a prefix). `nkl`/`ncl` and
   `_` after the type are consumed but ignored (instrument-name suffix).
   Leading zeros before the number are consumed by `0*`. `comment` captures
   everything after the number.
2. **Glob patterns**: broader model capture with `chars3` for glob reconstruction.
3. **Fallback**: `voln_v*` → wave gauge.

`meta_finder.instruments.tcm.mod_name()` normalizes raw filenames to
**`@{pcid}-{comment}.{ext}`** format:
- Leading zeros in probe number stripped (`i_056` → `i_56`)
- Trailing suffix preserved as `-` delimited comment
  (`INKL_P05_0_v_trube` → `@i_p5-0_v_trube.TXT`)
- No comment → plain pcid (`i_01` → `@i_1.TXT`, `incl_b03` → `@i_b3.TXT`)

`format.stem_to_pcid_stem(stem)` strips `@` prefix and `-comment` suffix,
returning just the pcid stem (e.g. `@i_p5-0_v_trube` → `i_p5`).
Used by `get_existed_cfgs`, `processing.run`, and validation logic to
derive pcid from corrected filenames.

`probe_from_name()` wraps `parse_name()` → `(model_str, number_int)`.
The `comment` group is ignored — only structural identity fields matter.
Leading zeros in probe number are consumed by the regex (`_?0*` in `chars2`)
and `pcid_from_parts` re-pads to ≥2 digits, so `INKL_090` and `I_90` both
normalize to pcid `i90`.

**Normalization is significant for config suppression**: `save_config_to_yaml`
checks if any valid YAML of the same normalized `(pcid, comment)` identity
exists before writing, regardless of its source path. This prevents duplicate
configs when the same probe has differently-formatted filenames (`i_090` vs
`i90`) or several representations of the same data (text + H5/NC).

## Testing

Suite layout, marker contract, and the workflow→test map live in
[Testing the tcm Suites](testing.md).
