# Console Messages

Guide to exit codes, log levels, and the messages the pipeline produces during
processing. For the exhaustive CLI spec, see [CLI Reference](../reference/cli.md).

## Exit codes

| Code | Meaning |
|------|---------|
| `0` | Success — all requested probes processed |
| `Ex_nothing_done` | No probes were processed (no matching configs, all stale, or phase-stopped before data) |
| `1` | Unhandled exception |

## Pipeline summary messages

The pipeline logs a summary line at INFO on completion:

| Message | Meaning |
|---------|---------|
| `[# Done] N probes: i90, i67 OK` | All requested probes processed successfully |
| `[# Done] N probes: i90 OK \| 1 skipped (i64)` | Some probes skipped (not in `+ids` or no source data) |
| `[# Done] N probes: i90 OK \| 1 failed (i67)` | Some probes failed — check errors above; each failure is logged at ERROR with a full traceback, so there is always a matching ERROR above |

`[# Done]` is the run-level terminal boundary.  If it is absent, the run did
  not finish: the GUI marks the last restored stage `interrupted`, and
  `journal.Reader` logs `last stage unfinished`; a probe that stops mid-run is
  logged at ERROR with a full traceback, so a missing `[# Done]` always has a
  matching ERROR above.  Stage/substage completion uses
the optional `[# … done]` boundary; `done/total` waits for the denominator, and
an open row at `[# Done]` is shown red as `unclosed`.  The stage transitions
summarized here follow the sequence in
[Processing Guide §Pipeline flow](processing.md#pipeline-flow-per-config-run_processing).

## Log levels

| Level | What it shows |
|-------|---------------|
| `DEBUG` | Per-stem checks, snap RMS, segment counts, coef load details |
| `INFO` | Pipeline progress — config discovery, coef loading, stage transitions, summary |
| `WARNING` | Time correction anomalies, stale configs, file-not-found, zeroing interval has no data |
| `ERROR` | Any probe that stops during processing — logged with a full traceback; no exception type gets a quieter message |

Log file location: `cfg_proc/log/{timestamp}/processing.log` (inside the data
directory). When `control.execution.return_` is non-default (e.g. `<cfg_from_args>`),
the file is named `processing-{sanitized}.log`.

Full log includes DEBUG-level detail. `hydra.verbose` controls Hydra's own
output level; it does not change the pipeline logger level.

## IO retry messages

A transient disk/IO error is retried instead of skipping the probe:

| Message pattern | Meaning |
|----------------|---------|
| `{label} failed; retrying until success` | First failure — the full traceback follows |
| `{label} retry N after: {error}` | Later failure — one line per retry |
| `{label} recovered after N retry/retries` | The operation succeeded after retrying |

Retries pause the worker and back off for 5, 10, 20, then 40 minutes (the last
delay repeats). In the GUI, press **Resume** to retry immediately; a recent
Resume skips the first re-pause. Missing source files and deterministic
config errors are not retried — they keep the usual skip/fail behavior.

## Coefficient messages

One per probe at INFO level:

| Message pattern | Meaning |
|----------------|---------|
| `Coefs for i_p05: paths=[...], date=2023-08-13` | Coefficients loaded; `paths` shows the source chain |
| `Coefs prepared: with new rotation to direction averaged on configured time_ranges_zeroing interval` | Zeroing rotation computed from data interval |
| `Coefs prepared: with new rotation to user defined zero point (g0xyz)` | Zeroing rotation from `g0xyz` reference vector |
| `Coefs unchanged for i_p05 — skipping write` | No coef changes detected; nothing written to disk |
| `Overwrote coefs Rz in 260624.raw.nc` | Changed coefs written back to NC source file |
| `Updated coefs Rz in @i_p05.yaml` | Tilt zeroing rotation written to run YAML |
| `Coefs saved to ...//incl_p05: 12 datasets` | Full coefs written to raw NC file |
| `Zeroing data -> no-op: time_ranges_zeroing ... not in current data range` | **Warning**: zeroing interval has no data — check your time ranges |
| `Zeroing azimuth in interval ... (N points): azimuth shift=X°` | Azimuth computed from data interval |

## Config discovery messages

At INFO level:

| Message pattern | Meaning |
|----------------|---------|
| `Worker scan input={path}` | Scan entry — the original path before any anchor resolution |
| `Scan list: N anchors for {path} (first={path})` | Parent directory resolved to N `_raw` anchors; first anchor selected for tab-fill |
| `Processing trigger={path} dir_raw={path}` | Single-anchor run entry (run handles one `_raw` only) |
| `Config generation: regenerating N stale configs` | Source files changed; configs regenerated |
| `Discovered N probe(s) from {paths} (eager={bool})` | Source files found during discovery; `paths` are the input selections, `eager` marks that file edges were read while generating (vs deferred stubs filled on row-select) |
| `{pcid}: info_devices [{start}, {end}]` | Time range from metadata for this probe |
| `  written to {stem}.yaml` | Time range written from metadata to config |
| `  already configured but broader than metadata: {stem}.yaml [...]` | **Warning**: config has wider range than metadata |
| `Ignoring N config(s) (ignored stem: missing @ or whole-stem parentheses): ...` | **Warning**: YAML stem lacks the mandatory `@` or is fully wrapped in parentheses (non-canonical name / GUI trigger artifact); kept on disk, not processed. Such files are normally excluded from discovery already — a lone copy triggers config regeneration instead of an empty run. Whitespace is not a discovery criterion; to ignore a YAML reliably use an explicit-only marker (`-calib`, `-backup…`, `-original…`) or wrap the whole stem in parentheses |
| `Skipping N config(s) — YAML stem ≠ raw.path (manual copy?): ...` | **Warning**: config stem identity ≠ its `raw.path` (renamed/manual copy); kept on disk, not processed |
| `Orphan configs (raw.path points to not existing file): ... — ignored!` | **Warning**: stale config — source file missing; kept on disk, not processed (configs are never auto-deleted) |
| `Config {stem}: {path} does not exist yet — will be generated from {raw} on first full read` | **Info**: the config's dated corrected `@` file is absent but its raw sibling exists — the first full (cleaning) read creates it (guarded previews do not); the config is not stale |
| `Config {stem}: {path} does not exist — dated file with this suffix will be generated from {raw} on first full read` | **Info**: same, but the config names the undated `@` — the dated canonical name is what the first full read creates |
| `Config {stem}: {path} matches no existing raw data — stale config (kept, excluded)` | **Warning**: the config's `raw.path` matches no existing raw data and no raw-NC log entry — stale config, excluded from this scan (kept on disk) |
| `Skipped processing for {pcid}: no calibration coefficients (schema defaults only) — raw data saved, computed outputs (.proc*.nc/.tsv) not written` | **Warning**: no calibration coefficients were loaded (schema defaults only) — this probe stops after the raw archive is saved; no computed outputs are written for it |
| `Archive composite input {path} → probe {identity}` | **Info**: an archive member path is treated as one probe identity, read directly without unpacking the archive |
| `N source(s) share identity ... and are skipped (...)` | **Warning**: several discovered files map to one probe; the best source (NC > H5 > text, then shortest path) is configured. Add a comment to a data filename to keep another source |
| `Calibration config <old> retired as <new>; coefs written to <normal>` | **Info**: one-shot `coefficients.corrections` was applied, coefficients were written to the normal config, and the trigger config became explicit-only `-calib` |
| `Calibration retirement failed for ... — keeping coefficients.corrections for retry` | **Warning**: normal-YAML write failed; data processing continues and the calibration config/triggers stay for the next run |
| `Backup created: <stem> - backup<yymmdd_HHMM>.yaml` / `<stem> - original<yymmdd_HHMM>.yaml` | **Info**: distinct pre-write state backed up — `original` for a newly generated config, `backup` for a pre-existing one. A no-op write logs `No change in <file> — write skipped` at DEBUG instead |

## Stage tree history messages

At INFO when the GUI restores the stage tree after a scan:

| Message pattern | Meaning |
|----------------|---------|
| `Stage tree {pcid}: restored from {run} (ended={bool})` | Journal history loaded for this probe |
| `Stage tree {pcid}: no stage history in {run} (probes: ...)` | Latest run has no records for this probe |
| `Stage tree {pcid}: no cfg_proc/log journal` | No run log exists yet — the tree shows the current plan only |
| `Stage tree {pcid}: journal unavailable — {reason}` | Journal could not be opened; the reason is reported |

Plan, write-subplan, processing-subplan, and totals detail is logged at DEBUG only.

## Write completion messages

At INFO when a probe's write stage closes. Idempotent re-run skips are normal
behavior, so they are summarized here instead of emitted as per-bin warnings.

| Message pattern | Meaning |
|----------------|---------|
| `Persisted {pcid} ({n} NC, {m} TSV bins); saved: {paths}` | Writes completed; only paths actually written are listed |
| `…; skipped: {reasons}` | Existing outputs were left untouched — covered NC group, preserved TSV, or disabled NC policy |
| `…; raw: {reason}` | Phase 4 raw-NC write skipped (already logged or NC disabled) |
| `No new output for {pcid} ({n} NC, {m} TSV bins); skipped: …` | All requested outputs already existed; nothing was written |
| `{source} → {raw.nc}: *nc {n} vars, {m} rows; text read and raw save skipped (raw NC covers time_ranges)` | Raw fast-path used the raw NC instead of parsing the text source |

## Time correction messages

At WARNING level only when anomalies exceed thresholds:

| Message pattern | Meaning |
|----------------|---------|
| `Burst for {pcid}: burst_dt={} bursts_t={}` | Burst gaps detected (`>max(10, 2·avg)`); stored to `info_devices.yaml`, not run-config fields |
| `Time extraction failed for {pcid} (both TCM and meta_finder)` | **Warning**: neither TCM edge rows nor meta_finder time info yielded a range |
| `time correction: N/M monotone; X% removed; correction [min, max]s` | Clean correction — no action needed |
| `time correction: N/M monotone (in-range=K); X% removed (spikes=S, backward=B); ...; A pts > alarm Thr` | **Warning**: significant time anomalies — check diagnostics |
| `diagnostics {path} saved (N events): HOLE=..., ALARM=...` | Diagnostics NPZ saved for detailed analysis |


## Common issues

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| `Zeroing data -> no-op` | `time_ranges_zeroing` doesn't overlap with data | Check time ranges match your data interval |
| `ValueError` with param diff on re-run | Processing parameters changed since last run | Use `write.nc.overwrite_db=splice` to reprocess |
| `Ex_nothing_done` exit | No matching configs or all stale | Check `raw.path` pattern, verify source files exist |
| Config has wider range than metadata | YAML `time_ranges` wider than file metadata | Narrow `time_ranges` to actual deployment period |
| `FileNotFoundError` during processing | Source file deleted, stale config remains; or a stale config points at an archive member that no longer exists | Remove stale YAML from `cfg_proc/run/`, or re-point `raw.path` at a valid source |
| `NC/HDF5 input is not supported here …` / `processed output …` / `no probe identity …` / `archive is readable but holds no probe data …` / `unknown type …` | **Scan/CLI diagnosis** (`tcm.input_diagnosis`): the input cannot yield probe data for a provable reason | Read the reason: unsupported build or `use_h5=off`, processed NC instead of a raw source, filename without probe identity, archive without matching members, or an unreadable type. Full condition table: [Input diagnosis](../reference/io_formats.md#input-diagnosis) |
| `Malformed 7-Zip archive` / `Skipping 7z archive … (py7zr not available)` | libarchive cannot parse that archive, or py7zr is not installed; the archive is skipped | Install py7zr, or repack the archive with an uncompressed header |
| `Inverted time edges [...] — repaired to parsed-rows span [...] (min at line N, max at line M)` | **Warning**: file is non-monotonic (`start > end` from first/last rows) — the extractor scanned all parseable timestamps and YAML stores a robust min/max (median ± k·MAD envelope, `csv_io.time_corr.robust_span`; scan-time span, not the corrected Run load); interior line numbers pinpoint the wrap | Verify the source file; processing continues on the scanned span |
| `Edge span [...] contradicts parsed rows [...] ⇒ using repaired [...]` | **Warning**: an edge row is far outside the span of parsed data rows (e.g. a misread year like 1905 against 2022 data) — the YAML stores the repaired span instead, kept one month of slack outside the robust span so no real row is clipped. A later end is kept: the parsed sample may be truncated | Verify the source file's first/last rows; the repaired range is the robust one |
| `raw.time_ranges [...] excluded all data of ... ⇒ corrected to [...] (no backup)` | **Warning**: a load found the whole input outside `raw.time_ranges` and the config was still scan-generated (no `- backup`/`- original` sibling) — the YAML is rewritten from the data span and the load retried once. The old value is in this message | None for generated configs; edit `time_ranges` manually if you really meant to exclude everything |
| `... but ... exists (edited config) ⇒ not corrected` | **Warning**: same refusal, but a `- backup`/`- original` YAML sibling shows the config was edited by hand or GUI ⇒ it is never rewritten automatically | Fix `time_ranges` in the YAML yourself |
| `I_001.TXT: split into N parts (...)` | **Warning** (INFO when the file was clean): a large later block of rows has its clock moved back ⇒ the corrected output is committed as several parts, each with its own undo patch | Usually none; restoring the parts in order reproduces the original |
| `Extracted end ... is in the future ⇒ capped to now ...` | **Warning**: the end edge is after the current time, so it is capped to now before it is written to `raw.time_ranges` | No action for real data; a wrong system clock or a misread year is worth checking |
| `Extracted time range [...] ... is entirely in the future (now ...) - ignored` | **Error**: both edges are after now (misread year) — no `time_ranges` are written and the probe keeps a full load | Check the source timestamps / system clock |
| `leaving N out-of-range timestamp(s) empty (dropped by raw.time_ranges)` | **Warning**: values outside `datetime64[ns]` (year < 1677 or > 2262) stay `NaT` instead of being forward-filled, so the range/NaN handling drops those rows | Normally none: the rows are junk |
| `replacing N unparseable timestamp(s) with previous` | **Warning**: a row's date could not be parsed; it takes the previous good timestamp | Check the source rows |
| `Inverted extracted time_ranges [...] — keeping pair ...` | **Error**: inverted pair with no readable file (metadata sync, unreadable file) — kept so `main_init` strips it at Run into a full load | Fix the run YAML `time_ranges` or the source; full file is loaded instead |
| `Inverted time_ranges {start → end; …} ignored for {path} — full-file load to determine min/max` | **Warning**: inverted pair reached load (e.g. hand-edited YAML) — filter dropped, all pairs listed as `start → end` | Fix the run YAML `time_ranges`; full file is loaded instead and its range logged |
| `No data loaded for {pcid} — processing aborted` | **Error**: all rows filtered out (or file empty) — the probe is marked **failed**, never `ok` | Inspect `time_ranges` vs file range, `min`/`max` DROP bounds, and diagnostics |
| `No time selected: all N points outside raw.time_ranges[...] while file times start YYYY-MM-DD HH:MM:SS (UTC)` | **Error**: the window excludes **every row of the whole input** (e.g. a wrongly extracted/degenerate range) — data work is **refused**, `Fix time_ranges in cfg_proc/run YAML or metadata`. A single chunk fully outside the window is only skipped (see `Skipping empty chunk` below) | Fix `time_ranges` in the run YAML (or metadata step) so it overlaps the file times |
| `Skipping empty chunk (all outside time range): No time selected: ...` | **Info**: with `raw.blocksize` chunking, this chunk contains no in-range rows — it is skipped and later chunks continue; the `No time selected` error above appears only when **no** chunk yields data | Usually no action; if all chunks are skipped, fix `time_ranges` |


## meta_finder log origins (tcm-visible)

| Message | Origin | Level |
|---|---|---|
| `Have read lines (max: …) from …` | `data_proc_funcs.read_file_lines_universal` | INFO (burst path) |
| `Skipped N/M bad lines, …` | `data_proc_funcs._extract_burst_info_from_lines` | INFO |
| `Edge span [...] contradicts parsed rows [...] ⇒ using repaired [...]` | `data_proc_funcs._repair_edges_with_span` | WARNING |
| `replacing N unparseable timestamp(s) with previous` / `leaving N out-of-range timestamp(s) empty …` | `meta_finder.instruments.tcm._ns_index` | WARNING |
| `…: failed decoding/parsing extremes (skip=… mult=…): …` | `csv_io.read.extract_csv_io` | WARNING (full traceback at DEBUG) |
| `Time extraction is not successful from …` | `data_proc_funcs.extract_time_info_from_text_file` | WARNING — no time range extracted; loose TCM files try the shared CSV reader first, then the line parser; tcm logs `Time extraction failed for … (unified reader)` per file |
| `Found N _raw anchors …` / `Anchor … has no files …` | `tcm/anchors.py`, `meta_finder.discovery` | INFO |
| `libarchive listing failed for {archive}: ...` / `Skipping 7z archive {archive} (py7zr not available): ...` | `meta_finder.utils_sys.gen_from_archive` | DEBUG/INFO — archive discovery fell back or skipped an archive; the archive is not processed in that case |


## See also

- [CLI Reference](../reference/cli.md) — exhaustive argument spec, exit codes
- [CLI Guide](cli.md) — task-oriented CLI usage
- [Processing Guide](processing.md) — pipeline stages, re-run behavior details
