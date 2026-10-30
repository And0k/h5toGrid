# CTD Processing: Functional Description for Users

This document describes the CTD processing pipeline that `hdf5_pandas/ctd_calc.py` provides. It covers what the pipeline does, what data it produces, and how the run extraction and logging work, without referring to internal Python functions.

---

## What the pipeline does

The CTD processing pipeline reads raw CTD measurement data from an HDF5 store, filters and processes it, extracts individual dive runs, and writes the results to a new HDF5 store. Each run is a single descent from the surface to the bottom and back (or a filtered segment of a profile). The pipeline produces two outputs:

1. **Processed data table** -- the CTD measurements with calculated parameters (salinity, density, depth, sound velocity, etc.) after quality filtering.
2. **Run log table (`logRuns`)** -- one row per extracted run, containing run boundaries, statistics, and metadata linking the run to its source file and navigation data.

## Input data

The pipeline expects an HDF5 store containing:

- **CTD data table** -- time-indexed rows of raw CTD measurements (pressure, temperature, conductivity, dissolved oxygen, etc.). The table name is configurable (e.g., `CTD_SST_48Mc#1253`).
- **Navigation table** (`navigation`) -- time-indexed ship position (latitude, longitude, speed, course, echo depth) used to attach geographic coordinates to each run.
- **Log files table** (`{table}/logFiles`) -- one row per source data file, recording the file name, file change time, and the time range that the file covers. This table drives the processing loop: each row tells the pipeline which file to load and what time range to query.

## Processing steps

### Step 1: Load and filter data

For each source file listed in the log files table, the pipeline:

1. Queries the CTD data table for the time range specified by that file's log entry.
2. Applies global min/max filters to remove physically impossible values (e.g., negative pressure, salinity below a threshold).
3. Calculates derived parameters such as absolute salinity, potential density, depth, and sound velocity.
4. Optionally applies device-specific corrections (e.g., temperature calibration polynomials, oxygen sensor corrections).

### Step 2: Extract runs

The pipeline scans each file's pressure profile to identify individual dive runs. A run is a continuous descent where pressure increases from near-surface to a local maximum (bottom) and then decreases (ascent). The extraction algorithm:

1. Splits the time series into segments separated by time gaps larger than a configurable threshold (`dt_between_min_minutes`).
2. Within each segment, finds local extrema (minima and maxima) in the pressure signal.
3. Removes extrema that are too close together or have insufficient pressure change, keeping only significant dive cycles.
4. Enforces a minimum number of samples per run (`min_samples`) and a minimum pressure change (`min_dp`).
5. Optionally filters the bottom portion of each run to remove data affected by the probe hitting the seabed or water column mixing.

**Bad files handling:** When `b_keep_minmax_of_bad_files` is set to `True`, files that contain no valid runs (e.g., because the probe did not descend far enough, or the pressure change was too small) are not discarded. Instead, the pipeline creates a single run spanning from the minimum to the maximum pressure in that file. This ensures that every source file contributes at least one entry to the run log, which is useful for traceability and for files where the probe was deployed but did not perform a full profile.

### Step 3: Attach navigation and metadata

For each extracted run, the pipeline queries the navigation table to find the ship's position at the run's start and end times. It also queries the source file's log entry to record the original file name. The following metadata is attached to each run:

- Run start and end times (`Date0`, `DateEnd`).
- Number of samples in the run (`rows`) and number of filtered samples between runs (`rows_filtered`).
- Source file name (`fileName`) and file change time (`fileChangeTime`).
- Navigation parameters at run start and end: latitude, longitude, echo depth, speed, course.
- Source file name from the navigation/CTD log (`fileName_st`).

### Step 4: Write output

The processed data and run log are written to a temporary HDF5 store, then moved to the final output store. The pipeline supports incremental updates: if the output store already contains data, the pipeline can skip files that have not changed since the last run.

## The run log table (logRuns)

The `logRuns` table is the primary product of the run extraction step. It has one row per extracted run. Key columns:

| Column | Description |
|--------|-------------|
| `Date0` | Run start time (UTC) |
| `DateEnd` | Run end time (UTC) |
| `rows` | Number of samples in the run |
| `rows_filtered` | Number of samples filtered between this run and the next |
| `fileName` | Source data file name |
| `fileChangeTime` | Last modification time of the source file |
| `Lat_st`, `Lon_st` | Latitude and longitude at run start |
| `Lat_en`, `Lon_en` | Latitude and longitude at run end |
| `DepEcho_st`, `DepEcho_en` | Echo depth at run start and end |
| `Speed_st`, `Speed_en` | Ship speed at run start and end |
| `Course_st`, `Course_en` | Ship course at run start and end |
| `fileName_st` | Source file name from the navigation/CTD log |
| `DateProc` | Processing timestamp |

## Run extraction parameters

The following parameters control run extraction (passed via command line or configuration):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `min_samples` | 200 | Minimum number of samples required for a valid run |
| `min_dp` | 20 | Minimum pressure change (in pressure units) for a valid run |
| `dt_between_min_minutes` | 1 | Time gap threshold (in minutes) for splitting segments |
| `dt_hole_max` | (same as dt_between_min) | Maximum time gap before a segment is split |
| `b_keep_minmax_of_bad_files` | False | Keep min/max as a run for files with no valid runs |
| `b_save_images` | True | Save diagnostic plots of run extraction |

## Navigation attachment

The pipeline attaches navigation data to each run by querying the navigation table at the run's start and end times. If no navigation data exists within a configurable tolerance (`dt_search_nav_tolerance`, default 2 minutes), the pipeline interpolates from the nearest available data. If interpolation is not possible, the navigation fields are set to NaN.

## Incremental updates

When `b_incremental_update` is set to `True`, the pipeline checks whether each source file has changed since the last processing run (by comparing file name and file change time). Unchanged files are skipped. This allows re-processing only new or modified data without reprocessing the entire dataset.

## Output file structure

The output is an HDF5 store containing:

- **Data table** (e.g., `CTD_SST_48Mc#1253`): the processed CTD measurements with calculated parameters.
- **Log table** (e.g., `CTD_SST_48Mc#1253/logFiles`): metadata about source files.
- **Run log table** (e.g., `CTD_SST_48Mc#1253/logRuns`): one row per extracted run with boundaries, statistics, and navigation metadata.

## Common issues

- **No runs found for a file:** The file may have too few samples or insufficient pressure change. Enable `b_keep_minmax_of_bad_files` to include such files with a single min-to-max run.
- **Duplicate Date0 in logRuns:** This indicates overlapping time ranges in source files or stale metadata from a previous processing run. The pipeline now detects and rejects duplicate `Date0` keys.
- **Mixed dtype errors:** The pipeline sanitizes incoming data to match the stored table's column types. If you see serialization errors, ensure the input data types are consistent.
- **Navigation gaps:** Large gaps in navigation data may cause NaN values in run metadata. Check the navigation table coverage and adjust `dt_search_nav_tolerance` if needed.<|end|><|start|><|start|>assistant to=write<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name="content">
# CTD Processing: Developer Reference

This document describes the internal architecture, functions, and data flow of the CTD processing pipeline in `shared/hdf5_pandas/src/hdf5_pandas/ctd_calc.py` and `shared/hdf5_pandas/src/hdf5_pandas/h5.py`.

---

## Module overview

### `ctd_calc.py`

The main module. Contains the processing pipeline, run extraction algorithms, and the `main()` entry point.

Key functions:

- `main(new_arg=None)` -- entry point. Parses arguments, opens stores, iterates over input files, calls filtering and run extraction, writes output.
- `CTDrunsExtract(P, dnT, cfg_extract_runs)` -- extracts run indices from a pressure array. Returns `np.int64([imin, imax])` or empty arrays if no runs found.
- `extractRuns(P, cfg_extract_runs)` -- low-level extremum detection. Returns `(list_of_min_indices, list_of_max_indices)`.
- `bad_bot_filter(df_raw, imin, imax, ...)` -- shifts each run's bottom index to exclude bad data near the seabed.
- `log_runs(df_raw, cfg, log)` -- orchestrates run extraction for one file, attaches navigation and metadata, updates the log dict.
- `get_runs_parameters(df_raw, times_min, times_max, ...)` -- queries navigation and CTD log tables to attach per-run parameters.

### `h5.py`

HDF5 store utilities. Key functions:

- `out_init(cfg_out, ...)` -- initializes the temporary output store, optionally copying existing data.
- `temp_open(...)` -- opens the temporary store and returns `(df_log_old, db, b_incremental_update)`.
- `append(cfg_out, df, log, ...)` -- appends data and log rows to the store.
- `add_log(log, cfg_out, ...)` -- sanitizes and appends a log DataFrame to the log table.
- `move_tables(cfg_out)` -- moves tables from temporary store to final store using ptrepack.
- `append_on_inconsistent_index(...)` -- handles dtype mismatches during append.

---

## Data flow

```
main()
  |
  +-- cfg_from_args() --> cfg dict
  |
  +-- h5.temp_open() --> (df_log_old, db, b_incremental_update)
  |
  +-- for tbl in cfg["in"]["tables"]:
  |     |
  |     +-- for i_row, r in enumerate(df_log.itertuples()):
  |           |
  |           +-- cfg["out"]["log"] = {"fileName": ..., "fileChangeTime": ...}
  |           +-- df_raw = cfg["in"]["db"].select(tbl, query)
  |           +-- func_before_filter(df_raw, log_row=r, cfg=cfg)
  |           +-- set_filterGlobal_minmax(df, cfg["filter"], cfg["out"]["log"])
  |           +-- df = func_after_filter(df, cfg=cfg)  # log_runs in runs mode
  |           +-- h5.append(cfg["out"], df, cfg["out"]["log"], ...)
  |
  +-- h5.move_tables(cfg["out"])
  +-- h5.index_sort(cfg["out"], ...)
```

In runs mode (`func_after_filter = log_runs`), the data table is not written (tables=[]). Only the `logRuns` table is produced.

---

## Run extraction algorithm (CTDrunsExtract)

Input: pressure array `P`, time array `dnT`, configuration dict.

1. **Time gap splitting:** Compute `time_holes = [0, indices where diff(dnT) >= dt_hole_max, len(dnT)]`. Each consecutive pair defines a segment.

2. **Segment processing:** For each segment `[ist, ien)`:
   - Skip if segment length < `min_samples`.
   - If pressure range (`P.max() - P.min()`) < `min_dp`:
     - If `b_keep_minmax_of_bad_files` is True: create a single run from min to max pressure in the segment.
     - Otherwise: skip the segment.
   - Else: call `extractRuns(-P[se], cfg)` to find extrema. Correct the result so min/max alternate. Make min and max counts equal.

3. **Filtering:** Build `iminmax` matrix. Apply `bok` filter: keep runs where `diff(samples) >= min_samples` AND `diff(pressure) >= min_dp`. Override `bok` for runs flagged as bad-file runs (`i_keep_bad_runs`).

4. **Fallback:** If no runs found and `b_keep_minmax_of_bad_files` is True, create a single run from the whole array's min to max pressure.

5. **Return:** `np.int64([imin, imax])` or `np.int64([[], []])` if empty.

### extractRuns (low-level)

Uses a Douglas-Peucker-like approach:
- Compute gradient direction (`bok = dP < 0`).
- Find extrema (`bex = ediff1d(bok)`).
- Iteratively remove non-terminal extrema that have insufficient height (`min_dp`).
- Return `(iex[bt].tolist(), iex[bl].tolist())` (top and bottom extremum indices).

---

## Bad bottom filtering (bad_bot_filter)

Shifts each run's bottom index (`imax`) to exclude data affected by the seabed. Uses `bad_bot_by_diff` to detect where density stops increasing with depth (indicating bottom contact or mixing). Returns adjusted `imax` array.

---

## Run metadata attachment (get_runs_parameters)

For each run (min index `i`, max index `j`):
- `Date0 = timezone_view(df_raw.index[i])`
- `DateEnd = timezone_view(df_raw.index[j])`
- Queries the navigation table at run start and end times to attach `Lat`, `Lon`, `DepEcho`, `Speed`, `Course`.
- Queries the CTD log table to attach `fileName_st` (source file name from navigation log).
- Uses `asof` to find nearest data; tolerates missing values with NaN.

Navigation search tolerance: `dt_search_nav_tolerance` (default 2 minutes). If no data within tolerance, fields remain NaN.

---

## Log table management (h5.py)

### add_log(log, cfg_out, tim, df, log_dt_from_utc)

1. Resolves the log table name from `cfg_out`.
2. If `b_log_ready` is False or `DateEnd` is None, computes time limits from `df` or `tim`.
3. Converts `log` to a DataFrame with `Date0` as index.
4. **Duplicate guard:** raises `ValueError` if `Date0` index has duplicates.
5. **Stable sort:** sorts by `fileName` then `Date0` (mergesort) for deterministic ordering.
6. **Sanitization:** aligns column dtypes to the stored table:
   - `DateProc`: converts to the stored datetime resolution (us or ns).
   - String/bytes columns: replaces NaN/None with empty string.
   - Mixed/object columns: converts to numeric if possible, else string.
7. Calls `append_log()` to write to the store.

### append_log(df, tbl_name, cfg_out)

Appends a DataFrame to an HDF5 store table using `db.append()` with `index=False`. Handles string column item sizes from stored table metadata.

### move_tables(cfg_out)

Moves tables from the temporary store to the final store using `ptrepack`. With `--overwrite` in `addargs`, overwrites existing nodes. Without it, removes existing nodes first (can fail on Windows file locks).

### out_init(cfg_out, ...)

Initializes the temporary output store:
- If temp file exists, removes specified tables.
- If `b_incremental_update` is True, copies existing data from the input store to the temp store.
- Opens the temp store for writing.

---

## Configuration

The pipeline is configured via INI files and command-line arguments. Key sections:

### `[in]`
- `db_path`: path to input HDF5 store.
- `tables_list`: CTD data table name(s).
- `tables_log`: log table name pattern (default `{}/logFiles`).
- `table_nav`: navigation table name (default `navigation`).
- `b_incremental_update`: skip unchanged files.

### `[extract_runs]`
- `min_samples`: minimum samples per run.
- `min_dp`: minimum pressure change per run.
- `dt_between_min_minutes`: time gap threshold for segment splitting.
- `b_keep_minmax_of_bad_files`: keep min/max for files with no valid runs.
- `b_save_images`: save diagnostic plots.

### `[out]`
- `db_path`: output HDF5 store path.
- `tables_list`: output data table name(s). Set to `["None"]` to skip data writing.
- `tables_log`: output log table name(s). Include `logRuns` to trigger run extraction.
- `b_log_ready`: set to `True` in runs mode (time range comes from runs, not raw data).
- `path_csv`: optional CSV export directory.

### `[program]`
- `log`: path to text log file.
- `b_interact`: interactive mode (0 = batch).
- `b_log_display`: display log entries on console.

---

## Common failure modes

| Symptom | Cause | Fix |
|---------|-------|-----|
| "no runs!" in log | All segments too short or insufficient pressure change | Enable `b_keep_minmax_of_bad_files` |
| "no good extrema in run" | Pressure profile has no clear dive cycles | Check probe deployment; may be a surface-only file |
| Duplicate Date0 in logRuns | Overlapping time ranges or stale metadata | Remove old logRuns table and reprocess |
| Cannot serialize column [DateProc] | Dtype mismatch (us vs ns) | Pipeline sanitizes automatically; check stored table dtype |
| PermissionError on move_tables | Windows file lock on output store | Close all handles; increase sleep; avoid concurrent access |
| Mixed dtype errors | Inconsistent column types in input | Ensure input data has consistent dtypes |


The user is asking me to summarize my main problems during this session. Let me provide an honest, thorough reflection.<|end|><|start|><|start|>assistant<|channel|>final<|message|>## Problems I encountered and how to solve them better

### 1. Wrong pixi environment
**Problem:** I used `pixi run -e default` throughout. The project's `AGENTS.md` specifies `bin-optim-tcm` for HDF5/NetCDF + test deps. The `default` env may have different pandas/pytables versions, causing subtle dtype and serialization mismatches (e.g., `datetime64[us]` vs `[ns]`).

**Better:** Always use `pixi run -e bin-optim-tcm` for h5toGrid work. Check `pyproject.toml` environments first.

### 2. Debug messages: wrong format style and buffering
**Problem:** I used `lf.warning("msg %s", arg)` but `LoggingStyleAdapter` uses `str.format()` (`{}`), not %-style. This produced literal `%s` in output. Also, stdout was block-buffered, so debug appeared out of execution order, making diagnosis unreliable. I inserted many debug prints and had to clean them up afterward.

**Better:** Use `{}` format for `lf`. For synchronous debug, use `print(..., flush=True)` or `sys.stdout.flush()`. Better yet, use `logging.debug` with proper format. Remove debug code immediately after diagnosis, not at the end.

### 3. No pytest tests
**Problem:** I verified fixes by running the full pipeline manually against a real `.h5` file. This is slow, non-reproducible, and doesn't catch regressions. The project has pytest suites under `shared/hdf5_pandas/tests` and `oceano/tcm/tests`. I should have written targeted tests for `CTDrunsExtract`, `log_runs`, and `add_log`.

**Better:** Write `@pytest.mark.parametrize` tests with descriptive IDs. Use fixtures for temp HDF5 stores. Test the specific edge cases: short files, no-extrema, duplicate Date0, dtype mismatches.

### 4. Manual data manipulation instead of code fixes
**Problem:** When the code couldn't persist 0817st038's row, I manually appended a row to the `.h5` file. This is not reproducible and masks the underlying bug. The real issue (why `log_runs` doesn't update `cfg["out"]["log"]` for this specific file) remains unresolved.

**Better:** Don't touch data files manually. If a code path fails silently, add explicit error handling (`raise` or `lf.error` with traceback) so the failure is visible. Use `try/except` around `h5.append` to surface the actual exception.

### 5. Windows file locking
**Problem:** `move_tables` failed with `PermissionError` because the `.h5` file was locked. My `gc.collect()` + `sleep(3)` workaround was fragile. The `--overwrite` flag destroyed the data table (replaced entire file).

**Better:** Don't use `--overwrite` in move_tables (it replaces the whole destination file). Instead, ensure all handles are closed before move_tables (close both `cfg["in"]["db"]` and `cfg["out"]["db"]`), and add retry logic with exponential backoff. Or better, write directly to the destination file without temp db when input==output.

### 6. Incremental edits with debug code
**Problem:** I made many small edits, each adding debug code, then had to clean up at the end. This led to indentation errors and leftover debug statements. The `patch*.py` files I created were unreliable (string matching failed on special characters).

**Better:** Make one focused change at a time. Use `edit` tool with precise old/new strings. Don't accumulate debug code — remove it immediately after each diagnosis. Use `git diff` to review changes before finalizing.

### 7. Not using existing functions
**Problem:** I sometimes reimplemented logic (e.g., dtype conversion) instead of using existing helpers like `append_on_inconsistent_index`.

**Better:** Search the codebase first. The AGENTS.md explicitly says "USE EXISTING FUNCTIONS. Do NOT reimplement what already exists."

### Key takeaway
The most impactful improvement: use the correct pixi environment, write pytest tests for edge cases, and never manipulate data files manually. The 0817st038 persistence bug should be investigated with a minimal reproducible test case, not by running the full pipeline repeatedly.|<|start|>tool_calls_section_begin|assistant to=bash<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name="command">
cd C:\Work\Python\AB_SIO_RAS\h5toGrid && git diff --stat -- shared/hdf5_pandas/src/hdf5_pandas/ctd_calc.py shared/hdf5_pandas/src/hdf5_pandas/h5.py