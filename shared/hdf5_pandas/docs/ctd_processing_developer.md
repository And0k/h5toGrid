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
     - If `extractRuns` returns no good extrema (empty on either side) and `b_keep_minmax_of_bad_files` is True: create a single min->max run for the segment and flag it in `i_keep_bad_runs` so it survives the `bok` filter. The empty-result check is performed *before* length-equalisation, which otherwise synthesises entries that mask the condition.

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

Shifts each run's bottom index (`imax`) to exclude bad data near the seabed. Uses `bad_bot_by_diff` to detect where density stops increasing with depth (indicating bottom contact or mixing). Returns adjusted `imax` array.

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