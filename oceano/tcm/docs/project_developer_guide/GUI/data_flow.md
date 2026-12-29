# GUI Data Flow

Companion pages: [GUI Architecture](architecture.md) · [GUI Internals](_index.md).

## Scan

```
Browse / Enter raw.path
  → app._clear_log (flush queue + clear tk.Text log)
  → app._scan → worker._scan (thread)
    → call_in_raw_dir(processing.run,
        raw={"path": live-path-field},
        control={"execution": {"return_": "<cfg_from_args>"}})
       → processing.run:
           if raw.path.suffix == ".yaml":
               yaml_path = path.stem → skip discovery → filter by stem
           else: discovery → gen_metadata → process_loading_yaml
         → run_processing: main_init → return DictConfig (early exit)
         → collected [(stem, yaml_path, DictConfig)]
       → return (processed_pcids, failed_pcids, last_cfg, collected)
      → ScanResult.from_raw(result) → result_queue.put((WorkerEventKind.SCAN_OK, payload))
      Sidecars: Runtime.scan_metadata[path] = ProbeSnapshot (columns/edges/burst
      stage outcomes), with scan_columns/scan_chunks derived for older callers.
   → app._poll_results → _on_scan_ok
     → one tab per config (stem) with ConfigSheet (clean snapshot taken)
     → after ALL pages exist: _select_tab(first tab) — rail indicator + raised page
Parent trigger (multiple ``_raw`` anchors):
  → result_queue.put((WorkerEventKind.SCAN_LIST, ScanList(parent, anchors)))
  → app._on_scan_list → tab-fill scan for first anchor
```

A `.yaml` trigger is a **config selection**, not a data path.  `Worker._scan`
therefore skips its `csv_load.search_csv_files` probe for it and lets
`processing.run` resolve the stem; probing it as data would look for a file
named like the config and fail before the YAML branch.  Regression:
`tests/_tcm_gui/test_gui_scan_run.py::TestGuiScan::test_scan_yaml_trigger_skips_data_discovery`.

A `.nc`/`.h5` trigger is a **scan** scoped by the file's table probes:
`processing.run` bypasses its binary direct-dispatch branch for
`<cfg_from_args>` and falls through to the shared sweep, which generates missing
per-table configs and collects, per table probe, its best existing config
(entered file > other binary > txt original, plain stem before comment-bearing) —
so a txt-sourced config whose probe has a table in the file opens as a tab too.
Regression: a scan on `…/_raw/261217.raw.nc` crashed the worker thread with
`TypeError` at `ScanResult.from_raw(None)` (the direct branch returned `None`
outside the worker try) — covered by
`test_run_pipeline.py::TestBinaryInputSkipsDiscovery::test_scan_mode_returns_tuple_not_none`
+ `test_scan_collects_all_table_probes_best_source`, and
`test_scan_none_pipeline_result_queues_scan_error` (`Worker._scan` also maps
any malformed/`None` pipeline return to a queued `scan_error`).

## Run

```
Edit coefs in tabs → tab title gets "*" (dirty indicator, polled 300ms)
  → click Run
    → app._clear_log (flush queue + clear tk.Text log)
    → app._write_coefs per tab (skips tabs where is_dirty == False)
      → config_yaml.update_run_yaml(yaml_path, patch)
      → cs.mark_clean() → removes "*"
    → worker._run (thread)
      → call_in_raw_dir(processing.run,
          raw={path: "<dir>/cfg_proc/run/(stem1|stem2).yaml"})
        → processing.run: yaml_path filter → process_loading_yaml
          → run_processing: full pipeline (raw → coefs → process → persist)
          → return (processed_pcids, failed_pcids, last_cfg, collected)
      → RunResult.from_raw(result) → result_queue.put((WorkerEventKind.RUN_OK, payload))
    → app._poll_results → _on_run_done → reset bars → reload processed tabs
```

After `persist` finishes the NC/TSV loop it publishes `RunPlotMeta`
(processing signature, persisted noAvg NC path/group, row count, unavailable
reason) into `Runtime.run_plot_meta` and `run_plot_meta_by_pcid`; no plot arrays
cross the worker boundary.  The GUI keeps the frozen bitmap and viewport,
refreshes the existing base page in the background, and only forces the output
source when the signature differs and the output is available.  The legend
source selector lists `raw: <input>`, `from source: <best raw source>`, every
discovered NC/TSV `result: <file>` ranked by resolution (NC wins a tie) and an
`other processed file…` picker; output pages read only the visible window
lazily, and the picker searches an NC only for the current probe group.
`_begin_run_plot`/Pause cancel both workers; `off|auto|on` and the RAM
reserve live in `control.plot`.  With `use_h5=off`, NC discovery is skipped and
existing processed TSV remains the automatic fallback.  The canvas itself
(rendering, fill, gestures) is [Plot Canvas Core](plot_core.md).

Run publishes only `RunPlotMeta(signature, noavg_path, tbl, has_noavg, n_rows,
reason)` after the NC/TSV loop: the visible base page already exists, so the
result is read lazily from the persisted noAvg NC instead of duplicating possibly
millions of row trace sets in GUI memory - main-thread faster.  With
`control.execution.use_h5=off` (or no HDF5 support) the reason says so and the output
source is neither offered nor read.

The `.yaml` alternation is **filter-only** — it cannot impose an order;
processing iterates the same `cfgs` dict the tabs were built from, so Run goes
top→bottom in tab order (`TestScanTabs`).  `is_path_valid()` gates Run on
`raw.path` only: `coefficients.path` is optional (manual coef entry stays runnable)
even though `_apply_validations` red-flags it when missing.

The `run_processing` line expands to the per-config stage sequence in
[Processing Guide §Pipeline flow](../../user_guide/processing.md#pipeline-flow-per-config-run_processing);
the stage tree mirrors those stages and their sublevels while Run is active.

## Poll loop resilience

`_poll` runs each step (`_poll_dirty_tabs`, `_poll_logs`, `_poll_progress`,
`_poll_results`) under its own `try`.  A failing step is logged once per
unique `(step, exception)` with `exc_info` — the full traceback reaches the
GUI log through `drain` — and surfaced in the status; the remaining steps
still run and the 300 ms timer is always re-armed.  The isolation matters:
`_poll_progress` raising before `_poll_results` would otherwise consume the
one-shot `scan_ok`/`scan_error` drain path and leave the scan clock + Run→
Pause stranded.  A crash inside a result handler is caught in
`_poll_results`, logged with its traceback, and routed to
`_recover_result_error`: scan kinds call `_abort_scan` (end the scan phase,
clear the clock/search lock, reset bars + Run button, DEFAULT caption) and
run kinds release the search lock + reset Run.

## Post-Run tab reload

`app.reload.reload_tabs_after_run` rebuilds each successfully processed tab from its
updated run YAML with `ConfigSheet.load(..., preserve_plot=True)`: the plot bitmap and
`xlim`/`ylim` survive the row rebuild, and the same window reloads in the background.
`compose_reload_cfg` merges the on-disk YAML over the scan-time sheet config
and drops consumed `coefficients.corrections`; tabs with unsaved edits or unprocessed/failed probes are
skipped. Full mode backfills structured defaults and device metadata is re-resolved, while stale
`sync_status` is omitted until the next scan.

Keys deleted on disk disappear (no merge over scan-time `_cfg`).
`reload_tabs_after_run(..., rebinds)` renames rail/page/frame/yaml/muted/current
keys together (`{old_stem: normal_yaml_path}` from the non-scan `run()` result)
before reloading; a missing normal YAML warns and keeps the old tab.  Resolved
coefs are NumPy arrays, so coef-row builders and `get_edited_coefs` use
array-safe emptiness (`value is not None and len(value) > 0`) — a bare
`if value` raised `ValueError: truth value of an array … is ambiguous` for every
multi-element coef on reload.  Tests:
`test_sheet.py::TestCoefsPathChildRow::test_numpy_resolved_coefs_render`.

## Pause / Resume

```
Click Run while processing → PauseGate
  → pause(): _ev.clear(); _resumed_at = None
    → QueueHandler.emit: wait() blocks → log freeze
    → GuiTqdm.update: wait() blocks → dask task freeze
  → resume(): _ev.set(); _resumed_at = monotonic() → both unblock

Click Run while a Scan is paused → dialog: Continue Scan / Stop Scan / Run on found
  → continue: resume() only
  → stop/run: Runtime.scan_cancel.set() + resume() so the worker reaches its next
    checkpoint (csv_load._pause_point raises ProcessingCancelled, re-raised past the
    per-config handlers in cli.process_loading_yaml); Worker._scan reports
    SCAN_CANCELLED; "run" also sets _pending_run, started by _start_pending_run
    once the worker thread has exited

Recoverable IO error → tcm.recovery.retry_recoverable
  → first failure logs a traceback, then pause + wait(timeout=backoff)
  → user Resume (recent resume) skips the first re-pause; later failures still back off
  → auto-resume after the delay and retry the same operation
```

## Thread startup and hang diagnostics

- GUI callbacks never call ``Thread.start()`` directly: ``tcm_gui._threads.spawn()``
  queues the work to a dispatcher started at app startup (``ensure_dispatcher``).
  ``Thread.start()`` waits until the new thread runs, so it can freeze Tk for as long
  as another thread holds the GIL inside a native call (observed live: the main thread
  stuck in ``threading.py:1012`` until Ctrl+C).
- ``tcm_gui.hangwatch.HangWatch`` beats from the 300 ms poll; when the beat is stale
  for ``stall_s`` it writes all-thread ``faulthandler`` stacks (capped per stall) to
  ``%TEMP%/tcm_gui_hang.log``, so the next hang is provable from its stacks.
