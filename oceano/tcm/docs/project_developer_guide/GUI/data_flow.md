# GUI Data Flow

Companion pages: [GUI Architecture](architecture.md) · [GUI Internals](_index.md).

### Scan

```
Browse / Enter input.path
  → app._clear_log (flush queue + clear tk.Text log)
  → app._scan → worker._scan (thread)
    → call_in_raw_dir(processing.run,
        input={path: live-path-field},
        return_="<cfg_from_args>")
       → processing.run:
           if input.path.suffix == ".yaml":
               yaml_path = path.stem → skip discovery → filter by stem
           else: discovery → gen_metadata → process_loading_yaml
         → run_processing: main_init → return DictConfig (early exit)
         → collected [(stem, yaml_path, DictConfig)]
       → return (processed_pcids, failed_pcids, last_cfg, collected)
     → ScanResult.from_raw(result) → result_queue.put((WorkerEventKind.SCAN_OK, payload))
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

### Run

```
Edit coefs in tabs → tab title gets "*" (dirty indicator, polled 300ms)
  → click Run
    → app._clear_log (flush queue + clear tk.Text log)
    → app._write_coefs per tab (skips tabs where is_dirty == False)
      → config_yaml.update_run_yaml(yaml_path, patch)
      → cs.mark_clean() → removes "*"
    → worker._run (thread)
      → call_in_raw_dir(processing.run,
          input={path: "<dir>/cfg_proc/run/(stem1|stem2).yaml"})
        → processing.run: yaml_path filter → process_loading_yaml
          → run_processing: full pipeline (load → coefs → process → persist)
          → return (processed_pcids, failed_pcids, last_cfg, collected)
      → RunResult.from_raw(result) → result_queue.put((WorkerEventKind.RUN_OK, payload))
    → app._poll_results → _on_run_done → reset bars → reload processed tabs
```

The `run_processing` line expands to the per-config stage sequence in
[Processing Guide §Pipeline flow](../../user_guide/processing.md#pipeline-flow-per-config-run_processing);
the stage tree mirrors those stages and their sublevels while Run is active.

### Poll loop resilience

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

### Post-Run tab reload

`app.reload.reload_tabs_after_run` rebuilds each successfully processed tab from its
updated run YAML. `compose_reload_cfg` merges the on-disk YAML over the scan-time sheet config
and drops consumed `input.calib`; tabs with unsaved edits or unprocessed/failed probes are
skipped. Full mode backfills structured defaults and device metadata is re-resolved, while stale
`sync_status` is omitted until the next scan.

### Pause / Resume

```
Click Run while processing → PauseGate
  → pause(): _ev.clear(); _resumed_at = None
    → QueueHandler.emit: wait() blocks → log freeze
    → GuiTqdm.update: wait() blocks → dask task freeze
  → resume(): _ev.set(); _resumed_at = monotonic() → both unblock

Recoverable IO error → tcm.recovery.retry_recoverable
  → first failure logs a traceback, then pause + wait(timeout=backoff)
  → user Resume (recent resume) skips the first re-pause; later failures still back off
  → auto-resume after the delay and retry the same operation
```

