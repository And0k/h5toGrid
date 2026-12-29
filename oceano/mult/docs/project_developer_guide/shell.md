# Scan → run shell

`mult/shell.py` — discovery, the background job, and the pause gate. The workbench has no
notion of "run" of its own: every step is the pipeline's own entry point.

## Scan (F1)

```text
scan(path) → cli.call_in_raw_dir(processing.run, raw={"path": path}, **SCAN_KWARGS)
            → [ (stem, yaml_path, cfg), … ]  → [Candidate, …]
```

`SCAN_KWARGS` sets `control.execution.return_ = Return.CFG_FROM_ARGS`, which makes the pipeline
compose configs and return **before any data is read**, plus `enable_file_logging=False`
so a scan leaves no `cfg_proc/log/`. Both are load-bearing and both are asserted: swapping
`SCAN_KWARGS` for `RUN_KWARGS` in `scan()` fails `test_scan_stops_at_config_composition`.

Candidates carry a **plain dict**, resolved at scan time, so the metadata `Tabulator` binds
without carrying `DictConfig` through every cell. `Candidate.get` is a dotted lookup with
a default; `pcid` falls back to the stem when the override-only `ids` is absent.

Errors propagate out of `scan()` on purpose: a caught failure rendered as "no candidates"
would read as an empty data directory and hide a broken path.

## Run (F3)

`run(path, stems)` is the same call **without** the phase stop, pointed at a composite
`cfg_proc/run/(stem|stem).yaml`, so selection happens inside the pipeline's own filter, not in a
second pass here. The phase stop's own contract — what `control.execution.return_` returns and
when it returns — is tcm's
([§`control.execution.return_`](../../../tcm/docs/reference/config_reference.md#controlexecutionreturn_));
both kwargs sets are pinned in
[§Scan and Run are one call](../reference/decisions.md#scan-and-run-are-one-call).

Writes are untouched by the lab: `info_devices.yaml`, `.nc` and `.txt` land wherever
`processing.run` puts them ([§Input / Output Format Specification](../../../tcm/docs/reference/io_formats.md)).

## Worker, progress, pause (F2)

`Shell` owns a `tcm_gui.runtime.Runtime` — the Tk GUI's own state object, reused rather
than reimplemented ([§`runtime.py`](../../../tcm/docs/project_developer_guide/GUI/architecture.md#runtimepy),
[§`progress_bridge.py`](../../../tcm/docs/project_developer_guide/GUI/architecture.md#progress_bridgepy)):

| Concern | Reused from |
|---|---|
| result / log queues | `Runtime.result_queue`, `Runtime.log_queue` |
| progress snapshots | `Runtime.progress_overall`, `.progress_stage`, `.progress_bank` |
| pause | `Runtime.pause_gate` (a `threading.Event`) |
| progress bar class | `tcm_gui.progress_bridge.set_tqdm_class(GuiTqdm)` |
| per-probe fills | `Runtime.progress_bank` — the pipeline's own writer, read by the tick |

Both modules import without Tk, which is what makes the workbench headless; the pipeline
already falls back to a dumb chain when no runtime is set (`tcm/processing.py:59`).

- **One job at a time.** `submit` returns `False` while busy — a second Run would race
  the first for the same YAMLs. A mutation dropping the guard failed
  `test_shell_submits_a_second_job_while_busy`
  ([§One job at a time, with Hydra state cleared](../reference/decisions.md#one-job-at-a-time-with-hydra-state-cleared)).
- **A failed job is data, not a dead thread.** `_run_job` catches, logs with
  `lf.exception`, and puts `("job_error", exc)` on the result queue.
- **`GlobalHydra.instance().clear()` runs before every job** — Hydra forbids a second
  initialization in one process, and a server re-enters this call for every scan and run.

`PauseGate.wait()` takes no timeout — it blocks the worker until resumed, which is the
point. The pause is honoured by the pipeline at its own checkpoints, with no pipeline edits
([§Pause / Resume](../../../tcm/docs/project_developer_guide/GUI/data_flow.md#pause--resume)).

## The panes (F2 UI)

`mult/views.py` puts thin Panel widgets over pure functions, so the state→view mapping is
testable without a browser:

| Function | Renders |
|---|---|
| `candidate_frame` | scanned probes → `select`/`stem`/`pcid`/`path`, columns kept when empty |
| `build_scan_table` | metadata `Tabulator`; selection → stems (Panel reports **1-based** rows) |
| `drain_logs` | the log queue → timestamped lines, tracebacks included, newest-N kept |
| `progress_panes` / `refresh_progress` | overall + stage bars mirroring the runtime snapshots |
| `session_tick` / `poll_session` | the single 300 ms tick: results, then bars, then row fills |
| `build_pause_button` | toggles the shared `PauseGate`; the label follows the gate |
| `build_log_pane` / `refresh_log_pane` | scrolling log tail, appended never rebuilt |
| `install_log_bridge` | attaches the shared `QueueHandler` to the root logger |
| `start_run` | submits a Run for the selection, reporting the composite YAML |

`select` starts `False` in every row: a Run is an explicit choice, never "everything the
scan found". An empty selection submits nothing.

Reused rather than rewritten: `tcm_gui.log_bridge.QueueHandler` — the pause checkpoint, the
emit-time message freeze and the duplicate suppression are tcm's
([§`log_bridge.py`](../../../tcm/docs/project_developer_guide/GUI/architecture.md#log_bridgepy)),
and the traceback rendering rides on the same contract.

### Panel 1.9 API facts these panes are built on

Each of these cost a test run to discover; they are the reasons the code looks as it does:

- `pn.indicators.Progress` takes `value` (a count) plus `max`, and **validates the pair on
  every write** — `max` must be raised before a larger `value`, hence `_set_bar`.
- There is **no read-only multi-line `TextArea`**; the scrolling log is a
  `pn.widgets.TextEditor` inside a `pn.Column(scroll=True)`.
- `Tabulator.disabled` is a single bool; per-column locking is `editors={col: None}`.
- `pn.Column` takes `scroll`, not `scrollable`; `Button(name=…)`/`button_type` are
  deprecated in favour of `label`/`color`.

## Not built yet

The shell itself is complete against the Tk chrome. Everything still designed but unbuilt is
listed once, in [§Not yet built](_index.md#not-yet-built), with its design in
[planned architecture](planned.md).

## Tests

`tests/test_shell.py`: the scan phase stop and its read-only kwargs, candidate shape
and dotted lookup, empty scan, error propagation, the stem composite (including the
`a (tube)` special), Run carrying no phase stop, off-thread execution, the busy guard, the
result queue for both success and failure, and the pause gate's block-then-release.

`tests/test_views.py`: the candidate frame and its empty case, log formatting with
tracebacks, the line cap, the shared handler publishing records, Tabulator construction and
1-based selection, progress snapshots and refresh, the pause toggle, log append without
clearing, and Run submission with and without a selection. A 1-based→0-based mutation in
the selection mapping was caught by the test.

The per-test UI skip rule both suites follow is a
[suite-wide convention](testing.md#conventions).

