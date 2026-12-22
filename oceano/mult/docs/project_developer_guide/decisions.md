# Local decisions

Rationale too small for [a decision-record entry](../reference/decisions.md) — the per-module
"why it looks like this" that would bloat the record.
([fixed decisions](../reference/decisions.md) hold the cross-cutting choices).

## `calib_state.py`

Readiness, the tri-state and the two traps are [the triggers page](calibration_triggers.md);
the Tk-vs-Panel split that makes readiness "all finite" is
[instant-calibration triggers are Panel-side](../reference/decisions.md#instant-calibration-triggers-are-panel-side).

## `selector.py`
- **`EPOCH` is a naive timestamp.** Bokeh's datetime axis is tz-naive; subtracting a tz-aware epoch
  from a naive ISO string raises `TypeError` on the first conversion. Caught by the round-trip test.
- **`from_ms` returns `isoformat()`**, not `str(timestamp)`. The space-separated rendering of a
  timestamp is not the shape `time_ranges` uses in run YAML, and normalizing later would mean two
  spellings in circulation.
- **Invalid rows are dropped instead of rejected.** The table is a direct editor: one bad row must
  not discard the valid rows around it, and `start > end` is a gesture result, not a bug report.
- **`get()` returns a copy.** A selector list is handed to widget code; aliasing it would let a
  widget mutate the source of truth without passing through `set`.

## `preview.py`
- **The window is loaded once per preview pass, not once per recompute.** The filter panel re-runs
  the kernels against the same raw window; re-reading per slider move would spend the time budget
  on I/O instead of tuning.
- **Two `process` passes, not one with a flag.** `before` is the unfiltered baseline and `after` the
  filtered result; deriving the baseline from a single pass would need a second code path through
  the same kernel.
- **The budget check sits after the load** — the window size is only known after windowing, and
  checking before it would mean a second read to produce a number. The placement rule itself:
  [the point budget](../reference/decisions.md#display-resolution-belongs-to-datashader-not-to-a-point-budget).
- **A result carries `dates` and `msg` unchanged from `prepare_coefs`.** The promote path and
  the log line must report what Run would, so the wording is not re-derived here.

## `filter_panel.py`
- **Widget values map to fragments, not to config objects.** The lab passes plain dicts to the
  kernels; building `DictConfig` here would couple the panel to Hydra for no gain.
- **Despike is per sensor group, not per axis** — details in [the filter panel](filter_panel.md).

## Environment
- **`bokeh-fastapi` is required, not optional.** `panel.io.fastapi.add_application` is the documented
  way to mount the workbench, and importing it without `bokeh-fastapi` raises immediately. Pinned in
  the `mult` pixi feature so a missing package is an environment error, never a runtime one.
- **The local-CSS knob is `bokeh.settings.settings.resources`, not `pn.config.resources`.** The
  attribute the fix was first written against does not exist on panel 1.9, so the `hasattr` guard
  around it turned the whole change into a no-op — the page still fetched its styling from
  `cdn.holoviz.org` while every test that did not open a browser stayed green. It is also a
  *prioritized* setting: plain assignment writes the descriptor and `use_cdn()` keeps answering
  True, so it must be `set_value("inline")`. `use_cdn()` itself is not the test — it means "not
  server", and `inline` satisfies it. What `inline` actually clears is the CDN URLs in
  `Resources.css_files`/`js_files`.
- **A resource fix that cannot report itself is not a fix.** `require_local` logs the mode it asked
  for, the mode it got, the extensions Panel loaded and the payload directory, and warns when the
  mode did not take. A closed network is the only place this matters and the least place anyone
  remembers to check, so the state is stated at startup rather than assumed.

## The log pane — three silent gates, and why a scan showed while a Run did not

A run's records reach the in-page log pane through three gates, each of which can close without
an error, and each of which had closed. What made this expensive to diagnose is that the scan's
records pass all three while the run's do not, so the pane looked alive right up to Run.

| Gate | Where | What it does | Symptom when shut |
|---|---|---|---|
| the **handler** | `views.install_log_bridge` | the `QueueHandler` must be in `root.handlers` | records go to the console only |
| the **level** | same, plus `shell.setup_job` | root and `tcm` must be at DEBUG | INFO is dropped before any handler |
| the **lifetime** | `rt.queue_handler` | `setup_job` re-attaches it per job | the *next* job's records are lost |

- **hydra's `dictConfig` is non-incremental.** Every `cli.call_in_raw_dir` clears `root.handlers`
  before adding its own console handler — and restores root's *level* with them. Measured, not
  assumed: `['QueueHandler'] → ['StreamHandler']`, `in queue: 0`.
- **`install_log_bridge` never recorded the handler on `rt.queue_handler`**, so `setup_job`'s
  re-attach read `None` and did nothing — a re-attach that cannot fail, because there was nothing
  to re-attach. Assigning it is the whole repair.
- **Root's level, not the handler's, is what filters.** `Logger.isEnabledFor` runs on the emitting
  logger against root's *effective* level before any handler is consulted, so a DEBUG handler
  under a WARNING root receives nothing. `utils.logging_config.setup_logging` deliberately leaves
  root alone when it finds handlers already attached (it returns instead of reconfiguring), which
  is why the level must be lowered here as well as on the handler.
- **`setup_job` is the earliest correct place to re-assert**, because it runs on the main thread
  before the worker starts. Re-asserting in the drain (`_on_log`) or in `_on_tick` is one tick too
  late: `session_tick` drains before it runs the host hook, so the records are already lost.
  Re-asserting in **both** places is deliberate — `_on_log` covers the case where no job was
  submitted at all (a preview or a fit, which reconfigure logging without a `setup_job`).
- The regression is asserted **behaviourally**, over the real lifecycle (compose → swap →
  `setup_job` → record → the workbench's own drain), because each defect on its own leaves every
  model-level test green — the pane that stops updating is indistinguishable from a pipeline that
  stopped logging.
