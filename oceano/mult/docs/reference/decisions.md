# Fixed decisions

Stable choices with their rationale. Link to a **heading** here rather than quoting a number:
`[display resolution belongs to Datashader](decisions.md#display-resolution-belongs-to-datashader-not-to-a-point-budget)`.
Change a decision by superseding it in place — never by rewriting history.

Per-module rationale too small for a record entry lives in
[Local decisions](../project_developer_guide/decisions.md).

## Preview is a full-resolution window

A preview judges filters and calibration on the **real signal**: load once per probe, slice
the selected window at native sampling, re-run the pure kernels. Not a decimated sample — a
decimation misleads exactly where tuning happens.

## Multi-channel regions on one time axis

Each time-window parameter is a channel with its own colour-coded `VStrip` layer, and one
table carries a `channel` column. The three windows are edited together; per-channel tabs
would hide their interaction. Details: [selector](../project_developer_guide/selector.md).

## Scalars are widgets, time windows are strips

Sliders/inputs for `g0xyz`, `coordinates`, `azimuth_add`, the despike apex and the thresholds;
strips only where a *range* is the meaning.

## Lab-first build order

Selector and preview kernels come before the shell, config tree and extra instruments: every
later phase consumes their parameters. Status:
[build order and status](../project_developer_guide/_index.md#build-order-and-status).

## The preview never writes

No NC, no TSV, no YAML from the preview loop. Run stays the single write path through
`tcm.processing.run` (see [module map](module_map.md)), so the lab cannot drift
from `tcm_proc`.

## Display resolution belongs to Datashader, not to a point budget

**Superseded: there is no point budget.** `mult.preview.POINT_BUDGET` (200k points)
guarded the *compute* after the load, which answered the wrong question and made the
right one unreachable. A nine-day inclinometer file is 3.8 M samples over 8 variables,
so the window the user had selected was **refused** ("it hangs") and narrowing had to
happen by hand before anything could be seen. One number cannot mean "what to process"
and "what to draw" — the report conflated them.

They are now separate, each in the layer that owns it:

| Question | Owner | Measured |
|---|---|---|
| what is processed | `mult.preview` — the selected window, **in full**, at native rate | the kernels see every sample, which is what [preview is a full-resolution window](#preview-is-a-full-resolution-window) requires |
| what is drawn | `mult.preview_plot` — `hd.datashade`, aggregating to the pixels the canvas has | the bridge carries one image, so a 3.8 M-sample window and a 2 000-sample one cost the same to draw |

`aggregator=ds.any()` rather than a count, because a density aggregate would put
"how many samples landed in this pixel" on the y axis instead of the variable the user
is reading; pan and zoom re-aggregate because the object is a HoloViews `DynamicMap`,
and Bokeh keeps the canvas, the axes and the range events.

Bokeh's own `decimation` cannot do this for a time series — it is a **scatter**-glyph
property, and this is a line (measured on bokeh 3.9.2: `Line` has no `decimation`).

## Region values are epoch-milliseconds

`BoxEditTool` speaks millisecond floats, so regions live as epoch-ms in the
`ColumnDataSource` and as ISO strings in the config: one conversion, at the config edge.
Details: [selector](../project_developer_guide/selector.md).

## The draw tool is single-channel

`BoxEditTool` points at one `VStrip` layer; *Draw channel* re-points its renderers. One drag
must not race three layers. Still to be confirmed against a real pointer — see
[live browser verification](../project_developer_guide/planned.md#live-browser-verification).

## CTD reuses ctd2odv, imported lazily

The CTD processing already exists in the LPO project, so the workbench wraps it rather than
writing a second CTD path. The import is lazy: `ctd2odv` is not in the `mult` environment and
the TCM lab must not require it. Details:
[registry](../project_developer_guide/registry.md).

## Instant-calibration triggers are Panel-side

`tcm_gui.sheet.instant_calib` classifies *Tk cell strings*; Panel yields floats, so readiness
is "all finite". Both frontends call the same two `tcm` kernels, so the compute cannot drift
while the state model stays native to each toolkit. Details:
[triggers](../project_developer_guide/calibration_triggers.md).

## The azimuth shift is rebuilt, never accumulated

A slider drag re-derives `stored + triggers`; accumulating onto the previous result would
double-apply on every tick.

## Fitted gain is gauge-dependent

`gain @ (raw - bias) ≈ unit` also admits `Q @ gain` for any orthogonal `Q`, so the observable
is the **ellipsoid**, not the matrix entries: only symmetry plus unit-norm projection are
assertable. Details: [fit](../project_developer_guide/calibration_fit.md).

## Promotion is one write with date markers

Coefficients and the consume-once `coefficients.corrections` block are written by a
single `update_coefs_in_run_yaml` call; splitting "write coefficients" from "clear triggers"
would open a window where the triggers re-apply. `dates` markers give every written
coefficient provenance.

## The 3D pane waits for a tested kernel

The ellipsoid pane is presentation; the kernel is the part that can silently return a wrong
ellipsoid. So the kernel shipped and tested first — see
[planned architecture](../project_developer_guide/planned.md#the-instant-lab-session-panes-tab-bar-ellipsoid).

## Scan and Run are one call

`call_in_raw_dir` → `processing.run` with the same arguments; `CFG_FROM_ARGS` is the only
difference, and it is what makes a scan read-only. A second entry point would mean a second
notion of "run". Details: [shell](../project_developer_guide/shell.md).

## Stem selection is delegated to the pipeline

Probe selection travels as a composite `cfg_proc/run/(stem|stem).yaml`, so the pipeline's own
filter decides. A second filtering pass in the lab could disagree with it; on Windows
backslashes are path separators, so stems are joined verbatim.

## The paused worker is tcm_gui's runtime

The queues, progress snapshots and `PauseGate` are exactly what `processing.run` already
writes to, so a pause stops the pipeline at its own checkpoints with **no pipeline edits** —
and both modules import without Tk, which is what keeps the workbench headless.

## Path bar without a mode toggle

The Tk browse button reads Shift-at-click to pick the dialog (held → multi-file,
released → directory). A browser has no reliable equivalent, and none is needed:
`FileSelector` with `only_files=False` accepts directories as values, so one dialog
covers both cases — intent is expressed by *what was picked* (`join_pick`: single
dir → itself, N files → `(f1|f2)` alternation). Details:
[path bar](../project_developer_guide/path_bar.md).

## Metadata rows are a flat pane, not a tree

The Tk `metadata` node is a tree with `setup` sublevels; in Panel it is a
`Tabulator` of the six paired rows plus a setup picker. The state model is
unchanged (`_setups` with a station key per node) and is reused verbatim — only
the widget differs, the same choice as
[the config surface is a flat list of dotted rows](#the-config-surface-is-a-flat-list-of-dotted-rows).
Details: [device metadata](../project_developer_guide/metadata.md).

## Ghost cells never reach the device file

An unset value renders empty with its example as a separate read-only hint, and
stores as `None` — never as the `?` placeholder text, which the Tk ghost
placeholder also avoids. A row full of `?` in `info_devices.yaml` would look like
real metadata to `meta_finder`.

## The grouped write dedups by value, not by row

Two probes mirrored to each other carry identical arrays, so writing both would
duplicate one station in `info_devices.yaml`. Dedup is therefore over the array
*values* within a (device, pcid, station) group, first wins — the Tk `_seen` set.
A clean row whose file already exists is skipped; a clean row whose file is
**absent** still writes, so the first Run creates the device file.

## The merge belongs to meta_finder

`write_metadata` delegates to `meta_finder.create_info_files._merge_device_metadata`,
where existing non-placeholder values win. A pane that simply has less information
must not overwrite a hand-edited `info_devices.yaml`.

## Metadata syncs to the same pcid

A metadata edit marks the row dirty and mirrors the flag to the peer probe with the
same normalized pcid, so both rows are written on Run. The mirror carries the
dirty flag because a structural-only sync on a clean tab must not make the peer
dirty.

## The rail cell contract in text

The Tk rail draws two dirty dots (config `●`, metadata `◐`) plus a muted marker
per cell. In the workbench the same contract is a string (`TabState.label`)
rendered in the table's `tab` column — so mute/dirty/progress stay testable
without a canvas. Details: [tabs](../project_developer_guide/tabs.md).

## Mute and remove keep the YAML

Mute = session filter (row stays, excluded from Run); remove = session drop
(row, state and fill cache gone). Neither deletes the run YAML: the next scan
re-discovers it — matching the Tk rail's context menu. Details:
[tabs](../project_developer_guide/tabs.md).

## Probe before compose

A parent-dir scan learns it is multi-anchor for free: anchor discovery runs before
`CFG_FROM_ARGS` composition, so N>1 anchors return a picker without paying for
configs. Details: [scan probe](../project_developer_guide/scan.md).

## One job at a time, with Hydra state cleared

Concurrent Runs would race the same run YAMLs, and Hydra forbids a second initialization in
one process — fatal for a long-lived server. `submit` refuses while busy and
`GlobalHydra.instance().clear()` runs before each job.

## Metadata rows start unselected

A Run triggered by "everything the scan found" would process probes the user never chose, so
`select` starts `False` and an empty selection submits nothing.

## The log tail reuses the shared QueueHandler

`tcm_gui.log_bridge.QueueHandler` supplies the pause checkpoint, duplicate suppression and the
one-time message freeze — the `lf` style adapter mutates one `Message` in place, so a deferred
`getMessage()` would render the *latest* text rather than the recorded one. Exception records
render with their full traceback.

## Undo is a bounded snapshot stack

Snapshots are plain YAML strings, so every transition is testable without a browser and no
OmegaConf-internal state is touched. A new edit after an undo discards the abandoned future
(that is a branch, not a step back), identical states are not recorded, and the oldest
snapshot is dropped before the head. Details:
[config tree](../project_developer_guide/config_tree.md).

## Translations are the chrome YAML overlaid

`tcm_gui/str{,_ru}.yaml` own the chrome keys; the workbench adds only its own, so a translator
edits one file per language and a key missing in one language fails a test instead of showing
English inside a Russian pane. Details:
[i18n](../project_developer_guide/config_tree.md#i18n-is-one-translation-source).

## The config surface is a flat list of dotted rows

Panel's `JSONEditor` is a blob editor — it knows nothing about leaves, so defaults,
per-field checks and field help cannot attach to it. The sheet is therefore a
`Tabulator` of dotted OmegaConf paths (`raw.time_ranges[0]`), one spelling for
reading, writing (`OmegaConf.update`) and the default lookup (`default_for_path`
parses `[i]` too). Structure comes from the path prefix plus the header filter.
Tabulator exposes selection, not hover, so clicking a row drives the help pane.
Details: [config sheet](../project_developer_guide/config_tree.md).

## The pre-write is the persistence, not a nicety

The worker reads `cfg_proc/run/<stem>.yaml` from disk; the panes edit in memory.
So Run writes the session first (configs through `tcm.config_yaml.update_run_yaml`,
metadata through the grouped write) and only then submits. Skipping it would
process a stale configuration while the screen showed the edited one. A failing
write **aborts** the Run rather than processing stale YAML — the alternative shows
the user an edit that was never applied. Details:
[run lifecycle](../project_developer_guide/run_lifecycle.md).

## Only clean rows are reloaded after Run

The pipeline consumes one-shot `coefficients.corrections` triggers
([§`coefficients.corrections` → `coefficients`](../../../tcm/docs/user_guide/processing.md#coefficientspreparecorrections--coefficientsprepare)),
so a reloaded row must take the on-disk state. Reloading a row with unsaved config or
metadata edits would discard them, so dirty rows keep their in-memory state and their dirty
dot.
Identity is the canonical pcid on both sides, because the pipeline reports probes
while the table holds run-YAML stems. Details:
[run lifecycle](../project_developer_guide/run_lifecycle.md).

## One session tick, and it repaints only on change

Tk has a single `_poll_progress`; so does the workbench — `views.session_tick` drains
results, copies the bar snapshots and repaints row fills in one 300 ms pass, and
`poll_session` stops the previous callback instead of stacking. Inside it,
`tabs.progress_moved` decides whether a repaint would change anything: an idle session
must not rebuild a `Tabulator` three times a second, fighting the user's own editing.
The per-probe fill is text in the row label (the same text-contract choice as the dirty
dots) because Tabulator has no per-cell progress widget. Details:
[rows](../project_developer_guide/tabs.md#session-tick).

## Two paths, one owner

The bar's **Directory** is the scan/Run root (`_raw`, `cfg_proc`); each row's
`raw.path` is the concrete data file the pipeline opens for that probe, and the scan
owns it. Two fields because two jobs — a directory is not a file, and the pipeline
derives probe identity from the `raw.path` *filename*. They are labelled apart and the
config tab header prints the probe's file, so the relationship is visible instead of
guessed. Details:
[path bar](../project_developer_guide/path_bar.md#the-two-paths-named).

## A scan that finds nothing answers, it does not crash

`cli.call_in_raw_dir` returns the collected `[(stem, yaml, cfg), …]` list for
`CFG_FROM_ARGS`, but when a scan finds **no** config the pipeline falls through to its
end path and returns the run tuple `(processed, failed, last_cfg, collected)`.
`shell.collected` normalizes both shapes, so a wrong directory produces an empty table
instead of a `ValueError` on the one input where the user needs a clear answer.

## Hydra must not see the workbench's argv

`hydra_main` parses `sys.argv[1:]` with its own argparse. Tk launches with no flags, so
it never met the problem; the workbench is normally started as `python -m mult --port
5006`, and a surviving `--port` aborted the **first Scan** with a Hydra usage error.
`shell.setup_job` therefore drops *all* of argv, not just the positional data path. The
regression test is the one scan test that does **not** stub `call_in_raw_dir`. Details:
[scan](../project_developer_guide/scan.md).

## A pane that has nothing to show says so

An empty `Column` renders as an empty Bokeh rectangle and logs `W-1002 EMPTY_LAYOUT` on
every tick. The config and metadata tabs start with a one-line hint
(`workbench.pick_probe`) instead, so the same change that silences the warning also
tells the user what to do next. Details:
[config tree](../project_developer_guide/config_tree.md).

## The file browser is not sandboxed to the workbench folder

`FileSelector.root_directory` defaults to the **initial** directory, so a browser built
with `directory="."` refused to leave the repo: a cruise on `B:` was reverted server-side
and came back from the address field as `C:\…\h5toGridB:\Cruises\…`. The bar re-anchors
the root on the committed path's drive and re-applies any absolute path the browser is
asked to open, so "standard" and "non-standard" input paths are equally reachable — the
panel's `@i` anchor convention is a case in point. Details:
[path bar](../project_developer_guide/path_bar.md#the-tree-follows-the-text-field--and-may-go-anywhere).

## A builder never hardcodes a locale

`build_path_bar`, `build_metadata_pane` and `build_config_sheet` took
`loc: str = "en"`, so the path bar rendered *"Directory (scan + Run)"* inside an
otherwise Russian session. They now default to `None` and resolve through
`i18n.resolved_loc(loc)`, so a new builder cannot repeat the mistake. Details:
[config tree](../project_developer_guide/config_tree.md).

## The workbench's chrome follows a visual grouping

Controls that work together share one border (`views.bordered`), and the language
selector is a float over the top-right corner rather than a captioned `Select`
occupying the first row — it is a rarely-touched preference, and a top-level control
competes with Scan and Run for the eye. The selector is *only* a flag: `FLAG_CSS` strips
the border, background, caret and focus ring, and the native select's click-to-open
behaviour is kept deliberately, so the option list is the browser's own. Details:
[path bar](../project_developer_guide/path_bar.md#groups-are-bordered-and-the-locale-floats)
and
[the bare flag](../project_developer_guide/config_tree.md#the-language-selector-is-one-menubutton).

## A widget host reads widgets by name

`build_path_bar` returns `PathBar(text, root)`, not a bare layout. When the bar gained a
second row, `bar[0]` became the *Row* and both Scan and Run raised `AttributeError` —
invisible to every construction test, because none of them clicked a button. Named
access plus one click-Scan test now covers it. Details:
[path bar](../project_developer_guide/path_bar.md#layout-the-browser-is-a-row-of-its-own-hidden-until-asked).

## The apply checkbox is a sheet cell, not a control

The Tk sheet draws a checkbox in the trigger row. Panel's `Tabulator` has no
per-column editor for "disabled when the state is X", so the workbench splits it: a
read-only `note` column carries the tri-state and a boolean `apply` column is the
checkbox, and the host honours a tick only on a `ready` row. The gate is therefore
enforced once, in one predicate — not in a cell editor and again in a callback. Details:
[triggers](../project_developer_guide/calibration_triggers.md#the-tri-state-and-the-apply-cell).

## An instant apply writes nothing

Ticking apply recomputes the coefficients in memory and marks the row dirty; the Run
pre-write persists them (`coefficients.corrections` is consume-once, so the trigger
cells stay as typed until the pipeline takes them). The trigger cells are left in place
deliberately — clearing them would destroy the input the user can still re-apply with.
Details:
[triggers](../project_developer_guide/calibration_triggers.md#the-tri-state-and-the-apply-cell).

## A malformed config edit is reverted

A half-typed tree must never become the config that Run consumes.

## The LPO checkout is opt-in

`ctd2odv` belongs to a separate project, so the workbench reaches it through the
`MULT_LPO_SRC` environment variable — the path belongs to the user's machine, never to the
source.

## A missing CTD backend explains itself

The CTD tab must explain itself rather than vanish, so a missing backend raises
`CtdBackendMissing` with install instructions and the instrument stays in the config group.

## The freeze reuses tcm's spec helpers

Binary/data filters must not fork between the two frozen distributions, and PyInstaller must
not burden the run environment — hence a shared `spec_common` and a separate `mult-build`
feature. Measured size and the traps hit:
[packaging](../project_developer_guide/registry.md#packaging).

## The log tail is newest-first

Tk's `see("end")` plus its scroll-position guard need per-frame JS a server-rendered pane does
not have, and the line a tail exists for is the latest one — so `log_view.Tail` prepends and
drops the oldest beyond the cap. Within a record the order is untouched: a traceback still reads
top-down. Details: [log surface](../project_developer_guide/log_and_status.md).

## Log paths are chips, not anchors

A browser refuses `file:` navigation from an http page, so a path matched under the allowed root
renders as `<code title=…>` — the full path in the tooltip, the file name as the text, which is
the Tk `insert_linked` display rule — instead of a link that would fail on click. Making them
open needs a server route; recorded as not built in
[log surface](../project_developer_guide/log_and_status.md#not-built-yet).

## Status levels never downgrade

Tk kept its error floater in a separate channel (`_error_active`) so a poll message could not wipe
a failure. The workbench has one line, and `status_bar.Status.set` refuses a level below the one
that owns the text; only `reset()` — a new scan or Run — clears an error. Details:
[log surface](../project_developer_guide/log_and_status.md#the-status-line-status_barpy).

## The raw-database fast path is the pipeline's rule, not the lab's

`lab._raw_nc` mirrors `tcm.processing:794` — the output-side `raw.save.raw_db_path`
may serve the window only for a **text** source. A `.nc`/`.h5`/`.hdf5`/`.mat` in
`raw.path` means that file *is* the raw data, so it is read directly and the fast path
does not apply. `_EXT_BINARY` is imported from `tcm.processing` rather than copied, so a new
extension follows automatically.

The lab originally applied `raw.save.raw_db_path` unconditionally, which meant a
binary `raw.path` would be previewed from `raw.save.raw_db_path` while Run read
the `.nc` the user pointed at — the preview/Run divergence this module exists to prevent,
caused by paraphrasing a condition instead of sharing it. Details:
[lab session](../project_developer_guide/lab.md#request-construction).


## A stale preview never paints

Compute runs off-thread, so a slow wide window can land after the user has already narrowed
it. Every state change bumps `LabSession.generation`; the worker reads the generation
**before** the compute and tags the result with it, and `adopt()` stores nothing unless the
tag is still current. A stale result is dropped rather than kept, because the window it
describes is not the one on screen.

The generation is read before the compute deliberately: a change made *during* the preview is
exactly the race this rejects, and reading afterwards would hand back the new number and
declare the slow result current.

## The plot shows one variable at a time, and names it without a unit

`Vabs` is metres per second and `inclination` is degrees. Drawing both on one axis would
invent a relationship, so the pane switches variable instead. The two *passes* do share an
axis, because they are the same quantity.

The axis carries the column name only: the processed dataset has **no unit attributes** for
`mult.preview_plot` to read. Labelling it would mean inventing units the pipeline never
carries. Details: [preview plot](../project_developer_guide/preview_plot.md).

## A rejected row keeps its baseline underneath

`overlay()` joins the filtered and unfiltered passes on time with `how="outer"`. An inner
join would drop exactly the rows the filter removed, and the rejection — the one thing the
baseline exists to show — would become invisible.

Worth recording because the guard was nearly unobservable: today's `process` nulls rather
than drops, so both passes share a time axis and the two joins are indistinguishable in
production. Switching the join to `inner` **passed every test** until a case with a shorter
`after` existed. The test pins the intent so a future dropping filter cannot regress it
silently.

## Preview requests coalesce, they do not queue

`Shell.submit` is single-slot and returns `False` when busy, so a slider drag cannot enqueue
— without care every preview after the first is silently dropped, and the pane simply stops
updating. `LabSession.want()` keeps a single pending slot that the newest request replaces;
the session tick re-submits it when the worker frees. Preview wants the *newest* window, never
a backlog. Details: [lab session](../project_developer_guide/lab.md#off-thread-preview).



## A drawn region is an edit, so it takes the edit path

`build_selector(..., on_change=...)` fires after every commit, and the app's handler is
`_preview_now()` — the same function a config field or an applied trigger uses.  There is no
second "region changed" route into the preview loop, so a drawn window and a typed one cannot
behave differently.

The pane is built **once per probe** and cached, because rebuilding it per preview would
re-register three CDS watchers on the same `Regions` and one drag would fire N previews.

`build_selector's `t0`/`t1` were accepted and ignored until the pane was composed, leaving the
axis at the epoch; they now set the range, and `set_extent` retargets it when a new window
lands.  Details: [time-window selector](../project_developer_guide/selector.md#composition-in-the-workbench).


## A filter widget writes the config, not a file

`build_filter_pane`'s `on_change` puts the `processing` block into the candidate's config and calls
`_sheet_edited` - the same path a typed field takes.  There is no promote button in the pane:
the Run pre-write already deep-merges the candidate's whole config through `update_run_yaml`,
so a pane-level write would be a second path over the same keys, and the config sheet would
keep displaying a value the user had just changed somewhere else.

The despike lists render as **indexed leaves** (`blocks[0]`, `blocks[1]`) because that is what
the config sheet already produces for a list; a comma-separated text field would be a second
spelling of the same value.

The pane edits the flat shared apex, not the schema's per-axis
`extensions.calibration.despike.{A,M}.{x,y,z}` tree, because `despike_window` and
`calib_fit.fit(despike=...)` accept one parameter set for all groups.  The per-axis tree stays
in the config sheet, where it already appears as ordinary dotted leaves.  Details:
[filter panel](../project_developer_guide/filter_panel.md#the-pane).

## An instrument adds tabs; it cannot replace one

`tab_order` appends an instrument's views after the six core panes and **drops** any name that
collides with a core one, logging it. A plugin returning `config` would otherwise either shadow
the workbench's own configuration surface or produce two identically-labelled tabs, and
neither is a failure the plugin's author would notice.

Instrument panes appear in the instrument's own mapping order - a deliberate sequence, not
noise to sort away - and carry **their own** caption verbatim, because a plugin brings its own
translations and `mult.i18n` has no business guessing at a key it does not own.

A core pane resolves from the app's `lab_panes` and an instrument pane from the instrument's
mapping. The first version looked both up in `panes`, which silently dropped every instrument
pane and made the extension point a no-op; only a test asserting that an instrument pane
actually lands in the bar caught it. Details:
[tab bar](../project_developer_guide/tab_bar.md).

## The calibration fit is off-thread because it is measured slow

`calibrate_pipeline` takes 0.13 s at 2 000 points and **20.7 s** at the 200 000-point budget.
A `pn.bind` chain runs on Panel's event loop, so the plan's original "slider -> PipelineConfig ->
CalibrationResult -> re-render" would have frozen the whole workbench mid-drag. The fit is
submitted to the shared worker under its own `FIT_TAG` and coalesced into a single slot —
[the same newest-wins rule the preview uses](../project_developer_guide/lab.md#off-thread-preview), not a second mechanism. Details:
[calibration ellipsoid pane](../project_developer_guide/calib_pane.md).

## The drawn cloud is thinned; the fit never is

Each inlier/rejected class is strided independently to `SCATTER_MAX`, keeping its first and last
samples. Independent budgets are the point: a step sized for the whole cloud would cull a
handful of rejected points to nothing, and those are drawn faintly so `mad_threshold` can be
tuned against them.

The **fit** uses every point. Decimating it would make the drawn geometry disagree with the
coefficients a Run writes — the one divergence this pane exists to prevent. The counts shown in
the message line come from the full fit.

## A fit error is reported in the pane, not the status bar

A slider that raises repeatedly would otherwise bury every other session message. The pane
keeps the last good ellipsoid and shows the error on its own line: the last good fit is still
the most useful thing on screen, and an empty pane tells the user nothing about what went wrong.

## A new window invalidates the ellipsoid

Adopting a preview clears `last_good` and shows the placeholder. The ellipsoid was fitted on the
previous window, so keeping it on screen would be a lie about which data produced those
coefficients; the next slider move refits against the new window.

## The scan's phase stop is a string, not the enum

`tcm_gui.worker` passes `control={"execution": {"return_": "<cfg_from_args>"}}`; passing
`Return.CFG_FROM_ARGS` looks equivalent and is not. The pipeline compares against the
string, so the enum never matches, the early exit never fires, the sweep runs for real and
every probe lands in `failed`. Measured on `B:\Cruises\BalticSea\260711_Pionerskiy@i\_raw`,
with only that argument differing: enum -> collected 0 / failed 2; string -> collected 2 /
failed 0. That one mismatch produced all three reported symptoms at once - an empty log
(nothing was scanned), no rows, and a gated-off Run.

## A collected list is index 3 of any run-tuple arity

`processing.run` returns **4, 5 or 6** elements (`processing.py:617-622`: `+sr`, `+burst_map`,
or both). Unwrapping only the 4-tuple let a 5-tuple fall through to `list(out)`, so the caller
unpacked the *tuple's first element* - the live
`not enough values to unpack (expected 3, got 0)`. `collected()` now takes `out[3]` for any
tuple of length >= 4 and raises `ScanShapeError` on a row that is not a triple, so a future
shape change is loud instead of a mystery unpack error two frames away.

## A cruise directory is a parent, even with one anchor

`scan_probe.is_parent_dir` ports `tcm_gui/worker.py:174-198` verbatim: a directory whose own
name is not `_raw` and which resolves to anchors is a **parent**, *even when there is exactly
one*. Keying on "> 1" instead made `...\260711_Pionerskiy@i` compose against the cruise folder,
where there are no probes, and return 0 rows.

The rule is **identity, not a count**, so a single anchor is a redirection rather than a
choice: the workbench auto-picks it and rescans, matching Tk's `_on_scan_list`. A picker with
one option over an empty table is not a decision. A file is never a parent - a single data
file scans perfectly well, and a picker there would hide a working scan behind an extra click.

## The language flag is one MenuButton

`pn.widgets.MenuButton` *is* "a button that opens a list on click", so it is used rather than
imitated. The two earlier attempts were worse in ways a test could not see: a `Select`
restyled with CSS can never remove the browser's own option list, and a `Column` of a Button
plus a hidden `Select` needed **two** clicks and painted a `description` tooltip that read
as a stray panel appearing under the flag. `MenuButton` has no `description` param at all,
and its dropdown is the browser's own.

Panel is the right tool here - just the right *widget*. A control that already exists should be
used, not rebuilt from a Column and a boolean.

The face is repainted from a `clicked` watcher - and the watcher must read
`event.new`: `param.watch` hands the callback an **Event**, and passing that straight to
`flag_of` falls through to the *first* flag, so the button silently froze on one language
while the list kept working. A test that asserts a single expected value can be satisfied by
that fallback, so the test walks **every** language in turn.


## The page carries no hand-written WebSocket wrapper

It did, and it **blanked the workbench**. `new Native.apply(null, arguments)` parses as
`new (Native.apply)(...)` - it calls `.apply` *as a constructor* - so the first socket
BokehJS opened threw `TypeError: Native.apply is not a constructor`. Reproduced in node, not
reasoned about; the served page carried the wrapper and the session never rendered.

`Reflect.construct(Native, arguments)` does construct correctly, but replacing a browser
global also drops its statics (`WebSocket.OPEN` and friends), which is how libraries test
`readyState`. So the wrapper was **removed rather than fixed**: the no-traceback requirement is
met by the middleware alone, and a monkeypatch of a global had no test that could have caught
this - only a real JS engine could, which is the lesson.

## Clear is enabled only while there is something to clear

`log_view.sync_clear` owns the invariant and `push`/`clear` both call it, so the button cannot
drift out of step with the tail. The reported session showed "clear log" over an already-empty
log: a button that clears nothing is chrome pretending to be a control.


## A fresh session opens on an instrument that works here

`available()` is sorted, so the picker defaulted to `ctd` - the one instrument whose
optional backend (`ctd2odv`) may not be installed. Every clean start of the workbench
therefore began by failing before the user had done anything. `registry.default_name()`
prefers `PREFERRED = "tcm"`, the instrument whose own kernel lives in this repo; the rest
stay one click away.

## An unavailable backend is logged as one line, not a stack trace

`mult.errors.ExpectedUnavailable` marks a *documented gap* - a missing optional backend, a
plugin capability not reached yet - as distinct from a bug. `Shell._run_job` logs those
with `lf.warning` and still hands the pane a `job_error`; everything else keeps
`lf.exception` and its traceback. Verified against the real failure:

    WARNING scan unavailable: ctd2odv is not installed, so CTD support is unavailable...

against the 30-line traceback the same condition used to print. The subclasses keep their own
base (`ImportError`, `NotImplementedError`), so callers already catching those still work.


## One failure is reported once, in one place

A failed job was reported three times: `_run_job` logged it, `_on_result` logged it again,
and both the preview plot and the calibration pane rendered it. Two of those were also *wrong*
- a scan failure is not a preview failure and not a fit failure, so those panes were claiming an
error that had nothing to do with them.

`Shell._run_job` owns the log line; the app's `job_error` branch owns the status line and
nothing else. The log is history, the status line is the current state, and a pane shows only
failures of its own kind.

## A path the pipeline rejected is input feedback, not a crash

`tcm.cli` raises `FileNotFoundError` to say "that is not a data directory", and the reported
session printed a ten-line traceback for it. `FileNotFoundError` joins `ExpectedUnavailable`
in the worker's one-line branch: the message *is* the feedback, and a stack trace tells the user
nothing they can act on. Everything else still gets `lf.exception` and its traceback.


## The path field is read live, not at its last commit

`pn.widgets.TextInput` commits `value` only on Enter/blur, so typing a data path and
clicking **Scan** handed the button callback an *empty* value. `processing.run` then read
`./` - the working directory - and `tcm.cli` correctly rejected it, so the reported error
named the **code project** instead of the cruise the user had typed. `value_input` is
updated per keystroke and is the truth.

`path_bar.effective(text)` is the single definition, and `PathBar.effective()` is the only
thing a host action may read: Scan, Run, the log root, the journal reader and the stage
segment all go through it. Reading `bar.text.value` anywhere else reintroduces the race.

## A test that hardcodes a label only passes in English

This machine runs a Russian locale, so `i18n.label` returns `"Каталог (сканирование и
обработка)"`. A test looking for `w.label == "Directory"` passes in CI and fails in the
user's hands - which is how the path-field test nearly shipped broken a second time. Tests
resolve labels through `i18n.label(i18n.detect(), key)`, never through literals.


## The startup banner names the build

A server started before a fix is indistinguishable from a new bug: the reported
`Not a data directory` error was re-tested against a process launched 15 minutes before the
fix landed. `mult.__main__.banner()` prints the source mtimes of the four files that decide
what a scan sends to the pipeline, plus the instrument list and the default, once at startup::

    mult workbench: .../src/mult | build app.py=2026-09-27 22:49 UTC path_bar.py=... |
    instruments ['ctd', 'tcm'] | default tcm

"Is my server current?" is then a line in the log rather than an inference from timestamps
scattered across a bug report.


## A caption is a watched attribute, not a bound expression

Clicking the flag repainted the flag and nothing else. The cause was mundane - every caption
was built as `i18n.label(i18n.detect(), key)`, so `detect()` ran once at build time and a
frozen string went into each widget.

The fix that looks right is wrong, and that is the part worth recording:
`Button(label=pn.bind(...))` **is not reactive**. Panel resolves the bound expression while
setting the parameter, so `button.label` is a plain `str` and a later language change moves
nothing - verified rather than assumed: `callable(button.label)` is `False` after
construction. Only a *pane-returning* bind stays live, which cannot carry a button caption.
A test pins the trap so it is not rediscovered as a feature.

So reactivity for a plain attribute is an explicit watch on the flag's `clicked`, and the
initial write belongs to it - a caption must read correctly before anyone clicks. A locale
therefore travels as a handle ([`i18n.Loc`](../project_developer_guide/config_tree.md#every-caption-is-a-watched-attribute))
rather than a language, with one door into reactivity, so "which param is watched" has one
answer. The cost is that a surface whose caption is a plain string in a private list (a
`pn.Tabs` name) cannot be watched at all, and the host rebuilds it instead of pretending.

## A caption is a key, not a string

A literal in a builder is the defect this entry exists to prevent. Two shapes of it shipped
and both were reported by hand as *"the flag changes but the labels do not"*:

- i18n.label(i18n.detect(), key) — detect() reads the machine locale **once**, so the
  caption is frozen for the session no matter what the user picks.
- a bare label="Draw channel" — never localised at all, in any language.

The cure is i18n.Loc, a handle that carries the *locale* rather than a language, with
pply as the single door into reactivity. Two builder shapes still defeated it, and both are
now load-bearing knowledge:

- **A Bokeh legend label is neither a renderer nor a glyph property.** It is a LegendItem
  the figure creates in call order, addressed as igure.legend[0].items[i]. Passing equal
  initial labels makes Bokeh *merge* the items, collapsing two lines into one entry, so the
  labels must differ and zip(..., strict=True) is what turns that into an error.
- **A pane built without the workbench's Loc is detached** and resolves once. Threading the
  handle is the host's job; a builder defaulting to i18n.Loc() is correct for headless tests
  and wrong for composition.

The recipe is [adding a control](adding_a_control.md). What makes it hold is
	est_no_caption_in_the_layout_is_frozen_in_the_language_it_was_built_in: it sweeps the
composed pane rather than keeping a hand-written list of captions that must follow the flag,
because such a list rots exactly the way the bug did.

## The browser answers with the directory it is showing

panel.widgets.FileSelector treats its address field as a *navigation*: typing a path there
sets directory and leaves alue empty. So join_pick(files.value) returned "", and an
empty path is not a path — Path("") resolves against the process working directory, which
for the workbench is the code project, and the pipeline rejected it with *"Not a data
directory: … is inside the code project"*, blaming ind_dir_raw_absolute for a path the user
never typed. The fix is picked_path(value, directory): the selection when there is one, the
browsed directory otherwise.

A central if not value: return guard in _commit was written, then removed: mutating it
away changed no test, because picked_path and both watchers already hold that invariant at
their own boundary. The invariant is pinned by a test instead of a redundant branch.

## An instrument returns the shell's own rows, and a ScanList is a value

The TCM instrument is a pass-through: scan returns mult.shell.scan(path) untouched.
Two shapes come back and both are legitimate - list[Candidate] when the path *is* the
anchor, and ScanList when it is a parent directory that resolves to _raw anchors.

A wrapper that normalised the result once turned each shape into a crash. Rebuilding rows as
{"stem": ..., "pcid": ...} dicts was invisible until the panes read 
.pcid/
.get()/

eplace(r, ...) off them, and iterating a ScanList is
TypeError: 'ScanList' object is not iterable - the live failure when a cruise directory
was entered by hand.

Why: the app already understands both shapes, and it is the only consumer. A second
representation in between can only disagree with it. Why it survived: the scan test stubbed
call_in_raw_dir and therefore never produced a ScanList or a real row, so the wrapper was
tested only on the one path it already handled. What the test does now: drive the real
pipeline on a real cruise directory holding _raw, so both shapes are exercised through the
call the app actually makes.

## A dead tick that reports itself as running

`pn.state.add_periodic_callback` under marimo sets `running = True` and creates nothing: the cell
thread has no `curdoc`, no server thread and no asyncio loop, so all three branches of
`PeriodicCallback.start()` are unavailable and the failure is silent. Measured in a real
kernel — `cb._cb is None`, `cb.running is True`, 0 hits.

The damage was total and looked cosmetic. `views.session_tick` is the only thing that drains
`result_queue`, so a scan finished in the worker and its outcome was never rendered: no rows in
the rail, no log lines, no preview, a Run that stayed disabled. Everything the user could see
was drawn correctly, which is why the report was "nothing happened" rather than an error.

`views._panel_started` reads `_cb is not None` — the one signal that distinguishes *scheduled*
from *not* — and `poll_session` falls back to a daemon thread when it is absent. `running`
cannot be used for this: it is `True` in the broken case. The fallback is sound because
marimo''s bridge pushes through a lock-guarded `Stream.write` with no loop involved, and the two
clocks are mutually exclusive so no result is dispatched twice.

That helper is the seam: it is the only place that judges whether the host gave Panel a working
clock, so a future host with a different answer is one function, not a sweep through
`poll_session`.

## Pause is a control, so it is only live while there is something to pause

`build_pause_button` used to hand back an always-enabled button. With the tick dead the
workbench presented a clickable Pause, a populated log pane and a live-looking path field while
draining nothing — controls that all asserted a running session that did not exist. Reported
together with the dead tick, and it was the visible half of the same failure.

`views.sync_pause` derives `disabled` from `Shell.busy` and the label from the gate itself, and
the tick calls it. One predicate over state the workbench already owns, so there is no second
thing to keep in step: nothing can be running and unpausable, and nothing idle can be paused.
`_busy_seen` in `app.py` turns the same edge into a status line, so "nothing happened" becomes
`Scanning… <path>` and then the outcome.

## marimo is the only host, and the panel host is gone

A second host is not a fallback, it is a second code path. Three things settled it, none of them
a preference:

- **It never protected anything.** The session tick broke under marimo — silently, while
  `running` still read `True` — and `/app` sat unused the whole time. A fallback nobody exercises
  is not insurance, it is a path that rots.
- **It carried a defect marimo does not have.** `bokeh_fastapi` mints a 300 s session token and
  raises a stack trace on an aged one; the lifetime is a hardcoded constant in both
  `bokeh_fastapi` and Panel's own `pn.serve`, with no knob. The middleware, the `/session-expired`
  page and the injected `WebSocket` wrapper were all built for it, and the wrapper broke the page
  outright (`new Native.apply(null, arguments)` parses as `new (Native.apply)(...)`). Two of the
  three were treating a symptom the host owned.
- **Every later change would need verifying twice,** against two runtimes, with only one of them
  getting a browser.

So `create_app`, `SessionExpiryMiddleware`, `LazyExplore`, `explore_notebook`, `__main__.serve` and
`--host-kind` are deleted, along with `bokeh-fastapi`, `fastapi` and `uvicorn` from the feature —
the latter two now arrive with marimo, which requires uvicorn itself. `fastapi`/`uvicorn` were
never imported by `mult`; the panel host was the only reason to declare them.

`test_app.test_there_is_exactly_one_host` is the guard, on both the names and the dependency. A
comment where the session-expiry tests stood records why the class of problem left with the host,
so the reasoning survives the code that answered it.

What the cut *did* surface: the workbench notebook is now a runtime input of the frozen build,
not a dev artifact. The spec shipped `notebooks/explore.py` by name and would have shipped an exe
with no host at all. It now collects `notebooks/*.py` by directory, and the spec test pins the
rule rather than a filename.

## The run-YAML directory comes from the pipeline, not from a second guess

`Shell.run_yaml_path` used `paths.find_dir_raw_absolute(trigger)`. Measured on a real cruise,
that answers the **cruise** directory for a cruise trigger, so Run targeted
``…/260711_Pionerskiy@i/cfg_proc/run/(…).yaml`` while every real config lives in
``…/260711_Pionerskiy@i/_raw/cfg_proc/run/``. `processing.run` reaches the right one through
`anchors.collect_anchors` + `anchors.merge_existed_cfgs`, so this now calls the **same pair**
rather than re-deriving the rule — the second rule was the bug. A trigger that resolves to
several anchors raises, as the pipeline does, instead of silently picking one.

The path field follows from this: after a scan it is retargeted to the resolved anchor, because
the text the user typed is not what is read. Reported as "the path was not updated to _raw".

## A clean entry is never written, and an empty path is refused

`group_for_write` skipped on `not dirty and file_exists`, so a **clean** entry with no device
file fell through to the writer as the key `("", "")`. `Path("").suffix` is `""`, and
`meta_finder` reported `Unsupported file format: .` — behind a 40-line traceback, on Run, for
every probe the user had not clicked. Reproduced against the real cruise before fixing.

Two exclusions now, and the second is defence in depth: a clean entry is skipped outright, and
an entry with no resolved path is skipped with a warning. `write_metadata` refuses an empty
file name rather than handing it to the library. The test that encoded the old behaviour was
rewritten, because its *intent* — create a missing device file — is still right and is now
expressed through `dirty`, which is what "autofilled from an absent file" actually sets.

## The rail goes into a container, because the layout captured it

`pn.Row(rail[0], …)` captures whatever column existed at compose time, and `_rebuild_rail`
assigned a *new* one. So two probes could scan and the rail stayed empty — no tabs, which read
as "the workbench cannot find its configurations". `tab_holder` already had to be mutated for
the same reason; the rail now uses a `rail_holder` with the fixed width, and the rail column
scrolls inside it.

## One button for the whole lifecycle, and chrome that does not scroll

- **Run / Pause / Resume in one button.** A Pause that is clickable before anything runs is a
  control that lies, and a Run that stays live mid-run invites a second job the worker
  refuses. `views.build_run_button` derives the label, the colour and `disabled` from one
  predicate, and the tick re-derives them — so they cannot disagree. The separate Pause button
  is gone.
- **The status line is out of the flow.** It was the last row of the column, so it scrolled
  away with the panes; a status you have to scroll to is not a status line. It is now a
  sibling of the flow with `position: fixed` at the viewport bottom, above the omarchy bar.
  `status_bar` no longer owns a position — the host does, which is why the two placements live
  together in `i18n` next to the flag's.
- **The flag sits below the host's top-right controls**, not beside them. omarchy and marimo
  both own that band; the offset is in `rem` so it tracks the host's chrome rather than a pixel
  guess.

## Recent paths survive a restart, and the suite cannot touch yours

Persisted to `%LOCALAPPDATA%/mult-workbench/recent_paths.json` (JSON, inspectable, deletable),
written on every commit. Two things it forced:

- **`Select` defaults to its first option.** A loaded history therefore *selected* a real
  directory at compose time and fired a scan for it. The list is now built with `value=None`:
  the list is a picker, the text field is the state.
- **The recents write echoes back through the `Select`'s own watcher**, and Panel re-validates
  `value` when `options` changes — *after* `_commit` returns, so a re-entrancy flag is already
  down and the same path was published twice. The echo is now named (`auto_written`) and
  identified rather than merely blocked.
- `MULT_STATE_DIR` redirects the file, and the suite sets it in `conftest.py`: without it a
  passing test run fills a real user's history with `pytest-of-…` directories. It had already
  done so here; the polluted file was deleted.

## The GUI console noise is the debugger, not the workbench

Reported as: the run completes, but the marimo kernel console fills with
`--- Logging error ---` and `OSError: [WinError 1]`.

Both parts are outside this module, and both are confirmed rather than assumed:

- `logging.Handler.emit` writes to the stream it was constructed with. Under the VS Code
  debugger that stream is `debugpy`'s `pydevd_io` redirect, whose `write` reaches a handle the
  spawned marimo kernel no longer owns — hence `WinError 1` on a *log write*, with the log
  record itself never rendered. Nothing in `mult` (or in `utils.log_init`) installs or
  replaces a stream handler, and the same runs started without the debugger produce **zero**
  logging errors. The fix is to run `pixi run -e mult python -m mult` from a plain terminal,
  not to change code.
- `BokehUserWarning: reference already known 'p1322'` is emitted by bokeh's **decoder**
  (`core/serialization.py:700`) when a patch it is deserialising names a reference the
  document already holds. It comes from the browser→server direction, so it is a consequence
  of the same debugpy bridge re-sending state. The workbench tree was checked for the usual
  cause — the same `Viewable` reachable from two parents, which would make bokeh serialise one
  model twice — and there are **none**, and rendering the tree into a fresh `Document` warns
  about nothing.

One thing here *was* mine: `run_yaml_path` ran twice per Run, once in `start_run` to report the
target and again in the worker. That doubled every anchor-lookup log line, so each message
appeared twice — which reads as "the error repeats". The caller resolves it now and passes the
result down, and the test asserts the worker reuses it.

## Hover is JavaScript, because Panel has no hover

`status_bar` attaches a `CustomJS` to the line's *rendered* Bokeh model, and the line itself is
now a `ReactiveHTML` component so Panel installs that script per document. Three things were
measured rather than assumed: Panel builds a fresh model per
`get_root()`, so a compose-time registration is discarded; `Tabulator` exposes no hover event at
all (`[n for n in dir(t) if "hover" in n]` is empty); and `mouseenter` is not reachable through
any Panel widget API. Hover text is presentation, so it stays in the browser — routing every
pointer move through the marimo comm would flood it for something the page already knows.

## The line has two owners, and hover wins

`state.hint` keeps a server repaint *under* a live hint and restores it on leave. This is
`tcm_gui`'s `_any_hovering` (poll messages do not clobber a hover) ported to the one mechanism
available here. Without it the 300 ms tick would take the line back three times a second, and a
status you cannot read is worse than none.

It was originally enforced by a `MutationObserver`, and that is worth recording because it was a
**real renderer spin, not a cosmetic one**: the observer had to notice a server write to the
line's DOM, and Chrome re-fires an observer even when the `innerHTML` it re-observes is
byte-identical (measured: 50 firings in 400 ms). Repainting unconditionally therefore made the
observer feed itself — `paint()` writes, the observer fires, `paint()` writes — and the page
froze while the line appeared never to update, which reads exactly like "hover does nothing".
The guard compared against the last text the line was painted *with*; the whole mechanism is
gone now that a server write is a parameter change rather than a DOM mutation.

## Markdown is rendered in the browser, by the renderer already shipped

The status line and its hints are Markdown **source**; Python escapes it and the browser renders
it with `marked.js`, loaded from the file `tcm_gui/browser/server.py` already serves
(`status_bar.marked_src`). A Python renderer for the status line was written first and deleted:
`tcm_gui` renders Markdown in three places already — `md_label` into `Text` tags, the doc browser
in JavaScript — and the browser one is the right one to reuse, not the one to re-derive.

The lesson recorded here because it cost the detour: grepping `*.py` for `<strong>` answered
"does an HTML renderer exist?" with a confident **no**, because the answer was in
`tcm_gui/browser/web/viewer.js`. Read the directory before concluding a capability is missing.

## The hover listener is delegated, and installed by the component

Two measurements decided this shape, and both contradict the obvious implementation.

**Per-widget callbacks do not scale.** The stage tree is rebuilt as the pipeline runs, so a
callback bound to a node at mount is bound to a node that will be replaced. One delegated
listener on `document.body` answers for *any* hinted node, present or later, because delegation
re-checks the DOM on each event instead of holding a reference. A hint source only has to carry
`mult-hint-<key>`; nothing has to find it and bind to it.

**`composedPath()`, not `target`.** Bokeh 3.x renders every widget into its own shadow root, and
shadow retargeting rewrites `event.target` to the shadow *host*. `target.closest(...)` therefore
cannot see the control the pointer is on, while `composedPath()` is retargeting-immune and
crosses the boundary as it really is.

**The install is a component lifecycle callback, not a poked property.** The earlier version
registered a `CustomJS` on `change:tags` and assigned `tags` from the session tick
(`fire_hover`), re-armed on a cadence. It installed on the **first** browser window only:
measured against one session with three pages, `__multHoverInstalled` was true on the first and
never set on the others, before and after the cadence was added. A poke needs a property
*assignment*, and a second window receives a model that already holds the poked value — so no
`change:` event is ever raised there. Panel's `ReactiveHTML` runs a component's `render` script
on view attach, and Bokeh builds a view per document, so shipping the script *with the model*
installs it in every window with nothing to poke. Cadence, retries and the deep shadow-root
search all went away with it.

The renderer is still resolved lazily inside a `try`. It used to be the first statement, and
44 kB of `new Function` in front of the listener registrations meant a single blocked `eval`
aborted the install silently — the line showed its idle default forever and nothing was logged.

The script is **executed** in the tests (`node` against a stub DOM), not string-matched. That is
the lesson: every earlier check on it asserted that the *text* was shaped correctly, and a script
that never runs passes all of them. The stub reproduces Panel's calling convention exactly — the
template element arrives as a positional argument, the fields as `data`, `state` persists across
calls — because an earlier stub *invented* an `args` object the browser never provides, and that
one generosity green-lit the exact bug the stub was written to catch. Node tests skip when it is
absent.

## Three status channels, because `tcm_gui` has three

The single `Status` line took hover text, scan state, run state and errors. That is the whole
reason the line showed a current state where a field's help belonged: the 300 ms tick and the
pointer were writing the same string. `tcm_gui` splits them in `app/__init__.py` §2 and writes
them in `app/engine.py::_poll_progress` — hover (`_status_lbl`), overall (`_overall_lbl` +
`progress_overall`), stage (`_prog_stage`/`_prog_stage_text` + `progress_stage`). `mult` now has
the same three, over the same `Runtime` fields, with hover confined to hover.

Read the reference implementation before collapsing or merging a channel: the three exist because
each has a different writer and a different lifetime, not for layout reasons.

## One control for the directory and its history

`tcm_gui`'s `NumberedPathDropdown` is one widget. `mult` had a `TextInput` plus a recents
`Select`, and that second widget kept a value the user never chose, needed an echo guard, and
needed a re-entrancy flag because its watcher fired *after* `_commit` returned. An
`AutocompleteInput` over the same list removes the widget, the flag, the guard and the
`discard_events` calls together — the complexity was a symptom of the split, not a hazard in it.