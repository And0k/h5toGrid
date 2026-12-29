# GUI Progress Plumbing

Companion pages: [GUI Architecture](architecture.md) · [GUI Internals](_index.md).

Three layers: per-config fills on the rail, the formatted hierarchy in
`_overall_lbl`, and the collapsible stage row — all driven by snapshots read
every 300 ms in `App._poll_progress`.  The search-path caption `_path_lbl`
carries the overall percentage and terminal state (`0. Run|Scan|Done`) and
wears the corresponding rail colour (`TabRail` run fill while busy, done fill
for the terminal caption), with its tooltip reading `Overall progress` while
it shows progress instead of the path-field edit hint.

## Per-config fills — `ProgressBank` → `TabRail`

`ProgressBank` tracks each config's processing state (pending → running → done
/error) with stage-weighted fractional progress.  Stage weights are defined in
`progress_bank.WEIGHTS` (Processing dominates at 60%).  `canon_stage()` maps
free-form `stage_desc` text to canonical stages by 4-letter prefix.

Feeding:
- `cli.process_loading_yaml` calls `progress_bridge.set_cfg(stem)` per config
  so subsequent `stage_desc` / `GuiTqdm` ticks land in the correct bank cell.
- `stage_desc(desc)` (called at each processing phase boundary) updates only
  the bank boundary: `bank.stage_start(current_cfg, canon_stage(desc))`.
  The full state line is owned by `tcm.stage_ctx` and published immediately
  on every `set_stage` / `set_sublevel` (never overwritten by the bridge).
- `GuiTqdm.update(n)` calls `bank.inner(current_cfg, n, total)` alongside
  `progress_stage.set`.

Rendering: `App._poll_progress` reads `bank.snapshot_all()` →
`rail.set_state(cfg, state, frac)` per config.  During Run the path-caption
percentage is the mean of those rail fractions (`_rail_pct`), divided by the
filtered `n_cfgs` from `progress_overall.total // 100`; a config skipped by
`process_loading_yaml` stays pending at 0 and therefore does not enlarge the
denominator.  The path caption shows exactly one **global state** at a time
(`App._path_caption`), and `_put_path` only runs while Scan or Run is active:

| State | Caption |
|---|---|
| idle | `path_lbl.text` ⇒ “Search path” |
| Scan, probe known | `Scan: Probe {id}/{n}` |
| Scan, no probe yet | `Scan: {pct}%` |
| Scan end | `Scan: done` (kept until another global state) |
| Run | `Probe {id}: {pct}%` (`Probe: {pct}%` before an id is known) |
| Run end | `Processing: done` |

The grammar is `{stage}: {progress}`: the stage is never shown alone, the
progress is never shown alone, and `100%` is always replaced by the localized
`done` marker (`str*.yaml`).  During Scan `_overall_lbl` stays
`scan_stage.scan` (“Search/generation of configurations…”) — it is the global
state line and never carries sub-stage detail.  A durable repair is a
sub-stage: it runs inside the probe scope, publishes `stage.file_repair`
progress through the probe sink, and the stage caption names the file
(`stage.file_repair_file`, via `probe_sections`' `rt.probe_file`) plus its
chunk counter — so neither caption falls back to the stale generating stage.
The path caption keeps the same global Scan state during the repair, but a
repair clamps it below 100 so it can never paint the `done` marker; the stage
bar carries the repair chunk counter.

### Terminal states are final

`stage_start` only acts on `pending`/`running`
cells.  Post-loop phases (h5 `combine`) still carry the last config's
attribution — without the guard their `stage_desc` would flip a `done` cell
back to `running` (fill regresses ~1.0 → 0.8), stalling the last config's
bar below 100% (`finish` already ran per-config and never repeats).
`run()` additionally detaches attribution via `progress_bridge.set_cfg(None)`
before combine (see [CLI Internals](../CLI.md) — Combine
attribution detach).

## Stage-level overlay — `progress_stage` + `GuiTqdm`

Per-item progress via `GuiTqdm` — a tqdm replacement that routes
`(n, total, desc)` to `progress_stage` (read by `App._poll_progress`).  The
bar shows the current substage chunk; its unfilled trough is the planned but
not yet done part and uses the warning colour, while `_prog_stage_text` mirrors
the bar's sub-stage name (a surfaced error takes precedence); the
human-readable hierarchy stays in `_overall_lbl`.  Long or interruptible
substeps live here: plot paging shows “Рисую по TXT/NC/TSV…” (`plot.drawing_by`,
the file kind the source selector reads), and a blocking
file repair shows its `Chunk {n}/{total}` block counter (2000-line granularity,
`stage.file_repair_chunk`).  The text is cleared when the operation ends.

### Plot activity

Plot activity uses a non-probe section (`stage_ctx.section("Plot")`): records render
`[# Plot]`, `[## Plot›Load]`, `[### Plot›Load›Chunk]`, but `journal.parse_prefix` ignores any
prefix that does not start with `Probe `, so these never enter the probe tree.  A bare section
publishes no stage-bar slot (`stage_ctx.set_sublevel` only publishes inside a pipeline stage),
so a plot sublevel cannot overwrite the “Рисую…” caption.  A plot load starts with an
indeterminate sweep (`StageProgress.start_indeterminate`) because a filtered read covers an
unknown number of file chunks; once a partial page arrives, `_plot_chunk_progress` turns the
same sampled-line estimate the stage tree uses (`estimate_n_chunks`/`planned_chunks_*` over
`RowTimeMap`) into a `chunks done / chunks planned` fraction and `AppPlotMixin._on_plot_progress`
replaces the sweep with it.  Chunk previews are cumulative, so one poll applies only the newest
queued one.  When paging ends, `AppPlotMixin._on_plot_loading(False)` stops the sweep, releases
the stage bar and clears `_prog_stage_text`; the caption must not persist until the next
interaction.  The claim also self-heals: while the bar sweeps, `_watch_plot_stage` re-checks every
2 s that some sheet is really loading (`_plot_loading`/`_plot_output_loading`) and drops a
plot-owned bar with no load behind it (a lost release used to keep the caption and the sweep on
forever across tab switches); destroying the canvas cancels in-flight base/output loads first.  Several sheets may claim at once: the bar keeps the FIRST claim's caption (_plot_stage_shown) while _plot_stage_text tracks the newest, and the final release clears by what is shown - comparing against the newest claim's text orphaned the visible caption.  The final release clears every caption claimed since the previous one and re-syncs the label from the bar's desc: the 300 ms poll re-prints the bar's desc, so a leftover caption would otherwise renew itself forever.

Two code paths activate `GuiTqdm`:
- **Binning loop** (`physical.py`): `get_tqdm_class() or tqdm` — iterates bins,
  updating `progress_stage` per bin. GUI active → `GuiTqdm`, CLI → terminal tqdm.
- **Dask NC write** (`processing.py`): `TqdmCallback(tqdm_class=GuiTqdm)` —
  task-level progress during `.compute()` on dask arrays.

`physical.py` and `io.py` import `get_tqdm_class` with `try/except ImportError`
fallback (same pattern as `processing.py`'s `progress_bridge` import).

## Stage tree and log navigation

### Shared plan resolver

`tcm.plan.resolve(cfg)` derives
`logical_stages` (raw/coefs/proc/write), `write_subplan` (NC/TSV/combine),
and `tick_stages` (one NC per `processing.binning.dt_bins` entry, one TSV per bin at/above
`processing.binning.dt_bins_min_save_text`). `processing.py` drives ticks from the same resolver,
so the tree and the progress bar cannot drift.

### Header cycling

Clicking the stage tree header (config name) cycles the
visible tree to the next config tab in circular order via
`App._cycle_stage_tree_config`; the active tab is left untouched. The tree
width now keeps room for the header and the nested `Time correction` row.

### Anchor and trigger

`App._stage_tree_anchor()` resolves the active page's
tksheet (`ConfigSheet.sh`); `_place_stage_tree` pins the tree to its top-left
corner and lifts it above the sheet. When no page is resolvable it falls back
to the log's top-left.

`App._stage_tree_trigger_rects()` unions the rail's
**full-height** progress column with the Run/Pause button bbox. Motion over any
trigger arms the same 600 ms delayed show; a visible tree stays while the
pointer is on any trigger or anywhere on the tree widget itself, and hides
only after leaving both — the gap between the rail and the tree is off-region.
Motion over the plot canvas is forwarded through its pre-widget hover tag
(`AppPlotMixin._bind_plot_hover`), because the canvas handler returns `"break"`;
the tree therefore also hides when the pointer moves onto the graph.

### Progress segments name their config

`_rail_progress_tab_at_screen` maps
the pointer's y to the tab whose progress segment it is in. A progress hover
therefore targets that config: a hidden tree waits for the usual 600 ms show,
while a visible tree swaps to the hovered segment immediately. Moving off the
bar to Run/Pause clears the target and restores the selected/running plan.

### Tab click, not tab hover

The tab column never triggers the tree on hover;
only the progress column and Run/Pause do. Clicking a tab while the tree is
visible remaps it to that tab's plan (outside Run/Scan) and restarts its
auto-hide timer (`_arm_stage_tree_hide`). A hidden tree is left untouched; the
next progress-column hover resolves the selected tab's plan from `_current`.

### Log debug filter

DEBUG records are always inserted, but every chunk of a
debug row (timestamp, function, message/traceback) carries the `debug` tag and
`elide=True` starts hidden.  Independently of that toggle the latest DEBUG line
is mirrored to `_status_lbl`, throttled to one replacement per second — see
[GUI Status Bar and Layout](layout.md#status-bar-text--one-shot-clear-signal). The **Debug** checkbox is a child of `LogText`
placed at the log's top-right corner, shifted down with Run by
`_run_overlay_drop`; the same 600 ms delayed motion rules show it only while
the pointer is in that hot corner or on the checkbox. The
right-click menu exposes the same toggle plus the working `<<SelectAll>>`
and `<<Copy>>` virtual events, **Save to file…** (label becomes **Save
selection to file…** when the right click lands inside the selection) and
**Clear**. Paste, Cut,
Undo and Redo are not offered: the log is a disabled `Text` that never takes
focus, so Tk drops those edits (Cut only copied). Save writes Markdown
through `LogText.to_markdown(selection=…)` (links kept, see
[Architecture](architecture.md#log_bridgepy)) into
`{anchor}/cfg_proc/log/{yyyy-mm-dd_HH-MM}{scan|run}{-sel}.md` by default;
Clear is the existing `_clear_log` (queue flush + widget + stage index
reset). Toggling only flips `elide`, so restored sections and stage-log
indices survive, but the consumers now differ: copy skips elided spans
(`_rtf_clipboard.segments` default `include_elided=False`, so hidden DEBUG
never reaches the clipboard in any format), while the file export keeps the
complete buffer (`include_elided=True`).

### Selection

Live boundaries (`enter_stage` / `enter_sublevel`) select the
processing row without firing the click-navigation callback, so Run visibly
tracks the current node. The `Stage.Treeview` style maps only the selected
background to `STAGE_CURRENT_BG` (tksheet selected-header tint, themed dark
too) and leaves the selected foreground unmapped, so warning/error/done tag
colours stay visible while a row is selected.

### Restore union

`StageTree.apply_snap(ps, ended, plan, write_subs, active)`
pre-creates the current plan (pending, normal foreground) and unions it with
every stage/sublevel in the journal. History-only rows get the gray `disabled`
tag and a reason (`nc`/`tsv`/`combine`/`write`/`stage`) but remain clickable;
WARNING/ERROR escalation still overrides the gray. `Combine` stays a child of
the logical `Write` stage. `journal.Reader` opens the parent stage named by a
sublevel mark even without a preceding `## Write` (NC/TSV ticks), so restored
passes never surface as disabled `Proc.NC`/`Proc.TSV` rows.

### Planned denominators

`StageTree.reset(..., sub_totals=...)` receives
`Binning raw`/`Velocity`/`Pressure`/`NC`/`TSV` counts from `tcm.plan.OutputPlan`
(the stage sequence they belong to is in
[Processing Guide §Pipeline stages](../../user_guide/processing.md#pipeline-stages));
a plan-ready pending row renders `0/T` before the first progress record
(`Binning raw 0/5`, `Velocity 0/5`, `Pressure 0/5`, `NC 0/5`, `TSV 0/4`).
Uncounted rows stay clean.  The `proc` subplan is config-derived: `Binning raw`
is omitted when no positive bin is at/below `processing.binning.dt_min_binning_proc`.
`Combine` is omitted from the plan when a Run has one distinct probe (the
run-level combine never fires).

### Live counters

`progress_chunk` is a stage-owned channel separate from
`progress_stage` (which tqdm/dask task bars overwrite).  Fast sublevel boundaries
also carry `stage_chunk=(n, total)` on their log record, so a kernel that
finishes before the 300 ms poll cannot lose its index. `StageTree.set_live_progress`
matches the leaf to its current-stage row (falling back to the live row), so
`Binning raw 3/5` counts only raw-binned bins; `Velocity`/`Pressure` own one
pass per output dataset, and `NC`/`TSV` rows show their per-bin saving chunk.

Counters are 1-based
pass numbers; the denominator is clamped to the index during Run and a
finished complete pass renders the index only (`Binning raw 5`). A stage
`done` marker is authoritative: `_complete_counts` sets every planned counted
child to its total even when the 300 ms poll missed passes or a probe was
cached before its own marker; error/disabled rows stay untouched. `apply_snap`
runs the same completion for every stage with a journal `done` marker, so a
probe cached at `2/5` or `4/5` during Run follow restores as `5` instead of
keeping the last polled index.

Counts survive row completion and per-probe tab
switches: `StageTree` caches them by pcid and `reset(..., preserve_counts=True)`
reloads the active probe's cache. Only a fresh Run
(`preserve_counts=False`) clears the live counters and the probe's cache.

The `Raw` hover string explains that the index counts merged CSV chunks; NC/HDF5
loads show no chunk counter because they load in one pass.  `stage_ctx.set_work`
publishes `(0,total,"load")` on `progress_chunk`; `StageTree.set_live_progress`
maps that owning-stage descriptor to the Raw stage's chunk counter
(and `finish_stage("load", …)` lands its terminal count there too).  Scan's
`load_work` seeds the same counter with `0/N` before Run, so the chunk
counter appears on `Raw` immediately and never duplicates.
Journal replay keeps that seeded `0/N` even when the restored Raw stage already
has a `done` marker but no stored chunk count.

`finalize_work()` republishes the clamped `N/N` even when the estimate already
matched, and the Raw `done` marker carries the same count so the last chunk is
visible before the next stage replaces `progress_chunk`.

### No reload on hide/show

`_stage_tree_source` marks the widget as `live`
(Run plan/follow) or `restore` (journal replay). `_show_stage_tree` and a
non-Run tab pick keep the widget when its pcid and plan already match, so
hiding and re-showing the tree after a Run preserves the finished colours and
counters instead of replaying the journal. A different tab or a changed plan
still restores.

### Run follow

Pressing Run replaces the tree with the current tab's plan
(`_point_stage_tree(fresh=True)`) and suppresses journal replay for the whole
Run: hovering or switching tabs must not paint old done colours onto a config
that is about to be reprocessed. Each queue record carries `rec.cfg` (frozen at
emit time). `_follow_run_record` remaps the tree to that config with a fresh
current plan.

The active tab follows too unless a cell editor is open (`_user_editing`);
editing remaps only the tree, and the tab catches up at the next config
transition — never retroactively. Follow uses `_select_tab(..., lazy=False)`
so a background switch never triggers YAML reads/writes mid-Run.

### Click navigation

`StageLogIndex` records item starts (`stage_fresh` 2/3)
and WARNING+ positions from live records; a restored section is indexed while
its raw lines are inserted. Live items only scroll (the log is never
replaced). The first click on an item jumps to its start (a missing sublevel
falls back to the stage start); repeated clicks cycle WARNING/ERROR positions, then `stage_ctx.done(...)`
messages, strictly below the current viewport top, then stay on the last one. Every jump
sets `_log_autoscroll = False`; the bottom re-check restores it. Mouse picks
are bound on `<ButtonPress-1>`/`<ButtonRelease-1>` because
`<<TreeviewSelect>>` does not refire on an already-selected row.

### Restored replacement

An unindexed (journal-only) click replaces the log
with a `Loaded {file}›{part} (Run #{latest})` header plus the current probe's whole
level-1 span; `Combine` loads only its occurrences from every probe. One
full-width rule precedes the header (no rule between header and lines); the
source path is auto-linked by `LogText` (visible as `processing.log`, opens in
the OS-associated app). Raw `time|func:line|LEVEL|message` journal lines are
re-rendered with the live log's `time│func│message` tags, and `End of loaded
log` sits above the final rule so the block cannot be mistaken for live
output. This replacement is the only historical mode; live Run mode never
interrupts the log.

### Restore visibility

Scan restore logs journal availability and the outcome at INFO; plan/totals detail stays at DEBUG. Hover/tab restores use DEBUG.

### Journal file links

`StageTree.set_files_from_log()` resolves relative names through
`FileRoots`: Raw-stage names use the raw anchor, Coefficients binary names use the raw/input anchors,
Write TSV names use `write.tsv.text_path`, and Write NC
names use the proc/DB directories. Roots are built with `PathLayout`, so relative
output-path values (`write.nc.*`, `write.tsv.text_path`, `raw.save.raw_db_path`)
follow the [documented `proc_dir` contract](../CLI.md#path-resolution) instead of the process cwd (which is often `_raw`); a missing file therefore warns under
its real output directory, not under `_raw/`.

### Icon provenance

`App._planned_files_for()` prepares the tab cfg and delegates to
`tcm_gui.planned_files.planned_files()`, which returns a typed `PlannedFiles`
(`input` / `nc` / `raw_nc` / `tsv` / `vsz`; NC via `PathLayout`, raw NC split out because
Phase 4 writes it under `Raw›Save`, TSV from
`raw.time_ranges[0]` plus saved bin suffixes, VSZ via `vsz_gen.plan_stubs`).
`_install_planned_files()` installs `PlannedFiles.all` with
`StageTree.set_planned_files()` and logs a changed plan once
(`planned input=…, NC=…, raw NC=…, TSV=…, VSZ=…`); repeated tree hovers do not log.

`PlannedFiles.by_stage` routes input to `Raw`, NC/TSV to their `Write` children, VSZ to `Write`,
and `PlannedFiles.raw_nc` to `Raw›Save` (the only writer of the raw archive, never `Write›NC`).
These attachments are made from the config alone, so the tree is populated without a journal; journal
paths later merge by normalized path (`StageTree.set_files(merge=True)`) instead of replacing the row,
which keeps every planned file and prevents a second search from duplicating it.

`_visible_files()` then applies one matrix: planned+missing+journal → `💠`, planned+missing
without journal → `◇`, existing planned → `📄`/`🧊`/`📈`, existing but unplanned → `▪`;
unplanned+missing paths are hidden. For NC/HDF5 paths "existing" means the file is readable and
contains a group holding this probe's data (`StageTree._table_in_file`): raw archives use
`/{tbl}`, per-probe processed DBs `/{pcid}` / `/{pcid}bin{N}s`, combined DBs `/{type}` /
`/{type}_bin{N}s`. A shared DB written only for other probes renders `◇`/`💠`, never `🧊`.

Live records add their emitted paths to the planned set,
so a just-saved output uses its type glyph.

`apply_snap()` and `reset(preserve_planned=True)` preserve the planned
set, typed groups, and raw-archive attachment across their internal rebuild. `file_status_suffix()` composes
`stage_tree.file_status.*` parts
(kind, existence, plan status, optional journal provenance) after `—` in the status bar.

### Reader contract

`Reader.probe_segment(pcid)` returns the latest
`(file, start, end)` level-1 span (closed at the next probe boundary, the
terminal `[# Done]`, or EOF). `Reader.segments(pcid, num, sub)` exposes the
concrete `StageSeg`/`SubSeg` boxes (file + line range) so headers can name the
source file; `segment()` is the line-yielding wrapper. `ProbeState.stages` is
last-occurrence-wins, which is why the probe-level span is stored separately.

### Boundary updates

`tick()` is per-probe (100-units math); scan-level updates
call `progress_overall.set()` directly, same as `progress_stage` updates in
`processing.run()`. `process_loading_yaml` finishes each config's bank cell in a
`finally` (`bank.finish(stem, ok)`) so rail cells transition independently during
sequential processing; `set_cfg(None)` resets attribution in `_wrap.wrapped` at
task start.

### Combine restore

`Combine` is planned only for multi-probe runs
(`_stage_plan_for` drops it when `_run_pcids()` yields one distinct probe), and
the combine phase keeps/restores a probe identity so its `Write›Combine`
boundary is journaled. On restore, an explicit run-level `Combine done` marker
found anywhere in the journal is propagated to every probe's planned Combine
row; without it (failed/old run) the row stays pending instead of being
fabricated green.

