# GUI Progress Plumbing

Companion pages: [GUI Architecture](architecture.md) · [GUI Internals](_index.md).

Three layers: per-config fills on the rail, the formatted hierarchy in
`_overall_lbl`, and the collapsible stage row — all driven by snapshots read
every 300 ms in `App._poll_progress`.  The search-path caption `_path_lbl`
carries the overall percentage and terminal state (`0. Run|Scan|Done`).

### Per-config fills — `ProgressBank` → `TabRail`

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
`rail.set_state(cfg, state, frac)` per config.  The overall percentage comes
from `progress_overall` and is written as `{pct}% Probe {id}` / `{pct}% scan` / `100% done: {summary}` into `_path_lbl`.

**Terminal states are final**: `stage_start` only acts on `pending`/`running`
cells.  Post-loop phases (h5 `combine`) still carry the last config's
attribution — without the guard their `stage_desc` would flip a `done` cell
back to `running` (fill regresses ~1.0 → 0.8), stalling the last config's
bar below 100% (`finish` already ran per-config and never repeats).
`run()` additionally detaches attribution via `progress_bridge.set_cfg(None)`
before combine (see [CLI Internals](../CLI.md) — Combine
attribution detach).

### Stage-level overlay — `progress_stage` + `GuiTqdm`

Per-item progress via `GuiTqdm` — a tqdm replacement that routes
`(n, total, desc)` to `progress_stage` (read by `App._poll_progress`).  The
bar shows the current substage chunk; `_prog_stage_text` is reserved for
surfaced errors, while the human-readable hierarchy stays in `_overall_lbl`.

Two code paths activate `GuiTqdm`:
- **Binning loop** (`physical.py`): `get_tqdm_class() or tqdm` — iterates bins,
  updating `progress_stage` per bin. GUI active → `GuiTqdm`, CLI → terminal tqdm.
- **Dask NC write** (`processing.py`): `TqdmCallback(tqdm_class=GuiTqdm)` —
  task-level progress during `.compute()` on dask arrays.

`physical.py` and `io.py` import `get_tqdm_class` with `try/except ImportError`
fallback (same pattern as `processing.py`'s `progress_bridge` import).

### Stage tree and log navigation

**Current plan is shared with the pipeline.** `tcm.plan.resolve(cfg)` derives
`logical_stages` (load/coefs/proc/write), `write_subplan` (NC/TSV/combine),
and `tick_stages` (one NC per `dt_bins` entry, one TSV per bin at/above
`dt_bins_min_save_text`). `processing.py` drives ticks from the same resolver,
so the tree and the progress bar cannot drift.

**Anchor and trigger.** `App._stage_tree_anchor()` resolves the active page's
tksheet (`ConfigSheet.sh`); `_place_stage_tree` pins the tree to its top-left
corner and lifts it above the sheet. When no page is resolvable it falls back
to the log's top-left. `App._stage_tree_trigger_rects()` unions the rail's
**full-height** progress column with the Run/Pause button bbox. Motion over any
trigger arms the same 600 ms delayed show; a visible tree stays while the
pointer is on any trigger or anywhere on the tree widget itself, and hides
only after leaving both — the gap between the rail and the tree is off-region.

**Log debug filter.** DEBUG records are always inserted, but every chunk of a
debug row (timestamp, function, message/traceback) carries the `debug` tag and
`elide=True` starts hidden. The **Debug** checkbox is a child of `LogText`
placed at the log's top-right corner; the same 600 ms delayed motion rules
show it only while the pointer is in that hot corner or on the checkbox. The
right-click menu exposes the same toggle plus the working `<<SelectAll>>`,
`<<Copy>>`, `<<Cut>>`, `<<Paste>>`, `<<Undo>>`, and `<<Redo>>` virtual events.
Toggling only flips `elide`, so restored sections, stage-log indices, and
copy/export retain the complete buffer.

**Selection.** Live boundaries (`enter_stage` / `enter_sublevel`) select the
processing row without firing the click-navigation callback, so Run visibly
tracks the current node. The `Stage.Treeview` style maps only the selected
background to `STAGE_CURRENT_BG` (tksheet selected-header tint, themed dark
too) and leaves the selected foreground unmapped, so warning/error/done tag
colours stay visible while a row is selected.

**Restore union.** `StageTree.apply_snap(ps, ended, plan, write_subs, active)`
pre-creates the current plan (pending, normal foreground) and unions it with
every stage/sublevel in the journal. History-only rows get the gray `disabled`
tag and a reason (`nc`/`tsv`/`combine`/`write`/`stage`) but remain clickable;
WARNING/ERROR escalation still overrides the gray. `Combine` stays a child of
the logical `Write` stage. `journal.Reader` opens the parent stage named by a
sublevel mark even without a preceding `## Write` (NC/TSV ticks), so restored
passes never surface as disabled `Proc.NC`/`Proc.TSV` rows.

**Planned denominators.** `StageTree.reset(..., sub_totals=...)` receives
`Binning raw`/`Velocity`/`Pressure`/`NC`/`TSV` counts from `tcm.plan.OutputPlan`
(the stage sequence they belong to is in
[Processing Guide §Pipeline stages](../../user_guide/processing.md#pipeline-stages));
a plan-ready pending row renders `0/T` before the first progress record
(`Binning raw 0/5`, `Velocity 0/5`, `Pressure 0/5`, `NC 0/5`, `TSV 0/4`).
Uncounted rows stay clean.  The `proc` subplan is config-derived: `Binning raw`
is omitted when no positive bin is at/below `input.dt_min_binning_proc`.
`Combine` is omitted from the plan when a Run has one distinct probe (the
run-level combine never fires).

**Live counters.** `progress_chunk` is a stage-owned channel separate from
`progress_stage` (which tqdm/dask task bars overwrite). `StageTree.set_live_progress`
matches the leaf to its current-stage row (falling back to the live row), so
`Binning raw 3/5` counts only raw-binned bins; `Velocity`/`Pressure` own one
pass per output dataset, and `NC`/`TSV` rows show their per-bin saving chunk. Counters are 1-based
pass numbers; the denominator is clamped to the index during Run and a
finished complete pass renders the index only (`Binning raw 5`). A fast pass can
finish between 300 ms polls: `_snap_counts` completes a counted row when its
stage closes unless the backend logged an `incomplete` `ERROR` (that keeps
the node red). Counts survive row completion and are cleared by `reset`.

**No reload on hide/show.** `_stage_tree_source` marks the widget as `live`
(Run plan/follow) or `restore` (journal replay). `_show_stage_tree` and a
non-Run tab pick keep the widget when its pcid and plan already match, so
hiding and re-showing the tree after a Run preserves the finished colours and
counters instead of replaying the journal. A different tab or a changed plan
still restores.

**Run follow.** Pressing Run replaces the tree with the current tab's plan
(`_point_stage_tree(fresh=True)`) and suppresses journal replay for the whole
Run: hovering or switching tabs must not paint old done colours onto a config
that is about to be reprocessed. Each queue record carries `rec.cfg` (frozen at
emit time). `_follow_run_record` remaps the tree to that config with a fresh
current plan.
The active tab follows too unless a cell editor is open (`_user_editing`);
editing remaps only the tree, and the tab catches up at the next config
transition — never retroactively. Follow uses `_select_tab(..., lazy=False)`
so a background switch never triggers YAML reads/writes mid-Run.

**Click navigation.** `StageLogIndex` records item starts (`stage_fresh` 2/3)
and WARNING+ positions from live records; a restored section is indexed while
its raw lines are inserted. Live items only scroll (the log is never
replaced). The first click on an item jumps to its start (a missing sublevel
falls back to the stage start); repeated clicks jump to the next WARNING/ERROR
strictly below the current viewport top, then stay on the last one. Every jump
sets `_log_autoscroll = False`; the bottom re-check restores it. Mouse picks
are bound on `<ButtonPress-1>`/`<ButtonRelease-1>` because
`<<TreeviewSelect>>` does not refire on an already-selected row.

**Restored replacement.** An unindexed (journal-only) click replaces the log
with a `Run #{latest} · {file} · {part}` header plus the current probe's whole
level-1 span; `Combine` loads only its occurrences from every probe. One
full-width rule precedes the header (no rule between header and lines); the
source path is auto-linked by `LogText` (visible as `processing.log`, opens in
the OS-associated app). Raw `time|func:line|LEVEL|message` journal lines are
re-rendered with the live log's `time│func│message` tags, and `End of loaded
log` sits above the final rule so the block cannot be mistaken for live
output. This replacement is the only historical mode; live Run mode never
interrupts the log.

**Restore visibility.** The automatic post-Scan restore logs its outcome at
INFO: the resolved journal directory/failure (`no log directory at …`), the
latest run + probe count, and the active probe's result (`plan=… write=…;
restored N stage(s), M sublevel(s)` / `no stage history` / `no cfg_proc/log
journal`). Exceptions are logged with `exception`, so a failed restore is
never silent. Hover/tab restores use the same messages at DEBUG to avoid
repetition; a live Run plan is logged at DEBUG from `_point_stage_tree`.

**Reader contract.** `Reader.probe_segment(pcid)` returns the latest
`(file, start, end)` level-1 span (closed at the next probe boundary, the
terminal `[# Done]`, or EOF). `Reader.segments(pcid, num, sub)` exposes the
concrete `StageSeg`/`SubSeg` boxes (file + line range) so headers can name the
source file; `segment()` is the line-yielding wrapper. `ProbeState.stages` is
last-occurrence-wins, which is why the probe-level span is stored separately.

