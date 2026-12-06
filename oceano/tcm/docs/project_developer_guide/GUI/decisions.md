# GUI Key Decisions with Rationale

Rationale companion to [GUI Architecture](architecture.md) (structured
overview) and the topic pages linked there.  Each entry states a
decision and its rationale.  For the *what/how* of a topic, follow the
cross-links to the dedicated page; this page keeps only the *why*.

Companion pages: [GUI Architecture](architecture.md) ·
[GUI Internals](_index.md).

## Composition & module structure

### `QueueHandler` installed once at App startup; re-attached in `_wrap` after Hydra `dictConfig`

Hydra's ``logging.config.dictConfig`` replaces **all** root handlers with ``[console, file]`` each worker task, removing the ``QueueHandler`` from root.  ``_wrap.wrapped`` (running *after* dictConfig) re-adds it so both worker-thread and GUI-main-thread logs (e.g. ``_reload_coefs`` triggered by treeview interaction) reach the log ``tk.Text`` widget.  ``reset_dedup()`` per task prevents the first record of a new task from being swallowed as a "duplicate" of the previous task's tail

### `App._report_tk_exception` set as `root.report_callback_exception`

Tkinter catches exceptions in event/``after`` callbacks itself and passes them to ``report_callback_exception`` (default: stderr print only — ``sys.excepthook`` never fires for these callbacks, so a GUI-only crash would stay invisible in ``_log``).  The hook logs through root → ``QueueHandler`` → ``_log``, embedding the full traceback in the message (``drain`` renders the full traceback for ``exc_info`` records — exact error location; frozen ``pythonw`` builds have no console fallback)

### `app.main` installs devnull sinks when `sys.stdout`/`sys.stderr` are `None`

Windowed processes (pythonw / PyInstaller ``--noconsole`` dists) have no console → streams are ``None`` and any write raises ``AttributeError: 'NoneType' object has no attribute 'write'``.  Worst offender: hydra's ``JobReturn.return_value`` writes to ``sys.stderr`` before re-raising a *failed* job's exception — that ``AttributeError`` **masks the real scan error**, making failures unexplainable.  Devnull sinks keep library writes (hydra, pipeline ``print``) harmless so real exceptions propagate and render (with tracebacks) in the GUI log

### `cli_cfg` derives section types from `Config`

single `Config` import + `get_type_hints()` → `_SECTION_TYPES` dict; `COEFS_TYPE` derived from `Config.input.coefs` field; no per-section imports needed

### `QueueHandler` consecutive dedup

drops equivalent records (same msg at same call site), registered by `funcName+msg` key.  **freezes** the rendered text onto the `LogRecord` (`rec.msg = text; rec.args = ()`) at emit time so deferred `drain`-time `getMessage()` cannot be corrupted by the mutable `Message` reused across log calls in `LoggingStyleAdapter`.  Mirrors Hydra's `job_logging/colorlog` formatter, which renders `record.getMessage()` once synchronously.  The non-standard-directory notice is emitted by `cli.call_in_raw_dir` (the Scan/Run entry), not by `paths.find_dir_raw_absolute` — the resolver runs per file/anchor and would otherwise repeat it throughout a scan.  `cli._warn_nonstandard_dir` keeps a process-level set of directories, so the first Scan/Run shows it once and later runs of the same directory stay quiet.

### Only stage-start lines are green; severity owns everything else

A *stage start* is the first record after a setter below WARNING (`stage_fresh > 0`) or a clean `Done`; only that line's message body may be stage-coloured.  `drain` keeps its timestamp on the record's log-level colour, its function name on the usual `func` colour, and its prefix+body on `stage{level}` (green, bold from `theme.STAGE_COLORS`); the level tag rides along in the tuple so DEBUG elide and RTF export keep working.  A WARNING/ERROR inside a stage is **not** a stage start: its whole body — including the hashless context prefix — keeps the severity colour, and failed summaries stay red.  Restored sections use the same rule with the file's level and `split_stage_prefix` (`[#…]` only).  Tests: `test_log_bridge.py::test_stage_start_line_body_green_time_level`, `test_warning_inside_stage_is_not_green`

### **`app/` + `sheet/` per-concern mixin composition**

`App` and `ConfigSheet` mix unrelated responsibilities (window chrome/status engine/pages/metadata I/O/run driver/poll engine; composition root + row-space/instant-apply/edit) — per-concern mixins keep every file inside the 1500-line budget: `App(AppStatusMixin, AppPagesMixin, AppMetadataMixin, AppRunMixin, AppEngineMixin)` in `tcm_gui/app/` + `app/reload.py`; `ConfigSheet(SheetTintMixin, SheetStylesMixin, SheetHoverMixin, MetadataNodeMixin, SheetRowsMixin, SheetApplyMixin, SheetEditMixin)` root in `tcm_gui/sheet/__init__.py` with `sheet/{resize,rows,apply,edit}.py` (resize is a plain class, not a mixin).  Module-level helpers live with their sole consumers (`_tip_body`/`_CHROME_ALIAS` → `app/status.py`; `_INSTANT_KINDS` → `sheet/apply.py`; `_COMMON_DATE_FOR` → `sheet/edit.py`; `_RESIZE_*`/`_safe_select`/`CellBoundaryColumnResize` → `sheet/resize.py`).  Invariants: each mixin owns disjoint method names (MRO shadowing if duplicated — grep the name set when adding a mixin); `App`/`ConfigSheet`/`main`/`Sheet` module attrs stay importable (`tcm_gui.app._S`/`tk`, `tcm_gui.sheet.Sheet` — tests patch these); `shell32`/`user32` win32 block stays in the root

### `hydra_main` in thread, not Compose API

logging, resolvers, runtime state require `@hydra.main`

### `_runtime` is module-level, not `threading.local`

`TqdmCallback` creates `GuiTqdm` in dask worker threads

## Data flow (Scan / Run / Pause)

### Config ↔ source matching via `format.pcid_key` (pcid + comment)

`process_loading_yaml` pre-filter ignores ignored-stem configs (missing `@`, or a whole-stem parenthesized trigger via `config_yaml.is_ignored_config_stem`) and explicit-only stems (`-calib`, `-backup…`, `-original…` via `config_yaml.is_explicit_only_stem`) first, then compares YAML stem against `input.path` stem — raw device file names (`INKL_P05_маг.TXT`) match generated stems (`…@i_p05-маг.yaml`); a strict `-`-comment comparison would skip freshly generated configs → empty `collected` → no tabs. `save_config_to_yaml` derives the same comment (so one probe's files never collide on `@{pcid}.yaml`); generation is suppressed by **any** valid same-identity config regardless of source path, and **stale configs are never deleted** — regeneration overwrites only same-name files, other stale/copy/mismatched YAMLs stay on disk and are warned + ignored. Canonical matching contract: [io_formats — Config-file matching](/docs/reference/io_formats.md#config-file-matching). Tests: `tests/_xr/test_stale_cfgs.py::TestPcidKey`, `tests/_xr/test_run_yaml.py::TestSaveRunYaml`

### YAML trigger bypasses GUI CSV discovery

A selected run YAML is a config, not data.  `Worker._scan` skips its `search_csv_files` probe for `.yaml` and lets `processing.run`'s `yaml_path` branch resolve the stem; otherwise the probe searches for a data file named like the config, fails, and emits `scan_error` before the branch runs.  Multi-selected configs use the canonical `(stem1\

### Outputs sibling of the anchor, never inside

One device-dir rule for all writers (`PathLayout`, `bursts.fill_missing_bursts`, GUI `_write_metadata`, `sync_yamls_devmeta_and_hydra`): raw files + `cfg_proc` + `raw_db` INSIDE the anchor; `info_devices.yaml`, `text_output/`, proc DBs in `anchor.parent` (proc DBs shared per deployment dir — one file, per-probe groups, time-scoped append). Regression: the digit/inclinometer fallback in `PathLayout` set `proc_dir = anchor` — `text_output` was generated inside the data dir while the GUI wrote `info_devices.yaml` to `anchor.parent` (Run's burst writer duplicated it inside too) — fix: shared `_fallback_anchor` in `paths.py` + unconditional `device_dir = dir_raw.parent` in `bursts.py`. Tests: `test_path_resolution.py::TestPathLayoutFallback`, `test_bursts.py::test_fallback_anchor_writes_sibling`

### `_run` / `_scan` use minimal `sys.argv`

launch-time positional path stripped via `parse_data_path`; data path fed as `input.path` override, `key=value` overrides preserved for scan only — YAML files for run are the sole config source

### `PauseGate` in log + tqdm for normal pause; recovery helper may pause on IO errors

normal pause path stays in log/tqdm (pause on next tick); `tcm.recovery.retry_recoverable` explicitly pauses the same gate during IO backoff

### Instant-apply full precision

`write_instant_rz` / `write_instant_shift` write the computed float64 values into the cells (number formatter supplies the rounded display) and store only `{"value": …}` in `_coef_overrides`; persistence uses it while the cells still match it. Overrides are cleared on `load()`.  The apply action starts from `current_coef()` (the live cell value, not `get_edited_coefs()`'s changed-only diff), so `coordinates`/`azimuth_add` always **add** to the loaded `azimuth_shift_deg` — the first click no longer replaces a non-default value.  Programmatic writes call `_apply_edit_value` to refresh cell/ancestor tint, and `_stamp_instant_date` records the calibration date for `azimuth_shift_deg` (no date cell) in `_date_overrides`, merged into `get_edited_dates()` for the next Run.  Each apply is one native undo step: `_calib_undo` uses `GroupUndoBridge.group_cells`, restoring cells, overrides, dates and trigger boxes together on Ctrl+Z/Ctrl+Shift+Z.  Tests: `tests/_tcm_gui/test_sheet_instant_apply.py`.

### Post-Run reload is faithful

Processed clean tabs are rebuilt from `config_yaml.load_run_cfg()` — the whole on-disk YAML plus resolved coefs/defaults. Keys deleted on disk disappear (no merge over scan-time `_cfg`). Dirty/unprocessed tabs are skipped. Resolved coefs are NumPy arrays, so coef-row builders and `get_edited_coefs` use array-safe emptiness (`value is not None and len(value) > 0`) — a bare `if value` raised ``ValueError: truth value of an array … is ambiguous`` for every multi-element coef on reload. Tests: `test_sheet.py::TestCoefsPathChildRow::test_numpy_resolved_coefs_render`

### Calibration rebind

The non-scan `run()` 5th result is `{old_stem: normal_yaml_path}`; `reload_tabs_after_run(..., rebinds)` renames rail/page/frame/yaml/muted/current keys together before reloading. A missing normal YAML warns and keeps the old tab

### `is_path_valid()` gates Run on `input.path` only

`coefs.path` is optional — manual coef entry stays runnable — even though `_apply_validations` red-flags it when missing; shares the `_path_exists()` predicate with the validator

### **Scan clock + search lock**

`App._begin_scan`/`_end_scan` (ref-counted by `_scan_active`) set a whole-app `watch` cursor **only** while scan results are not yet functional (`_on_scan_ok`/`_on_scan_error` finally), and lock search-path actions (`PathField.set_locked`, anchor picks muted).  The 120 ms hover-intent watch was removed — `watch` now has one meaning.  `_end_scan` shows the initial top browse button before releasing the cursor, so slow machines keep the clock until the button is actually visible.  Run locks the same actions but never changes the cursor, so tabs/log/metadata stay usable; a late FocusOut commit is ignored and the field restored to `_last_scan_path`

### `_write_coefs` writes changed coefficients only

`get_edited_coefs` compares **raw stored values** with the loaded `_cfg` via `_values_equal` (exact text, else float64 round-trip `isclose(rtol=4eps, atol=0)`), so editing an unrelated field never rounds/rewrites untouched coefs. Display rounding never decides equality. Reset-to-default/cleared rows emit `RESET`. `build_patch(loaded_cfg=…)` does the same for generic sections. The YAML layer is also a no-op (no write, no backup) when text is unchanged. After a real write the same patch is deep-merged into the sheet's `_cfg` baseline, so a later reload from `_cfg` (lazy fill, coefs-path refresh) reloads the persisted values instead of reviving pre-edit cells after `mark_clean()`. Lazy fill leaves dirty config/metadata rows untouched for the same reason. Tests: `test_gui_scan_run.py::TestGuiCoefWriteBack`, `test_lazy_fill.py`, `test_sheet_patch.py`, `test_sheet_format_storage.py`

### **Scan-generated endpoint overlay**

`save_config_to_yaml` stays metadata-free (data edges only). `processing.run(CFG_FROM_ARGS)` marks newly generated identities in `SyncResult` (`newly_generated: True`); `ConfigSheet.load(newly_generated=True)` overlays only `input.time_ranges[0]` and the last pair's second value with positional `info_devices.time_range[6,7]` (missing edges keep the generated value), while `_data_time_ranges` retains the original data edges. The overlaid cells therefore read as non-default (normal fg), not blue; `AppRunMixin._write_coefs` bypasses its clean fast path via `_newly_generated_overlay` so Run persists those endpoints to the run YAML. Existing configs are never overlaid. Tests: `TestNewlyGeneratedMetadataOverlay` in `tests/_tcm_gui/test_placeholder_write_untrack.py`

### **Backup suffix by config provenance**

`ConfigSheet.load(..., newly_generated=True)` stores `_newly_generated_config`; `AppRunMixin._write_coefs` passes `newly_generated=True` to `update_run_yaml`, so the first persistence of a Scan-generated config backs it up as ` - original<yymmdd_HHMM>.yaml` (the backup keeps the old data-edge prefix), then `_retarget_generated_yaml` writes the live config directly to the new `time_ranges[0]` date prefix via `target_path` — no second rename of the freshly written file (the Windows `WinError 32` failure mode). Pre-existing configs are never retargeted and keep ` - backup<yymmdd_HHMM>.yaml`. The flag clears after the write. Contract: [Run YAML Write Path §Backups](../../reference/config_yaml.md#backups)

### `return_="<cfg_from_args>"` for Scan

pipeline does discovery + gen_metadata, returns configs without processing

### `input.path` `.yaml` suffix for Run

`cfg_proc/run/(stem1|stem2).yaml` → `path_in.stem` becomes regex filter, skip discovery, only selected configs.  The alternation is **filter-only** — it cannot impose an order; processing iterates the same `cfgs` dict the tabs were built from, so Run goes top→bottom in tab order (pinned by `TestScanTabs`).  Anchor re-derivation from the trigger holds only with the `cfg_proc/`-ancestor clause in `find_dir_raw_absolute` — without a `_raw` ancestor the fallback must land on `cfg_proc`'s parent (else 0 probes; regression: `TestRunDirWithoutRaw`, [CLI.md](../CLI.md))

### `_clear_log` on scan/run start

prevents cross-operation message accumulation in log ``tk.Text`` widget

## Runtime modes (simple / full)

### Simplified-mode `out` overrides applied at YAML write (`Worker._out_overrides` → `Runtime.config_gen_out` → `save_config_to_yaml`, **Scan only**)

Averaging defaults are always the full-mode `schema.ConfigOut_InclProc` values (`dt_bins=[0, 2, 600, 3600, 7200]`, `dt_bins_min_save_text=1`); the base config and existing YAMLs keep those defaults for omitted keys, and Run reads the YAML or those defaults, never a mode override. Shift-less users never see the `out` rows, so **Scan** writes newly generated YAMLs with full-resolution averaging (`SIMPLE_OUT_DEFAULTS` in `cli_cfg.py` — `out.dt_bins=[0]`, `dt_bins_min_save_text=0`) used *only* in the save step. The `sys.argv[1:]` `dt_bins` guard lets launch-time CLI args win; full mode keeps schema defaults. Tests: `tests/_tcm_gui/test_full_mode.py::TestSimplifiedOutDefaults`

### Rail context menu toggles simple ↔ full without losing edits

`_on_rail_context` appends `rail_ctx.full_mode`/`rail_ctx.simple_mode`; both call `_switch_mode(full)`, which folds the sheet's live cells back into its config (generic patch, coefs/dates, path, metadata read-back) before `ConfigSheet.load()` renders the target builder. Full mode then runs `ensure_full_cfg` + generated `out` fill; simple mode keeps the stored sections in `_cfg`. Ctrl escalation stays one-way (`_maybe_switch_to_full_mode` → `_switch_to_full_mode`), but the menu is bidirectional by explicit user choice.

### Tab switch copies expanded nodes + scroll

`_select_tab` snapshots the leaving `ConfigSheet` (`capture_view_state`: open node **paths** + `yview()[0]`) and applies it to the entering sheet (`apply_view_state`), after any lazy reload. Paths survive per-tab iid churn; unknown paths (e.g. a different mode's `out.*` rows) are ignored.

### `COEF_SHAPES` auto-derived in `cli_cfg.py`

`infer_coef_shapes()` walks `ConfigInCoefs_InclProc` fields: shape from default value structure (when not `None`) or `Annotated` metadata; `P_t` annotated `(3,3)` since default is `None`

## Theming

### gray foreground for default values

`_apply_default_fg()` → `_default_for_cell(iid,m,j)` → `CFG_DEFAULTS` via `default_for_path`; works for ALL config sections (input, out, filter, program), not just coefs

### `_fg_default` — theme foreground color

`theme.FG_DEFAULT` (set by `apply_theme_defaults`); applied explicitly (never `fg=None`, which is a per-key merge no-op in tksheet 7.x)

### **Header fg priority**

`_node_label_fg`: `INVALID_FG` (error — incomplete calib trigger or any `_invalid_iids` row from `_apply_validations`) > `TAG_COLORS["warning"]` (broader `time_ranges` / combine-disabled `out`, propagated from descendants) > `NODE_DEFAULT_VALS_FG` (subtree at default) > `_fg_default`.  Error and warning states recurse through ancestors, so a child error reddens its parent header.  Used by load styling, edit ancestry and the bulk `_apply_node_label_colors` repaint after paste/undo, validation and time-range sync

### **Input row styling**

node label: button-face bg + `_node_label_fg` (`NODE_DEFAULT_VALS_FG` when the whole input subtree is at defaults, normal `_fg_default` otherwise, error/warning override); all data cells: button-face bg via `highlight_cells` across `total_columns()`.  Other rows: button-face bg + `NODE_DEFAULT_VALS_FG`/`_fg_default` node fg

### **Blue node labels** → subtree at default

`_node_at_default(iid)`: own cells (the node's `max_col`) AND every child subtree must match its config dataclass default; `theme.NODE_DEFAULT_VALS_FG = "#0055CC"` on index canvas. `len` is array-shape metadata, NOT `max_col` — a `1d` parent (`max_col=0`+`len=n`, e.g. `kVabs`) holds date columns only and defers entirely to its child row, so it turns blue iff the child row's cells match the dataclass default. A `NO_DEFAULT` cell (e.g. a generated `out` path the run does not need) counts as at-default only while empty; a filled value breaks the chain

### node column bg = header bg

`highlight_cells(canvas="index")` in `_apply_styles`; `resolved_frame_bg()` (TFrame background) for all rows including `input`

## Progress

### `ScanStage(StrEnum)` for cfg state labels

value = `scan_stage.*` i18n key (display text lives only in `str.yaml`); translated by `_translate_scan_stage` (idle) / `_translate_desc` (active `progress_overall.desc`); drives `_overall_lbl` at row=1 via `progress_overall.desc` during scan, `_cfg_state` attr when idle

### Stage-log clicks: live scroll vs restored replacement

Live items only scroll (`StageLogIndex` positions). Unindexed restored items replace the log with a one-rule `Loaded …›{pcid} part till {next or Done} (Run #…)` header plus the whole latest probe span; `combine` loads all probes' combine occurrences. The source path is auto-linked (OS app) and raw journal fields are re-rendered with live tags; `End of loaded …` precedes the closing rule. First click → item start; repeats cycle WARNING/ERROR, then `stage_ctx.done(...)` messages, after the viewport top, then stay last. Mouse picks bind press/release because `<<TreeviewSelect>>` does not refire on the same row. Tests: `test_stage_log_nav.py`, `test_journal.py`

### `progress_overall.set()` at scan boundaries

`tick()` is per-probe (100-units math); scan-level uses direct `set()` same as `progress_stage` updates already in `processing.run()`

### `ProgressBank` per-config tracking

stage weights (Processing=60%) → fractional fill; `run_start`/`finish` called from pipeline per-config; `stage_start`/`inner` fed via `progress_bridge`

### `set_cfg(stem)` in `process_loading_yaml`

per-config attribution: called before `process_fun(cfg)` so `stage_desc` and `GuiTqdm` ticks land in the correct bank cell; `set_cfg(None)` reset in `_wrap.wrapped` at task start

### `bank.finish(stem)` in `process_loading_yaml`

per-config completion: `finally` block calls `bank.finish(stem, ok)` right after each config succeeds/fails — rail cells transition independently during sequential processing

### Stage tree = current plan ∪ journal history

`tcm.plan.resolve(cfg)` is the single stage/write-subplan source for both the tree and processing ticks. Restored history-only rows keep a gray `disabled` tag + reason but stay clickable; current-only rows are `pending` (normal foreground). WARNING/ERROR escalation outranks `disabled`. See [architecture §Stage tree and log navigation](progress.md#stage-tree-and-log-navigation)

### Stage tree anchor = tksheet top-left

`_stage_tree_anchor()` resolves the active page's `ConfigSheet.sh`; `_place_stage_tree` pins the tree to that widget's top-left and keeps the existing lift order. The old log-bottom anchor is only a fallback when no page resolves.

### Selected stage rows keep their level tint

`Stage.Treeview` maps only the selected background to `STAGE_CURRENT_BG` (tksheet selected-header tint, theme-aware) and leaves selected foreground unmapped; warning/error/done tag colours therefore survive selection instead of becoming the default highlight text.

### Live Run selects the processing node

`enter_stage` / `enter_sublevel` call `_select_live`, which selects and focuses the node under the existing silent-selection guard, so Run follows the current row without invoking click navigation. Tests: `test_stage_tree_contract.py`

### Stage tree hover trigger = full-height rail progress column ∪ Run button

`_stage_tree_trigger_rects()` returns the rail's progress column over its **entire vertical extent** (no log-panel y restriction) and the Run/Pause bbox; both use the same 600 ms show delay. Each progress segment names its own tab: `_rail_progress_tab_at_screen` resolves the config under the pointer, a hidden tree waits for the delayed show, and a visible tree swaps immediately. The tab column is **not** a hover trigger. A visible tree stays only while the pointer is on a trigger or on the tree widget itself; the gap between them is off-region and schedules the hide. Clicking a tab while the tree is visible remaps it to that tab and re-arms its hide timer; a hidden tree is left untouched and the next hover opens the selected plan. Tests: `test_stage_tree_trigger.py`, `test_stage_tree_follow.py`

### Run follow is config-tagged, never retroactive

`QueueHandler.emit` stamps `rec.cfg` before the queue freezes; `_follow_run_record` remaps the tree with a fresh plan per transition. The tab follows only when `_user_editing` is false; an edit suppresses the switch and the next transition catches up. Follow uses `lazy=False` (no YAML writes mid-Run). Tests: `test_stage_tree_follow.py`

### Run never replays history into reprocessed rows

`_on_run` resets to the current tab's `plan.resolve`; while `_run_active`, `_show_stage_tree`/`_select_tab` install a fresh plan when the pcid/plan changed and otherwise keep live observation — old done colours never return for a config awaiting reprocessing. Tests: `test_stage_tree_contract.py`, `test_stage_tree_follow.py`

### Stage-tree counters read `progress_chunk`

stage_ctx publishes stage-owned counts to `progress_chunk`; tqdm/dask bars touch
only `progress_stage`. The chunk leaf stays on its owner (`Binning raw`,
`Velocity`, `Pressure`, `NC`, `TSV`) and counts survive row completion and
per-probe tab switches (`StageTree` caches them by pcid); only a fresh Run
clears them — the underlying stage sequence is in
[Processing Guide §Pipeline stages](../../user_guide/processing.md#pipeline-stages).
The `proc` subplan is config-derived: `Binning raw` is omitted when no positive
bin is at/below `input.dt_min_binning_proc`. Tests: `test_stage_tree_contract.py`,
`test_stage_ctx.py`

### Counters are 1-based passes; complete passes drop the denominator

NC `1..n_bins`, TSV `1..n_tsv_bins`, Binning raw `1..n_raw_bins` (positive bins ≤ threshold), Velocity/Pressure `1..len(dt_bins)` (noAvg is pass 1); `advance` grows an estimated denominator and `finalize_work` clamps it. A plan-ready pending row shows `0/T` from `OutputPlan` totals; the tree shows `n/total` while running and `n` when a done pass reached the total. An explicit stage `done` marker is authoritative: `_complete_counts` sets every planned counted child to its total even when polling missed passes or a probe was cached before its own marker; error/disabled rows stay untouched. The same completion runs from `apply_snap` for every stage whose journal `done` marker is present, so a probe cached at `2/5` or `4/5` during Run follow restores as `5` instead of keeping the last polled index. Tests: `test_stage_tree_contract.py`, `test_stage_ctx.py`

### Hide/show never reloads an already-current tree

`_stage_tree_source` (`live`/`restore`) plus pcid/plan equality makes `_show_stage_tree` and non-Run tab picks keep the widget; only a different tab/plan restores. Preserves finished colours and counters after a Run. Tests: `test_stage_tree_follow.py`

### Combine is planned only when the Run has multiple probes

`_stage_plan_for` removes `combine` when `_run_pcids()` yields one distinct probe: the run-level combine is skipped and a planned row would stay pending forever. Multi-probe runs keep the row; the combine phase keeps/restores a probe identity so its `Write›Combine` boundary is journaled. On restore, the explicit run-level `Combine done` marker found anywhere in the journal is propagated to every probe's planned Combine row; without that marker (failed/old run) the row stays pending rather than being fabricated green. Tests: `test_stage_tree_follow.py`

## Layout / status bar

### `_on_rail_hover` callback

rail hover → `_nb_hovering` guard + status bar full yaml path auto-linked to its file name; `on_hover=None` default for headless/test usage

### Debug rows use `elide`, not deletion

`drain` tags the timestamp, function column, and message/traceback of every DEBUG record with `debug`; the tag starts with `elide=True`, so debug rows are invisible by default while the complete buffer remains available to restored-section indexing, selection, and rich copy. `_set_log_debug` flips only `elide`; the checkbox and right-click menu share that command. The checkbox is a child of `LogText` at its top-right (not over the scrollbar) and uses the same 600 ms delayed show/hide discipline as the stage tree, restricted to its own hot corner. The menu also emits the working `<<SelectAll>>`/`<<Copy>>`/`<<Cut>>`/`<<Paste>>`/`<<Undo>>`/`<<Redo>>` events; `<<Find>>` is omitted because no handler is installed.

### `_log_autoscroll` flag + scroll bindings

persistent flag; starts `True`; every user scroll event (`<MouseWheel>`, `<Button-4/5>`, scroll keys, scrollbar click/drag) pauses follow, sets `_log_scroll_pending`, and schedules a coalesced `after_idle` check (widget bindings run before the Text class binding, so `yview()` is sampled only after the viewport moved); `_poll_logs` skips `see("end")` while pending, then the check restores follow only when `yview()[1]` is at the very end (any upward scroll, even one line, clears it)

### `_clear_status` one-shot flag (not blanket clear)

clearing `_status` on every 300 ms tick while `tot == 0` would wipe "Ready", "Done …", and hover hints.  `clear_and_reset()` (worker, at probe start) + `consume_clear()` (GUI, once) clears a single time per probe boundary instead.  `_path_hovering` guard defers consumption while hover is active

### `_any_hovering` property

combines `_path_hovering`, `_nb_hovering`, `_chrome_hovering`, `_browse_hovering` — single guard against poll clobbering

## Widgets & overlays

### **Anchor list viewable under lock**

`PathField.set_locked` still yields to tksheet's dropdown (arrow/caption/Up-Down) and only vetoes the Entry + paste; `NumberedPathDropdown.set_selectable(False)` mutes `_dropdown_selected` (keeps the current cell value, no `on_select` rescan) and `_end_edit_cell` restores via `PathField._on_end_edit`, so users can inspect discovered anchors without starting a second pipeline

### Numbered anchor dropdown on the path cell, no separate combobox

Inherent tksheet `dropdown(state="normal")` on `(0, 0)` via `NumberedPathDropdown` — display values `N. path`, cell keeps the bare path. Ordinal reuses the existing path caption (`_path_lbl`): `selected/total` on exact match, default caption otherwise. `set_paths()` on parent `scan_list`, `refresh()` after programmatic `set()` (bypasses `end_edit_cell`), selection strips `N. ` and rescans that anchor. Click-to-expand: `PathField._on_begin_edit` yields arrow-band clicks (`_is_dropdown_expand`, same band `b1_release` checks) — the veto killed `open_dropdown_window`'s editor gate so the arrow opened the Entry and the list never appeared. Display/value split: attach with `edit_data=False`, selection rewrites `event["value"]` (tksheet commits it post-`selection_function`), `end_edit_cell` chains the prior handler (single slot), `set_paths()` attaches the list only for 2+ anchors (`has_list` — `[]`/single drops the dropdown and keeps the default caption: a one-item list needs no picking and shows no `1/1`), pick commits with `redraw=True` (synchronous field update). Visibility: tksheet embeds the list in the canvas (1 px on a 1-row sheet) — `_dropdown_overflow.enable_dropdown_overflow` places the same `Dropdown` in the toplevel instead (instance patch: open/hide/refresh/newline + forced repaint). Geometry: width `max(visible cell width, widest item + padding)` capped at the window (a `place()` child is clipped by its window — screen room is unusable); always left-aligned; height fits all items (no six-item / 500 px cap), capped at the window bottom with internal scrolling; recalculated after zoom/resize/editing. Openers beyond the arrow: caption click (toggles via `PathField.toggle_dropdown` — close when open; `hand2` once anchors arrive) and Up/Down (`PathField.expand_dropdown` via tksheet's `"rc"` opener; tksheet nav unbound on the 1×1 cell — its `"break"` would swallow later handlers). Editor arrows navigate the open list (stock never routes them there): Up/Down/Prior/Next step the highlight only (Return still commits editor text, custom paths safe), navigation releases skip filter research. Expand restores the double-click-like full layout (tksheet's editor over the cell shows the value; frozen shrunk layout blanked it). Overlay coexistence (open Entry swallowed all arrow clicks, self-perpetuating): edit start restores full layout (arrow off-screen), binder motion returns None while `_editing` or `dropdown.open`, expand restores the same full layout (tksheet's editor over the cell shows the value), `_patched_hide` skips restore while the list is open. Esc-blank: opening the editor scrolls the 4096 px column left while shrunk right-aligned text stays far right — every tksheet close (Esc/FocusOut/click-away) re-scrolls to the value via `_patched_hide_editor_dropdown` (data was always intact; only the next hover masked it). Rejected: separate `ttk.Combobox` row (extra chrome, second source of truth for the same path); custom Listbox popup (duplicates tksheet search/nav/commit — the overflow patch reuses all of it)

### **PathField styling**

`theme.ENTRY_BG_FALLBACK` bg + `theme.FG_DEFAULT` fg + **bold** font (sheet-wide, 1×1 cell); left-aligned by default (`align="w"`), on hover tksheet widget shrinks to `frame − btn_w` via `place(width=…)` + right-aligned (`align="e"`) — same `_field_place_kw` geometry as ConfigSheet; entry-field silhouette distinct from the gray coef_sheet cells; **editing via `ttk.Entry` overlay** (veto tksheet's `tk.Text`), `justify="right"`

### `PathField.set_error(flag)` — search path red on failed scan

`_on_scan_error` → `set_error(True)` (`INVALID_FG` on the 1×1 cell); `_on_scan_ok` / `_on_path_changed` → `set_error(False)` restores `FG_DEFAULT`

### PathField = 1×1 Sheet for display, `ttk.Entry` for editing

Display: left-aligned default; on hover tksheet widget shrinks (`place(width=frame−btn_w)`) + right-align + `xview_moveto(1.0)` — filename ends before button.  Edit: `ttk.Entry` is inherently single-line (no wrapping), native horizontal scroll, cursor always visible.  tksheet's `tk.Text` editor cannot disable wrapping (`table_wrap` is display-only).  Veto via `return None` from `begin_edit_cell` callback

### **Floated PathField on browse rows**

one reusable `PathField` for text + separate `BrowseOverlay` for button; intent-delayed (120 ms); focus strictly opt-in; full edit parity free; button stays at sheet right edge while field text stops at button's left edge; `_do_field_hide` vetoes hide during `f._editing`; edit start/end fire `on_edit_begin`/`on_edit_end` — status-freeze parity with cell editing; `_on_field_edit_end` → `_restore_hover_placement` (show button first, `update_idletasks`, then `f.place` at shortened width)

### `_field_iid` survives hide

`_hide_hover_field` keeps `_field_iid` — `PathField._notify` queues via `after_idle`, so a commit in flight still writes to its row; `_hover_btn` (browse button) is hidden separately

### `TabRail` — no `ttk.Notebook`

page stack + `tkraise()` for zero-theme page selection; rail owns selection, progress, dirty state

### `SheetHoverBinder` reusable mixin

three MT binds + churn veto reusable by PathField and any future sheet-hover site

## tksheet (rendering, cells & tint)

### Horizontal scrollbar is overlaid, not grid-managed

`tcm_gui/sheet/xscroll_overlay.py` patches `Sheet.show/hide` and `MainTable._manage_scroll_bars` so `xscroll` uses `place()` (overlay at bottom) instead of `grid()` row 2. `xscroll_showing`/`xscroll_disabled` semantics are preserved; the table viewport height no longer changes when the scrollbar appears, eliminating the scroll/resize feedback loop. Width is reduced by the vertical scrollbar when it is visible.

### `_apply_edit_value` / `_apply_default_fg` use `overwrite=False`

edit-time restylers pass only `fg` to `highlight_cells`; `overwrite=False` preserves the `bg` that `_apply_styles` set (input.row data cells keep button-face after edits)

### `_apply_validations` — red fg on failed `check`

any cell with `meta["check"] == "exists"` (`input.path`, `input.coefs.path`) gets `theme.INVALID_FG` when the path doesn't exist on disk (glob = red only on zero matches, `~` expanded); empty / `<…>` sentinel values never marked invalid; valid cells restore default-or-normal fg.  `check == "sorted"` rows (`input.time_ranges`, `metadata.time_range`) redden unparseable, order-breaking, or edge-disjoint dates via `_validate_dates`.  The failing row iids land in `_invalid_iids`, so `_node_has_error` propagates the error to every ancestor header (the `input` header reddens for a bad child).  Runs at the end of `load()` and after every committed edit / browse — `_on_end_edit_cell` and `_hover_write` gate on `m.get("check")`, so any future `check` on any cell is colored automatically

### `_on_end_edit` → cascade toggle

Gray/clear fg per cell **+** walk ancestral tree labels (blue/standard); `_fg_default` used for clear side (not `fg=None`)

### ordering `_apply_open()` → `_row_map()` → `_apply_styles()` → `_apply_default_fg()` → `_apply_time_ranges_tint()` → `_apply_combine_tint()` → `_apply_validations()`

invariant: build tree → set open states → compute row map → apply styles → default (blue) cells → warning tint for broader-than-info_devices window → warning tint for combine-disabled `out` rows → red-flag failed path checks → redraw

### **Date placeholder restoration** — hook on `MT.hide_text_editor_and_dropdown`

`_on_begin_edit_cell` clears the dim placeholder so the editor starts empty.  tksheet never fires `end_edit_cell` on a cancelled edit: committing `""` over an already-`""` cell is rejected by `input_valid_for_cell` (`cell_equal_to`).  Every editor-CLOSE path funnels through `hide_text_editor_and_dropdown` (Escape `main_table.py:7613`, Enter/Tab/FocusOut commit `:7647`, click-away `mouseclick_outside_editor_or_dropdown` → `close_text_editor` `:7943`), while `open_text_editor` calls plain `hide_text_editor` — so the hook in `__init__` fires on close only, never mid-open.  `_on_editor_closed` restores the placeholder when the edited cell (from `text_editor.coords`, NOT the selection — Enter moves it via `go_to_next_cell` first) ended up empty.  An empty cell with a **defined default** opens **pre-filled** with it (e.g. metadata `time_range` → live `input.time_ranges[0/-1]`), so a bare Enter inserts the default instead of blanking the cell; click-away after deleting keeps the cell empty.  Tests: `tests/_tcm_gui/test_date_placeholder_edit.py` (real `b1_press`/`double_b1` event paths; needs `focus_force` since `close_text_editor` bails when `focus_get() is None`), `tests/_tcm_gui/test_placeholder_write_untrack.py::TestEmptyDefaultCellPrefill`

### **Ghost placeholder untracked on non-empty writes**

The write-tracking wrapper (`_install_write_tracking`) untracks a cell's ghost whenever a **non-empty** value is written through `MainTable.set_cell_data` — the single funnel for paste, native undo/redo and programmatic writes, none of which enter the begin-edit lifecycle.  Without it the ghost stayed tracked, so `_cell_str`/`get_edited_metadata_setups` masked the written value (`is_metadata_dirty` stayed `False`; Run skipped the device file) and the next begin-edit blanked the cell (focus-out then committed `""`, erasing it).  `CellPlaceholder.show` re-adds right after its own ghost write, so rendering a ghost is unaffected.  Tests: `tests/_tcm_gui/test_placeholder_write_untrack.py::TestWriteUntracksPlaceholder`

### **Two-row system** — internal vs display

`_row_map()` → **internal** rows (all items, even collapsed) for cell-API calls ;  `_walk(visible=True)` → **display** rows (collapsed items compressed out) for event decoding.  `_on_begin_edit_cell` always converts display→internal via `_internal_row(iid)` before `get_cell_data` — prevents reading wrong cell when ancestors are collapsed

### `_walk(visible=True)` → visible-only DFS

`sh.get_children` with `_is_open` check (tksheet `MT.treeview` truth, `_meta["open"]` fallback); collapsed subtrees yield no rows; feeds `_vis` in `_rebuild_row_caches`, used by `_iid_at_row` + `_apply_styles` node-fg updates

### open-state bookkeeping ; `_item_hook` wraps `sh.item()`

tksheet 7.6's getter doesn't expose `"open"` key; every `open_` set call (ours + tksheet arrow toggles) is recorded in `_meta[iid]["open"]`

### auto open state — all-default nodes contract, second level stays contracted

`_apply_open` collapses every container whose `_node_at_default` is true — including the `input`/`metadata` roots — and contracts every second-level container even when it holds overrides. Non-default top-level sections and deeper containers expand, so expanding the second level reveals changed rows immediately; a deeper all-default container still contracts. Runs on every `load()` and metadata-subtree rebuild, so a reload contracts a section returned to defaults and expands one that gained an override. Explicit user expand/collapse is preserved until the next load or tab view-state restore

### `date` independent of `max_col`

coefs parent has `max_col=0`; date formatter/alignment in dedicated section before `max_col` loop, selected by row type (`has_date`, `check=="sorted"`) rather than stale `date_cols`

### Display vs storage

tksheet `formatter` is the only display layer: raw numeric cells stay float64/int (edit prefill uses `repr`), raw date cells are `datetime` with seconds; `_cell_str`/write-back read raw. Date display is `YYYY-MM-DD HH:MM` (clipboard ISO-T seconds); unparseable text stays a string so validation can redden it. Never use `invalid_value`/`NaT` for dates

### **Coordinate-less edits accepted in `_on_edit`**

Index (row-text) edits carry only `row`, header edits only `column` — both live and as undo/redo replays (tksheet `event_dict` initializes both `None`; `mod_event_val` overwrites only the coordinate it is given). `_on_edit` accepts such texts as-is right after the empty-check, before any row/column-dependent logic: skipped iid mapping also shields replay events, whose `row` is internal-row space. Rationale: replayed texts carry values validated on entry; vetoing them would make label undo a silent no-op (modification popped, nothing restored), and a non-empty restore replay would hit the `max_col` guard with `row=None` (`TypeError: '>=' not supported between instances of 'NoneType' and 'int'`). Tests: `TestOnEditCoordinateless` in `tests/_tcm_gui/test_sheet.py`


### `_apply_combine_tint` warning on combine-disabled `out` rows

full mode showing a thin YAML auto-saved in simplified mode (`db_path: ~`, `dt_bins: [0]`) made the `Combining N probes` stage a silent no-op — the tint mirrors the `tcm.processing._combine_probes` skip guards per row (`_COMBINE_ROW_WARN`, live `_cell_str` reads; ghost cells keep their own dim fg), logs `Combine disabled — …` once per application, re-applied at load and via `after_idle` when one of the rows is edited. `_combine_paths_expected` gates the empty-path reason: before Scan no generated target is resolvable, so the empty default carries no warning; after `input.path` is known a cleared `out.*_path` warns (localized `sheet.combine.*` text) that the combined file will not be written. `_clear_sheet_rows` drops stale `_ph` positions before every rebuild so a real path cannot be masked as an empty ghost.

### **Held `input.time_ranges` default**

the file-edge window is held in `_data_time_ranges` (`None` = not read, `[]` = read/no edges); `load()` preserves it on same-path reloads and invalidates it when `input.path` changes. `_default_input_time_ranges` prefers that data window and uses metadata `time_range` only as fallback — config `time_ranges` (the metadata-sync result) never becomes the GUI default. Lazy fill reads edges even when config `time_ranges` already exists, so config/metadata cells stay normal-colored while the hidden data window restores on Enter/double-click. Broader start/end endpoints warn independently; the row label uses the same state (warning over blue) so header and cells cannot disagree. Tests: `TestInputTimeRangesDefaultPrefill`, `TestTimeRangesDefaultWindow`, `TestMetadataConfigDataDefault` in `tests/_tcm_gui/test_placeholder_write_untrack.py`

### `meta_date_cols` explicitly, not `as_date`

metadata dates override alignment; `as_date` is the shared tolerant parser behind validation and `display_date`

## Metadata

### **Metadata node — nested `setup` levels**

several intervals (nested `info_devices.yaml` entry) render autonumbered `setup` sublevels under `metadata` (labelled by station keys); a single interval stays flat. Model: `_setups = [[num, 11-array], …]`, `_metadata` property-aliases the first array (scan/App call sites unchanged). `App._write_metadata` writes `get_edited_metadata_map()` (all station keys) instead of a single stem-derived sid

### **Metadata write-back keeps YAML scalar types**

`_meta_pairs.to_storage` starts from the loaded `base` array, so an unchanged int `point`, quoted `"1"` symbol or `"007"` comment survives verbatim; only `NUMERIC_IDXS` cells are parsed by `display_to_val` (accepting `nan`/`inf`). Placeholder constants and the trailing-tail trim come from `meta_finder.io_info_files`; a non-placeholder extended tail (indices 11–13) is preserved. Tests: `tests/_tcm_gui/test_meta_pairs.py`

### **`Insert rows above/below` intercepts on metadata/setup**

`MT.rc_add_rows` is shadowed (instance attr) by `_init_metadata_node`; `_on_cell_select` records `_rc_sel_iid` as the rc target oracle. Only when the `metadata` root or a `setup` node is selected does the mixin split (`split_setup`) instead of the native row insert: the copy is pinned to the shared boundary (`above` ⇒ `time_range[1] := [0]`, `below` ⇒ `[0] := [1]`) and gets the next free integer (`1` for a fresh flat split; flat rows first move into node `0`). Elsewhere the native command runs unchanged. Menu presentation is patched, never replaced (`tcm_gui/sheet/popup.py::install_menu_patch`, once per sheet): unsafe bindings off via `disable_bindings` (sort + native column insert — columns are append-only; tksheet rebuilds menus per popup from flags, re-disabled after each `enable_bindings(["all"])` in `load()`), the append-only extras are registered here as *Add column*/*Add row* (`sheet.insert_col`/`sheet.insert_row` values), per-popup refresh of labels **and** enabled state on all four menus (`RowPolicy`: split labels on meta/setup; insert disabled on paired leaves, top-level nodes, user rows; `Delete` only for self-added rows/trailing columns; everything disabled when readonly). The pre-popup hook (`MT/RI.extra_rc_func`, chained) also refreshes `_rc_sel_iid` from the right-clicked row so the oracle is never stale

### **Row-mutation authorization, no silent holes**

One `RowPolicy` verdict drives menu state, the `rc_add_rows` shadow and the `SheetGuard` wrappers on tksheet's real delete methods (`Sheet.del_rows`+aliases/`del_columns`+alias, `MT.delete_rows`/`delete_columns`) plus `MT.rc_add_columns` (always denied) — deny rings `bell()` and returns `None`. `Sheet.insert_rows`/`insert_row` deliberately stay open: user inserts funnel through vetted paths while programmatic tree construction (`Sheet.insert`, fixtures) keeps working. Bypass via `host._loading` or nestable `_guard_suspended` (`_rebuild_metadata_rows`, `_restore_group`, `bridge.group()`). Post-insert structure hook (`extra_end_insert_*_rc_func`) rebuilds row caches + clears hover status so the next hover can't publish a shifted row's message

### **Rebuild clears rows in internal row space**

`ConfigSheet.load()` and `_rebuild_metadata_rows()` rebuild the tree from scratch. `_clear_sheet_rows` (`sheet/rows.py`) forces all internal rows displayed, deletes exactly `len(MT._row_index)` data-indexed rows, then clears leftover `data`/`displayed_rows`/`_row_index`/`RI.rns`; `total_rows()` is only a size hint, never the delete bound. This closes the treeview `IndexError` when a stale data list makes `total_rows() > len(_row_index)` (simplified→full mode switch). `_rebuild_metadata_rows` also skips absent iids instead of passing `row_map.get(iid, -1)`, which would delete the last row via Python negative indexing. Tests: `tests/_tcm_gui/test_full_mode.py::TestRebuildRobustness`

### **Cross-tab metadata sync for same-identity tabs**

When several tabs reference the same device file + pcid, a metadata mutation on any one fans out to all same-identity peers instantly. Identity key: `(device_path, pcid)` — the *edited* root cell (browsing a file on one tab detaches it) and the canonical probe id. `App._on_metadata_changed` reads edited cell values via `get_edited_metadata_setups` (NOT `src._setups` — the internal model is only updated on structural changes, while cell edits live in the tksheet), then calls each peer's `apply_metadata_setups(setups, dirty=src.is_metadata_dirty())` — the dirty flag propagates so a clean peer becomes dirty when it receives an edit, `_apply_metadata_dirty_label` refreshes the `metadata*` label, no echo via `_sync_guard`. **Write dedup**: `_write_metadata` collects from ALL dirty tabs but dedups by `(pcid, station_id, tuple(array))` — synced tabs with identical content produce a single YAML node, not N duplicates. Hash guard (`_meta_snap`) leaves coef-only edits silent; undo/redo notifies after native/group delegation. Each tab keeps its own undo history — peers receive only the resulting state. Tests: `test_metadata_sync_*`, `test_write_metadata_dedup_by_values` in `tests/_tcm_gui/test_metadata_sheet.py`

## Dirty tracking & undo

### dirty tracking: revision-guarded snapshot compare

`MainTable.set_cell_data` wrapped once (`_install_write_tracking`) bumps `_rev` on every value-changing write (edit commit, native undo/redo, paste, programmatic writes) — no-op writes stay silent so ghost/tint refreshes don't poison the fast path; `is_dirty` answers clean in O(1) while `_rev == _snap_rev` (the 300 ms poll reads nothing), else compares `_data_snapshot()` vs `_snap` once and re-arms the guard when the write was a revert (`_snap_rev := _rev`).  Metadata rows are excluded from the snapshot — `is_metadata_dirty` tracks them separately.  Tests: `tests/_tcm_gui/test_dirty_revision.py`

### **Group undo joins the native chronology, no second undo system**

`tcm_gui/sheet/undo.py::GroupUndoBridge` coalesces each split rebuild into one marker (`metadata_split` with `before`/`after` snapshots from `MetadataNodeMixin._snapshot_group`/`_restore_group`) on `MT.undo_stack` — rebuild fragments are discarded via a scratch-deque swap (`suspend_native_pushes`, redo pinned), then redo is purged (native new-edit semantics). `MT.extra_begin_ctrl_z_func` restores the snapshot and vetoes the native inversion (which cannot replay the payload — `try_binding` only vetoes via exception); anything else delegates to tksheet. Sketch API `MetadataTree(sheet, rows=…) → GroupUndoBridge → install_menu_patch` (`MetadataTree` is a facade over the `ConfigSheet` host, which satisfies the protocol directly)

### **Bulk paste/undo refresh**

single-cell commits restyle through `end_edit_cell`, but paste and native undo/redo bypass it — `_install_bulk_refresh` chains tksheet's `extra_end_ctrl_v_func`/`extra_end_ctrl_z_func` and schedules one `_post_write_refresh` (time_ranges tint, combine tint, metadata label, validations, metadata notify), so a multi-cell paste repaints the warning like N single edits. Tests: `TestPasteRefreshesTimeRangesTint` in `tests/_tcm_gui/test_placeholder_write_untrack.py`

### Dirty tabs → rail cell `*` in top-left corner via `set_dirty(dc, dm)` (config-only `CONFIG_TREE_BG`, meta-only `META_TREE_BG`, both `FG`)

rail is the sole dirty indicator

## Clipboard

### `Ctrl+C` → RTF + HTML + plain on clipboard

`_rtf_clipboard.copy_rich` serializes the tag-colored ``tk.Text`` holding the selection — the log and the status ``MarkdownLabel`` (both may be unfocusable; the root-level ``<<Copy>>`` handler picks the event widget if it is one of them, else the surface carrying a ``sel`` tag); bound on root `<<Copy>>` (not `<Control-c>`), writes CF_RTF + HTML Format + CF_UNICODETEXT, retries `OpenClipboard` on contention, falls back to plain text on `ImportError` or exhausted retry

## Help system

### **Bare filesystem paths auto-link in `MarkdownLabel` and the log**

link root = **device_dir** of the scanned anchors (`App._device_anchors` via meta_finder; their `common_ancestor` for multi-device scans — narrowing to the first would drop the others), falling back to `paths.link_root` — the anchor `_raw`'s parent when the field points into one; cached per field value since device_dir changes on re-browse/`input.path` edits; detection accepts absolute paths with a 2–4 alnum extension (files) or a real directory on disk — `tcm_gui._allowed_paths` keeps false positives out (space terminates the tail; the allowed dir itself is matched literally via `re.escape`, so *its* spaces are fine); **the allowed root (cruise dir or device dir) also matches and links on its own — the device dir is clickable, not only the paths beneath it**; files display shrunk to the file name, dirs in full; the full path travels in a `file:` URI — as the span tag (`MarkdownLabel`) or a `link:<URI>` data tag (`LogText`, same convention, no bookkeeping); explicit `[text](url)` spans never re-split; a `LogText` match containing `//` links only its part before the first `//` (linkability itself is never relaxed — the tail stays plain); hovering a log link always replaces the status text with the full target as a literal link span (`_set_status(display, raw=True, link_url=url)` — display text equals the target, clickable, still subject to the dwell-linger handoff so no stale tip lingers; a full-display dir link must not leave the previous `log.status` hint behind); the render-level hover row below the status text (`_show_link_hover` → `set_hover_line(text, url)`) serves status-label-internal links and is skipped when that link's displayed text already equals the target (`link_text_for_url`) — so hovering the full path just revealed in the status text adds no duplicate row on the next line; About still shows its hover target in the main status bar via shared `bind_link_hover`. `open_md_link` routes `file:` URIs through the shared `open_os_target` (`startfile`/`open`/`xdg-open` — Darwin fixed) → the OS-associated application, not the doc viewer

### **HDF5/NetCDF lines filtered when H5 unavailable**

`_help._clean_text` drops lines containing `HDF5`/`NetCDF` (case-insensitive) from status/tooltip text when `_constants.H5_AVAILABLE` is `False` — keeps GUI text relevant to the no-h5 distribution without separate doc variants. Single-line cells (e.g. `input.tables`) become empty and fall through to key/label

### **Dwell tooltip**

`_arm_dwell(text, anchor)` schedules `after()` on hover-enter; `anchor` frozen via lambda so ``_show_dwell_tip`` applies what is actually shown; `_dwell_widget` prevents re-arming on motion within same widget; stays while hovered — while a tip owns the label, any debounced switch (`_apply_status(text, anchor)`, 0.3 s) waits out the `_DWELL_HIDE_MS` = 3 s linger before the new text+anchor applies (a pending arm from the new row stays untouched); cleared on Esc / `_hide_tip()`. `<Leave>` cancels ONLY when the pointer leaves the dwelling widget's hierarchy — moving to the widget's edge, an ancestor frame, or the root background (gap between widgets) does NOT dismiss the tip (`_pointer_in_dwell_hierarchy` walks up from `_dwell_widget` to detect this). Error tips (`_tip_active`) take precedence. ConfigSheet cells provide detailed body via `_hover_detail` → `_resolve_detail` and F1 anchor via `_f1_anchor_for_iid`

### `_on_cell_status` wraps ConfigSheet callback

App reads `cs._hover_detail` DURING the callback to arm the dwell — `_publish_status`/`_on_tree_motion` therefore assign `_hover_detail` BEFORE calling `on_hover_status` (assign-after-call would arm the previous row's detail — P_t showing the coefs-priority text, kVabs showing P_t's Detailed)

### **Status uses section lead-in, not table row**

`_publish_status`/`_on_tree_motion` call `section_body_short(help_for_path(path))` which prefers the `###` section lead-in text over the table-row last cell — the lead-in is typically more descriptive (e.g. `input.calib.g0xyz` shows "Vector `[Ax, Ay, Az]` at known zero tilt" instead of "when the instrument hung level"). Falls back to `entry.short` when no `###` section exists

### **Status links open localized doc**

`_status_lbl.set_text(base=…)` uses `doc_path(resolve_lang())` (not `doc_path()`) for all three surfaces (debounced status, error tip, dwell tip) — an anchor link in a Russian status opens `config_reference_Ru.md#anchor`, not the English file where the anchor would not scroll

### **`[↓](#anchor)` links stripped from GUI text**

`_help._clean_text` removes arrow-only `[↓](#…)` links at parse time — the marker means "see detailed section below" in the HTML doc but has no useful display text in a status bar/tooltip. All display paths benefit (status, tree hover, dwell/error tooltips)

## Testing / infra

### **GUI test isolation** (`tests/_tcm_gui/conftest.py`)

`theme.apply_theme_defaults` mutates theme module globals in place, so the autouse `_restore_theme_globals` fixture snapshots `theme._GLOBAL_KEYS` + `TAG_COLORS` per test and restores them — theme state never leaks between tests (a dark palette would flip later light-color assertions)
