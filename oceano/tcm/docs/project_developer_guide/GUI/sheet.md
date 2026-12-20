# GUI `sheet/` package

Module map of [`src/tcm_gui/sheet/`](../../../src/tcm_gui/) — `ConfigSheet`
composition root + per-concern mixins.  Companion pages: [GUI `app/` package](app.md) ·
[GUI Architecture](architecture.md) — index: [GUI Internals](_index.md).

## Module map

### `sheet/__init__.py` — composition root

Wires the tksheet widget (root `__init__`, incl. the `CellBoundaryColumnResize` from `sheet/resize.py`), builds the tree from a config dict (`load()`/`_build_*`/`_ins*`), owns the item-hook open-state oracle (`_item_call`/`_open_intent`/`_commit_open`) and dirty tracking — **row-space resolution and the edit lifecycle live in `sheet/rows.py` / `sheet/edit.py`**.
Two independent dirty flags (separate Run writes): `is_dirty` covers coefs (values + dates + `input.path`; `_data_snapshot()` vs `_snap`, both iid-keyed, retaken together by `load()`/`mark_clean()`/`_rebuild_metadata_rows()`), and `is_metadata_dirty` covers the metadata node.  `_data_snapshot()` skips `is_metadata*` rows so a metadata edit never marks the coefs dirty (no spurious run-YAML rewrite).

It captures the date cell (tksheet col `_DATE_PH_COL`) of date-only coef rows (`coefs`/2d/1d parents, `max_col=0`) via `_cell_str`, so a coef-date edit marks the tab dirty.

`is_metadata_dirty()` is True when metadata rows differ from the snapshot **or** when the metadata is autofilled for an absent `info_devices.yaml` (`_metadata_unsaved` set in `_build_metadata` when `md_list is None` **and** the derived `metadata` path is non-empty — a real cruise stub is dirty from load, so the absent file gets created on Run; the derived-path guard keeps the default page, no `input.path` → `_path==""`, clean).  A new stub for a real cruise is dirty from load so the tab shows `*` in the top-left corner (`_apply_metadata_dirty_label` runs at the end of `load()`/`_rebuild_metadata_rows()` after the snapshots) and `App._write_metadata`'s dirty branch picks it up (the `file_absent` fallback is the safety net for not-yet-dirty pages); the default page stays clean.

`App._poll_dirty_tabs()` forwards `is_dirty` and `is_metadata_dirty` separately to `TabRail.set_dirty(dc, dm)` — both members must be **called**; a bare bound method is always truthy, so referencing `is_metadata_dirty` without `()` would store the method object in rail state and render `*` on every tab forever.

Composes seven mixins (external imports unchanged — `ConfigSheet` MRO is their order): `sheet.tint.SheetTintMixin`, `sheet.style.SheetStylesMixin`, `sheet.hover.SheetHoverMixin`, `sheet.metadata_node.MetadataNodeMixin`, `sheet.rows.SheetRowsMixin`, `sheet.apply.SheetApplyMixin`, `sheet.edit.SheetEditMixin`.

#### Metadata node

Top-level `metadata <info_devices.yaml>` (browseable path row, `check=exists`, `browse=True`) + 6 paired children (`point,symbol|sea depth,h_above|lat,lon|time_range|burst_dt/t|comment` from `tcm/_meta_pairs.PAIRS` 11-array).  Empty cells show gray example ghosts via `CellPlaceholder` (`_meta_pairs.EXAMPLES`: `P3, 7.5, ↟, 54.62, 19.84, 2026-07-11T12:20:12, 60, 600, deployment note` — `get_edited_metadata` reads ghost as `""` → `~`), `time_range` columns are `has_date` validated.  Public getters (`get_edited_input_path`/`is_path_valid`/`get_edited_metadata`) read via `_cell_str` — ghost never leaks as real data; deletion via the floated field commits `""` and the ghost is restored by `_restore_placeholder`.

#### Metadata node mixin

The whole node lives in the `MetadataNodeMixin` in `tcm_gui/sheet/metadata_node.py` (module docstring is the contract) — `sheet.ConfigSheet` mixes it in and calls `_init_metadata_node()`; the model is `_setups = [[num, 11-array], …]` with `_metadata` a property alias for the first array (scan/App call sites unchanged).  A single interval renders flat paired rows; several (nested `info_devices.yaml` entry) render autonumbered `setup` sublevels labelled by station keys.  `App._write_metadata` writes `get_edited_metadata_map()` (all station keys, preserving nesting) instead of one sid derived from stem order.

The sheet's built-in *Insert rows above/below* (`MT.rc_add_rows`) is intercepted via the mixin's `split_setup` (metadata root or `setup` node selected; `_rc_sel_iid` recorded in `_on_cell_select` as the rc target oracle): the copy is pinned to the shared boundary (`above` ⇒ `time_range[1] := time_range[0]`, `below` ⇒ `[0] := [1]`) and numbered with the next free integer.

Menu integration is patch-once in `tcm_gui/sheet/popup.py` (`install_menu_patch`: sort bindings off, append-at-end extras, per-popup *Insert setup N above/below* relabel via the `MT/RI.extra_rc_func` pre-popup hooks, i18n `sheet.insert_setup_above/below`); each split coalesces into one native-chronology undo step through `tcm_gui/sheet/undo.py::GroupUndoBridge` (`_snapshot_group`/`_restore_group` protocol, no second undo system).

#### Dirty tracking

Revision-guarded snapshot compare (`_install_write_tracking`): `MainTable.set_cell_data` is wrapped once at construction — the single funnel every value write passes through (edit commit, native undo/redo/paste, ghost/tint refresh, direct programmatic writes) — and bumps `_rev` only when the stored value actually changes, so ghost/tint rewrites stay silent.  `is_dirty` answers clean in O(1) while `_rev == _snap_rev` (no O(rows) tksheet re-read on the 300 ms `_poll_dirty_tabs` tick); when the revision moved it compares `_data_snapshot()` vs `_snap` once and, if the write turned out to be a revert (undo restored the snapshot value), re-arms the fast path by advancing `_snap_rev`.  The verdict is always identical to the pure comparison — tests: `tests/_tcm_gui/test_dirty_revision.py` (fast path reads zero snapshots; direct writes and native undo mark dirty; metadata-only edits stay coef-clean).  `_take_snapshot()` (called by `load()`/`mark_clean()`/`_rebuild_metadata_rows()`) re-captures `_snap` and `_snap_rev` together.  A **non-empty** write also untracks the cell's ghost placeholder — paste, native undo/redo and programmatic writes bypass the begin-edit lifecycle, so a lingering ghost would mask the value on read (`_cell_str`/`get_edited_metadata_setups`) and blank it on the next edit.

#### Edit-commit post-refresh

`_on_end_edit_cell`: one `_post_edit_refresh` idle callback per cell commit — apply-box resync then validation re-run, order preserved (sync boxes → validate).

#### Cross-tab metadata sync

When several tabs reference the same device file + probe id (pcid), a metadata mutation on any one of them fans out to all same-identity peers instantly.  Identity key: ``(device_path, pcid)`` — the *edited* root cell (browsing a file on one tab detaches it) and the canonical probe id (different file or different probe ⇒ independent configs).  ``App._on_metadata_changed`` resolves the key via ``_metadata_identity`` and reads the source's edited cell values via ``get_edited_metadata_setups`` (NOT ``src._setups`` — the internal model is only updated on structural changes, while cell edits live in the tksheet), then calls each peer's ``apply_metadata_setups(setups, dirty=src.is_metadata_dirty())`` — the dirty flag propagates so a clean peer becomes dirty when it receives an edit, and ``_apply_metadata_dirty_label`` refreshes the ``metadata*`` tree label; no echo via ``_sync_guard``.  Publication points: value edit (``_on_end_edit_cell`` skips coef-only edits via ``_meta_snap`` hash guard; root-path browse is skipped — its reload notifies after rebuild), split (``split_setup``), native undo/redo of value edits (``sheet/undo.GroupUndoBridge._hook``), group undo/redo of splits (``_undo_group``/``_redo_group``), and browse reload (``_reload_metadata_from``).  Each tab keeps its own undo history — peers receive only the resulting state, not the chronology.  Coef-only edits never publish (hash guard); absent-file autofills on one tab propagate to peers (deterministic last-edit-wins, matching ``_write_metadata`` merge).

#### Plot preservation on same-path reloads

`load(..., preserve_plot=True)` (post-Run reload, lazy metadata fill, coefs browse reload) skips `_destroy_time_plot` and `_clear_sheet_rows`'s plot teardown, keeps `xlim`/`ylim` and the `PhotoImage`, then schedules a non-destructive page refresh for the same window.  A normal `load()` (new page or mode switch) still rebuilds the plot from scratch; any `load()` during Run preserves it regardless.

### `sheet/resize.py` — cell-boundary column resize

`CellBoundaryColumnResize` (plain class owning its sheet binding — not a mixin): column resize from selected cell boundaries without a visible header; cells enable the boundary to their right; `_safe_select` helper swallows stale-row `IndexError`.

### `sheet/plot.py` — interactive raw-data plot lifecycle

Paging, source discovery, previews and the plot data model: [Interactive Time Plot](plot.md).

### `sheet/rows.py` — row-space caches, selection residency, column geometry

`SheetRowsMixin`: tree walk + caches (`_walk`/`_is_open`/`_rebuild_row_caches` → `_int_row_of`/`_vis`), rebuild clearing (`_clear_sheet_rows` — delete by authoritative `MT._row_index` internal indices, never by `total_rows()` or display rows, then clear leftover data/display/tree-index state), row-space brokers (`_row_map`/`_iid_at_row`/`_internal_row`, `_detect_row_space`/`_raw_hit`/`_hover_resolve`/`_raw_col`), selection residency (`_on_cell_select`, overflow redirection `_redirect_overflow_*`, `_is_date_only_row`/`_is_container_row`), column geometry (`_col_widget_x`/`_col0_widget_x`/`_fit_date_cols`/`_stretch_last_col`/`_do_stretch_last_col`), tree-column extras (`_insert_col_at_end`/`_add_row_child`/`_on_tree_col_click`).

### `sheet/apply.py` — instant-apply trigger boxes

`SheetApplyMixin`: `_calib_iid`/`current_coef`/`get_instant_cells`/`apply_pending`/`apply_state`/`calib_blocking`, checkbox rendering (`_make_apply_cb`/`_set_apply_box`/`_sync_apply_boxes`), clear/write (`clear_instant_trigger`/`write_instant_rz`/`write_instant_shift`); `_INSTANT_KINDS` registry (`g0xyz`|`coordinates`|`azimuth_add`).  `current_coef` reads the **live** sheet value (full precision) for `Ag`/`Cg`/`azimuth_shift_deg` — instant applies must add to the loaded value, not to the changed-only `get_edited_coefs()` patch (regression: a loaded 180° was replaced by 0 + declination on the first click, then accumulated on later clicks).  Writes bypass `end_edit_cell`, so they restyle cells/ancestors through `_apply_edit_value`; `azimuth_shift_deg` has no date cell, so `_stamp_instant_date` records its ISO-T date in `_date_overrides` (merged by `get_edited_dates`, cleared by `mark_clean`).  `_calib_undo` wraps an apply in `GroupUndoBridge.group_cells`, so Ctrl+Z/Ctrl+Shift+Z restore all changed cells plus overrides/dates/boxes as one step.

### `sheet/edit.py` — edit lifecycle + coef-date machinery

`SheetEditMixin`: tksheet edit hooks (`_on_edit`/`_on_begin_edit_cell`/`_on_end_edit_cell`), coef-date propagation (`_update_coef_date`/`_recompute_coefs_date`/`get_coefs_date`, `_COMMON_DATE_FOR` bias sharing), `_after_column_resize`.  `_on_begin_edit_cell` clears the ghost then, for any empty editable cell with a defined default (`time_range` → `input.time_ranges[0/-1]`, browse paths → their dataclass/locator default), returns `edit_text(default)` — full-precision float `repr`, seconds for dates — before the browse reroute, so a bare commit inserts it.  `_on_edit` normalizes every parseable date cell through `_cell_spec.display_date`; sorted rows keep unparseable text for `_validate_dates` red tint, while a single coef date rejects it.  `get_edited_dates`/`get_coefs_date` canonicalize back to ISO-T for storage.

### `sheet/tint.py` — defaults, tint, placeholders, live sync

`SheetTintMixin`: `_cell_str` (ghost→`""`; otherwise the **raw stored** value — full-precision numeric or `str(datetime)` with seconds — display rounding lives only in `sheet/style.py` formatters), `_node_label_fg` (header priority `error > warning > default > normal`; shared by `_apply_styles`, edit ancestry and `_apply_node_label_colors`),

`_own_cols` (scalar vs `time_ranges` sizing), `_time_ranges_iid`/`_sheet_time_ranges` (live sheet window), `_time_ranges_meta_window`/`_time_ranges_relation`/`_time_ranges_broader_ends`/`_time_ranges_detail` (equal/broader/differs and independent start/end flags recomputed on every hover/edit — no scan-time cache), `_metadata_time_range_default` (`time_ranges[0,-1]` for cell and node tint), `_default_input_time_ranges` (held `_data_time_ranges` first, metadata fallback; config `time_ranges` never becomes the default), `_metadata_time_range_edges` (positional journal edges for the scan-generated overlay),

`load(newly_generated=True)` (overlays `input.time_ranges[0]` and the last pair's second value with existing journal edges while keeping the data edges as the held default; sets `_newly_generated_overlay` so the next Run writes the overlay to the YAML even though the sheet is clean),

`_default_for_cell` (metadata empty→`""`, calib empty-list→`""` per cell — empty means at-default; **coefs path cell** → `input.coefs.path` dataclass default only when that file exists, so it tints gray at default and the validation pass restores `CELL_DEFAULT_VAL_FG`; **metadata root path cell** → computed `device_dir/info_devices.yaml` so an existing default-path cell tints gray, an absent one stays normal-colored (new file to be saved), not red, via `_apply_validations` `check=exists`; **input path cell** → the loaded run-YAML `input.path` (no schema default) so clearing restores the loaded value and an unchanged cell tints gray when that path exists), `_node_at_default` (ghost-aware; empty metadata subtree → blue unless the target file is absent/new — then dirty normal; locator cells skipped so node labels reflect data, not the pointer), `_apply_default_fg`/`_apply_edit_value`/`_apply_end_edit_style`, placeholders `_placeholder_for`/`_apply_placeholders`/`_restore_placeholder`/`_on_editor_closed`, sync tint `apply_time_ranges_sync_status`/`_apply_time_ranges_tint` (per-cell: broader endpoint warning, data default blue, else normal; validation runs last so invalid dates stay red).  `_PH_BY_FIELD` registry lives here.

**input.path** gray tint (in `_apply_styles._apply_validations`): additionally gray when the input file stem matches the page config stem per `format.pcid_key` — a same-identity differently-spelled file (e.g. `i_p05` ≡ `i_p5`) still reads as default; a `-backup`/renamed file or a different probe does not (comment must match, see `docs/reference/io_formats.md`).

**empty→default** (in `_apply_edit_value`): only an Enter commit with `restore_default=True` fills an empty cell's non-empty default via `set_cell_data`; Delete/click-away keeps it empty so the writer stores `None`/`RESET`.  The ghost is untracked first so the written default reads as real data; no reload callbacks fire (reloads only on explicit browse or non-empty manual edit).  `_on_begin_edit_cell` opens any empty cell with a defined default pre-filled (except single coef date cells), so double-click/F2 also restores it.

### `sheet/hover.py` — hover status + floated PathField overlay

`SheetHoverMixin`: status publication (`_publish_status`/`_clear_status`, tree vs data `_help_candidates`/`_resolve_detail`/`_coefs_status_hint`/Shift), F1 anchor resolution (`_f1_anchor` — selected row via `sh.tree_selected`, or if nothing selected the mouse inside the dwell tooltip widget via `_pointer_in_field`; `_f1_anchor_for_iid` shared resolution for status-label hover; `_help_candidates` fan-out + `meta["parent"]` walk, dispatched by `App._on_f1_help`), floated browse-row overlay (`_ensure_hover_field`/`_show_hover_field`/`_field_place_kw`/`_btn_place_kw`/`_pointer_in_field`/`_hover_read`/`_hover_write`/`_hover_btn_status`/`_restore_hover_placement`/schedule/hide) — `PathField` empty commits propagate to `_hover_write` which writes `""` + ghost, motion branch refreshes `f.set(_hover_read())`.

### `sheet/style.py` — alignment/widgets, node fg, cell validation

`SheetStylesMixin`: `_apply_open` (contract every all-default container and every second-level container, expand non-default top-level/deeper ones), `_cell_spec_for` (numeric metadata via `_meta_pairs.NUMERIC_IDXS`), `_apply_styles` (tree fg via `_node_label_fg` — error>warning>default>normal — browse bg, date align; `_NUMBER_FMT` keeps raw float64 and displays `any2str` ≈6 significant digits, `_DATE_FMT_OPTS` stores `datetime` with seconds and displays `YYYY-MM-DD HH:MM` while unparseable text stays a string for red validation), `_apply_validations` (red `check:"exists"` via `_cell_str` — ghost skipped, sentinel-aware; `check:"sorted"` date rows via `_validate_dates` — red on unparseable (`_cell_spec.as_date`), order-breaking, or edge-disjoint cells, valid cells restore default/warning/normal; failing iids go to `_invalid_iids` and the pass repaints node labels so ancestors redden), `_path_exists` (``~`` + glob; the probe-aware `input_path_exists` fallback runs for data extensions only, so a metadata YAML or coefs path is never parsed as a probe name).  Metadata rows share the node bg from column 0
through the last `meta_date_cols` entry.

## Type-aware cell rendering

`ConfigSheet.load()` always receives the full `Config` dataclass as
`config_root` (both modes).  Each cell's type is resolved via
`_cell_spec.spec_for_path(config_root, path)` — variant sets come from the Hydra
dataclass itself (`Annotated[str, SomeStrEnum]`), never from a GUI path table:

| CellSpec.kind | Rendering | Example fields |
|---|---|---|
| `"bool"` | tksheet checkbox | `program.b_interact` |
| `"enum"` | tksheet dropdown | `program.return_`, `program.verbose`, `program.use_h5`, … (fixed-set + Enum-typed fields) |
| `"text"` | left-aligned | `input.path`, `out.text_path`, `program.log` |
| `"number"` | right-aligned (default) | `input.calib.azimuth_add`, coefs matrices |
| `"date"` | right-aligned | `datetime` fields |

An **all-bool dataclass** (e.g. `out.vsz_targets: VszTargets`) is not expanded
into child rows: `_cell_spec.bool_fields_for_path` returns its field order and
the row holds one checkbox per field in sequence, each labelled with its Hydra
field name; `sheet.patch` writes the cells as `<path>.<field>` overrides.

The `path` stored in `_meta[iid]["path"]` is the dotted Hydra path (e.g.
`"program.return_"`, `"out.dt_bins"`).  Resolution walks the dataclass
tree using `dataclasses.fields` + `get_type_hints(include_extras=True)`.
`Annotated`, `Optional`, and `Union` are unwrapped by `_cell_spec._unwrap`.

## Scan-seeded input.min / input.max

Scan publishes `Runtime.scan_columns` (exact `input.path` → canonical data
columns) and applies it in `AppPagesMixin._apply_scan_result` by merging empty
`{column: None}` leaves into `input.min` / `input.max`; existing user values
are preserved.  For a legacy/unscanned tab, `ConfigSheet.ensure_columns_for`
inserts the same rows lazily, **only in full mode** — simplified mode never
reveals `input.min`/`input.max`.  Inserted rows bypass `load()`'s styling chain,
so the lazy path repaints them through `_apply_styles`, `_apply_default_fg`,
`_apply_node_label_colors`, and `_apply_validations`.  Empty `min`/`max` nodes
no longer create a synthetic `lazy_placeholder` (“…” ) child: an unscanned node
simply stays empty until the real column rows arrive.  Legacy
`lazy_placeholder` metadata remains excluded from `sheet.patch.is_skipped` and
`_data_snapshot` for old trees.

## Filter min/max symmetry

`ConfigSheet._build_filter` renders `filter` specially: `filter.min` and
`filter.max` share one key registry (schema `filter.max` defaults + keys present
in either limit).  Both limits are therefore editable for the same process
variables — `filter.max` keeps its `g_minus_1`/`h_minus_1` defaults while
`filter.min` gets the same blank rows.  Empty leaves stay empty cells and are
skipped by `build_patch`; no fake “…” row is rendered for filtering.

## tksheet cell mechanics

- **Horizontal scrollbar is overlaid, not grid-managed.** `sheet/xscroll_overlay.py` patches `Sheet.show/hide` and `MainTable._manage_scroll_bars` so `xscroll` uses `place()` at the bottom instead of `grid()` row 2; `xscroll_showing`/`xscroll_disabled` semantics are preserved and the table viewport height no longer changes when the scrollbar appears (killing the scroll/resize feedback loop). Width shrinks by the vertical scrollbar when visible.
- **Edit-time restylers use `overwrite=False`.** `_apply_edit_value`/`_apply_default_fg` pass only `fg` to `highlight_cells`, preserving the `bg` set by `_apply_styles` (input-row data cells keep button-face after edits).
- **Cascade toggle on edit end.** `_on_end_edit` resets gray/clear fg per cell and walks ancestral tree labels (blue/standard); the clear side uses `_fg_default`, not `fg=None`.
- **Load styling order** is the invariant `_apply_open()` → `_row_map()` → `_apply_styles()` → `_apply_default_fg()` → `_apply_time_ranges_tint()` → `_apply_combine_tint()` → `_apply_validations()`: build tree → open states → row map → styles → default (blue) cells → broader-window warning → combine-disabled warning → red path/date checks → redraw.
- **Two row spaces.** `_row_map()` → internal rows (all items, collapsed included) for cell-API calls; `_walk(visible=True)` → display rows (collapsed subtrees compressed out) for event decoding. `_on_begin_edit_cell` converts display→internal via `_internal_row(iid)` before `get_cell_data`, so a collapsed ancestor cannot make it read the wrong cell.
- **Open-state bookkeeping.** tksheet 7.6's `sh.item()` getter exposes no `"open"` key; `_item_hook` wraps it and every `open_` set (ours and tksheet's arrow toggles) is recorded in `_meta[iid]["open"]`.
- **Auto open state.** `_apply_open` contracts every all-default container (including `input`/`metadata` roots) and every second-level container even with overrides; non-default top-level and deeper containers expand. It runs on every `load()` and metadata rebuild, so a reload contracts a section returned to defaults and expands one that gained an override. Explicit user expand/collapse survives until that next load or tab view-state restore.
- **`date` is independent of `max_col`.** Coefs parents have `max_col=0`; date formatter/alignment live in a dedicated section selected by row type (`has_date`, `check=="sorted"`), not by a stale `date_cols`.
- **Display vs storage.** tksheet `formatter` is the only display layer: raw numeric cells stay float64/int (edit prefill uses `repr`), raw date cells are `datetime` with seconds; `_cell_str`/write-back read raw. Date display is `YYYY-MM-DD HH:MM` (clipboard ISO-T seconds); unparseable text stays a string so validation can redden it. Never use `invalid_value`/`NaT` for dates.
- **Coordinate-less edits** (`_on_edit`): index (row-text) edits carry only `row`, header edits only `column` — live and as undo/redo replays. They are accepted as-is right after the empty check, before row/column-dependent logic: replayed texts were validated on entry, vetoing them would make label undo a silent no-op, and a non-empty restore replay with `row=None` would hit the `max_col` guard with `TypeError`.
- **Date placeholder restoration** hooks `MT.hide_text_editor_and_dropdown`: every editor close (Escape, Enter/Tab/FocusOut commit, click-away) funnels there, while `open_text_editor` calls plain `hide_text_editor`; `_on_editor_closed` restores the placeholder when the edited cell (`text_editor.coords`, not the selection) ended empty. An empty cell with a defined default opens pre-filled, so a bare Enter inserts the default; click-away after deleting keeps it empty.
- **`_apply_combine_tint`** warns on combine-disabled `out` rows: full mode showing a thin YAML auto-saved in simplified mode (`db_path: ~`, `dt_bins: [0]`) made `Combining N probes` a silent no-op. The tint mirrors `tcm.processing._combine_probes` skip guards per row (`_COMBINE_ROW_WARN`, live `_cell_str`; ghost cells keep their dim fg), logs `Combine disabled — …` once per application, and re-applies at load and via `after_idle` after an edit. `_combine_paths_expected` gates the empty-path reason (no warning before Scan, warning once `input.path` is known); `_clear_sheet_rows` drops stale `_ph` positions before each rebuild.
- **`meta_date_cols` explicitly**, not `as_date`: metadata dates override alignment; `as_date` is the shared tolerant parser behind validation and `display_date`.
- **Instant-apply persistence.** `write_instant_rz`/`write_instant_shift` write the computed float64 values into the cells (the number formatter supplies the rounded display) and store only `{"value": …}` in `_coef_overrides`; persistence uses it while the cells still match it, and overrides are cleared on `load()`. `_stamp_instant_date` records the calibration date for `azimuth_shift_deg` (no date cell) in `_date_overrides`, merged into `get_edited_dates()` for the next Run. Each apply is one native undo step via `_calib_undo` (`GroupUndoBridge.group_cells`), restoring cells, overrides, dates and trigger boxes together. Tests: `tests/_tcm_gui/test_sheet_instant_apply.py`.

## Metadata tree

- **Nested `setup` levels.** Several intervals (nested `info_devices.yaml` entries) render autonumbered `setup` sublevels under `metadata`, labelled by station keys; a single interval stays flat. Model: `_setups = [[num, 11-array], …]`, `_metadata` property-aliases the first array (scan/App call sites unchanged). `App._write_metadata` writes `get_edited_metadata_map()` (all station keys) instead of a single stem-derived sid.
- **Plot interactions reclaim the height.** `_collapse_metadata_node` closes an expanded `metadata` root whenever the user operates the plot (canvas gesture, source switch, channel toggle), so the graph keeps its viewport instead of being squeezed by a long metadata tree.
- **Write-back keeps YAML scalar types.** `_meta_pairs.to_storage` starts from the loaded `base` array, so an unchanged int `point`, quoted `"1"` symbol or `"007"` comment survives verbatim; only `NUMERIC_IDXS` cells are parsed by `display_to_val` (accepting `nan`/`inf`). Placeholder constants and the trailing-tail trim come from `meta_finder.io_info_files`; a non-placeholder extended tail (indices 11–13) is preserved. Tests: `tests/_tcm_gui/test_meta_pairs.py`.
- **`Insert rows above/below` intercepts on metadata/setup.** `MT.rc_add_rows` is shadowed (instance attr) by `_init_metadata_node`; `_on_cell_select` records `_rc_sel_iid` as the rc target oracle. Only for the `metadata` root or a `setup` node does the mixin split (`split_setup`) instead of inserting: the copy is pinned to the shared boundary (`above` ⇒ `time_range[1] := [0]`, `below` ⇒ `[0] := [1]`) and gets the next free integer (`1` for a fresh flat split; flat rows first move into node `0`). Menu presentation is patched, never replaced (`sheet/popup.py::install_menu_patch`, once per sheet): unsafe bindings off via `disable_bindings` (sort + native column insert), append-only extras registered as *Add column*/*Add row*, per-popup refresh of labels and enabled state on all four menus (`RowPolicy`), and a pre-popup hook refreshing `_rc_sel_iid` from the right-clicked row.
- **Row-mutation authorization.** One `RowPolicy` verdict drives menu state, the `rc_add_rows` shadow and the `SheetGuard` wrappers on tksheet's real delete methods (`Sheet.del_rows`+aliases/`del_columns`, `MT.delete_rows`/`delete_columns`) plus `MT.rc_add_columns` (always denied); deny rings `bell()` and returns `None`. `Sheet.insert_rows`/`insert_row` stay open: user inserts funnel through vetted paths while programmatic tree construction keeps working. Bypass via `host._loading` or nestable `_guard_suspended` (`_rebuild_metadata_rows`, `_restore_group`, `bridge.group()`). The post-insert hook rebuilds row caches and clears hover status so the next hover cannot publish a shifted row.
- **Rebuild clears rows in internal row space.** `load()` and `_rebuild_metadata_rows()` rebuild from scratch; `_clear_sheet_rows` forces all internal rows displayed, deletes exactly `len(MT._row_index)` data-indexed rows, then clears leftover `data`/`displayed_rows`/`_row_index`/`RI.rns` (`total_rows()` is only a size hint, never the delete bound). This closes the treeview `IndexError` when a stale data list makes `total_rows() > len(_row_index)` (simplified→full switch). Absent iids are skipped, not passed as `-1` (which would delete the last row). Tests: `tests/_tcm_gui/test_full_mode.py::TestRebuildRobustness`.

## Dirty tracking and undo

The revision-guarded snapshot compare is described under `sheet/__init__.py` above. Two more contracts:

- **Group undo joins the native chronology, no second undo system.** `sheet/undo.py::GroupUndoBridge` coalesces each split rebuild into one marker (`metadata_split` with `before`/`after` snapshots from `MetadataNodeMixin._snapshot_group`/`_restore_group`) on `MT.undo_stack`; rebuild fragments are discarded via a scratch-deque swap (`suspend_native_pushes`, redo pinned) and redo is purged. `MT.extra_begin_ctrl_z_func` restores the snapshot and vetoes the native inversion (which cannot replay the payload); anything else delegates to tksheet. Sketch API: `MetadataTree(sheet, rows=…) → GroupUndoBridge → install_menu_patch` (`MetadataTree` is a facade over the `ConfigSheet` host, which satisfies the protocol).
- **Bulk paste/undo refresh.** Single-cell commits restyle through `end_edit_cell`, but paste and native undo/redo bypass it. `_install_bulk_refresh` chains tksheet's `extra_end_ctrl_v_func`/`extra_end_ctrl_z_func` and schedules one `_post_write_refresh` (time_ranges tint, combine tint, metadata label, validations, metadata notify), so a multi-cell paste repaints the warning like N single edits. Tests: `TestPasteRefreshesTimeRangesTint` in `tests/_tcm_gui/test_placeholder_write_untrack.py`.
- **Dirty tabs show `*` in the rail cell's top-left corner** via `set_dirty(dc, dm)` (config-only `CONFIG_TREE_BG`, meta-only `META_TREE_BG`, both `FG`); the rail is the sole dirty indicator.

## Pre-Run write-back

- **`_write_coefs` writes changed coefficients only.** `get_edited_coefs` compares raw stored values with the loaded `_cfg` via `_values_equal` (exact text, else float64 round-trip `isclose(rtol=4eps, atol=0)`), so editing an unrelated field never rounds/rewrites untouched coefs. Display rounding never decides equality. Reset-to-default/cleared rows emit `RESET`. `build_patch(loaded_cfg=…)` does the same for generic sections; the YAML layer is a no-op (no write, no backup) when text is unchanged. After a real write the same patch is deep-merged into the sheet's `_cfg` baseline, so a later reload from `_cfg` (lazy fill, coefs-path refresh) reads persisted values instead of reviving pre-edit cells after `mark_clean()`. Lazy fill leaves dirty config/metadata rows untouched. Tests: `test_gui_scan_run.py::TestGuiCoefWriteBack`, `test_lazy_fill.py`, `test_sheet_patch.py`, `test_sheet_format_storage.py`.
- **Backup suffix by config provenance.** `ConfigSheet.load(..., newly_generated=True)` stores `_newly_generated_config`; `AppRunMixin._write_coefs` passes `newly_generated=True` to `update_run_yaml`, so the first persistence of a Scan-generated config backs it up as `- original<yymmdd_HHMM>.yaml`, then `_retarget_generated_yaml` writes the live config directly to the new `time_ranges[0]` date prefix via `target_path` (no second rename of the freshly written file — the Windows `WinError 32` failure mode). Pre-existing configs are never retargeted and keep `- backup<yymmdd_HHMM>.yaml`. The flag clears after the write. Contract: [Run YAML Write Path §Backups](../../reference/config_yaml.md#backups).
- **A data-edge event refreshes the tab.** `tcm_gui.app.reload.apply_data_edges` (fed by the durable repair's `(new_data_path, span)`) points the `input.path` cell/cfg at the renamed data, updates the held `_data_time_ranges`/`_edge_time_range`, replaces `input.time_ranges` only while it still mirrors the old default (a hand-edited crop survives), repaints ghosts/tint/validations/node labels and rebuilds the plot for the new path. Tests: `test_apply_data_edges.py`.

## Tint roles

- **Gray default foreground.** `_apply_default_fg()` → `_default_for_cell(iid, m, j)` → `CFG_DEFAULTS` via `default_for_path`, for ALL config sections (`input`, `out`, `filter`, `program`), not just coefs. `theme.FG_DEFAULT` (set by `apply_theme_defaults`) is applied explicitly, never as `fg=None` (a per-key merge no-op in tksheet 7.x).
- **Header fg priority.** `_node_label_fg`: `INVALID_FG` (error) > `TAG_COLORS["warning"]` > `NODE_DEFAULT_VALS_FG` (subtree at default) > `_fg_default`. Error and warning recurse through ancestors, so a child error reddens its parent header. Used by load styling, edit ancestry and the bulk `_apply_node_label_colors` repaint after paste/undo, validation and time-range sync.
- **Input row styling.** Node label: button-face bg + `_node_label_fg` (`NODE_DEFAULT_VALS_FG` when the whole input subtree is at defaults, normal `_fg_default` otherwise, error/warning override); all data cells: button-face bg via `highlight_cells` across `total_columns()`. Other rows: button-face bg + `NODE_DEFAULT_VALS_FG`/`_fg_default` node fg.
- **Blue node labels** → subtree at default. `_node_at_default(iid)` requires the node's own cells (its `max_col`) AND every child subtree to match the config dataclass default; `theme.NODE_DEFAULT_VALS_FG = "#0055CC"` on the index canvas. `len` is array-shape metadata, NOT `max_col` — a `1d` parent (`max_col=0` + `len=n`, e.g. `kVabs`) holds date columns only and defers to its child row. A `NO_DEFAULT` cell (e.g. a generated `out` path the run does not need) counts as at-default only while empty; a filled value breaks the chain.
- **Node column bg = header bg.** `highlight_cells(canvas="index")` in `_apply_styles`; `resolved_frame_bg()` (TFrame background) for all rows including `input`.
