# GUI Runtime Modes (Simple / Full)

Companion pages: [GUI Architecture](architecture.md) · [GUI Internals](_index.md) ·
[Rail](rail.md).

## Escalation to full mode

When `Ctrl` is held at startup, `App._full_mode = True`; holding `Ctrl` while
committing the search path (`_on_path_changed`), confirming any browse pick
(`BrowseOverlay.on_pick`), or committing a typed coefs path
(`_set_coefs_and_reload`) switches simplified → full via
`_maybe_switch_to_full_mode`, and `ConfigSheet.load()` is called with
`full=True`.  A browse click alone does **not** switch: Esc/cancel changes no
config, so simplified mode and its Ctrl hint survive until a real commit.  A
successful pick carries Ctrl held at click time or while confirming
(`BrowseOverlay`), so interacting with the native dialog cannot cancel the
escalation.  The switch repaints the visible status without the suffix
(`_refresh_status_after_mode_switch`), so a hint rendered just before the
commit cannot linger in full mode.

## Rail switch

The **rail right-click menu** offers the same switch in both directions:
`rail_ctx.full_mode` / `rail_ctx.simple_mode` labels call
`_switch_to_full_mode` / `_switch_to_simple_mode`, both thin delegates to
`_switch_mode(full)`.  `_switch_mode` rebuilds every open sheet in place
(`_rebuild_sheets_after_mode_switch`): live cell edits are folded back into the
sheet config first (generic patch, coefs/dates, path, metadata read-back), then
`ConfigSheet.load()` renders the target walk.  Full-mode rebuilds run
`ensure_full_cfg` + generated output path fill exactly like `_add_page`; simple
mode keeps the stored sections in `_cfg` so switching back restores them.

## Tab switching and view state

Tab switching keeps one shared view across pages: `_select_tab` captures the
leaving sheet's expanded node **paths** + vertical scroll fraction
(`ConfigSheet.capture_view_state`) and applies them to the entering sheet
(`apply_view_state`), so expand/contract choices and scroll position follow
the user across tabs instead of snapping back to each page's stored defaults.

## Simple vs full build

Both modes are **one walk of the same model** (`tcm_gui/sheet/model_tree.py`:
`walk_model`), pruned by visibility hints declared on the fields
(`tcm.config.Visibility`) — there is no second builder:

| Aspect | Simple mode (`full=False`) | Full mode (`full=True`) |
|--------|---------------------------|------------------------|
| Row builder | `walk_model(..., simple=True)` — advanced leaves pruned | `walk_model(..., simple=False)` — every model row (missing sections/leaves backfilled from structured defaults via `cli_cfg.ensure_full_cfg`; `full_default_cfg()` feeds the pre-scan placeholder; internal keys — `_`-prefixed, `defaults`, `hydra` — never become rows) |
| Visible sections | `Raw` (`path`, `time_ranges`) and `Coefficients` (`path`, coefficient leaves incl. `Vabs.k`/`Vabs.switch_to_linear`, `corrections` — except `Vabs.version` and `corrections.auto_fit`) | every stage root `Raw`, `Coefficients`, `Processing`, `Write`, `Control`; plus the `Metadata` sidecar document and, for linked documents, `Extensions` |
| Editing before scan | Read-only (default page) | Editable |
| Config rail + `_overall_lbl` before scan | Dimmed + click-ignored (`set_disabled` / `_set_cfg_ui_disabled`) | Active |
| Editing after scan | Editable | Editable |
| Overlays before scan | Config hover overlays hidden; top search-field browse shown initially | Visible |
| Overlays after scan | Visible | Visible |

The walker emits `RowSpec`s (`GROUP`, `DICT_GROUP`, `LEAF`, `TIME_RANGES`,
`BOOL_GROUP`, `SOURCE_PATH`, `COEF_PATH`, `COEF`); the sheet maps each kind onto
its insertion primitives (see [GUI `sheet/` package](sheet.md#model-walker)).
Both modes use identical type-aware cell rendering
([GUI `sheet/` package](sheet.md#type-aware-cell-rendering)).  The only
difference is **which rows are built**, not how cells are rendered.

## Persisting edits

Full-mode edits to `processing`/`write`/`control` persist on Run — and since the
generic reader (`tcm_gui/sheet/patch.py`) covers every non-skipped section,
`coefficients.corrections`/`raw.time_ranges` edits persist in
simple mode too: `ConfigSheet.get_edited_full()` (thin delegate to
`build_patch`) reads generic rows back into a minimal changed-vs-defaults patch
(empty = at-default, omitted), and `App._write_coefs` merges it into the run
YAML via `config_yaml.update_run_yaml` (deep-merge, backup +
`# @package _global_` header preserved).  Typing comes from the model
(`_leaf_kind`/`_elem_kind` via `resolve_dataclass_field`) —
`processing.binning.dt_bins: list[int]` round-trips as `int` (strict
`parse_int_strict` drops float spellings instead of writing `600.0`);
`check:"sorted"` date rows (`raw.time_ranges`,
`coefficients.corrections.*.time_ranges`) are validated +
canonicalized before writing (`iso_secs` — ISO `T`-separated, sub-second
fraction preserved trimmed; a row with
an unparseable cell is skipped with a warning, and `ConfigSheet.is_dates_valid`
gates the Run button — see
[config_tuning §Inverted time_ranges](../../reference/config_tuning.md#inverted-time_ranges));
`raw.path`, `coefficients` (matrix/date/`dates` machinery),
`metadata*`, linked-document (sidecar) rows and `has_date` cells keep their
dedicated write paths (`is_skipped`).  `update_coefs_in_run_yaml` keeps its flat
`{leaf: values}` contract, nests it through `config.nest_prepare` and delegates
to the same writer.

## Containers and edit gates

Containers are never editable: `_ins` defaults `max_col=0` ("no values on this
row"), so every edit gate (`_on_edit`, `_on_begin_edit_cell`, `_on_cell_select`)
rejects cells on section roots, dict parents (`coefficients.corrections`,
`processing.nan_out`) and 2-D parents; only data rows state their width
explicitly.  A container's cells
are therefore inert: the generic reader has no typed value at those paths, so an
editable-looking container cell would drop its edit silently on Run.  A disabled
row's cells double-click to expand/collapse it (`_redirect_overflow_double` →
`_is_container_row` → `sh.item(iid, open_=…)` with `undo=False`, the same
mechanism as tksheet's own tree-arrow click); date-only rows keep their
date-editor routing and `browse` rows their overflow redirect.  For every
parent node, a single click on its tree-view **label** also toggles
expand/collapse (`_on_tree_col_click`, bound on the RI canvas after tksheet's
own `b1_release` so the arrow keeps its native toggle and there is no double
toggle); clicking a leaf's label is inert.

## Readonly mode

In readonly mode (`set_readonly(True)`), `_on_begin_edit_cell` vetoes
editing and `_on_sheet_motion` suppresses hover overlays.  Calling
`set_readonly(True)` also tears down any active overlays immediately.  The
same startup branch calls `_set_cfg_ui_disabled(True)` — the rail and the
centered `_overall_lbl` (fg `theme.CELL_DEFAULT_VAL_FG`) join the inert look until a
new search (`_on_path_changed`) or a successful scan (`_on_scan_ok`) enables
them; a failed scan re-dims only while `_yaml_paths` is empty (tabs from an
earlier successful scan stay active).
