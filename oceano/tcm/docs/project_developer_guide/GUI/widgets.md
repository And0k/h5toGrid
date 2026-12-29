# GUI Widgets

Interactive overlay widgets floating above the tksheet surfaces.

Companion pages: [GUI Architecture](architecture.md) ·
[Layout](layout.md) ·
[GUI Help System](help_system.md) —
index: [GUI Internals](_index.md).

## Widget index

- [GUI PathField](path_field.md) — PathField display/edit, numbered anchor dropdown, floated PathField in ConfigSheet
- [GUI Rich Clipboard](clipboard.md) — RTF + HTML + plain clipboard export
- [GUI TabRail](rail.md) — vertical tab rail widget (sizing policy in the same file)
- Floating browse button + SheetHoverBinder — sections below

## Floating browse button (`_browse_button.py`)

A `…📁` / `…📄` button that appears next to the active editor (tksheet
TextEditor or `tk.Entry`) and writes the selected path to **column 0** of
the target row, regardless of which column the user clicked.

### Two usage sites

| Site | Trigger | Target |
|------|---------|--------|
| `_path_field.py` §1 — data path | `SheetHoverBinder` motion policy | PathField's single cell `(0, 0)` via `set_cell_data` + `_notify` |
| `sheet/edit.py` — in-sheet edit | `_on_begin_edit_cell` for rows with `meta["browse"] = True` (`raw`, `coefficients.path`) | tksheet cell `(row, 0)` via `set_cell_data` |
| `sheet/hover.py` — hover-edit | intent-delayed `PathField` (text) + separate `BrowseOverlay` (button at right edge) over browse rows | `_hover_write` → `set_cell_data` + `_apply_edit_value` + `coefs.path` notify |

### Create / destroy lifecycle

Button is **created** in `_acquire_and_place` (after retry-polling finds the
editor) and **destroyed** in `detach()`.  A persistent widget whose
`in_=editor` master is destroyed by tksheet would survive at stale canvas
coordinates — `place_forget()` alone is insufficient.

### Three-layer teardown (tksheet path)

| Layer | Signal | Covers |
|-------|--------|--------|
| 1 | `end_edit_cell` → `detach()` | Normal Enter / click-away close |
| 2 | `<Destroy>` on editor → `detach()` | Tree-arrow toggle, `load()` rebuild |
| 3 | `_update_icon` polling (80 ms) | Editor reuse without destroy; detects `get_text_editor_widget() is not self._editor` |

`detach()` is also called unconditionally at the start of every
`_on_begin_edit_cell` — ensures the previous button is destroyed before
any new edit, even on non-path rows.

### Idempotent reset (F3)

`attach()` opens with `detach()`, which cancels pending retry/icon jobs
and destroys any live button from a previous cycle.  Prevents button
accumulation when the user rapidly switches between cells.

### Shift-aware icon

`_is_shift_pressed()` polls `GetAsyncKeyState(0x10)` every 80 ms while the
button is visible.  Default label `…📁` (directory), Shift label `…📄` (files);
`shift_selects_dir=True` (search `PathField`, coef source path on both sheet
surfaces) inverts the mapping — files by default, directory under Shift.

### Status-bar hint on hover

`BrowseOverlay` accepts `on_status: Callable[[str], None]`,
`status_hint: str`, and `status_hint_files: str` parameters.
`_resolve_hint()` is mode-aware: when the button is in file mode
(``_files_only`` or Shift held) and ``status_hint_files`` is set,
it returns the files-specific hint; otherwise the default (dir) hint.
On `<Enter>` the button calls `on_status(_resolve_hint())` to show
the hint in the GUI status bar; on `<Leave>` it calls
`on_status("")` to clear.  `_make_button` binds both events with
`add="+"`.  All three creation sites pass the callback:

| Site | `on_status` source | `status_hint` / `status_hint_files` |
|------|-------------------|--------------------------------------|
| `PathField` (§1 data path) | `App._on_browse_status` | files (default): `STR["browse_btn.status_files"]`, dir (Shift): `STR["browse_btn.status_dir"]` |
| `BrowseButtonManager` (in-sheet edit) | `App._on_browse_status` | `STR["browse_btn.status"]` (dir-mode hint); reconfigured per row in `sheet/edit.py` — coefs row: `shift_selects_dir`, coef filetypes/titles, `status_dir`/`status_files` hints |
| `ConfigSheet._ensure_hover_field` (hover-edit) | `lambda text: self.on_hover_status(text, True)` | files-only: `STR["browse_btn.status_files"]`; reconfigured per row in `_show_hover_field` — coefs row: `shift_selects_dir=True` + `status_dir`/`status_files` |

`App._on_browse_status` sets `_browse_hovering = bool(text)` — included in
`_any_hovering` — so the 300 ms poll does not clobber the hint during
progress-stage boundary clear signals.

### Focus prevention

The button overrides `focus_set` to no-op and sets `takefocus=False`.
Clicking it must not steal focus from the TextEditor (tksheet closes the
editor on `<FocusOut>`).  `<Button-1>` returns `"break"` to suppress
default focus-change behavior.


## SheetHoverBinder (`_browse_button.py`)

Motion policy on a sheet's MT canvas → overlay show/hide.  Extracts the
three MT binds (`<Motion>`, `<Leave>`, `<MouseWheel>`) and the churn-veto
logic from ConfigSheet into a reusable class.

### Design

```
SheetHoverBinder(sheet, overlay, resolve)
  <Motion>     → resolve(event) → place_kw | None
                 same place_kw → cancel_hide (churn veto)
                 different place_kw → schedule_show
                 None → hide
  <Leave>      → schedule_hide (pointer-check vetoes over button)
  <MouseWheel> → hide (viewport shifted → button displaced)
```

The *resolve* callback owns all business logic: row identification
(API drift: 7.x takes event object, older takes y), status-bar
publishing, browse gating.  The binder owns only mechanical
show/hide/churn.  All binds use `add="+"` — never replace tksheet's
own MT handlers (a replacing `<MouseWheel>` bind kills scrolling).

### ConfigSheet usage

ConfigSheet does not use `SheetHoverBinder` — it owns the
hover lifecycle through intent-delayed `PathField` floats
(`_schedule_field_show` / `_schedule_field_hide`).  `SheetHoverBinder`
serves the top-level path field's own hover button.

`_hover_resolve` uses `_iid_of_row` cache (rebuilt in `load()`) and
publishes status for any row (not just browse rows).  `_on_sheet_leave`
triggers `_schedule_field_hide` (pointer-check vetoes over field).
