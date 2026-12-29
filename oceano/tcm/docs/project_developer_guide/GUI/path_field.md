# GUI PathField

Companion pages: [GUI Widgets](widgets.md) · [GUI Architecture](architecture.md) —
index: [GUI Internals](_index.md).

A 1×1 tksheet for **display** + a `tk.Entry` overlay for **editing**.

**Display mode**: column=4096, `align="w"` by default — long paths
show the beginning (directory).  On hover the tksheet widget shrinks
to `frame − button` via `place(width=…)` (same pattern as
ConfigSheet's `_field_place_kw`) and switches to `align="e"` with
`xview_moveto(1.0)` — filename ends right before the browse button.
`ENTRY_BG_FALLBACK` background, bold font, all chrome hidden.  Normal
black `FG_DEFAULT` foreground (not `NODE_DEFAULT_VALS_FG`).  The `align` parameter
defaults to `"w"` (standalone); ConfigSheet passes `align="e"` for the
floated field.

**Edit mode**: `_on_begin_edit` returns `None` to **veto** tksheet's
built-in `tk.Text` editor, then places a `tk.Entry` filling the
PathField frame (`relx=0, rely=0, relwidth=1, relheight=1`).
The Entry has `justify="right"` so the cursor starts at the filename
end.  Enter commits, Esc cancels — same contract as a tksheet cell.

**Busy / locked**: `set_busy(on)` is the only `watch` source — the app
calls it for the scan phase (startup scan included) until `_on_scan_ok` /
`_on_scan_error` finishes; there is no hover-intent cursor flash.
`show_browse_initially()` shows the browse button immediately after loading
and ignores hides until the first hover of the field.  That first hover
consumes the affordance permanently, so a later scan cannot re-arm it; once
consumed, ordinary hover show/hide applies.
`set_locked(on)` vetoes the Entry and paste, hides the browse overlay and
returns `None` from `_hover_place_kw`, while `_on_begin_edit` still yields
to the anchor dropdown so the list opens for inspection.  A muted pick is
handled by `NumberedPathDropdown.set_selectable(False)`; any locked
dropdown-editor commit is restored to `_pre_edit` in `_on_end_edit`
without `_notify`.
Exception: an arrow-band click on a dropdown cell (`_is_dropdown_expand`)
returns the cell text instead — yielding to tksheet's list, no Entry.

## Why `tk.Entry` instead of tksheet's `tk.Text` editor

tksheet's editor is a `tk.Text` widget that defaults to `wrap="char"`.
There is no tksheet API to set `wrap="none"` on the editor.  Options
tried and rejected:

| Approach | Problem |
|----------|---------|
| `table_wrap=""` on Sheet | Controls display rendering only, not the editor widget |
| `after(ms)` callback to set `wrap="none"` | Races with tksheet's `update_idletasks` / redraw; unreliable |
| Monkey-patch `MT.open_text_editor` | `wrap="none"` + right-justify: `see("insert")` can't scroll right-justified content past the left edge |
| Constrain column + left-align during edit | `wrap="char"` still wraps regardless of alignment |

`tk.Entry` is inherently single-line — no wrapping, native horizontal
scroll, cursor always visible.  Vetoing the tksheet editor via
`return None` from the `begin_edit_cell` callback is the documented
tksheet mechanism for custom editor implementations.

The classic `tk.Entry` (not `ttk.Entry`) also owns its selection colours:
only it exposes `selectbackground`/`selectforeground` as widget options, so
`theme.apply_selection` can paint the same tksheet-editor selection as the log
and labels ([Text selection](theme.md#text-selection)); the ttk entry element
ignores them and keeps the native blue selection.

## Edit lifecycle

```
_double-click / keypress / Ctrl+V / Delete / Ctrl+X (single click)_.
  → tksheet fires begin_edit_cell (typing/Return/F2/click), _on_paste or _on_edit_key
  → _on_begin_edit / _begin_entry_edit:
      _is_dropdown_expand?       # click + pointer in arrow band + dropdown kwargs
        → return get()           # YIELD: tksheet opens its editor + list, no Entry
      _editing = True
      _pre_edit = get()           # snapshot for Esc-undo
      _ov.hide()                  # hide browse overlay (+ restore left-align)
      _on_begin_edit_cb()         # coef_sheet: cancel hide, hide btn, expand field
      _open_entry()               # tk.Entry fills PathField frame
      return None                 # VETO tksheet's tk.Text editor

  Ctrl+V path: _on_paste unbinds tksheet's own paste (paste_bindings) and
  routes <<Paste>> here - opens the Entry and inserts the clipboard at the
  cursor; the underlying cell stays untouched until commit. tksheet's paste
  would otherwise silently overwrite the path and never _notify (no rescan).

  Delete / Ctrl+X path: tksheet's native delete_key / ctrl_x would blank the
  cell directly and never _notify (the app keeps scanning the old path while
  the field shows nothing).  Both sequences are unbound and <<Delete>>/<<Cut>>
  route to _on_edit_key, which opens the Entry (same lifecycle as above) with
  the whole path selected - Delete / Cut then act there natively; Enter
  commits (one rescan), Esc restores.  Undo/redo are disabled as well: a
  tksheet undo (e.g. after a list pick, which pushes an undo entry) would
  revert the displayed path without a rescan, and the Entry has no undo.

_Enter_ → _commit_entry:
      read Entry value
      destroy Entry
      _editing = False
      _on_end_edit_cb()           # coef_sheet: _restore_hover_placement
_FocusOut_ → _commit_entry       # click-away / focus loss commits — same
                                # contract as a tksheet cell (its editor
                                # commits on FocusOut); ``_entry is None``
                                # guard makes destroy-triggered re-entry safe
      set_cell_data(0, 0, value)  # if not cancel
      redraw + scroll if right-aligned (floated field)
      _notify(value)              # if changed

_Escape_ → _commit_entry(cancel=True):
      destroy Entry
      _editing = False
      _on_end_edit_cb()           # coef_sheet: _restore_hover_placement
      no _notify (pre_edit == current)
```

## `<Configure>` guard

`_on_configure` skips during `_editing`.  When `_hovering`, re-places
the tksheet at `width = max(frame − btn_w, 50)` (resize tracking) and
scrolls right.  When right-aligned but not hovering (floated field),
calls `_scroll_to_right()`.  When left-aligned (default standalone),
no-op.

## Hover widget shrink

The overlay's `schedule_show` and `hide` are patched to call
`_switch_to_hover_shrink()` / `_restore_default_layout()`.  On hover:
switch tksheet from `pack` to `place(width=max(frame−btn_w, 50))` +
`table_align("e")` + `_scroll_to_right()`.  On leave: `place_forget`
→ `pack(fill="both", expand=True)` + `table_align("w")`.  Same
geometry as ConfigSheet's ``_field_place_kw``.

The hover button is parented to the `PathField` frame (not the sheet
canvas), placed via `place(in_=self, relx=1.0, x=-2, anchor="ne")`.
`relx=1.0` tracks every resize with zero bindings.

## `cancel_edit()` public API

Destroys the Entry if open (no-op otherwise).  Used by
`ConfigSheet._hide_hover_field` and `_show_hover_field` to hand off
between rows cleanly.

## `set_error(flag)` — search path red on failed scan

`_on_scan_error` → `set_error(True)` (`INVALID_FG` on the 1×1 cell);
`_on_scan_ok` / `_on_path_changed` → `set_error(False)` restores `FG_DEFAULT`.

## Numbered anchor dropdown (`_numbered_dropdown.py`)

Inherent tksheet dropdown on the §1 path cell `(0, 0)` — no separate
combobox. `NumberedPathDropdown(sheet, 0, 0, paths, number_label=_path_lbl,
default_text=…, on_select=…)` shows `1. …\_raw`, `2. …\_raw`, … while the
cell keeps the unnumbered path. The ordinal lives in the existing path
caption: `selected/total` on exact dropdown match, default caption otherwise.
`set_paths()` replaces the list on parent `scan_list`; `refresh()` re-reads
the cell after programmatic `set()` (which bypasses `end_edit_cell`).
Dropdown selection strips the `N. ` prefix, updates the number, and calls
`on_select(path)` → path-field `set` + rescan of that single `_raw`.
Manual typing via the `tk.Entry` overlay refreshes the number in
`App._on_path_changed`. No `Demo` — the module is library-only.

Display/value split mechanics (tksheet writes display strings back, so each
is neutralized): attach passes `edit_data=False` (attaching never rewrites
the cell with the first numbered value); selection writes the stripped path
into `event["value"]` (`close_dropdown_window` commits it after
`selection_function` returns); `end_edit_cell` chains the handler already bound
in the single `extra_bindings` slot (`PathField._on_end_edit` must survive); `set_paths()` syncs via `has_list` (0/1 drops the dropdown, keeps
the default caption); a typed commit in the open list's edit field notifies
`on_commit` from `PathField._on_end_edit` (read-back verified, placeholder
coherent), while a list pick is muted there one-shot (`_anchor_pick_pending`)
since `on_select` already rescanned. Click-to-expand needs the PathField yield above: tksheet's
`open_dropdown_window(state="normal")` gates the list on `open_text_editor`
succeeding, and the veto made every arrow click open the Entry instead.
Openers beyond the arrow: caption click (toggles — `PathField.toggle_dropdown`;
`hand2` once anchors arrive) and
Up/Down (`PathField.expand_dropdown` drives tksheet's `"rc"` opener;
tksheet's own Up/Down are unbound on the 1×1 cell since their `"break"`
swallows later handlers — stock never routes editor arrows to its list, so
the patch steps the highlight itself (`_step_open_list`) and skips filter
research on navigation releases); the pick commits with `redraw=True` so the
field updates synchronously.
Overlay coexistence (an open Entry would swallow every arrow click and so keep
itself alive): edit start restores full-width layout via the patched
hide (arrow scrolls off-screen, so the full-frame Entry never covers it);
binder motion returns None while `_editing` (no re-shrink under the open
Entry, no button); expand restores the same full layout but keeps the edit
text right-aligned like the custom Entry (only the list itself stays
left-aligned) and calls `_orig_hide` (button off); `_patched_hide`
skips restore while `dropdown.open` (no canvas jump under the open list).
Every tksheet editor/dropdown close (Esc, FocusOut, click-away) re-scrolls
the viewport to follow the cell alignment (`_patched_hide_editor_dropdown` —
right-aligned text scrolls to the value end, left-aligned to the start).
Floated ConfigSheet fields are unaffected (null overlay, never a dropdown).
The list itself escapes via `_dropdown_overflow.enable_dropdown_overflow`
(tksheet embeds it in the 1-row canvas — measured 1 px tall): width
`max(visible field width, widest path + padding)` capped at the screen,
always left-aligned, height for all items capped at the window bottom.
Tests: `test_numbered_dropdown_expand.py`.

## Floated PathField in ConfigSheet (`sheet/hover.py`)

One reusable `PathField` instance (text surface) + a separate `BrowseOverlay`
(button at the sheet's right edge) float over browse rows
(`raw`, `coefficients.path`) on hover, replacing the former single `BrowseOverlay`.

### Intent-delayed show / hide

```
<Motion> on browse row → _schedule_field_show (120 ms)
  → _show_hover_field: cancel_edit, _field_iid = iid, .set(val), place, lift
<Motion> off browse row → _schedule_field_hide (120 ms)
  → _do_field_hide: editing veto OR pointer-in-field veto → _hide_hover_field
<Leave> → schedule_field_hide + clear status UNLESS pointer is inside the field
<MouseWheel> → immediate _hide_hover_field
load() / _tree_shape_changed / _on_begin_edit_cell → immediate _hide_hover_field
```

`_do_field_hide` checks `f._editing` **before** the pointer-in-field
test — during Entry editing the field must stay mapped regardless of
pointer position (the Entry fills the PathField frame but the pointer
may drift outside its bounds).  After edit ends, `_on_field_edit_end`
→ `_restore_hover_placement` immediately shrinks the field back to
hover width and re-shows the browse button.

`_hide_hover_field` unmaps the field **then** `cancel_edit()`s an open
Entry — unmap-first makes `_restore_hover_placement`'s `_mapped` guard
skip the place/show round-trip just undone.  The cancel is
mandatory: an orphaned Entry holds `_editing=True` forever, and every
`_editing`-guarded path (`_show_hover_field`, `_do_field_hide`,
`_on_sheet_motion`) early-returns — the browse button + field overlay
would never reappear until a new scan rebuilt the sheet.

### Dead-widget safety (page/tab teardown)

Host pages are destroyed on rescan (`_apply_scan_result`) and tab remove
(`_remove_tab`) while the toplevel Shift handlers outlive them.  Contract:
hover probes never call bare `winfo_ismapped()` — `_mapped(w)` in
`_browse_button` is `_alive(w)` (`winfo_exists`, `TclError`-safe) ∧
ismapped, so a destroyed field reads as unmapped; `_ensure_hover_field`
treats a non-alive field as absent and recreates the field+button pair.
`<Destroy>` on the sheet widget itself (not descendants) unbinds the three
toplevel Shift funcids kept in `_shift_binds` — no handler accumulation
across rescans — and `_on_shift_toggle` additionally alive-guards `sh`.
Regression: Shift on the plot page raised
`TclError: bad window path name …!pathfield` in `_pointer_in_field` via a
dead sheet's stale `_status_iid`.

### Status bar preservation

When the pointer transitions from MT to the floated field, `<Leave>` fires
on MT but `_on_sheet_leave` checks `_pointer_in_field()` first — if the
pointer landed on the field, the status bar text is preserved (the pointer
is still conceptually on the same row).

### Focus is opt-in

`place` / `set` / `lift` never focus.  `startup_focus=False` (pinned in
`PathField.__init__`) prevents the sheet from stealing focus on creation.
The first focus arrives only from the user's click, which then enters
native click-to-edit via tksheet's normal edit binding.

### Full edit parity (free)

Because the surface IS a `PathField`, all its capabilities arrive for free:
Enter commit → `_hover_write` (set_cell_data + `_apply_edit_value` +
`coefs.path` notify).  Esc undo → `_commit_entry(cancel=True)`.  Browse
button → separate `BrowseOverlay` at the sheet's right edge (Shift toggles
dir/file).  PathField's own internal browse overlay is suppressed — only
the reparented button is active.  Editing uses `tk.Entry` overlay (not
tksheet's `tk.Text`) — same `justify="right"` behavior as the top path
field.

### In-sheet edit fallback

A click landing before the 120 ms intent window edits in place through
tksheet's native cell editor + `BrowseButtonManager` (the existing
`_on_begin_edit_cell` / `_on_end_edit_cell` pipeline).  Both paths
converge at `_hover_write` / `_on_end_edit_cell` for the commit.

### Commit-race closure

`_hide_hover_field` deliberately keeps `_field_iid` — `PathField._notify`
queues through `after_idle`, so a commit already queued when the field is
hidden still writes to its row.

### Edit lifecycle on the overlay

When the user clicks the floated PathField to edit:

1. `_on_begin_edit` (PathField) fires → sets `_editing = True` → calls
   `_on_begin_edit_cb` → `ConfigSheet._on_field_edit_start`:
   fires `on_edit_begin` (status-freeze parity with cell editing),
   cancels pending hide job, hides browse button, expands field to
   full width (`_field_full_width_kw`), forces geometry via
   `update_idletasks`.
2. PathField constrains column to frame width, opens `tk.Entry`,
   returns `None` (vetoes tksheet editor).
3. Enter/Esc → `_commit_entry` → `_editing = False` → calls
   `_on_end_edit_cb` → `ConfigSheet._on_field_edit_end` →
   fires `on_edit_end` (App unfreezes hover status — also reached via
   `cancel_edit()` from `_hide_hover_field` teardown) →
   `_restore_hover_placement`: shrinks field to hover width
   (`_field_place_kw`), re-shows browse button.
4. `_commit_entry` continues: restores column to 4096, scrolls right.

`_do_field_hide` vetoes hide while `_editing` is `True` — prevents
`<Leave>` (armed when pointer stepped onto Entry) from unmapping the
field mid-edit.

### Width rule

Field text area ends where the browse button starts — `browse_button_width`
(measured once, cached as `_btn_w_cache`) is subtracted from the data strip
width.  Minimum 50 px fallback.  The browse button itself is a separate
`BrowseOverlay` parented to `self.sh` and placed at the sheet's right edge.
Implemented in `_field_place_kw`
+ `_btn_place_kw`.

