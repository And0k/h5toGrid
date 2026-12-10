# Rail: vertical-tabs

Companion pages: [GUI Widgets](widgets.md) · [GUI Architecture](architecture.md) —
index: [GUI Internals](_index.md).

## `rail_sizing.py` — vertical-tab sizing policy

Shared by `tcm_gui`'s Tk rail (`_tab_rail.py`) and `mult`'s Panel rail. A vertical rail of
configurations is as long as its labels; this turns label-length ideals plus a height budget
into per-entry heights, and shortens a label that still does not fit. Pure — no Tk, no Panel —
so each toolkit passes its own `measure` (a font metric, or px-per-character).

- `allocate(ideal, budget, selected=, min_h=, grow_cap=, need_selected=)` — per-entry heights:
  capped growth on surplus, waterfill on shortage, and the selected entry always gets its full
  label back at the end
- `fit_middle(text, measure, max_len)` — middle-ellipsis keeping head **and** tail (config
  stems share a date prefix, so head-only truncation hides the device and tail-only the date)

## GUI TabRail Widget

Vertical tab rail replacing the native ttk.Notebook tab row.  Two columns
share one vertical extent per config:

```
[progress column (PROG_W)] [tab column (TAB_W)]
  thin vertical fill          rotated label (angle=90, reads bottom→up)
  grows top→down              selection accent on notebook-facing edge
  color by state              dirty `*` in top-left corner (separate text;
                              config-only → config bg, meta-only → meta bg,
                              both → FG), ✔ on done
```

### Sizing policy

Ideal height = rotated label length + padding.  Three modes:
- **normal** — height by content;
- **surplus** — capped proportional grow (`min(GROW_CAP, 35%)`), remainder empty below;
- **shortage** — selected keeps ideal, inactive waterfill-compress to `MIN_H`;
- **extreme shortage** (``H < n * MIN_H``) — even split, no floor; selected gets
  a remainder pixel.  Every tab stays visible regardless of window size.

### Interaction

Tab column click → `_on_select(stem)` → `App._select_tab` → `frame.tkraise()`.
Progress column is display-only (`e.x >= scaled(PROG_W)` check).  Hover
highlights cell face; `_on_hover` updates the status bar.  The tab column does
not hover-trigger the stage tree; a click remaps an already-visible tree and
restarts its hide timer.
Right-click → `_on_context(name, x_root, y_root)` → `App._on_rail_context`:
Remove, Disable/Enable, and the simplified ↔ full mode switch
(`rail_ctx.full_mode` / `rail_ctx.simple_mode` labels; see
[GUI Runtime Modes](modes.md)).  `App._select_tab` copies the leaving sheet's
expanded node paths + scroll fraction onto the entering sheet.

`_on_rail_hover` publishes the full YAML path in the status bar (auto-linked to
its file name) under the `_nb_hovering` guard; `on_hover=None` is the default
for headless/test usage.  The rail owns selection, progress and dirty state;
pages are a plain stack switched with `tkraise()` (no `ttk.Notebook`).
