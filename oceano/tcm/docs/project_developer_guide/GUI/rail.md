# Rail: vertical-tabs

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
