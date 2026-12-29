# GUI Status Bar and Layout

Companion pages: [GUI Architecture](architecture.md) · [GUI Internals](_index.md).

## Status bar layout (§2 + §6)

One gridded status row at row=1 plus one bottom-left overlay:

```
root
│
├── row=0: path field (§1)
│
│   row=0 §1 path caption: _path_lbl carries `{pct}% Probe {id}` during a
│   run and `{pct}% scan` during scan (bold; no `0.` index); the final
│   caption is `100% done: {statistics}` widened to fit the summary.
│   While it shows progress its fg is the rail progress fill (TabRail
│   `run`; `done` for the final caption) and its hover tooltip reads
│   `path_lbl.progress_tooltip` ("Overall progress") instead of the
│   path-field edit hint.  Idle text returns to `Search path` (default fg).
│
├── row=1: status row (§2) — COLLAPSES when the stage progress is inactive
│   └── f1 (ttk.Frame)
│       ├── column=0 (weight=1): _overall_lbl (tk.Text, read-only)
│       │   Spans the whole row when collapsed.  Base justify follows the
│       │   text: live stage hierarchy, a single indexed stage (`3/4. Processing`)
│       │   and a chunk counter stay left; plain scan/idle captions center.
│       │   Rich single hierarchy line: blue indexes/denominators,
│       │   subscript totals, red `›`.
│       │   ScanStage.DEFAULT → scan_stage.default
│       │   ScanStage.DONE → scan_stage.done / run completion caption
│       │   During run: `1/4. Raw›Chunk 2/10` (no probe here)
│       ├── column=1: _prog_stage (StageProgress, length=73)        ┐ gridded
│       └── column=2: _prog_stage_text (ttk.Label, anchor="w")      ┘ together
│           Current sub-stage name (errors take precedence); the full
│           hierarchy lives in _overall_lbl. Both are
│           grid_remove'd when tot == 0 (and at build); column 0 then
│           re-expands, but a live hierarchy stays left-aligned.
│
├── row=2: main area (§3)
│   └── _main (ttk.Frame)
│       ├── column=0: _rail (TabRail) — vertical tab rail
│       │   ├── progress column (PROG_W) — per-config fills top→down
│       │   └── tab column — rotated labels, selection accent, dirty `*`
│       └── column=1: _stack (ttk.Frame) — page stack, tkraise() switching
│   └── _run_btn (ttk.Button, place(in_=self._main, relx=1.0, rely=1.0, anchor="se"))
│       floats at main area bottom-right with scrollbar margin
│
├── row=3: log (§5, weight=1)
│   └── _log_frame (ttk.Frame)
│       ├── _log (tk.Text, row=0, weight=1)   ← scrolling log
│       └── _log_vbar (ttk.Scrollbar, row=0 col=1)
│
└── place(rely=1.0, relx=0.0, anchor="sw")  ← bottom-left
    └── _status_lbl (MarkdownLabel)
        wrap="none" by default; switches to wrap="word" only if
        content exceeds window width (_fit_width via font metrics).
        Width contracts to text width.
        Height = exact pixel via place_configure (dlineinfo walk).
        Font: ui.font() copy of TkDefaultFont (same as _log via set_font).
        mark_font_ready() enables auto-sizing; does NOT crush to bar height.
        (error tooltip is rendered here too)
```

**Expand / collapse** (gridded widgets never compete with the `_status_lbl`
overlay, so no z-order management is needed):
`_show_stage_progress()` grids bar + text into columns 1–2;
`_hide_stage_progress()` `grid_remove`s both and restores `center` only for
a plain caption.  A live hierarchy remains left-aligned whether the row is
shown or collapsed, so stage transitions never shift the text mid-run.
Column 0 keeps `weight=1` in both states, so the geometry manager expresses
the two layouts, not per-text `justify` tricks.

**Scan caption reset**: scan completion clears `progress_overall` to
`(0, 0, "")` before setting `scan_stage.done`.  Otherwise a stale run leaf
(e.g. `Time_corr`) outranks `_cfg_state` in `_poll_progress` and replaces
the i18n caption above the table.

**Show delay**: the row is shown via `root.after(400, _show_prog_stage)`
— avoids flashing for very short operations.  Cancelled if `tot` drops to 0
before the delay fires.

## Status bar text — one-shot clear signal

The status `StringVar` is **not** owned by `_poll_progress`.  Explicit setters
control it:

| Setter | When | Widget | Text |
|--------|------|--------|------|
| `_fit_status_font` | startup, no CLI args | `_status_lbl` | `"Ready"` (calls `mark_font_ready()` — does NOT crush font to bar height; status auto-grows for multi-line content) |
| `_fit_status_font` | startup, CLI args | §2 stage row | `"Loading…"` (immediate, no delay) |
| `_on_path_changed` | browse button / Enter | §2 stage row | `"Loading…"` (immediate, no delay) |
| `processing.run` | scan phases | §2 stage row | "Discovering…", "Generating…", "Composing {stem}…" |
| `process_loading_yaml` | per-config | §2 stage row | "Composing {stem}…" (via `_pb`) |
| `_on_scan_ok` | scan completion | `_status_lbl` | `"Ready"` |
| `_on_run_done` | run completion | `_status_lbl` | terminal `[# Done]` summary |
| `_on_path_hover_in` | mouse enters path field | `_status_lbl` | hover hint |
| `_begin_scan` / `_on_run` | scan / Run start | `_status_lbl` | `""` — hard clear (`_clear_status_now`: pending debounce + dwell dropped, no linger) |
| `_poll_progress` (clear flag) | probe boundary | `_status_lbl` | `""` (one-shot) |
| `_flush_log_status` | DEBUG record drained by `_poll_logs`, at most once per `App._LOG_STATUS_MS` window | `_status_lbl` | latest DEBUG line of the window (raw, first line only) |

`_poll_progress` only writes `""` when `progress_stage.consume_clear()`
returns `True` — a one-shot flag set by `ProgressState.clear_and_reset()`
at each probe boundary in `processing.run_processing`.  This prevents
aggressive clearing of "Ready", "Done …", and hover hints during idle
and inter-probe gaps, while still wiping stale stage text from the
previous probe.

**DEBUG→status mirror**: `_poll_logs` hands every drained record to
`_note_log_status` (only `DEBUG`; the journal elide toggle only hides spans in
`_log`, never the queue, so the mirror ignores it).  Pending lines collapse to
the latest one; at each `_LOG_STATUS_MS` (1 s) window end `_flush_log_status`
shows it raw in `_status_lbl`, replacing the previous line.  While an error
tip, dwell tip, label hover, or `_any_hovering` owns the label the pending line
waits for the next window.  A logging-free window erases the shown line only
when idle — no scan/run, worker task, or plot load (canonical case: the
`[# User]` span with nothing drawing) — and the label still shows exactly that
line (`_status_last_text`); busy or hover-replaced lines stay until the usual
mouse-motion statuses replace them, and the window stops until the next DEBUG
record re-arms it.  The phase-start hard clear (`_clear_status_now`) cancels
the window and drops pending/shown state.

## Scan phase: clock cursor + search lock

`AppEngineMixin._begin_scan` / `_end_scan` own a single scan-phase state
(`_scan_active`).  Start (path commit, anchor pick, startup CLI path)
sets the whole-window `watch` cursor — root + explicit-`xterm` surfaces
(`_log`, `_status_lbl`, `PathField.set_busy`) — and locks search actions
(`PathField.set_locked`, `NumberedPathDropdown.set_selectable(False)`).
End is in the `finally` of `_on_scan_ok` / `_on_scan_error`, i.e. after
every tab and its metadata are rebuilt, not when the worker thread exits.
The anchor dropdown stays expandable under the lock (items unselectable);
config sheets are untouched.  Run reuses only the lock (`_on_run` →
`_set_search_locked(True)`, released by `_on_run_done`/`_on_run_error`)
and **never** changes the cursor — the UI stays inspectable and metadata
editable.  `_on_path_changed` ignores late commits while a pipeline is
busy and restores `_last_scan_path`.

`_end_scan` shows the initial top browse button before releasing the cursor, so
slow machines keep the clock until the button is actually visible.  The 120 ms
hover-intent watch was removed: `watch` now has one meaning.  A late FocusOut
commit is ignored and the field restored to `_last_scan_path`.

Phase starts also hard-clear `_status_lbl` (`_clear_status_now`, from
`_begin_scan` and `_on_run`): a hint captured just before the click must not
hang over the journal when the machine is loaded.  While `_search_locked`
(scan **and** Run), path-area hover hints are muted (`_path_hints_muted`):
path field, path caption, browse button and its Shift/Ctrl recompositions
publish nothing, and each page's `_empty_area_hint` ("enter a path / edit
params") is suppressed via `ConfigSheet._hint_muted`, set by
`_set_search_locked` and inherited by pages created mid-scan.  Journal,
stage-tree, rail and plot hovers, the Run button and the progress caption
stay live.

Decision matrix for `_status_lbl` clearing (``_any_hovering`` = ``_path_hovering``
or ``_nb_hovering`` or ``_chrome_hovering is not None`` or ``_browse_hovering``).
Stage `desc` is rendered in `_overall_lbl`; `_prog_stage_text` receives only
surfaced errors — `_any_hovering` only gates `_status_lbl` clearing.

| `progress_stage.tot` | `_clear_status` | `_any_hovering` | Action on `_status_lbl` |
|---|---|---|---|
| `> 0` | any | any | no-op — the formatted state line owns the stage |
| `0` | `True` | `False` | **clear** — flag consumed |
| `0` | `True` | `True` | preserve — flag deferred |
| `0` | `False` | any | **preserve** — no-op |

## Chrome widget hover bindings

``_bind_chrome_hover`` (called once at end of ``_build``) adds
``<Motion>``/``<Leave>`` bindings to every widget registered by
``_register_chrome_help`` — Run button, progress bars, labels.  Widgets with
their own dedicated hover handling (``_path_field``, ``nb``, ``_log``) are skipped.

``_on_chrome_hover`` reads ``get_widget_meta(w, "status")`` (static string or
live callable) and writes to ``self._status``.  ``_on_chrome_leave`` clears
``_chrome_hovering`` so the poll cycle can resume writing status.  While the
search path is locked (scan/Run) the ``_path_lbl`` hover is skipped
(``_path_hints_muted``) — its edit/browse hints are moot.

## Hover-hide for the stage progress row

Shown always while active; a surfaced **error** row (``_error_active``)
collapses while the pointer is over the bar **or** the stage text, or the user
starts an editing interaction.  During a normal process an accidental hover
hides nothing.  Root ``<Motion>`` (``_on_status_motion``) checks both widgets'
live bboxes (``_pointer_inside``) — bar and text hide together as one group
(``_stage_hovering``).

1. Pointer over a gridded stage widget → ``_stage_hovering`` is set and both
   widgets are ``grid_remove()``d (the live hierarchy stays left-aligned).
2. User starts editing → ``_hide_progress_widgets()`` sets the flag and
   collapses the row immediately.  Triggered by: tksheet cell edit begin
   (``ConfigSheet.on_edit_begin`` → fired from ``_on_begin_edit_cell`` and
   from the overlay-field hook ``_on_field_edit_start``), top PathField
   edit begin (``on_begin_edit``), PathField browse click
   (``on_browse_click``), and ConfigSheet browse button click
    (``BrowseButtonManager`` → ``BrowseOverlay.on_click``).  It also sets
    ``_status_hovering`` so hover hints don't replace the label while an
    editor holds focus; the freeze is released on edit-end
    (``on_end_edit`` → ``App._unfreeze_status`` — editor close funnels through
    ``_on_editor_closed`` / ``_commit_entry`` → ``_on_field_edit_end``) or after
    a browse dialog closes (``BrowseOverlay.on_end`` → ``App._unfreeze_status``;
    fires for both a pick and Esc/cancel, so Ctrl hover status resumes).
3. Once hidden, the row STAYS collapsed after the pointer leaves — restoration
   is exclusively programmatic: ``_poll_progress`` compares the stage snapshot
   to ``_stage_last`` and clears the flag on change (progress advance / new
   stage), then re-grids via the regular branches.  Pointer leave alone never
   re-shows.

**Why Motion, not ``<Enter>``**: ``_poll_progress`` re-grids the row
mid-motion with the pointer already inside it — Tk only fires ``<Enter>`` on a
boundary crossing, so the widgets can never "catch" the mouse that way
(flicker: disappears while the mouse moves, reappears when it stops).  Root
``<Motion>`` re-evaluates live bounds on every event, so the hide triggers
only when the pointer is genuinely over the widgets and never on motion
elsewhere.

**Only an error row hides on hover**: ``_error_active`` is the gate for
hover-hide, so live progress stays visible until the error is dismissed.  While
active, the stage snapshot is frozen (``tot == 0``), so it stays hidden until a
fresh scan/run changes the snapshot (or expands it explicitly); the error itself
persists until cleared by ``_clear_log`` / ``_on_scan_ok`` / ``_on_run_done`` /
``_on_path_changed``.

``_show_stage_progress()`` is the single expansion point; it also clears
``_stage_hovering`` — any explicit expansion is a programmatic activation.
Used by the initial scan, ``_show_prog_stage``, ``_on_path_changed`` and
``_surface_error``.

``winfo_ismapped()`` is not used (unreliable before window realization and on
withdrawn test roots); ``grid_info()`` (via the ``_stage_shown`` property) is
used instead.

## Log autoscroll

`_log_autoscroll` is a persistent flag, initially `True`. Every user scroll
event (`<MouseWheel>`, `<Button-4/5>`, scroll keys, scrollbar click/drag) pauses
follow, sets `_log_scroll_pending`, and schedules a coalesced `after_idle`
check. Widget bindings run before the Text class binding, so `yview()` is
sampled only after the viewport moved; `_poll_logs` skips `see("end")` while
pending, and the check restores follow only when `yview()[1]` is at the very end
(any upward scroll, even one line, clears it).
