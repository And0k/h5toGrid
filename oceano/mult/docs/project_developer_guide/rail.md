# The rail

`mult/rail.py` — the vertical rail: **one tab per configuration**, with its own progress
bar. It replaces the `tab` column that stood in for it in the probe table, which repeated
the `stem` column and left the progress fill floating in bars that belonged to no row.

A rail entry is a **configuration** — the run-YAML stem discovered under `_raw/cfg_proc/run`.
The *actions* on one configuration (Preview, Regions, Filters, …) are a different thing and
have [their own bar](tab_bar.md).

The cell text and the "nothing to show" rule are **not** spelled here: both come from
[`mult.tabs.TabState.label`](tabs.md), so the rail and the run gate read one value and one
decision. The bar beside it is that same `frac` drawn twice, text for the accessible name and
a bar for the eye. A second spelling of the cell would drift from the run rules.

| Piece | Kind | What it owns |
|---|---|---|
| `RailEntry` | pure | one cell: stem, label, selected, muted, `fill` (`None` = nothing to show) |
| `rail_model(candidates, states, sel)` | pure | the entries in scan order, states joined by stem |
| `rail_titles(entries, budget)` | pure | the caption per entry, sized to its share of the height |
| `build_rail(...)` | widget | the `pn.Tabs`; returns the per-stem bodies |
| `retitle(tabs, entries)` | widget | writes captions and fills **in place** |

## It is a real `pn.Tabs`, and what that buys

`tabs_location="left"`, `dynamic=True`, `closable=True`. Three behaviours stop being rules we
re-implement and become the widget's own:

| Was hand-built | Now |
|---|---|
| a ✕ button per row | `closable=True` — the native close affordance |
| a "selected" flag painted per row | `active`, plus `dynamic` rendering only that configuration |
| an `on_select` per row button | one watcher on `active` |

The **✕ has no handler**: Panel exposes no close callback, so the removal is *observed* —
Bokeh drops the `TabPanel`, Panel's `_comm_change` reconciles `objects`, and `_watch_closure`
reports the stem that vanished. Every route to that event passes the one watcher, which is
why a hand-built ✕ was not needed and why re-adding one would double-report.

## The progress bar is painted on the header, not in the body

`tcm_gui` draws its progress as a narrow column *inside* the rail, beside the labels
(`PROG_W`). The first browser attempt put a `pn.indicators.Progress` in each tab's **body**
instead, and the geometry showed exactly why that was wrong:

```text
rail headers  x=396  43 px wide
rail host         64 px wide   → 21 px left beside the header
rail body     x=440  40 px wide → ends at 480, i.e. past the host
action tabs   x=460
```

Nothing clips an overflowing body, so the bar landed **in the gap between the two rails** —
reported as "a progress bar between both tab rails". `RAIL_WIDTH` grew to 84 px so the body
(⏸ only now) fits, and the bar moved onto the header where it belongs.

A header cannot host a widget, but the `.bk-tab` elements are siblings inside
`.bk-headers-wrapper`, so `:nth-child` reaches each one and carries a per-tab `--fill`:

```css
.bk-tab:nth-child(2) { --fill: 40%; }
```

Two sides are right only because the rotation flips them with the text, and both were confirmed
by rendering rather than argued: `background-position: right` puts the bar on the **visual
left** (tcm_gui's side), and `linear-gradient(to top, …)` fills **top→down**, matching
`_geom_fill`'s `y0 + int(h * shown)`.

The bar is deliberately narrow (6 px). A full-tab wash *does* paint the fill correctly and
still hides the active state — two tabs in the probe looked identically selected, which costs
the one cue that says which configuration is being edited.

- **The bar is painted on the header, and its *values* never move — a separate, pre-existing
  gap.** With the Run going (`stage 5/12`) and 210 s of polling, `--fill` stayed `0%` and the
  caption never gained its `▰▱` glyphs. Both read the same `frac`, so the state is the cause:
  `ProgressBank.snapshot_all` still reports these stems as `pending`. `ProgressBank.stage_start`
  only updates a key that `run_start` registered, and the pipeline attributes progress through
  `progress_bridge.set_cfg` — whose name does not match the stems the workbench registered for a
  multi-stem Run (which goes through a composite `(a|b).yaml`, `shell.run_yaml_path`). The bar is
  therefore inert today; it is not a regression, because the old `pn.indicators.Progress` read
  the very same `entry.fill`. The fix is in the attribution, not in the rail.

## The captions read bottom→up

`.bk-tab` is Bokeh's own header class. `writing-mode: vertical-rl` alone reads top→down with
the letter-top facing **right**; adding `transform: rotate(180deg)` flips **both** axes into
bottom→up with the letter-top facing **left** — the direction `tcm_gui` reads
(`TabRail.ANGLE = 90`, *"CCW → reads bottom→up"*). Both halves are needed and either alone
renders happily, which is why `tests/test_marimo_host.py` asserts both.

## The strip follows the cell, not the labels

Turned on its side, a caption's *length* runs **down** the strip, so the rail's total length
follows the stems and can outgrow the window. Bokeh already bounds it —
`:host(.bk-left) { grid-template: "header stack" 1fr / max-content 1fr }`, `.bk-header` is a
column flexbox with `overflow: hidden` — so giving the `pn.Tabs` a `height` bounds the rail and
flex-shrink fits the entries. Measured on the real cruise: two 16-character stems render
**43×105** each, strip total **210 px** inside a **900 px** host.

What flex cannot decide is *which* entry keeps its full name. That is
[`tcm_gui.rail_sizing`](../../../tcm/src/tcm_gui/rail_sizing.py) — the Tk rail's
policy, extracted rather than re-derived: `allocate()` gives every entry a height from the
label ideals within the budget (capped growth on surplus, waterfill on shortage), and
`fit_middle()` shortens a stem keeping the date head *and* the device tail. The **selected**
entry keeps its whole name; the user reads that one to know what they are editing.

Three things about the port that are not ports:

- **No per-tab font size.** `TabPanel` carries no `css_classes`, so `tcm_gui`'s `_font_at`
  shrink loop has no browser equivalent — one uniform `font-size` and the truncation happens
  in the *string*. `px`, never `rem`: at a 16 px root `0.75rem` is exactly the 12 px it was
  meant to replace, and `0.8rem` *grew* the caption.
- **A caption is never blank.** The shared policy returns `""` at extreme shortage, which in a
  browser is a tab with no header and no ✕ beside it — unreachable rather than merely cramped.
  `_caption` falls back to the device tail instead.
- **`retitle` writes `TabPanel.title` directly.** Panel rebuilds a caption from its own
  `objects`, and `tabs[i] = (name, obj)` updates that list *without* pushing to Bokeh
  (measured) — so the in-place repaint goes through the model. It is private API
  (`_panels[ref][id(pane)]`); the one place the workbench reaches into Panel, isolated in
  `_tab_panels` and degrading to a debug line rather than raising. The fills ride the same
  tick as a stylesheet swap, which is CSS and not a DOM rebuild — the reason a repaint may
  run at 3 Hz at all.

## Why `fill` is `None` and not zero

A freshly scanned probe is `pending`: the bank has never run for it, so the bar is hidden
rather than drawn empty — the same rule as the label's fill
([row state](tabs.md#state-per-row--multtabspy)).

## Why the update is in place

`rail_update` never rebuilds the column. Rebuilding on the 300 ms tick would throw away
the user's selection and re-register every row's click handler three times a second.
Rows are created once by `build_rail`; only their properties are written afterwards.

## Select by stem, never by index

`on_select` receives the **stem**. An index would silently select the wrong configuration
after a removal — the Tk rail's `remove_tab` returns the next *name*, not the next position
([§`TabRail` interaction](../../../tcm/docs/project_developer_guide/GUI/widgets.md#interaction)).

## The controls

The Tk rail reaches Remove and Disable through a right-click menu; a browser row has no
context menu, so the ✕ and ⏸ sit inline on each entry. Mute keeps the entry visible and
dimmed (the `⏸` marker in the label) — the exclusion semantics and what Remove does to the
YAML are [row state](tabs.md#mute-vs-remove), not restated here.

## The window
`app.py::build_workbench` composes the five parts of the `tcm_gui` window
([§Workflow](../../../tcm/docs/user_guide/gui.md#workflow)) — the same sections the Tk chrome lays
out as steps 1–5:

```text
path bar (path + Browse + recents)        §1
instrument + Run                           §2 controls
anchor picker (a cruise folder's _raw)     §1 dropdown
status row: [Overall][Stage] + Pause       §2 the current stage and percentage
┌ rail ────────┬ selected page ────────────┐
│ ✕ i_p01      │ Preview · Regions ·        │  §3 + §4
│  ▰▱ ⏸        │ Filters · Calibration ·   │
│ ✕   i_p67    │ Config · Metadata · Stages│
└───────────────┴───────────────────────────┘
log                                          §5
status line
```

The rail is a fixed-width column of **vertical tabs** — one per configuration, stem reading
bottom→up — and the page takes the rest; the stage tree is inside the page, so a stage node is
only ever read against the configuration that is selected.

## What changed, and why

| Was                                         | Now                                                               | Reason                                                                                                   |
| ------------------------------------------- | ----------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| a `Tabulator` of probes with a `tab` column | the vertical rail                                                 | the `tab` column repeated `stem`, and the fill floated in bars belonging to no row                       |
| a **Scan** button beside the field          | the field's own commit (Enter, ✔ Pick, a recents pick)            | two controls did one thing; `tcm_gui` offers only the selection buttons and Enter                        |
| Mute / Remove buttons for highlighted rows  | ⏸ / ✕ on each rail entry                                          | a browser row has no context menu ([the controls](#the-controls))                                        |
| Run gated on a `select` checkbox column     | Run over every unmuted entry                                      | `tcm_gui` has no such column; the checkbox was never ticked by anything, so Run was permanently disabled |
| two unlabelled progress bars                | one labelled status row, and the per-probe fill on its rail entry | "which rectangle is which" was a fair question                                                           |

## The first tab is selected after every scan

tcm_gui selects the first row after every scan and keeps the shown page equal to the selected
row ([§1. Scan](../../../tcm/docs/user_guide/gui.md#1-scan--discover-configs)) — so a scan
that finds rows selects the first one and loads its page. The alternative, an empty page
beside a populated rail, is a state the Tk chrome never has.

## A click asks; the tick applies

`app._select` **records** the stem and returns. The 300 ms tick — the one scheduler the workbench
has — calls `_apply_pending`, which shows the **newest** ask, drops the rest, and drops an ask
equal to the stem already on screen.

Four rail entries clicked in a second used to run four page swaps back to back, each a `fill_row`
recompose through the pipeline, a full config-sheet rebuild of a few hundred rows, and a preview
request — so the user watched the *first* result while the fourth was still being built ("it keeps
working through all the clicks"). This is [`lab.want_preview`](lab.md)'s newest-wins request slot
applied to the selection itself, and for the same reason: the answer to a question the user has
already moved past is not worth computing.

## A bug this found

Driving the field instead of a button exposed a **double scan**: `_commit` pushed the new
path into the recents `Select`, whose own `value` watcher called `_commit` again, so one
keystroke scanned twice — two log clears, two status resets, a second job the worker then
refused. The Scan button had hidden it, because the field's commit path was never the one a
user drove. The writes are now `discard_events`-wrapped, and
[the path bar page](path_bar.md) records why.
