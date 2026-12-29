# GUI Guide

Tkinter frontend for the `tcm` processing pipeline with live progress.
Edit calibration coefficients visually, process multiple probes, and monitor
progress in real time.

## Launching

```bash
# Compiled distribution (recommended)
tcm_gui.exe "D:/data/_raw"

# From source
python -m tcm_gui "D:/data/_raw"

# With a specific file and probe filter
tcm_gui.exe "D:/data/_raw/@i_p1.TXT" "+ids=[i90, i67]"
```

The GUI runs in both distribution variants. In the noh5 (text-only) build it
works identically — template hints and tooltips describing HDF5/NetCDF fields
are filtered out, and no NC/HDF5 output is produced
(see [Getting Started — Distribution types](getting_started.md)).

## Workflow

### 1. Scan — discover configs

Enter a data path in the top field (or click **Dir...** / **Files...**) and press
Enter. The tool discovers run YAMLs in `cfg_proc/run/` and creates one tab
**per config**. You can also point the field directly at a run YAML in
`cfg_proc/run/`; Scan then loads **just that config** instead of discovering
every config in the anchor. Selecting several run YAMLs at once loads those
configs only.

> **Config vs probe**: one probe (e.g. `i_p05`) can have multiple configs —
> each representing a different deployment period with its own `time_ranges`,
> coefficients, and `raw.path`. Each config gets its own tab.

Tabs appear top-to-bottom in the backend config-scan order (configs of each
probe sorted alphabetically by file name; probe groups in scan order) — Run
processes configs in exactly the same top-to-bottom order.  The first (top)
tab is selected after every scan, and the shown tree always corresponds to
the selected tab.  **Ctrl+Tab** cycles forward and **Ctrl+Shift+Tab** backward;
expanded rows and scroll position follow the switch.  The shortcut never
changes whether the stage tree is shown or hidden, and fast repeats are
coalesced into one switch so they cannot race the page loader.

Right-click a tab for its context menu: **Remove** drops the tab instantly
(session-only — the YAML stays on disk and reappears on the next Scan);
**Disable** keeps the tab visible but dimmed (✕) and skips it on Run
(reopen the menu for **Enable**). Removed and disabled configs are never
saved nor processed on Run — Run covers only the enabled tabs, and the Run
button goes disabled when no enabled tab is left. The menu is unavailable
while processing is running; a fresh Scan clears all disables.

If the search fails (the path cannot be resolved), the top search field turns
**red**; a new search or a successful scan restores the normal color.
The app shows a **clock cursor** from startup / Scan until every config and its
metadata are loaded and functional again. While a Scan or processing run owns
the pipeline, the search path cannot be edited or browsed and anchor picks are
muted — the anchor list still opens for inspection (unselectable items).  A
Scan or Run start also clears the bottom-left status hint, and path/browse hints
(including the sheet's «enter a path / edit» hint) stay suppressed until the
phase ends: under heavy load a stale hint would otherwise cover the log for a
long time.  Run
does not change the cursor: tabs, logs and metadata stay editable while it
processes.  Closing the window asks first when processing runs (**Close /
Cancel**) or tabs have unsaved edits (**Yes = close saving only what is
actually dirty — configs and/or metadata, the default; No = close; Cancel =
stay**). The prompt groups the affected tabs by what needs saving, e.g.
`configs: a, b` and `metadata: b`; when both kinds cover exactly the same tabs
they are listed once as `configs and metadata: a, b`. A metadata-only edit no
longer asks about configs.

### Parent paths and the anchor dropdown

A cruise root (e.g. `B:\Cruises\BalticSea`) contains many `_raw` anchors.
The scan first tries the entered path shallowly; on a miss it enumerates
device directories via `meta_finder` filter and fills the **inherent
dropdown of the path field** with all anchors (`1. …\_raw`, `2. …\_raw`, …).
The caption left of the field shows the selected anchor's **number** (e.g.
`3`); any manually typed path that is not in the list restores the default
caption. The first anchor is auto-selected for tab-fill (`cfg_proc/run`
lives per `_raw`), and any other anchor is one dropdown pick away — picking
rescans that single `_raw`. Folder rules, exclusions, and burst/time sourcing:
[Organizing TCM data and metadata per setup](meta_finder.md).

### 2. Edit coefficients

Each tab shows a treeview with the config's parameters:
- **`metadata`** — device deployment file path (`info_devices.yaml` parent of `_raw`) — always editable with browse; children are `point, symbol | sea depth, h_above | lat, lon | time_range | burst_dt/t | comment` per probe deployment, with gray example hints (`P3`, `7.5`, `↟`, `60`, `600`, `2026-07-11 12:20:12`, `deployment note`) that vanish on edit; `metadata*` (asterisk) marks unsaved edits to the device file — see [Config Reference](../reference/config_reference.md#metadata--device-deployment-metadata-per-probe-infodevicesyaml)
- **`raw.path`** — data file path
- **`coefficients`** — calibration coefficients (Ag, Cg, Ah, Ch, Rz, kVabs, P_t, etc.);
  coef source `coefficients.path` shown inline in the `coefs` row
- **`raw.time_ranges`** — time window for this deployment

#### Insert rows

The sheet's *Insert rows above/below* (`right-click`) splits an interval into a copy pinned to the shared boundary — **above** sets the copy's `time_range[1] = time_range[0]`, **below** sets `time_range[0] = time_range[1]` — and numbers the new `setup` with the next free integer (`1` when splitting a flat single interval; existing flat rows first move into node `0`).
On a `metadata`/`setup` target the entries read *Insert setup N above/below* (`N` = the number the copy will take; sorting entries are removed from the sheet menus. Each split is a single native *Undo* step (no second undo system — other edits undo through tksheet as before). Paired rows are fixed (insert denied there and on top-level nodes — no insertion ever creates a top-level node); *Delete* applies only to self-added rows/columns (`Add row` parents a child under the selection, `Add column` appends at the end); a read-only sheet disables the whole context menu.


Click a cell to edit. Date fields are validated and displayed as
`YYYY-MM-DD HH:MM` (seconds stay in the stored value); editing shows the full
`YYYY-MM-DD HH:MM:SS`. Numeric fields reject non-numeric input.

**Date validation**: parseable cells of `raw.time_ranges`,
`coefficients.corrections` time ranges, `metadata.time_range`, and coef dates are
auto-normalized to seconds internally; an unparseable date cell turns
**red** (ISO `2024-01-15T10:30:00` / `2024-01-15 10:30:00` or `15.01.2024` are
accepted) or breaks the ascending order of a time-range sequence.  Run stays
disabled until `raw.time_ranges` cells parse again, and Run writes every date
cell in canonical ISO `T`-form regardless of the spelling you typed; a row with
a red (unparsable) cell keeps its stored YAML value instead. `metadata.time_range`
is journal-only and never gates Run — see
[Config Tuning §Inverted time_ranges](../reference/config_tuning.md#inverted-time_ranges).


**Path validation**: the `raw.path` cell turns **red** when the path does
not exist on disk (and the Run button is disabled).  `coefficients.path` is
**optional** — coefficients may be entered manually — but a missing file is
still flagged with red text so you can see it at a glance; it does not block
Run.  The **`metadata`** row's path cell behaves identically (red when the
device file is missing, browse works even when the file does not yet exist —
a new `info_devices.yaml` is created on Run).

**Default tint**: cells at their defaults appear blue (`#0055CC`), edited cells
are black — same rule for `metadata` (`time_range` defaults to the
current `raw.time_ranges[[0, -1]]` — copy-paste there tints instantly, live) and for `coefficients.corrections` date lists (`time_ranges`/`time_ranges`: empty means at-default).  `raw.time_ranges` itself uses the data-derived window as its default whenever data supplied one; metadata is only the fallback — the config value (the metadata-sync result) stays black when it differs from the data default.  For a config **newly generated by Scan**, the sheet overlays the first value and the last pair's second value with `info_devices.time_range` (only existing metadata edges; missing ones keep the generated data edge) while the data window stays the default, so those endpoints are black rather than blue.  Run writes the overlaid endpoints back to the run YAML.  Existing configs are never overlaid.  A live window broader than `info_devices` warns on the start and end endpoints independently, and the row label uses the same warning/blue state so header and cells always agree.  Node-label priority is error red > warning > default blue > edited black; the `raw` and `metadata` roots turn blue like any other node when their whole subtree is at defaults.  Every cell validation error (missing path, unparseable/unsorted/edge-disjoint `time_ranges`) is tracked on its row and propagated to all ancestors, so the `raw` header reddens whenever any child cell fails.

**Restoring defaults / deleting values**: pressing `Enter` on an empty cell
(or double-clicking an empty cell) opens/inserts its default.  Deleting a value
and clicking away commits an empty value instead — it stays empty (stored as
`None`/`RESET` where applicable), so deleting never silently resurrects the
default.

**Deleting a path**: clear the floated `raw.path` / `metadata` field and the cell empties, the dim placeholder returns and the path reads as `""` — a deleted path never resurrects on the next hover.

**Time window hover**: hovering `raw.time_ranges` shows the live relation to `info_devices` — _matches_ (equal), _broader than_ (warning tint), _differs_ (narrowed/shifted) — recomputed on every hover/edit, not a stale scan-time message.

Hold **Ctrl** at startup (or while confirming a search/coefs path) to load
  the full config tree (all sections: `raw`, `coefficients`, `processing`, `write`, `control` —
missing values are filled with defaults).  The same switch is available at any
time from the **right-click menu on a rail tab**: the entry reads `Full mode`
while simplified and `Simple mode` while full, so switching works in both
directions and rebuilt sheets keep their unsaved cell edits.  Cancelling a
Browse dialog with Esc keeps simplified mode: no config changed, so the warning
hint keeps appearing on the next Ctrl hover. While simplified and `Ctrl` is
held, the search-field / Browse hover status gains a warning-colored hint that
confirming engages full mode; Ctrl held when opening Browse or while confirming
the selection counts, so selecting a path engages full mode even if the key is
released inside the native dialog. Once full mode is engaged the hint is
removed immediately. Edits to any section are saved to the run YAMLs on Run,
same as coefficients.  A node whose whole subtree is still at defaults starts
  contracted — including `raw` and `metadata` when every field is default —
while a top-level section holding any override, for example an edited
`write.tsv.text_path`, starts expanded.  The second level inside a section always
stays contracted, so the tree never unfolds on load; its changed descendants
are already expanded and appear as soon as you open that level.  Reloading
follows the new state.

**Instant apply** (data-independent triggers only): the `coefficients.corrections`
triggers `zeroing.g0xyz`, `azimuth.coordinates` and `azimuth.azimuth_add` each carry a ☑ cell
right of their values. Each trigger applies fully on its own — `g0xyz`
computes `Rz`, `coordinates` shifts `azimuth_shift_deg` by declination,
`azimuth_add` adds its offset — and clears only its own cells.
Empty triggers show a disabled ☑ (in sync); complete input enables it (pending).
Clicking it computes with the same pipeline calls as
Run, adds to the current coefficient (never replaces it), stamps the updated
calibration date, updates the coefs cells in-sheet and clears the trigger — all
in memory, YAML syncs on the next Run. `Ctrl+Z` reverts the whole apply in one
step; `Ctrl+Shift+Z` reapplies it. `time_ranges` / `time_ranges` need
data windows and stay Run-time only. A partial/non-numeric trigger reddens its
tree label and disables Run until completed or cleared — same precedent as an
invalid `raw.path`. See [Configuration §Updating coefficients
via zeroing](configuration.md#updating-coefficients-via-zeroing).

Without Ctrl (simplified mode), **Scan** saves newly generated configs with
full-resolution output binning (`processing.binning`: `dt_bins = [0]`, `dt_bins_min_save_text = 0`) —
explicitly overwriting the full-mode defaults, unless the launch command line
overrides them (e.g. `processing.binning.dt_bins=[0,600]`; see the [CLI guide](cli.md)).
Existing configs and **Run** keep their YAML values; when a YAML omits the
`processing.binning` settings, the full-mode defaults apply.

### 3. Run — process data

Click **Run**. The tool:
1. Saves only the **changed** coefficients of the **enabled tabs** to YAML —
   untouched scalar text is preserved, a no-op produces no file change and no
   backup, and a distinct pre-write state gets its own timestamped backup
   (` - original<yymmdd_HHMM>` for a Scan-generated config, ` - backup<yymmdd_HHMM>`
   for a pre-existing one)
2. Processes the enabled configs with edited YAMLs (removed and [disabled](#1-scan--discover-configs) configs are skipped)
3. Shows progress live: the **left rail** attaches a vertical progress fill to
   each tab (config-level stage weights → overall fraction), and the **status
   row** shows the current stage bar + description; the bar's unfilled part is
   the planned-but-not-done work, drawn in the warning colour

After a successful calibration run the normal config receives the coefficients,
the trigger config is retired as `…-calib.yaml`, and the tab follows the normal
YAML. Processed clean tabs are reloaded from the whole on-disk YAML, so keys you
deleted by hand disappear; dirty or unprocessed tabs keep their state.

The plot legend's source dropdown lists every available source as
**`kind: file name`**, as a raw + live pair per source file: the original
input (**raw** and **from source**, both read exactly that file), and for a text
input with a covering raw archive also the archive pair (**raw**
`*.raw.nc/group` and **from source** — automatically chosen sources draw from
the archive and the dropdown names it), every discovered NC/TSV
result (**result**, ranked by resolution with NC winning a tie), and
**other processed file…** for opening an arbitrary processed NC/TSV.  The
output source reads only the **visible time window**, keeps the base selection,
pan/zoom and limits, and is selected by default when a result exists.  TSV
split-period files are combined for the visible span; values are the already
processed, rounded output.  An NC opened through the picker is searched only for
the current probe group.  The selector is followed by `:` and the channel
checkboxes; its field is exactly as wide as the picked entry, grows to the
longest entry while the list is open, and narrows again after a pick or when the
list closes.  Each
source starts with its first two channels checked and remembers its own set;
switching sources fits Y to the selected data.  A source or channel change is
also applied to every other open configuration that can show it without reading
a file (the same file's loaded data); a tab that would have to read keeps its state.
`control.plot.run_overlay`
controls output entries: `off` never offers them, `auto` offers them when RAM
allows, and `on` forces them.  If the RAM guard blocks `auto`, the reason appears
next to the dropdown.  With `control.execution.use_h5=off` (or no HDF5 support) NC results
are not offered and existing processed TSV becomes the automatic fallback; an
arbitrary processed file is still available through the picker, and the base
plot keeps working.

While a probe is loaded, a full-width time-series plot fills the free area under
the sheet rows.  Click it to focus, then use the mouse wheel to zoom at the
pointer, drag to pan (or use the X/Y axis bands for one axis), Shift+drag for a
zoom box, and the arrow/Home/PgUp/PgDn keys for keyboard navigation.  A wheel or
`+`/`-` zoom of both axes re-fits Y to the samples visible in the new X window, so
the curves fill the plot vertically instead of keeping the old page-wide Y span;
Ctrl zooms X only and Shift zooms Y only.  Dragging follows the modifiers live:
Shift pressed mid-drag turns the drag into a zoom box and it stays one until
the button is released (`Esc` cancels it), while Ctrl confines it to X; the
cursor shows the axis the box will apply.  A drag that starts where the pan
cannot move (the X view already ends at the data edge) becomes an X-only zoom
box right away, with its rectangle drawn on the first motion; a pan that
reaches the edge after it has moved simply stops there and stays a pan.
`Esc` cancels a drag in progress even while the mouse button stays held, and
restores the view it started from.
A zoom box keeps exactly the frame you
drew even if a page of data arrives mid-drag, and a loaded page never moves the
view while you are dragging.  Move the pointer to the log's top band or the lower
half of the plot to reveal the
channel checkbox frame; while the frame is not hovered it lists only checked
channels, and hovering it restores the unchecked ones.  A plain channel checkbox
click fits Y to the visible data; Shift-click keeps the current Y scale.
Hovering the checkbox frame or any of its controls (after the dwell delay) shows a
compact card with every plot gesture: mouse actions and keyboard shortcuts for
zoom, pan, fit, history and marks. A channel checkbox or the source selector
also publishes its own short hint in the status bar immediately; for a channel
the status first shows that parameter's definition (raw input column or
computed value) from the [parameter reference](../reference/parameters_reference.md),
with the legend hint below it.
Clicking the plot with a `time_ranges` row's **cells** selected writes the clicked
time into the leftmost selected cell first, then the next one to the right,
whichever direction the cells were selected in (the run restarts at the leftmost
cell once every selected cell was filled).  This works for the corrections
windows too (`coefficients.corrections.zeroing.time_ranges`,
`coefficients.corrections.azimuth.time_ranges`): selecting such a row retargets
the click fill to it, while the plot shade and its draggable edges stay bound
to `raw.time_ranges` — and, since the shade does not move, the click leaves a
coloured dashed marker and a same-coloured journal line, as an unselected
click does.  Selecting the whole
`time_ranges` **row** behaves the same way over all its cells, starting to
*replace* values at the first cell (the one tksheet highlights with the row)
instead of appending new values after the existing ones.  A click close to an
already-set edge adjusts that same cell instead; a click on the opposite side of
the plot — nearer the closest visible plot edge than to any already-set
value — fills the next cell.  Dragging a window boundary counts as setting that
edge too, so the following opposite-side click fills the next cell.  The clicked
time is kept in full — sub-second fraction included, shown trimmed in the editor
(e.g. `.6` for `.600000`) and saved to YAML exactly as clicked; nothing is
silently rounded to whole seconds.
Clicking the plot without selecting any `time_ranges` row writes a colored
coordinate line to the log and leaves a dashed mark; the canvas right-click menu
removes all marks and also offers zoom, fit-Y, reset and the **Combine all
plots by time** switch: while it is checked, every tab shows the same time
window and any zoom/pan/reset of the shown plot is copied to the others;
unchecking it returns each tab to its own full bounds.  The switch is shown only
while several configurations are open.
  A reset shows the
whole source and keeps following the loaded pages until the full Y extent is
known.  Pan/zoom never moves
beyond the data, X never zooms below one minute, and Y follows the nearest sample
if the visible interval would be empty (an off-data box keeps its span and reaches
toward the data).  A small pan keeps the samples already drawn: an approximate
page holding only a few points of the view is merged with the previous one
instead of replacing it, and panning past the loaded data loads only the new
side (with half a view of look-ahead), never the visible range again.  A
zoom-in that needs finer data loads it in the background while the old samples
stay drawn - they are replaced by the finer page, never mixed with it - and the
plot does not repaint while you still hold the mouse button (a drag is applied
on release).  Switching tabs keeps each tab's own view; a tab at its initial
or reset view does not affect the tab you switch to.  Axis labels are thinned when
they would touch: Y labels keep at least one line of vertical space, X labels
keep half the shorter neighbour's width between them.  Wide
views page in adjacent chunks.  Plot previews are read-only: timestamps are not
snapped and no diagnostics or corrected `@`-files are written.  When the raw NC
already contains the current probe's data, it is read instead of the text source.

While a page is read by chunks, the loaded part is drawn immediately and the
not-yet-loaded remainder is filled with pale gray (the tint adapts to the light
and dark theme) wherever the view leaves what is in memory - data still held is
never grayed, and the plot loads the whole file, not only `raw.time_ranges`
(that window bounds Run).  A zoom-in reloads the view at finer resolution with
the old samples kept and their background tinted until they are replaced, and
the plot does not repaint while you still hold the mouse button.  The stage
indicator shows **Рисую…** meanwhile, and hovering the plot hints that you can
keep working without waiting for it.
Developer contract: [Plot Canvas Core](../project_developer_guide/GUI/plot_core.md).

The Run button is disabled while no enabled tab is left (all removed or
disabled) and during an unsuccessful scan; it also stays action-gated on
invalid `raw.path`/dates or blocking calibration — same checks as the
processed set.

### 4. Monitor

- **Left rail (progress column)**: per-config fill, aligned with each tab —
  stages raw → coefs → process → write (NC/TSV passes + combine)
- **Search-path caption**: overall percentage and current probe while busy —
  `{pct}% Probe {id}` / `{pct}% scan`, tinted with the left-rail fill colour
  and tooltipped `Overall progress` (the rail's done fill and the terminal
  caption after completion).  During Run the percentage is the mean
  of the left-rail fills, so it reaches 100% only after the last config is
  marked done, not when its write starts; after a run, and when a completed
  run is restored from the journal, it becomes `100% done: {summary}` (the same
  text as the terminal `[# Done] …` boundary)
- **Status row**: one formatted hierarchy line —
  `1/4. Raw›Chunk 2/10` (blue index/denominator,
  red `›`, subscript totals); the short bar tracks the current chunk.  Live
  hierarchies stay left-aligned; plain scan/idle captions are centered.
- **Stage tree**: a stage/substage turns green on its `[# … done]` boundary;
  `done/total` waits for the denominator.  A row still open at `[# Done]`
  (or replaced by the next stage without a done marker) stays red as
  `unclosed`.
- **Log panel**: all pipeline log messages with color-coded severity. Stage
  boundary prefixes (`[### …]`) use the hierarchy/function colour; the rest of
  the line keeps its severity colour (warnings stay orange, errors red). Debug
messages are hidden by default; move the pointer to the log's top-right
corner, just below the plot, to reveal the **Debug** checkbox, then tick it to
show or hide them
  instantly. Even while hidden, the newest debug line also appears in the
  status bar (bottom-left), refreshed at most once a second; once no scan,
  run, or plot load is running, a second without new debug lines clears it
  again — moving the pointer over the window shows the usual hints instead.
  Right-click the log for the same **Show/Hide debug messages**
  command, Select All / Copy, **Save to file…** and **Clear**. Right-clicking
  inside a selection switches the save entry to **Save selection to file…** and
  exports only it. Save writes Markdown (links stay clickable) to
  `<anchor>/cfg_proc/log/<date>_<time><scan|run>[-sel].md` by default; Clear
  empties the log. Drag the thin divider above the log to resize (never below
  one row); double-click the divider to collapse to one row, double-click again
  to restore. File paths in log lines render as links — files show their file
  name, directories the full path; hovering a link shows the full path in the
  status bar, and clicking one opens it with its OS-associated application
  (Ctrl+C copies a selection with clickable hyperlinks; hidden debug messages
  are never copied). Right-clicking a link
  opens the Windows file menu for its target; right-clicking inside a
  selection always shows the log menu instead, so selected text can be copied.
  Hovering a link in the status bar itself shows the full path in a row
  below the status text
- **Stage tree**: hover a tab's own segment of the narrow progress column to
  open **that config's** raw → coefs → process → write tree; moving along the
  bar switches the visible tree to each segment's config. Hovering the
  Run/Pause button shows the selected/running config instead (the stage
  sequence behind those rows is in
  [Processing Guide §Pipeline stages](processing.md#pipeline-stages)).
  It stays open while the pointer is over the column, the button, or the tree
  itself; moving anywhere else closes it after a short delay. Clicking a tab
  while the tree is open switches it to that tab and restarts the hide delay.
  During Run it follows each config automatically (an open cell editor defers
  only the tab switch). Starting a Run replaces the tree with the current plan
  in normal foreground — old journal colours are not replayed into configs
  being reprocessed. Once the plan is ready, numbered rows show their
  denominator immediately (`Binning raw 0/5`, `NC 0/4`), then the live counter
  (`Binning raw 3/5`, `NC 2/4`); a completed pass keeps the index without the
  denominator (`Binning raw 5`, `NC 4`), and an incomplete pass is red with an
  error in the log. The `Raw` row owns the CSV chunk counter: Scan seeds
  the pre-Run plan as `0/13`, then Run advances it to the actual `N/13`
  sequence as chunks are read (the parent `Raw` row stays count-free).
  Hovering a counted row explains what its `n/total` means;
  `Binning raw` also shows the configured `dt_min_binning_proc` threshold, and
  `Read` clarifies that its index counts merged CSV chunks while NC/HDF5 sources
  load in one pass and therefore show no chunk counter. On a successful
  multi-probe Run, each probe's `NC`/`TSV` index is completed from its journal
  `done` marker when the probe is shown, even if its live cache was captured
  mid-run, and the run-level `Combine` row is green on each probe, including the
  one that did not emit its boundary. `Combine` is not shown for a single-probe
  Run (it never runs); multi-probe Runs show it when it completes. Hiding and
  re-showing the tree keeps its finished state. Click a stage or sublevel to
  scroll to its start; click the same row again to cycle its warnings/errors and done messages.
`Raw`, `Raw.Save`, `Write.NC`, `Write.TSV`, and the `Write` row show one icon per file.
Config-planned input, NC, TSV, VSZ, and the raw archive (`*.raw.nc`, on `Raw.Save`) are attached
  even when no journal exists; a journal replay merges by path, so the same file is never repeated or dropped.
  The icon encodes two facts — whether the path is planned by the current
  configuration and whether it exists (for NC/HDF5 the file must also contain a group with this probe's data): `📄`/`🧊`/`📈` for an existing planned text/NetCDF/Veusz
  file, `💠` for a planned file named by the journal but not yet on disk, `◇` for a planned file
  that is missing and absent from the journal, and `▪` for an existing historical file that the
  current configuration does not plan. Hovering an icon shows its full path plus a localized
  comma-separated description after `—` (file kind, existence, plan status, and journal provenance);
  clicking opens the file. A missing planned file turns its row warning-coloured and is reported in
  the log.
  After a run, a click loads that item's historical section under a one-rule `Loaded [processing.log]›part (Run #…)`
  header; the file name opens the journal in its default app, the raw lines keep the live
  time/function/level formatting, and `End of loaded …` closes the section above the final rule. Stages that
  the current configuration no longer produces stay visible in gray. The log reports whether journal history
  was found (or why not) right after Scan.
- **Status bar**: hover/help and surfaced errors; "Ready" at idle. The final
  run summary is a distinct green `[# Done] …` log line.

### 5. Pause / Resume

Click **Run** again while processing to **Pause**. Click again to **Resume**.
Pause freezes both logging and progress updates at the next checkpoint.

While a **Scan** is paused, the next click asks what to do: continue the scan,
stop it, or run on the configurations already found. Stopping unwinds the scan
at its next checkpoint; choosing Run starts it as soon as the scan worker has
stopped.

## Browse modes

| Button | Action |
|--------|--------|
| **Files...** | Select specific data files → regex pattern → auto-scan |
| **Dir...** (Shift held) | Select a data directory → auto-scan |

The top search field's file dialog title lists the data extensions usable in
this runtime (`*.txt/csv/tsv`, plus NC/HDF5 when binary I/O is enabled) and
states that archives with them or `.yaml` configs pointing to them are accepted;
the list follows `control.execution.use_h5`.

Reopen rule (2nd press): the dialog opens at the deepest existed part of the
field value — the value itself when it is a directory, else the first existed
parent (patterns/globs resolve to their existed directory; a multi-path value
splits at commas before drive letters so `@i,t-chain` stays whole). An empty
field reopens at the last successfully picked folder, not at its parent.

## Coefficient reload

Edit the **`path`** row under `coefficients` (coef source `coefficients.path`,
shown inline in the `coefs` row) to load coefficients from a different file
(HDF5 or YAML). Press Enter or click Browse to reload.
You can also leave `path` empty or pointing to a missing file and type
coefficients manually in the `coefficients` section — the Run button stays
available (only `raw.path` gates it).

## Export to Excel calculator

Right-click the empty area below/right of the sheet rows, or a disabled (out of
used range) empty cell, and choose **Export to Excel calculator**. The command
uses the current tab's `raw.path`, the coefficients
from the current YAML, and the current interface language. When coefficients
have unsaved edits, a dialog asks whether to use the edited values or the YAML
values.

The exported workbook uses Power Query when `raw.path` points to a concrete
TXT/CSV file, so it stays small and loads rows when opened. See
[Excel Calculator Workbook](excel_calculator.md) for the CLI options, the slow
embed mode, and the row-range option.

## Help

- **Hover** a row: the status bar shows the field's short help; staying on the
  row opens a detailed tooltip (auto-closes after 3 s; status switches settle
  in 0.3 s so quick pointer passes don't flicker). Hovering the empty area below
  the rows shows the sheet-editing hint immediately in the status bar (no dwell
  delay); the hint is muted while a Scan or Run owns the app.
- **F1**: opens the documentation browser — at the selected row's section in
  the config reference (child rows open their parent's section), at the
  `path_field` section when the path entry has focus, or the readme when
  nothing specific applies. Complex formulas live on methodology pages
  (e.g. pressure `P_t`) and are linked from the tooltip.

## CLI reference

```
tcm_gui.exe [PATH] [OVERRIDES...]
```

| Argument | Example | Purpose |
|----------|---------|---------|
| `PATH` | `"D:/data/_raw"` | Data path (prefills entry, auto-scans) |
| `OVERRIDES` | `"+ids=[i90]"` | Hydra overrides passed to pipeline |

Overrides from the CLI are applied during **Scan** (config discovery).
During **Run**, only the YAML files (edited by the user) are used — CLI
overrides are not re-applied.

## See also

- [Organizing TCM data and metadata per setup](meta_finder.md) — folder structure, device dirs, bursts
- [Configuration Schema and Device Metadata Reference](../reference/config_reference.md) — all YAML fields with hover tooltips
- [GUI Internals](../project_developer_guide/GUI/_index.md) — programmer-facing architecture
