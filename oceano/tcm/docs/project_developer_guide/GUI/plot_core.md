# Plot Canvas Core

`SheetTimePlot` (`src/tcm_gui/plot/core.py`) owns the full-width Tk canvas under
the sheet rows: rendering, the unloaded-span fill and every plot gesture.  The
rest of the `plot/` package (data adapter, legend, model, raster) and the paging
lifecycle are mapped in [Interactive Time Plot](plot.md).

## Overlay canvas

`SheetTimePlot` is a separate `tk.Canvas` placed from the row-index left edge to
the scrollbars, so events never reach tksheet (a plot click cannot reset the row
selection) and horizontal column scrolling does not move the plot.

## Render ladder, axes and labels

The render ladder drops X labels first, Y labels second, keeping a bare strip
until the free height is below 4 px.  `nice_ticks` steps down the 1-2-5 ladder
until two ticks fit.  The axes fill the canvas to its top and right edges; only
the Y-label gutter on the left and the X-label strip at the bottom remain, with
small label gaps.  Y labels closer than one linespace are thinned
(`thin_pairs`), and X labels keep at least half the shorter neighbour's width
as free space (`place_labels(gap_factor=0.5)`).  No trace-name legend is drawn
on the canvas itself - channel names live in the checkbox frame above the log.

## Unloaded spans are filled, not blank

`_draw` shades the canvas outside the drawn data extent `[self._xmin,
self._xmax]` - the exact extent of what is in memory, so the fill only changes
when memory really does - clipped to the known source extent `_xfull` and to
`set_expected_x` (an output source's own bounds; the base source is never
limited by `raw.time_ranges`, that window is for Run only).  A zoom-out or pan
past the loaded window therefore immediately shows what is not in memory yet;
the fill is `bg` mixed `_UNLOADED_MIX` toward `fg` (pale gray on the light
theme, a slightly lighter dark on the dark one) and adapts to both themes
instead of a fixed Tk system color.  `set_stale(spans)` tints the background -
under the traces, so the old samples stay visible - of spans whose in-memory
samples are being replaced by a finer page (a zoom-in), and the tint recedes as
previews of that page cover more of it; the processing-window tint stays the
separate yellow `shade`.

## Keyboard focus and view history

A click on the plot focuses its canvas; `_focus` re-asserts once because closing
a tksheet dropdown runs `MT.focus_set()` from the dropdown's `<FocusOut>` during
the first focus call (otherwise PgUp/PgDn/Backspace would scroll the sheet
instead).  Background page reloads keep the view history:
`set_series(reset_view=False)` clears `_back`/`_fwd` only on a real view reset,
so Backspace/Shift+Backspace step the user's pan/zoom trail instead of dying
after the first reload.  Single-key gestures match the physical key through
`keyboard.latin_key` (same keycode table as the Ctrl shortcuts), so `F` (fit Y)
also works on Cyrillic layouts where the keysym is renamed.

## Pan, zoom and clamping

Core pan/zoom is clamped to the data extent (`set_limits` stays unclamped);
every user zoom/pan logs one `lf.info` line with X rendered as calendar time.
An X+Y zoom (wheel, `+`/`-`, menu inside the plot area) re-fits Y to the samples
visible in the new X window (`_visible_ylim`, shared with `fit_y`), so Y follows
the visible data immediately instead of waiting for a corrective page reset;
Ctrl/band X-only and Shift/band Y-only zooms keep their axis untouched.  The
navigation extent (`_xfull`/`_yfull`) only grows while the trace set is
unchanged (union over loaded pages) and `set_data_extent` widens X to the scan
edges; otherwise a page-sized extent would turn zoom-out and `reset_view` into
no-ops.  `_home_x` (reset X target) follows the source X extent: an
authoritative `set_data_extent` replaces it (never unions), so a corrupt first
page cannot pin reset, and it also widens the untouched initial view (only
while `xlim` still equals the first page): otherwise the automatic load would
stop at the first page and only a reset would draw the whole file.  A series
with no finite samples (creation before the first page, an empty page) never
re-homes or moves the view — its fallback `(0, 1)` extent would otherwise pin
limits near the epoch and make the missing-span top-up request that window;
the untouched initial view instead follows the first real page and then the
source extent, so after load and after reset the limits are the source
edges.  The X extent comes from every line with samples — an all-NaN channel
still bounds the time axis (only its Y extent falls back); rendering before
any limits exist is a no-op.  `reset_view`
takes the full known Y extent (`_yfull`) rather than the first page's Y - a
quiet first chunk could otherwise pin reset to a narrow Y until a zoom-out
re-fit it.  A reset also always asks the owner for the full-source window (even
when X was already home) and sets `_reset_y`: every page arriving afterwards
re-applies the growing `_yfull`, so the first reset already ends with the full Y
extent instead of needing a second one; any user gesture clears the flag.

Y zoom gestures (wheel/menu/key `_zoom`, Shift-drag box) apply the requested
limits exactly — no leading-edge snap and no minimum-span floor. Repeated
wheel zoom-in therefore scales the span by its factor every tick; the only
Y adjustments left are the `_fit` clamp to `_yfull` and `_ensure_y_visible`
re-anchoring a completely empty Y window (span preserved).

## Zoom box gestures

A zoom box maps both corners through the press-time `_Drag.geom`/`view`;
`_sync_kind` re-reads Shift/Ctrl on every motion, on release **and on a modifier
KeyPress/KeyRelease** (Shift → zoom box, latched until release or `Esc` so a
modifier release cannot cancel the framed zoom; Ctrl → X only; a band drag
stays one-axis), rebasing the gesture on a pan→box switch so the accumulated
pixels neither jump the view nor skew the box, and the drag cursor switches to
the horizontal/vertical double arrow as soon as `_box_axes` says only one axis
will apply (shared with the release).  The Y side of a box is never spared for
thinness — any nonzero height applies Y (except Ctrl/X-axis drags, X-only by
construction); the X side keeps its click/slab sparing.  `Esc` cancels the drag
while the button is still held, restoring its start view;
`SheetTimePlot.interacting` blocks a late page from
resetting/clamping/fitting the view or the corrective retry while a gesture is
in flight; `_ensure_y_visible` anchors the nearest sample at the far edge
(window reaches into the data) instead of centring on it.

## Marks, menu and source switching

A click with a `time_ranges` row selected either adjusts the same edge or
fills the next cell (`_fill_target`/`_fill_mark`, per `(row, sequence)` run; an
unselected click resets the run, while dropping a dragged boundary *seeds* its
slot as consumed — it is an already-set visible value, so the next click fills
the following cell instead of restarting at the sequence head): when the click is no farther
from the nearest already-set visible value (a slot consumed by an earlier click
in the run, inside the visible x-limits) than from the closest visible x-limit,
that same cell is adjusted; otherwise — e.g. a click on the opposite side of the
plot, nearer a plot edge than any set value — the next unconsumed slot of the
sequence is filled (wrapping to its head).  For selected cells the sequence is
the sorted slots (selection direction never matters); for a whole-row selection
it is every column rotated to start at tksheet's active cell (`_active_data_col`
— the first cell, which tksheet highlights with the row), so row clicks
*replace* values from there instead of appending after the existing ones.
`place_value(..., prefer=target)` replaces the target cell in place, falling
back to its sorted trials only when the direct replacement would invert the
order.  The shade and its draggable window lines always read `raw.time_ranges`
(`ranges_iid`); when a corrections `time_ranges` row is selected instead, the
owner's `pick_iid` resolver retargets only the click fill (`_pick_row`) to that
row, leaving the shade untouched; a successful non-shade fill also retains the
dashed coloured marker + coloured journal line (`_mark_and_log` → `log_line`)
an unselected click gets — raw fills keep neither.  Sample encoding preserves the full clicked time end-to-end
(`model.encode_cell`/`format_x`): a `datetime64[ms|us|ns]` sample lands as
`format_x` text with whole seconds always spelled and a real sub-second
fraction kept trimmed (`.600000` → `.6`; exact seconds stay plain, never a
spurious unit fraction like `.000`).  The same fraction survives the sheet
helpers (`display_date`/`edit_text`/`iso_secs` in `_cell_spec`) and the YAML
write, and the single parse boundary (`csv_io.time_corr.parse_time_ranges`,
pandas `format="ISO8601"`) accepts whole/fractional mixes per element — no
silent truncation anywhere on the path.

Unselected-row clicks append retained dashed marks; the canvas right-click menu
removes them (and offers zoom/fit, *X to original limits* — the source extent —
and *X to raw.time_ranges limits* — the configured processing window, disabled
when none is configured).  The source dropdown switches
raw/live-calc/output without resetting the viewport; each source starts from its
first two channels and keeps its own checked set, switching fits Y to the
selected data.  A plain channel checkbox click fits Y to the visible data,
Shift-click keeps the current Y scale.

## Limits

Time plots never zoom below one minute, X/Y views stay clamped to the data
extent, and `_ensure_y_visible` recentres Y on the nearest sample whenever the
whole Y interval would be empty.  A pan is only turned into an X-only zoom box
(`_x_pan_refused`, `_Drag.auto_zoom_x`) when it is impossible from the start -
the first motion already pushes past the X edge.  That box is drawn in the same
motion event and `_end_zoom` ignores its vertical side.  Once the pan has moved
(`_Drag.panned`), the edge clamp keeps the view at the boundary and the gesture
stays a pan: release and press again to zoom there.
