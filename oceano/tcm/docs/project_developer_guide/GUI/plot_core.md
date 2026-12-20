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
limited by `input.time_ranges`, that window is for Run only).  A zoom-out or pan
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
stop at the first page and only a reset would draw the whole file.  `reset_view`
takes the full known Y extent (`_yfull`) rather than the first page's Y - a
quiet first chunk could otherwise pin reset to a narrow Y until a zoom-out
re-fit it.  A reset also always asks the owner for the full-source window (even
when X was already home) and sets `_reset_y`: every page arriving afterwards
re-applies the growing `_yfull`, so the first reset already ends with the full Y
extent instead of needing a second one; any user gesture clears the flag.

## Zoom box gestures

A zoom box maps both corners through the press-time `_Drag.geom`/`view`;
`_sync_kind` re-reads Shift/Ctrl on every motion, on release **and on a modifier
KeyPress/KeyRelease** (Shift → zoom box, latched until release or `Esc` so a
modifier release cannot cancel the framed zoom; Ctrl → X only; a band drag
stays one-axis), rebasing the gesture on a pan→box switch so the accumulated
pixels neither jump the view nor skew the box, and the drag cursor switches to
the horizontal/vertical double arrow as soon as `_box_axes` says only one axis
will apply (shared with the release).  `Esc` cancels the drag while the button is still held, restoring its
start view; `SheetTimePlot.interacting` blocks a late page from
resetting/clamping/fitting the view or the corrective retry while a gesture is
in flight; `_ensure_y_visible` anchors the nearest sample at the far edge
(window reaches into the data) instead of centring on it.

## Marks, menu and source switching

Unselected-row clicks append retained dashed marks; the canvas right-click menu
removes them (and offers zoom/fit/reset).  The source dropdown switches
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
