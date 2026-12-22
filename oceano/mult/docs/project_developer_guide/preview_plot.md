# Preview plot

`mult/preview_plot.py` — the first thing a user actually sees react to an edit.

It draws the `after`/`before` pair [`preview.recompute`](preview.md#the-loop) returns: the
**filtered** result over its **unfiltered baseline**. A row the filter rejected shows as a gap
in the solid line with the baseline still visible under it. That is the entire reason the
baseline exists — a rejection that is merely *absent* tells the user nothing.

The module is compute-free: it takes a result and draws it. It never loads, never fits,
never writes. It also never decides **how many** points to draw — see below.

## Datashader rasterises, Bokeh keeps the canvas

The plot is **not** a hand-built Bokeh figure any more. `shade()` hands the whole frame to
`hd.datashade` and Panel mounts the result, so what crosses the bridge is one `ImageRGBA` the size
of the canvas: a 3.8 M-sample window and a 2 000-sample one cost the same to draw. Pan and zoom
re-aggregate, because the object is a HoloViews `DynamicMap` — and that only happens under the
**Bokeh backend**, which the notebook's first cell loads with `hv.extension("bokeh")`.

| decision | why |
|---|---|
| `aggregator=ds.any()` | a `count` would put "how many samples landed in this pixel" on the y axis. `any()` keeps *one sample's value*, so the axis stays the quantity the user is reading. |
| `cmap=[color, color]` | a flat two-stop map is how one pass gets one colour: every value maps to the same pair of stops, so the colour scale invents no value range. |
| `line_width=SAMPLES_PER_PIXEL` (1) | a line can show one sample per pixel column; `any()` then decides *which* sample that is. |
| `pixel_ratio=PIXEL_RATIO` (2) | 3.8 M samples in a 260 px band is ~15 000 per column, so supersampling is what keeps the line from looking like a bar chart of where samples happened to fall. |
| axis opts on the **element** | `hd.datashade` returns a `DynamicMap`, whose options are a `Layout`'s, and `xlabel` is not one of those (measured: *"Unexpected option 'xlabel' for Layout type"*). |

**Bokeh's own `decimation` cannot do this for a time series** — it is a scatter-glyph property and
this is a line (measured on bokeh 3.9.2: `Line` has no `decimation`). That is the whole reason the
adaptation is Datashader's job and not a stride in Python: a stride would hide exactly the spikes
the pair exists to show, and it would be invisible — the plot would still look like a line.

The plot is swapped **in place** (`pane.objects[slot] = …`), never rebuilt: the column is a child
of the workbench layout and replacing it would remount the page around it on every result.

## Two design points

**The column list is derived, not declared.** `columns()` reads the data vars the result
actually carries, in reading order, and appends anything it does not recognise. A new kernel
output is therefore plottable without editing this file. Reading from `after` (not `before`)
means a variable the filter emptied entirely is still offered — the user may want to look at
exactly that.

| kind | rule |
|---|---|
| order | `Vabs`, `v`, `u`, `Vdir`, `inclination` — speed first, then its components, then direction and tilt. Not alphabetical: it is the persisted order in [§Column order](../../../tcm/docs/reference/config_tuning.md#column-order) with `Vabs`/`Vdir` pulled to the front, since the lab plots one variable at a time and speed is the one a user opens on. |
| unknown | appended, sorted — never hidden |
| axis label | the column name, **no unit** — the processed dataset carries no unit attributes |

**One variable at a time.** A selector switches the variable; the two passes share an axis
because they *are* the same quantity — why, and why the axis carries no unit:
[the plot shows one variable at a time](../reference/decisions.md#the-plot-shows-one-variable-at-a-time-and-names-it-without-a-unit).

## The outer join is the load-bearing line

`overlay()` joins the two passes on time with `how="outer"` — why, and the mutation that
nearly hid it:
[a rejected row keeps its baseline underneath](../reference/decisions.md#a-rejected-row-keeps-its-baseline-underneath).

A variable present in `after` but missing from `before` raises `KeyError` rather than becoming
`NaN`. It cannot happen — `recompute` runs both passes over one `ds_raw` through the same
`process` — and a mismatch would be a real bug. Smoothing it into a column of `NaN` would
turn a loud failure into a silently empty line.

## States

| Method | When | Effect |
|---|---|---|
| `show_placeholder()` | composed, before any probe | the message, empty axis — no empty Bokeh rectangle |
| `show_result(res)` | an adopted result | re-targets the variable list, redraws, reports the point count |
| `show_error(exc)` | `job_error` — empty window, vanished file | **keeps the last good plot**, shows what failed |

`show_error` deliberately does not blank the pane. The previous result is still the best thing
on screen, and the message is what says the newest pass failed. This is the "renders the error
in the pane, does not kill the tab" rule.

## Wiring

Composed in `app.build_workbench` as the first tab (`workbench.preview`). Driven from
`_on_result`: `show_result` on an adopted preview, `show_error` on a failed job,
`show_placeholder` on a rescan.

## Tests

`tests/test_preview_plot.py`: the column list against present/absent/unknown variables; the overlay's column order, its pairing of filtered with baseline, a nulled row keeping its baseline, a dropped-row case that distinguishes outer from inner, the datetime time column, and the `KeyError` contract; plus, under a per-test Panel skip, that **every** row reaches the aggregator (no Python-side thinning), that the shaded object is a `DynamicMap` (what re-aggregates on zoom), that a rejected row reaches it as `NaN` while the baseline has no gap, and that the mounted Bokeh model carries an `ImageRGBA` rather than a line renderer.

No test asserts pixel output; that belongs to [Task L](../../../../.kilo/plans/1790116149143-mult-instant-lab-plan.md).
