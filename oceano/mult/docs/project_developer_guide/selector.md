# Time-window selector

`mult/selector.py` — three region channels on one shared time axis, one table. Design record:
[selector channel design](../reference/decisions.md#multi-channel-regions-on-one-time-axis).

## Channels

| Channel | Config field | Color |
|---|---|---|
| `main` | `input.time_ranges` | blue |
| `zeroing` | `input.calib.time_ranges_zeroing` | green |
| `azimuth` | `input.calib.time_ranges_azimuth` | orange |

The three fields' own semantics are
[§`input.time_ranges`](../../../tcm/docs/reference/config_reference.md#inputtime_ranges) and
[§`input.calib`](../../../tcm/docs/reference/config_reference.md#inputcalib--process-stage-calibration-correction);
what the lab adds is the three-channel overlay on one axis
([multi-channel regions on one time axis](../reference/decisions.md#multi-channel-regions-on-one-time-axis)).

`CONFIG_PATHS` is the only channel → config mapping in the workbench; `Regions.patch()` produces the
nested patch that `tcm.config_yaml.update_run_yaml` consumes.

## State and the sync funnel

- `Regions` owns the per-channel lists. `get()` returns a copy, so a caller cannot mutate state by
  accident.
- A channel's `ColumnDataSource` is its single source of truth. Browser edits arrive through
  `commit_source`; table edits go through `set`. Both write the same state, so no feedback loop can
  form.
- `commit_source` updates state **synchronously** and defers only the table refresh through the
  scheduler passed to `bind()`. A Run triggered in the same tick already sees the new window.
- `flush()` delivers the queued rows once; a second call returns `[]`.

## Representation

`BoxEditTool` speaks millisecond floats, so regions live as **epoch-ms floats** in the CDS and as
ISO strings in the config. `EPOCH` is a *naive* `pd.Timestamp` — Bokeh's datetime axis is
tz-naive, and subtracting a tz-aware epoch from a naive ISO string raises `TypeError`.

`to_ms` / `from_ms` are the only converters. `from_ms` emits the `T` separator via `isoformat()`
because that is the shape `time_ranges` uses in run YAML and in tcm's own metadata
([§`input.time_ranges`](../../../tcm/docs/reference/config_reference.md#inputtime_ranges)).

## Invalid regions

Reversed and zero-width pairs are dropped, never raised: `VStrip` accepts a reversed width, and
`start > end` filters out the whole probe. A single bad table row must not abort the update around
it, so invalid rows are discarded and the last valid state stands. `Regions.time_ranges` additionally
runs `sanitize_time_ranges`, so the lab and Run drop the same pairs — its inverted-pair rule is
tcm's ([§Inverted time_ranges](../../../tcm/docs/reference/config_tuning.md#inverted-time_ranges)).

`patch()` omits empty channels on purpose — `input.calib.time_ranges_*` default to `[]`, and
writing an empty list would look like a consumed one-shot calib block.

## The draw tool

`build_selector` creates three `VStrip` layers, one per channel, and points
`BoxEditTool(renderers=[active], dimensions="width")` at the active one. Switching *Draw channel*
re-points `renderers` instead of letting one drag race three layers — the recorded fallback for
multi-renderer gesture contention.

## The channel picker is part of the pane

uild_selector returns (figure, table, tool, cds_by_channel, channel_picker). The picker used
to be built and **dropped**: the draw tool was bound to the *active* channel's renderer and
nothing in the pane could change that channel, so the single-channel draw tool had no way to be
pointed at another layer. Both captions ("Draw channel", "Time windows") are keys; the Bokeh
title is a model, so it is watched like a widget.

## Composition in the workbench

Built **once per probe** and cached in `app.build_workbench`; selecting a probe swaps the cached
pane back in. Rebuilding it per preview would re-register three CDS watchers on the same
`Regions`, so one drag would fire N callbacks and N previews — a failure that would read as
"the lab feels laggy" and get blamed on the plot.

`on_change` is the route from a drawn region to a fresh preview: it fires after every commit,
and the app calls `_preview_now()`, which reads `session.regions.time_ranges("main")` as the
window. A rescan clears the cache.

**The axis is the window, not the drawn regions.** `build_selector(t0, t1, …)` sets
`fig.x_range` from those bounds, and `set_extent(fig, t0, t1)` retargets a built figure when a
new window lands. Both arguments were **accepted and ignored** until the pane was actually
composed — with no explicit range the figure opened over its glyphs, which on a first, undrawn
session is nothing, i.e. 1970. An open bound is left alone rather than clamped, so Bokeh falls
back to the data instead of being told the window ends at the epoch.

## Tests

`tests/test_selector.py`: millisecond round-trip, `None`/`NaN` open bounds, reversed and zero-width
rejection, copy-on-read, per-row invalid dropping, CDS row filtering, debounced table refresh,
`patch()` channel coverage, and (with `panel` installed) layer count, table shape,
the tool-to-channel binding, the axis actually spanning the window, `set_extent` retargeting a
built figure, and the `on_change` hook firing on a commit (and the builder staying usable
without one).
