# The calibration ellipsoid pane


`mult/calib_pane.py` — when to fit, what to draw, and the pane that hosts it. The kernel is
[the pipeline's own](calibration_fit.md) `calib_fit.fit`; this module never fits its own way.

## Why the fit is off-thread — measured, not assumed

| points | `calibrate_pipeline` |
|---|---|
| 2 000 | 0.13 s |
| 20 000 | 1.2 s |
| 200 000 (`POINT_BUDGET`) | **20.7 s** |

A `pn.bind` chain runs its function on Panel's event loop, so a slider drag at budget would
freeze the whole workbench — including the preview just requested. The fit is therefore
submitted to the shared worker under `FIT_TAG` and **coalesced** into one slot, reusing
[`lab.pump`](lab.md#off-thread-preview) verbatim rather than inventing a second pattern.

`FIT_TAG` is distinct from `lab.PREVIEW_TAG` on purpose: `Shell.submit`'s tag is what routes
the result, so reusing the preview tag would make the app adopt a fit as a preview.

## Coalescing, and the staleness gate

- `want_fit` records the request and tries to submit; a refused submit puts it **back**
  (`pump_fit`). Dropping it is the silent failure mode — the pane just stops updating.
- A drag's intermediate values are **replaced**, not queued, so the pane converges on where
  the slider was left rather than replaying every position it passed through.
- `compute` reads `session.generation` **before** the fit and returns it; `adopt_fit` drops a
  result whose generation has moved on. The fit reads `session.ds_raw`, so without the gate a
  probe change mid-fit would leave the previous probe's ellipsoid on screen.
- The 300 ms tick pumps the pending fit beside the preview's — one scheduler, as
  [one session tick](../reference/decisions.md#one-session-tick-and-it-repaints-only-on-change)
  requires.

A **new window** clears `last_good` and shows the placeholder: the ellipsoid belonged to the
previous window, so keeping it would be a lie. The next slider move refits.

## Geometry

The fit asserts `‖gain @ (x − bias)‖ == 1`, so solving for *x* gives

```
x = bias + gain⁻¹ q ,   q on the unit sphere
```

`sphere_surface` renders that over (θ, φ) using the fit's **own** `bias`/`gain`, which is what
keeps the surface and the scatter from disagreeing. `bias` arrives as `(3, 1)` and is raveled
rather than indexed, so both shapes work.

**The gauge caveat is load-bearing here:** the pane shows the ellipsoid and **never** an
entrywise delta against a reference — see
[fitted gain is gauge-dependent](../reference/decisions.md#fitted-gain-is-gauge-dependent).

## The cloud is thinned; the fit is not

`stride` splits a cloud into `(kept, rejected)` and thins **each class independently** to
`SCATTER_MAX` (4 000), keeping each class's first and last samples — the ends of a window are
where a drift is visible. Independent budgets matter: a step sized for the whole cloud would
cull a handful of rejected points to nothing, and those are drawn faintly precisely so
[`mad_threshold`](../../../tcm/docs/methodology/calibration_wiki.md#91-outlier-rejection) can be tuned against them.

Decimating the *fit* would make the drawn geometry disagree with the coefficients a Run writes
— the one thing this pane must never do. So the counts in the message line come from the full
fit while only the drawing is culled.

## The config is the pipeline's

`pipeline_config(**overrides)` is `dataclasses.replace(PipelineConfig(), ...)` over the schema
defaults, restricted to `SLIDER_FIELDS` (`robust`, `weighted`, `mad_threshold`,
`n_iterations`) — an unknown field raises rather than being silently dropped. `PipelineConfig` is
the type of the `extensions.calibration.fit` document, so what each field means belongs to
[§`extensions`](../../../tcm/docs/reference/config_reference.md#proc--per-entry-point-processing-parameters-optional)
(and the estimator behind it to
[§Calibration Wiki](../../../tcm/docs/methodology/calibration_wiki.md)); the pane only decides
which of them a slider owns. Every field the sliders do not own stays exactly what a Run would
use.

The despike apex comes from the [filter pane](filter_panel.md) (`despeak_cfg` over its widget
values), so the ellipsoid is fitted on the data the preview is showing.

## Failure

A fit that raises shows the error **in the pane's own message line** and keeps the last good
ellipsoid. The status bar is for the session, and a slider that raises repeatedly would
otherwise bury everything else. No window → the placeholder; a missing column surfaces as the
`KeyError` from `channel_data` (EAFP), not as a "which columns exist" branch.

## Dependencies

`plotly` 7.1.0 and `pn.pane.Plotly` are installed; **`vtk` is not**, so the VTK fallback the
plan once contemplated is not merely unused — it is unavailable. Plotly carries a unit-sphere
mesh plus two marker traces, which is the whole visual requirement, so the fallback was dropped
rather than left as an unreachable branch.

## Known upstream wart

`tcm/calibration/calibrate.py:73` casts a complex `bias` to real, so **every** fit emits
`ComplexWarning`. It is tcm's to fix; changing it would silently alter the coefficients, so it
is recorded here rather than patched or suppressed.

## Tests

`tests/test_calib_pane.py`: the surface satisfies the equation it draws (and both `bias`
shapes); thinning caps each class independently, keeps first/last, and never culls a lone
rejection; only slider fields differ from the schema defaults; the fit runs off the calling
thread; the result carries `FIT_TAG` and the session generation; the kernel receives the
config the sliders hold; a drag coalesces; a refused submit restores the request; no window
means no request; a stale result is dropped while a current one is kept; the pane builds,
shows its placeholder, and keeps the last good ellipsoid when a fit raises.

`tests/test_app.py` adds the call-site contract: the shell adopts through `adopt_fit`, routes
`FIT_TAG`, and pumps from the one tick. No test asserts pixels — that is
[Task L](../../../../.kilo/plans/1790116149143-mult-instant-lab-plan.md).


