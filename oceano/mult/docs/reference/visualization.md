# Visualization inventory

## Existing Veusz-based output — keep as-is

| Output | Keep? |
|---|---|
| Vector progress diagrams | **Yes** — invoked unchanged, fed parameters from the interactive session |
| Stacked vector time series | **Yes** — same |
| Stacked time series | **Yes** — same |
| Very wide zoomed-browsing images | **Yes** — same |

Do not rewrite the polished output: the `.vsz` templates and the Matplotlib/`LineCollection`
path already hit publication quality. The new tool picks and reviews (regions, calibration
coefficients, config); the old scripts still render. Port a template to Bokeh's own SVG export
only if one rendering stack is actively wanted later — not a prerequisite for anything else.

## New output

| Output | Approach | State |
|---|---|---|
| 3D calibration ellipsoid | `panel.pane.Plotly` scatter + unit-sphere mesh | ✓ built — [the pane](../project_developer_guide/calib_pane.md) |
| Spectrograms | spectral pipeline → Bokeh `image` glyph | TODO — no new dependency |
| Wave parameters | the same spectral pipeline → derived table/series | TODO |
| Maps (stations, cruise tracks) | HoloViz-native, the one dependency that may not resolve | TODO |
| T-S diagrams, section plots (ODV-style) | the selector's detail+overview+table pattern, parameterized by variable pair | TODO — cheap once the shell exists |

The library behind each approach, and how far it is verified, is the
[requirements index](tooling.md); the build order is
[planned architecture](../project_developer_guide/planned.md).

Instant calibration is **built** end to end, and the 3D pane is part of it rather than a
by-product: the triggers and the ellipsoid fit recompute and promote live, and the pane binds to
the tested `CalibrationResult` through `pn.bind`/`.rx()` — see
[the triggers](../project_developer_guide/calibration_triggers.md),
[the fit](../project_developer_guide/calibration_fit.md) and
[the pane](../project_developer_guide/calib_pane.md).

**ODV scope, stated plainly:** T-S and section plots are cheap additions to an existing
pattern, but "reimplement ODV" as a phrase covers a ~25-year mature application. Nothing here
blocks adding more of it later; it is not a v1 target.

Design detail for the unbuilt panes: [planned architecture](../project_developer_guide/planned.md#spectrograms-wave-parameters-maps-odv).
