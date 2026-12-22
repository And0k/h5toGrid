# Instant calibration — fit and promote

`mult/calib_fit.py` — the ellipsoid fit over the preview window and the promote-to-YAML path.
Design record: [build order](_index.md#build-order-and-status) and
[fixed decisions](../reference/decisions.md).

## The fit is the pipeline's loop

`fit(ds, channel, cfg, despike=...)` calls, in order:

1. `channel_data` — the raw `(3, N)` triple, columns named by
   `tcm.h5inclinometer_coef.channel_cols` (the same primitive `tcm.calibration.run._extract_channel`
   uses; a local `("Ax","Ay","Az")` literal would be a second spelling to drift).
2. `tcm.calibration.filtering.despike_channels` — only when `despike` kwargs are given, the
   same pre-fit filter the pipeline applies.
3. `tcm.calibration.pipeline.calibrate_pipeline` with the caller's `PipelineConfig`.

`PipelineConfig` **is** the Hydra schema type (`ConfigProcCalib = PipelineConfig`, the
[`proc.calib` group](../../../tcm/docs/reference/config_reference.md#proc--per-entry-point-processing-parameters-optional)),
so the `robust` / `weighted` / `mad_threshold` / `n_iterations` sliders bind straight to it with no
translation layer. The returned `CalibrationResult` carries `gain`, `bias`, `inlier_mask`,
`n_inliers`/`n_outliers` and residual percentiles — everything the deferred 3D pane needs, and
what the tests assert on.

## `gain` is gauge-dependent

The constraint is `gain @ (raw - bias) ≈ unit`; only symmetry plus unit-norm projection are
assertable, so the tests pin those
([fitted gain is gauge-dependent](../reference/decisions.md#fitted-gain-is-gauge-dependent)).
`test_fit_is_gauge_invariant_up_to_an_orthogonal_map` holds. Note that `A Aᵀ = M Mᵀ` does
**not** hold in general — verified against synthetic data before the claim was written down.

Synthetic fit data therefore uses `raw = bias + inv(G) @ unit` (the inverse, not `G @ unit`),
matching `calibrate_channel`'s documented convention.

## Naming and promotion

`coefs_from_fit(result, channel)` maps the fit to the names the run YAML stores — `Ag`/`Cg`
for the accelerometer group, `Ah`/`Ch` for the inclinometer (`COEF_SUFFIX`), the naming
[`tcm.incl_calc.coefs.get_coefs_from_cfg` reads back](../../../tcm/docs/reference/config_reference.md#inputcoefs--calibration-coefficients).

`promote(yaml_path, coefs_changed, date=...)` delegates to
`tcm.config_yaml.update_coefs_in_run_yaml` — one write that merges under `input.coefs`, stamps
`input.coefs.dates` and the optional overall `date`, and consumes the one-shot `input.calib` block.
The writer's contract is [§`update_coefs_in_run_yaml`](../../../tcm/docs/reference/config_yaml.md#update-coefs-in-run-yaml):
a failed promotion is deliberately a no-op that leaves the triggers for retry. `mult` adds no rule
of its own to it.

## Not built yet

The `panel.pane.Plotly` scatter+mesh pane is deferred on purpose — it binds to a
`CalibrationResult` that is now tested, and nothing about the kernel depends on it. Its
design is in [planned architecture](planned.md#the-instant-lab-session-panes-tab-bar-ellipsoid);
`panel.pane.VTK` remains the fallback if
Plotly fidelity is judged insufficient.

## Tests

`tests/test_calib_fit.py`: triple extraction and its `KeyError` on a missing column,
recovery of a known SPD gain, full inliers with small residuals, pipeline knobs reaching the
kernel, despike on a spiked window, per-channel coefficient names, and both promotion
outcomes (coefs written + calib consumed; empty promotion leaves the file byte-identical).
