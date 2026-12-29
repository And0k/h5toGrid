# Filter panel

`mult/filter_panel.py` — instant threshold and despike tuning, with promotion into the run YAML.

## Two groups, one recompute

- **Process thresholds** — `g_minus_1`, `h_minus_1` from
  [`tcm.config.NanOutConfig`](../../../tcm/src/tcm/config/processing.py) (`processing.nan_out`).
  `thresholds_from_values` maps widget values to the `{"max": {...}}` body handed to
  `tcm._xr.physical.process`, so the preview and Run see the same `processing.nan_out`. A cleared
  widget drops the key, which is the schema's "threshold off" state. What the two keys *measure*,
  and the rows-kept/NaN contract that makes a strict threshold survivable, are tcm's:
  [§`processing` — process-stage thresholds](../../../tcm/docs/reference/config_reference.md#filter--process-stage-quality-thresholds).
- **Despike apex** — `blocks`, `offsets`, `std_smooth_sigma` from
  [`tcm.config.ApexConfig`](../../../tcm/src/tcm/config/extensions.py)
  (`extensions.calibration.despike.apex`); the defaults and the per-channel/axis override tree are
  in
  [§Calibration filter extensions](../../../tcm/docs/reference/config_reference.md#calibration-filter-extensions-filtercalib).
  `despike_cfg` maps widget values to `tcm.calibration.filtering.despike_channels` kwargs, leaving
  omitted values to the schema defaults rather than pinning them in the lab.

`despike_window` runs the kernel per sensor group (`Ax..Az`, `Mx..Mz`) and intersects the masks, so
a sample dropped from one group disappears from all axes and the time coordinate stays aligned.

## The despike apex needs both stages

`despike_channels` forward- and backward-filters with the offsets in order. A lone large spike
inflates its own rolling $\sigma$, so a single pass with a generous offset does *not* flag it —
the window containing the spike has a large spread by construction. The schema's two-stage apex
(defaults above) is what removes it, and the lab exposes that apex rather than second-guessing
the kernel: `test_filter_panel.py` pins the defaults, so a tcm-side change surfaces here.

## Promotion

`patch()` wraps the lab state as `{"processing": {"nan_out": {...}}}` for
`tcm.config_yaml.update_run_yaml` — the pipeline's single YAML write path, whose backup,
deep-merge and `# @package _global_` contract is
[§`update_run_yaml`](../../../tcm/docs/reference/config_yaml.md#update-run-yaml). The lab never
opens a run YAML itself. An empty state produces an empty patch, which that writer accepts as a
normalizing no-op.

**The despike apex is never promoted.** It belongs to the linked calibration document
(`extensions.calibration.despike.apex`), which the run YAML does not carry, so `patch()` and
`fragment()` drop it even when a caller passes it: no mult caller persists the calibration
sidecar, and a mapping the pipeline never reads would otherwise sit silently in the run YAML.

## Tests

`tests/test_filter_panel.py`: threshold mapping including cleared and unknown keys, despike kwarg
mapping with scalars and lists, spike removal on a synthetic window, identity without kwargs,
time-axis alignment, patch shape, the apex being absent from the run patch, and one end-to-end
write through `update_run_yaml`.


## The pane

`build_filter_pane(nan_out, on_change=...)` gives one widget per editable leaf and reports the
**whole** `processing.nan_out` body on every change.  The body, not the single field, because the
app writes one config fragment and one dirty dot whatever was touched.

`widget_values` seeds the pane from a config's `processing.nan_out` (plus the local `apex`
mapping); `fragment` is the way back for thresholds. They are inverses for the run-YAML half, and
a test asserts the round trip preserves the config shape exactly.

| | |
|---|---|
| thresholds | `processing.nan_out.max.{g_minus_1, h_minus_1}` - always present as `""` when unset, so the pane has a fixed shape and a field cannot appear and vanish with the config. A real `0` would null every sample, so "empty" is not "zero". |
| despike lists | rendered as **indexed leaves** (`blocks[0]`, `blocks[1]`), because that is what the config sheet already produces for a list. A comma-separated text field would be a second spelling of the same value. |
| despike scalar | `extensions.calibration.despike.apex.std_smooth_sigma` |
| `blocks` vs the rest | `IntInput`; every other leaf is `FloatInput` |

`fragment` reuses `thresholds_from_values` rather than adding a second spelling of the same
conversion; the despike keys are dropped because they are not run-YAML state.

## Composition in the workbench

`on_change` writes the fragment into the candidate's `cfg["processing"]["nan_out"]` and then
calls `_sheet_edited` - the **same** path a typed config field takes, which marks the row dirty
and re-runs the preview.  There is deliberately no promote button in the pane: the Run pre-write
already deep-merges the candidate's whole config through `update_run_yaml`, so a pane-level
write would be a second path over the same keys, and the sheet would keep showing a value the
user had already changed somewhere else.

### What this pane does not cover

`CalibrationConfig` also models per-channel, per-axis overrides
(`extensions.calibration.despike.{A,M}.{x,y,z}.{blocks,offsets,std_smooth_sigma}` — see
[§Calibration filter extensions](../../../tcm/docs/reference/config_reference.md#calibration-filter-extensions-filtercalib)).
The pane edits the **flat shared** triple, because that is what `despike_window` and
`calib_fit.fit(despike=…)` accept - one parameter set for all groups. The per-axis tree remains
editable in the config sheet, where it already appears as ordinary dotted leaves. A single-apex
pane is a real limitation, not a simplification to hide; the per-axis tree has no widget of its
own and lives only in the config sheet.
