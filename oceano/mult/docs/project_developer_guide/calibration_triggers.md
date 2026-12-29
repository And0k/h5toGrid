# Instant calibration — triggers

`mult/calib_state.py` — the dataset-free half of the calibration pane: `g0xyz → Rz` and
`coordinates`/`azimuth_add → azimuth_shift_deg`, recomputed live on every edit.

Ported from `tcm_gui.sheet.instant_calib` (the Tk trigger boxes); what was kept and what was
dropped is the decision
([the Tk cell-state machine is not ported](decisions.md#calib_statepy)).

## Reused entry points

Every trigger computes through tcm's own `prepare_coefs`; what each field produces and the order
the layers compose in is
[§`coefficients.corrections` → `coefficients`](../../../tcm/docs/user_guide/processing.md#coefficientspreparecorrections--coefficientsprepare).
This module calls the same two entry points the Tk sheet and Run call:

| Step | Call |
|---|---|
| `g0xyz → Rz` | `tcm._xr.coefs.get_coef_zeroing_matrix` |
| `coords/add → shift` | `tcm.incl_calc.coefs.get_coef_azimuth_shift` |
| window triggers | `tcm._xr.coefs.prepare_coefs`, via `mult.preview.recompute` (which already forwards `corrections`) |

## `Triggers`

A frozen dataclass of the five `coefficients.corrections` fields
(`CorrectionsConfig`), with NaN meaning "not set". Readiness is three properties:

- `g0xyz_ready` — three finite numbers.
- `coords_ready` — a finite `[lat, lon]` pair.
- `add_ready` — finite **and non-zero**. Zero is the schema default, so treating it as a
  pending trigger would show a clickable control that does nothing.

Two functions consume them: `rz` (returns `None` when no trigger is set — not an error;
the caller decides whether that is a disabled control or a failed apply) and
`azimuth_shift`.

## The tri-state and the apply cell

The Tk sheet gives each trigger row a checkbox. Here the checkbox **is a cell**: the
config sheet already lists `coefficients.corrections.*` as dotted rows, so the
three trigger rows get three extra columns — `trigger` (the kind, read-only), `note`
(the tri-state, read-only) and `apply` (the checkbox). No separate control, no new pane.

| `note` | Meaning | Apply |
|---|---|---|
| `empty` | nothing set (NaN, or the zero offset default) | nothing to do |
| `incomplete` | partly typed | **blocks Run** until filled or cleared |
| `ready` | complete | ticking it applies that one trigger |

- `state(triggers, kind)` / `states(triggers)` compute the tri-state over floats.
  A scalar has no half-typed state: NaN and the `0` default are both `empty` — zero
  is the schema default, not an unfinished trigger.
- `read_triggers(cfg)` reads the session's `coefficients.corrections.*`, so the
  sheet is the only input surface and `states()` is what `run_lifecycle.pre_run` gates on.
- `apply(kind, triggers, coefs)` is the one call the checkbox makes: `rz()` for
  `g0xyz`, `azimuth_shift()` for the other two, returning new coefficients or `None`
  when the trigger is not ready.
- **An apply writes nothing** — it edits the coefficients, leaves the trigger cells as
  typed, and marks the row dirty, leaving persistence to the Run pre-write
  ([§An instant apply writes nothing](../reference/decisions.md#an-instant-apply-writes-nothing)).
  A failed apply logs, shows a status line and leaves the config untouched.
- The checkbox is honoured only where `note == ready`. Tabulator's editor is per
  *column*, so the cell cannot be disabled per state; the host enforces it instead
  (`_ticked`), which is also what makes a stray click a no-op rather than a bad apply.
- A trigger absent from the config has no row at all (the sheet shows leaves only) —
  and an absent trigger is `empty` anyway.

## The two things that bite

`data_date=None` must not be forwarded to the kernel, and the shift is rebuilt from the stored
base on every tick instead of accumulated — both recorded under
[`calib_state.py`](decisions.md#calib_statepy).

## Patches

`calib_patch` → the nested `coefficients.corrections` one-shot patch
(`zeroing`/`azimuth`); `to_prepare_coefs` → the same values as `prepare_coefs` keyword
arguments. Both **omit** unset triggers rather than writing empty values: an explicit
`[]`/`0` would clear a block a later Run still needs, and the block is consumed on
persistence
([§`coefficients.corrections`](../../../tcm/docs/reference/config_reference.md#inputcalib))
— the same reasoning as `mult.selector.Regions.patch`.

## Tests

`tests/test_calib_state.py`: readiness per trigger including the zero-add case, `Rz`
orthonormality and equality with the pipeline's own call, the shift composing declination
and manual offset, the no-accumulate contract, both patch shapes, the tri-state for each
kind (all-empty, partial, complete, zero), `states()` feeding `run_lifecycle.blocking`,
`read_triggers` round-tripping a config, and `apply` producing coefficients, refusing an
unready trigger, rejecting an unknown kind and not mutating the source.
`tests/test_config_sheet.py` adds the apply column: the trigger rows and their notes, a
tick on a ready row calling back, a tick on an incomplete one doing nothing, and a sheet
built without `on_apply` keeping its old columns.
