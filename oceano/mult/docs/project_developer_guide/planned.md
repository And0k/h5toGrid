# Planned architecture (not yet built)

The designed-but-unimplemented parts, so the intended shape is reviewable without reading
history. What exists is described per module in the pages linked from [`_index.md`](_index.md).

Cross-cutting references: [requirements and their tools](../reference/tooling.md),
[the visualization inventory](../reference/visualization.md), [the live browser checks](#live-browser-verification),
[build order and status](_index.md#build-order-and-status),
[fixed decisions](../reference/decisions.md).

Ordered build plan for the same work:
[`../../../../.kilo/plans/1790116149143-mult-instant-lab-plan.md`](../../../../.kilo/plans/1790116149143-mult-instant-lab-plan.md)
(tasks I–L).

## The one rule for every remaining pane

A new output is **additive**: it reuses the loaded preview window and the shell's panes, and
it never forks the data path or writes files
([§The preview never writes](../reference/decisions.md#the-preview-never-writes),
[§The point budget refuses oversized windows](../reference/decisions.md#display-resolution-belongs-to-datashader-not-to-a-point-budget)) —
a new pane that re-reads data or writes output breaks both.

## The instant lab: session, panes, tab bar, ellipsoid

The workbench composes the shell panes in one column (`app.build_workbench`); the remaining
structure is a per-instrument tab bar plus the 3D pane. A new pane announces itself through
`Instrument.views(ds)`, which returns `{}` for both shipped instruments today.

The order is forced, and it is **not** the order the plan originally claimed. The first draft
read "I0 — tab bar over the existing panes", but there are no existing panes: the four lab
kernels are built and tested, and none is composed. Nothing held the loaded window they all
read, so the session comes first and the bar comes last.

- [x] I0a [`lab.py`](lab.md) — the session: the loaded window, the staleness generation, the
  coalesced request slot. Built.
- [x] I0b Off-thread preview through the existing shell worker, `preview_ok` drained by the
  same 300 ms tick. **Built** — [`lab.pump`/`want_preview`](lab.md#off-thread-preview) and the
  app wiring. `PreviewResult` gained `ds_raw` so the window survives the pass.
- [x] I0c The preview plot — a Bokeh time series of the `after`/`before` pair
  [`recompute`](preview.md#the-loop) already returns. **Built** —
  [`preview_plot.py`](preview_plot.md), the first tab in the workbench.
- [x] I0d Selector pane — **built** — [`selector.md`](selector.md#composition-in-the-workbench).
  Composition only, plus `on_change` (a drawn region takes the one edit path) and `set_extent`
  (the `t0`/`t1` args were accepted and ignored, leaving the axis at 1970).
- [x] I0e Filter pane — **built** — [`filter_panel.md`](filter_panel.md#the-pane).  One widget
  per editable leaf, writing `cfg["processing"]` and taking the same edit path as a typed field;
  lists render as indexed leaves, matching the config sheet.
- [x] I0f Per-instrument tab bar — **built** — [`tab_bar.md`](tab_bar.md).  Extends the
  existing `pn.Tabs`; the set is pure, an instrument adds panes and cannot replace one, and no
  instrument name appears in `app.py`.
- [x] I1 Calibration ellipsoid pane — **built** — [`calib_pane.md`](calib_pane.md).  Off-thread,
  coalesced newest-wins and generation-gated
  ([§The calibration fit is off-thread because it is measured slow](../reference/decisions.md#the-calibration-fit-is-off-thread-because-it-is-measured-slow),
  [§The drawn cloud is thinned; the fit never is](../reference/decisions.md#the-drawn-cloud-is-thinned-the-fit-never-is)),
  drawing in the fit's own convention `gain @ (raw - bias) ≈ unit` up to a gauge factor
  ([§Fitted gain is gauge-dependent](../reference/decisions.md#fitted-gain-is-gauge-dependent)).
  [`calib_fit.py`](calibration_fit.md) — scatter of the window's `(3, N)` triple plus the
  fitted ellipsoid mesh, re-rendered on `PipelineConfig` slider changes via `pn.bind`/`.rx()`.
- The 3D pane's fidelity fallback is not assumed but decided on evidence — see the tool row in
  [requirements and their tools](../reference/tooling.md) and
  [§New output](../reference/visualization.md#new-output).

## Chrome parity: what the Tk GUI has

`planned.md` tracks what the workbench must never fork, not what it may redo. The three
presentation subsystems `tcm_gui` has are built, each over state the lab already has and none
forking the data path or the single write
([scan and run share](../reference/decisions.md#scan-and-run-are-one-call)):

| Piece | Built | Tk source it ports |
|---|---|---|
| Stage tree + journal | [stage tree](stage_tree.md) | `tcm_gui/stage_tree.py`, `tcm/journal.py` |
| Log + status | [log and status](log_and_status.md) | `tcm_gui/sheet/log.py` (`LogText`) |
| Field help | [field help](help.md) | `tcm_gui/_help.py` |

What stays open is the one piece with no Panel equivalent: the **F1 shortcut layer** and a
browsable reference, whose Tk side is `tcm_gui/browser/` and its contract is
[§doc browser](../../../tcm/docs/project_developer_guide/GUI/architecture.md#tcm_guibrowser--documentation-browser).
The i18n sweep that row once owned is done — every caption in the workbench follows the flag
([a caption is a watched attribute](config_tree.md#every-caption-is-a-watched-attribute)).

## CTD load

`scan` works; `load` is `NotYetImplemented` because the shared helpers return a frame plus
metadata that are not yet the time-indexed Dataset `Instrument.load` promises. Which
`ctd2odv` entry point covers which need, and the lazy-import rule that keeps the TCM lab usable
without it, are [module map §CTD: reused, not reimplemented](../reference/module_map.md#ctd-reused-not-reimplemented)'s;
[the LPO checkout is opt-in](../reference/decisions.md#the-lpo-checkout-is-opt-in) is what makes
that lazy path legitimate.

## Spectrograms, wave parameters, maps, ODV

Designed, not built — the approach, the tool per output and the ODV scope are
[visualization §New output](../reference/visualization.md#new-output).

## Live browser verification

Not a build task — a human with a browser and a real data directory:

- drag/resize/delete per channel → table syncs (confirms
  [the single-channel draw tool](../reference/decisions.md#the-draw-tool-is-single-channel)
  under real pointer events);
- filter slider → overlay updates <1 s on a 50k-point window; the despike apex removes a real
  spike;
- zeroing-window edit → `Rz` updates; the ellipsoid pane renders and reacts;
- Run reproduces the previewed parameters; pause/resume halts the pipeline at its checkpoints;
- fullscreen uses a **corner button**, not double-click (`BoxEditTool` owns tap gestures);
- the `RangeTool` overview strip and CSV `export_regions`/`import_regions` (see
  [the selector page](selector.md)) are the last selector gaps.

## Known constraint, inherited

`call_in_raw_dir` changes the process working directory to the data directory. In a
single-user app that is harmless (the Tk GUI does the same), but in a server it is
process-global. It is inherited from the pipeline rather than introduced here, and working
around it would fork the single entry point that
[scan and run share](../reference/decisions.md#scan-and-run-are-one-call) — so it is recorded,
not patched.
