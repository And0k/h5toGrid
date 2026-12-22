# `mult` — Instrument Workbench developer documentation

Developer documentation only: internals, contracts and build/verification workflow.
Start with the [project developer guide](project_developer_guide/_index.md) for the overview
(core flow, topology, layout, data flow, build status), and the
[fixed decisions](reference/decisions.md) for what must not be re-litigated.
Running the workbench and browser rendered GUI: [`../readme.md`](../readme.md).
Ordered plan for the remaining work:
[`../../../.kilo/plans/1790116149143-mult-instant-lab-plan.md`](../../../.kilo/plans/1790116149143-mult-instant-lab-plan.md).

## [Project developer guide](project_developer_guide/_index.md)

How the workbench is put together and how to verify a change.

- [Preview compute core](project_developer_guide/preview.md) — the full-resolution window loop over the `tcm` kernels
- [Time-window selector](project_developer_guide/selector.md) — three channels, one axis, one table
- [Filter panel](project_developer_guide/filter_panel.md) — threshold/despike tuning and promotion to run YAML
- [Instant calibration — triggers](project_developer_guide/calibration_triggers.md) — `g0xyz`, coordinates, azimuth add, and the apply cell
- [Instant calibration — fit](project_developer_guide/calibration_fit.md) — ellipsoid fit and promotion
- [Scan → run shell](project_developer_guide/shell.md) — discovery, background job, the session tick, pause, log tail
- [Scan probe and lazy fill](project_developer_guide/scan.md) — anchor discovery, argv hygiene, per-row fill
- [Tab rail (rows)](project_developer_guide/tabs.md) — select/mute/remove, the row label, per-probe fills
- [Path bar](project_developer_guide/path_bar.md) — directory field, browse dialog, recents, the bordered groups
- [Device metadata](project_developer_guide/metadata.md) — the paired setup fields, dirty tracking, grouped device-file write
- [Run lifecycle](project_developer_guide/run_lifecycle.md) — gate → pre-write → submit → reload
- [Config sheet and i18n](project_developer_guide/config_tree.md) — flat field rows, defaults, checks, help, undo/redo, the bare language flag
- [Registry, CTD and composition](project_developer_guide/registry.md) — instrument plugin point, CTD over LPO, `/app` + `/explore`
- [Testing](project_developer_guide/testing.md) — environments, suite map, the field tables, data policy
- [Planned architecture](project_developer_guide/planned.md) — what is designed but not yet built
- [Local decisions](project_developer_guide/decisions.md) — rationale too small for a decision-record entry

## [Reference](reference/_index.md)

Stable internal contracts.

- [Module map](reference/module_map.md) — every `mult` module and the `tcm` entry point it calls
- [Adding a control](reference/adding_a_control.md) — the recipe for a new captioned control, in both languages
