# GUI Internals

Optional Tkinter frontend wrapping `tcm.cli.call_in_raw_dir` in a background
thread.  No custom CLI parsing — Hydra handles all config keys natively via
`sys.argv` (see [CLI entry point](../../../readme.md)).

The internals mirror the two `src/tcm_gui/` behaviour packages plus cross-cutting
pages:

## Per-package module maps

- [GUI `app/` package](app.md) — `App` mixin composition: `status` chrome/tooltip helpers, `pages` tab lifecycle + scan/run handlers + lazy per-row fill, `metadata` device-metadata I/O + allowed-dir, `run` Run/Pause path + pre-Run writes, `engine` 300 ms poll dispatcher + log widget
- [GUI `sheet/` package](sheet.md) — `ConfigSheet` composition root + mixins (`resize`/`rows`/`apply`/`edit`/`tint`/`hover`/`style`/`metadata_node`), revision-guarded dirty tracking + ghost untrack on external writes, edit-commit post-refresh, cross-tab metadata sync

## Cross-cutting

- [GUI Architecture](architecture.md) — remaining module map (top-level widgets, bridges, runtime), data flow (Scan / Run / Pause), dark/light theme, i18n, type-aware cell rendering, full mode, progress plumbing, CLI integration
- [GUI Widgets](widgets.md) — browse button, PathField, floated PathField, SheetHoverBinder, rich clipboard, TabRail
- [GUI Help System](help_system.md) — chrome auto-registration, doc-driven config-cell hover, `config_reference.md` parser internals, error / dwell tooltips, F1 doc browser
- [GUI Key Decisions with Rationale](decisions.md)
- [Testing the tcm Suites](../testing.md) — suite map, GUI test patterns, workflow→test map

## Development log

Task-planning records of GUI changes live next to this page:

- [done/](done/) — completed task records (incl. this page split: `improve.md`)
- [todo/](todo/) — open planning (`plan_journal.md`)
