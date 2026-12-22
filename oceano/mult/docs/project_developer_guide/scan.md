# Scan probe and lazy fill

Tk source: `tcm_gui/worker.py:_setup/_scan` (argv hygiene, bridge install, shallow
probe → `scan_list` vs full fill), `tcm_gui/app/pages.py:_on_scan_list/
_lazy_fill_for_stem` (stub rows, per-row fill on select), `tcm/anchors.py:
collect_anchors` (filtered `meta_finder`, never unfiltered rglob).

## Probe before compose

A parent-dir scan learns it is multi-anchor for free: `discover_anchors` returns
N>1 → `ScanList(path, anchors)` (anchor picker, no configs) instead of paying full
`CFG_FROM_ARGS` composition to learn the same. See
[probe before compose](../reference/decisions.md#probe-before-compose).

## Argv hygiene

The data path travels as an `input.path` override, never via `sys.argv` — Hydra's
ANTLR parser chokes on `@`/`:`/`,` in Windows paths. `setup_job` (called on
submit, main thread) clears `GlobalHydra`, **empties argv entirely**, installs
`Runtime`/`GuiTqdm` on `progress_bridge`, and resets the queue-handler dedup so one
job's tail never suppresses the next.

All of argv goes, not just the positional path — the flag story and the regression test are in
[Hydra must not see the workbench's argv](../reference/decisions.md#hydra-must-not-see-the-workbenchs-argv).

## Two return shapes for one call

Two shapes reach the caller and `shell.collected` normalizes both, so a wrong directory renders
an empty table rather than raising `ValueError` on the unpack. Every other scan test stubs
`call_in_raw_dir`; the one that does not is
`test_a_real_scan_survives_the_launch_argv`, and it is what caught both this and
the argv bug. See
[a scan that finds nothing answers, it does not crash](../reference/decisions.md#a-scan-that-finds-nothing-answers-it-does-not-crash).

## Lazy fill

Composed rows are stubs (`time_ranges` empty, mirroring Tk `LIGHTWEIGHT_KEYS`);
`fill_row` recomposes one row's full config on first table-select.

## Parent directories and the single-anchor case

`is_parent_dir(path, anchors)` is the Tk rule, and what it keys on matters more than how it is
written — see
[a cruise directory is a parent, even with one anchor](../reference/decisions.md#a-cruise-directory-is-a-parent-even-with-one-anchor).
The workbench side of it: `scan` returns a `ScanList` for a parent, and a single-anchor parent
is auto-picked and rescanned, so the branch that reaches `Shell.collected` is the multi-anchor
one. A file path is never a parent.