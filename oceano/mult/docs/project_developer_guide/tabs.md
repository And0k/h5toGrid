# Tab rail (rows)

Tk source: `_tab_rail.py` (state + fills), `app/pages.py` (select / context menu /
remove / mute), `app/engine.py:_poll_dirty_tabs`, `app/run.py` (muted excluded from
stems). In the workbench the rail cells are **Tabulator rows** — the same state
model, one Panel widget instead of a canvas.

## State per row — `mult/tabs.py`

`TabState(stem, selected, muted, dirty_cfg, dirty_meta, state, frac)` with pure
transitions: `select` (one current row; unknown stem keeps the old page),
`remove` (a removed selection advances to the next survivor), `set_muted` /
`toggle_muted` (flag only), `muted_stems` (the exclusion set, once),
`run_stems` (ordered minus muted), `apply_progress` (merge
`ProgressBank.snapshot_all` by stem) and `progress_moved` (would a repaint change
anything). `TabState.label` renders the rail cell text: `●` config-dirty, `◐`
metadata-dirty, a six-cell `▰▱` fill, ` ⏸` muted — see
[the rail cell contract](../reference/decisions.md#the-rail-cell-contract-in-text).

The fill appears only once a row leaves `pending`: the bank has not run for that row
yet, and a 0 % bar on every freshly scanned probe is noise — the same rule the rail draws as a
hidden bar ([rail](rail.md#why-fill-is-none-and-not-zero)).

## Run = explicit choice − muted

`views.run_choice(frame, states)`: the checkbox column decides *what* runs
(no all-by-default Run), `muted_stems` decides *what never* runs. Neither alone:
a muted row stays checked but is excluded; an unchecked row never runs.

## Mute vs remove

Mute / Unmute flips the flag — the row stays, is excluded from Run; **Remove** drops row +
state + fill cache. **Neither deletes the run YAML**: tcm states that rule for its own rail
([§1. Scan](../../../tcm/docs/user_guide/gui.md#1-scan--discover-configs)) and the next scan
re-discovers the file, which is why the rail's ✕ is not a delete button. Both keep `select`
choices of other rows (`views.relabel` rewrites only the `tab` column).

## Session tick

`views.session_tick` is the single 300 ms loop, like Tk's `_poll_progress`:
`dispatch_results` (queue → `on_result`) → `refresh_progress` (the two bar snapshots)
→ `on_progress` (the host repaints row fills). `views.poll_session` registers it on
Panel's loop and stops the previous callback, so a rebuild never stacks loops.

Per-probe fills come from `Runtime.progress_bank`, which the pipeline already drives — the
per-config `set_cfg`/`finish`/`GuiTqdm` feeding, the stage weights and the pending → running →
done/error states are tcm's
([§Per-config fills — `ProgressBank` → `TabRail`](../../../tcm/docs/project_developer_guide/GUI/progress.md#per-config-fills--progressbank--tabrail)).
The workbench only owns the lifecycle — `run_start(stems)` before submitting, `clear()` on a
new scan (a stale done-bank would paint every row 100 % before the next Run) — and the read.
`_on_progress` repaints only when `tabs.progress_moved` says something changed, so an idle
session never rebuilds the table three times a second.