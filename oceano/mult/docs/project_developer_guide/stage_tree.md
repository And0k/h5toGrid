# Stage tree and pipeline journal

Outline view of a single probe's pipeline run (`mult/stage_view.py`). It doubles as:
- a **compact status** — per-stage progress bar and colour-coded card header
  (`pending` gray, `running` blue, `done` green, `error` red — `tcm_gui.theme.TAG_COLORS`,
  reused, not redefined);
- an **outline** — clicking any stage header or substage row jumps the log pane
  to that section's boundary record;
- a **live pipeline viewer** — fed from `Runtime.result_queue` during a run, with
  historical states restorable from a `journal.Reader` replay.

The stage numbering, names, boundary-mark grammar and the substage rule are tcm's, not
here ([§Stage context](../../../tcm/docs/project_developer_guide/CLI.md#stage-context-stage_ctxpy)).

## Design

### Card-header click exclusion (Panel internals)

Putting a clickable button inside a `Card`'s header risks the click *also* toggling
collapse (the header background is a big click-to-toggle hit area).

Checked Panel's `card.ts` directly: the toggle handler walks the click's `composedPath()`
and skips toggling if any element in it is an `HTMLInputElement` or carries a
`bk-panel-models-widgets-*` class — i.e. **any real Panel widget in the header is already
excluded**. A `pn.widgets.Button` placed in `header=` fires its own callback and does
*not* flip `card.collapsed`.

### One parser, two feeds

Stage updates arrive from two distinct sources:
1. **Live queue records** (`QueueRecord`) emitted by `GuiTqdm` and `tcm.stage_ctx`
   onto `Runtime.result_queue` during a run.
2. **Restored probe states** (`journal.ProbeState`) loaded by `journal.Reader` when
   inspecting a previously processed run directory.

Both feeds dispatch through a single entry point (`feed`) using
`functools.singledispatch` on the record type, so a restored state exercises the exact same
node-mount and recolor methods as a live run. Which state a record carries, and how a
`[### …]` boundary becomes a substage node, is tcm's
([§Stage context](../../../tcm/docs/project_developer_guide/CLI.md#stage-context-stage_ctxpy)).

### Pre-created stages and dynamic arrival

The three stages the pipeline opens with are pre-created pending-gray on tree instantiation —
their numbers, names and callers are tcm's
([§Stage context](../../../tcm/docs/project_developer_guide/CLI.md#stage-context-stage_ctxpy)).
Any stage arriving beyond that range (e.g. stage 4+ in extended pipelines) is appended
dynamically on first sight (`stage_fresh` flag or depth ≤ 2).

Substage identity comes exclusively from `set_sublevel` boundary records (`depth > 2`) — ordinary
log messages never create substage nodes; the mark grammar itself is
[§Boundary marks](../../../tcm/docs/project_developer_guide/CLI.md#stage-context-stage_ctxpy).

## Public API

```python
from mult.stage_view import (
    StageTree,
    StageNode,
    SubstageNode,
    QueueRecord,
    StageOutline,
    build_stage_outline,
)

# Tree instance for a probe
tree = StageTree("probe-01", on_pick=lambda pcid, n, s: log_pane.scroll_to(n, s))

# Feed a live record
tree.feed(QueueRecord(pcid="probe-01", num=1, label="load", status="running", progress=0.5))

# Or feed a restored state from the journal
tree.feed(probe_state)

# Multi-probe outline component (switches active tree with probe selection)
outline = build_stage_outline(on_pick=handle_pick)
outline.set_probes(["i01", "i02"])
outline.select("i01")
```

## Integration with Workbench

`mult/app.py` mounts `StageOutline` in the left sidebar alongside the probe list:
- Selecting a probe in the scan table activates its `StageTree`.
- Clicking a stage or substage invokes `on_pick(pcid, num, sub)` which filters /
  scrolls the log pane to that section's boundary mark
  ([mark grammar](../../../tcm/docs/project_developer_guide/CLI.md#stage-context-stage_ctxpy)).
- During `session_tick`, live stage records from `Runtime.result_queue` are routed
  to `outline.feed_record(rec)`.
