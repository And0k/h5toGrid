# marimo as the host — Panel as a cell output

Status: **built and in use.** `python -m mult` runs `notebooks/workbench.py`; there is no second
host. This page records the measurements the decision rests on and the two host-specific rules
that came out of them, so neither is re-derived.

The layout the host has to satisfy (vertical rail, `rail │ page`, reachable Run) is Task N of
the instant-lab plan (`.kilo/plans/1790116149143-mult-instant-lab-plan.md`); this document is
about **where the panes live**, not how they are arranged.

## The short version

marimo has an **official two-way Panel bridge**, and Panel/Bokeh objects returned from a marimo
cell are ordinary cell outputs — visible in `marimo edit` *and* in the read-only view
`marimo run` serves. So the host is the notebook itself, and the second web runtime
(`FastAPI`, `add_application`, `bokeh-fastapi`, `SessionExpiryMiddleware`, the `/explore` mount,
the `/` redirect) is not needed for the UI.

The panes are **not** rewritten. `build_workbench()` keeps its closure network; a cell calls it
once and returns the column. What changed is only the process that serves it.

## What was verified, in the versions actually installed

Not read from a changelog — read from the installed packages and executed here.

| Fact | Value | Where |
|---|---|---|
| Panel | 1.9.4 | `panel.__version__` |
| marimo | 0.25.0 | `marimo.__version__` |
| comm layer | `pyviz_comms` 3.0.6 | installed; Panel is not a hard marimo dependency, this is the transitive one |
| formatter | `PanelFormatter` registers `panel.viewable.Viewable`, `Viewer`, `param.reactive.rx` | `marimo/_output/formatters/panel_formatters.py` |
| transport | `MarimoPanelComm(Comm)` → `UIElementMessageNotification` broadcast; inbound `send_to_widget` → `obj._on_msg` | `marimo/_plugins/ui/_impl/from_panel.py` |
| not an iframe | `render_component` builds a real `bokeh.document.Document`, `obj._render_model(doc, comm)`, `standalone_docs_json_and_render_items` | same file |


```
inbound drag reached cds.on_change: [{'x0': [1.0, 2.0], 'x1': [3.0, 4.0]}]
cds after server push: {'x0': [9.0], 'x1': [8.0]}
```

`selector.py`'s `Regions` CDS + `BoxEditTool` + `on_change` pattern therefore survives the move
unchanged.

The cell boundary does need a Panel object, but **not for the reason first assumed.** A bare
`bokeh.plotting.figure` *does* get a formatter — marimo's **static repr**, a snapshot with no
comm and so no interaction; the Panel formatter is the one that mounts a live element. In
practice this never bites: `build_selector()` and the other figure builders hand back raw
figures, but `build_workbench()` composes them into a `pn.Column`, and Panel runs every child
through `panel()` on the way in. So the composed workbench already resolves to the live bridge,
and the test asserts that directly instead of wrapping anything.

That was the open question in the brief (PR marimo-team/marimo#2719, *"displaying a component a
second time seems to not work currently"*). Nothing in the installed code forbids it: each
`from_panel` call renders into a **fresh** `Document` and registers its own comm under its own
ref. The real constraint is not a rendering cache — it is the cell re-run contract below, which
is the same discipline either way.

## The two findings that shape the design

### 1. Panel's periodic callback never starts at all under marimo

The workbench's 300 ms tick (`views.poll_session` → results, progress, log, pending-preview
submit) is built on `pn.state.add_periodic_callback`, so this is make-or-break. Measured in a
real marimo kernel, not reasoned about:

| Branch of `PeriodicCallback.start()` | Value in a marimo cell |
|---|---|
| `state.curdoc and .session_context` | `False` — the cell renders later, into its own document |
| `state._thread_id != state._current_thread` | `None` — no server thread |
| `asyncio.get_running_loop()` | `None` — a cell thread has no loop, **sync or `async`** |

With all three unavailable the callback sets `running = True` and leaves `_cb = None`. It then
never fires **and never says so**: `running` reports `True` for a tick that is dead. Direct
observation: `cb._cb is None`, `cb.running is True`, 0 hits between cells.

Consequence, and the failure it produced: no result was ever drained, so a scan completed in
the worker and its outcome sat in `result_queue` unrendered. The workbench looked live — the
path field, the log pane, a clickable Pause — while doing nothing. Verified fixed by probing
the same scenario under marimo after the fix: carrier `thread`, queue drained to 0.

`views.poll_session` therefore asks `views._panel_started(cb)` whether Panel scheduled anything
(`_cb is not None`) and, if not, drives the same body from a daemon thread
(`views._start_thread_tick`). The two clocks are mutually exclusive, so a result cannot be
dispatched twice, and `views.stop_poll()` stops whichever is live. A thread is sound because
marimo's bridge pushes through `broadcast_notification` → `Stream.write`, a
`threading.Lock`-guarded call with no loop involved, and `Stream.copy_for_thread` exists for
exactly this case. Under the FastAPI host the document owns the tick and no thread starts.

**The rule for the notebook is unchanged by this and still real: no cell may block.** A worker
thread doing the slow work is what keeps the session responsive, whichever clock is carrying
the tick.

### 2. Server-side repaints are dropped until the browser has mounted the component

`MarimoPanelComm.send` returns early while `self._ui_element_id is None`, and the id is only set
in `_initialize`, i.e. when the frontend has mounted the element. A repaint issued in the same
tick that created the object therefore goes nowhere. Combined with `_handle_msg` swallowing
deserialisation errors at `LOGGER.debug` ("likely harmless echo"), a *silent* failure mode
exists: the object looks alive in the notebook and simply does not update in the browser.

Two consequences, both design rules rather than code:

- **build once, mutate forever.** A pane object is constructed once and then only mutated. It is
  never rebuilt and re-returned from a re-running cell.
- **the first paint is the cell's output; everything after it is a mutation.** A cell that
  rebuilds the object on every re-run throws away its comm and re-mounts the element — which is
  the "second display" shape the PR note warned about, arrived at from the other direction.

## Architecture

```text
marimo (the host: notebook, Python execution, edit/run, deployment)
│
├── cell: session + shell          builds the Shell/LabSession once, module-level singleton
├── cell: workbench                returns mult.app.workbench()  ← the whole workbench
├── cell: rail                     (Task N) vertical rail, per-probe progress
├── cell: page panes               preview · regions · filters · config · metadata · stages
├── cell: stage tree               per selected configuration
└── cell: log + status             tail, status line
```

Every pane builder — `preview_plot`, `selector`, `filter_panel`, `config_tree`, `metadata`,
`stage_view`, `log_view`, `status_bar`, `tab_bar`, `calib_pane` — is reused **as written**. They
already return `panel.viewable.Viewable` and already keep their state in pure modules
(`tabs`, `lab`, `metadata`, `config_tree`) that know nothing about the host. That separation,
built earlier for testability, is what makes this migration a hosting change.

### One deliberate exception to marimo's model

marimo is a dataflow notebook: state flows through cell outputs, and the runtime prunes cells
whose inputs did not change. The workbench is the opposite — a **single long-lived object graph
with imperative callbacks** (buttons call `on_click` handlers that mutate a shell). Two
consequences:

1. `build_workbench()` becomes **idempotent and process-wide**: one workbench per kernel, cached
   at module level, so a cell re-run returns the *same* live object and its comm. This is
   correct for a single-user lab and is what makes "build once, mutate forever" achievable.
2. The session (`LabSession`, `Shell`, the `TabState` list) is reachable from cells as module
   state rather than through the dataflow. Stated here because it is a real departure from the
   notebook idiom, not an accident.

## What this removed

The deleted host's names, the dependency cut and the guard test that keeps them gone are one entry —
[marimo is the only host, and the panel host is
gone](../reference/decisions.md#marimo-is-the-only-host-and-the-panel-host-is-gone). Kept from
that cut: every module listed above, `Shell`, `LabSession`, the registry, `i18n`, and the whole
test suite (which never needed a server). Packaging is not lost — the same
[freeze reuses tcm's spec helpers](../reference/decisions.md#the-freeze-reuses-tcms-spec-helpers)
decision applies, now wrapping `marimo run` instead of `uvicorn`. One thing the spec had to
learn from that change: the workbench notebook is now a **runtime input**, not just a dev
artifact, so it is collected by directory (`notebooks/*.py`) rather than by name.

## Migration steps — all built

Each step was independently revertible and kept the suite green.

| Step | State | What landed |
|---|---|---|
| **H1** the notebook | ✓ | `notebooks/workbench.py` — the `pn.extension()` cell and the cell that returns the workbench. The test asserts the module exists and that a Panel widget resolves to marimo's Panel formatter. |
| **H2** idempotent workbench | ✓ | `mult.app.workbench()` caches one instance per process; a cell re-run gets the same object. `test_the_workbench_is_built_once` pins it, and asserts the uncached `build_workbench()` still returns a fresh one. |
| **H3** the tick, in a real kernel | ✓ **gate passed, and it failed first** | The first pass said the tick fires between cells. It does not: `add_periodic_callback` never starts at all under marimo, and *reported* itself as running. Now a thread carries it. See the finding above. |
| **H4** the cell boundary | ✓ | Turned out to need no wrapping: `build_workbench()` returns a `pn.Column`, and Panel wraps bare figures on the way in, so the composed workbench already resolves to the live bridge. |
| **H5** cut the old host | ✓ | Done after a human drove the marimo-hosted app and confirmed drag, Run and the plots behaved. The frozen build was re-verified afterwards. |
| **H6** docs | ✓ | This page, the readme, the entry index. |

The notebook *is* the host, so there is no second entry point to reach for:

### The two pages place the language flag differently

`i18n.FLOAT_STYLE` pins the flag with `position: fixed`, which is right for the app view —
there is nothing else at the viewport corner. It was wrong twice over in the editor, and both
corrections are recorded in `i18n.in_editor`:

- `absolute` → `fixed`: the workbench is no longer the page, it lives inside a cell, and an
  absolutely positioned element is then bounded by the cell box and lands mid-page.
- **floated → inline under `marimo edit`:** the editor's own toolbar occupies that corner
  (marimo's Shutdown button, then the three editor buttons), and the editor *already* offers a
  language control in its instruments panel. Floating over it buys nothing and covers a host
  control, so in the editor the flag is an ordinary part of the workbench's first row.

The notebook is a **child process** of the launcher, so it cannot see the launcher's argv.
`__main__.serve_marimo` sets `i18n.EDIT_ENV` before spawning and the child inherits it — one
answer, acted on in both places, with a test asserting the subcommand and the variable agree.

```powershell
pixi run -e mult python -m mult                      # marimo, app view
pixi run -e mult python -m mult --edit               # marimo, editor
```

That is the whole launcher surface. `--host-kind panel` is gone.

## `width="full"` — the workbench is the page, not a cell

`app = marimo.App(width="full")` in the notebook, and nothing else. marimo's
default is `compact`, which caps the cell-output wrapper at ~711 px and centres
it; measured on a 1500 px viewport the workbench therefore began at `x=396` with
396 px of dead margin beside it. That number is not incidental — it is the `x=396`
recorded in [the rail's measured geometry](rail.md#the-progress-bar-is-painted-on-the-header-not-in-the-body),
and the page had no room for a wide config sheet or a spectrum.

| width | wrapper | measured width |
|---|---|---|
| `compact` (marimo's default) | `max-width: var(--content-width)` | 711 px |
| **`full`** | `max-width: 100%` | the viewport |

It is one config field, not CSS: marimo swaps a single tailwind class on the
wrapper (`_ast/app_config.py`: `WidthType = Literal["normal", "compact",
"medium", "full", "columns"]`). `test_the_cell_output_is_the_full_page_width` reads
it back off the notebook module, so a dropped `width` fails there rather than being
rediscovered by looking at the screen.

## A reloaded page stops receiving the workbench's updates

Reproduced, and it is the reason the browser suite could not see the fix it was
written for. Sequence: open the app, **reload the page**, commit a data path. The
scan runs — the server log says `scan: 2 row(s) ready` — and the rail never
appears. Open a fresh tab against the same server and the rail is there, so the
state is intact and only the *push* was lost.

That is finding 2 above, reached from the other end: marimo re-serialises the cell
output on every page load, which renders the workbench into a **new** `Document`
with a **new** `MarimoPanelComm`, while the session tick keeps mutating the objects
it already holds. `MarimoPanelComm.send` returns early while `_ui_element_id` is
`None` (it is set when the frontend mounts the element) and `_handle_msg` swallows
deserialisation errors at `LOGGER.debug`, so the failure is silent in both
directions.

Not fixed, and not a small fix: it lives in the bridge, and every workaround that
keeps one object (re-rendering on mount, re-arming the comm) trades the
build-once rule for it. What it costs *today* is a reload: reloading loses the live
view until the next reload. The suite hits it because each test opens its own page
against one session-scoped server, so the first test that scans is the first to
act on a reloaded page — which is why the fix for the empty configuration read as
"still broken" there while a single-test browser session showed it working.

## Risks

| Risk | Status |
|---|---|
| `BoxEditTool` drag through the bridge | **resolved** — the drag test passes |
| the 300 ms tick inside marimo | **resolved, but not as predicted** — it never starts at all; a thread carries it (finding 1) |
| a raw `bokeh.plotting.figure` returned from a cell | **resolved, and it was never the risk** — Panel wraps figures entering a layout, and the workbench is one |
| server repaint before mount is dropped, silently | **known** — build-once rule (`workbench()`); `LOGGER.debug` hides echo errors |
| marimo reactivity re-running the workbench cell and re-mounting the element | **mitigated** by the idempotent `workbench()`, and tested |
| `pn.state.curdoc` is `None` under marimo | **consequence** — and the one that broke the tick: `add_periodic_callback` reports success and creates nothing |
| cell re-run clears the `LabSession` | **mitigated** — the session is captured in the cached workbench, not in cell state |
| marimo version drift changing the bridge | **watch** — the formatter is private API (`marimo._output.formatters`); the formatter tests fail loudly if it moves |
| a browser-only defect (render, layout, feel) | **watch** — the app was driven in a browser before H5, but BokehJS rendering and the marimo cell frame are not asserted by anything here |
| **a reloaded page stops receiving updates** | **open, reproduced** — [a reloaded page stops receiving the workbench's updates](#a-reloaded-page-stops-receiving-the-workbenchs-updates); the state is intact, the push is lost, and it is what makes the browser suite blind on its first scanning test |

## Relation to Task N (layout)

The two were done layout-first, on purpose, and both are now complete. The layout work (vertical
rail, `rail │ page`, reachable Run) is a change *inside* `build_workbench`; doing it while a
second working host was still available kept a browser to look at. Migrating the host first would
have meant debugging a layout change and a host change in the same session, with one browser and
one notebook — the slowest way to separate two unknowns. The order is recorded because the next
such change should keep that property: one unknown at a time, with a working reference in front
of you.

## A blank <marimo-panel> is two settings, not one

The workbench rendered as an **empty `bk-Row`** inside a mounted `<marimo-panel>` element —
no window, no error in the server log, no traceback. Two independent causes, and either one
alone is enough:

1. **`panel.config.config.inline` is False by default.** marimo reads it at
   `from_panel.py:134` and otherwise emits `<script src="https://cdn.holoviz.org/...">`. On a
   network that cannot reach that CDN the BokehJS bundle never arrives, the models cannot be
   resolved, and the row stays empty. Set `pn.config.inline = True` *before* `pn.extension()`.

2. **Nothing executed the cells.** The editor's "Autorun on startup" is *per-profile session
   state*, not a notebook setting, so a fresh profile — and every `marimo run` — starts with no
   cell run. The only env override marimo reads is
   `_MARIMO_CONFIG_OVERLOAD_RUNTIME_AUTO_INSTANTIATE` (`_config/manager.py:451`); a
   `[tool.marimo]` block in the package's `pyproject.toml` does **not** work, because marimo
   anchors that on the *root* `pyproject.toml`.

Neither is visible from Python. Both are visible in a browser, which is why the browser suite
exists at all — see [testing](../project_developer_guide/testing.md).