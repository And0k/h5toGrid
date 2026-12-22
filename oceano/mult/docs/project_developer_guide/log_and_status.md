# Log surface and status line

`mult/log_view.py` renders the pipeline's log records; `mult/status_bar.py` owns the one-line
summary under the table. Both draw their colors from the Tk chrome palette (`tcm_gui.theme`),
so severity reads the same in `tcm_gui` and in the workbench.

## The log tail (`log_view.py`)

| Piece | Rule |
|---|---|
| Record → HTML | `time│func│message`, colored by level; the func column has its own color |
| Tracebacks | exception records carry `format_exception(...)` in a `<pre>` — a worker `lf.exception` shows *where* it failed |
| Paths | linkable paths (Tk `_allowed_paths`) become `<code title=…>` chips: file name as the text, full path in the tooltip |
| Tail | newest-first, capped at `MAX_BLOCKS`; `Tail.push` prepends and drops the oldest |
| Pane | `build_log_pane` / `refresh` / `clear`; a refresh repaints only when the drain was non-empty |

Records arrive through the shared `tcm_gui.log_bridge.QueueHandler` (installed by
`views.install_log_bridge`), so the pause checkpoint, the consecutive-duplicate suppression and
the one-time message freeze are tcm's and are not restated here
([§`log_bridge.py`](../../../tcm/docs/project_developer_guide/GUI/architecture.md#log_bridgepy));
a second implementation would drift from the freeze/dedup contract the pipeline relies on.
`views.session_tick` drains it in the same 300 ms pass as results and progress, and both a scan
and a Run call `log_view.clear` — Tk's `_clear_log` at the start of a session.

## The status line (`status_bar.py`)

The pane owns **no position**. The host places it: `mult.app` pins it to the viewport bottom
with `i18n.STATUS_FLOAT_STYLE` (`position: fixed`, full width, just above the omarchy bar), and
the window is a `Row` of the scrolling flow plus that overlay. It was the last row of the column
before, so it scrolled out of sight with the panes — a status you have to scroll to is not a
status line.

The placement lives next to the flag's in `i18n` because both answers the same question: *where
does workbench chrome sit relative to a host that owns the corners?* A frozen build can answer
it differently without touching this page.

`Status` holds the message plus the level that owns it:

| Level | Replaced by | Example |
|---|---|---|
| IDLE | anything | `status.default` — the Tk string, so it localizes with the rest of the chrome |
| INFO | WARNING, ERROR | `Running…`, `Reloaded from disk: 2 / 3` |
| WARNING | ERROR | — |
| ERROR | another ERROR, or `reset()` | `Run not started — see the log` |

`reset()` — or the `set("")` idiom existing call sites already use — returns to the default; the
workbench calls it at the start of a scan and a Run, which is where Tk cleared its error floater.

## Not built yet

- **Opening a log path.** Browsers refuse `file:` navigation from an http page, so the chips are
  informational, and with the FastAPI host gone there is no file route to add — a path becomes
  clickable only through something that can hand the browser a URL, which marimo does not.
- **Follow-the-bottom scrolling.** The tail is newest-first instead — see
  [the decision](../reference/decisions.md#the-log-tail-is-newest-first). Hover help and dwell
  belong to the remaining chrome work in [planned](planned.md).

## Clear is honest about the tail

`log_view.sync_clear(clear_btn, tail)` sets `disabled = not tail.blocks`, and both `push` and
`clear` call it. The reported session showed "clear log" over an empty log: a button that clears
nothing is chrome pretending to be a control. The invariant lives in `log_view`, not at the call
site, so a new caller cannot forget it.

## The line is a hover channel first

In `tcm_gui` the status line is driven by the pointer, not by the poll: chrome hover bindings
publish a widget's status text, the floated sheet publishes the hovered row's
`config_reference.md` summary, and `_any_hovering` gates the poll's clearing of the line. The
setting/clearing decision matrix lives in tcm's
[§Status bar text — one-shot clear signal](../../../tcm/docs/project_developer_guide/GUI/layout.md#status-bar-text--one-shot-clear-signal);
what follows is only what Panel forced.

Panel has no hover API — a `Tabulator` has no row-hover event, and `mouseenter` is unreachable
through any Panel widget — so the line is a `ReactiveHTML` component
(`status_bar.StatusLine`) carrying one **delegated** listener
([§hover is
JavaScript](../reference/decisions.md#hover-is-javascript-because-panel-has-no-hover)):

| Piece | What it is |
|---|---|
| `status_bar.STATUS_CLASS` | the line's CSS class; how tests and CSS select it |
| `status_bar.hint_class(key)` | the class that publishes a control's hint (`mult-hint-<key>`) |
| `status_bar.StatusLine.hints` | the `Hints` registry that owns the map |
| `status_bar.Hints.set(ns, mapping)` | replace a namespace (`chrome` / `sheet`) and republish |

A key is a `mult-hint-` class on the node — chrome controls *and* sheet cells both, so nothing
special-cases a cell's text (the class scheme replaced that, and with it a class of failure where
a cell's text and its hint key silently diverged).

**Two details are load-bearing, not tidiness:**

- **Delegation, not per-widget binding.** One listener on `document.body` answers for *any*
  hinted node, including stage-tree nodes that appear after the script ran; delegation re-checks
  the DOM on each event instead of binding at mount.
- **`event.composedPath()`, not `event.target`.** Bokeh 3.x renders each widget into its own
  shadow root and shadow retargeting rewrites `target` to the *host*, so `target`/`closest()`
  cannot see the control the pointer is on.

**Two owners, one line** — `state.server` is the last Markdown the server wrote, `state.hint`
what the pointer borrowed, and a live hint outranks a server write. What restores the line on
leave is in
[the line has two owners, and hover wins](../reference/decisions.md#the-line-has-two-owners-and-hover-wins).

### Hints are Markdown, rendered by marked.js

The line and every hint are **Markdown source**; Python only escapes it. Rendering happens in the
browser through `marked.js` — the same renderer, and the same vendored file, that the Tk chrome's
documentation browser already ships
([§`tcm_gui/browser/`](../../../tcm/docs/project_developer_guide/GUI/architecture.md#tcm_guibrowser--documentation-browser)).
`status_bar.marked_src()` reads that path and inlines it into the component's `marked_src`
parameter, so the status line works offline and depends on no CDN; a build without the runtime
degrades to plain text rather than a blank line. Why the renderer is reused rather than
re-derived, and the search that concluded no Python one existed:
[markdown is rendered in the browser, by the renderer already
shipped](../reference/decisions.md#markdown-is-rendered-in-the-browser-by-the-renderer-already-shipped).

## Why the script is a component, and not a poked `CustomJS`

The install runs from Panel's own `render` lifecycle callback, which Bokeh invokes **in every
document that attaches the model**. That is the whole reason for the shape: the previous version
registered a `CustomJS` on a property change and assigned that property from the session tick
(`fire_hover`), and it installed on the *first* browser window only — a second window receives a
model that already holds the poked value, so no `change:` event is ever raised there, whatever
the re-arm cadence. A component ships its own script, so Panel installs it per document and
there is nothing to poke, re-arm or keep alive. The measurement, and why a per-widget callback
was rejected as unscalable, are in
[the hover listener is delegated, and installed by the component](../reference/decisions.md#the-hover-listener-is-delegated-and-installed-by-the-component).

Repaints are driven by **parameters** (`text`, `help_json`), not by observing the DOM. The
earlier version needed a `MutationObserver` to notice server writes, and Chrome re-fires an
observer even for an identical `innerHTML`, so an unconditional repaint made the observer feed
itself — a real renderer event-loop spin that looked exactly like "hover does nothing". With the
map as a parameter there is no carrier node to place in the layout and no observer to loop.

## The line is exercised, not inspected

`test_status_bar.py` runs the install script in **node** against a stub DOM (`NODE_STUB`) that
reproduces Panel's calling convention — the template element arrives as a positional argument,
the fields as `data`, and `state` persists across calls — then asserts what the line showed: a
hint on hover, the server's text on leave, an unhinted control leaving it alone, hover→hover not
blanking in between, a broken marked falling back to plain text, and a second `render` adding no
second listener. Node is the developer's tool, so those tests skip without it.

### Browser readiness and reading the shadow root (resolved)

The browser suite waits for `window.__multHoverInstalled`, which the install script now sets once
its delegated listeners are registered and before the first paint — the missing signal that made
`_ready` time out even when the script had already run. The install itself was never blocked by an
`args` scope problem: Panel hands the template element in as the `line` parameter, and the script
uses that parameter, not `args`.

The second half of the same defect was in the tests, not the component: Panel renders the template
into the host's shadow root, so `Locator.inner_text()` on `.mult-status` is empty even though the
shadow contains the rendered text. The browser tests now read
`shadowRoot.querySelector('[id^="line"]')`, which is where `state.paint()` actually writes. Node
tests keep exercising the script against the stub DOM, and the browser run is what confirms the
boundary.

## Three channels, not one

`tcm_gui` never had one status line: its `app/` §2 status row holds three separate things —
**hover** (`_status_lbl`, written by the pointer), **overall** (`_overall_lbl`, from
`progress_overall.snapshot()`) and **stage** (`_prog_stage` + `_prog_stage_text`, from
`progress_stage.snapshot()`), driven from three `Runtime` objects by `app/engine.py::_poll_progress`.
The layout, the per-channel setters and the clearing matrix are tcm's
([§Status bar layout](../../../tcm/docs/project_developer_guide/GUI/layout.md#status-bar-layout-2--6));
the finding here is that collapsing them into one sink put scan state, run state *and* errors on
one string, so the 300 ms tick and the pointer fought over it. `Status` is therefore hover (and
errors) only, and `status_bar.Channels` + `build_progress_row` port the other two, reading the
same `Runtime` fields the pipeline already writes.

`tcm_gui` keeps `_any_hovering` so poll text cannot clobber a hover, and `_error_active` so a
failure outranks both; in the browser the `MutationObserver` and the level priority stand in.
Why the three channels exist separately — each has a different writer and lifetime — and must
not be merged:
[three status channels, because `tcm_gui` has three](../reference/decisions.md#three-status-channels-because-tcm_gui-has-three).

## The log stream, and why the console was full of tracebacks

`mult.log_stream.detach()` is called from the notebook's first cell: it restores the
interpreter's own `sys.stderr` and re-points the handlers already holding marimo's
cell-bound stream, so worker-thread records reach the terminal instead of raising inside
`emit()`. The rationale — a `StreamHandler` captures its stream at construction, and a record
from a worker, a comm callback or the periodic tick is never in a cell — is in the module's own
docstring, and the separate debugger-attached case in
[the GUI console noise is the debugger, not the workbench](../reference/decisions.md#the-gui-console-noise-is-the-debugger-not-the-workbench).
The in-page log tail is unaffected: it reads `Shell.log_queue` through `QueueHandler`, never
the stream.