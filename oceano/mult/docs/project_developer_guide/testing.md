# Testing the `mult` suites

Suite layout, data policy and the commands that verify a change.

## Commands

```bash
# full suite — the one that matters
pixi run -e mult python -m pytest oceano/mult/tests -q

# a single layer while iterating
pixi run -e mult python -m pytest oceano/mult/tests/test_preview.py -q
```

The `mult` environment (`features = ["tcm", "mult", "test"]`) carries the `tcm` kernels plus the
Panel/Bokeh/marimo shell. The `bin-optim-tcm` environment also runs the non-UI tests, which is how
the state and mapping layers stay verifiable without the UI stack:

```bash
PYTHONPATH=oceano/mult/src pixi run -e bin-optim-tcm python -m pytest oceano/mult/tests -q
```

UI construction tests skip themselves when `panel`/`bokeh` are absent, and the API-smoke module
skips as a whole, so both commands are valid without extra flags.

That promise is easy to break from the wrong end: a **module-level** `import panel` turns a
whole test file into a collection *error* in the non-UI environment, not a skip - and the UI
environment stays green, so nothing local catches it. Only the headless command does. The
rule is therefore mechanical: import `panel`/`bokeh` inside a test that takes the `_panel`
fixture (or use `pytest.importorskip` at module top, which is what
[the API-smoke module](../../tests/test_env_smoke.py) deliberately does, because checking that surface
*is* the point of that file). Two such imports survived for several steps and were found only
by running the headless command.

## Suite map

`tests/` mirrors `src/mult/`.

| File | Covers |
|---|---|
| `test_env_smoke.py` | the third-party API surface the workbench is built on (Panel, Bokeh `BoxEditTool`/`VStrip`, marimo) |
| `test_preview.py` | window load, point budget, before/after recompute pair, the carried raw window, fail-fast |
| `test_preview_plot.py` | derived column list, the outer-join overlay, the three plot states |
| `test_calib_pane.py` | the surface equation, per-class thinning, off-thread fit, coalescing, staleness, last-good survival |
| `test_tab_bar.py` | the core pane set, instrument additions, collision handling, label resolution |
| `test_lab.py` | request construction, staleness generation, newest-wins request slot, `clear` invalidation |
| `test_selector.py` | the channel table (config path + colour per channel), region state, millisecond conversion, CDS sync, config patch, layer construction |
| `test_filter_panel.py` | threshold/despike mapping, despike window, promote-to-YAML (apex excluded), the widget↔config round trip, the pane's widgets and change hook |
| `test_calib_state.py` | the tri-state table, trigger readiness, `g0xyz → Rz`, declination/add shift, the corrections patch |
| `test_calib_fit.py` | known-answer ellipsoid fit, gauge property, per-channel coefficient names, promote consumes the corrections block |
| `test_shell.py` | scan phase stop, candidate rows, stem composite, off-thread job, busy guard, pause gate |
| `test_views.py` | candidate frame, metadata Tabulator selection, progress bars, pause toggle, the shared log-queue bridge |
| `test_config_tree.py` | JSON editor wiring, snapshot undo/redo, redo-tail discard, history bound, dotted-path reads |
| `test_i18n.py` | EN/RU key parity, Tk string reuse, key fallback, `Loc` (caption now / watched later), and the `pn.bind`-in-a-String-param trap that makes a caption look reactive and is not |
| `test_registry.py` | instrument config group, Hydra instantiation, TCM/CTD scans, frozen-build data files |
| `test_app.py` | workbench composition, pre-write order, the launcher, and the guard that the FastAPI host stays deleted |
| `test_marimo_host.py` | the notebook's cells, the Panel formatter, the thread-tick fallback, the launcher↔notebook mode handshake |
| `test_path_bar.py` | the placeholder/mask/pick tables, browse target + root, recents MRU |
| `test_scan_probe.py` | archive split, anchor discovery, ScanList vs full scan, stub rows |
| `test_tabs.py` | the row-label table, select/remove/mute transitions, progress merge |
| `test_config_sheet.py` | the field table (value cell + state mark per field), flat dotted rows, defaults, `CHECKS` violations, doc help, Run gate, widget |
| `test_metadata.py` | the paired-field table (index → label, example hints, display order), `_setups` load, split, dirty, burst autofill, grouped write, pane |
| `test_run_lifecycle.py` | blocking trigger, dirty-only pre-write on disk, abort, reload rules |
| `test_log_view.py` | level colors, func column, HTML escaping, path chips under and outside the root, traceback blocks, newest-first cap, `Tail` push/clear, the pane |
| `test_status_bar.py` | level priority (an error holds until reset, an empty message resets), colored/bold error HTML, the pane paint |
| `test_stage_view.py` | stage outline: 3 pre-created gray stages, dynamic 4+ arrival, live vs journal replay dispatch, header-button click without collapse |
| `conftest.py` | synthetic raw-file and coefficient fixtures |

`test_env_smoke.py` is the reason a dependency bump fails here first, naming the missing symbol,
instead of at run time in a browser session. It has twice earned its place: it found that
`panel.io.fastapi` needs `bokeh-fastapi` (the host that needed it is now deleted), and it is
where the Panel↔marimo surface is pinned.

## Data policy

- Synthetic sources live in `tmp_path` only. No committed `.nc`, `.txt` or `.yaml` fixtures.
- The synthetic inclinometer file uses the real device layout — three header rows, single-letter
  date columns, integer ADC counts — because a single-header `yyyy,…` file mis-detects and
  yields `NaT` ([§CSV/TXT](../../../tcm/docs/reference/io_formats.md#csvtxt)). The same recipe
  the `tcm` suites use, for the same reason.
- The coefficient fixture carries `kVabs_switch_to_linear`, because `trigonometric(incl)`
  refuses to compute without $\Theta_\text{last}$
  ([§Table. Parameters and metadata of coefficients](../../../tcm/docs/reference/config_reference.md#table-parameters-and-metadata-of-coefficients)).
- The fit fixture builds a Fibonacci-sphere direction set and pushes it through a **known**
  gain/bias as `raw = bias + inv(G) @ unit` — the inverse, because the pipeline's convention is
  `gain @ (raw - bias) ≈ unit`. A sheared `G` is used in exactly one test, to pin the gauge
  property; everywhere else the reference is symmetric positive definite, which round-trips.

## Conventions

- No `unittest`: pytest fixtures, `monkeypatch`, `pytest-mock` only. The `caplog`-across-a-Hydra
  -boundary ban is tcm's ([§Conftest contracts](../../../tcm/docs/project_developer_guide/testing.md#conftest-contracts)):
  assert return values and files, not log text.
- UI tests skip **per test** through a fixture, never at module level: a module-level
  `importorskip` collects zero items and makes a headless run exit 5. The one exception is
  `test_env_smoke.py`, whose every test probes the Panel API — it skips as a whole, because the
  other suites still collect and the run does not come back empty.
- Test names describe the behavior under contract, not the call: `test_inverted_pair_dropped`,
  `test_budget_refuses_oversized_window`.
- **No test counts in prose.** A page's Tests section says *what* is covered, never *how
  many* cases exist — a count was stale in six of ten pages within one day of work, and
  `pytest --collect-only` is the authority. The [suite map](#suite-map) is the index.

## Field tables: one GUI field, one expected cell

Every surface a user types into has a **parametrized table** of representative values, so
"the field works" is a list of literals rather than a claim:

| Surface | Table | Pins |
|---|---|---|
| Config sheet | `test_config_sheet.py::TestFieldTable` | value cell + state mark per field type: float `100.5`, zero-is-default, empty date cell, matrix row, bool, int, the two path fields |
| Instant triggers | `test_calib_state.py::TestTriState` | `empty` / `incomplete` / `ready` per kind, including `azimuth_add = 0` as *empty* |
| Device metadata | `test_metadata.py::TestPairedFieldTable` | the six paired rows: which storage index each label reads, the example hint beside an empty cell, and the display order |
| Selector channels | `test_selector.py::TestChannelFieldTable` | each channel's config path and colour, and that a window round-trips as ISO text |
| Tab row label | `test_tabs.py` | dirty dots, the six-cell fill, the mute mark — in the order a user reads them |
| Path bar | `test_path_bar.py` | the two placeholders, both listing masks, pick→text, and the cases where the browser must not move |

Rules that make the tables worth having:

- **Expectations are literals**, never recomputed from the code under test — otherwise a
  formatting change (`0.0` → `"0"`, float → `:g`) would quietly repaint the sheet and
  the test would still pass.
- The metadata table's storage order is meta_finder's, not a local guess — `symbol` is
  `modification_symbol` at index **3**
  ([§`modification_symbol`](../../../meta_finder/docs/user_guide/metadata_table.md#modification_symbol--modificationconstruction-symbol)).
- Two mutations confirm they bite: changing the state marks fails 15 cases, reordering
  the metadata rows fails 2.

## The browser suite — the only tests that can see the screen

Everything else here proves a *model*. A model can be perfectly correct while the
page shows an empty rail, a placeholder instead of a config sheet, or a hover line
that never moves — and three such defects survived fully green runs, because no
assertion anywhere was about what the user sees.

```bash
MULT_E2E=1 pixi run -e mult-e2e python -m pytest oceano/mult/tests/test_browser_ui.py -q
```

Opt-in via `MULT_E2E=1` (a browser boot is seconds; the daily loop is the headless
suite). Skipped silently otherwise — the fixtures import Playwright *inside* them,
because a module-level import in `conftest.py` turns the whole file into a
collection error in the default `mult` environment, which is where the loop runs.

### Tests that need the internet — `MULT_INTERNET=1`

The workbench is built to run on a closed network, so the daily loop does too. One
check cannot: `test_the_page_loads_no_javascript_from_the_internet` watches what the
page *requests*, and off-origin URLs are indistinguishable from legitimate local
assets once the machine is offline. It carries the `internet` marker and is
deselected unless you opt in:

```bash
MULT_E2E=1 MULT_INTERNET=1 pixi run -e mult-e2e python -m pytest oceano/mult/tests/test_browser_ui.py -q
```

`-m internet` selects them alone (`-m "not internet"` excludes them) if you want
either half on its own. The marker is applied in `conftest.py`
(`pytest_collection_modifyitems`), so a new network-dependent test opts in by
decorating it rather than by remembering an env var.

**The installed Google Chrome, not a downloaded chromium.** `channel="chrome"`:
no `playwright install` download, and the engine under test is the one the user
actually runs. `MULT_CHROME_PATH` overrides for a non-standard install location.

**The server fixture launches `python -m mult`, not `marimo run`.** The launcher
sets the environment the app depends on (autorun on startup, the inlined Panel
bundle). Hand-invoking marimo produced a page that mounted `<marimo-panel>` and
then rendered nothing at all — a test against a different entry point is a test
against a different application.

### What a blank page looks like from the server side

Worth recording, because it cost hours: a mounted `marimo-panel` element whose
shadow root contains a single empty `<div class="bk-Row">` is indistinguishable
from "still loading" unless you actually inspect the shadow root. The workbench
is inside that root, so a plain `page.locator("#id")` finds nothing at all —
every locator must be written against the element, or pierce the shadow root
explicitly.

Related, and *not* the cause: BokehJS logs
`Bad column name on label: [object Object]` for a legend whose `label` is an
object rather than a field name. It is a `logger.error`, not a throw — the view
still renders, so do not chase it when a page is blank.

**Playwright's CSS engine pierces shadow roots by itself.** `page.locator(".bk-tab")`
resolves through Panel's shadow DOM unaided, so a hand-written `querySelectorAll` walk
over `shadowRoot` is not merely unnecessary — it *finds nothing*, because the model
lives a level below where such a walk starts. That is also what lets a browser test
assert **geometry** (`writing-mode`, a bounding box, `scrollHeight` against
`clientHeight`): the rotated caption strip is invisible to every model test, and the
pane-tab checks in `test_browser_ui.py` exist for exactly that reason. What those
measurements settled is in
[the tab bar](tab_bar.md#why-the-font-and-the-height-are-one-decision).

### What the window's two tab bars are, and how a test tells them apart

The window has **two** `pn.Tabs`: the rail of configurations and the bar of panes.
Neither can be addressed by role or position:

| Wrong locator | Why it cannot work |
|---|---|
| `get_by_role("button", name=stem)` | a rail entry is a **tab**: `tabs_location="left"` renders `.bk-tab` headers, and `closable=True`'s ✕ is a child of the header |
| `locator(TABS_ROOT).first` / `.nth(0)` | **DOM order is patch order.** The pane bar is composed first; the rail's `Tabs` is built by the scan and appended; every adopted preview builds another pane-bar `Tabs`. Measured both ways in one session |

So `_bar_with(page, texts)` finds a bar by **what it shows** — a stem for the rail,
a core pane caption for the pane bar — and both are stable. Two consequences that
were live bugs in this file:

- Three tests waited on a rail *button* and timed out against a rail that was
  rendering perfectly — a timeout, not a failure on the thing being checked.
- `test_every_pane_tab_has_one_uniform_size_and_no_caption_spills` measured the
  **rail's** headers while asserting the pane bar's font/height pair. It passed on
  the rail's own terms (which set no per-tab height at all, so flex-shrink makes
  them uniform), so the pair it names was never actually measured.

`test_the_rail_and_the_action_bar_do_not_overlap` pins the identification: only the
rail was built at a fixed `RAIL_WIDTH`, so the geometry confirms which bar is which
rather than trusting the caption search.

**And a caption is the whole caption.** `_pane_shows` matches `"{caption}: {stem}"`
against a pane heading, while `_open_tab` matches by substring — so a truncated
`Метаданные` clicks the right tab and then waits 60 s for a heading that is never
rendered. The RU caption is `Метаданные прибора` (`workbench.metadata`).