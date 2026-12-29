# Project developer guide

Workbench internals. Each page covers one layer: what it computes, which `tcm` entry point it calls,
and which contract a change must not break. The cross-cutting record — fixed decisions, tooling
choices, visualization inventory — is in [`../reference/`](../reference/_index.md).

## Pages

| Page | Covers | Module |
|---|---|---|
| [Preview compute core](preview.md) | load window → prepare coefficients → process → TSV-shaped view | `mult/preview.py` |
| [Preview plot](preview_plot.md) | the filtered/baseline overlay, derived column list, one variable at a time | `mult/preview_plot.py` |
| [Lab session](lab.md) | the loaded window, the generation that keeps a stale preview off screen, the coalesced request slot | `mult/lab.py` |
| [Time-window selector](selector.md) | three region channels on one time axis, one table | `mult/selector.py` |
| [Filter panel](filter_panel.md) | process thresholds, despike apex, the `processing.nan_out` editor, promote to run YAML | `mult/filter_panel.py` |
| [Instant calibration — triggers](calibration_triggers.md) | `g0xyz → Rz`, `coords/add → shift`, the tri-state and its apply cell, the `coefficients.corrections` patch | `mult/calib_state.py` |
| [Instant calibration — fit](calibration_fit.md) | the fit kernel and promote-to-YAML | `mult/calib_fit.py` |
| [Calibration ellipsoid pane](calib_pane.md) | the measured-slow fit, off-thread and coalesced, the surface, the thinned cloud | `mult/calib_pane.py` |
| [Scan → run shell](shell.md) | discovery, background job, the 300 ms session tick, pause, log tail | `mult/shell.py` |
| [Scan probe and lazy fill](scan.md) | anchor discovery, argv hygiene, per-row fill, the two return shapes | `mult/scan_probe.py` |
| [Tab bar](tab_bar.md) | the core pane set, what an instrument may add, label resolution, and the vertical caption geometry | `mult/tab_bar.py` |
| [Rail (the vertical tabs)](rail.md) | one tab per configuration, its attached progress bar, the height budget, the window skeleton | `mult/rail.py` |
| [Tab rail (rows)](tabs.md) | select/mute/remove, the row label, per-probe fills | `mult/tabs.py` |
| [Path bar](path_bar.md) | the directory field, the browse dialog and its root, recents, the bordered groups | `mult/path_bar.py` |
| [Device metadata](metadata.md) | the paired setup fields, dirty tracking, grouped device-file write | `mult/metadata.py` |
| [Run lifecycle](run_lifecycle.md) | gate → pre-write → submit → reload | `mult/run_lifecycle.py` |
| [Stage tree and pipeline journal](stage_tree.md) | per-probe outline, live stage/substage progress, log jump, journal replay | `mult/stage_view.py` |
| [Log surface and status line](log_and_status.md) | the HTML log tail (levels, func column, path chips) and the level-priority status line | `mult/log_view.py`, `mult/status_bar.py` |
| [Config sheet and i18n](config_tree.md) | flat field rows, defaults, checks, per-field help, undo/redo, the bare language flag, and the watched-caption rule that makes every string follow it | `mult/config_tree.py`, `mult/i18n.py` |
| [Field help](help.md) | the reused `config_reference.md` reader, per language, beside the sheet | `mult/help_view.py` |
| [Registry, CTD and composition](registry.md) | instrument plugin point, the LPO CTD wrapper, packaging | `mult/instruments/`, `mult/app.py` |
| [marimo as the host](marimo_host.md) | the measured Panel↔marimo bridge, what it removes, the cell contract, the thread-tick fallback and the per-mode flag | `mult/app.py`, `mult/views.py`, `notebooks/` |
| [Testing](testing.md) | environments, suite map, the GUI field tables, data policy | `mult/tests/` |
| [Planned architecture](planned.md) | what is designed but not yet built, including the remaining Tk chrome | — |
| [Local decisions](decisions.md) | rationale too small for a record entry | — |

## Core flow

```text
path input → scan (per-instrument autodiscovery) → view/edit configs + metadata → run → progress/logs
```

Cross-cutting the whole flow: metadata sync, undo/redo, i18n, pause/resume, and the instant
preview loop that puts the processing kernels in front of the config edit.

## Process topology

```text
marimo — one process, one port, the notebook owns the page
├─ notebooks/workbench.py    the host: extension cell, then the workbench as a cell output
└─ notebooks/explore.py      opened directly with `marimo edit` — spectral tuning, prototyping
```

There is **one** host — [marimo is the only host, and the panel host is
gone](../reference/decisions.md#marimo-is-the-only-host-and-the-panel-host-is-gone). The
measurements behind it are on [marimo as the host](marimo_host.md).

Why not tkinter: interactive filtering, 3D calibration, spectrograms, maps and multi-instrument
extensibility are none of them covered by tkinter's widget set, and all of them are one
`pip install` in the Bokeh/HoloViz/marimo world. Why not a Veusz-embedded window: no PyQt, no
PNG-export round trip, no native window reparenting per OS (the ruled-out alternatives were
Veusz `SimpleWindow`, Luckysheet+Pyodide+FastAPI, NiceGUI+Plotly shapes).

## Project layout

```text
oceano/mult/
├── pyproject.toml                  # absioras-mult; src/mult package
├── conf/instrument/                # Hydra `_target_` entries — the extension point
│   ├── tcm.yaml
│   └── ctd.yaml
├── src/mult/                       # one module per page in the table above
│   ├── app.py, shell.py, views.py
│   ├── lab.py (the loaded window + staleness generation)
│   ├── preview.py, selector.py, filter_panel.py
│   ├── preview_plot.py (the after/before overlay)
│   ├── calib_state.py, calib_fit.py, config_tree.py, i18n.py
│   ├── path_bar.py, views.py, shell.py
│   ├── scan_probe.py (probe + ScanList + lightweight rows)
│   ├── tabs.py (TabState + select/mute/remove/run stems)
│   ├── tab_bar.py (the core pane set + instrument tabs)
│   ├── calib_pane.py (the off-thread fit + its Plotly ellipsoid)
│   ├── str.yaml, str_ru.yaml       # workbench-only keys (overlaid on tcm_gui chrome)
│   └── instruments/{registry,tcm,ctd}.py
├── notebooks/workbench.py           # THE HOST — marimo runs this; the workbench is a cell output
├── notebooks/explore.py             # opened directly with `marimo edit` (prototyping)
├── scripts/build/                  # PyInstaller spec + runner
├── tests/                          # pytest; suite map in testing.md
└── docs/                           # this documentation
```

There is no `storage.py`, `time_corr_new.py` or `export/` here on purpose: those belong to
`tcm`, and Run goes through `tcm.processing.run`, so outputs land exactly where `tcm_proc`
puts them.

## Data flow: preview loop → Run

```text
region edit (any channel) → PreviewRequest → load window (raw.nc coverage, else raw file)
                          → prepare_coefs → physical.process → add_vabs_vdir
                          → overlay before/after on the same axes
[Run] path: scan → edit configs → run → progress/logs
```

The preview loop runs **before** the Run path and never writes. The selected window is processed in full; **display** resolution belongs to the plot, which rasterises through Datashader. An empty window raises `FileNotFoundError` — the same fail-fast
contract as `run_processing`, so an empty preview is never reported as a successful one.

```text
path input → for each registered Instrument: .scan(path) → candidate metadata
           → shown in the config tree + metadata table, both editable
           → [Run] → background job on a worker thread (NOT the UI event loop)
               ├─ progress  -> the shared runtime's snapshots, polled by the UI
               ├─ pause     -> the shared PauseGate, checked by the pipeline itself
               └─ logs      -> Python logging -> the log tail
           → writes: info_devices.yaml, .nc, .txt — written by tcm.processing.run into the
             existing directory structure (the lab never opens an output file)
```

## Layering

Dependencies point one way; no module imports a later one.

```text
preview.py       core kernels, no UI imports
selector.py      region state (no panel import at module level) + build_selector
filter_panel.py  value mapping, no UI imports
calib_state.py   trigger state + the two dataset-free calls, no UI imports
calib_fit.py     fit/promote, no UI imports
shell.py         scan/run entry points + worker; reuses tcm_gui.runtime
scan_probe.py    anchor probe + ScanList + lightweight rows (no panel, no tcm import at top)
tabs.py          TabState + pure transitions; Run gate composes muted_stems once
metadata.py      _setups model + paired rows + dirty + grouped write (no panel at module level)
run_lifecycle.py gate + pre-write + reload rules; the writes are config_yaml's / metadata's
views.py         Panel widgets only; state comes from shell.py
stage_view.py    per-probe outline + stage tree; live records + journal replay via singledispatch
log_view.py      HTML log tail: level colors, func column, path chips (no panel at module level)
status_bar.py    level-priority status line; colors from tcm_gui.theme
path_bar.py      path-row helpers (pure) + build_path_bar; state is the text value
config_tree.py   sheet of flat dotted rows + history + help + undo/redo; JSON tree kept for probes without YAML
i18n.py          EN/RU strings (tcm_gui chrome overlaid with mult's own) + `Loc`, the
                  locale handle every builder takes so its captions follow the flag
instruments/     registry + the two instrument classes
app.py           composition only
```

`selector.py` and `filter_panel.py` import `panel`/`bokeh` **inside** their builder functions, so the
state and mapping layers stay importable — and testable — in an environment without the UI stack.
The two calibration modules import `tcm` kernels **inside** their functions, so importing them costs
nothing until a fit is actually requested.

## Build order and status

| Phase | Slice | State |
|---|---|---|
| 1 | Multi-channel selector + full-resolution preview compute core | ✓ built |
| 2 | Filter tuning panel with instant recompute + promote-to-YAML | ✓ built |
| 3 | Instant calibration: one-shot states, ellipsoid fit, promote | ✓ kernel built (3D pane deferred) |
| 4 | Shell: scan → metadata → run/progress/pause-resume/log tail | ✓ built |
| 5 | Config tree + undo/redo + i18n onto the stable shell | ✓ built |
| 6 | Second `Instrument` (CTD) — proves the extension point holds | ✓ scan built (`load` deferred) |
| 7 | Spectrograms, wave params, 3D calib, maps — additive panes | TODO |
| 8 | T-S / section plots (ODV slice) | TODO |

Lab-first because every later phase consumes the earlier parameters: calibration edits the
same windows, the shell reproduces the previewed config on Run, and the config tree edits
what the selector drew.

## Not yet built

Three groups, all designed in [Planned architecture](planned.md):

- **visualization** — the 3D ellipsoid pane, spectrograms, wave parameters, maps, the ODV
  slice;
- **instrument depth** — CTD `load` behind the working `scan`;
- **chrome parity** — the stage tree with its journal and a browsable help layer;
- **live browser verification** — a human with a browser, not a build.

When each lands, its page joins the table above.
