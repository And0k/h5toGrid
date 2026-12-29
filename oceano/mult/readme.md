# mult — instrument workbench

A browser workbench for the `tcm` inclinometer pipeline: scan a data directory, inspect
and edit the composed configuration, fit calibration, then Run it — all against the
pipeline `tcm_proc` already uses, in one process on one port.

## Running

The workbench is served by a **marimo notebook** — the panes are ordinary Panel objects
returned from a cell, carried by marimo's two-way Panel bridge (both modes: `marimo edit` for
development, the read-only app view for use). See
[marimo as the host](docs/project_developer_guide/marimo_host.md) for the measurements behind
that choice.

```powershell
# source — the notebook, app view (default)
pixi run -e mult python -m mult                      # http://127.0.0.1:5006
pixi run -e mult python -m mult --host 127.0.0.1 --port 8080

# the notebook's editor, cells and outputs side by side
pixi run -e mult python -m mult --edit
```

```powershell
# the notebook directly, or the frozen build
pixi run -e mult marimo run      oceano/mult/notebooks/workbench.py
pixi run -e mult-build build-mult-temp
.pixi\build\mult-workbench-env=mult-build\dist\mult-workbench\mult-workbench.exe --port 5099
```

Nothing scans at startup: choose a directory in the browser — the anchor convention
`tcm_proc` uses (a directory under a `_raw` folder, or a cruise folder ending `@i`).

## Browser rendered GUI

Controls are grouped by what they act on, and every group shares the session state:


**Instrument + Scan + Run** — the instrument list comes from the registry, so a new
   instrument is one YAML file, not a code change.

**Directory → Scan** — composes configurations only
   (`control.execution.return_ = CFG_FROM_ARGS`), so a scan reads no data and writes no log
   file. Failures surface; nothing is hidden as
   "nothing found". The browse button opens a file browser on the server's filesystem — any
   drive, standard or not — and committing a path moves the browser there.

**Probe table** — one row per probe, each cell carrying its dirty dots and progress fill.
   Rows start *unselected*: a Run is an explicit choice. **Mute/Remove** act on the
   highlighted rows; a muted row stays visible but never runs.

**Configurations** — a vertical rail on the left, one tab per discovered configuration
   (`_raw/cfg_proc/run/*.yaml`), the stem reading **bottom→up**. Click one and only that
   configuration is shown; ✕ removes it from the view (the YAML is never deleted), ⏸ keeps it
   visible but excludes it from Run. Each tab carries its own thin progress bar along its
   **left** edge, growing top→down. The rail is bounded by the window, so a long list of
   stems shrinks and shortens rather than pushing the rest of the page down — the selected
   configuration always keeps its full name.

**Tabs** — a vertical rail of pane names on the left, read bottom→up, for the selected probe,
   plus whatever the selected instrument adds through
   [`Instrument.views(ds)`](docs/project_developer_guide/tab_bar.md). An instrument adds a pane; it
   cannot replace one.
   - **Preview** — the filtered result over its unfiltered baseline, so a rejected sample stays
     visible; editing anything re-runs it in the background.
   - **Regions** — three colour-coded time-window channels on one axis; drawing a region
     re-runs the preview.
   - **Filters** — process thresholds and the despike apex, written into the same `filter`
     block the config sheet shows.
   - **Calibration** — the fitted ellipsoid over the selected window, in 3D. The sliders
     re-fit in the background; rejected samples stay drawn but faint so you can see what
     `mad_threshold` is discarding.
   - **Config** — a flat field list with at-default / edited / invalid marks, per-field help,
     undo/redo and the instant-calibration apply cells.
   - **Device metadata** — the six paired setup fields, written back on Run.
   - **Stages** — the selected probe's pipeline outline, live, with a jump into the log.

**Run** — your edits are written to the session YAMLs *first*, then a background job on a
   worker thread (never the UI loop), one job at a time. Progress bars and per-probe fills
   mirror the shared runtime, **Pause/Resume** gates the pipeline at its own checkpoints, and
   the **log tail** shows records with tracebacks.

Writes are the pipeline's: `info_devices.yaml`, `.nc`, `.txt` land exactly where
   `tcm_proc` puts them — the workbench never opens an output file itself.

**Partly composed into the layout** — the lab panes, each with its own page:

- [preview plot](docs/project_developer_guide/preview_plot.md) — **composed**, the first tab:
  the filtered result over its unfiltered baseline, so a rejected sample stays visible;
- [time-window selector](docs/project_developer_guide/selector.md) — **composed**: three region
  channels, one axis, one table; drawing a region re-runs the preview;
- [filter panel](docs/project_developer_guide/filter_panel.md) — **composed**: thresholds and the
  despike apex, the thresholds written into the `processing.nan_out` block the config sheet shows;
- [instant calibration](docs/project_developer_guide/calibration_triggers.md) — live
  `g0xyz → Rz` and azimuth shift, plus the
  [ellipsoid fit](docs/project_developer_guide/calibration_fit.md) and promotion that consumes
  the one-shot `coefficients.prepare.corrections`.

Editing a config field, applying a trigger, selecting a probe or drawing a region runs a preview.
The session and the off-thread plumbing that make this possible are in
[lab session](docs/project_developer_guide/lab.md); the filter pane attaches when the tab bar
lands.


### Help / Info controls

**Status bar** onhover GUI control description

**bare flag** in the top-right corner switches the language; the list opens on click,
   and every caption in the workbench follows the choice (it is Panel's `MenuButton`, not a
   hand-rolled menu — see [the language selector](docs/project_developer_guide/config_tree.md#the-language-selector-is-one-menubutton)).


## To do

**CTD support** — the second instrument already scans through LPO's `ctd2odv`
without that package installed: point `MULT_LPO_SRC` at its `src/` directory, or install it,
and the CTD tab explains itself if the backend is missing. CTD `load` is still pending, so CTD
rows report rather than plot.

## Tests and checks

```powershell
# the suite that matters
pixi run -e mult python -m pytest oceano/mult/tests -q

# the same state and mapping layers without the UI stack
$env:PYTHONPATH='oceano/mult/src'
pixi run -e bin-optim-tcm python -m pytest oceano/mult/tests -q --ignore=oceano/mult/tests/test_env_smoke.py
```

Ruff comes from the VS Code extension bundle, per the repository `AGENTS.md`:

```powershell
$ruff = Get-ChildItem "$env:USERPROFILE\.vscode\extensions\" -Filter "charliermarsh.ruff-*" -Directory |
        Select-Object -ExpandProperty Name | Select-Object -Last 1
& "$env:USERPROFILE\.vscode\extensions\$ruff\bundled\libs\bin\ruff.exe" format --line-length 110 oceano/mult
& "$env:USERPROFILE\.vscode\extensions\$ruff\bundled\libs\bin\ruff.exe" check --line-length 110 oceano/mult
```

## Documentation

Developer documentation lives in [`docs/`](docs/_index.md):

| | |
|---|---|
| [Entry point and layering](docs/project_developer_guide/_index.md) | what each module owns, the data flow, build order and status |
| [Shell, views and run lifecycle](docs/project_developer_guide/shell.md) | the worker, the session tick, pause, the log tail |
| [Config surface and i18n](docs/project_developer_guide/config_tree.md) | the field table, defaults, checks, help, the bare flag, and the watched-caption rule |
| [Preview compute](docs/project_developer_guide/preview.md) | the window loop and the point budget |
| [One page per pane](docs/project_developer_guide/_index.md#pages) | selector, filters, calibration, metadata, tabs, scan |
| [Reference](docs/reference/_index.md) | fixed decisions, module map, tooling, visualization inventory |
| [Planned architecture](docs/project_developer_guide/planned.md) | what is designed but not yet built |

## Not yet built

The 3D calibration ellipsoid pane, CTD `load`, the spectrogram/wave/map/ODV panes, three
pieces of the Tk chrome (stage tree with its journal, log levels and paths, a browsable help
layer), and the live browser verification — all designed in
[Planned architecture](docs/project_developer_guide/planned.md). This page will grow into the
full user guide as those land.
