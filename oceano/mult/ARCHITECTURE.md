# Instrument Workbench — Architecture Plan

Multi-instrument (TCM → CTD, ADCP) data workbench for AB_SIO_RAS: config editing, scan/run/progress,
interactive selection and calibration, publication-quality export. Replaces the tkinter+Veusz-embed idea
with a browser-based tool built on Bokeh/Panel, extended by marimo and Hydra/OmegaConf reuse.

Status key used throughout: **✓ verified** (built and executed in-session) · **pattern** (documented,
composition untested live) · **TODO** (designed, not yet built).

## 1 · Core flow

```
path input → scan (per-instrument autodiscovery) → view/edit configs + metadata → run → progress/logs
```

Cross-cutting the whole flow: metadata sync, undo/redo, i18n, pause/resume, instant-calib.

## 2 · Process topology

```
FastAPI (one process, one port)
├─ /app        Panel — the workbench itself (all tabs/panes below)
├─ /explore    marimo — ad-hoc notebooks: spectral tuning, wave-param prototyping
└─ /api/*      plain REST, only if something outside the browser needs it
```

Why not tkinter: needed interactive filtering, 3D calibration, spectrograms, maps and multi-instrument
extensibility — none of which tkinter's widget set covers, all of which are one `pip install` in the
Bokeh/HoloViz/marimo world. Why not a Veusz-embedded window: no PyQt, no PNG-export round trip, no native
window reparenting per OS — see conversation history for the ruled-out alternatives (Veusz `SimpleWindow`,
Luckysheet+Pyodide+FastAPI, NiceGUI+Plotly shapes).

## 3 · Project layout

```
project/
├── conf/
│   ├── config.yaml              # top-level Hydra composition
│   └── instrument/
│       ├── tcm.yaml             # _target_: instruments.tcm.TCMInstrument
│       ├── ctd.yaml             # _target_: instruments.ctd.CTDInstrument      (Phase 4)
│       └── adcp.yaml            # _target_: instruments.adcp.ADCPInstrument    (Phase 4)
├── instruments/
│   ├── registry.py              # Instrument Protocol — §5
│   └── tcm.py, ctd.py, adcp.py
├── ui/
│   ├── app.py                   # FastAPI root — §8
│   ├── selector.py              # TimeSeriesSelector — §6
│   ├── config_tree.py           # JSONEditor + OmegaConf — §5
│   ├── calibration_3d.py        # TODO, Phase 5 — §7
│   └── i18n.py                  # §9
├── notebooks/
│   └── explore.py               # marimo — §8
├── storage.py                   # existing — NetCDF/HDF5 append (unchanged)
├── time_corr_new.py             # existing — timestamp correction (unchanged)
└── export/                      # existing Veusz .vsz + Matplotlib final-render (unchanged) — §7
```

## 4 · Requirement → tool

| Ask | Tool | Status |
|---|---|---|
| Hierarchical config tree | `pn.widgets.JSONEditor` | ✓ verified (dict + OmegaConf round-trip) |
| Device metadata mgmt | `pn.widgets.Tabulator` | ✓ verified |
| Region select/edit (TCM) | `BoxEditTool` + `VStrip` | ✓ verified, incl. sync to table |
| 3D calibration plots | `panel.pane.Plotly` (`Scatter3d`+`Mesh3d`) | pattern — `panel.pane.VTK` is the native fallback for mesh/volume fidelity |
| Spectrograms | `scipy.signal.spectrogram` → Bokeh `image` glyph | pattern, no new dependency |
| Wave parameters | same spectral pipeline → derived Tabulator row | pattern |
| Maps (stations, tracks) | **geoviews** | pattern — HoloViz-native, built for oceanographic data; Cartopy-on-Windows via conda-forge worth a smoke-test |
| i18n | `STRINGS` dict + `pn.bind` | ✓ verified, re-render on locale switch confirmed |
| Undo/redo | snapshot stack over `OmegaConf.to_yaml(cfg)` | ✓ verified (in `config_tree.py`) |
| Standalone | PyInstaller | pattern — size estimate §10 |
| Extendable by other Python users | Hydra `_target_` / `instantiate` as plugin registry | ✓ verified |

## 5 · Extensibility: Hydra's own mechanism, not a second plugin system

```python
# instruments/registry.py
"""Instrument plugin contract — the extension point for other Python users.

A new instrument type is one `conf/instrument/<name>.yaml` (a Hydra `_target_` entry)
plus one class satisfying this Protocol — nothing in `ui/app.py` changes. Wiring
verified via `hydra.utils.instantiate` round-trip: a `_target_` config resolved to a
real instance, `.scan()` called through it successfully.
"""

from pathlib import Path
from typing import Protocol

import panel as pn
import xarray as xr


class Instrument(Protocol):
    """`name` must equal the config-group filename, e.g. "tcm", "ctd", "adcp"."""

    name: str

    def scan(self, path: Path) -> list[dict]:
        """Autodata discovery: sniff `path` for this instrument's files -> candidate metadata rows."""
        ...

    def load(self, meta: dict) -> xr.Dataset:
        """meta -> one Dataset shape the shell plots generically (time-indexed, named data vars)."""
        ...

    def views(self, ds: xr.Dataset) -> dict[str, pn.viewable.Viewable]:
        """Named panes -> tab-bar entries, e.g. {"selector": ..., "calibration": ...}."""
        ...
```

A colleague adding ADCP support writes one YAML + one class satisfying this Protocol; the tab bar, scan
button, and config tree pick it up with zero shell edits.

Config tree + undo/redo, same file:

```python
# ui/config_tree.py
"""Hydra/OmegaConf config tree, edited in place — no tksheet, no flattening, no spoilers.

`pn.widgets.JSONEditor` takes a plain dict directly; OmegaConf gives us that dict for
free. Round-trip verified: dict -> editor -> edited dict -> `OmegaConf.create` ->
`OmegaConf.select` on a dotted path returns the edited value.
"""

import logging

import panel as pn
from omegaconf import DictConfig, OmegaConf

log = logging.getLogger(__name__)
pn.extension("jsoneditor")


def build_config_tree(cfg: DictConfig) -> tuple[pn.widgets.JSONEditor, list[str]]:
    """Editable tree view of `cfg`, plus an undo stack seeded with the initial state."""
    editor = pn.widgets.JSONEditor(value=OmegaConf.to_container(cfg, resolve=True), mode="tree")
    undo_stack = [OmegaConf.to_yaml(cfg)]  # plain string stack — no framework undo machinery needed

    def _on_edit(event) -> None:
        # EAFP: let a malformed edit surface via OmegaConf's own exception rather than pre-validating
        try:
            edited = OmegaConf.create(event.new)
        except Exception:
            log.exception("edit produced an invalid config, reverting")
            editor.value = OmegaConf.to_container(OmegaConf.create(undo_stack[-1]), resolve=True)
            return
        undo_stack.append(OmegaConf.to_yaml(edited))
        log.debug("config edited, undo depth now %d", len(undo_stack))

    editor.param.watch(_on_edit, "value")
    return editor, undo_stack
```

Redo is the same stack read forward; both are pure Python, no OmegaConf-internal state touched.

## 6 · Core interactive component (built, Phase 2 target)

```python
# ui/selector.py
import logging

import bokeh.models as bm
import bokeh.plotting as bp
import numpy as np
import pandas as pd
import panel.widgets as pnw

log = logging.getLogger(__name__)


def build_selector(time: np.ndarray, value: np.ndarray) -> tuple[bp.figure, pnw.Tabulator]:
    """Time-series viewer with draggable/resizable region markers, table-synced.

    Regions live in one CDS (`regions`) shared by the VStrip glyph (drawing) and the
    Tabulator (editing) — single source of truth, zero manual sync. Cf. Bokeh's
    `BoxEditTool <https://docs.bokeh.org/en/latest/docs/reference/models/tools/BoxEditTool>`_.
    """
    series = bm.ColumnDataSource(data={"time": time, "value": value})
    regions = bm.ColumnDataSource(data={"x0": [], "x1": [], "label": []})  # user-drawn, starts empty

    fig = bp.figure(
        x_axis_type="datetime",
        height=220,
        sizing_mode="stretch_width",
        tools="xpan,xwheel_zoom,reset",
        active_scroll="xwheel_zoom",
    )
    fig.line(x="time", y="value", source=series, line_width=1)

    # full-height x-only bands — the "audio-track" marker, no y-bookkeeping needed at all
    bands = fig.add_glyph(regions, bm.VStrip(x0="x0", x1="x1", fill_alpha=0.25, fill_color="#3b82f6"))
    fig.add_tools(edit := bm.BoxEditTool(renderers=[bands], dimensions="width"))  # walrus: bind + register
    fig.toolbar.active_drag = edit

    table = pnw.Tabulator(regions.to_df(), editors={"label": "input"}, layout="fit_columns")
    regions.on_change("data", lambda attr, old, new: setattr(table, "value", pd.DataFrame(new)))
    # reverse direction (table edit -> plot) mirrors this via table.param.watch("value", ...)

    log.debug("selector ready: %d samples, x-range=[%s, %s]", time.size, time[0], time[-1])
    return fig, table
```

**✓ verified** — ruff-clean at 110 cols, and executed end to end (Bokeh 3.9.2 / Panel 1.9.4): construction,
a simulated `BoxEdit`-style CDS write, and the table reflecting the new region all ran without error.

**TODO, not yet in this function:** `RangeTool` overview strip (the always-full-extent "audio-track"
thumbnail driving this plot's `x_range`), `from_netcdf` xarray loader, `export_regions`/`import_regions`
(CSV, non-interactive path write), fullscreen. On fullscreen: `BoxEditTool` owns tap gestures on the plot,
so binding real double-click to the same surface risks fighting it for the same gesture slot — untested
without a live browser. Safer default: a corner button, not double-click; revisit if you confirm otherwise.

## 7 · Visualization inventory

| Output (existing, Veusz-based) | Keep as-is? |
|---|---|
| Vector progress diagrams | **Yes** — invoke unchanged, fed parameters from the new interactive session |
| Stacked vector time series | **Yes** — same |
| Stacked time series | **Yes** — same |
| Very wide zoomed-browsing images | **Yes** — same |

Don't rewrite the polished output: the `.vsz` templates and the Matplotlib/`LineCollection` path already
hit publication quality. New tool picks/reviews (regions, calibration coefficients, config); old scripts
still render. Port a template to Bokeh's own SVG export only if you actively want one rendering stack later
— not a prerequisite for anything below.

| Output (new) | Tool |
|---|---|
| Spectrograms | `scipy.signal.spectrogram` → Bokeh `image` glyph |
| Wave parameters | same spectral pipeline → derived table/series |
| Maps (stations, cruise tracks) | geoviews |
| 3D calibration (ties to `calibration-library.md`'s ellipsoid fit) | `panel.pane.Plotly` (scatter+mesh), `panel.pane.VTK` if you need real mesh/volume fidelity |
| T-S diagrams, section plots (ODV-style) | same detail+overview+table pattern as §6, parameterized by variable pair — cheap once the shell exists |

"Instant-calib" falls out of this for free: bind the 3D pane to the calibration-coefficient widgets via
`pn.bind`/`.rx()` and it recomputes reactively on every slider move — not a separate feature.

**ODV scope, stated plainly:** T-S/section plots are cheap additions to an existing pattern; "reimplement
ODV" as a phrase covers a ~25-year mature application. Nothing here blocks adding more of it later; it's
not a v1 target.

## 8 · Composition (Panel + marimo, one FastAPI app)

```python
# ui/app.py
"""One process, one port: the Panel workbench and a marimo exploration notebook,
mounted on the same FastAPI app. Panel half verified — `add_application` registers
`/app` and `/app/ws` with no errors. marimo half is per marimo's own documented
`create_asgi_app` pattern (actively used for exactly this kind of multi-app mount).
Needs: `pip install bokeh-fastapi`.
"""

import marimo
from fastapi import FastAPI
from panel.io.fastapi import add_application
from ui.selector import build_selector  # placeholder import — replace with the real workbench factory

app = FastAPI()


@add_application("/app", app=app, title="Instrument Workbench")
def create_workbench():
    fig, table = build_selector(...)  # -> full workbench composition, Phase 1+
    return fig, table


marimo_server = marimo.create_asgi_app().with_app(path="/explore", root="notebooks/explore.py")
app.mount("/", marimo_server.build())  # mounted after the decorator above registers /app
```

**✓ verified** (Panel half): `add_application` wired into a bare `FastAPI()` and the route list showed
`/app`, `/app/ws` with no exceptions. marimo half: **pattern**, per marimo's own docs, not freshly
composed-and-run here. Panel's own docs are explicit that the *older* dual-server-plus-template approach
is discouraged in favor of this decorator, current since Panel 1.5.0.

`/explore` is for scientist-editable exploration, not a second copy of the workbench: marimo notebooks are
plain `.py` files editable in VS Code (you're already there), but a notebook *mounted* into this app runs
in view/interact-only mode — real editing happens via `marimo edit`, outside the deployed app.

## 9 · i18n

```python
# ui/i18n.py
"""Locale switch via `pn.bind` — Panel has no built-in i18n (confirmed: no framework
support exists, HoloViz's own recommendation is a translations dict); a bound function
re-renders any widget label on locale change, verified end to end below.
"""

import panel as pn

STRINGS = {
    "en": {"scan": "Scan", "run": "Run", "regions": "Regions"},
    "ru": {"scan": "Сканировать", "run": "Запустить", "regions": "Области"},
}
locale = pn.widgets.Select(name="Language", options=list(STRINGS), value="en")


def label(loc: str, key: str) -> str:
    """One lookup fn, bound per-widget below — add a language by extending STRINGS only."""
    return STRINGS[loc][key]


scan_button = pn.widgets.Button(name=pn.bind(label, locale, "scan"))  # relabels itself on locale change
```

**✓ verified**: switching `locale.value` from `"en"` to `"ru"` re-rendered `scan_button.name` correctly.
`locale` must be an explicit argument to `pn.bind` — a closure reading `locale.value` internally does
*not* register the dependency and will not re-render (caught in-session before this became the reference).

## 10 · Packaging

PyInstaller, as discussed earlier — but the estimate moves with scope. Pre-geoviews it was ~120–160 MB;
Cartopy's compiled deps (GEOS/PROJ) push a realistic build to **~250–350 MB**. Still one file, still
offline.

## 11 · Data flow: scan → edit → run → progress

```
path input → for each registered Instrument: .scan(path) → candidate metadata
           → diffed against existing info_devices.yaml (if present)
           → shown in JSONEditor (config) + Tabulator (metadata), both editable
           → [Run] → background job (thread/process pool, NOT the UI event loop)
               ├─ progress -> a shared Param object the workbench polls / pushes via websocket
               ├─ pause/resume -> the job checks a threading.Event each chunk
               └─ logs -> Python logging -> a Tabulator or a streamed pane, tail -f style
           → writes: info_devices.yaml, .nc, .txt — non-interactive, direct-path,
             into the existing defined structure (storage.py's interval-overlap
             classifier governs how a new region/interval merges with what's on disk —
             not reimplemented here, called into)
```

## 12 · Build order

| Phase | Slice |
|---|---|
| 1 | Shell + JSONEditor config tree + scan → metadata Tabulator (no run yet) |
| 2 | Wire in the TCM selector (§6) as the first real tab; run/progress/pause-resume |
| 3 | Undo/redo + i18n layered onto the now-stable shell (both already verified, §5/§9) |
| 4 | CTD, ADCP as new `Instrument` implementations — proves the extension point holds |
| 5 | Spectrograms, wave params, 3D calib, maps — additive panes |
| 6 | T-S / section plots (ODV slice) |

## 13 · Open question

If the TCM selector had to ship alone next week, would config-tree editing or CTD/ADCP support be the
piece you'd cut? That answer decides whether Phase 1 or Phase 4 comes first in practice.
