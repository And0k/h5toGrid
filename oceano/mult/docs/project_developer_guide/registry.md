# Registry, CTD instrument and composition

The extension point and the app that composes everything above it.

## The extension point

An instrument is **one YAML** in `oceano/mult/conf/instrument/` plus **one class**:

```text
conf/instrument/tcm.yaml  →  _target_: mult.instruments.tcm.TcmInstrument
conf/instrument/ctd.yaml  →  _target_: mult.instruments.ctd.CtdInstrument
```

`mult/instruments/registry.py` globs that directory, and `hydra.utils.instantiate` turns
a config into a live object. The shell asks `registry.available()` and never learns an
instrument's name — adding ADCP support means adding two files and editing nothing else.
That is the whole [extension-point](../reference/decisions.md#ctd-reuses-ctd2odv-imported-lazily) claim, and `test_every_shipped_config_instantiates` is what holds
it up.

Two implementation details worth knowing:

- `instantiate` is imported as `_hydra_instantiate`. A wrapper sharing that name calls
  *itself*, and the failure is a `RecursionError` far from the cause.
- Each instrument's `name` is a **constructor field**. Hydra passes YAML keys as kwargs, so
  a class attribute named `name` makes instantiation fail with "takes no arguments".

## `scan` returns rows *or* a picker — pass both through

`scan(path)` has two legal return shapes, and the app's `scan_ok` branch handles both:

| return | when | app does |
|---|---|---|
| `list[Candidate]` | *path* is the anchor itself (a `_raw` dir or a single data file) | fills the probe table |
| `ScanList` | *path* is a **parent** directory that resolves to `_raw` anchors | shows the anchor picker |

A cruise folder (`…/260711_Pionerskiy@i`) holds `_raw` and no probes of its own, so
composing against it finds nothing. The rule that decides it, and why it is identity rather
than a count, is
[a cruise directory is a parent, even with one anchor](../reference/decisions.md#a-cruise-directory-is-a-parent-even-with-one-anchor);
`scan_probe`'s port of it is on [the scan page](scan.md#parent-directories-and-the-single-anchor-case).

The two rules an instrument must follow are fixed decisions:
[an instrument returns the shell's own rows, and a `ScanList` is a value](../reference/decisions.md#an-instrument-returns-the-shells-own-rows-and-a-scanlist-is-a-value).

The TCM instrument is therefore a pass-through (`return shell.scan(path)`) and nothing else.
Its row type is `mult.shell.Candidate` because the pipeline's scan already returns that.

## CTD: integrated gradually from LPO

The processing already exists in the LPO project (`C:\Work\Python\AB_SIO_RAS\LPO\src\ctd2odv`);
this wraps it rather than writing a second CTD path, and the lazy-import rationale is
[CTD reuses ctd2odv, imported lazily](../reference/decisions.md#ctd-reuses-ctd2odv-imported-lazily).
Which `ctd2odv` entry point answers which need is the
[CTD table in the module map](../reference/module_map.md#ctd-reused-not-reimplemented).

- **`backend()` returns the discovery module** (`ctd2odv.utils.file_utils`) and is the
  single import seam. Resolution order: a normal import first, then the source path named
  by `MULT_LPO_SRC` — opt-in, logged, and **no machine path is hardcoded**
  ([the LPO checkout is opt-in](../reference/decisions.md#the-lpo-checkout-is-opt-in)).
- **A missing backend raises `CtdBackendMissing` with instructions**, not an import
  traceback, and the CTD entry stays in the config group either way
  ([a missing CTD backend explains itself](../reference/decisions.md#a-missing-ctd-backend-explains-itself)).
- **`load` is honestly not implemented.** `load_and_calc` returns a DataFrame plus
  metadata, which still needs the standard-column mapping before it can become the
  time-indexed Dataset the shell plots. `NotYetImplemented` names that step rather than
  guessing at the shape; the scan half of the integration is real and tested.

## Composition

`mult/app.py` composes the workbench; `mult/__main__.py` serves it through marimo:

| Surface | What |
|---|---|
| `notebooks/workbench.py` | the host — marimo runs it, and the workbench is a cell output |
| `notebooks/explore.py` | opened directly with `marimo edit` — scientist-editable prototyping (spectral tuning), not a second workbench |

`build_workbench()` composes the shell from the modules above — instrument picker, data
path, rail, per-probe page, log tail, status line — and **scans nothing at import**: the data
path is the user's choice.

One composition fact the tests pin: **marimo stats its notebook at import.** A missing
`workbench.py` breaks startup, so it ships with the package — it is a runtime input of the
frozen build, not a dev artifact.

## Packaging

`mult/__main__.py` is the launcher for both `python -m mult` and the frozen exe. It spawns
`marimo edit`/`marimo run` on the notebook as a child process of the same interpreter, so
there is no second binary and no reloader to fork a second scan worker.

The build reuses the tcm machinery instead of copying it — the spec helpers, the binary/data
filters and the version-metadata contract are tcm's
([§Сборка дистрибутивов](../../../tcm/docs/project_developer_guide/build_tcm_clc_txt_Ru.md)),
imported by path from `oceano/tcm/scripts/build/spec_common.py`:

```powershell
pixi run -e mult-build build-mult-temp   # build/dist under .pixi/build
```

`scripts/build/mult_workbench.spec` imports `oceano/tcm/scripts/build/spec_common.py` for
the binary/data filters, collects Panel/Bokeh/marimo static assets, and ships the
instrument configs, `str*.yaml` and the notebook as **data**. The `mult-build` feature is
separate so PyInstaller never lands in the run environment.

**Measured: 488 MB**, 6,734 files (46 MB exe + `_internal/`). The old 120–160 MB estimate
predated marimo (135 MB) and Panel (104 MB); the full breakdown is below.

### Traps this build actually hit

Each cost a full ~3-minute freeze, so they are worth writing down. The first two are
`tcm`-spec mechanics and are documented where that spec lives
([§3.3 Структура spec-файла](../../../tcm/docs/project_developer_guide/build_tcm_clc_txt_Ru.md#33-структура-spec-файла)):
`write_meta` writes **module-relative** (pass `out_dir=`, read with `load_meta(SPEC_DIR)`), and
PyInstaller `exec`s the spec, so `__file__` does not exist — `SPECPATH` is the guard tcm's own
specs use. `mult_workbench.spec` reuses both.

The three that are specific to this freeze:

1. **Filters go on the `Analysis` object, not `COLLECT`.** `coll.binaries` does not exist
   in PyInstaller 6 — patch `a.binaries`/`a.datas` before `COLLECT` consumes them.
2. **The frozen layout differs from dev.** Modules land in `_internal/`, so
   `Path(__file__).parents[2] / "notebooks"` resolves *outside* the bundle and marimo
   dies at import (it stats the notebook). `workbench_notebook()` searches both layouts and
   the spec ships every notebook to `_internal/notebooks/`.
3. **The host notebook is a runtime input.** It used to ship by name, which was fine when the
   entry point was `mult.app:app` and the notebook was only a dev artifact. The spec now
   collects `notebooks/*.py` by directory, so a new notebook cannot be left behind — and
   `test_spec_ships_the_data_files_a_frozen_app_needs` pins the rule, not a filename.

Also: shipping the `mult` package as *source data* (the tcm trick) collides with module
collection — `str.yaml` then wants to be both a file and a directory. It is not needed
here, because mult's dependencies are installed and `Analysis` follows them.

### Verified

`pixi run -e mult-build build-mult-temp` completes (46 MB exe + 488 MB `_internal/`), and the
frozen build was served and driven — but that was under the **old** FastAPI host. After the cut
the freeze has to be re-run to re-measure, because dropping `bokeh-fastapi`/`fastapi`/`uvicorn`
removes a chunk of the tree. Rendering itself still wants a real browser — fetching the raw
HTML shows Bokeh's "BokehJS library is missing" fallback string, which is present in the **dev**
server's HTML too, so it says nothing about the freeze.

## Tests

`tests/test_registry.py` and `tests/test_app.py`: config-group discovery,
Hydra instantiation, unknown-instrument errors, TCM scan delegation, the CTD missing-
backend message and the env-var resolution, `load` not-yet-implemented, the data-file and
entry-point contract for the spec, workbench composition, notebook lookup in both layouts, the
launcher, and the guard that the deleted FastAPI host stays deleted.

The TCM scan tests drive the **real** pipeline on a **real** directory tree (a cruise dir
holding `_raw`), not a stub, because the live bug lived in the wiring between the instrument
and the shell rather than in either alone. `_hydra_argv` gives them the same `sys.argv`
reset `Shell.submit` performs — `processing.run` is `@hydra.main`-decorated, so it parses
`sys.argv` itself and pytest's own flags would abort it with `SystemExit: 2`. A test that
stubs the pipeline to avoid that is exactly what hid this bug.


The failures that motivated the default, the log level and the exception bases are decisions, not
registry code: [a fresh session opens on an instrument that works
here](../reference/decisions.md#a-fresh-session-opens-on-an-instrument-that-works-here) and
[an unavailable backend is logged as one line, not a stack
trace](../reference/decisions.md#an-unavailable-backend-is-logged-as-one-line-not-a-stack-trace).
`registry.default_name()` prefers `PREFERRED = "tcm"` when it is registered; `available()` stays
sorted for a deterministic picker, whose first entry is not the right default.

## Session expiry — the problem left with the host

`bokeh_fastapi`'s 300 s session token, and the middleware, notice page and injected `WebSocket`
wrapper that were built against it, are gone with the host that produced the condition — deleted
along with the host, not left behind to rot. The measurement and the lesson (the token lifetime
is a hardcoded constant in `bokeh_fastapi` *and* in Panel's own `pn.serve`, so the panel host
could never have been fixed by configuration) belong to [marimo is the only host, and the panel
host is gone](../reference/decisions.md#marimo-is-the-only-host-and-the-panel-host-is-gone).
marimo has no session token, so the condition cannot arise.
