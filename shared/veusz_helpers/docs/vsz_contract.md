# veusz_helpers contract — how a `*.vsz` stub becomes a picture

Authoritative spec for the Veusz integration layer. Everything here is load-bearing for
Veusz GUI sessions and for cruise-local pattern files. Directory-keyword/navigation
reference: [`common/README.md`](../src/veusz_helpers/common/README.md).

## 1. Execution chain

```text
{yymmdd_HHMM}@{devices}.vsz     449 B stub  (scripts/231229_2201@i91.vsz)
  └─ run_module("vsz_loader", locals())      stub adds parent dir + PYTHONPATH to sys.path
      └─ vsz_loader                          name/dir parsing → db discovery → loader → drawing
          ├─ vsz_names.get_info_from_filename / parse_dir_name      name & folder syntax
          ├─ vsz_load.veusz_load_*            data → Veusz datasets (via ctx bridge)
          └─ drawer chain (see §5)            datasets → graphs
```

Stubs are disposable: saving a loaded file in the Veusz GUI **replaces the stub with the
executed commands**. `tcm` regenerates missing stubs (`out.vsz_targets`), never overwriting
GUI-saved (large) ones.

## 2. Name syntax (single source: `vsz_names`)

`{t_start or dt_to_last}{dt}[d{decimation}][@{type}{model}{number},…][descr].vsz`

| Part | Example | Meaning |
|---|---|---|
| `t_start` | `260711_1346` | load-window start (`YYMMDD_HHMM`) |
| `..-..` | `260711_0000-20_2359` | end datetime (skipped parts default to start / `00`) |
| `dt_to_last` | `3h_to_last` | window ending at last record in db |
| `dt` | `dt=1h`, `_2h`, `, 30m` | window duration |
| `d{N}` | `…d8@i67` | **slicing stride** for `ImportFile*` (≤500k points per dataset) |
| `@devices` | `@i67,90`, `@i_p05`, `@i3-7` | probes (zero-padded for `i`/`w`/`tr` when < 2 digits) |
| `descr` | `…@i67-diag` | free description (not identity) |

Parent **folder** defaults (when the stub name carries no `dt`), `vsz_names.parse_dir_name`:

| Folder | Effect |
|---|---|
| `vsz` / `..vsz` | data files are on the stub's own level / N levels up |
| `vsz(dir=…)`, `vsz({dir})` | data live in that sibling directory |
| `vsz(range=1D)` | default load window `dt=1D` around the stub's date |
| `vsz(range=full)` | no window → whole file; unparseable dir info is ignored (never fatal) |

Folder parsing tolerance (changed, see below): only the duration part of a folder name is used.
A stub like `260711_1200@i67.vsz` inside `vsz(range=1D)` gets its 1D window from the folder;
a stub inside `vsz(range=full)` loads the whole file (`d{N}` stride still comes from the
stub's own name, e.g. `260711_1346d8@i67.vsz`).

> **Before the `vsz_names` refactor** only folders whose normalized name matched the
> stub-name regex worked: `vsz`, `..vsz`, `vsz(txt)`, `vsz(txt, range=12h)`, `vsz(range=1D)`.
> Any other `range=`/`dir=` payload raised `NameError` from `get_info_from_filename` and
> **killed the whole load**: `vsz(range=full)` (→ `dt=full`) and `vsz(dir=text_output)`
> (→ `dir=text_output`) never worked. Unparseable folder info is now ignored with a printed
> note (`parse_dir_name` catches `NameError`); every name that parsed before parses
> identically now — the regression suite `test_vsz_loader.py` pins the ground truth.

`_raw` anywhere in the path switches the search to raw data (`*.raw.nc`, `*.txt`); otherwise
processed `*.proc*.nc`/`*.proc*.h5` are searched upward from the stub.

## 3. Veusz builtin bridge (`vsz_ctx`) — the only injection point

Veusz injects its command namespace only into the executed `.vsz` globals. Py modules are
**normally imported** and reach builtins through one explicit context:

```python
# vsz_loader (runs in the Veusz env)
vsz_ctx.veusz_bridge(globals())     # captures BUILTINS once, at loader start
```

| Layer | Builtin access | Note |
|---|---|---|
| Loaders (`vsz_load/*`) | `ctx.SetDataExpression(…)` | imported **before** the bridge → lazy module-`__getattr__` |
| Drawer/cfg modules | module-top rebinding `Set = ctx.Set` **or** `ctx.*` | may only import after the bridge |
| `vsz_loader` itself | bare builtins (`AddCustom`) | it *is* the document globals |
| GUI-saved `~drawer@*.vsz` | bare builtins | Veusz-native documents |

`BUILTINS`: `AddCustom`, `ImportFileCSV`, `ImportFileHDF5`, `ImportString`, `ImportString2D`,
`SetData`, `SetData2DExpression`, `SetDataExpression`, `TagDatasets`.
Missing builtins warn (older Veusz) instead of raising; an unbridged access raises
`AttributeError` with the fix hint. Custom Definitions (`cus = vsz_ctx.Custom()`) also go
through `ctx.AddCustom` — `add_later()/add_postponed()` defer values that depend on later state.

## 4. Exec policy

| May be exec'd | Must be imported |
|---|---|
| `~drawer@{pid}.vsz`, `~drawer@{model}*.vsz` (GUI documents) — `vsz_loader.exec_document()` | `vsz_load`, `vsz_func`, `vsz_names`, `metadata`, `vsz_ctx` |
| `vsz_drawer_cfg{sfx}` / `vsz_drawer` / `vsz_draw_init_tcm` (`exec_module_into_globals`) — document layer: bodies execute Veusz commands | everything else in `common/` |

Removed patterns (do not reintroduce): runtime attribute injection
(`module.AddCustom = AddCustom`), bare builtin calls with `# noqa: F821` inside imported
modules. Regression guard: `tests/test_vsz_ctx.py::TestNoBareBuiltinsInPyModules`.

**Follow-up (not yet done)**: convert `vsz_drawer.py` / `vsz_drawer_2d.py` / `vsz_drawer_cfg.py`
into normal imports with a `run(ctx)` entry (mechanical `ctx.`-prefix rewrite of ~1500 call
sites + module-top rebinding), then drop their exec path. Until then their
`exec_module_into_globals` calls stay under the contract above.

## 5. Drawer chain and pattern files

1. `~drawer@{pid}.vsz` in the stub's directory — per-probe override (its model is consumed).
2. `~drawer@{model}*.vsz` — per-model override (`i`, `p`, `i_diagnostics`, …); retried up to
   3× on `ConnectionResetError` (Veusz remote-command flakiness).
3. `vsz_drawer_cfg{sfx}` (suffix search: `@…` from the stub name, then bare) + `vsz_drawer`
   (default drawers `pg_1d`/`pg_2d`/`pg_progress`).

Pattern documents may reference, at exec time, loader globals plus: `vf.*` (`vsz_func`
facade), `ctx`-bridged builtins, custom definitions (`DISPtime`, `USEtime_*`, `DISPinfo__`,
`fDisp_date_u`, `sl_`), and data expressions created by loaders. Nothing beyond that list is
part of the contract.

## 6. Module map (flat names are canonical)

Veusz loads these modules **flat** (stub puts the data dir + `common/` on `sys.path`); tests and
the frozen `tcm` build import them as `veusz_helpers.common.<name>`. `common/__init__.py`
keeps exactly **one** instance per module (no duplicated bridge state, single `NaT` object)
with two tiers:

- **Light** (eager flat-alias): `vsz_ctx`, `vsz_names`, `vsz_func`, `metadata` — no h5py.
  This is the whole tcm noh5 chain: `tcm/metadata.py` → `common.metadata` (import analysis —
  the *only* tcm/tcm_gui import from veusz_helpers); `h5py` must never even be attempted.
- **Heavy** (flat-alias on first access via `common.__getattr__`): `vsz_load`, `vsz_loader`,
  `vsz_draw_init_tcm` → pull `h5py`. Veusz-side by design: in noh5 envs they fail with an
  `ImportError` naming h5py — **not** adapted to run without it (pinned by
  `tests/test_noh5_chain.py`).

| Module | Role |
|---|---|
| `vsz_loader` | orchestrator: name parse, db discovery, loader/drawer dispatch |
| `vsz_names` | stub/folder name syntax, `re_dt`, `add_months` |
| `vsz_ctx` | Veusz bridge, `BUILTINS`, `Custom`, `NaT` |
| `vsz_func/` | facade package: `misc`, `dt`, `colors`, `num`, `filt`, `save`, `sea` |
| `vsz_load/` | facade package: `core`, `tcm`, `meteo`, `other` (was `vsz_add_data.py`) |
| `vsz_draw_init_tcm` | processed-TCM drawer init (`use_bins` from `{type}_bin{N}s` groups) |
| `vsz_drawer`, `vsz_drawer_2d`, `vsz_drawer_cfg` | Veusz-document layer |

External consumers pinning these names: `oceano/get_datasets` (`vf.*`), `oceano/adcp`
(`sys.path` include), `tcm` build (`spec_common.py` collects the whole `veusz_helpers` tree).

## 7. Tests

```powershell
pixi run -e bin-optim-tcm python -m pytest shared/veusz_helpers/tests -q
```

`test_vsz_ctx.py` (bridge, facades, exec-policy invariants), `test_vsz_loader.py` (name syntax,
metadata, loaders), `test_bins_from_proc_nc.py` (`use_bins` discovery). GUI verification stays
manual: open a stub from `…\vsz\` and from `…_raw\vsz(range=1D)\`, check the drawing matches the
pattern files in place.

