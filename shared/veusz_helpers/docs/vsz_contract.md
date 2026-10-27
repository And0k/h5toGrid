# veusz_helpers contract — how a `*.vsz` stub becomes a picture

Authoritative spec for the Veusz integration layer. Everything here is load-bearing for
Veusz GUI sessions and for cruise-local pattern files. Directory-keyword/navigation
reference: [`common/README.md`](../src/veusz_helpers/common/README.md).

## 1. Execution chain

```text
{yymmdd_HHMM}@{devices}.vsz     449 B stub  (scripts/231229_2201@i91.vsz)
  └─ run_module("vsz_loader", locals())      stub adds parent dir + PYTHONPATH to sys.path
      └─ vsz_loader                          name/dir parsing → db discovery → loader → drawing
          ├─ vsz_names.get_info_from_filename / parse_parents      name & folder syntax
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

Parent **folder** defaults (when the stub name carries no `dt`), `vsz_names.parse_parents`:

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
> note (`parse_parents` catches `NameError`); every name that parsed before parses
> identically now — the regression suite `test_vsz_loader.py` pins the ground truth.

`_raw` anywhere in the path switches the search to raw data (`*.raw.nc`, `*.txt`); otherwise
processed `*.proc*.nc`/`*.proc*.h5` are searched upward from the stub.

## 3. Veusz builtin bridge (`vsz_ctx`) — the only injection point

Veusz injects its command namespace only into the executed `.vsz` globals. Py modules are
**normally imported** and reach builtins through one explicit context:

```python
# vsz_loader (runs in the Veusz env)
vsz_ctx.veusz_bridge(globals())  # captures BUILTINS once, at loader start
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
| (none) | `vsz_drawer_cfg{sfx}`, `vsz_drawer`, `vsz_drawer_2d`, `vsz_draw_init_tcm` — normal imports; Veusz commands reach through `vsz_ctx.VEUSZ_ENV` rebound at module top |

Removed patterns (do not reintroduce): runtime attribute injection
(`module.AddCustom = AddCustom`), bare builtin calls with `# noqa: F821` inside imported
modules. Regression guard: `tests/test_vsz_ctx.py::TestNoBareBuiltinsInPyModules`.

`vsz_drawer_cfg{sfx}` is selected by suffix search in `vsz_loader`: a data-dir override
(`vsz_drawer_cfg{sfx}.py` next to the stub, suffix priority first) is executed exactly once via
`import_file_module_once` under a `_vsz_local_*` alias; otherwise the shared module is imported.
The resolved name is stored in `vsz_ctx.drawer_cfg_module` so `vsz_drawer` re-imports it from the
`sys.modules` cache instead of running the file again. `vsz_drawer` itself is evicted from the
cache before import because its `pg_*` drawing calls live at module top level and must execute
on every load. Inputs
(`cfg`, `ids`, `cus`, `stats`, `device_wind`, `probes`, `time_range`) are published on `vsz_ctx`
before those imports.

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
| `vsz_draw_init_tcm` | processed-TCM drawer init (`cfg.bins` from `{type}_bin{N}s` groups) |
| `vsz_drawer`, `vsz_drawer_2d`, `vsz_drawer_cfg` | Veusz-document layer |

External consumers pinning these names: `oceano/get_datasets` (`vf.*`), `oceano/adcp`
(`sys.path` include), `tcm` build (`spec_common.py` collects the whole `veusz_helpers` tree).

## 7. Drawer settings (`vsz_drawer_cfg` / `vsz_drawer`) — read before editing

`vsz_drawer_cfg` computes shared settings as module globals; `vsz_drawer` imports all of
them (`globals().update(...)`) and builds pages (`pg_vectors`, `pg_1d`, `pg_progress`,
`pg_2d`). Pages render at the bottom runner `if __name__ in ("__main__", "builtins")`.
Edit **settings** in `vsz_drawer_cfg`, **drawing** in `vsz_drawer`; never edit GUI-saved
output documents (they are regenerable).

### 7.1 Inputs available before those imports (published on `vsz_ctx` by the loader)

`cfg`, `ids`, `cus`, `stats`, `device_wind`, `probes`, `time_range` — plus derived
`cfg.disp_time_range` and `cfg.bins` (see §7.2). Drawer modules additionally share:
`disp_dtime_range_s` (displayed range, seconds), `cfg_plot`/`WidthGrade` (§7.3),
`bin_main_vec`/`bin_lite` (§7.4), and per-dataset expressions the loaders created.

### 7.2 `cfg.bins` lifecycle — the bins pipeline (single source of truth for bin use)

`cfg.bins` is `{Veusz prefix: averaging interval [s]}`, ascending, e.g.
`{"": 2, "bin_": 600, "bin2_": 3600, "bin3_": 7200}`. Prefixes only name datasets
(sizes come from the file), but `""` is reserved for a finest bin ≤ 5 s: without such
a high-rate bin there is no `""` key and the finest existing bin takes `"bin_"`, then
`"bin2_"`, `"bin3_"`, … (see `bins_from_sizes`). `bin0name` is the finest *loaded* bin
(first surviving key — `""` only if raw/≤ 5 s data was actually loaded, otherwise
`"bin_"`, …), *not* the raw sampling bin, which may not exist; drawer code branches on
its *value* (`0` → per-device raw tables, `> 0` → combined table) and derives all binned
index ranges from it. `bin_burst_name` is the last key (`binB_` burst bin when bursts
exist, else the coarsest bin):

1. `vsz_draw_init_tcm`: `None` → `bins_from_proc_nc(cfg.db)` (from `{type}_bin{N}s`
   groups) or `DEFAULT_BINS`; then drops bins `>= dtime_range_s / 2`, and uses raw-only
   `{"": 0}` for ranges ≤ 3600 s. Sets `bin0name` (finest) / `bin_burst_name`
    (coarsest), `bins_w` (wave gauges), `b_one_table`, and the `fpix` accessor. It also
    stores the already-extracted `cus.DISPdevice_info` dicts natively as drawer-facing
    `DISPdevices_info` (`{id: {p, b, d, s, c, r, t, T}}`, via `build_disp_devices_info`;
    consumers read `v['p']`/`v['b']`/`v['d']`/`v['s']` and `metadata.device_height_above_bottom(v)`
    — no raw-meta re-extraction, no `meta_devices_all` argument, no array round-trip).
2. `vsz_drawer_cfg`: `pick_vector_bins(cfg.bins, cfg_plot.graph_width_scale,
   disp_dtime_range_s)` → `bin_main_vec` (foreground) + `bin_lite` (background).
   Rule: coarsest bin with ≥ `vector_count_min` (24) main vectors but no denser than
   `vector_density_max` (4/cm); background is the next finer bin (`None` when the main
   bin is already the finest). With `[2, 600, 3600, 7200]`: ~1 d → 3600 + 600 s;
   ~0.5 d → 600 + 2 s.
3. `vsz_drawer.pg_vectors` draws exactly that pair (three layers per probe: lite/main
   of `bin_main_vec`, background of `bin_lite`; wind uses its own `WIND_*` averaging).
   `pg_1d` overlays `bin0name` (detail), `binAB` (intermediate) and `bin2_` (envelope).

To add/change a bin: extend `out.dt_bins` so the file carries the group — drawer pages
follow automatically; retune only `vector_count_min` / `vector_density_max`.

### 7.3 Page-width model (`CfgPlot`) — the graph width scale knob

`graph_width = min(standard 25.6 cm, graph_width_scale * 4e-06 * disp_dtime_range_s)`,
then `graph_width_scale = graph_width / disp_dtime_range_s` (final, cm/s). The
constructor argument is the width knob: raise it for wider graphs at the same range.
`WidthGrades` (`VeryNarrow…VeryWide`) switches titles/units density. Vector-bin choice
reads the **final** scale (§7.2), so configured widths propagate to bin selection.

### 7.4 Main tunables (all in `vsz_drawer_cfg` unless noted)

| Setting | Effect |
|---|---|
| `v_to_graph_h`, `graph_h_default` | velocity→height scale; base row height |
| `axis_min` / `axis_max` (+`VabsWind`) | axis limits; `Vabs` defaults to `v_to_graph_h` |
| `graphs_scale_height` | per-graph height multipliers (velocity rows also × `k_height_vectors`) |
| `k_height_vectors` | vectors-page row compression |
| `cus.DISPscale_vec` | vector length scale (suggested value is printed as `DISPscale_vec_val`) |
| `cus.DISP_vecY0`, `DISP_vecY0_distribute`, `DISP_legY(0dev)` | vector row offsets / device legends |
| `WIND_*` (`WIND_bin_average_s`, `Wind_leg_v`, …) | wind row averaging and legend on shared pages |
| `Progress_*`, `Zabor_*` | progressive-vector diagram labels/scale (see `pg_progress` guard `b_draw_progressive_vector = cfg.bins[cfg.bin0name]`) |
| `pg_1d` pages (in `vsz_drawer`) | `Vabs`, `u;v`, `Vdir`, `t` (+`P` for wave gauges); `zoom=True` builds the long `xLong` pages |

### 7.5 Before-editing checklist

- Drawer modules execute Veusz commands **at import**: they only run bridged (loader) or
  mocked (tests, e.g. `test_vsz_drawer_imports.py`); never import them in plain scripts.
- Every dataset a page references (`{bin}t0st{pid}`, `{bin}Vabs{pid}`, `{bin}Vdir{pid}`,
  `{bin}iu{pid}`, `iu{pid}`, `time_span*`, `DISPtime`, `USEtime_*`, `sl_()` index ranges)
  must be created by the loader/init for **every** used bin — a renamed/added bin needs
  its expressions in `vsz_draw_init_tcm`, not just the drawing call.
- Bin prefixes are positional conventions (`""` finest … last coarsest): keep `cfg.bins`
  ascending; `bin0name`/`bin_burst_name`/2D code index by position.
- Bin-selection regressions live in `tests/test_vector_bins_selection.py` (scale-driven
  pairs incl. the 600 s + raw-2 s wide-graph case); bin discovery in
  `tests/test_bins_from_proc_nc.py`.

## 8. Tests

```powershell
pixi run -e bin-optim-tcm python -m pytest shared/veusz_helpers/tests -q
```

`test_vsz_ctx.py` (bridge, facades, exec-policy invariants), `test_vsz_loader.py` (name syntax,
metadata, loaders), `test_bins_from_proc_nc.py` (`cfg.bins` discovery). GUI verification stays
manual: open a stub from `…\vsz\` and from `…_raw\vsz(range=1D)\`, check the drawing matches the
pattern files in place.
