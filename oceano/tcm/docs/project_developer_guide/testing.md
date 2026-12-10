# Testing the tcm Suites

Suite layout, marker contract, conftest rules, and per-suite workflow coverage.
Companion pages: [CLI Internals](CLI.md) (pipeline stages under test) ·
[GUI Internals](GUI/_index.md) (GUI behavior under test).

`tests/` mirrors the source tree — directory membership **is** the suite.
Each suite below carries its marker, package under test, typical Windows
`bin-optim-tcm` run time, and workflow coverage; Tk availability and machine
load cause noticeable variance (headless runs skip display tests).

## Test suites

### Core (`tests/`)

**Marker:** `core` · **Typical run:** ~7 s · **Package:** `tcm` top-level modules.

- discovery → `test_search.py` + `meta_finder/tests/test_discovery.py`
- CSV correction/columns → `test_csv_columns.py`
- identity core → `test_format.py`
- anchors → `test_anchors.py`
- bursts → `test_bursts.py`
- time correction → `test_time_corr.py`
- policy → `test_policy.py`
- IO recovery → `test_recovery.py`, `test_cli_recovery.py`
- processing plan → `test_plan.py`

### Pipeline (`tests/_xr/`)

**Marker:** `xr` · **Typical run:** ~55 s · **Package:** `tcm._xr` +
`tcm.processing`/`cli`/`config_yaml` pipeline.

- entry/parse → `test_entry_point.py`, `test_cli_args_and_return.py`
- discovery + orchestrator → `test_run_pipeline.py`
- CSV correction/columns → `shared/csv_io/tests` + `test_tcm_instrument_loaders.py` (TCM instrument spec)
- chunked load → `test_estimate_n_chunks.py`, `test_io.py`
- time correction → `test_time_ranges_sanitize.py`
- config gen/stale → `test_run_yaml.py`, `test_stale_cfgs.py`, `test_integration.py`
- calibration retirement → `test_calibration_retirement.py`
- device sync → `test_config_sync.py`
- coefs → `test_coefs.py`
- batch → `test_processing.py::TestLoadBatchReal`
- fast paths → `test_raw_nc_fastpath.py`, `test_overwrite_db.py`
- process/physics → `test_physical_io.py`, `test_comparison_velocity.py`, `test_filters.py`
- storage → `test_storage.py`, `test_storage_nc.py`, `test_roundtrip.py`,
  `test_ensure_dim_scales_idempotent.py`, `test_combine_probes.py`
- paths → `test_path_resolution.py`, `test_pipeline_output.py`
- schema → `test_config.py`, `test_config_store.py`, `test_cfg_dataclasses.py`
- progress → `test_stage_ctx.py`
- vsz → `test_vsz_gen.py`

### Calibration (`tests/_calibration/`)

**Marker:** `calibration` · **Typical run:** ~80 s · **Package:** `tcm.calibration`.

- calibration entry → `test_run.py`

### GUI (`tests/_tcm_gui/`)

**Marker:** `gui` · **Typical run:** ~75 s · **Package:** `tcm_gui`.
Behavior reference: [GUI Internals](GUI/_index.md).

- startup/placement → `test_window_placement.py`, `test_full_mode.py`, `test_entry_streams.py`
- scan→run→reload → `test_gui_scan_run.py`, `test_reload.py`
- pause/log → `test_log_bridge.py`, `test_progress_bridge.py`, `test_pause_gate.py`
- sheet → `test_sheet.py`, `test_sheet_defaults.py`, `test_dirty_revision.py`,
  `test_sheet_patch.py`, `test_sheet_resize.py`
- validations → `test_path_validation.py`
- instant-apply → `test_instant_calib.py` (pure trigger state), `test_sheet_instant_apply.py` (real sheet/App add semantics, tint, dirty state, dates)
- metadata → `test_metadata_setup_split.py`, `test_metadata_sheet.py`
- undo/popup → `test_sheet_popup_undo.py`
- path field → `test_numbered_dropdown_expand.py`, `test_path_field_paste.py` (paste cases are `clipboard`-marked), `test_path_field_keys.py` (Delete/Ctrl+X open the Entry instead of mutating the cell)
- dates → `test_sheet_date_display.py`, `test_date_placeholder_edit.py`
- hover → `test_hover_hide.py`
- help → `test_help_parser.py`, `test_help_important_nested_tdd.py`, `test_f1_status_label.py`
- markdown → `test_md_parse.py`, `test_status_bar.py`
- i18n → `test_i18n_fmt.py`
- const/theme → `test_const_meta.py`
- about/browser → `test_about_build_meta.py`, `test_documentation_browser.py`
- links → `test_allowed_paths.py`
- clipboard → `test_rtf_clipboard.py`, plus the marked paste/`<<Copy>>` cases in
  `test_path_field_paste.py`, `test_placeholder_write_untrack.py`, `test_layout_independent_copy.py`
- keyboard → `test_layout_independent_copy.py`
- lazy fill → `test_lazy_fill.py`
- rail → `test_tab_rail_disable.py`
- stage tree → `test_stage_tree_contract.py` (widget contract, plan union, disabled rows,
  repeated mouse pick), `test_stage_tree_trigger.py` (rail ∪ Run/Pause hover),
  `test_stage_tree_follow.py` (`rec.cfg` follow + editing guard),
  `test_stage_log_nav.py` (live scroll, warning cycling, restored replacement),
  `test_journal.py` (probe spans and concrete segment ranges)

## Test selection

Suite markers are applied automatically by
`tests/conftest.py::pytest_collection_modifyitems` from the test's directory —
**per-file suite `pytestmark` is forbidden** (it drifted: `-m gui` once selected
5 of 33 files). Feature markers stay manual: `comparison` (cross-pipeline
validation) and `clipboard` (reads/writes the real OS clipboard). `addopts`
deselects `clipboard` by default and enables `--strict-markers`, so a typo or an
unregistered marker is a collection error instead of silently running.

**Clipboard rule:** any test that calls Tk `clipboard_clear`/`clipboard_append`/
`clipboard_get`, `win32clipboard`, or `copy_rich` must carry
`@pytest.mark.clipboard` on the test itself. This includes indirect writes such
as `MT.ctrl_v()` and `<<Copy>>` dispatched to an Entry. Do not mark pure
builder/parser tests that never touch the OS clipboard: the marker's meaning is
"this test changes the user's clipboard", not "this file mentions clipboard".
Current opt-in tests live in `test_rtf_clipboard.py`, `test_path_field_paste.py`,
`test_placeholder_write_untrack.py` (paste-tint test) and
`test_layout_independent_copy.py` (Entry `<<Copy>>` test).

Suite selectors use the markers named in [Test suites](#test-suites):

```bash
# Disjoint suite markers (directory-derived; each test has exactly one suite):
pixi run -e bin-optim-tcm python -m pytest oceano/tcm/tests -m "core and not clipboard" -q
pixi run -e bin-optim-tcm python -m pytest oceano/tcm/tests -m "xr and not clipboard" -q
pixi run -e bin-optim-tcm python -m pytest oceano/tcm/tests -m "calibration and not clipboard" -q
pixi run -e bin-optim-tcm python -m pytest oceano/tcm/tests -m "gui and not clipboard" -q
pixi run -e bin-optim-tcm python -m pytest oceano/tcm/tests -m "not clipboard and not gui" -q   # no Tk windows
pixi run -e bin-optim-tcm python -m pytest oceano/tcm/tests -q   # full except clipboard, ~3.2-3.7 min
pixi run -e bin-optim-tcm python -m pytest oceano/tcm/tests -q -m clipboard   # opt-in, OS clipboard
```

For a focused change, select the owning suite (or file) instead of running the
whole tree: `-m "xr and not clipboard"` for pipeline math, `-m "gui_sheet and
not clipboard"` for sheet/metadata, and the explicit `-m clipboard` only when
the change itself is clipboard-related.

GUI subgroup markers are derived from filenames in
`_tcm_gui/conftest.py::_GUI_GROUP_MARKERS`: `gui_workflow`, `gui_sheet`,
`gui_docs`, `gui_window`, with `gui_other` as the fallback. They partition the
GUI suite (each test gets exactly one), so the parts can be run independently
(each invocation includes its own Tk session startup; the `clipboard` tests in
`gui_sheet` stay opt-in):

| Marker | Tests | Typical run |
|---|---|---|
| `gui_workflow` | scan/run/reload/stage/log workflow | ~21 s |
| `gui_sheet` | sheet/metadata/path editing | ~39 s |
| `gui_docs` | help/markdown/status/docs | ~13 s |
| `gui_window` | window/close/full-mode | ~18 s |

```bash
pixi run -e bin-optim-tcm python -m pytest oceano/tcm/tests/_tcm_gui -m "gui_workflow and not clipboard" -q
pixi run -e bin-optim-tcm python -m pytest oceano/tcm/tests/_tcm_gui -m "gui_sheet and not clipboard" -q
pixi run -e bin-optim-tcm python -m pytest oceano/tcm/tests/_tcm_gui -m "gui_docs and not clipboard" -q
pixi run -e bin-optim-tcm python -m pytest oceano/tcm/tests/_tcm_gui -m "gui_window and not clipboard" -q
```

### Lightweight (noh5) run

`noh5-tcm-gui` carries the `test` feature but deliberately omits `h5py`,
`h5netcdf`, and `scipy` — the same optional stack the noh5 distribution does
not need. The root conftest's `collect_ignore_glob` skips H5/NC-only modules
and the whole `_calibration` suite, while mixed modules gate individual tests
on `H5_AVAILABLE` / `NC4_AVAILABLE`:

```bash
pixi run -e noh5-tcm-gui python -m pytest oceano/tcm/tests -q
```

Expected result: core, CSV/TSV, GUI, and schema/path tests pass; HDF5/NC and
calibration tests are reported as skipped. Add `h5py`/`scipy` only when
running those suites — they are not distribution dependencies.

## Conftest contracts

- **I/O policy isolation** (`_xr/conftest.py`, `_tcm_gui/conftest.py`):
  the `_auto_use_h5_set` autouse fixture sets `policy._io` per test and
  restores the prior value via the ContextVar token on teardown. Resetting
  to a forced value instead leaked `use_h5=False` into later suites and
  broke H5 discovery order-dependently — never do that.
- **GC policy**: `_auto_use_h5_set` no longer calls `gc.collect()` (it cost
  ~3x runtime); HDF5 handles are released by their owners. Full suites stay
  green without it.
- **GUI subgroup markers** (`_tcm_gui/conftest.py::_GUI_GROUP_MARKERS`):
  filename patterns assign exactly one of `gui_workflow` / `gui_sheet` /
  `gui_docs` / `gui_window`; unknown files fall back to `gui_other`. Add new
  files to the mapping instead of per-file `pytestmark`.
- **Tk session root** (`_tcm_gui/conftest.py::_session_tk_root`): one
  interpreter per session (plus a dummy `Sheet` to bind tksheet images);
  per-test roots `try/except TclError → pytest.skip`. No virtual display —
  GUI tests need a real Tk.
- **Theme restore**: `_restore_theme_globals` snapshots `tcm_gui.theme`
  globals + `TAG_COLORS` (`apply_theme_defaults` mutates in place).
- **Mixin/headless GUI tests**: bind mixin methods onto a `SimpleNamespace`
  (`AppPagesMixin._lazy_fill_for_stem.__get__(ns)`); fake threads by
  monkeypatching `threading.Thread` with a synchronous `start()`; fake
  `sheet`/`MT` with attribute recorders (`test_sheet_resize.py`,
  `test_lazy_fill.py`, `test_log_bridge.py`).
- **No `caplog` across a Hydra boundary**: `@hydra.main` reconfigures
  logging (`dictConfig`), detaching pytest's capture handler — assert
  behavior (return values, files), not log text, for `call_in_raw_dir` runs.
- **ConfigStore coexistence**: processing owns the `base` group nodes;
  calibration registers `calib` names only (`tcm/calibration/run.py`) —
  same-name registration clobbers the global store and breaks every later
  compose in the session (`Key 'dt_bins' not in 'ConfigOutCalib'`).
- **Simulating a missing optional dependency**: hiding `sys.modules`
  alone is order-dependent (an earlier import leaves the package attribute
  set and `from pkg import sub` succeeds). Delete the package attribute
  too — see `test_bursts._hide_submodule`.
- **Optional suites** (root `conftest.py`): `collect_ignore_glob` skips
  H5/NC-only modules when `h5py`/`h5netcdf` are absent and `_calibration`
  when `scipy` is absent; mixed modules use `H5_AVAILABLE`/`NC4_AVAILABLE`
  skip marks instead of importing the optional package unconditionally.

## Data policy

- Synthetic data in `tmp_path` only; no committed `.nc`/`.h5`/`.yaml`
  fixtures. Real-data tests (`test_e2e_real_data.py`, one dim-scales test)
  `pytest.skip` when the file is absent.
- CSV recipe for the real loader: 3 header rows + single-letter date cols
  + integer ADC counts (see `TestLoadBatchReal._csv`). Single-header
  `yyyy,…` files mis-detect and yield `NaT`.
- `call_in_raw_dir` tests: `monkeypatch.chdir` + `monkeypatch.setattr(sys,
  "argv", …)` (GUI-worker isolation pattern).

## Naming

Module-mirroring names where the unit is one module (`test_storage_nc.py`,
`test_config_sync.py`, `test_sheet_resize.py`); feature names for
cross-cutting behavior (`test_overwrite_db.py`, `test_log_bridge.py`,
`test_lazy_fill.py`). No test file may exceed 1500 lines
(`test_gui_actions.py` was split into `test_gui_scan_run.py` /
`test_log_bridge.py` / `test_rtf_clipboard.py`).

## Deliberately untested

`tcm/utils_time.py` legacy helpers.
