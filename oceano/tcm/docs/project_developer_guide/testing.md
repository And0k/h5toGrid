# Testing the tcm Suites

Suite layout, marker contract, conftest rules, and the workflow→test map.
Companion pages: [CLI Internals](CLI.md) (pipeline stages under test) ·
[GUI Internals](GUI/_index.md) (GUI behavior under test).

## Suite map

`tests/` mirrors the source tree — directory membership **is** the suite:

| Directory | Package under test | Marker | usul |
|---|---|---|---|
| `tests/` (root) | `tcm` top-level modules | `core` | `test_format.py`, `test_policy.py`, `test_anchors.py`, `test_bursts.py`, `test_csv_columns.py`, `test_search.py`, `test_time_corr.py` |
| `tests/_xr/` | `tcm._xr` + `tcm.processing`/`cli`/`config_yaml` pipeline | `xr` | storage, physical, orchestrator, entry point |
| `tests/_calibration/` | `tcm.calibration` | `calibration` | math kernels + `run` entry point |
| `tests/_tcm_gui/` | `tcm_gui` | `gui` | widgets, sheet, bridges, workflow |

## Markers

Applied automatically by `tests/conftest.py::pytest_collection_modifyitems`
from the test's directory — **per-file suite `pytestmark` is forbidden**
(it drifted: `-m gui` once selected 5 of 33 files). Feature markers stay
manual: `comparison` (cross-pipeline validation), `clipboard` (writes the
real OS clipboard — deselected by default via `addopts = '-m "not clipboard"'`).

```bash
pixi run -e bin-optim-tcm python -m pytest oceano/tcm/tests/_xr/ -q   # fast, no GUI
pixi run -e bin-optim-tcm python -m pytest oceano/tcm/tests -q         # full suite
pixi run -e bin-optim-tcm python -m pytest oceano/tcm/tests -q -m "xr or core"
pixi run -e bin-optim-tcm python -m pytest oceano/tcm/tests -q -m clipboard  # opt-in
```

## Conftest contracts

- **I/O policy isolation** (`_xr/conftest.py`, `_tcm_gui/conftest.py`):
  the `_auto_use_h5_set` autouse fixture sets `policy._io` per test and
  restores the prior value via the ContextVar token on teardown. Resetting
  to a forced value instead leaked `use_h5=False` into later suites and
  broke H5 discovery order-dependently — never do that.
- **Tk session root** (`_tcm_gui/conftest.py::_session_tk_root`): one
  interpreter per session (plus a dummy `Sheet` to bind tksheet images);
  per-test roots `try/except TclError → pytest.skip`. No virtual display —
  GUI tests need a real Tk.
- **Theme restore**: `_restore_theme_globals` snapshots `tcm_gui.theme`
  globals + `TAG_COLORS` (`apply_theme_defaults` mutates in place).
- **Mixin/headless GUI tests**: bind mixin methods onto a `SimpleNamespace`
  (`AppPagesMixin._read_edges_and_burst.__get__(ns)`); fake threads by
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

## Workflow → test map

tcm pipeline stages ([CLI Internals](CLI.md)):
entry/parse → `test_entry_point.py`, `test_cli_args_and_return.py`;
discovery → `test_search.py`, `test_run_pipeline.py`;
CSV correction/columns → `test_csv_columns.py`, `test_format_loaded.py`;
chunked load → `test_estimate_n_chunks.py`, `test_io.py`;
time correction → `test_time_corr.py`, `test_time_ranges_sanitize.py`;
identity core → `test_format.py`; anchors → `test_anchors.py`;
bursts → `test_bursts.py`; config gen/stale → `test_run_yaml.py`,
`test_stale_cfgs.py`, `test_integration.py`; calibration retirement →
`test_calibration_retirement.py`; device sync → `test_config_sync.py`;
policy → `test_policy.py`; IO recovery → `test_recovery.py`,
`test_cli_recovery.py`; coefs → `test_coefs.py`; orchestrator →
`test_run_pipeline.py`;
batch → `test_processing.py::TestLoadBatchReal`;
fast paths → `test_raw_nc_fastpath.py`, `test_overwrite_db.py`;
process/physics → `test_physical_io.py`, `test_comparison_velocity.py`,
`test_filters.py`; storage → `test_storage.py`, `test_storage_nc.py`,
`test_roundtrip.py`, `test_ensure_dim_scales_idempotent.py`,
`test_combine_probes.py`; paths → `test_path_resolution.py`,
`test_pipeline_output.py`; schema → `test_config.py`,
`test_config_store.py`, `test_cfg_dataclasses.py`; progress →
`test_stage_ctx.py`; vsz → `test_vsz_gen.py`; calibration entry →
`_calibration/test_run.py`.

tcm_gui ([GUI Internals](GUI/_index.md)): startup/placement →
`test_window_placement.py`, `test_full_mode.py`, `test_entry_streams.py`;
scan→run→reload → `test_gui_scan_run.py`, `test_reload.py`; pause/log →
`test_log_bridge.py`, `test_progress_bridge.py`, `test_pause_gate.py`; sheet →
`test_sheet.py`, `test_sheet_defaults.py`, `test_dirty_revision.py`,
`test_sheet_patch.py`, `test_sheet_resize.py`;
validations → `test_path_validation.py`; instant-apply →
`test_instant_calib.py`; metadata → `test_metadata_setup_split.py`,
`test_metadata_sheet.py`; undo/popup → `test_sheet_popup_undo.py`;
path field → `test_numbered_dropdown_expand.py`; dates →
`test_sheet_date_display.py`, `test_date_placeholder_edit.py`; hover →
`test_hover_hide.py`; help →
`test_help_parser.py`, `test_help_important_nested_tdd.py`,
`test_f1_status_label.py`; markdown → `test_md_parse.py`,
`test_status_bar.py`; i18n → `test_i18n_fmt.py`; const/theme →
`test_const_meta.py`; about/browser → `test_about_build_meta.py`,
`test_documentation_browser.py`; links → `test_allowed_paths.py`;
clipboard → `test_rtf_clipboard.py`; keyboard →
`test_layout_independent_copy.py`; lazy fill → `test_lazy_fill.py`;
rail → `test_tab_rail_disable.py`; stage tree → `test_stage_tree_contract.py`
(widget contract, plan union, disabled rows, repeated mouse pick),
`test_stage_tree_trigger.py` (rail ∪ Run/Pause hover), `test_stage_tree_follow.py`
(`rec.cfg` follow + editing guard), `test_stage_log_nav.py` (live scroll,
warning cycling, restored replacement), `test_journal.py` (probe spans and
concrete segment ranges); processing plan → `tests/test_plan.py`.

Deliberately untested: `tcm/utils_time.py` legacy helpers.
