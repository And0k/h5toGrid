# Module map

Every workbench module and the `tcm` entry point it calls. If a row has no `tcm` call, the module is
pure UI state or composition and is marked as such.

## Built

| Module | Calls into `tcm` / siblings |
|---|---|
| `mult/calib_pane.py` | `calib_fit.fit` (the pipeline's `calibrate_pipeline`) and `tcm.calibration.filtering.despike_channels` via `calib_fit`; `channel_data` for the drawn cloud |
| `mult/tab_bar.py` | none — the pane *set* is pure; construction is `pn.Tabs` over what the app composes |
| `mult/preview_plot.py` | none — takes a `PreviewResult` and draws it; loads, fits and writes nothing |
| `mult/lab.py` | `tcm.incl_calc.coefs.get_coefs_from_cfg` (coefficients only — it owns no compute of its own) |
| `mult/preview.py` | `tcm._xr.io.load_raw`, `tcm.processing._load_raw_nc_if_covered`, `tcm.format.pcid_to_raw_name`, `tcm._xr.coefs.prepare_coefs`, `tcm._xr.physical.process`, `tcm._xr.physical.add_vabs_vdir`, `csv_io.time_corr.sanitize_time_ranges` |
| `mult/selector.py` | `csv_io.time_corr.sanitize_time_ranges`; Panel/Bokeh inside `build_selector` only |
| `mult/filter_panel.py` | `tcm.calibration.filtering.despike_channels`; patches shaped for `tcm.config_yaml.update_run_yaml` |
| `mult/calib_state.py` | `tcm._xr.coefs.get_coef_zeroing_matrix`, `tcm.incl_calc.coefs.get_coef_azimuth_shift`; window triggers go to `prepare_coefs` via `mult.preview.recompute` |
| `mult/calib_fit.py` | `tcm.h5inclinometer_coef.channel_cols`, `tcm.calibration.filtering.despike_channels`, `tcm.calibration.pipeline.calibrate_pipeline` + `PipelineConfig`; promotion through `tcm.config_yaml.update_coefs_in_run_yaml` |
| `mult/shell.py` | `tcm.cli.call_in_raw_dir` → `tcm.processing.run` (scan with `control.execution.return_=CFG_FROM_ARGS`), `tcm.paths.find_dir_raw_absolute`, `tcm.config.Return`; worker state from `tcm_gui.runtime.Runtime` + `tcm_gui.progress_bridge` |
| `mult/views.py` | Panel widgets only; state comes from `mult.shell`; the 300 ms tick drains results, progress and the log (rendering lives in `mult.log_view`), and installs the shared `tcm_gui.log_bridge.QueueHandler` |
| `mult/log_view.py` | palette from `tcm_gui.theme.TAG_COLORS`/`FUNC_COLOR`, path detection from `tcm_gui._allowed_paths`; records come through the shared `QueueHandler` (no `tcm` call) |
| `mult/status_bar.py` | `tcm_gui.theme.TAG_COLORS` only (no `tcm` call) |
| `mult/config_tree.py` | `tcm_gui.cli_cfg.default_for_path` + `CFG_DEFAULTS`, `tcm_gui._cell_spec.any2str/as_date`, `tcm_gui._help.help_for_path`/`section_body_short`; panel imported inside the builder |
| `mult/metadata.py` | `tcm._meta_pairs.PAIRS`/`to_storage`/`EXAMPLES`; `meta_finder.io_info_files.read_metadata_file`/`write_metadata_file` + `meta_finder.create_info_files._merge_device_metadata`; panel imported inside the builder |
| `mult/run_lifecycle.py` | `tcm.config_yaml.update_run_yaml`/`_deep_merge`, `tcm.format.stem_to_pcid`/`to_pcid_from_name`; the reload merge is ported (the Tk source imports `tksheet`) |
| `mult/stage_view.py` | `tcm_gui.theme.TAG_COLORS`, `tcm_gui.journal.ProbeState`, `tcm.stage_ctx`; records dispatched via `functools.singledispatch` |
| `mult/path_bar.py` | pure helpers + `panel.widgets.FileSelector` (no `tcm` call) |
| `mult/scan_probe.py` | `data_layout.archive_paths.split_archive_path`, `tcm.anchors.collect_anchors` |
| `mult/tabs.py` | no `tcm` call — pure row state |
| `mult/i18n.py` | `tcm_gui/str{,_ru}.yaml` chrome overlaid with `mult/src/mult/str{,_ru}.yaml`; `tcm_gui._i18n.resolve_lang` for detection; `Loc` is the locale handle a builder receives instead of a language |
| `mult/instruments/registry.py` | `Instrument` Protocol; Hydra `_target_` over `conf/instrument/*.yaml` — no second plugin system |
| `mult/instruments/tcm.py` | scan via `mult.shell.scan` (the pipeline's own `CFG_FROM_ARGS`) |
| `mult/instruments/ctd.py` | **lazy** import of `ctd2odv.utils.file_utils`; `MULT_LPO_SRC` opt-in path (see below) |
| `mult/app.py` | composes the workbench only — the host is `notebooks/workbench.py` (no `tcm` call) |

## CTD: reused, not reimplemented

The CTD processing implementation already exists in the LPO project
(`C:\Work\Python\AB_SIO_RAS\LPO\src\ctd2odv`). The workbench wraps it rather than writing a second
CTD path:

| Need | `ctd2odv` entry point |
|---|---|
| scan / candidate files | `ctd2odv.utils.file_utils.files_in_dir` with `possible_data_ext` |
| metadata files | `ctd2odv.utils.file_utils.search_meta` |
| process one cast | `ctd2odv.ctd_fun.load_and_calc` (per-format loaders + `corr_*`) |
| standard column set | `ctd2odv.ctd_fun.to_standard_format` |
| pressure-loop filtering | `ctd2odv.ctd_filter.process_ctd_profiles`, `clean_ctd` |
| write | `ctd2odv.utils.file_utils.to_netcdf` |

The import is lazy and opt-in, so the TCM lab stays usable without the LPO checkout, and a
missing CTD dependency degrades to a clear message rather than breaking the workbench:
[§CTD reuses ctd2odv, imported lazily](decisions.md#ctd-reuses-ctd2odv-imported-lazily),
[§The LPO checkout is opt-in](decisions.md#the-lpo-checkout-is-opt-in),
[§A missing CTD backend explains itself](decisions.md#a-missing-ctd-backend-explains-itself).
Integration is gradual — scan and metadata first, panes later.
