# CTD Data Processing

Cruise-level CTD processing for Sea&Sun, SAIV, Hydro-Bios MWS, Idronaut, and
Castaway probes, plus conversion of processed CTD data to ODV format. This
package orchestrates the shared HDF5, navigation, gridding, and Veusz libraries;
the numerical CTD pipeline itself is documented in
[`shared/hdf5_pandas`](../../shared/hdf5_pandas/readme.md).

## Two parts

- `src/ctd/` — per-device cruise workflows (`wf_ctd_sst48mc.py`,
  `wf_ctd_saiv.py`, `wf_ctd_mws.py`) driven by a cruise configuration
  (`wf_cfg.py`).
- `src/ctd2odv/` — CTD-to-ODV conversion with probe-name mapping, pressure-loop
  filtering, and calibration handling (`ctd_fun.py`, `ctd_filter.py`).

## Typical workflow

```text
CTD/<probe>/Exported/*.csv
  -> csv2h5 HDF5 store
  -> ctd_calc filtering, derived parameters, run extraction
  -> navigation attached to runs
  -> GPX waypoints, 2D grids, Veusz plots, ODV export
```

The workflow calls, in order, shared operations such as `csv2h5`, `gpx2h5`,
`ctd_calc`, `h5_to_gpx`, `grid2d_vsz`, and `veuszPropagate`.

## Configure a cruise

Edit [`src/ctd/wf_cfg.py`](src/ctd/wf_cfg.py) for each cruise:

- `path_cruise`: cruise directory.
- `path_db`: HDF5 database path derived from the cruise name.
- coordinate bounds and per-device table/folder settings in the `wf_ctd_*.py`
  workflow.

Input CSV layout is device-specific; check the `header` and
`cols_not_save_list` arguments in the workflow before running a new probe type.

## Key modules

- [`src/ctd/wf_cfg.py`](src/ctd/wf_cfg.py) — cruise paths and shared bounds.
- [`src/ctd/wf_ctd_sst48mc.py`](src/ctd/wf_ctd_sst48mc.py),
  [`src/ctd/wf_ctd_saiv.py`](src/ctd/wf_ctd_saiv.py),
  [`src/ctd/wf_ctd_mws.py`](src/ctd/wf_ctd_mws.py) — per-device pipelines.
- [`src/ctd2odv/ctd_fun.py`](src/ctd2odv/ctd_fun.py) — probe mapping, ODV columns,
  MATLAB input, calibration coefficients.
- [`src/ctd2odv/ctd_filter.py`](src/ctd2odv/ctd_filter.py) — pressure-loop
  filtering and profile selection.

## Related packages

- [`shared/hdf5_pandas`](../../shared/hdf5_pandas/readme.md) — CSV/HDF5 I/O and
  run extraction.
- [`shared/data_layout`](../../shared/data_layout/readme.md) — cruise/device
  directory conventions used by CTD workflows.
- [`shared/veusz_helpers`](../../shared/veusz_helpers/readme.md) — Veusz display
  patterns.
