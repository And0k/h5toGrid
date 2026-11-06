# ADCP Data Processing utils

Load and prepare acoustic current-profiler data (TRDI ADCP, Nortek Signature,
Aanderaa RDCP) for analysis and plotting. The package is a collection of
device-specific loaders and converters rather than one CLI: pick the module that
matches the instrument and output format.

## When to use it

- TRDI Workhorse/Broadband data processed through vendor tools
  (`automate_winadcp.py`, `call_TRDI_BBSub.py`, `winriver2ttf.py`).
- Nortek Signature text exports converted to gridded datasets
  (`loadNortekSignature_txt.py`).
- Aanderaa RDCP Studio text exports, including magnetic-declination correction
  (`loadRDCP.py`).
- File-name time parsing and Veusz ADCP station plots
  (`fileNameTime.py`, `plotAsVeusz_ADCPst.py`, `RDCP_timings.py`).

## Typical workflow

```text
vendor text/binary
  -> pandas/xarray tables
  -> HDF5/NetCDF/CSV or Surfer-ready 2D arrays
  -> Veusz plots
```

Concretely: load one instrument export, apply timing/magnetic corrections,
optionally resample or bin in time/depth, then save tables or plot them with
the Veusz helpers.

## Key modules

- [`src/adcp/loadNortekSignature_txt.py`](src/adcp/loadNortekSignature_txt.py) —
  Nortek Signature text to `xarray` datasets, with time/depth binning.
- [`src/adcp/loadRDCP.py`](src/adcp/loadRDCP.py) — RDCP Studio text profiles and
  auxiliary sensors, plus magnetic-declination handling.
- [`src/adcp/automate_winadcp.py`](src/adcp/automate_winadcp.py),
  [`src/adcp/call_TRDI_BBSub.py`](src/adcp/call_TRDI_BBSub.py),
  [`src/adcp/winriver2ttf.py`](src/adcp/winriver2ttf.py) — TRDI vendor-tool
  automation and format conversion.
- [`src/adcp/fileNameTime.py`](src/adcp/fileNameTime.py) — time parsing from
  ADCP file names.
- [`src/adcp/plotAsVeusz_ADCPst.py`](src/adcp/plotAsVeusz_ADCPst.py),
  [`src/adcp/RDCP_timings.py`](src/adcp/RDCP_timings.py) — ADCP station plots and
  timing checks.
- [`src/adcp/ADCP_load.py`](src/adcp/ADCP_load.py) — legacy PD0 loader, marked
  as not working; keep only for reference.

## Caveats

Several modules contain cruise-specific paths and were written as interactive
workbench scripts. Read the module header before reuse and adapt input/output
paths; shared timing, filtering, plotting, and HDF5 helpers live in
[`shared/utils`](../../shared/utils/readme.md),
[`shared/hdf5_pandas`](../../shared/hdf5_pandas/readme.md), and
[`shared/veusz_helpers`](../../shared/veusz_helpers/readme.md).
