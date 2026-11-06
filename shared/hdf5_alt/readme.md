# Coding experiments, including HDF5 Alternative (VAEX)

Experimental VAEX-based alternative to the pandas HDF5 storage layer. It
explores out-of-core CSV/HDF5 conversion and contains older Autofon coordinate
variants. It is not used by current pipelines; use
[`shared/hdf5_pandas`](../hdf5_pandas/readme.md) for production storage.

## Contents

- [`src/hdf5_alt/csv2h5_vaex.py`](src/hdf5_alt/csv2h5_vaex.py),
  [`src/hdf5_alt/csv_to_h5vaex.py`](src/hdf5_alt/csv_to_h5vaex.py),
  [`src/hdf5_alt/csv2h5-.py`](src/hdf5_alt/csv2h5-.py) — VAEX CSV-to-HDF5
  experiments.
- [`src/hdf5_alt/h5tocsv.py`](src/hdf5_alt/h5tocsv.py),
  [`src/hdf5_alt/nmea2h5.py`](src/hdf5_alt/nmea2h5.py) — HDF5-to-CSV and
  NMEA-to-HDF5 helpers reused by some CTD workflows.
- `autofon_coord_*.py` — older Autofon coordinate variants kept for reference.

## Package

- Source: [`src/hdf5_alt/`](src/hdf5_alt/)
- Configuration: [`pyproject.toml`](pyproject.toml)
