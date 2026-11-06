# HDF5 / Pandas Storage Helpers

Shared tabular-storage layer for the monorepo: CSV/GPX/binary ingestion into
pandas HDF5 stores, HDF5 append/log management, CTD calculations, and CTD dive
run extraction with navigation attachment.

## Typical workflow

```text
CSV/GPX/binary files
  -> csv2h5 / gpx2h5 / bin2h5
  -> HDF5 store with data + logFiles tables
  -> ctd_calc filtering and derived parameters
  -> logRuns table with navigation attached
```

In runs mode only the `logRuns` table is produced; data tables can be skipped
for traceability-only runs.

## Key modules

- [`src/hdf5_pandas/csv2h5.py`](src/hdf5_pandas/csv2h5.py) — CSV/text ingestion
  with logging, filtering, and incremental updates.
- [`src/hdf5_pandas/gpx2h5.py`](src/hdf5_pandas/gpx2h5.py) — GPX tracks and
  waypoints into HDF5.
- [`src/hdf5_pandas/bin2h5.py`](src/hdf5_pandas/bin2h5.py) — binary-file
  ingestion.
- [`src/hdf5_pandas/h5.py`](src/hdf5_pandas/h5.py) — store initialization,
  appends, log sanitization, table moves, dtype repair.
- [`src/hdf5_pandas/h5_dask_pandas.py`](src/hdf5_pandas/h5_dask_pandas.py) —
  Dask/pandas filtering and CSV export helpers.
- [`src/hdf5_pandas/ctd_calc.py`](src/hdf5_pandas/ctd_calc.py) — CTD pipeline
  entry point, run extraction, bottom filtering, navigation attachment.
- [`src/hdf5_pandas/csv_specific_proc.py`](src/hdf5_pandas/csv_specific_proc.py) —
  device-specific CSV post-processing hooks.
- [`src/hdf5_pandas/h5addCoefs.py`](src/hdf5_pandas/h5addCoefs.py) — coefficient
  handling for HDF5 tables.

## Documentation

- [CTD processing user guide](docs/ctd_processing_user.md) — inputs, run log
  schema, parameters, incremental updates, common issues.
- [CTD processing developer guide](docs/ctd_processing_developer.md) — module
  responsibilities, data flow, run-extraction algorithm, configuration.

## Package

- Source: [`src/hdf5_pandas/`](src/hdf5_pandas/)
- Configuration: [`pyproject.toml`](pyproject.toml)
