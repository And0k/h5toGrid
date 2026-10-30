# Testing the meta_finder Suites

Run meta_finder tests from the repository root:

```powershell
pixi run -e default python -m pytest oceano/meta_finder/tests -q
```

Targeted binary coverage lives in:

- `test_binary_processor_nc.py` — NC categories, CF time edges, coef dates, and
  NC-over-H5 priority using synthetic h5py files.
- `test_binary_processor_h5py.py` — HDF5 classification, compound tables, and
  the legacy PyTables fallback.
- `test_binary_processor_timestamps.py` — legacy magnitude rules, CF UTC basis,
  MATLAB serial dates, and `datetime64` handling.

Use temporary synthetic fixtures rather than production data files. The shared
`tests/binary_fixtures.py` builders write h5py compound tables, CF time groups,
coef metadata, and legacy PyTables tables; the `binary_files` fixture exposes
them to tests. Test names describe the covered behavior; assertions carry the
expected values in their messages. Migrated legacy HDF5 tests exercise the
current `binary_processor` API and the optional PyTables fallback rather than
the removed `use_hdf5_fallback` switch.

## Oracle ranking

When a test disagrees with the implementation, the contract wins in this order:
`binary_functionality.md`, then the `to_datetime_str` docstring/contract in
`binary_processor/timestamps.py`, then `shared/data_layout/docs/layout.md`.
Change the test only when the code matches the contract; otherwise file the
deviation as a product bug and fix the code.

## External-data quarantine

Tests needing datasets absent from a clean machine (for example
`D:/WorkData/BalticSea`) must `pytest.skip` with the missing path in the reason
and point at their synthetic replacement in `test_binary_processor_*.py`.
Quarantined tests keep their assertions so they still verify behavior wherever
the dataset exists.
