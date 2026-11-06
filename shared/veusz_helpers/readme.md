# Veusz Helpers

Turn tiny `.vsz` stub files into complete Veusz plots. A stub encodes the wanted
time range and device IDs in its file name; the loader finds the matching data
files, loads the right slices, and applies shared drawing patterns. Cruise-local
pattern overrides stay possible without forking the shared code.

## Minimal use

1. Copy [`scripts/231229_2201@i91.vsz`](scripts/231229_2201@i91.vsz) next to the
   data.
2. Rename it to `{yymmdd_HHMM}@{device_ids}.vsz`, for example
   `260711_1346d8@i67.vsz`.
3. Open it in Veusz.

The stub adds its directory to `sys.path`, runs `vsz_loader`, parses the file
and parent-folder names, discovers HDF5/CSV/NetCDF data, and draws graphs
through the shared drawer chain.

## Name and folder syntax

- Time window: `260711_1346`, ranges such as `260711_0000-20_2359`, durations
  such as `dt=1h`, slicing stride such as `d8`.
- Devices: `@i67,90`, ranges such as `@ib27-30`, grouped selections with `;`.
- Folders: `vsz`, `..vsz`, `vsz(dir=...)`, `vsz(range=1D)`, `vsz(range=full)`,
  and `_raw` for raw-data search.

Full syntax and edge cases are specified in
[Veusz contract](docs/vsz_contract.md) and the loader guide at
[`src/veusz_helpers/common/README.md`](src/veusz_helpers/common/README.md).

## Architecture

- `common/vsz_loader.py` — orchestrator: name parsing, database discovery,
  loader/drawer dispatch.
- `common/vsz_names.py` — stub and folder-name syntax.
- `common/vsz_ctx.py` — Veusz builtin bridge and shared execution context.
- `common/vsz_load/` — data loaders for TCM, meteo, CTD, and other sources.
- `common/vsz_func/` — plotting helper facade.
- `common/vsz_drawer*.py`, `common/vsz_drawer_cfg*.py` — shared drawing pages
  and settings.
- `veuszPropagate.py` — propagate display patterns across Veusz files.

Drawer modules execute Veusz commands at import time: run them bridged through
the loader or mocked in tests, never as plain scripts.

## Documentation and tests

- [Veusz contract](docs/vsz_contract.md)
- [Loader usage and directory keywords](src/veusz_helpers/common/README.md)
- Tests: [`tests/`](tests/)

## Package

- Source: [`src/veusz_helpers/`](src/veusz_helpers/)
- Configuration: [`pyproject.toml`](pyproject.toml)
