# Dataset Downloading

Download environmental reference data for oceanographic processing: Copernicus
Marine Service point/region subsets, Copernicus FTP collections, NCEP, and ECMWF
ERA5. Downloads are Hydra-configured, reproducible, and recorded in a JSONL
history file.

## Run a download

Project configurations live under [`cfg/projects/`](cfg/projects/). Run the
unified Copernicus downloader with a project override:

```powershell
pixi run python -m get_datasets.download_copernicus projects=kulikovo/point_wind
pixi run python -m get_datasets.download_copernicus projects=mariculture_1/region
```

Hydra multi-run can execute several project configurations in one command; see
[`src/get_datasets/README.md`](src/get_datasets/README.md) for point/region
examples.

## Configuration layout

- [`cfg/`](cfg/) — user-facing download projects and source presets
  (`copernicus.yaml`, `ecmwf.yaml`, `ncep.yaml`, `projects/...`).
- [`src/get_datasets/cfg/base.yaml`](src/get_datasets/cfg/base.yaml) — package
  defaults: local save root and history-file location.
- Project YAML files define coordinates, date ranges, dataset IDs, variables,
  and interpolation settings.

## What it produces

- NetCDF downloads for points or regions.
- Interpolated point time series from gridded downloads.
- CSV exports from ERA5 NetCDF files through
  [`src/get_datasets/netcdf2csv.py`](src/get_datasets/netcdf2csv.py).
- Append-only download history through
  [`src/get_datasets/manager.py`](src/get_datasets/manager.py).

## Key modules

- [`src/get_datasets/download_copernicus.py`](src/get_datasets/download_copernicus.py) —
  unified point/region downloader.
- [`src/get_datasets/download_copernicus_ftp.py`](src/get_datasets/download_copernicus_ftp.py) —
  FTP-based Copernicus downloads.
- [`src/get_datasets/download_ecmwf.py`](src/get_datasets/download_ecmwf.py),
  [`src/get_datasets/download_ncep.py`](src/get_datasets/download_ncep.py) —
  ECMWF/NCEP downloaders.
- [`src/get_datasets/d_utils.py`](src/get_datasets/d_utils.py) — NetCDF I/O,
  angular interpolation, atomic saves.
- [`src/get_datasets/manager.py`](src/get_datasets/manager.py) — download
  history tracking.

## Tests

Package tests and fixtures are under [`tests/`](tests/); the downloader test
guide is [`tests/README.md`](tests/README.md). Integration tests may require
Copernicus credentials and network access.
