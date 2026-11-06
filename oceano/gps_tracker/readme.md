# GPS Tracker Data Processing

Collect coordinates from SPOT and Autofon GPS trackers and turn them into GPX
tracks, HDF5 stores, and averaged navigation products for cruise processing.

## Inputs

- SPOT tracker messages from Gmail/mbox exports or downloaded Excel files.
- Autofon tracker data from the HTTP API or downloaded Excel files.
- Existing GPX tracks for distance checks and reprocessing.

Credentials are required for Gmail/API access; keep them outside the repository
and pass them through configuration rather than editing tracked files.

## Typical workflow

```text
tracker messages / Excel / API
  -> parsed coordinates
  -> GPX tracks
  -> HDF5 store tables
  -> resampled/averaged tracks and navigation output
```

Use [`src/gps_tracker/autofon_coord.py`](src/gps_tracker/autofon_coord.py) for
the main SPOT/Autofon pipeline. It writes per-tracker tables and GPX files that
later stages can load as navigation data.

## Key modules and scripts

- [`src/gps_tracker/autofon_coord.py`](src/gps_tracker/autofon_coord.py) — main
  tracker pipeline: Gmail/mbox/Excel/API ingestion, GPX export, HDF5 storage,
  resampling and averaging.
- [`src/gps_tracker/mail_parse.py`](src/gps_tracker/mail_parse.py),
  [`src/gps_tracker/gmail_read.py`](src/gps_tracker/gmail_read.py) — SPOT mail
  parsing and Gmail access.
- [`src/gps_tracker/SMS2GPX.py`](src/gps_tracker/SMS2GPX.py),
  [`src/gps_tracker/setup4SMS2GPX.py`](src/gps_tracker/setup4SMS2GPX.py) — SMS to
  GPX conversion.
- [`scripts/gpx_dist_between.py`](scripts/gpx_dist_between.py) — distance checks
  between GPX tracks.
- [`scripts/utm2deg.py`](scripts/utm2deg.py) — UTM-to-degree conversion helper.

## Outputs

- `.gpx` tracks per tracker/time range.
- HDF5 tables with raw and processed coordinates.
- Averaged tracks such as `*_avg5min.gpx` and `*_avg1h=mov7bin10min.gpx`.

Shared GPX/HDF5 operations live in
[`shared/hdf5_pandas`](../../shared/hdf5_pandas/readme.md); time and navigation
helpers live in [`shared/utils`](../../shared/utils/readme.md).
