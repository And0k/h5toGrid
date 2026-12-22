# Preview compute core

`mult/preview.py` — the full-resolution window loop. It is the only place in the workbench that
touches data, and it re-runs the `tcm` kernels rather than reimplementing them, so the preview can
never diverge from what Run produces.

## The loop

```text
region edit → PreviewRequest
             → load_window       raw.nc coverage check, else the raw file through load_raw
             → recompute         prepare_coefs → physical.process → add_vabs_vdir
             → PreviewResult     after/before pair, timing, tuning message
```

`PreviewRequest` is the single input record: `path`, `pcid`, `cfg_in`, `window`, `coefs`, plus
optional `cfg_filter`, `calib`, `text_type` and `raw_nc`.

`PreviewResult` carries the overlay pair — `after` (the active `cfg_filter` thresholds) and `before`
(the unfiltered baseline) — both `add_vabs_vdir`-shaped, i.e. exactly the columns a TSV export
carries. `msg` and `dates` come from `prepare_coefs` unchanged, so the log line and a YAML promotion
report what Run would.

## Reused entry points

| Step | Call |
|---|---|
| raw.nc coverage | `tcm.processing._load_raw_nc_if_covered` (log-provenance aware) |
| read the window | `tcm._xr.io.load_raw` with `time_ranges` pinned to the window |
| table name | `tcm.format.pcid_to_raw_name` |
| coefficients | `tcm._xr.coefs.prepare_coefs` |
| velocity + binning | `tcm._xr.physical.process` |
| TSV shape | `tcm._xr.physical.add_vabs_vdir` |
| inverted window guard | `csv_io.time_corr.sanitize_time_ranges` |

## Contracts

- **Never writes** — [the preview never writes](../reference/decisions.md#the-preview-never-writes);
  Run owns all output.
- **Empty window raises `FileNotFoundError`**, mirroring `run_processing` — an empty preview must
  never be reported as a successful one. This is a *load-stage* failure; a strict `cfg_filter` is not,
  because NaN-out keeps rows and the dataset survives.
- **The selected window is processed in full** — no size ceiling on the compute, because what to
  process and what to draw are different questions and one number cannot answer both. Display
  resolution belongs to [the plot](preview_plot.md), which rasterises through Datashader
  ([§Display resolution belongs to Datashader](../reference/decisions.md#display-resolution-belongs-to-datashader-not-to-a-point-budget)).
  Preview deliberately does **not** use `tcm._xr.plot.load_plot_page`: that loader decimates for
  interactive raster display, while preview must return full-resolution processed arrays.
- **An inverted window degrades to the full range** instead of failing: `start > end` matches no
  sample, so the pair is dropped and the window is left open. `sanitize_time_ranges` does the
  parsing and applies that rule; the lab neither re-implements the comparison nor decides the
  outcome — [§Inverted `time_ranges`](../../../tcm/docs/reference/config_tuning.md#inverted-time_ranges).
- **`DT_BINS` is no-average plus one 2-second bin.** Enough to judge a filter; more bins is
  recompute time for no tuning signal.

## Tests

`tests/test_preview.py`: **no size ceiling on the compute** — a window that used to be refused is processed in full, window narrowing at native rate, inverted-window degradation, missing file, coverage-shaped load, the
before/after pair under a strict threshold, the empty-window fail-fast, and one end-to-end pass over
a synthetic raw file.
