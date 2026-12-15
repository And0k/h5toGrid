# csv_io

Instrument-agnostic CSV reading, correction and time-correction primitives.

| Module | Purpose |
|---|---|
| [`csv_io.formats`](../src/csv_io/formats.py) | Column-layout detection and pandas/numpy reader configuration |
| [`csv_io.read`](../src/csv_io/read.py) | Edge extraction, metadata reads and chunk processing |
| [`csv_io.correct`](../src/csv_io/correct.py) | Regex-based raw-file correction (`correct_txt`, `recover_line`) |
| [`csv_io.clean`](../src/csv_io/clean.py) | Read-time sanitiser (block-streaming scan, commit, undo diff) — see [clean.md](clean.md) |
| [`csv_io.time_corr`](../src/csv_io/time_corr.py) | Time correction and diagnostics; `robust_span` (outlier-free bounds) and `split_sections` (big back-shifted section ⇒ parts) are its companions |

The package must not import `tcm` or `meta_finder`; instrument-specific formats and row loaders
are supplied by the caller.
