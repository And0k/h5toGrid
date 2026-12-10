"""Instrument-agnostic CSV reading, correction and time-correction primitives.

Submodules:
- :mod:`csv_io.formats` — column detection and reader configuration.
- :mod:`csv_io.read` — edge extraction, metadata reads and chunk processing.
- :mod:`csv_io.correct` — regex-based raw-file correction.
- :mod:`csv_io.clean` — scan-and-commit CSV sanitiser with an undo diff.
- :mod:`csv_io.time_corr` — time correction and diagnostics.

The package must not import ``tcm`` or ``meta_finder``; instrument-specific
formats and row loaders are supplied by the caller.
"""
