"""Plot-window loading, row addressing and decimation for interactive pan/zoom (no writes).

``load_plot_page`` is the single entry point for non-Run plotting.  It loads
only the requested window or row slice, processes it with the same
:func:`tcm._xr.physical.plot_bundle` path the Run pipeline publishes, and
decimates to a bounded display budget so memory stays independent of the
selected time span.

Sources:

* CSV/TXT — row-addressed through :func:`tcm._xr.dataset.open_csv_chunks` when
  ``row_offset``/``row_count`` are set (bursts never affect the seek), else
  streamed with ``blocksize=page_rows``, bounded to the window and keeping
  only its in-window rows.  The loaded rows are shown at their own true time axis.
* NetCDF — :func:`tcm._xr.dataset.open_nc` stays lazy/chunked; the window is a
  ``.sel(time=slice(...))`` and each dask time chunk is decimated before
  concatenation.
* HDF5 — reads via :func:`tcm._xr.io.load_raw` (pandas backend), then slices the
  in-memory time axis; raw NC is preferred for large paged viewing.

Decimation: prefers ``tsdownsample`` (M4/min-max) when installed, else a
min/max bucket reducer that preserves NaNs and extrema — never a plain stride.
Bundles of channels share one index: each bucket keeps the global min/max over
every channel, so the selection fits the budget whatever the channel count.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr
from meta_finder import data_proc_funcs as dpf
from utils import log_init

from tcm import _constants, config
from tcm._xr import coefs as xr_coefs
from tcm._xr import dataset, physical
from tcm._xr import io as xr_io
from tcm.to_omegaconf import select_path

lf = log_init.LoggingStyleAdapter(__name__)

try:  # optional accelerator
    from tsdownsample import MinMaxLTTBDownsampler as _TSDownsampler
    from tsdownsample import NaNM4Downsampler as _TSNanDownsampler
except Exception:  # noqa: BLE001 - optional package
    _TSDownsampler = None
    _TSNanDownsampler = None

# Bounded cache: total decimated points across all cached pages.
_CACHE_POINTS_BUDGET = 4_000_000
_CACHE: OrderedDict[tuple, tuple[int, PlotPage]] = OrderedDict()
_CACHE_LOCK = threading.Lock()

# Prepared coefs are expensive (zeroing/azimuth scans); keep a small per-file cache.
_COEFS_CACHE_MAX = 8
_COEFS_CACHE: OrderedDict[tuple, tuple[dict, np.ndarray | None]] = OrderedDict()
_COEFS_LOCK = threading.Lock()

# Per-file time↔row anchors; refined by every loaded page.
_ROW_MAP_CACHE_MAX = 16
_ROW_MAP_CACHE: OrderedDict[tuple[str, int], RowTimeMap] = OrderedDict()
_ROW_MAP_LOCK = threading.Lock()

# Persisted-output cache is separate from the base pager so it cannot evict
# base pages; one bounded page is enough for source switching/pan reuse.
_RUN_CACHE_MAX_POINTS = 2_000_000
_RUN_CACHE: OrderedDict[tuple, tuple[int, PlotPage]] = OrderedDict()
_RUN_CACHE_LOCK = threading.Lock()

# HDF5 handles are process-global and not safe to open/read/close concurrently:
# base and output paging run in separate threads over the same processed file.
_NC_LOCK = threading.RLock()


@dataclass(frozen=True, slots=True)
class PlotWindow:
    """Requested view: time span, row slice, display budget and paging anchor."""

    time_start: str | None = None
    time_end: str | None = None
    max_points: int = 0  # 0 = no decimation request / Run full view
    page_rows: int = 500_000  # CSV page / NC dask chunk
    anchor: Literal["start", "center", "end"] = "center"
    row_offset: int | None = None
    row_count: int | None = None
    preroll_rows: int = 0


@dataclass(frozen=True, slots=True)
class PlotPage:
    """One decimated view: time, raw/computed channels and paging flags."""

    time: np.ndarray
    raw: dict[str, np.ndarray]
    computed: dict[str, np.ndarray]
    time_bounds: tuple[str, str]  # ISO-8601 seconds (first, last); ("", "") = no valid samples
    decimated: bool
    has_prev: bool
    has_next: bool
    row_offset: int | None = None
    row_count: int | None = None
    filled_rows: int | None = None
    # Exact (file row, time) points contributed by a time-streamed load: they
    # refine RowTimeMap even when the page has no row slice.
    anchors: tuple[tuple[int, np.datetime64], ...] = ()


@dataclass(frozen=True, slots=True)
class RunPlotMeta:
    """Small post-Write descriptor for the GUI output source (never plot arrays).

    ``signature`` compares processing with the current base page; ``path`` is
    the persisted noAvg processed NC, ``tbl`` its probe group, and ``n_rows`` the
    persisted (or processed) row count used for memory estimates.  ``reason``
    explains an unavailable output (no_h5 / use_h5=off / no 0s bin).
    """

    signature: str
    path: Path | None
    tbl: str
    has_noavg: bool
    n_rows: int
    reason: str = ""  # why ``path`` is unavailable (no_h5 / use_h5=off / no 0s bin)


@dataclass(frozen=True, slots=True)
class _PageData:
    """Loader return: arrays plus the effective row slice (row mode only)."""

    time: np.ndarray
    raw: dict[str, np.ndarray]
    computed: dict[str, np.ndarray]
    decimated: bool
    row_offset: int | None = None
    row_count: int | None = None
    filled_rows: int | None = None
    anchors: tuple[tuple[int, np.datetime64], ...] = ()


class RowTimeMap:
    """Approximate per-file time↔row mapping refined by loaded pages.

    Anchors are ``(row, time)`` points sorted by row.  Navigation between known
    anchors interpolates; outside them the nearest segment is extrapolated.
    Non-linear time (bursts/gaps) is therefore tolerated: the map only needs to
    get the next request closer, not exact.  An optional active-time transform
    (burst mode) makes the interpolation follow data-active time instead of
    wall time.
    """

    __slots__ = ("_active", "_anchors")

    def __init__(self) -> None:
        self._anchors: dict[int, np.datetime64] = {}
        self._active = None  # optional Callable[[wall seconds], active seconds]

    def set_active_time(self, active) -> None:
        """Install a wall→active-seconds transform (burst mode) or clear it with ``None``.

        Rows exist only while the record is active, so interpolating by active
        seconds instead of wall seconds keeps a zoom inside a burst from being
        estimated as a couple of rows.
        """
        self._active = active

    def _active_s(self, seconds: float) -> float:
        """Active seconds of a wall span (identity without a transform)."""
        if self._active is None:
            return seconds
        try:
            return float(self._active(seconds))
        except Exception:  # noqa: BLE001 - a bad transform must not break navigation
            return seconds

    @property
    def is_empty(self) -> bool:
        return not self._anchors

    def seed(
        self, t_start: str | np.datetime64 | None, t_end: str | np.datetime64 | None, total_rows: int
    ) -> None:
        """Seed with file edges and an estimated row count (0 → ``total_rows``)."""
        total_rows = max(int(total_rows), 1)
        self.update(0, total_rows, t_start, t_end)

    def update(
        self,
        row_offset: int | None,
        rows: int | None,
        t_start: str | np.datetime64 | None,
        t_end: str | np.datetime64 | None,
    ) -> None:
        """Add one loaded slice's anchors ``(row_offset, t_start)``/``(row_end, t_end)``."""
        if row_offset is None or rows is None or rows <= 0:
            return
        self.anchor(row_offset, t_start)
        self.anchor(int(row_offset) + int(rows), t_end)

    def anchor(self, row: int, t: str | float | np.datetime64 | None) -> None:
        """Add one exact ``(row, time)`` point (a streamed load knows both)."""
        if (with_ns := _to_ns(t)) is not None:
            self._anchors[int(row)] = with_ns

    def time_to_row(self, t: str | float | np.datetime64 | None) -> int | None:
        """Nearest/estimated data-row index for *t* (float = epoch seconds)."""
        if not self._anchors:
            return None
        rows, times = self._points()
        if rows.size == 1:
            return int(rows[0])
        t_ns = _to_ns(t)
        if t_ns is None:
            return None
        t_i, ts_i = t_ns.astype("int64"), times.astype("int64")
        if t_i <= ts_i[0]:
            i = 0
        elif t_i >= ts_i[-1]:
            i = ts_i.size - 2
        else:
            i = int(np.searchsorted(ts_i, t_i) - 1)
            i = max(0, min(i, ts_i.size - 2))
        dt, dr = ts_i[i + 1] - ts_i[i], rows[i + 1] - rows[i]
        if dt == 0:
            return int(rows[i])
        # Nanoseconds × row-count overflows int64; do the interpolation in
        # float64 so a far viewport cannot wrap the row estimate negative.
        # Burst mode: rows live only in the active part, so both the segment
        # and the delta are measured in active seconds (gaps subtracted).
        delta = float(t_i - ts_i[i])
        active_dt = self._active_s(float(dt) / 1e9)
        if active_dt <= 0:
            return int(rows[i])
        row = float(rows[i]) + self._active_s(delta / 1e9) * (float(dr) / active_dt)
        return max(0, int(np.rint(row)))

    def rows_for_span(
        self, t0: str | float | np.datetime64 | None, t1: str | float | np.datetime64 | None
    ) -> tuple[int, int] | None:
        """Row bounds for a time span; ``None`` when the map has no anchors."""
        r0, r1 = self.time_to_row(t0), self.time_to_row(t1)
        if r0 is None or r1 is None:
            return None
        return (r0, r1) if r0 <= r1 else (r1, r0)

    def _points(self) -> tuple[np.ndarray, np.ndarray]:
        """Row-sorted anchors with non-decreasing time (last row per equal time).

        Rows are ordered in a file, but time need not be: a defective/inverted
        tail (or a stale scan edge) would otherwise make ``rows`` decrease with
        ``times`` and interpolation could return rows from the wrong end.
        """
        items = sorted(self._anchors.items())
        rows = np.fromiter((r for r, _ in items), dtype=np.int64, count=len(items))
        times = np.array([t for _, t in items], dtype="datetime64[ns]")
        times = np.maximum.accumulate(times)
        keep = np.r_[times[1:] != times[:-1], True]  # end of each equal-time run
        return rows[keep], times[keep]


def _to_ns(value: str | float | np.datetime64 | None) -> np.datetime64 | None:
    """Normalise a time value (ISO str, epoch seconds or datetime64) to ns."""
    if value is None:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return np.datetime64(int(float(value) * 1e9), "ns")
    try:
        return np.datetime64(pd.Timestamp(value).to_datetime64(), "ns")
    except Exception:  # noqa: BLE001 - malformed time is treated as unknown
        return None


def _digest(value: object) -> str:
    """Stable short digest for cache keys (coefs / calib configs)."""
    return hashlib.sha1(repr(value).encode("utf-8", "replace")).hexdigest()


def _mtime(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


def _signature_value(value: object) -> object:
    """Canonical JSON-compatible representation of a config/coefs value."""
    if isinstance(value, np.ndarray):
        return {
            "dtype": value.dtype.str,
            "shape": list(value.shape),
            "data": _signature_value(value.tolist()),
        }
    if isinstance(value, np.generic):
        return _signature_value(value.item())
    if isinstance(value, Mapping):
        return {str(k): _signature_value(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [_signature_value(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return "nan" if math.isnan(value) else value
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return repr(value)


def _expanded_limits(cfg: Mapping | None) -> dict[str, dict]:
    """Expand ``M`` shorthand in a copy of the ``min``/``max`` dicts."""
    limits = {
        key: dict(values) for key in ("min", "max") if isinstance(values := (cfg or {}).get(key), Mapping)
    }
    if limits:
        from tcm import cli

        cli.sugar_expand_m(limits)
    return limits


def processing_signature(
    coefs: Mapping | None,
    coef_zeroing_matrix: np.ndarray | None,
    cfg: Mapping | None,
    *,
    include_window: bool = False,
) -> str:
    """Stable signature of values that can change displayed processed data.

    Covers prepared coefficients, the effective zeroing matrix, process-filter
    limits, input row filters and ``dt_min_binning_proc``/``calc_version``.
    Output paths/flags are deliberately excluded; ``time_ranges`` is included
    only with *include_window* because the noAvg output normally keeps the full
    source axis.  The same helper is used by Run persistence and base paging so
    an unchanged Run can skip an output reload.
    """
    coefs = dict(coefs or {})
    for metadata_key in ("dates", "date", "path"):
        coefs.pop(metadata_key, None)
    read = select_path(cfg, "raw") or {}
    processing = select_path(cfg, "processing") or {}
    filter_limits = _expanded_limits(processing.get("nan_out"))
    input_signature: dict[str, object] = {
        **_expanded_limits({"min": read.get("min"), "max": read.get("max")}),
        "dt_min_binning_proc": (processing.get("binning") or {}).get("dt_min_binning_proc"),
    }
    if include_window:
        input_signature["time_ranges"] = read.get("time_ranges")
    payload: dict[str, object] = {
        "coefs": coefs,
        "coef_zeroing_matrix": coef_zeroing_matrix,
        "filter": {
            "min": filter_limits.get("min", {}),
            "max": filter_limits.get("max", {}),
            "bad_p_at_bursts_starts_period": (processing.get("pressure") or {}).get(
                "bad_p_at_bursts_starts_period"
            )
            or "",
        },
        "input": input_signature,
        "calc_version": select_path(cfg, "coefficients.Vabs.version") or coefs.get("calc_version"),
    }
    encoded = json.dumps(_signature_value(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(encoded.encode("utf-8")).hexdigest()


def _first_source_file(path: Path) -> Path:
    """First concrete file for a directory/glob, else *path* unchanged."""
    if path.is_file():
        return path
    try:
        from tcm import csv_load

        for paths in csv_load.search_csv_files(path).values():
            if paths:
                return Path(paths[0])
    except Exception:  # noqa: BLE001 - keep the original path for the caller's error
        lf.debug("cannot resolve plot source file for {}", path, exc_info=True)
    return path


def _source_suffix(path: Path) -> str:
    """Effective suffix, resolving directories/globs to their first CSV match."""
    suffix = path.suffix.lower()
    if suffix in _constants.EXT_CSV | _constants.EXT_NC | _constants.EXT_HDF5:
        return suffix
    return _first_source_file(path).suffix.lower()


def get_row_time_map(path: str | Path) -> RowTimeMap:
    """Return the shared ``RowTimeMap`` for *path* (created on first use)."""
    src = Path(path)
    key = (str(src), _mtime(src))
    with _ROW_MAP_LOCK:
        if (hit := _ROW_MAP_CACHE.get(key)) is None:
            hit = RowTimeMap()
            _ROW_MAP_CACHE[key] = hit
            _ROW_MAP_CACHE.move_to_end(key)
            while len(_ROW_MAP_CACHE) > _ROW_MAP_CACHE_MAX:
                _ROW_MAP_CACHE.popitem(last=False)
        else:
            _ROW_MAP_CACHE.move_to_end(key)
        return hit


def forget_row_time_map(path: str | Path) -> None:
    """Drop every cached ``RowTimeMap`` of *path* (any mtime) after a rename or rewrite."""
    key_path = str(Path(path))
    with _ROW_MAP_LOCK:
        for key in [k for k in _ROW_MAP_CACHE if k[0] == key_path]:
            del _ROW_MAP_CACHE[key]


def estimate_total_rows(path: str | Path, skiprows: int = 0) -> int:
    """Approximate data-row count from the shared 1 MB line sample."""
    from tcm.csv_load import estimate_n_chunks

    return max(1, int(estimate_n_chunks(Path(path), 1, skiprows) or 1))


# --------------------------------------------------------------------------- #
# Decimation
# --------------------------------------------------------------------------- #


def _bucket_index(values: np.ndarray, buckets: int) -> np.ndarray:
    """Indices of per-bucket min/max (NaN-aware), sorted and unique.

    The last axis is the sample axis: *values* is one series ``(n,)`` or a stack
    ``(channels, n)``, and each bucket keeps the single lowest and highest
    sample over every channel.  A per-channel pair per bucket would overflow
    the budget with the channel count, and the cap that followed dropped the
    very extrema it aimed to keep.
    """
    v = np.asarray(values)
    n = v.shape[-1]
    if n == 0 or buckets <= 0:
        return np.arange(n)
    flat = v.reshape(-1, n)
    edges = np.linspace(0, n, buckets + 1).astype(np.int64)
    picked: list[int] = []
    for b0, b1 in itertools.pairwise(edges):
        seg = flat[:, b0:b1]
        if seg.shape[1] == 0:
            continue
        valid = ~np.isnan(seg)
        if not valid.any():
            picked.append(int(b0))
            continue
        lo = np.where(valid, seg, np.inf)
        hi = np.where(valid, seg, -np.inf)
        picked += [int(b0 + lo.argmin() % seg.shape[1]), int(b0 + hi.argmax() % seg.shape[1])]
    return np.unique(picked) if picked else np.arange(n)


def decimate(time: np.ndarray, values: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Decimate one series to *max_points*, preserving extrema and NaNs.

    Uses ``tsdownsample`` M4 when available; otherwise a min/max bucket reducer.
    A non-positive *max_points* or an already-small series is returned unchanged.
    """
    n = values.size
    if max_points <= 0 or n <= max_points:
        return time, values
    finite = ~np.isnan(values)
    if _TSDownsampler is not None and time.dtype.kind != "M" and (_TSNanDownsampler or finite.all()):
        try:
            sampler = _TSDownsampler() if finite.all() else _TSNanDownsampler()
            if sampler is not None:
                xd, yd = sampler.downsample(time, values, n_out=max_points)
                return np.asarray(xd), np.asarray(yd)
        except Exception:  # noqa: BLE001 - fall through to bucket reducer
            lf.debug("tsdownsample failed — using min/max buckets", exc_info=True)
    return _bucket_select(time, values, max_points)


def _bucket_select(time: np.ndarray, values: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    n = values.size
    if max_points <= 0 or n <= max_points:
        return time, values
    # Reserve ~2 points per bucket; at least one bucket.
    buckets = max(1, max_points // 2)
    idx = _bucket_index(values, buckets)
    if idx.size > max_points:
        idx = idx[np.linspace(0, idx.size - 1, max_points).astype(np.int64)]
    idx = np.sort(np.unique(idx))
    return time[idx], values[idx]


def decimate_arrays(
    time: np.ndarray, arrays: dict[str, np.ndarray], max_points: int
) -> tuple[np.ndarray, dict[str, np.ndarray], bool]:
    """Decimate a dict of aligned series to a shared index (extrema-preserving).

    Returns ``(time, arrays, decimated)``.  A non-positive *max_points* or a
    series already within budget is returned unchanged.
    """
    n = time.size
    if max_points <= 0 or n <= max_points or not arrays:
        return time, dict(arrays), False
    # One bucket per two budgeted points, each keeping the global min/max over
    # all channels: the shared envelope index fits the budget by construction.
    buckets = max(1, max_points // 2)
    idx = _bucket_index(np.stack([np.asarray(vals, dtype=float) for vals in arrays.values()]), buckets)
    if idx.size > max_points:  # a one-point budget still yields a bucket's min and max
        idx = idx[np.linspace(0, idx.size - 1, max_points).astype(np.int64)]
    return time[idx], {name: vals[idx] for name, vals in arrays.items()}, idx.size < n


# --------------------------------------------------------------------------- #
# Coefs / processing helpers
# --------------------------------------------------------------------------- #


def _merge_coefs(cfg_prepare: Mapping, pcid: str, coefs: dict | None, embedded: dict | None) -> dict:
    if coefs is None:
        from tcm.incl_calc.coefs import get_coefs_from_cfg

        coefs = get_coefs_from_cfg(cfg_prepare, pcid)
    if embedded:
        coefs = {**coefs, **{k: v for k, v in embedded.items() if v is not None}}
    return coefs


class _Preparer:
    """Lazily prepare coefs on the first loaded block (zeroing/azimuth)."""

    def __init__(
        self,
        cfg: Mapping,
        coefs: dict | None,
        embedded: dict | None,
        pcid: str,
        *,
        prepared_coefs: dict | None = None,
        coef_zeroing_matrix: np.ndarray | None = None,
    ):
        if prepared_coefs is not None:
            self.coefs, self.matrix, self._done = prepared_coefs, coef_zeroing_matrix, True
            return
        prepare = select_path(cfg, "coefficients") or {}
        self._raw_coefs = _merge_coefs(prepare, pcid, coefs, embedded)
        self._calib = config.correction_kwargs(prepare.get("corrections"))
        self._done = not self._calib
        self.coefs = self._raw_coefs
        self.matrix: np.ndarray | None = None

    def prepare(self, ds: xr.Dataset) -> tuple[dict, np.ndarray | None]:
        if not self._done:
            self.coefs, self.matrix, _dates, _msg = xr_coefs.prepare_coefs(self._raw_coefs, ds, **self._calib)
            self._done = True
        return self.coefs, self.matrix


def _bundle_arrays(
    ds: xr.Dataset,
    preparer: _Preparer,
    cfg_processing: Mapping | None,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    coefs, matrix = preparer.prepare(ds)
    bundle = physical.plot_bundle(
        ds,
        coefs=coefs,
        cfg_processing=cfg_processing,
        coef_zeroing_matrix=matrix,
    )
    return bundle["time"], bundle["raw"], bundle["computed"]


def _decimate_bundle(
    time: np.ndarray,
    raw: dict[str, np.ndarray],
    computed: dict[str, np.ndarray],
    budget: int,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Decimate raw+computed channels on one shared index (chunk-local)."""
    if not budget or time.size <= budget:
        return time, raw, computed
    time, merged, _ = decimate_arrays(time, {**raw, **{f"__c__{k}": v for k, v in computed.items()}}, budget)
    return (
        time,
        {k: v for k, v in merged.items() if not k.startswith("__c__")},
        {k[len("__c__") :]: v for k, v in merged.items() if k.startswith("__c__")},
    )


# --------------------------------------------------------------------------- #
# Prepared coefs (one per file, shared by all pages)
# --------------------------------------------------------------------------- #


def _calib_ranges(calib: dict) -> tuple[str, str] | None:
    """Union of ``time_ranges_zeroing`` and ``time_ranges_azimuth``."""
    edges: list = []
    for key in ("time_ranges_zeroing", "time_ranges_azimuth"):
        values = list(calib.get(key) or [])
        edges.extend(values[:1] + values[-1:])
    clean = sorted({str(e) for e in edges if e})
    return (clean[0], clean[-1]) if clean else None


def _decimate_dataset(ds: xr.Dataset, max_points: int) -> xr.Dataset:
    """Bound a sample Dataset while keeping aligned channels and extrema."""
    n = int(ds.sizes.get("time", 0))
    if n == 0 or max_points <= 0 or n <= max_points:
        return ds
    time = np.asarray(ds["time"].values)
    arrays = {
        name: np.asarray(ds[name].values, dtype=float)
        for name in ds.data_vars
        if np.issubdtype(ds[name].dtype, np.number) and "time" in ds[name].dims
    }
    if not arrays:
        return ds
    time, merged, _ = decimate_arrays(time, arrays, max_points)
    return xr.Dataset(
        {name: ("time", values) for name, values in merged.items()},
        coords={"time": time},
    )


def _sample_raw(
    path: Path,
    cfg_raw: Mapping,
    ranges: tuple[str, str] | None,
    text_type: str,
    tbl: str,
    page_rows: int,
) -> tuple[xr.Dataset, dict | None]:
    """Load a bounded sample covering *ranges* (empty Dataset when no ranges)."""
    if not ranges:
        return xr.Dataset(), None
    read = dict(cfg_raw.get("read") or {})
    read.update(time_ranges=[ranges[0], ranges[1]], blocksize=page_rows)
    read.pop("row_offset", None)
    read.pop("row_count", None)
    cfg = {**cfg_raw, "read": read}
    src = _first_source_file(path) if path.is_dir() else path
    ds, embedded = xr_io.load_raw(src, tbl=tbl, text_type=text_type, cfg_raw=cfg, chunk_time=page_rows)
    if ds is None or ds.sizes.get("time", 0) == 0:
        return xr.Dataset(), embedded
    return _decimate_dataset(ds, page_rows), embedded


def prepare_plot_coefs(
    path: str | Path,
    cfg: Mapping | None = None,
    *,
    pcid: str = "",
    text_type: str | None = None,
    tbl: str = "",
    window: PlotWindow | None = None,
) -> tuple[dict, np.ndarray | None]:
    """Resolve/prepare coefs once per file for paging (cached).

    The sample covers the union of ``time_ranges_zeroing``/``time_ranges_azimuth``,
    else ``raw.time_ranges``; with no data-dependent calib it is empty
    (manual coefs only).  The viewport is deliberately not part of this choice:
    panning must reuse the same prepared coefs instead of reopening the source.
    Uses the shared :func:`tcm._xr.coefs.resolve_prepared_coefs` so paged values
    match Run.
    """
    src = Path(path)
    cfg = dict(cfg or {})
    read = select_path(cfg, "raw") or {}
    prepare = select_path(cfg, "coefficients") or {}
    text_type = text_type or (pcid[:1] if pcid else read.get("text_type") or "i")
    calib = config.correction_kwargs(prepare.get("corrections"))
    ranges = None
    if calib.get("time_ranges_zeroing") or calib.get("time_ranges_azimuth"):
        ranges = _calib_ranges(calib)
        if ranges is None and read.get("time_ranges"):
            tr = [str(v) for v in read["time_ranges"] if v]
            ranges = (tr[0], tr[-1]) if len(tr) >= 2 else None

    key = (
        str(src),
        _mtime(src),
        pcid,
        text_type,
        tbl,
        _digest(prepare),
        ranges,
    )
    with _COEFS_LOCK:
        if (hit := _COEFS_CACHE.get(key)) is not None:
            _COEFS_CACHE.move_to_end(key)
            return hit
    page_rows = (window.page_rows if window else 200_000) or 200_000
    ds, embedded = _sample_raw(src, cfg.get("raw") or {}, ranges, text_type, tbl, page_rows)
    coefs, matrix, _dates, msg = xr_coefs.resolve_prepared_coefs(cfg, pcid, ds, coefs_from_file=embedded)
    with _COEFS_LOCK:
        _COEFS_CACHE[key] = (coefs, matrix)
        _COEFS_CACHE.move_to_end(key)
        while len(_COEFS_CACHE) > _COEFS_CACHE_MAX:
            _COEFS_CACHE.popitem(last=False)
    lf.debug("prepared plot coefs for {}: {} (sample ranges={})", src.name, msg or "no adjustments", ranges)
    return coefs, matrix


# --------------------------------------------------------------------------- #
# Source readers
# --------------------------------------------------------------------------- #


def _chunk_budget(max_points: int, n_chunks: int) -> int:
    if max_points <= 0:
        return 0
    return max(2, max_points // max(1, n_chunks))


def _load_csv(
    path: str | Path,
    cfg: Mapping,
    window: PlotWindow,
    pcid: str,
    text_type: str,
    coefs: dict | None,
    *,
    prepared_coefs: dict | None = None,
    coef_zeroing_matrix: np.ndarray | None = None,
    cancel: threading.Event | None = None,
    on_partial: Callable[[_PageData], None] | None = None,
) -> _PageData:
    row_mode = window.row_offset is not None and (window.row_count or 0) <= window.page_rows
    preroll = min(max(0, window.preroll_rows), window.row_offset or 0) if row_mode else 0
    read = dict(select_path(cfg, "raw") or {})
    tc = dict(select_path(cfg, "raw.time_correction") or {})
    # Plotting is read-only: never snap timestamps (which also disables the
    # diagnostic NPZ/plot) and never create corrected @-files in the raw dir.
    tc["mode"] = config.TimeCorrectionMode.INTERPOLATE_DUP  # display keeps every row
    read["path_save_diagnostics"] = ""  # a pure read must not create cfg_proc/diagnostics
    read["b_correct_raw"] = False
    if row_mode:
        # The slice itself is the selection: never filter by time_ranges here.
        for key in ("time_ranges", "min_date", "max_date"):
            read.pop(key, None)
        read["row_offset"] = int(window.row_offset or 0) - preroll
        read["blocksize"] = int(window.row_count or window.page_rows) + preroll
        # Preroll is context for panning, not part of the visible display budget:
        # give it its own allowance so a 100-row zoom is never M4-decimated.
        budget = window.max_points + preroll if window.max_points > 0 else 0
    else:
        # The window is a view, not a configured range: feeding it to
        # time_ranges made the loader mask edge samples, log a "fix
        # time_ranges" hint for every skipped chunk and risk a YAML
        # self-correction.  The loop below bounds the read instead.
        for key in ("time_ranges", "min_date", "max_date"):
            read.pop(key, None)
        read["blocksize"] = window.page_rows
        # Per chunk, not split by the whole-file chunk count: a narrow time window
        # touches only a few chunks and must not be starved to a handful of points.
        # The final concat decimates the union to max_points.
        budget = window.max_points
    cfg_read = {**cfg, "raw": {**read, "time_correction": tc}}
    cfg_processing = select_path(cfg, "processing")

    preparer = _Preparer(
        cfg,
        coefs,
        None,
        pcid,
        prepared_coefs=prepared_coefs,
        coef_zeroing_matrix=coef_zeroing_matrix,
    )
    times: list[np.ndarray] = []
    raws: list[dict] = []
    comps: list[dict] = []
    orig_count = 0
    filled = 0
    published = False
    rows_before = 0  # cumulative raw rows read before the current chunk
    anchors: list[tuple[int, np.datetime64]] = []
    # Chunks come in file order: a read may start before the window and stop
    # after it, but only the chunks it touches are kept (no range mask).
    t_start = None if window.time_start is None else np.datetime64(str(window.time_start))
    t_end = None if window.time_end is None else np.datetime64(str(window.time_end))
    for ds_chunk, _meta in dataset.open_csv_chunks(path, text_type=text_type, cfg_raw=cfg_read["raw"]):
        if cancel is not None and cancel.is_set():
            break
        rows_after = int(ds_chunk.attrs.get("csv_n_rows") or rows_before + ds_chunk.sizes.get("time", 0))
        # Chunks skipped for being outside the time range are never yielded, so the
        # start of this chunk comes from its own raw length, not the previous yield.
        rows_before = rows_after - int(
            ds_chunk.attrs.get("csv_n_rows_chunk") or ds_chunk.sizes.get("time", 0)
        )
        filled = max(filled, rows_after)
        t, raw, comp = _bundle_arrays(ds_chunk, preparer, cfg_processing)
        if t.size and not row_mode:
            if t_end is not None and t[0] > t_end:
                break  # the rest of the file is past the window
            if t_start is not None and t[-1] < t_start:
                continue  # before the window: nothing to keep, no anchor
        if not published:  # first chunk ⇒ share its timestamps with burst detection (no second head read)
            published = True
            try:
                dpf.publish_burst_times(Path(path), t)
            except Exception:  # noqa: BLE001 - sharing is an optimisation, never a requirement
                lf.debug("burst sample publish failed for {}", Path(str(path)).name, exc_info=True)
        if t.size and not row_mode:
            # Exact row positions of this chunk's in-range data refine RowTimeMap,
            # so the next zoom does not depend on a stale linear estimate.
            anchors += ((rows_before, t[0]), (rows_after, t[-1]))
            # The chunk is read whole, but only its in-window rows are kept: decimating
            # a 28 h chunk for a 10 min view would leave it a few dozen points.
            if t_start is not None or t_end is not None:
                inside = np.ones(t.size, dtype=bool)
                if t_start is not None:
                    inside &= t >= t_start
                if t_end is not None:
                    inside &= t <= t_end
                if not inside.all():
                    t = t[inside]
                    raw = {k: v[inside] for k, v in raw.items()}
                    comp = {k: v[inside] for k, v in comp.items()}
        orig_count += t.size
        t, raw, comp = _decimate_bundle(t, raw, comp, budget)
        if t.size:
            times.append(t)
            raws.append(raw)
            comps.append(comp)
            if on_partial is not None and not row_mode:
                # One preview per chunk: accumulated so far, decimated to the display budget.
                # Anchors let the owner plan the chunk progress of a time-streamed read.
                on_partial(
                    _PageData(
                        *_concat_bundles(times, raws, comps, window.max_points, orig_count),
                        anchors=tuple(anchors),
                    )
                )
        if row_mode:
            break  # the requested row slice is exactly one CSV chunk

    final_budget = budget if row_mode else window.max_points
    time, raw, comp, decimated = _concat_bundles(times, raws, comps, final_budget, orig_count)
    if not row_mode:
        return _PageData(time, raw, comp, decimated, anchors=tuple(anchors))
    effective_rows = int(window.row_count or window.page_rows) + preroll
    return _PageData(
        time,
        raw,
        comp,
        decimated,
        row_offset=int(window.row_offset or 0) - preroll,
        row_count=effective_rows,
        filled_rows=filled,
    )


def _iter_nc_blocks(ds: xr.Dataset, page_rows: int):
    """Yield bounded time blocks, materialising one dask chunk at a time."""
    n = ds.sizes.get("time", 0)
    chunks = ds.chunks.get("time") if getattr(ds, "chunks", None) else None
    if chunks:
        off = 0
        for c in chunks:
            yield ds.isel(time=slice(off, off + c)).compute()
            off += c
    else:
        step = page_rows or n or 1
        for off in range(0, n, step):
            yield ds.isel(time=slice(off, min(off + step, n)))


def _load_nc_like(
    path: str | Path,
    cfg: Mapping,
    window: PlotWindow,
    pcid: str,
    text_type: str,
    coefs: dict | None,
    tbl: str,
    *,
    lazy: bool,
    prepared_coefs: dict | None = None,
    coef_zeroing_matrix: np.ndarray | None = None,
    cancel: threading.Event | None = None,
) -> _PageData:
    ds = None
    cfg_processing = select_path(cfg, "processing")
    try:
        if lazy:
            ds, embedded = dataset.open_nc(
                path,
                tbl=tbl,
                chunk_time=window.page_rows,
                with_coefs=prepared_coefs is None,  # prepared coefs make /coef/ redundant
            )
        else:  # HDF5: pandas read is not lazily slicable — window drops rows post-read
            read = {
                **(select_path(cfg, "raw") or {}),
                "time_ranges": [window.time_start, window.time_end],
            }
            cfg_h5 = {**cfg, "raw": read}
            ds, embedded = xr_io.load_raw(
                path, tbl=tbl, text_type=text_type, cfg_raw=cfg_h5, chunk_time=window.page_rows
            )
        if ds is None or ds.sizes.get("time", 0) == 0:
            return _PageData(*_empty_bundle())
        if window.time_start or window.time_end:
            try:
                ds = ds.sel(time=slice(window.time_start, window.time_end))
            except (KeyError, TypeError):
                pass
        if ds.sizes.get("time", 0) == 0:
            return _PageData(*_empty_bundle())

        preparer = _Preparer(
            cfg,
            coefs,
            embedded,
            pcid,
            prepared_coefs=prepared_coefs,
            coef_zeroing_matrix=coef_zeroing_matrix,
        )
        times: list[np.ndarray] = []
        raws: list[dict] = []
        comps: list[dict] = []
        orig_count = 0
        n_total = int(ds.sizes.get("time", 0))
        n_blocks = max(1, int(np.ceil(n_total / (window.page_rows or n_total or 1))))
        # A window already inside the display budget must stay at full resolution;
        # per-chunk budgets would otherwise decimate each small block.
        budget = (
            0
            if window.max_points <= 0 or n_total <= window.max_points
            else _chunk_budget(window.max_points, n_blocks)
        )
        for block in _iter_nc_blocks(ds, window.page_rows):
            if cancel is not None and cancel.is_set():
                break
            if block.sizes.get("time", 0) == 0:
                continue
            t, raw, comp = _bundle_arrays(block, preparer, cfg_processing)
            orig_count += t.size
            t, raw, comp = _decimate_bundle(t, raw, comp, budget)
            if t.size:
                times.append(t)
                raws.append(raw)
                comps.append(comp)
        return _PageData(*_concat_bundles(times, raws, comps, window.max_points, orig_count))
    finally:
        if ds is not None:
            ds.close()


def _empty_bundle() -> tuple[np.ndarray, dict, dict, bool]:
    return np.empty(0, dtype="datetime64[ns]"), {}, {}, False


def _concat_bundles(
    times: list[np.ndarray],
    raws: list[dict],
    comps: list[dict],
    max_points: int,
    orig_count: int = 0,
) -> tuple[np.ndarray, dict, dict, bool]:
    if not times:
        return _empty_bundle()
    time = np.concatenate(times)
    lens = [t.size for t in times]
    # A file read in order (or a preview extended by the next chunk) is already
    # sorted: sorting it again is pure cost, and the check exits at the first gap.
    order = np.argsort(time, kind="stable") if time.size > 1 and np.any(time[1:] < time[:-1]) else None
    if order is not None:
        time = time[order]

    def _merge(parts: list[dict]) -> dict[str, np.ndarray]:
        keys = set().union(*(set(p) for p in parts))
        out: dict[str, np.ndarray] = {}
        for k in keys:
            chunks = [p.get(k, np.full(lens[i], np.nan)) for i, p in enumerate(parts)]
            joined = np.concatenate(chunks)
            out[k] = joined[order] if order is not None else joined
        return out

    raw = _merge(raws)
    comp = _merge(comps)
    time, merged, decimated = decimate_arrays(
        time, {**raw, **{f"__c__{k}": v for k, v in comp.items()}}, max_points
    )
    raw = {k: v for k, v in merged.items() if not k.startswith("__c__")}
    comp = {k[len("__c__") :]: v for k, v in merged.items() if k.startswith("__c__")}
    decimated = decimated or (max_points > 0 and orig_count > max_points)
    return time, raw, comp, decimated


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #


def _cache_key(
    path: Path,
    window: PlotWindow,
    prepared_coefs: dict | None = None,
    coef_zeroing_matrix: np.ndarray | None = None,
    *,
    cfg_processing: Mapping | None = None,
    text_type: str | None = None,
) -> tuple:
    return (
        str(path),
        _mtime(path),
        window.time_start,
        window.time_end,
        window.max_points,
        window.page_rows,
        window.anchor,
        window.row_offset,
        window.row_count,
        window.preroll_rows,
        None if prepared_coefs is None else _digest(prepared_coefs),
        None if coef_zeroing_matrix is None else _digest(coef_zeroing_matrix),
        _digest(cfg_processing or {}),
        text_type,
    )


def _cache_get(key: tuple) -> PlotPage | None:
    with _CACHE_LOCK:
        if (hit := _CACHE.get(key)) is not None:
            if not hit[1].time.size:  # drop an empty page cached by an older build
                _CACHE.pop(key, None)
                return None
            _CACHE.move_to_end(key)
            return hit[1]
    return None


def _cache_put(key: tuple, page: PlotPage) -> None:
    n = int(page.time.size)
    if not n:
        return  # an empty read may be transient (file still being written): never poison the cache
    with _CACHE_LOCK:
        _CACHE[key] = (n, page)
        _CACHE.move_to_end(key)
        total = sum(size for size, _ in _CACHE.values())
        while total > _CACHE_POINTS_BUDGET and len(_CACHE) > 1:
            _, (size, _) = _CACHE.popitem(last=False)
            total -= size


def _run_cache_key(path: Path, tbl: str, window: PlotWindow, max_points: int) -> tuple:
    return (
        str(path),
        _mtime(path),
        tbl,
        window.time_start,
        window.time_end,
        max_points,
        window.page_rows,
    )


def _run_cache_get(key: tuple) -> PlotPage | None:
    with _RUN_CACHE_LOCK:
        if (hit := _RUN_CACHE.get(key)) is not None:
            _RUN_CACHE.move_to_end(key)
            return hit[1]
    return None


def _run_cache_put(key: tuple, page: PlotPage) -> None:
    n = int(page.time.size)
    with _RUN_CACHE_LOCK:
        _RUN_CACHE[key] = (n, page)
        _RUN_CACHE.move_to_end(key)
        total = sum(size for size, _ in _RUN_CACHE.values())
        while total > _RUN_CACHE_MAX_POINTS and len(_RUN_CACHE) > 1:
            _, (size, _) = _RUN_CACHE.popitem(last=False)
            total -= size


def clear_run_cache() -> None:
    """Drop only persisted-output pages (source switch / cache reset)."""
    with _RUN_CACHE_LOCK:
        _RUN_CACHE.clear()


def clear_cache() -> None:
    """Drop cached pages, prepared coefs, row maps and persisted-output pages."""
    with _CACHE_LOCK:
        _CACHE.clear()
    with _COEFS_LOCK:
        _COEFS_CACHE.clear()
    with _ROW_MAP_LOCK:
        _ROW_MAP_CACHE.clear()
    clear_run_cache()


# --------------------------------------------------------------------------- #
# Persisted-output loader
# --------------------------------------------------------------------------- #

_RUN_RAW_VARS = ("Ax", "Ay", "Az", "Mx", "My", "Mz", "P_counts", "Temp", "TempP", "Battery")
_RUN_COMPUTED_MAP = (
    ("v", "Vn"),
    ("u", "Ve"),
    ("Vabs", "Vabs"),
    ("Vdir", "Direction"),
    ("inclination", "Inclination"),
    ("Pressure", "Pressure"),
)


def _empty_plot_page() -> PlotPage:
    time, raw, computed, decimated = _empty_bundle()
    return PlotPage(time, raw, computed, ("", ""), decimated, False, False)


def _processed_block_arrays(block: xr.Dataset) -> tuple[np.ndarray, dict, dict]:
    """Map persisted processed variables to plot channels (no coefs)."""
    time = np.asarray(block["time"].values)
    if time.dtype.kind != "M":
        time = pd.to_datetime(time, errors="coerce").to_numpy("datetime64[ns]")
    raw = {
        name: np.asarray(block[name].values, dtype=float)
        for name in _RUN_RAW_VARS
        if name in block and np.issubdtype(block[name].dtype, np.number)
    }
    computed = {
        dst: np.asarray(block[src].values, dtype=float)
        for src, dst in _RUN_COMPUTED_MAP
        if src in block and np.issubdtype(block[src].dtype, np.number)
    }
    if ("Vabs" not in computed or "Direction" not in computed) and {"v", "u"} <= set(block):
        derived = physical.add_vabs_vdir(block)
        if "Vabs" in derived:
            computed["Vabs"] = np.asarray(derived["Vabs"].values, dtype=float)
        if "Vdir" in derived:
            computed["Direction"] = np.asarray(derived["Vdir"].values, dtype=float)
    return time, raw, computed


def load_processed_plot_page(
    path: str | Path,
    tbl: str,
    window: PlotWindow | None = None,
    *,
    max_points: int | None = None,
    use_cache: bool = True,
    cancel: threading.Event | None = None,
) -> PlotPage:
    """Load one bounded output-source page from a persisted processed NC.

    The source must be the noAvg group written by Run.  Only the requested
    time window is selected; each chunk is mapped directly from persisted
    variables (``v``/``u``/``Vabs``/``Vdir``/``inclination``/``Pressure`` and
    raw auxiliaries), decimated, then concatenated.  No coefficients are
    prepared and no physical processing runs here.
    """
    src = Path(path)
    window = window or PlotWindow()
    budget = window.max_points if max_points is None else int(max_points)
    key = _run_cache_key(src, tbl, window, budget)
    if use_cache and (hit := _run_cache_get(key)) is not None:
        lf.debug("Output plot cache hit: {} rows {}..{}", src.name, window.time_start, window.time_end)
        return hit

    _NC_LOCK.acquire()
    ds = None
    try:
        try:
            ds, _coefs = dataset.open_nc(src, tbl=tbl, chunk_time=window.page_rows, with_coefs=False)
        except OSError as exc:
            # A shared output file holds only the probes processed in that Run;
            # a missing group is an expected empty source, not an error.
            if isinstance(exc.__cause__, KeyError) or "group not found" in str(exc):
                lf.debug("Output group {} absent in {}", tbl, src.name)
                return _empty_plot_page()
            raise
        if ds is None or ds.sizes.get("time", 0) == 0:
            return _empty_plot_page()
        if window.time_start or window.time_end:
            try:
                ds = ds.sel(time=slice(window.time_start, window.time_end))
            except (KeyError, TypeError, ValueError):
                lf.warning("Output plot time slice failed for {}: {}", src.name, window, exc_info=True)
                return _empty_plot_page()
        if ds.sizes.get("time", 0) == 0:
            return _empty_plot_page()

        times: list[np.ndarray] = []
        raws: list[dict] = []
        comps: list[dict] = []
        orig_count = 0
        n_total = int(ds.sizes["time"])
        n_blocks = max(1, int(np.ceil(n_total / (window.page_rows or n_total))))
        # Keep full resolution whenever the selected window fits the budget.
        chunk_budget = 0 if budget <= 0 or n_total <= budget else _chunk_budget(budget, n_blocks)
        for block in _iter_nc_blocks(ds, window.page_rows):
            if cancel is not None and cancel.is_set():
                break
            if block.sizes.get("time", 0) == 0:
                continue
            time, raw, computed = _processed_block_arrays(block)
            orig_count += time.size
            time, raw, computed = _decimate_bundle(time, raw, computed, chunk_budget)
            if time.size:
                times.append(time)
                raws.append(raw)
                comps.append(computed)
        time, raw, computed, decimated = _concat_bundles(times, raws, comps, budget, orig_count)
        page = PlotPage(
            time=time,
            raw=raw,
            computed=computed,
            time_bounds=_bounds(time),
            decimated=decimated,
            has_prev=window.time_start is not None,
            has_next=window.time_end is not None,
        )
        if use_cache:
            _run_cache_put(key, page)
        lf.debug(
            "Output plot {}: {} pts (decimated={}) bounds={}",
            src.name,
            time.size,
            decimated,
            page.time_bounds,
        )
        return page
    except (OSError, KeyError, ValueError, TypeError):
        lf.warning("Output plot unavailable for {} group={}", src, tbl, exc_info=True)
        return _empty_plot_page()
    finally:
        try:
            if ds is not None:
                ds.close()
        finally:
            _NC_LOCK.release()


def _tsv_cache_key(paths: tuple[Path, ...], window: PlotWindow, budget: int) -> tuple:
    return (
        "tsv",
        tuple((str(path), _mtime(path)) for path in paths),
        window.time_start,
        window.time_end,
        budget,
        window.page_rows,
    )


def _tsv_block_arrays(frame: pd.DataFrame) -> tuple[np.ndarray, dict, dict]:
    """Map one processed TSV chunk to plot channels (already processed)."""
    time_col = "Time" if "Time" in frame.columns else str(frame.columns[0])
    time = pd.to_datetime(frame[time_col], errors="coerce").to_numpy("datetime64[ns]")
    raw = {
        name: np.asarray(pd.to_numeric(frame[name], errors="coerce"), dtype=float)
        for name in _RUN_RAW_VARS
        if name in frame
    }
    computed = {
        dst: np.asarray(pd.to_numeric(frame[src], errors="coerce"), dtype=float)
        for src, dst in _RUN_COMPUTED_MAP
        if src in frame
    }
    if ("Vabs" not in computed or "Direction" not in computed) and {"v", "u"} <= set(frame):
        v = np.asarray(pd.to_numeric(frame["v"], errors="coerce"), dtype=float)
        u = np.asarray(pd.to_numeric(frame["u"], errors="coerce"), dtype=float)
        computed.setdefault("Vabs", np.hypot(v, u))
        computed.setdefault("Direction", np.degrees(np.arctan2(u, v)) % 360.0)
    return time, raw, computed


# Single-row probes that verify a RowTimeMap seek before the window is read.
_SEEK_PROBES = 12


# A window read never goes below this many rows: probe overhead would dominate.
_MIN_READ_ROWS = 4_096


def _read_chunk_rows(row_map: RowTimeMap, window: PlotWindow, page_rows: int) -> int:
    """Rows per read chunk: bounded by the estimated size of the window, never a whole page.

    A narrow window (a top-up sliver) otherwise reads and parses a full
    ``page_rows`` chunk - seconds of work for a few hundred displayed points.
    The estimate may be off; the read loop keeps going until the window end, so
    a small chunk only means more iterations, never a lost window.
    """
    if not (window.time_start and window.time_end):
        return page_rows
    est = row_map.rows_for_span(window.time_start, window.time_end)
    if est is None:
        return page_rows
    return min(page_rows, max(_MIN_READ_ROWS, 2 * (est[1] - est[0])))  # one span of margin


def _probe_row_time(path: Path, skip: int) -> str | None:
    """Time of the first data row at *skip* (one row parsed), or ``None``."""
    try:
        frame = pd.read_csv(
            path,
            sep="\t",
            nrows=1,
            skiprows=range(1, skip + 1) if skip else None,  # data rows only: keep the header
            low_memory=False,
        )
    except (OSError, ValueError, TypeError):
        return None
    if frame.empty:
        return None
    time = pd.to_datetime(frame["Time" if "Time" in frame.columns else frame.columns[0]], errors="coerce")
    valid = time.dropna()
    return str(valid.iloc[0]) if len(valid) else None


def _seek_row(path: Path, row_map: RowTimeMap, start: str, chunk_rows: int) -> int:
    """Row offset to start reading from so the window start is never skipped.

    ``RowTimeMap`` only interpolates between anchors, so across bursts and gaps
    its estimate can be hours off.  One-row probes at the estimate give exact
    ``(row, time)`` anchors: the map re-interpolates from them - a measured
    local density instead of a far segment's slope - and the bounds proven by
    the probes bisect whatever error remains.  The result is always at or
    before the first row of *start*: a rough guess must never lose the
    beginning of the window.
    """
    target = _to_ns(start)
    span = row_map.rows_for_span(start, start)
    skip = max(0, (span[0] if span else 0) - chunk_rows)  # the estimate, one chunk of margin
    lo, hi = 0, None  # proven row bounds around the target; lo is always safe to read from
    for _ in range(_SEEK_PROBES):
        t = _to_ns(_probe_row_time(path, skip))
        if target is None or t is None:
            return lo  # an unreadable probe: keep the last proven bound
        row_map.anchor(skip, t)
        if t == target:
            return skip
        if t < target:
            lo = skip + 1
        else:
            hi = skip
        if hi is not None and hi <= lo:
            return lo
        est = row_map.time_to_row(start)
        nxt = max(lo if est is None else est, lo)
        skip = nxt if hi is None or lo <= nxt < hi else (lo + hi) // 2  # bisect a stray estimate
    return lo


def load_processed_tsv_page(
    paths: Sequence[str | Path],
    window: PlotWindow | None = None,
    *,
    max_points: int | None = None,
    use_cache: bool = True,
    cancel: threading.Event | None = None,
    on_partial: Callable[[PlotPage], None] | None = None,
) -> PlotPage:
    """Load one bounded output-source page from processed TSV file(s).

    Only rows inside *window* are materialised.  Split-period exports are
    concatenated from the files that contain the requested time span.  The
    data is already processed and rounded by ``ds_to_csv``; no coefficients,
    time correction or physical formulas are applied here.

    *on_partial* receives a cumulative preview after every loaded chunk so a
    long full-range read is visible while it runs (never called on a cache hit).
    """
    sources = tuple(Path(str(path)) for path in paths if path)
    if not sources:
        return _empty_plot_page()
    window = window or PlotWindow()
    budget = window.max_points if max_points is None else int(max_points)
    key = _tsv_cache_key(tuple(sorted(sources, key=lambda p: p.name)), window, budget)
    if use_cache and (hit := _run_cache_get(key)) is not None:
        lf.debug(
            "TSV output cache hit: files={} rows {}..{}", len(sources), window.time_start, window.time_end
        )
        return hit

    try:
        start = pd.Timestamp(window.time_start) if window.time_start else None
        end = pd.Timestamp(window.time_end) if window.time_end else None
    except (TypeError, ValueError):
        start = end = None

    times: list[np.ndarray] = []
    raws: list[dict] = []
    comps: list[dict] = []
    orig_count = 0
    seen_rows = 0
    chunk_rows = window.page_rows or 200_000
    pv_time = np.empty(0, dtype="datetime64[ns]")  # running preview, bounded by the budget
    pv_raw: dict = {}
    pv_comp: dict = {}
    for path in sorted(sources, key=lambda p: (p.name, _mtime(p))):
        if cancel is not None and cancel.is_set():
            break
        # Seek by the file's row map when the window is known: without it every
        # request re-reads the file from its first row.  Probe reads verify the
        # estimate (and refine the map) before the window is read, so a bad
        # estimate costs a few small reads instead of losing the window start.
        row_map = get_row_time_map(path)
        chunk_rows = _read_chunk_rows(row_map, window, window.page_rows or 200_000)
        skip = _seek_row(path, row_map, window.time_start, chunk_rows) if window.time_start else 0
        try:
            chunks = pd.read_csv(
                path,
                sep="\t",
                chunksize=chunk_rows,
                low_memory=False,
                skiprows=range(1, skip + 1) if skip else None,  # data rows only: keep the header
            )
        except (OSError, ValueError, TypeError):
            lf.warning("TSV output unavailable: {}", path, exc_info=True)
            continue
        seen_rows += skip
        past_end = False
        for frame in chunks:
            if cancel is not None and cancel.is_set():
                break
            if frame.empty:
                continue
            frame_start = seen_rows
            seen_rows += len(frame)  # raw rows scanned: the GUI turns this into chunk progress
            time, raw, computed = _tsv_block_arrays(frame)
            valid_t = time[~np.isnat(time)]
            if valid_t.size:  # exact anchors refine the map for the next seek
                row_map.update(frame_start, len(frame), str(valid_t.min()), str(valid_t.max()))
            valid = ~np.isnat(time)
            if start is not None or end is not None:
                if start is not None:
                    valid &= time >= np.datetime64(start.to_datetime64(), "ns")
                if end is not None:
                    valid &= time <= np.datetime64(end.to_datetime64(), "ns")
            if not valid.any():
                if (
                    end is not None
                    and np.isfinite(time.astype(np.int64)).any()
                    and time.max() > np.datetime64(end.to_datetime64(), "ns")
                ):
                    past_end = True
                continue
            time = time[valid]
            raw = {name: values[valid] for name, values in raw.items()}
            computed = {name: values[valid] for name, values in computed.items()}
            orig_count += time.size
            time, raw, computed = _decimate_bundle(time, raw, computed, budget)
            if time.size:
                times.append(time)
                raws.append(raw)
                comps.append(computed)
                if on_partial is not None:
                    # Extend the previous preview (already decimated to the budget)
                    # instead of rebuilding it from every loaded chunk: the GUI only
                    # shows the newest one, so a long read must not go quadratic.
                    pv_time, pv_raw, pv_comp, _ = _concat_bundles(
                        [pv_time, time], [pv_raw, raw], [pv_comp, computed], budget, orig_count
                    )
                    on_partial(
                        PlotPage(
                            time=pv_time,
                            raw=pv_raw,
                            computed=pv_comp,
                            time_bounds=_bounds(pv_time),
                            decimated=False,
                            has_prev=window.time_start is not None,
                            has_next=window.time_end is not None,
                            row_offset=seen_rows,  # scanned rows so far (progress, not paging)
                            row_count=chunk_rows,  # the read chunk size
                        )
                    )
            if past_end:
                break
        if past_end:
            break

    time, raw, computed, decimated = _concat_bundles(times, raws, comps, budget, orig_count)
    page = PlotPage(
        time=time,
        raw=raw,
        computed=computed,
        time_bounds=_bounds(time),
        decimated=decimated,
        has_prev=window.time_start is not None,
        has_next=window.time_end is not None,
    )
    cancelled = cancel is not None and cancel.is_set()
    if use_cache and not cancelled:  # a cancelled partial read must not poison the cache
        _run_cache_put(key, page)
    lf.debug(
        "TSV output {}: {} pts (decimated={}) bounds={} cancelled={}",
        len(sources),
        time.size,
        decimated,
        page.time_bounds,
        cancelled,
    )
    return page


# --------------------------------------------------------------------------- #
# Public loader
# --------------------------------------------------------------------------- #


def load_plot_page(
    path: str | Path,
    cfg: Mapping | None = None,
    window: PlotWindow | None = None,
    *,
    pcid: str = "",
    text_type: str | None = None,
    tbl: str = "",
    coefs: dict | None = None,
    prepared_coefs: dict | None = None,
    coef_zeroing_matrix: np.ndarray | None = None,
    use_cache: bool = True,
    cancel: threading.Event | None = None,
    on_partial: Callable[[PlotPage], None] | None = None,
) -> PlotPage:
    """Load and decimate one plot page for *path* over *window*.

    This is the only loading entry for non-Run plotting; it never writes and
    never materialises more than the requested window plus the display budget.
    CSV windows may be row-addressed (``row_offset``/``row_count``) so bursts
    do not distort navigation; loaded rows keep their own true time axis.

    Parameters
    ----------
    path
        Source file (CSV/TXT/NC/HDF5).
    cfg
        The unified config (plain mapping).  Its ``raw.time_ranges`` is
        overridden with *window*, ``load``/``coefficients`` drive the
        reader and coefficient resolution, ``processing.nan_out`` thresholds
        are applied.
    window
        View window; ``None`` means an open full range.
    pcid
        Probe id for coefficient resolution / table name.
    text_type
        Probe model letter for CSV parsing (defaults to *pcid* prefix or ``"i"``).
    tbl
        NC/HDF5 group/table.
    coefs
        Pre-resolved coefficients.  When ``None`` they are resolved from
        ``coefficients`` via :func:`tcm.incl_calc.coefs.get_coefs_from_cfg`.
    prepared_coefs
        Already prepared coefs from :func:`prepare_plot_coefs`; skips the
        per-page zeroing/azimuth pass.
    coef_zeroing_matrix
        Matrix paired with *prepared_coefs*.
    use_cache
        Return a cached page when unchanged (bounded point budget).
    on_partial
        Called with a cumulative preview after each loaded CSV chunk (grows
        left to right); the final page follows.  Never called on a cache hit.
    """
    cfg = dict(cfg or {})
    window = window or PlotWindow()
    text_type = text_type or (pcid[:1] if pcid else select_path(cfg, "raw.text_type") or "i")
    src = Path(path)

    key = _cache_key(
        src,
        window,
        prepared_coefs,
        coef_zeroing_matrix,
        cfg_processing=select_path(cfg, "processing"),
        text_type=text_type,
    )
    if use_cache and (hit := _cache_get(key)) is not None:
        lf.debug(
            "plot page cache hit: {} rows={} [{}, {}]",
            src.name,
            window.row_offset,
            window.time_start,
            window.time_end,
        )
        return hit

    suffix = _source_suffix(src)
    if not tbl and pcid:
        from tcm import format as tcm_format

        tbl = tcm_format.pcid_to_raw_name(pcid)
    if suffix in _constants.EXT_CSV:
        data = _load_csv(
            src,
            cfg,
            window,
            pcid,
            text_type,
            coefs,
            prepared_coefs=prepared_coefs,
            coef_zeroing_matrix=coef_zeroing_matrix,
            cancel=cancel,
            on_partial=(
                (lambda part: on_partial(_page_from_data(part, window))) if on_partial is not None else None
            ),
        )
    elif suffix in _constants.EXT_BINARY:
        with _NC_LOCK:  # one HDF5 open/read/close at a time across plot workers
            data = _load_nc_like(
                src,
                cfg,
                window,
                pcid,
                text_type,
                coefs,
                tbl,
                lazy=suffix in _constants.EXT_NC,
                prepared_coefs=prepared_coefs,
                coef_zeroing_matrix=coef_zeroing_matrix,
                cancel=cancel,
            )
    else:
        raise ValueError(f"Unsupported plot source extension: {suffix!r}")

    page = _page_from_data(data, window)
    if use_cache:
        _cache_put(key, page)
    lf.debug(
        "plot page {}: {} pts (decimated={}) rows={}..{} filled={} bounds={}",
        src.name,
        data.time.size,
        data.decimated,
        data.row_offset,
        None if data.row_offset is None else data.row_offset + (data.row_count or 0),
        data.filled_rows,
        page.time_bounds,
    )
    return page


def _page_from_data(data: _PageData, window: PlotWindow) -> PlotPage:
    """Wrap loader arrays with paging flags (shared by the final page and previews)."""
    bounds = _bounds(data.time)
    if data.row_offset is not None:
        has_prev = data.row_offset > 0
        has_next = data.filled_rows is not None and data.filled_rows >= (data.row_count or 0)
    else:
        has_prev = window.time_start is not None
        has_next = window.time_end is not None
    return PlotPage(
        time=data.time,
        raw=data.raw,
        computed=data.computed,
        time_bounds=bounds,
        decimated=data.decimated,
        has_prev=has_prev,
        has_next=has_next,
        row_offset=data.row_offset,
        row_count=data.row_count,
        filled_rows=data.filled_rows,
        anchors=data.anchors,
    )


def _bounds(time: np.ndarray) -> tuple[str, str]:
    """(min, max) sample time as ISO-8601 seconds; ``("", "")`` when no valid samples.

    ISO text is the serialisation boundary of a page: plain ``str`` keeps logs and
    comparisons readable, while ``datetime64``/NaT stay internal.  The input is
    datetime64 here - loaders normalise non-datetime time at their parsing boundary
    (see :func:`tcm._xr.physical.plot_bundle`).
    """
    t = time[~np.isnat(time)]  # nanmin/nanmax are not portable on datetime64
    try:
        lo, hi = np.datetime_as_string([t.min(), t.max()], unit="s").tolist()
    except ValueError:  # zero-size reduction: empty page or all-NaT time
        return "", ""
    return lo, hi
