"""Thin adapter from loaded bundles/pages to sheet-plot traces.

All physics lives in :mod:`tcm._xr.physical`; all windowing/decimation lives in
:mod:`tcm._xr.plot`.  This module only selects channels, converts to NumPy
arrays and builds :class:`Trace` objects — no CSV parsing or formulas.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd
from utils import log_init

from tcm import config, to_omegaconf
from tcm._xr import physical
from tcm._xr.plot import decimate as _decimate
from tcm._xr.plot import decimate_arrays as _decimate_arrays

from .model import Trace

_lf = log_init.LoggingStyleAdapter(__name__)


def _span_text(a: float, b: float) -> str:
    """Epoch span for logs as ISO time (matches the sheet's gesture lines)."""
    return "..".join(str(np.datetime64(int(v * 1e9), "ns"))[:19] for v in (a, b))


class PlotSource(StrEnum):
    """Which dataset the legend and plot display."""

    RAW = "raw"  # raw channels of the original input file (exactly that file)
    LIVE_TXT = "live calc txt"  # computed channels of the original text file
    RAW_NC = "raw nc"  # raw channels of the covering raw NC (text input only)
    LIVE_CALC = "live calc"  # computed channels of the best raw source (raw NC pair)

    @property
    def is_raw(self) -> bool:
        """Raw-channel entries, one per source file (the pairs' first member)."""
        return self in (PlotSource.RAW, PlotSource.RAW_NC)

    @property
    def is_live(self) -> bool:
        """Computed (live-calc) entries, one per source file (the pairs' second member)."""
        return self in (PlotSource.LIVE_CALC, PlotSource.LIVE_TXT)

    @property
    def is_original(self) -> bool:
        """Entries reading the original input file exactly (the text pair)."""
        return self in (PlotSource.RAW, PlotSource.LIVE_TXT)

    OUTPUT = "output"
    CUSTOM = "custom"


RAW_CHANNEL_ORDER: tuple[str, ...] = (
    "Ax",
    "Ay",
    "Az",
    "Mx",
    "My",
    "Mz",
    "P_counts",
    "Temp",
    "TempP",
    "Battery",
)
COMPUTED_CHANNEL_ORDER: tuple[str, ...] = (
    "Ve",
    "Vn",
    "Vabs",
    "Direction",
    "Inclination",
    "GsumMinus1",
    "Ax",
    "Ay",
    "Az - 1",
    "Mx",
    "My",
    "Mz",
    "Pressure",
    "T",
    "Tp",
)
# View spans kept around the view when merging pages: memory is bounded by the
# extrema-preserving cap anyway, and one span lost the drawn side on a longer pan.
_KEEP_SPANS = 4

# Math-notation labels for computed channels (raw sensor names stay verbatim).
CHANNEL_LABELS: dict[str, str] = {
    "Vn": "v",
    "Ve": "u",
    "Vabs": "|V|",
    "Direction": "Ψ°",
    "Inclination": "θ°",
    "GsumMinus1": "|G| - 1",
    "Ax": "Gx",
    "Ay": "Gy",
    "Az - 1": "Gz - 1",
    "Mx": "Hx",
    "My": "Hy",
    "Mz": "Hz",
    "Ax - Az": "Gx-Gz",
    "Mx - My": "Hx-Hy",
    "Pressure": "P",  # the physical pressure, not the raw P_counts column
}
CHANNEL_COLORS: dict[str, str] = {
    "Ve": "#1f77b4",
    "Vn": "#ff7f0e",
    "Vabs": "#2ca02c",
    "Direction": "#d62728",
    "GsumMinus1": "#9467bd",
    "Inclination": "#8c564b",
    "Ax": "#1f77b4",
    "Ay": "#ff7f0e",
    "Az": "#2ca02c",
    "Az - 1": "#2ca02c",
    "Mx": "#d62728",
    "My": "#9467bd",
    "Mz": "#8c564b",
    "P_counts": "#e377c2",
    "Pressure": "#e377c2",
    "Temp": "#7f7f7f",
    "T": "#7f7f7f",
    "TempP": "#bcbd22",
    "Tp": "#bcbd22",
    "Battery": "#17becf",
}


@dataclass(slots=True)
class PlotData:
    """Loaded trace arrays for one base or persisted-output page."""

    path: Path
    time: np.ndarray
    raw: dict[str, np.ndarray]
    computed: dict[str, np.ndarray]
    row_offset: int | None = None
    row_count: int = 0

    @property
    def has_data(self) -> bool:
        return bool(self.time.size)


def _downsample_data(data: PlotData, max_points: int | None) -> PlotData:
    """Decimate all raw/computed channels on a shared index off the main thread."""
    if not max_points or data.time.size <= max_points or not (data.raw or data.computed):
        return data
    arrays = {
        **data.raw,
        **{f"__c__{name}": values for name, values in data.computed.items()},
    }
    time, merged, _ = _decimate_arrays(data.time, arrays, max_points)
    return PlotData(
        path=data.path,
        time=time,
        raw={k: v for k, v in merged.items() if not k.startswith("__c__")},
        computed={k[len("__c__") :]: v for k, v in merged.items() if k.startswith("__c__")},
        row_offset=data.row_offset,
        row_count=len(time),
    )


def plot_data_from_bundle(bundle, cfg: object = None, *, max_points: int | None = None) -> PlotData | None:
    """Build :class:`PlotData` from a ``physical.plot_bundle`` result dict.

    *max_points* decimates here, in the worker that builds the bundle, so the
    GUI main thread only creates traces/renders an already-bounded array set.
    """
    if not isinstance(bundle, dict):
        return None
    time = np.asarray(bundle.get("time"))
    if not time.size:
        return None
    if time.dtype.kind != "M":
        time = pd.to_datetime(time, errors="coerce").to_numpy("datetime64[ns]")
    raw = {k: np.asarray(v, dtype=float) for k, v in (bundle.get("raw") or {}).items()}
    computed = {k: np.asarray(v, dtype=float) for k, v in (bundle.get("computed") or {}).items()}
    order = np.argsort(time, kind="stable")
    if time.size > 1 and (np.diff(time[order]) < np.timedelta64(0, "ns")).any():
        time = time[order]
        raw = {k: v[order] for k, v in raw.items()}
        computed = {k: v[order] for k, v in computed.items()}
    cfg_map = cfg if isinstance(cfg, dict) else {}
    path = to_omegaconf.select_path(cfg_map, "raw.path")
    data = PlotData(
        path=Path(str(path or "")),
        time=time,
        raw=raw,
        computed=computed,
        row_count=len(time),
    )
    return _downsample_data(data, max_points)


def plot_data_from_page(page, path: object = None) -> PlotData | None:
    """Wrap a ``tcm._xr.plot.PlotPage`` as :class:`PlotData` (no recompute)."""
    if page is None or not getattr(page, "time", np.empty(0)).size:
        return None
    return PlotData(
        path=Path(str(path or "")),
        time=page.time,
        raw=dict(page.raw),
        computed=dict(page.computed),
        row_offset=getattr(page, "row_offset", None),
        row_count=int(page.time.size),
    )


def plot_data_from_dataset(ds, cfg_in: dict) -> PlotData | None:
    """Build plot arrays from Run's ``xr.Dataset`` via the shared bundle path."""
    if ds is None:
        return None
    coefs = config.flatten_prepare(to_omegaconf.select_path(cfg_in, "coefficients"))
    cfg_processing = to_omegaconf.select_path(cfg_in, "processing")
    bundle = physical.plot_bundle(ds, coefs=coefs, cfg_processing=cfg_processing)
    return plot_data_from_bundle(bundle, cfg_in)


def _merge_channels(parts, lens, idx):
    """Concatenate per-part channel dicts (missing keys → NaN) and select *idx*."""
    keys = set().union(*(p.keys() for p in parts))
    return {
        k: np.concatenate([p.get(k, np.full(n, np.nan)) for p, n in zip(parts, lens, strict=True)])[idx]
        for k in keys
    }


def epoch_pair(time: np.ndarray) -> tuple[float, float]:
    """First/last sample as epoch seconds (datetime64 or numeric X)."""
    if time.dtype.kind == "M":
        ns = time.astype("datetime64[ns]").astype(np.int64)
        return float(ns[0]) / 1e9, float(ns[-1]) / 1e9
    return float(time[0]), float(time[-1])


def _epochs(time: np.ndarray) -> np.ndarray:
    """Epoch seconds of every sample (datetime64 or numeric X)."""
    if time.dtype.kind == "M":
        return time.astype("datetime64[ns]").astype(np.int64) / 1e9
    return time.astype(float)


def _subset(data: PlotData, keep: np.ndarray) -> PlotData:
    """*data* restricted to *keep* samples (every channel sliced alike)."""
    return PlotData(
        path=data.path,
        time=data.time[keep],
        raw={k: v[keep] for k, v in data.raw.items()},
        computed={k: v[keep] for k, v in data.computed.items()},
        row_offset=data.row_offset,
        row_count=int(keep.sum()),
    )


def _background_budget(cap) -> int:
    """Samples kept for data outside the view: a share of the memory budget."""
    return max(2, (cap or 2000) // 8)


def _thin(data: PlotData, budget: int) -> PlotData:
    """*data* kept within *budget* samples: evenly spaced, endpoints kept."""
    if data.time.size <= budget:
        return data
    idx = np.unique(np.linspace(0, data.time.size - 1, budget).round().astype(int))
    _lf.debug("thin: {} -> {} samples of {}", data.time.size, idx.size, _span_text(*epoch_pair(data.time)))
    return _subset(data, idx)


def _union(old: PlotData, new: PlotData) -> PlotData:
    """Time-sorted union of two pages, *new* winning equal stamps."""
    time = np.concatenate([old.time, new.time])
    order = np.argsort(time, kind="stable")  # equal stamps: old sorts before new
    time = time[order]
    last = np.flatnonzero(np.append(time[1:] != time[:-1], True))  # keep the later duplicate (new)
    idx = order[last]
    sizes = (old.time.size, new.time.size)
    return PlotData(
        path=new.path,
        time=time[last],
        raw=_merge_channels((old.raw, new.raw), sizes, idx),
        computed=_merge_channels((old.computed, new.computed), sizes, idx),
        row_offset=new.row_offset,
        row_count=last.size,
    )


def merge_pages(old: PlotData | None, new: PlotData, *, keep=None, cap=None) -> PlotData:
    """Union of two consecutive pages of one source: a sparse page never erases drawn data.

    Paging is approximate, so a small pan can land on a chunk holding only a few
    samples of the view; showing it alone makes the trace collapse or vanish.
    Only overlapping pages merge (a page far from the old window is a genuine
    move: the old one is kept as a background) - unless both pages still cover
    the view: panning past a page edge must not drop the side that is still
    drawn - and if the far page misses the view while the old data still hits
    it, the old data is kept: a wrong row estimate must never blank the plot.
    Samples are deduplicated by time with *new* winning; data around *keep*
    stays at full resolution while the rest is kept but thinned to a background
    share of *cap*, and the result is bounded to *cap* by extrema-preserving
    decimation - memory is bounded, coverage is never lost.
    """
    if old is None or not old.time.size or not new.time.size:
        _lf.debug(
            "merge: one side empty (old={} new={}) -> new",
            0 if old is None else old.time.size,
            new.time.size,
        )
        return new
    if max(old.time[0], new.time[0]) > min(old.time[-1], new.time[-1]):  # disjoint windows
        if keep is None:
            _lf.debug("merge: disjoint, no view -> new only")
            return new
        k0, k1 = sorted(float(v) for v in keep)
        old0, old1 = epoch_pair(old.time)
        new0, new1 = epoch_pair(new.time)
        h0, h1 = k0 - (k1 - k0), k1 + (k1 - k0)  # the same halo the overlap branch keeps
        old_hits, new_hits = old0 <= h1 and old1 >= h0, new0 <= h1 and new1 >= h0
        _lf.debug(
            "merge: disjoint old={} {} new={} {} halo={} hits=({},{})",
            old.time.size,
            _span_text(old0, old1),
            new.time.size,
            _span_text(new0, new1),
            _span_text(h0, h1),
            old_hits,
            new_hits,
        )
        if old_hits and not new_hits:
            return old  # the new page is out of view: keep what is drawn
        if not (old_hits and new_hits):
            # a genuine move: the old page is not discarded, it stays as a background
            return _union(_thin(old, _background_budget(cap)), new)
    union = _union(old, new)
    t = _epochs(union.time)
    sel = np.arange(union.time.size)
    if keep is not None:
        x0, x1 = sorted(float(v) for v in keep)
        span = x1 - x0
        # The view keeps several spans at full detail: one span lost the drawn side
        # on a single longer pan - the next pan back then showed gray where data had been.
        near = np.flatnonzero((t >= x0 - _KEEP_SPANS * span) & (t <= x1 + _KEEP_SPANS * span))
        far = np.flatnonzero((t < x0 - _KEEP_SPANS * span) | (t > x1 + _KEEP_SPANS * span))
        if far.size:
            budget = min(far.size, _background_budget(cap))
            far = far[np.unique(np.linspace(0, far.size - 1, budget).round().astype(int))]  # kept, thinned
        sel = np.sort(np.concatenate([near, far]))
        _lf.debug(
            "merge: union kept={} of {} ({} near, {} background) around {}",
            sel.size,
            union.time.size,
            near.size,
            far.size,
            _span_text(x0, x1),
        )
    part = _subset(union, sel)
    if cap and part.time.size > cap:
        # Bound memory without losing coverage: extrema-preserving decimation over
        # the kept span (nearest-to-view pruning blanked the middle between two
        # dense edge clusters).
        _lf.debug("merge: union kept={} -> capped to {}", part.time.size, cap)
        time_c, merged, _ = _decimate_arrays(
            part.time,
            {**part.raw, **{f"__c__{k}": v for k, v in part.computed.items()}},
            cap,
        )
        return PlotData(
            path=part.path,
            time=time_c,
            raw={k: v for k, v in merged.items() if not k.startswith("__c__")},
            computed={k[len("__c__") :]: v for k, v in merged.items() if k.startswith("__c__")},
            row_offset=part.row_offset,
            row_count=time_c.size,
        )
    return part


def replace_span(old: PlotData | None, new: PlotData) -> PlotData | None:
    """*old* without its samples inside *new*'s time span, when *new* is denser there.

    A finer page supersedes the coarse overview under it - mixing two
    resolutions in one view reads as a broken trace.  A sparse page (an
    approximate row estimate) is never allowed to erase drawn samples, so it
    keeps *old* whole and lets :func:`merge_pages` protect the view instead.
    """
    if old is None or not old.time.size or not new.time.size:
        return old
    n0, n1 = epoch_pair(new.time)
    t = _epochs(old.time)
    inside = (t >= n0) & (t <= n1)
    if inside.sum() >= new.time.size:  # not denser than what is drawn: keep everything
        _lf.debug("replace: kept all {} (new {} is not denser)", old.time.size, new.time.size)
        return old
    _lf.debug("replace: dropped {} of {} inside {}", int(inside.sum()), old.time.size, _span_text(n0, n1))
    return _subset(old, ~inside)


def add_res_span(spans: list[tuple[float, float, float]], span, resolution: float) -> list:
    """*spans* with *span* recorded at *resolution* (s per sample); the better detail wins.

    A later wide overview page must not downgrade a region a detailed page
    already loaded: on overlap the smaller seconds-per-sample survives, so the
    result is one non-overlapping interval per elementary piece.
    """
    all_spans = [*spans, (*sorted(float(v) for v in span), float(resolution))]
    edges = sorted({e for s0, s1, _ in all_spans for e in (s0, s1)})
    out: list[tuple[float, float, float]] = []
    for x0, x1 in zip(edges[:-1], edges[1:]):
        cover = [r for s0, s1, r in all_spans if s0 <= x0 and s1 >= x1]
        if not cover:
            continue
        if out and out[-1][1] == x0 and out[-1][2] == (r := min(cover)):
            out[-1] = (out[-1][0], x1, r)  # coalesce: adjacent pieces of one resolution stay one span
        else:
            out.append((x0, x1, min(cover)))
    return out


def unresolved_parts(spans, view, needed: float) -> tuple[tuple[float, float], ...]:
    """Parts of *view* not covered by a span at *needed* (s per sample) resolution or better."""
    x0, x1 = sorted(float(v) for v in view)
    gaps, cursor = [], x0
    for s0, s1, r in sorted(spans):
        if s1 <= cursor or s0 >= x1 or r > needed:  # out of view or too coarse: no help
            continue
        if s0 > cursor:
            gaps.append((cursor, min(s0, x1)))
        cursor = max(cursor, s1)
        if cursor >= x1:
            break
    if cursor < x1:
        gaps.append((cursor, x1))
    return tuple((a, b) for a, b in gaps if a < b)


def count_within(data: PlotData | None, xlim) -> int:
    """Samples of *data* inside *xlim* (epoch seconds): a preview that adds none is a no-op."""
    if data is None or not data.time.size:
        return 0
    x0, x1 = sorted(float(v) for v in xlim)
    if data.time.dtype.kind == "M":
        t = data.time.astype("datetime64[ns]")
        lo, hi = (np.datetime64(int(v * 1e9), "ns") for v in (x0, x1))
    else:
        t, lo, hi = data.time.astype(float), x0, x1
    return int(np.searchsorted(t, hi, "right") - np.searchsorted(t, lo, "left"))


def channel_names(data: PlotData | None, *, raw: bool = False) -> tuple[str, ...]:
    """Channels present in *data* for the selected raw/computed mode."""
    if data is None:
        return ()
    source, order = (data.raw, RAW_CHANNEL_ORDER) if raw else (data.computed, COMPUTED_CHANNEL_ORDER)
    return tuple(name for name in order if name in source)


def channel_label(name: str, *, raw: bool = False) -> str:
    """GUI label for a channel; computed values use mathematical notation."""
    return name if raw else CHANNEL_LABELS.get(name, name)


def _downsample(
    time: np.ndarray, values: np.ndarray, max_points: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """Extrema-preserving final display rasterization (shared with ``_xr.plot``)."""
    if not max_points:
        return time, values
    return _decimate(time, values, max_points)


def traces_for(
    data: PlotData,
    selected: set[str],
    *,
    raw: bool = False,
    max_points: int | None = None,
) -> list[Trace]:
    """Build traces for selected channels in the requested raw/computed mode."""
    source, order = (data.raw, RAW_CHANNEL_ORDER) if raw else (data.computed, COMPUTED_CHANNEL_ORDER)
    return [
        Trace(
            *_downsample(data.time, source[name], max_points),
            channel_label(name, raw=raw),
            CHANNEL_COLORS.get(name),
        )
        for name in order
        if name in selected and name in source
    ]


def default_selection(data: PlotData | None, *, raw: bool) -> set[str]:
    """Default checked channels: the first two available ones for this source."""
    return set(channel_names(data, raw=raw)[:2])
