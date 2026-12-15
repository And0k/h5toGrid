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

from tcm._xr import physical
from tcm._xr.plot import decimate as _decimate
from tcm._xr.plot import decimate_arrays as _decimate_arrays

from .model import Trace


class PlotSource(StrEnum):
    """Which dataset the legend and plot display."""

    RAW = "raw"
    LIVE_CALC = "live calc"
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
    "P_counts",
    "Temp",
    "TempP",
    "Battery",
)
# Math-notation labels for computed channels (raw sensor names stay verbatim).
CHANNEL_LABELS: dict[str, str] = {
    "Vn": "v",
    "Ve": "u",
    "Vabs": "|V|",
    "Direction": "Ψ°",
    "Inclination": "θ°",
    "GsumMinus1": "|G| -1",
    "Ax": "Gx",
    "Ay": "Gy",
    "Az - 1": "Gz -1",
    "Mx": "Hx",
    "My": "Hy",
    "Mz": "Hz",
    "Ax - Az": "Gx-Gz",
    "Mx - My": "Hx-Hy",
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
    "TempP": "#bcbd22",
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
    cfg_in = cfg if isinstance(cfg, dict) else {}
    path = cfg_in.get("input", {}).get("path") if isinstance(cfg_in.get("input"), dict) else None
    data = PlotData(
        path=Path(str(path or cfg_in.get("path") or "")),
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
    bundle = physical.plot_bundle(ds, coefs=(cfg_in or {}).get("coefs") or {})
    return plot_data_from_bundle(bundle, cfg_in)


def _merge_channels(parts, lens, idx):
    """Concatenate per-part channel dicts (missing keys → NaN) and select *idx*."""
    keys = set().union(*(p.keys() for p in parts))
    return {
        k: np.concatenate([p.get(k, np.full(n, np.nan)) for p, n in zip(parts, lens, strict=True)])[idx]
        for k in keys
    }


def _epoch_pair(time: np.ndarray) -> tuple[float, float]:
    """First/last sample as epoch seconds (datetime64 or numeric X)."""
    if time.dtype.kind == "M":
        ns = time.astype("datetime64[ns]").astype(np.int64)
        return float(ns[0]) / 1e9, float(ns[-1]) / 1e9
    return float(time[0]), float(time[-1])


def merge_pages(old: PlotData | None, new: PlotData, *, keep=None, cap=None) -> PlotData:
    """Union of two consecutive pages of one source: a sparse page never erases drawn data.

    Paging is approximate, so a small pan can land on a chunk holding only a few
    samples of the view; showing it alone makes the trace collapse or vanish.
    Only overlapping pages merge (a page far from the old window is a genuine
    move and replaces it) - unless that far page misses the view while the old
    data still hits it: a wrong row estimate must never blank the plot.
    Samples are deduplicated by time with *new* winning, pruned to one extra
    view span around *keep*, and bounded to *cap* samples by extrema-preserving
    decimation so the whole span stays covered, not just its edges.
    """
    if old is None or not old.time.size or not new.time.size:
        return new
    if max(old.time[0], new.time[0]) > min(old.time[-1], new.time[-1]):  # disjoint windows
        if keep is not None:
            k0, k1 = sorted(float(v) for v in keep)
            old0, old1 = _epoch_pair(old.time)
            new0, new1 = _epoch_pair(new.time)
            if old0 <= k1 and old1 >= k0 and not (new0 <= k1 and new1 >= k0):
                return old  # the new page is out of view: keep what is drawn
        return new
    time = np.concatenate([old.time, new.time])
    order = np.argsort(time, kind="stable")  # equal stamps: old sorts before new
    time = time[order]
    last = np.flatnonzero(np.append(time[1:] != time[:-1], True))  # keep the later duplicate (new)
    idx, time = order[last], time[last]
    raw = _merge_channels((old.raw, new.raw), (old.time.size, new.time.size), idx)
    computed = _merge_channels((old.computed, new.computed), (old.time.size, new.time.size), idx)
    t = time.astype("datetime64[ns]").astype(np.int64) / 1e9 if time.dtype.kind == "M" else time.astype(float)
    sel = np.arange(time.size)
    if keep is not None:
        x0, x1 = sorted(float(v) for v in keep)
        span = x1 - x0
        sel = np.flatnonzero((t >= x0 - span) & (t <= x1 + span))
    if cap and sel.size > cap:
        # Bound memory without losing coverage: extrema-preserving decimation over
        # the kept span (nearest-to-view pruning blanked the middle between two
        # dense edge clusters).
        time_c, merged, _ = _decimate_arrays(
            time[sel],
            {
                **{k: v[sel] for k, v in raw.items()},
                **{f"__c__{k}": v[sel] for k, v in computed.items()},
            },
            cap,
        )
        return PlotData(
            path=new.path,
            time=time_c,
            raw={k: v for k, v in merged.items() if not k.startswith("__c__")},
            computed={k[len("__c__") :]: v for k, v in merged.items() if k.startswith("__c__")},
            row_offset=new.row_offset,
            row_count=time_c.size,
        )
    return PlotData(
        path=new.path,
        time=time[sel],
        raw={k: v[sel] for k, v in raw.items()},
        computed={k: v[sel] for k, v in computed.items()},
        row_offset=new.row_offset,
        row_count=int(sel.size),
    )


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
