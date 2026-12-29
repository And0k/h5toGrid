"""Data model and pure helpers for the interactive sheet time plot.

The module owns the trace representation, theme variables, time-axis
conversion and the processing-window placement rules.  Tk rendering lives in
:mod:`tcm_gui.plot.core`; raw-data loading lives in :mod:`tcm_gui.plot.data`.
"""

from __future__ import annotations

import colorsys
from dataclasses import dataclass
from datetime import datetime
from itertools import batched

import numpy as np

_PALETTE = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#999999",
)  # Okabe-Ito, CVD-safe
_PALETTE_DARK = (
    "#56B4E9",
    "#E69F00",
    "#2FD1A5",
    "#E8A0C8",
    "#F0E442",
    "#7FA8FF",
    "#BBBBBB",
)  # lifted for dark bg
_PHI = 0.6180339887498949  # golden-ratio conjugate
_LINE_CYCLE = 8  # window-line colours before the cycle repeats
_PRESELECT_MIN = 16  # samples per pixel column above which M4 pays off
_UNIT_S = {"ms": 1e-3, "s": 1.0, "m": 60.0, "h": 3600.0, "D": 86400.0, "M": 2629746.0, "Y": 31556952.0}
_TIME_STEPS = tuple(
    (unit, k)
    for unit, ks in (
        ("ms", (1, 2, 5, 10, 20, 50, 100, 200, 500)),
        ("s", (1, 2, 5, 10, 15, 30)),
        ("m", (1, 2, 5, 10, 15, 30)),
        ("h", (1, 2, 3, 6, 12)),
        ("D", (1, 2, 5, 10)),
        ("M", (1, 3, 6)),
        ("Y", (1, 2, 5, 10, 20, 50, 100)),
    )
    for k in ks
)
_DT_UNIT = {"ms": "ms", "s": "s", "m": "m", "h": "m", "D": "D"}  # tick string resolution


@dataclass(frozen=True, slots=True)
class Colors:
    """Theme variables; ``None`` fields fall back to ``sheet.ops`` values."""

    bg: str | None = None
    fg: str | None = None
    grid: str | None = None
    axis: str | None = None
    shade: str = "#FFE680"
    shade_alpha: float = 0.3
    traces: tuple[str, ...] = _PALETTE
    rubber: str | None = None
    hover_bg: str | None = None
    hover_fg: str | None = None


LIGHT = Colors()
DARK = Colors(shade="#8A6D00", shade_alpha=0.35, traces=_PALETTE_DARK)


@dataclass(slots=True)
class Trace:
    """One line; ``x`` datetime-like or numeric, ``y`` numeric, equal-length 1-D."""

    x: object
    y: object
    label: str = ""
    color: str | None = None


@dataclass(slots=True)
class _Line:
    """Normalised :class:`Trace` with float geometry and cached extents."""

    x: np.ndarray
    xf: np.ndarray
    y: np.ndarray
    label: str
    color: str | None
    is_time: bool
    has_nan: bool
    ylo: float
    yhi: float


def x_float(x):
    """Return ``(original ndarray, float64 coordinates, is_time)`` for *x*."""
    x = np.asarray(x)
    if x.dtype.kind == "O":
        x = x.astype("datetime64[ns]")
    if x.dtype.kind != "M":
        return x, x.astype(float), False
    ns = x.astype("datetime64[ns]")
    return x, np.where(np.isnat(ns), np.nan, ns.astype(np.int64) / 1e9), True


def prepare(trace):
    """Validate, drop non-finite X, stable-sort by X and cache extents."""
    (x, xf, is_time), y = x_float(trace.x), np.asarray(trace.y)
    if not (x.ndim == y.ndim == 1 and x.size == y.size):
        raise ValueError("each trace needs equal-length 1-D x and y arrays")
    y = y if y.dtype.kind == "f" else y.astype(float)
    if not (ok := np.isfinite(xf)).all():
        x, xf, y = x[ok], xf[ok], y[ok]
    if (np.ediff1d(xf) < 0).any():
        order = np.argsort(xf, kind="stable")
        x, xf, y = x[order], xf[order], y[order]
    return _Line(
        x=x,
        xf=xf,
        y=y,
        label=trace.label,
        color=trace.color,
        is_time=is_time,
        has_nan=bool(np.isnan(y).any()),
        ylo=float(np.fmin.reduce(y, initial=np.nan)),
        yhi=float(np.fmax.reduce(y, initial=np.nan)),
    )


def widen(lo, hi, *, floor=0.0, frac=0.0):
    """Return sorted ``(lo, hi)`` padded to at least *floor* with *frac* span."""
    lo, hi = sorted((float(lo), float(hi)))
    span = max(hi - lo, floor, 1e-12 * max(abs(lo), abs(hi), 1.0))
    mid = 0.5 * (lo + hi)
    return mid - span * (0.5 + frac), mid + span * (0.5 + frac)


def window_color(i, *, dark):
    """Colour of the i-th window line."""
    hue, light = (0.08 + (i % _LINE_CYCLE) * _PHI) % 1.0, (0.66 if dark else 0.38) + 0.08 * (i % 2)
    return "#{:02x}{:02x}{:02x}".format(*(round(255 * v) for v in colorsys.hls_to_rgb(hue, light, 0.85)))


def format_x(value):
    """Original X sample → cell text (whole seconds always spelled; fraction kept trimmed)."""
    if isinstance(value, np.datetime64):
        s = np.datetime_as_string(value, unit="s").replace("T", " ")
        if np.isnat(value):
            return s
        frac = int(value.astype("datetime64[ns]").astype(np.int64) % 1_000_000_000)
        return s + (f".{frac:09d}".rstrip("0") if frac else "")
    return str(value.item())


def parse_cell(value, *, is_time):
    """Cell content → float X (time axis: seconds since epoch) or ``None``."""
    try:
        if isinstance(value, str):
            value = value.strip().replace(" ", "T", 1)
            value = (np.datetime64(value) if is_time else float(value)) if value else None
        x = np.nan if value is None else np.asarray(x_float(value)[1]).item()
    except (ValueError, TypeError):
        return None
    return x if np.isfinite(x) else None


def encode_cell(xo, like=None):
    """Original sample X → cell of the kind of *like* (datetime fraction preserved).

    A ``datetime64`` sample is always spelled by :func:`format_x` (fraction
    kept, trailing zeros trimmed: ``.600000`` → ``.6``, exact seconds stay
    plain): returning the raw sample (or one cast to *like*'s unit) would leak
    the unit's zero fraction (``.000``/``.000000``) into the sheet cell and its
    editor, and truncating would silently move the boundary the user clicked.
    """
    match like:
        case str() | np.datetime64():
            return format_x(xo)
        case datetime():
            dt = xo.astype("datetime64[us]").item()
            try:
                return type(like)(dt)
            except TypeError:
                return dt
        case _:
            return format_x(xo) if isinstance(xo, np.datetime64) else xo


def nearest(line, xd):
    """Index of the sample of *line* closest to X *xd*."""
    i = int(np.searchsorted(line.xf, xd))
    return min((j for j in (i - 1, i) if 0 <= j < line.xf.size), key=lambda j: abs(line.xf[j] - xd))


def _trials(sub, t):
    """Candidate placements of *t* among cells *sub* → ``(q, sub')`` best first."""
    s = max((i + 1 for i, e in enumerate(sub) if e is not None and e[0] <= t), default=0)
    for e in sorted(
        (i for i, c in enumerate(sub) if c is None), key=lambda i: (i - s if i >= s else s - 1 - i, i < s)
    ):
        yield (
            (s, [*sub[:s], None, *sub[s:e], *sub[e + 1 :]])
            if e >= s
            else (s - 1, [*sub[:e], *sub[e + 1 : s], None, *sub[s:]])
        )
    yield from (
        (q, [*sub]) for q in sorted((i for i, e in enumerate(sub) if e), key=lambda i: abs(sub[i][0] - t))
    )


def place_value(entries, t, obj, *, slots=None, prefer=None):
    """Insert ``(t, obj)`` keeping defined values sorted → ``(entries', index)``.

    ``prefer`` (one of *slots*) is tried first as a direct in-place replacement
    — no shuffle — so a run of clicks fills the selected cells in the caller's
    slot order; when that would invert the order the sorted trials below win.
    """
    new = list(entries)
    idx = list(range(len(new))) if slots is None else sorted(slots)
    if slots is None and all(new):
        new.append(None)
        idx.append(len(new) - 1)
    sub = [new[i] for i in idx]

    def _placed(cand):
        trial = list(new)
        for i, e in zip(idx, cand, strict=True):
            trial[i] = e
        return trial if (np.ediff1d([e[0] for e in trial if e]) >= 0).all() else None

    if prefer is not None and prefer in idx:
        cand = [*sub]
        cand[idx.index(prefer)] = (t, obj)
        if (trial := _placed(cand)) is not None:
            return trial, prefer
    for q, cand in _trials(sub, t):
        cand[q] = (t, obj)
        if (trial := _placed(cand)) is not None:
            return trial, idx[q]
    return None


def windows_from_values(vals, *, lo, hi):
    """``[start1, end1, …]`` → windows ``[(a, b)]`` with ``a <= b``."""
    wins = []
    for j, pair in enumerate(batched(vals, 2)):
        k, (a, b) = 2 * j, (*pair, None)[:2]
        if a is b is None:
            continue
        a = next((v for v in reversed(vals[: k + 1]) if v is not None), lo) if a is None else a
        b = next((v for v in vals[k + 1 :] if v is not None), hi) if b is None else b
        wins.append((min(a, b), max(a, b)))
    return wins


def inside_columns(windows, *, w, x0, sx):
    """Windows → bool[w]: pixel columns inside the union, ends inclusive."""
    a, b = np.rint((np.array(windows, dtype=float).T - x0) * sx)
    ok = a <= b
    lo, hi = np.clip([a[ok], b[ok] + 1], min=0, max=w).astype(np.intp)
    return np.cumsum(np.bincount(lo, minlength=w + 1)[:w] - np.bincount(hi, minlength=w + 1)[:w]) > 0
