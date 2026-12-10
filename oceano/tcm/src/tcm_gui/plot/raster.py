"""NumPy rasterization and axis tick helpers for :mod:`tcm_gui.plot.core`."""

from __future__ import annotations

import logging

import numpy as np

from . import model

log = logging.getLogger(__name__)

try:  # optional Rust M4 pre-selector
    from tsdownsample import M4Downsampler, NaNM4Downsampler
except ImportError:
    M4Downsampler = NaNM4Downsampler = None


def _step_down(step):
    """Previous rung of the 1-2-5·10ᵏ ladder (5 → 2 → 1 → 0.5 → 0.2 …)."""
    k = np.floor(np.log10(step) + 1e-9)
    return {1: 0.5, 2: 1.0, 5: 2.0}[round(step / 10.0**k)] * 10.0**k


def nice_ticks(lo, hi, n):
    """≈``n`` (≥ 2) ticks on the 1-2-5·10ᵏ grid inside [lo, hi] → (positions, labels).

    Step rounding up may leave fewer than two ticks inside the span; the step is
    lowered on the 1-2-5 ladder until at least two ticks fit, and labels keep
    enough significant digits to distinguish ticks at strong zoom.
    """
    span = hi - lo
    raw = span / max(n, 2)
    mag = 10.0 ** np.floor(np.log10(raw))
    step = mag * next(m for m in (1.0, 2.0, 5.0, 10.0) if raw <= m * mag)
    while step > span / 2 * (1 + 1e-9):  # rounding up may leave < 2 ticks inside → down the ladder
        step = _step_down(step)
    first = np.ceil(lo / step - 1e-9) * step
    pos = first + step * np.arange(int(np.floor((hi - first) / step + 1e-9)) + 1)
    dec = max(0, -int(np.floor(np.log10(step))))
    big = np.abs(pos).max(initial=0.0)
    sig = min(max(6, int(np.ceil(np.log10(max(big, step) / step))) + 1), 17)  # digits that tell ticks apart
    return pos, [
        f"{p:.{sig}g}" if dec > 9 or big >= 1e7 else f"{p + 0.0:.{dec}f}" for p in pos
    ]  # +0.0 ⇒ no "-0"


def _time_ticks_at(x0, x1, unit, k):
    """Calendar-aligned ticks of step ``k``·``unit`` in [x0, x1] → (positions, strings)."""
    if unit in ("M", "Y"):  # calendar steps: integer months/years since 1970, aligned to multiples of k
        dtype = f"datetime64[{unit}]"
        a, b = (
            np.int64(round(v * 1e9)).astype("datetime64[ns]").astype(dtype).astype(np.int64) for v in (x0, x1)
        )
        ticks = np.arange(a // k * k, b + 1, k).astype(dtype)
        pos = ticks.astype("datetime64[ns]").astype(np.int64) / 1e9
        keep = (pos >= x0) & (pos <= x1)
        return pos[keep], np.datetime_as_string(ticks[keep]).tolist()
    step = model._UNIT_S[unit] * k
    pos = np.arange(np.ceil(x0 / step), np.floor(x1 / step) + 1) * step
    stamps = np.rint(pos * 1e3).astype(np.int64).astype("datetime64[ms]")
    return pos, np.datetime_as_string(stamps, unit=model._DT_UNIT[unit]).tolist()


def time_ticks(x0, x1, n):
    """≈``n`` (≥ 2) calendar-aligned ticks in [x0, x1] (s since epoch, UTC) → concise labels."""
    ladder = sorted(model._TIME_STEPS, key=lambda s: abs((x1 - x0) / (model._UNIT_S[s[0]] * s[1]) - n))
    for unit, k in ladder:  # closest to ``n`` first, but two ticks must fit
        if (ticks := _time_ticks_at(x0, x1, unit, k))[0].size >= 2:
            break
    else:  # span ≪ the finest step: label the ends
        ends = np.rint(np.array([x0, x1]) * 1e3).astype(np.int64).astype("datetime64[ms]")
        return np.array([x0, x1]), [s.replace("T", " ") for s in np.datetime_as_string(ends, unit="ms")]
    pos, text = ticks
    if unit in ("M", "Y"):
        return pos, text
    labels, prev = [], None
    for s in text:  # concise: date only where it changes (full on first tick)
        date, _, clock = s.partition("T")
        if unit == "D":
            labels.append(date if prev is None or date[:4] != prev[:4] else date[5:])
        elif date == prev:
            labels.append(clock)
        else:
            labels.append(f"{date} {clock}" if prev is None else f"{date[5:]} {clock}")
        prev = date
    return pos, labels


def place_labels(cols, labels, *, measure, lo, hi, gap=0.0, gap_factor=0.0):
    """X labels → ``(centre px, text)`` clamped into [lo, hi], crowding skipped.

    The required free space after a label is ``max(gap, gap_factor × the shorter
    of two neighbours)`` so long and short labels keep a proportional distance.
    """
    placed, end, prev_w = [], -np.inf, 0.0
    for c, s in zip(cols, labels, strict=True):
        width = measure(s)
        if width > hi - lo:
            continue
        start = min(max(c - width / 2, lo), hi - width)
        need = max(gap, gap_factor * min(prev_w, width)) if placed else 0.0
        if start >= end + need:
            placed.append((int(start + width / 2), s))
            end, prev_w = start + width, width
    return placed


def thin_pairs(positions, labels, *, min_gap):
    """Drop labels whose pixel position is closer than *min_gap* to the last kept one."""
    kept: list[tuple[float, str]] = []
    for p, s in zip(positions, labels, strict=True):
        if not kept or abs(float(p) - kept[-1][0]) >= min_gap:
            kept.append((float(p), s))
    return kept


def clip_segments(x0, y0, x1, y1, *, w, h):
    """Liang-Barsky clip to [0, w-1]×[0, h-1], vectorised."""
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = np.zeros_like(dx), np.ones_like(dx)
    keep = np.isfinite(x0 + y0 + x1 + y1)
    with np.errstate(divide="ignore", invalid="ignore"):
        for p, q in ((-dx, x0), (dx, w - 1 - x0), (-dy, y0), (dy, h - 1 - y0)):
            r = q / p
            keep &= (p != 0) | (q >= 0)
            t0 = np.where(p < 0, np.maximum(t0, r), t0)
            t1 = np.where(p > 0, np.minimum(t1, r), t1)
    keep &= t0 <= t1
    return x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy, keep


def stamp_segments(mask, x0, y0, x1, y1):
    """OR 1 px segments into *mask* via vectorised DDA after clipping."""
    h, w = mask.shape
    x0, y0, x1, y1, keep = clip_segments(x0, y0, x1, y1, w=w, h=h)
    x0, y0, x1, y1 = x0[keep], y0[keep], x1[keep], y1[keep]
    if not x0.size:
        return
    n = np.ceil(np.maximum(np.abs(x1 - x0), np.abs(y1 - y0))).astype(np.int64) + 1
    seg = np.repeat(np.arange(n.size), repeats=n)
    f = (np.arange(seg.size) - np.repeat(np.cumsum(n) - n, repeats=n)) / np.maximum(n[seg] - 1, 1)
    mask[
        np.rint(y0[seg] + (y1 - y0)[seg] * f).astype(np.intp),
        np.rint(x0[seg] + (x1 - x0)[seg] * f).astype(np.intp),
    ] = True


def stamp_spans(mask, cols, top, bot):
    """OR vertical runs [top, bot] at unique *cols* via difference image + cumsum."""
    h, w = mask.shape
    d = np.zeros((h + 1, w), dtype=np.int8)
    d[top, cols] += 1
    d[bot + 1, cols] -= 1
    mask |= np.cumsum(d[:h], axis=0, dtype=np.int8) > 0


def dense_mask(mask, xs, ys, *, x0, y0, sx, sy):
    """≫1 sample per column: spans plus connectors to the next column."""
    h, w = mask.shape
    col = np.floor((xs - x0) * sx).astype(np.int64)
    starts = np.flatnonzero(np.ediff1d(col, to_begin=1))
    c, first, last = col[starts], ys[starts], ys[np.append(starts[1:], ys.size) - 1]
    top = (h - 1) - (np.fmax.reduceat(ys, starts) - y0) * sy
    bot = (h - 1) - (np.fmin.reduceat(ys, starts) - y0) * sy
    ok = (c >= 0) & (c < w) & (bot >= 0) & (top <= h - 1)
    stamp_spans(
        mask,
        c[ok],
        np.rint(np.clip(top[ok], min=0, max=h - 1)).astype(np.intp),
        np.rint(np.clip(bot[ok], min=0, max=h - 1)).astype(np.intp),
    )
    stamp_segments(
        mask,
        c[:-1].astype(float),
        (h - 1) - (last[:-1] - y0) * sy,
        c[1:].astype(float),
        (h - 1) - (first[1:] - y0) * sy,
    )


def sparse_mask(mask, xs, ys, *, x0, y0, sx, sy):
    """≲2 samples per column: exact polyline plus isolated samples."""
    h, w = mask.shape
    px, py = (xs - x0) * sx, (h - 1) - (ys - y0) * sy
    stamp_segments(mask, px[:-1], py[:-1], px[1:], py[1:])
    ok = (px >= 0) & (px <= w - 1) & (py >= 0) & (py <= h - 1)
    mask[np.rint(py[ok]).astype(np.intp), np.rint(px[ok]).astype(np.intp)] = True


def rasterize(line, mask, *, xlim, ylim):
    """Raster *line* into bool *mask* for the view → ``(mode, window n, drawn n)``."""
    h, w = mask.shape
    (x0, x1), (y0, y1) = xlim, ylim
    kw = {"x0": x0, "y0": y0, "sx": (w - 1) / (x1 - x0), "sy": (h - 1) / (y1 - y0)}
    lo = max(int(np.searchsorted(line.xf, x0, side="left")) - 1, 0)
    hi = min(int(np.searchsorted(line.xf, x1, side="right")) + 1, line.xf.size)
    xs, ys = line.xf[lo:hi], line.y[lo:hi]
    n = xs.size
    if n <= 2 * w:
        if n:
            sparse_mask(mask, xs, ys, **kw)
        return "sparse", n, n
    mode = "dense"
    if M4Downsampler is not None and n > model._PRESELECT_MIN * w:
        try:
            sel = (NaNM4Downsampler if line.has_nan else M4Downsampler)().downsample(xs, ys, n_out=4 * w)
            xs, ys, mode = xs[sel], ys[sel], "dense+m4"
        except Exception:
            log.debug("tsdownsample pre-select failed; falling back to NumPy", exc_info=True)
    dense_mask(mask, xs, ys, **kw)
    return mode, n, xs.size
