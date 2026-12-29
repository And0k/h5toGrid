"""
Time-correction pipeline for low-resolution sensor timestamps.
Recovers monotone increased, grid alined time for 1s precision input (N identical values per second at ~N Hz).

Anomalies, ordered by RMS impact on snap-to-grid:
  ① Out-of-range data (time_ranges)  elevates HWM → false backward detection  [DiagBit.OUT_OF_RANGE]
  ② Sustained backward sections       entire segment goes backward              [DiagBit.BACKWARD]
  ③ Isolated spikes                   single corrupt value                      [DiagBit.SPIKE]
  ④ Normal 1 s quantisation           RMS_q(N) = (1/N)√[(N-1)(2N-1)/6]

Pipeline (_correct_time):
  1. Subset to b_in_range  — out-of-range data never enters HWM or bilateral
  2. _trim_overlong_runs   — fractional grids absorb surplus; exact-integer grids drop unplaceable samples
  3. _bilateral_check      — isolated spikes (O(n) per iteration)
  4. _hwm_check            — sustained backward sections (O(n))
  5. _find_hole_edges      — segment boundaries on clean subset
  6. _snap_to_grid         — g(k) = origin + k·dt_step per segment

All ops receive only b_in_range subset of t_ns → out-of-range can never corrupt the HWM.

Diagnostics (save_time_corr_diagnostics, plot_time_corr_diagnostics):
  NPZ arrays: index int32, action uint8, dt_s float32, freq float64, rms_theory float64
  action bitmask: see DiagBit; two-row (2, n) display via build_show_diag + build_diag_cmap.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, MutableMapping, Sequence
from datetime import UTC, datetime, timedelta
from enum import IntFlag
from functools import partial
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from utils import log_init

lf = log_init.LoggingStyleAdapter(__name__)

NS = 1_000_000_000  # 1 s in ns (int64)
NS_F = np.float64(NS)

# Envelope width (robust sigmas) of robust_span.
_SPAN_K = 6.0

# Per-chunk burst metadata collected during a probe load; processing.py drains after each probe.
_BURST_VALUES: list[tuple[float, float]] = []

# Per-chunk frequency estimates collected during a probe load; processing.py drains after each probe
# and computes the global robust mean (median) written to YAML / metadata / log.
_FREQ_VALUES: list[float] = []

# Grid frequency actually used for each chunk (locked / configured / estimated); used to warn when
# the global robust estimate drifts away from the grid written during this run.
_USED_FREQ_VALUES: list[float] = []


def drain_burst_values() -> list[tuple[float, float]]:
    """Return and clear the (Burst_dt, Bursts_t) pairs collected since the last drain."""
    values = list(_BURST_VALUES)
    _BURST_VALUES.clear()
    return values


def drain_freq_values() -> list[float]:
    """Return and clear the per-chunk frequency estimates collected since the last drain."""
    values = list(_FREQ_VALUES)
    _FREQ_VALUES.clear()
    return values


def drain_used_freq_values() -> list[float]:
    """Return and clear the grid frequencies actually used per chunk since the last drain."""
    values = list(_USED_FREQ_VALUES)
    _USED_FREQ_VALUES.clear()
    return values


# Action bitmask: OR-able uint8 per sample, stored sparse (non-zero positions only)
class DiagBit(IntFlag):
    """Sparse diagnostic action bitmask (uint8), packed as two 4-bit rows for display.

    Row 0 (mask 0x0F) — output *properties*, may combine freely per sample:
        HOLE:  gap > dt_hole boundary; set on first sample after silence
        ALARM:        |t_corrected−t_obs| > threshold for THIS sample, point-wise: (N−1)·dt_step for integer
                      freq, 1 s + dt_step/2 for fractional freq = largest offset a non-drifting grid
                      can produce (see _correct_time)
                      — deliberately not an RMS-based statistic, which for small N sits below
                      this ceiling and would falsely flag every run's last-in-run point
        OUT_OF_RANGE: excluded by time_ranges; t_out = t_obs unchanged, b_ok = False
        NOT_MONO:     final value non-monotone after snap; b_ok = False

    Row 1 (mask 0x70) — sample *fate*, mutually exclusive by pipeline construction, resulted in linear
    interpolated `t_out` values from neighbours.
    (trim precedes bilateral/HWM on the same subset ⟹ ≤1 removal reason per sample):
        TRIM      unplaceable sample dropped (parking scan > 1 s after floored label);
        SPIKE     bilateral outlier dropped;
        BACKWARD  HWM backward section dropped;

    See build_show_diag / build_diag_cmap for the (2, n) matrix + colormap this drives.
    """

    HOLE = 0x01
    ALARM = 0x02
    OUT_OF_RANGE = 0x04
    NOT_MONO = 0x08
    TRIM = 0x10
    SPIKE = 0x20
    BACKWARD = 0x40


_ROW_MASKS: Final[NDArray[np.uint8]] = np.array([0x0F, 0x70], dtype=np.uint8)  # [properties, fate]

# =============================================================================
# Utilities
# =============================================================================


def rms_quantization_theory(freq: float) -> float:
    """RMS_q(N) = (1/N)·√[(N−1)(2N−1)/6], N = round(freq). Zero for N<2."""
    N = round(freq)
    return 0.0 if N < 2 else (1.0 / N) * ((N - 1) * (2 * N - 1) / 6.0) ** 0.5


I64MIN = np.iinfo(np.int64).min
I64MAX = np.iinfo(np.int64).max

# Input domain of to_utc: array-likes plus the bare scalars it wraps to 1-elem lists.
TimeLike = str | bytes | datetime | pd.Timestamp | np.datetime64 | np.generic
# Canonical computational form: flat [s1, e1, …] in datetime64[ns]; NaT = open bound.
TimeRanges = NDArray[np.datetime64]


def parse_time_ranges(time_ranges: Sequence[TimeLike] | None) -> TimeRanges:
    """Flat ``[s1, e1, …]`` (mixed str/datetime/Timestamp/None) → ``datetime64[ns]``; NaT = open.

    The single parsing boundary: pandas normalises every accepted spelling to UTC once,
    so mask math and config checks below see one type.  ``ns`` (not ``s``) keeps
    sub-second bounds the mask contract supports.  ``format="ISO8601"`` parses each
    element on its own ISO spelling, so a whole/fractional mix (``…:03`` next to
    ``…:50.6``) is accepted — the default format inference from the first element
    would reject the rest of such a list wholesale.
    """
    values = [] if time_ranges is None else list(time_ranges)
    if not values:
        return np.array([], dtype="datetime64[ns]")
    return pd.to_datetime(values, utc=True, format="ISO8601").tz_convert(None).to_numpy("datetime64[ns]")


def format_time_ranges(time_ranges: TimeRanges) -> list[str | None]:
    """``datetime64`` → ISO-8601 text, fraction preserved trimmed (NaT → None).

    The log/YAML serialisation boundary: whole seconds stay plain, a sub-second
    fraction is kept with trailing zeros trimmed (``.600000000`` → ``.6``) —
    never silently truncated to seconds.
    """
    # Seconds base always spelled in full; the sub-second remainder is appended
    # trimmed (unit="auto" would drop whole ":00" seconds / the time part itself).
    base = np.datetime_as_string(time_ranges, unit="s").tolist()
    frac = np.mod(time_ranges.astype("datetime64[ns]").astype(np.int64), 1_000_000_000)
    return [
        None if nat else text + (f".{f:09d}".rstrip("0") if f else "")
        for nat, text, f in zip(np.isnat(time_ranges), base, frac, strict=True)
    ]


def make_range_mask(t_ns: NDArray[np.int64], time_ranges: TimeRanges) -> NDArray[np.bool_]:
    """Vectorized inclusion mask: t_ns ∈ ∪[sᵢ, eᵢ). NaT ≡ open bound.

    End bounds are **inclusive** in user config but stored as **exclusive**
    internally: whole-second end values (e.g. ``"2026-07-20T09:55:05"``) get
    +1 s so ``< 09:55:06`` includes all sub-second data within that second;
    sub-second ends get +1 ns.

    Parameters
    ----------
    t_ns
        Input time as int64 nanoseconds.
    time_ranges
        Flat alternating limits in ``datetime64`` (see :func:`parse_time_ranges`).
        ``NaT`` → open bound.

    Broadcasting: ``(N, 1) >= (1, M)`` / ``(N, 1) < (1, M)`` → ``(N, M)``.
    """
    if not time_ranges.size:
        return np.ones(t_ns.size, dtype=bool)

    # Int64 ns view (NaT → iNaT = I64MIN); any datetime64 unit → ns is exact
    iv = time_ranges.astype("datetime64[ns]").view(np.int64).copy()
    if iv.size & 1:
        iv = np.append(iv, I64MIN)  # C-level odd-length padding

    # Split & branchless bound expansion
    s = iv[::2]  # s=I64MIN is naturally <= any valid t_ns
    e = iv[1::2]
    e[e == I64MIN] = I64MAX  # NaT → open end: t_ns < I64MAX always true

    # Convert inclusive end → exclusive: +1 s for whole-second bounds
    # (user means "through that second"), +1 ns for sub-second bounds.
    whole_sec = (e != I64MAX) & (e % 10**9 == 0)
    e[whole_sec] += 10**9
    sub_sec = (e != I64MAX) & ~whole_sec
    e[sub_sec] += 1
    return ((t_ns[:, None] >= s) & (t_ns[:, None] < e)).any(axis=1)

    # previous version:
    # b = np.zeros(t_ns.size, bool)
    # for s, e in zip(iv[::2], iv[1::2]):
    #     b |= (t_ns >= (iNaT if s == iNaT else s)) & (t_ns <= (I64MAX if e == iNaT else e))
    # return b


def drop_inverted_pairs(
    time_ranges: Sequence[str | pd.Timestamp | None] | None,
) -> tuple[list, list[tuple[Any, Any]]]:
    """Drop inverted ``[start, end]`` pairs (`start > end`) from flat *time_ranges*.

    An inverted pair matches nothing in :func:`make_range_mask`
    (`t >= s & t < e` is empty when `s > e`), so keeping it silently
    filters 100% of the data out.  Callers must ignore dropped pairs
    (full-file load for their scope) and warn with file min/max instead.

    Open bounds (`None`/`NaT`) are never inverted and pass through;
    odd-length input is padded like :func:`make_range_mask`; unparseable
    pairs pass through untouched (downstream parsing raises with context).

    Return `(valid_flat, dropped_pairs)` — `valid_flat` keeps original
    objects in order (`[]` = full load), `dropped_pairs` holds original
    `(start, end)` tuples for the warning message.  Pure — no logging.
    """
    if not time_ranges:
        return [], []
    flat = list(time_ranges)
    if len(flat) & 1:
        flat.append(None)  # mirror make_range_mask odd-length padding (open end)
    valid: list = []
    dropped: list[tuple[Any, Any]] = []
    for s_raw, e_raw in zip(flat[::2], flat[1::2]):
        try:
            dti = pd.to_datetime([s_raw, e_raw], utc=True)
        except (ValueError, TypeError):
            valid.extend([s_raw, e_raw])
            continue
        s_nat, e_nat = pd.isna(dti[0]), pd.isna(dti[1])
        if not s_nat and not e_nat and dti[0] > dti[1]:
            dropped.append((s_raw, e_raw))
            continue
        valid.extend([s_raw, e_raw])
    return valid, dropped


# =============================================================================
# Step 1 – UTC conversion
# =============================================================================


def to_utc(
    date: pd.Series | pd.Index | np.ndarray | TimeLike,
    dt_from_utc: timedelta | None = None,
) -> np.ndarray:
    """Convert date to tz-naive ``datetime64[ns]`` values in UTC.

    Accepts Series/Index/ndarray and bare scalars (``np.datetime64`` of any
    unit, tz-aware or naive ``datetime`` / ``pd.Timestamp`` / ISO strings);
    always returns ``M8[ns]``.  Bare scalars wrap to a 1-elem list, so the
    ``elif`` empty-check only ever sees ``.size``-bearing array-likes.
    Prefer this over manual ``int()`` / ``// NS`` handling of time scalars:
    NumPy-2 ``int()`` on a non-``ns`` ``datetime64`` scalar raises
    ``TypeError`` (misleadingly naming ``datetime.datetime``), and
    ``// 1_000_000_000`` silently mis-scales non-ns magnitudes.
    """
    if isinstance(date, (str, bytes, datetime, pd.Timestamp, np.datetime64, np.generic)):
        date = [date]
    elif not date.size:
        return np.empty(0, dtype="M8[ns]")

    if dt_from_utc:
        delta = pd.Timedelta(dt_from_utc)

        match next(iter(date)):
            case str():
                h = int(delta.total_seconds() / 3600)
                lf.debug("String dates: UTC offset {:+d}h embedded in zone label", h)
                t = pd.to_datetime(
                    (date.astype(object) + f"{h:+03d}").astype("M8[ns]"),
                    utc=True,
                )
            case _ if isinstance(date, pd.Index):
                t = date - delta
                try:
                    t = t.tz_localize("UTC")
                except TypeError:
                    lf.warning("Input already UTC – subtracted {}", dt_from_utc)
            case _:
                arr = date.to_numpy() if isinstance(date, pd.Series) else np.asarray(date, dtype="M8[ns]")
                td64 = delta.to_timedelta64()

                try:
                    t = pd.to_datetime(arr - td64, utc=True)
                except OverflowError:
                    ms = np.asarray(arr, dtype="M8[ms]").view(np.int64)
                    ms -= td64.astype("m8[ms]").astype(np.int64)
                    t = pd.to_datetime(ms.view("M8[ms]"), utc=True)

        lf.info(
            "UTC offset |{}| {}",
            abs(dt_from_utc),
            "subtracted" if dt_from_utc > timedelta(0) else "added",
        )
    else:
        if isinstance(dtype := getattr(date, "dtype", None), np.dtype) and np.issubdtype(
            dtype, np.datetime64
        ):
            return np.asarray(date, dtype="M8[ns]")

        t = pd.to_datetime(date, utc=True)

    match t:
        case pd.Series() as s:
            s = s.dt.as_unit("ns")
            if getattr(s.dtype, "tz", None):
                s = s.dt.tz_convert("UTC").dt.tz_localize(None)
            return s.to_numpy()

        case pd.DatetimeIndex() as idx:
            idx = idx.as_unit("ns")
            if idx.tz:
                idx = idx.tz_convert("UTC").tz_localize(None)
            return idx.to_numpy()

        case _:
            return np.asarray(t, dtype="M8[ns]")


def first_time_str(  # First-sample label — shared by TSV/NPZ export paths in processing.py
    time_val: TimeLike,
    fmt: str = "%y%m%d_%H%M",
    *,
    dt_from_utc: timedelta | None = None,
) -> str:
    """Format one ``time`` scalar as a tz-naive UTC label (``fmt``).

    Thin wrapper over :func:`to_utc` (fragility rationale in its docstring).
    """
    arr = to_utc(time_val, dt_from_utc)
    return pd.Timestamp(arr[0]).strftime(fmt)


def _ceil_to_precision(freq: float, rounding: float | None, sigma: float = 0.0) -> float:
    """Ceil freq to the next allowed grid variant at the configured precision.

    rounding > 1 → decimal places (100 = effectively exact); 0 < rounding ≤ 1 → Hz step; 0/None → exact.
    Ceiling (higher grid rate) leaves more nodes per label window, so fewer surplus samples become
    unplaceable; fractional grids (e.g. 5.001 Hz) are allowed and avoid forcing integer N.
    The 3σ lower confidence bound is used before ceiling: a noisy estimate 5.00012±1e-4 must not jump
    a 1 Hz standard grid to 6 Hz. `-1e-9` steps guards float error at exact multiples (k/step).
    """
    if rounding is None or rounding <= 0:
        return freq
    step = 10.0**-rounding if rounding > 1 else float(rounding)
    if step < 1e-12:  # below ns-grid / float64 useful resolution
        return freq
    return float(np.ceil((freq - 3.0 * sigma) / step - 1e-9) * step)


def robust_freq(values: Sequence[float], rounding: float | None) -> tuple[float | None, float, float]:
    """Global robust frequency from per-chunk estimates.

    Median is used instead of the mean (one bad chunk must not move the grid); σ is a robust scale
    (1.4826·MAD/√n), so a single outlying chunk cannot inflate the 3σ guard and drag the grid down.
    The same ceil((f−3σ)/step) rule as a single chunk is applied. Returns
    ``(freq, median, sigma)``; ``freq`` is None for an empty input.
    """
    vals = [float(v) for v in values]
    if not vals:
        return None, 0.0, 0.0
    med = statistics.median(vals)
    n = len(vals)
    mad = statistics.median([abs(v - med) for v in vals]) if n > 1 else 0.0
    sigma = 1.4826 * mad / n**0.5
    return _ceil_to_precision(med, rounding, sigma), med, sigma


def _exact_int_grid(freq: float, dt_ns: int) -> int | None:
    """Return N when freq's integer dt forms an exact N Hz grid, else None.

    ns rounding of dt = round(1e9/N) leaves |dt·N − 1 s| ≤ N ns at integer N (e.g. N=3: 1 ns,
    N=6: 2 ns, N=7: 1 ns). Comparing against 0 would misclassify those standard grids as fractional.
    """
    n = round(freq)
    return n if n >= 1 and abs(dt_ns * n - NS) <= n else None


def _freq_from_runs(t_ns: NDArray[np.int64]) -> tuple[float, str]:
    """Run-length histogram estimate (floored 1 s): (freq, log note). Fallback/cross-check of _freq_from_ols.

    Runs outside the chosen pair {N_base, N_base+1} are discarded ⇒ biased by up to ±1 % when swaps/hiccups
    shuffle samples across second labels (i66 chunk 5), hence not the primary estimator.
    """
    bounds = np.flatnonzero(np.ediff1d(t_ns, to_begin=1) != 0)  # second-boundary positions
    runs = np.ediff1d(bounds, to_end=t_ns.size - bounds[-1])  # samples/second for every second
    total = runs.size  # total seconds in recording

    vals, cnts = np.unique(runs, return_counts=True)  # sorted run-lengths + occurrence counts
    i_mode = np.argmax(cnts).item()
    N_mode = vals[i_mode].item()  # most common samples/second
    frac_mode = (cnts[i_mode] / total).item()  # its fraction of all seconds

    # i_lo = index of (N_mode−1) in vals if present; reused below for whichever
    i_lo = np.searchsorted(vals, N_mode - 1)
    has_lo = i_lo < vals.size and vals[i_lo] == N_mode - 1
    frac_lo = (cnts[i_lo] / total).item() if has_lo else 0.0

    # (N_mode+1)-runs: only a {N_mode,N_mode+1} pair can contain them
    i_hi = np.searchsorted(vals, N_mode + 1)
    frac_hi = (cnts[i_hi] / total).item() if (i_hi < vals.size and vals[i_hi] == N_mode + 1) else 0.0

    # Determine N_base = floor(true_freq):
    #   5.3 Hz: 70% of seconds have 5 samples (mode=5=floor)         → N_base = N_mode
    #   5.8 Hz: 80% of seconds have 6 samples (mode=6=ceil!)         → N_base = N_mode−1
    # 80%-gate: {mode−1, mode} together ≥80% of seconds ⟹ genuine {floor,ceil} pair.
    # Below 80%: sub-mode values are burst-boundary artifacts, not a valid floor.
    # Gate alone is ambiguous: a constant rate N−1<f<N gives runs {N−1,N} ONLY, so substantial N+1 runs
    # (> 20 % of the N−1 ones) prove {N,N+1} (f≥N) polluted by dropped/late samples (N−1 runs):
    # i66 chunk 5: 4smp 5.2 %, 6smp 1.7 % → gate chose 4.946 instead of 5.019 Hz → grid drift ≈1 s/burst.
    b_polluted = frac_hi > 0.2 * frac_lo
    if frac_lo > 0.05 and frac_mode + frac_lo >= 0.80 and not b_polluted:
        N_base, frac_N_base, frac_N_base_p1 = N_mode - 1, frac_lo, frac_mode
        gate_note = f"  [mode={N_mode} is ceil; {frac_lo + frac_mode:.0%} in 80%-gate]"
    else:
        N_base, frac_N_base, frac_N_base_p1 = N_mode, frac_mode, frac_hi
        gate_note = (
            f"  [{N_mode - 1}-runs {frac_lo:.1%} rejected: "
            f"{N_mode + 1}-runs {frac_hi:.1%} ⇒ swapped/late samples]"
            if frac_lo > 0.05 and frac_mode + frac_lo >= 0.80
            else ""
        )

    # freq = frac_N_base·N_base + frac_N_base_p1·(N_base+1) = mean of the two valid run-lengths
    kept = runs[(runs == N_base) | (runs == N_base + 1)]
    freq = kept.mean().item() if kept.size >= 2 else float(N_base or N_mode)
    note = f"{N_base}smp/s at {frac_N_base:.1%} + {N_base + 1}smp/s at {frac_N_base_p1:.1%}{gate_note}"
    return freq, f"{total} floored 1s-runs: {note}"


def _freq_from_ols(t_ns: NDArray[np.int64]) -> tuple[float, float] | None:
    """Pooled OLS rate (floored 1 s): (freq, σ_freq) or None if < 2 s of contiguous data.

    Model  t_label = t0_seg + i / f + floor-error  within every contiguous segment (label step ≤ 1 s;
    holes, spikes, backward jumps split segments). Floor error ~ U(0,1) lies in the response, hence slope
    1/f is unbiased (regressing i on t_label would be attenuated by 1/(1+1/(12·Var t)) ≈ 0.03 %).
    Per-segment intercepts (centering) ⇒ burst phases/gaps drop out; segments pooled by Σ of centered
    moments ⇒ no run-length gate, swaps of ±1 sample across labels only add zero-mean noise.
    σ is the iid-residual standard error (sawtooth floor error is autocorrelated ⇒ used only with a floor).
    O(n)
    """
    dt = np.ediff1d(t_ns)
    i_start = np.r_[0, np.flatnonzero((dt > NS) | (dt < 0)) + 1]  # segment first indices
    n_seg = np.ediff1d(i_start, to_end=t_ns.size - i_start[-1]).astype(np.float64)
    seg_id = np.repeat(np.arange(i_start.size), n_seg.astype(np.int64))
    i_loc = np.arange(t_ns.size) - i_start[seg_id]  # sample index inside its segment
    t_loc = (t_ns - t_ns[i_start][seg_id]) / NS_F  # label seconds from segment start (precision)

    # centered moments per segment: Σ(i−ī)², Σ(i−ī)(t−t̄), Σ(t−t̄)²
    def mom(x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
        sum_by_seg = partial(np.bincount, seg_id)
        return sum_by_seg(weights=x * y) - sum_by_seg(weights=x) * sum_by_seg(weights=y) / n_seg

    s_ii, s_it, s_tt = mom(i_loc, i_loc), mom(i_loc, t_loc), mom(t_loc, t_loc)
    b_use = (n_seg >= 3) & (s_it > 0)  # needs ≥ 2 distinct labels inside the segment
    if (n_used := n_seg[b_use].sum().item()) < 3:
        return None
    n_segs_used = b_use.sum().item()
    sii, sit, stt = s_ii[b_use].sum().item(), s_it[b_use].sum().item(), s_tt[b_use].sum().item()
    slope = sit / sii  # s/sample = 1/f
    s2 = max(stt - sit**2 / sii, 0.0) / max(n_used - 2 * n_segs_used, 1)
    return 1 / slope, (s2 / sii) ** 0.5 / slope**2


def _estimate_freq_np_with_sigma(t_ns: NDArray[np.int64]) -> tuple[float, float]:
    """Robust frequency estimation; returns (freq, σ_freq). Two regimes auto-detected:

    B – floored 1 s (min_pos_diff ≥ 0.5 s ∧ n_zeros ≥ n_pos):
        Primary: pooled OLS of label on sample index over contiguous segments (_freq_from_ols); raw
        fractional estimate kept — precision limiting is applied by _resolve_freq (§fs_rounding), so
        fractional grids are allowed. σ is passed to the precision rounding so noise cannot bump a
        standard grid up a whole step. The run-histogram below is the fallback (σ > 2 % of f or
        < 3 usable samples) and a logged cross-check (flags Δ > 0.5 %); σ = 0 for that fallback.
        Histogram (_freq_from_runs): run-lengths of consecutive equal values → {N_base, N_base+1}.
        N_base = mode(runs); adjusted to mode−1 iff {mode−1, mode} jointly ≥ 80 % of runs
        (gate separates genuine fractional Hz from burst-boundary scatter).
        {N−1,N} is rejected as a pair if (N+1)-runs exceed 20 % of the (N−1)-runs (dropped-sample pollution).
        mean({N_base, N_base+1}) gives exact fractional freq:
            5.3 Hz ⟺ 70 %×{5} + 30 %×{6} → 5.30.

    A – sub-second or mixed:
        freq_j = di_inc_j / dt_f_j · 1e9 per interval between consecutive increases.
        di_inc/dt_f is burst-structure-independent; 3 σ filter removes inter-burst outliers.
        σ is the standard error of the kept mean.

    O(n log n)
    """
    if t_ns.size < 2:
        return 0.0, 0.0
    dt = np.ediff1d(t_ns)
    pos = dt[dt > 0]
    if not pos.size:
        return 0.0, 0.0
    n_zero = int((dt == 0).sum())

    # ── Regime B: floored 1s ─────────────────────────────────────────────────────────────
    if pos.min().item() >= 5e8 and n_zero >= pos.size:
        f_runs, runs_note = _freq_from_runs(t_ns)
        if (res := _freq_from_ols(t_ns)) is None or res[1] > 0.02 * res[0]:  # too short ⇒ σ useless
            lf.info("freq={:.6g}Hz found from {}", f_runs, runs_note)
            return f_runs, 0.0
        f_ols, sigma = res  # raw fractional estimate; _resolve_freq applies the allowed precision
        lf.info(
            "freq={:.6g}Hz found by pooled OLS (σ={:.2g}Hz); run-histogram: {:.6g}Hz{}",
            f_ols,
            sigma,
            f_runs,
            f"  [Δ={f_runs / f_ols - 1:+.2%} biased by swaps ⇒ {runs_note}]"
            if abs(f_runs / f_ols - 1) > 5e-3
            else "",
        )
        return f_ols, sigma

    # ── Regime A: sub-second or mixed ─────────────────────────────────────────────────────────────
    i_inc = np.flatnonzero(dt > 0)
    if i_inc.size < 2:
        return 0.0, 0.0
    di_inc = np.ediff1d(i_inc)
    dt_f = dt[i_inc[:-1]].astype(np.float64)
    if dt_f.size < 2:
        return 0.0, 0.0
    freqs = NS_F * di_inc / dt_f
    med, std = np.median(freqs).item(), freqs.std().item()
    b_good = (np.abs(freqs - med) <= 3 * std) if std > 0 else np.ones(len(freqs), bool)
    if (n_good := b_good.sum().item()) >= 2:
        kept = freqs[b_good]
        freq = float(kept.mean())
        sigma = float(kept.std(ddof=1) / np.sqrt(n_good))
    else:
        freq, sigma = med, 0.0
    lf.info(
        "freq={:.4f}Hz found as mean over kept {}/{} intervals in 3σ from median={:.4f} (σ={:.2g}Hz)",
        freq,
        freqs.size,
        n_good,
        med,
        sigma,
    )
    return freq, sigma


def _estimate_freq_np(t_ns: NDArray[np.int64]) -> float:
    """Backward-compatible float-only wrapper around :func:`_estimate_freq_np_with_sigma`."""
    return _estimate_freq_np_with_sigma(t_ns)[0]


# Minimum time step (ns) resolvable by the CF float64-seconds encoding.
# For current timestamps (~1.76e9 s), float64 has ~100 ns precision.
# 200 ns provides a safety margin.  Used by:
# - store_processed_incremental: monotonicity dedup before NC write
# - csv_io.time_corr._resolve_freq: frequency floor (freq ≤ NS / DT_CF_NS)
DT_CF_NS: int = 200

# Common grid origin (ns since epoch, a round start) for ALL segments/chunks/probes: nodes k·dt_step are
# identical wherever the same (locked) freq is used. Per-chunk origins t_good[0] would give fractional
# grids different phases and break cross-chunk alignment. Floored labels sit ~0.5 s below true time — a
# constant shift irrelevant for grid alignment.
GRID_ORIGIN_NS: int = 0


def _resolve_freq(t_ns: NDArray[np.int64], cfg_in: MutableMapping[str, Any]) -> float:
    """
    _estimate_freq_np + cfg fallback chain + ceil to the allowed frequency precision (fs_rounding).
    Fractional grids are kept. Every chunk's raw estimate is collected for the global robust mean,
    even when the grid frequency is already locked or overridden by ``input.fs``.
    Updates cfg_in['fs_last'] with the raw estimate. Caps at NS / DT_CF_NS to prevent snap_to_grid
    producing timestamps that collapse under the CF float64-seconds encoding (see storage.DT_CF_NS).
    """
    freq_max = NS_F / DT_CF_NS
    freq_raw, sigma = _estimate_freq_np_with_sigma(t_ns)
    if freq_raw > 0:
        _FREQ_VALUES.append(freq_raw)  # per-chunk estimate for the global robust mean
        cfg_in["fs_last"] = freq_raw

    grid_state = cfg_in.get("_grid_state")
    align_chunks = bool(grid_state and grid_state.get("align_chunks"))
    rounding = cfg_in.get("fs_rounding", 2)
    configured_fs = cfg_in.get("fs")
    if align_chunks and (locked := grid_state.get("grid_freq")) is not None:
        freq = float(min(locked, freq_max))
        lf.debug("grid freq locked for probe: {:.9g}Hz", freq)
        _USED_FREQ_VALUES.append(freq)
        return freq

    if configured_fs is not None:
        if freq_raw > 0:
            tol = max(3.0 * sigma, 0.01 * freq_raw)
            if abs(float(configured_fs) - freq_raw) > tol and not (
                grid_state and grid_state.get("fs_warned")
            ):
                lf.warning(
                    "input.fs={:.6g}Hz differs from determined {:.6g}±{:.2g}Hz by {:.3g}Hz (>{:.3g}); "
                    "using input.fs",
                    configured_fs,
                    freq_raw,
                    sigma,
                    abs(float(configured_fs) - freq_raw),
                    tol,
                )
                if grid_state:
                    grid_state["fs_warned"] = True
        freq = float(configured_fs)
    elif freq_raw > 0:
        freq = _ceil_to_precision(freq_raw, rounding, sigma)
    else:
        for key, label in (("fs_last", "last-file"), ("fs", "configured"), ("fs_old_method", "old-method")):
            if v := cfg_in.get(key):
                lf.warning("freq estimation failed => using {} value: {:.6g}Hz", label, v)
                freq = float(v)
                break
        else:
            lf.warning("freq unknown => defaulting to 1Hz")
            freq = 1.0
    if freq > freq_max:
        lf.warning("freq={:.6g}Hz capped to {:.6g}Hz (CF float64 resolution floor)", freq, freq_max)
        freq = freq_max
    if freq_raw > 0:
        if align_chunks:  # same (capped) grid for every chunk/file of this probe
            grid_state["grid_freq"] = freq
            lf.info("grid freq locked for all chunks: {:.9g}Hz (raw {:.9g}±{:.2g}Hz)", freq, freq_raw, sigma)
        elif freq != freq_raw:
            lf.info("freq={:.9g}Hz → {:.9g}Hz (ceil to allowed precision {})", freq_raw, freq, rounding)
    _USED_FREQ_VALUES.append(freq)
    return freq


# =============================================================================
# Step 3 – Trim overlong runs
# =============================================================================


def _trim_overlong_runs(t_ns: NDArray[np.int64], freq: float) -> NDArray[np.bool_]:
    """
    Keep-mask: drop only samples the parking scan cannot place within 1 s of their floored label.

    Input is 1 s-discretised (N identical values per second at ~N Hz), so a surplus sample is data,
    not an error: the snap parking scan places it on the next free node. Surplus is therefore spread
    forward over the next seconds (no deletion); only when the accumulated shift makes k_i (earliest
    free node) exceed hi_i = node(label + 1 s) is that sample unplaceable and dropped. This keeps
    max |t_grid − t_label| ≤ 1 s by construction while preserving every placeable sample.

    k_i = i + max_accum(lo_j − j) is exactly the snap parking scan (lo = nearest node of the label,
    hi = nearest node of label + 1 s). Dropping one sample moves every later k one node back, so the
    earliest violator is dropped first, then k is recomputed; repeated until no moderate violator is
    left. excess > N is a spike's high-water mark (≫ 1 s), left to the outlier step.

    Activated only when the snap grid is exactly N Hz (dt_ns·N = 1 s). Fractional grids (e.g. 5.001 Hz)
    match the data's average rate and absorb N/N+1 run patterns without accumulated drift, so they are
    left to the snap parking scan — no deletion.
    O(n·iterations); iterations = number of unplaceable samples (small on real data).
    """
    keep = np.ones(t_ns.size, dtype=bool)
    dt_ns = np.int64(round(NS_F / freq))  # same dt as _snap_to_grid
    if (freq_int := _exact_int_grid(freq, dt_ns)) is None:  # fractional grid → snap absorbs surplus
        return keep
    lo = (t_ns + dt_ns // 2) // dt_ns  # nearest node of the label; global grid, labels are whole seconds
    hi = (t_ns + NS + dt_ns // 2) // dt_ns  # ... of label + 1 s: latest acceptable node
    while True:
        idx = np.flatnonzero(keep)
        pos = np.arange(idx.size, dtype=np.int64)
        excess = pos + np.maximum.accumulate(lo[idx] - pos) - hi[idx]  # earliest free node − latest, nodes
        b_viol = (excess > 0) & (
            excess <= freq_int
        )  # > 1 s beyond: shifted by an upstream spike → outlier step
        if not b_viol.any():
            return keep
        keep[idx[np.argmax(b_viol)]] = False  # earliest violator; one drop moves all later k one node back


# =============================================================================
# Step 4 – Hole detection
# =============================================================================


def _find_hole_edges(t_ns: NDArray[np.int64], dt_hole_ns: int) -> NDArray[np.int64]:
    """gap > dt_hole_ns → [0, h₁, …, n] segment boundaries. O(n)."""
    return np.r_[np.int64(0), np.flatnonzero(np.ediff1d(t_ns) > dt_hole_ns) + 1, np.int64(t_ns.size)]


def _detect_bursts(
    t_ns: NDArray[np.int64],
    dt_hole_ns: int,
    *,
    min_bursts: int = 5,
    duty_max: float = 0.5,
    rel_tol: float = 0.1,
) -> dict[str, float] | None:
    """
    Nearly periodic burst mode: bursts of ≈Burst_dt s every ≈Bursts_t s, separated by holes. O(n).

    Burst = segment between holes (gap > dt_hole_ns); first/last segment skipped (may be cut by chunk edge).
    Accepted iff ≥min_bursts bursts have span within ±max(rel_tol·median, 2 s) of the median (2 s = floor
    quantisation of both ends), ≥90 % of consecutive start gaps are whole multiples m·T₀ (T₀ = median gap;
    m>1 ⇒ missing bursts) within one burst span — period may drift or step — and duty < duty_max.
        Burst_dt = median(span) + 1   [s] distinct floored 1 s labels a burst occupies (:00…:58 → 59)
        Bursts_t = (last start − first start) / Σm   [s] mean period; stays valid under drift/steps
    Returns {"Burst_dt", "Bursts_t", "n_bursts"} or None (reason at DEBUG).
    freq is deliberately NOT estimated here: with starts aligned to whole seconds the floor error of
    span is the same in every burst (no averaging) → Σspan-based rate was biased ≈1 % (4.98 vs 5.03 Hz).
    """
    ec = _find_hole_edges(t_ns, dt_hole_ns)  # [0, h₁, …, n]
    if ec.size < min_bursts + 3:  # min_bursts interior + 2 edge segments
        lf.debug("burst mode rejected: {} segments", ec.size - 1)
        return None
    i0, i1 = ec[1:-2], ec[2:-1] - 1  # first/last sample of every interior burst
    span = (t_ns[i1] - t_ns[i0]) / NS_F
    if (med := np.median(span).item()) <= 0:
        return None
    b_full = np.abs(span - med) <= max(rel_tol * med, 2.0)  # drops truncated/split bursts
    if b_full.sum() < min_bursts:
        lf.debug("burst mode rejected: only {}/{} bursts of span {:.1f}s", b_full.sum(), span.size, med)
        return None
    start = (t_ns[i0[b_full]] - t_ns[i0[b_full][0]]) / NS_F  # relative start [s]; float64-safe
    gap = np.ediff1d(start)
    per0 = np.median(gap).item()
    m = np.rint(gap / per0)  # bursts between neighbours (>1 ⇒ missing ones); per-gap ⇒ no drift build-up
    if (b_reg := (m >= 1) & (np.abs(gap - m * per0) <= max(med, 2.0))).mean() < 0.9:
        lf.debug("burst mode rejected: starts irregular ({:.0%} of gaps fit T₀={:.1f}s)", b_reg.mean(), per0)
        return None
    if (period := start[-1] / m.sum().item()) * duty_max <= med:
        lf.debug("burst mode rejected: duty {:.0%}", med / period)
        return None
    return {"Burst_dt": med + 1.0, "Bursts_t": period.item(), "n_bursts": int(b_full.sum())}


# =============================================================================
# Step 5 – Outlier removal
# =============================================================================


def _bilateral_check(
    t_ns: NDArray[np.int64],
    dt_step_ns: int,
    threshold_ns: int,
    max_iter: int = 3,
    *,
    hole_edges: NDArray[np.int64] | None = None,
) -> NDArray[np.bool_]:
    """
    Isolated spike i: |Δfwd[i]−dt|>thresh ∧ |Δbwd[i]−dt|>thresh. O(n)/iter.
    Real gap: one side anomalous, other side normal → NOT flagged (see module docstring §table).
    Sustained backward: all internal diffs = +dt → NOT detected here; use _hwm_check.
    hole_edges: indices h of samples that start after a hole (t[h]−t[h−1] > dt_hole). The hole side is
        then taken as normal: a burst-edge sample whose floored second holds a single sample has 1 s on
        its inner side and a hole on the outer one — both "anomalous", yet it is valid data.
    """
    b_ok = np.ones(t_ns.size, dtype=bool)
    for _ in range(max_iter):
        good = np.flatnonzero(b_ok)
        t_cur = t_ns.copy()
        if not b_ok.all() and len(good) >= 2:
            t_cur[~b_ok] = np.interp(
                np.flatnonzero(~b_ok).astype(float), good.astype(float), t_ns[good].astype(float)
            ).astype(np.int64)
        dt_f = np.ediff1d(t_cur, to_begin=dt_step_ns)
        dt_b = np.ediff1d(t_cur, to_end=dt_step_ns)
        if hole_edges is not None:
            dt_f[hole_edges] = dt_step_ns  # hole side ≙ normal step (see docstring)
            dt_b[hole_edges - 1] = dt_step_ns
        b_bad = (np.abs(dt_f - dt_step_ns) > threshold_ns) & (np.abs(dt_b - dt_step_ns) > threshold_ns)
        if not b_bad.any() or (b_bad == ~b_ok).all():
            break
        b_ok &= ~b_bad
    return b_ok


def _hwm_check(
    t_ns: NDArray[np.int64],
    b_ok_bilateral: NDArray[np.bool_],
    threshold_ns: int,
) -> NDArray[np.bool_]:
    """
    Backward section: t_interp[i] < max_accum(t_interp)[i] − thresh. O(n).
    Operates on spike-interpolated signal so forward spikes don't falsely elevate HWM.
    """
    t_clean = t_ns.copy()
    if not b_ok_bilateral.all() and (good := np.flatnonzero(b_ok_bilateral)).size >= 2:
        t_clean[~b_ok_bilateral] = np.interp(
            np.flatnonzero(~b_ok_bilateral).astype(float), good.astype(float), t_ns[good].astype(float)
        ).astype(np.int64)
    return t_clean >= np.maximum.accumulate(t_clean) - threshold_ns


def _iso_ns(t: int) -> str:
    """ISO label of an epoch-ns value (OS-independent: no ``datetime.fromtimestamp`` range limits)."""
    return np.datetime_as_string(np.datetime64(int(t), "ns"), unit="s").tolist()  # np.str_ → str


def _remove_outliers_combined(
    t_ns: NDArray[np.int64],
    dt_step_ns: int,
    threshold_ns: int,
    *,
    hole_edges: NDArray[np.int64] | None = None,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_], dict[str, int]]:
    """
    Bilateral (spikes) + HWM (backward sections).  Details at DEBUG; summary in caller.
    Returns (b_ok, b_bilateral, b_hwm, {"n_spikes", "n_backward"}). hole_edges: see _bilateral_check.
    """
    b_bilateral = _bilateral_check(t_ns, dt_step_ns, threshold_ns, hole_edges=hole_edges)
    b_hwm = _hwm_check(t_ns, b_bilateral, threshold_ns)
    n_spikes, n_back = (~b_bilateral).sum().item(), (~b_hwm).sum().item()
    if n_spikes:
        lf.info(
            "bilateral spikes: {} at {}",
            n_spikes,
            [_iso_ns(t) for t in t_ns[~b_bilateral][:10]],
        )
    if n_back:
        lf.info(
            "HWM backward: {} pts [{} … {}]",
            n_back,
            *[_iso_ns(t) for t in t_ns[~b_hwm][[0, -1]]],
        )
    return b_bilateral & b_hwm, b_bilateral, b_hwm, {"n_spikes": n_spikes, "n_backward": n_back}


def split_sections(
    t_ns: NDArray[np.int64],
    *,
    min_rows: int = 1000,
    min_frac: float = 0.01,
    min_shift_ns: int = 3600 * NS,
    threshold_ns: int | None = None,
) -> list[int]:
    """Row indices where a big backward-shifted section starts ⇒ corrected-file parts.

    A backward jump (``t[i] < t[i−1]`` by more than *threshold_ns*, default 0.6 s) is a
    part boundary only when the rows before it and the shifted section after it are
    both big (≥ ``max(min_rows, min_frac·n)``) and the shift is ≥ *min_shift_ns*.
    A small backward tail (a few corrupt rows) is an outlier, not a part: the
    section must also be followed by a return to the pre-jump timeline, or run to
    the end.  Companion of :func:`robust_span` (same outlier notion, different
    question: is the shift a *section*?).
    """
    t = np.asarray(t_ns, dtype=np.int64)
    n = t.size
    if n < 2:
        return []
    threshold_ns = int(threshold_ns if threshold_ns is not None else 0.6 * NS)
    min_len = max(min_rows, int(min_frac * n))
    out: list[int] = []
    prev = 0
    for i in (np.flatnonzero(np.ediff1d(t) < -threshold_ns) + 1).tolist():
        if i - prev < min_len or t[i - 1] - t[i] < min_shift_ns:
            continue
        ret = np.flatnonzero(t[i:] >= t[i - 1] - threshold_ns)  # timeline returns to the pre-jump level
        if (int(ret[0]) if ret.size else n - i) < min_len:
            continue
        out.append(i)
        prev = i
    return out


def robust_span(
    t_ns: NDArray[np.int64],
    *,
    k: float = _SPAN_K,
) -> tuple[int, int]:
    """Outlier-free ``(min, max)`` of *t_ns*: median ± k·MAD envelope.

    Companion of the outlier logic in :func:`_correct_time`, but for *bounds* instead of a mask:
    the HWM cannot be used directly because one garbage value ahead raises the high-water mark
    and condemns every later good row.  The median and the median absolute deviation are immune
    to up to 50 % contamination, so shifted sections (a file clock moved back), isolated spikes
    and forward junk all fall outside ``median ± k·1.4826·MAD`` and cannot widen the span.
    Real holes are irrelevant here: bursts spread over the whole deployment still fit the
    envelope because MAD scales with the data spread.

    :param k: envelope width in robust sigmas (default :data:`_SPAN_K`).
    :returns: ``(lo, hi)`` in ns, clipped to the input's own min/max.
    """
    t = np.asarray(t_ns, dtype=np.int64)
    if t.size < 3:  # too few points for any consensus: trust them
        return (t.min().item(), t.max().item()) if t.size else (0, 0)
    med = np.median(t)
    mad = np.median(np.abs(t - med))
    if not mad:  # more than half the values identical: the envelope is exactly the median
        return int(max(med, t.min())), int(min(med, t.max()))
    lim = k * 1.4826 * mad
    keep = np.abs(t - med) <= lim
    return int(t[keep].min()), int(t[keep].max())


def edge_drops(
    t_ns: NDArray[np.int64],
    *,
    min_rows: int = 1000,
) -> list[tuple[int, int]]:
    """Short out-of-consensus runs at the file edges ⇒ row ranges to drop.

    A leading/trailing run outside :func:`robust_span` (garbage clock, a
    shifted edge block) inverts the file edges.  Dropping it while shorter
    than *min_rows* keeps the corrected file edge-monotonic; the dropped rows
    stay in the undo diff.  Longer runs are regime changes for
    :func:`split_sections`, not junk.

    :returns: ascending ``[(row_lo, row_hi)]`` ranges (empty ⇒ keep the file).
    """
    t = np.asarray(t_ns, dtype=np.int64)
    if t.size < 2:
        return []
    ok = t != np.iinfo(np.int64).min  # NaT sentinel
    if not ok.any():
        return []
    lo, hi = robust_span(t[ok])
    inside = ok & (t >= lo) & (t <= hi)
    if inside.all() or not inside.any():
        return []
    first = int(np.argmax(inside))
    last = t.size - 1 - int(np.argmax(inside[::-1]))
    out: list[tuple[int, int]] = []
    if 0 < first < min_rows:
        out.append((0, first))
    if last + 1 < t.size and t.size - 1 - last < min_rows:
        out.append((last + 1, t.size))
    return out


# =============================================================================
# Step 6 – Snap to grid
# =============================================================================


def _snap_segment_np(
    t_seg: NDArray[np.int64], seg_origin: np.int64, dt_step_ns: np.int64
) -> NDArray[np.int64]:
    """
    Snap t_seg → g(k) = seg_origin + k·dt_step, strictly monotone.

    k = (t − origin + dt/2) // dt          ← nearest-node rounding
    k = max_accum(k)                        ← monotone
    Parking scan (overflow across equal-k runs):
        excl_cum = prefix_sum(run_lens, exclusive)
        run_k_adj = max_accum(run_k − excl_cum) + excl_cum
    Reconstruct: repeat(run_k_adj, run_lens) + within_run_pos
    After _trim_overlong_runs: every kept sample is within 1 s of its floored label; surplus may
    overflow to following nodes, but only unplaceable samples were dropped.
    """
    k = (t_seg - seg_origin + dt_step_ns // 2) // dt_step_ns
    k = np.maximum.accumulate(k)
    is_new = np.ediff1d(k, to_begin=1) != 0
    rs = np.flatnonzero(is_new)
    rl = np.ediff1d(rs, to_end=k.size - rs[-1]).astype(np.int64)
    run_k = k[rs].copy()
    excl_cum = np.r_[np.int64(0), np.cumsum(rl[:-1])]
    run_k = np.maximum.accumulate(run_k - excl_cum) + excl_cum
    ar = np.arange(k.size, dtype=np.int64)
    return (
        seg_origin
        + (np.repeat(run_k, rl) + ar - np.maximum.accumulate(np.where(is_new, ar, np.int64(0)))) * dt_step_ns
    )


def _snap_to_grid(
    t_ns: NDArray[np.int64],
    b_ok: NDArray[np.bool_],
    freq: float,
    seg_edges: NDArray[np.int64],
    *,
    origin_ns: int | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.bool_], dict]:
    """
    Snap per segment; origin = t_good[0] unless origin_ns is given. _correct_time passes
    GRID_ORIGIN_NS (epoch) for every segment, so all chunks/probes with the same locked freq lie on ONE
    lattice origin_ns + k·dt_step. Per-chunk origins would give fractional grids different phases.
    Returns (t_corrected_ns, b_monotone, snap_stats).

    snap_stats keys: rms_max rms_mean rms_theory n_segs seg_rms — aggregate quality only.
    alarm_segs: list[(i0, i1)] segment ranges (into input t_ns) where RMS > alarm threshold —
        caller flags the FULL [i0, i1) range with DiagBit.ALARM
    """
    dt_step_ns = np.int64(round(NS_F / freq))
    rms_q = rms_quantization_theory(freq)
    t_out = t_ns.copy()
    seg_rms: list[float] = []
    n_segs = seg_edges.size - 1

    for i_s, (i0, i1) in enumerate(zip(seg_edges[:-1], seg_edges[1:])):
        seg_mask = b_ok[i0:i1]
        t_good = t_ns[i0:i1][seg_mask]
        if t_good.size < 2:
            continue
        origin = np.int64(t_good[0] if origin_ns is None else origin_ns)  # per-segment 1 s anchor | common
        t_snapped = _snap_segment_np(t_good, origin, dt_step_ns)
        rms_s = (np.sqrt(np.mean((t_good - t_snapped).astype(float) ** 2)) / NS_F).item()
        seg_rms.append(rms_s)
        if i_s < 3:
            lf.debug(
                "seg {}/{} n={}: RMS={:.4f}s (q_theory={:.4f}s ×{:.2f}) nu={}",
                i_s + 1,
                n_segs,
                t_good.size,
                rms_s,
                rms_q,
                rms_s / max(rms_q, 1e-12),
                int((np.diff(t_snapped) != dt_step_ns).sum()),
            )
        good_idx = np.flatnonzero(seg_mask)
        t_out[i0 + good_idx] = t_snapped
        if (bad_idx := np.flatnonzero(~seg_mask)).size and good_idx.size >= 2:
            # Snap interpolated values to the grid — they're estimates anyway,
            # and landing on-grid guarantees minimum spacing = dt_step (>> float64 resolution).
            t_out[i0 + bad_idx] = (
                origin
                + np.rint(
                    (
                        np.interp(
                            bad_idx.astype(np.float64),
                            good_idx.astype(np.float64),
                            t_snapped.astype(np.float64),
                        )
                        - origin
                    )
                    / dt_step_ns
                ).astype(np.int64)
                * dt_step_ns
            )

    b_monotone = np.ediff1d(t_out, to_begin=1) > 0
    rms_max = max(seg_rms) if seg_rms else 0.0
    rms_mean = sum(seg_rms) / len(seg_rms) if seg_rms else 0.0

    if n_non := (~b_monotone).sum().item():
        lf.warning("{} interpolated outlier position(s) non-monotone after snap (masked)", n_non)
    lf.debug(
        "snap {}/{} segs RMS: mean={:.4f}s max={:.4f}s q_theory={:.4f}s",
        n_segs - seg_rms.count(0),
        n_segs,
        rms_mean,
        rms_max,
        rms_q,
    )

    return (
        t_out,
        b_monotone,
        {
            "rms_max": rms_max,
            "rms_mean": rms_mean,
            "rms_theory": rms_q,
            "n_segs": n_segs,
            "seg_rms": seg_rms,
        },
    )


# =============================================================================
# Step 7 – Orchestrator
# =============================================================================


def _null_snap_stats(freq: float, n_segs: int) -> dict:
    """Placeholder snap_stats for non-snap modes; seg_rms=[]."""
    return {
        "rms_max": 0.0,
        "rms_mean": 0.0,
        "rms_theory": rms_quantization_theory(freq),
        "n_segs": n_segs,
        "seg_rms": [],
    }


def _correct_time(
    t_ns: NDArray[np.int64],
    cfg_in: MutableMapping[str, Any],
    process: bool | str | None,
    b_in_range: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.bool_], dict, NDArray[np.uint8]]:
    """
    Full pipeline on int64 ns array; returns (t_out_ns, b_monotone, stats, action).

    b_in_range: bool mask — ALL outlier/snap ops restricted to True positions so that
    out-of-range data (time_ranges config) can never elevate the HWM or set drift.
    None → all True (process whole array).

    Returns:
    action: uint8[n] bitmask per sample (DiagBit members); stored sparse by caller.
    stats keys:
    - n_total n_trim n_spikes n_backward n_holes freq;
    - Burst_dt, Bursts_t: burst parameters, s (None if not a burst-mode probe);
    - snap_stats keys.
    """
    if t_ns.size < 2:
        return t_ns.copy(), np.ones(t_ns.size, bool), {}, np.zeros(t_ns.size, np.uint8)

    if b_in_range is None:
        b_in_range = np.ones(t_ns.size, bool)
    in_idx = np.flatnonzero(b_in_range)  # positions trusted by time_ranges
    t_sub = t_ns[in_idx]  # ALL subsequent ops on this subset

    freq = _resolve_freq(t_sub, cfg_in)
    dt_step_ns = np.int64(round(NS_F / freq))
    # The snap grid is exactly N Hz iff its integer dt divides 1 s into N equal steps. Fractional grids
    # (e.g. 5.001 Hz) absorb N/N+1 run patterns and must neither trim genuine surplus samples nor use the
    # exact-N alarm bound.
    b_exact_int = _exact_int_grid(freq, dt_step_ns) is not None
    thresh_s = float(cfg_in.get("corr_time_outlier_threshold_s", 0.6))
    min_hole = cfg_in.get("dt_interp_between", timedelta(seconds=1.5))
    dt_hole_ns = np.int64(
        max(
            (min_hole.total_seconds() if isinstance(min_hole, timedelta) else min_hole),
            2.0 / freq,
        )
        * NS_F
    )
    if burst := _detect_bursts(t_sub, int(dt_hole_ns)):
        # metadata (as fs_last)
        burst_dt, bursts_t = cfg_in["Burst_dt"], cfg_in["Bursts_t"] = burst["Burst_dt"], burst["Bursts_t"]
        # Collect per-chunk burst params for a robust (median) metadata update after the probe load.
        _BURST_VALUES.append((burst_dt, bursts_t))
        lf.info(
            "Bursts ({}) found with dt={:.2f}s every T={:.3f}s ",
            burst["n_bursts"],
            burst_dt,
            bursts_t,
            # burst_dt / bursts_t,  # (duty {:.1%})
        )
    else:  # not a burst-mode probe
        burst_dt = bursts_t = None
    lf.debug(
        "n={} in-range={} freq={:.6g}Hz dt_step={:.3f}s dt_hole={:.2f}s thresh={}s",
        t_ns.size,
        in_idx.size,
        freq,
        float(dt_step_ns) / NS_F,
        float(dt_hole_ns) / NS_F,
        thresh_s,
    )

    # Trim unplaceable surplus on exact-integer grids (fractional grids absorb it; see _trim_overlong_runs)
    # burst probes: extra sample of a second = label swap at burst edge, no drift (each burst re-anchors)
    b_trim_s = _trim_overlong_runs(t_sub, freq) if b_exact_int and not burst else np.ones(t_sub.size, bool)
    if n_trim := (~b_trim_s).sum().item():
        lf.warning(
            "Trimmed {} unplaceable sample(s) (shift > 1 s at {:.6g}Hz): prevented ≈{:.1f}s drift",
            n_trim,
            freq,
            n_trim * float(dt_step_ns) / NS_F,
        )

    # Outlier removal (HWM never sees out-of-range data → HWM safe)
    # Burst mode: samples next to a hole are burst edges, not spikes (see _bilateral_check)
    hole_edges_s = np.flatnonzero(np.ediff1d(t_sub) > dt_hole_ns) + 1 if burst else None
    b_ok_s, b_bil_s, b_hwm_s, out_stats = _remove_outliers_combined(
        t_sub, int(dt_step_ns), int(thresh_s * NS_F), hole_edges=hole_edges_s
    )
    b_ok_s &= b_trim_s
    if n_total := in_idx.size - b_ok_s.sum().item():  # unique removed (overlap not double-counted)
        lf.info(
            "Removed {:.1f}% = ({} overlong + {} spike + {} backward{})/{}",
            100 * n_total / max(in_idx.size, 1),
            n_trim,
            out_stats["n_spikes"],
            (n_back := out_stats["n_backward"]),
            " (clock correction?)" if n_back else "",
            in_idx.size,
        )
    else:
        lf.debug("No outliers / overlong runs in in-range data")

    # Hole segmentation on clean subset; edges are indices into t_sub
    clean_s = np.flatnonzero(b_ok_s)
    ec = _find_hole_edges(t_sub[b_ok_s], dt_hole_ns)
    seg_edges_s = np.r_[np.int64(0), clean_s[ec[1:-1]], np.int64(t_sub.size)]
    if n_holes := seg_edges_s.size - 2:
        lf.debug(
            "{} segments: {} hole{} > {:.2f}s",
            n_holes + 1,
            n_holes,
            "s" if n_holes > 1 else "",
            dt_hole_ns.item() / NS,
        )

    # Snap → delete_inversions → mask-only + warns if `process` is unknown
    if process in (True, "increase", "True") or (process is None and cfg_in.get("corr_time_mode")):
        # One lattice for every chunk/segment (see GRID_ORIGIN_NS); per-chunk origins would give
        # fractional grids different phases and break cross-chunk alignment.
        t_sub_out, b_mono_s, snap_stats = _snap_to_grid(
            t_sub, b_ok_s, freq, seg_edges_s, origin_ns=GRID_ORIGIN_NS
        )
    else:
        t_sub_out = t_sub.copy()
        b_mono_s = (np.ediff1d(t_sub_out, to_begin=1) > 0) & b_ok_s
        snap_stats = _null_snap_stats(freq, n_holes + 1)
        if process == "delete_inversions":
            # Timestamps unchanged; non-monotone positions (after bilateral+HWM) masked in b_ok.
            # Differs from False (skips _correct_time) and None (no config): still runs
            # trim + outlier removal so that backward sections are properly excised first.
            lf.info(
                "delete_inversions: {}/{} non-monotone masked, timestamps unchanged",
                (~b_mono_s).sum().item(),
                t_sub.size,
            )
        else:
            if process is not None:
                lf.warning("unknown process={!r} — falling back to mask-only", process)

            lf.info("process={}: mask-only, timestamps unchanged", process)
    # Final strict-monotonicity guard on kept points: single-pass high-water-mark filter (same technique as
    # _hwm_check) ≡ iterative "drop violators, recheck", but O(n) and b_mono_s keeps its full t_sub length
    idx_mono_s = np.flatnonzero(b_mono_s)
    t_mono_s = t_sub_out[idx_mono_s]
    b_incr = np.ones(t_mono_s.size, bool)  # 1st kept point is the reference → never a violator
    b_incr[1:] = t_mono_s[1:] > np.maximum.accumulate(t_mono_s)[:-1]
    if n_viol := (~b_incr).sum().item():
        lf.warning("Monotonicity violated in {} samples => del. each at right", n_viol)
        b_mono_s[idx_mono_s] = b_incr

    # Map results back to full-length arrays
    t_out = t_ns.copy()
    t_out[in_idx] = t_sub_out

    b_monotone = np.zeros(t_ns.size, bool)
    b_monotone[in_idx] = b_mono_s  # out-of-range positions stay False

    # Point-wise correction magnitude for DiagBit.ALARM (and the log below)
    # mono_full_idx aligns 1:1 with dc: full-array positions of the monotone t_sub subset.
    # Threshold = largest offset a NON-drifting grid can produce vs floored input:
    #   integer Hz: 1 s (_trim_overlong_runs places every kept sample ≤ 1 s after its floored label);
    #   fractional Hz: runs of N and N+1 samples start at varying phase → offset within the floored second
    #   is <1 s, plus nearest-node rounding ±dt/2 ⇒ 1 s + dt/2 (5.03 Hz: 6th sample of a second → ≈1.1 s)
    mono_full_idx = in_idx[b_mono_s]
    dt_corr = (t_sub_out[b_mono_s].astype(float) - t_sub[b_mono_s].astype(float)) / NS_F
    dt_step_s = float(dt_step_ns) / NS_F
    alarm_thr = (
        1.0
        if not burst and b_exact_int  # bursts: floored labels ⇒ 1 s + dt/2 even at N Hz
        else 1.0 + dt_step_s / 2
    ) + 1e-9
    alarm_mask = np.abs(dt_corr) > alarm_thr
    # Build action array — every algorithmic decision recorded here for display on two rows
    action = np.zeros(t_ns.size, np.uint8)
    action[~b_in_range] |= DiagBit.OUT_OF_RANGE.value  # row 0: property
    action[in_idx[~b_trim_s]] |= DiagBit.TRIM.value  # row 1: fate
    action[in_idx[~b_bil_s]] |= DiagBit.SPIKE.value  # row 1: fate
    action[in_idx[~b_hwm_s]] |= DiagBit.BACKWARD.value  # row 1: fate
    if n_holes:
        action[in_idx[clean_s[ec[1:-1]]]] |= DiagBit.HOLE.value  # row 0: property
    action[mono_full_idx[alarm_mask]] |= DiagBit.ALARM.value  # row 0: property, point-wise
    action[in_idx[~b_mono_s]] |= DiagBit.NOT_MONO.value  # row 0: property

    n_alarm = alarm_mask.sum().item()
    n_mono = b_monotone.sum().item()
    n_not_mono = t_ns.size - n_mono
    dt_min = dt_corr.min().item() if dt_corr.size else 0.0
    dt_max = dt_corr.max().item() if dt_corr.size else 0.0
    msgs = [f"removed: {pct_removed:.1f}%,"] if (pct_removed := 100 * n_total / max(in_idx.size, 1)) else []
    msgs_corr = [f"correction [{dt_min:.3f}, {dt_max:.3f}]s"]
    if n_alarm or n_not_mono > in_idx.size * 0.001:
        n_in_range = b_in_range.sum().item()
        msgs += [f"not monotone: {n_not_mono}/{n_in_range},"] if n_not_mono else []
        msgs += (
            [f"out of range: {n_not_in_range}/{b_in_range.sum().item()},"]
            if (n_not_in_range := (t_ns.size - n_in_range))
            else []
        )
        msgs += [f"spikes: {_},"] if (_ := out_stats["n_spikes"]) else []
        msgs += [f"backward: {_},"] if (_ := out_stats["n_backward"]) else []
        if msgs:
            msgs[-1] = msgs[-1][:-1] + ";"
        msgs += [f"{n_alarm} pts > alarm {alarm_thr:.2f}s:"] if n_alarm else []
        lf.warning(" ".join(msgs + msgs_corr))
    else:
        msgs += [f"not monotone: {n_not_mono}/{t_ns.size};"] if n_not_mono else []
        lf.info(" ".join(msgs + msgs_corr))

    return (
        t_out,
        b_monotone,
        {
            "n_total": n_total,
            "n_trim": n_trim,
            **out_stats,
            "n_holes": n_holes,
            "freq": freq,
            "Burst_dt": burst_dt,
            "Bursts_t": bursts_t,
            **snap_stats,
        },
        action,
    )


# =============================================================================
# Public API
# =============================================================================


def time_corr(
    date: pd.Series | pd.Index | np.ndarray,
    cfg_in: MutableMapping[str, Any],
    process: str | bool | None = None,
    path_save_diagnostics: Path | None = None,
    *,
    diag_first: int = 0,
) -> tuple[np.ndarray, NDArray[np.bool_]]:
    """Correct timestamps from low-resolution sensor data.

    cfg_in keys:
        dt_from_utc           timedelta    UTC offset to subtract
        time_ranges           Sequence     flat [s1,e1,s2,e2,…], any time-like/None (NaT=open);
                                           parsed once by parse_time_ranges → datetime64[ns]
        fs                    float        locked frequency (Hz); overrides the estimate
        fs_last               float        last-file raw estimate (fallback)
        fs_rounding           float        allowed freq precision: >1 decimals, 0<x≤1 Hz step, 0/None exact;
                                          ceil((f−3σ)/step) up (higher grid rate ⇒ fewer drops); chunked
                                          loads lock the first estimate for all chunks of the probe
        corr_time_mode        str          as process when process is None
        b_keep_not_a_time     bool         preserve NaT positions in output
        dt_interp_between     timedelta    min gap = real hole (default 1.5 s)
        corr_time_outlier_threshold_s   float        spike/backward threshold (default 0.6 s)
    process: None/False | True/'increase' | 'delete_inversions'
    diag_first: skip first *diag_first* samples when saving diagnostics (used by
        csv_process to exclude the ``t_prev`` overlap region, preventing duplicate
        events across chunks).  When > 0, the per-chunk plot is also skipped —
        the caller should generate a single final plot from the accumulated NPZ.

    Returns (tim_utc, b_ok): tz-naive datetime64[ns] (values UTC) + bool mask, same length as date.
    """
    if not len(date):
        return np.array([], dtype="datetime64[ns]"), np.bool_([])
    if process == "False":
        process = False
    elif process in ("True", "increase"):
        process = True
    if process is None:
        process = cfg_in.get("corr_time_mode")

    t_in = to_utc(date, cfg_in.get("dt_from_utc"))  # datetime64[ns] numpy
    b_nat = np.isnat(t_in)
    n_nat = int(b_nat.sum())
    t_use = t_in[~b_nat] if n_nat else t_in
    if n_nat:
        lf.info("{} NaT: {}", n_nat, "kept" if cfg_in.get("b_keep_not_a_time") else "will interpolate")

    # Edge-row data (config generation: only first/last CSV rows ± t_prev overlap)
    # — too few points for frequency estimation; skip _correct_time entirely.
    if t_use.size <= 4:
        if process not in (False, None):
            lf.warning(
                "time correction skipped: only {} value(s) — too few for freq estimation",
                t_use.size,
            )
        lf.debug("{} edge-row value(s), correction skipped", t_use.size)
        b_out = np.ones(len(t_in), bool)
        if n_nat:
            b_out[b_nat] = False
        return t_in, b_out

    # Build range mask BEFORE correction — prevents out-of-range data from entering HWM
    t_ns = t_use.view(np.int64).copy()
    b_in_range = make_range_mask(t_ns, parse_time_ranges(cfg_in.get("time_ranges")))
    if n_out := (~b_in_range).sum().item():
        lf.info("{}/{} pts outside time_ranges (excluded from correction)", n_out, t_ns.size)

    if (process is not False) and b_in_range.any():
        t_c, b_mono, stats, action = _correct_time(t_ns, cfg_in, process, b_in_range)
    else:
        t_c = t_ns
        b_mono = (np.ediff1d(t_c, to_begin=1) > 0) & b_in_range
        if cfg_in.get("corr_time_mode") == "interpolate_dup_time":
            # Display keeps every row: rows sharing one recorded second are real
            # samples, spread apart later instead of resolved to a single winner.
            b_mono = (np.ediff1d(t_c, to_begin=1) >= 0) & b_in_range
        else:
            # The adjacent check misses a duplicate when a dropped backward row sits between two
            # equal values (a forward spike equal to a later good row).  Keep the occurrence that
            # fits its raw neighbours best: the spike is isolated by huge gaps, the good row is not.
            idx_kept = np.flatnonzero(b_mono)
            if idx_kept.size:
                _, inv, counts = np.unique(t_c[idx_kept], return_inverse=True, return_counts=True)
                b_unique = np.ones(idx_kept.size, bool)
                for grp in np.flatnonzero(counts > 1):
                    members = np.flatnonzero(inv == grp)  # positions in idx_kept
                    dup_pos = idx_kept[members]

                    def neighbour_gap(i: int) -> int:
                        prev = t_c[i - 1] if i else t_c[i]
                        nxt = t_c[i + 1] if i + 1 < t_c.size else t_c[i]
                        return int(abs(int(t_c[i]) - int(prev)) + abs(int(nxt) - int(t_c[i])))

                    best = min(dup_pos.tolist(), key=neighbour_gap)
                    b_unique[members[dup_pos != best]] = False
                b_mono[idx_kept[~b_unique]] = False
        action = np.zeros(t_ns.size, np.uint8)
        action[~b_in_range] |= DiagBit.OUT_OF_RANGE.value
        stats = {"n_total": 0, "rms_max": 0.0, "alarm": False, "freq": 0.0, "rms_theory": 0.0, "seg_rms": []}
        lf.debug("process=False: UTC + range mask only{}", log_init.context_tag("file"))

    # Re-insert NaTs; always return len(t_in)
    if n_nat:
        t_out_ns = np.full(len(t_in), np.iinfo(np.int64).min, np.int64)
        b_out = np.zeros(len(t_in), bool)
        t_out_ns[~b_nat] = t_c
        b_out[~b_nat] = b_mono
    else:
        t_out_ns = t_c
        b_out = b_mono
    if path_save_diagnostics and action.any():
        # Slice away t_prev overlap to prevent duplicate events across chunks
        ds = slice(diag_first, None) if diag_first else slice(None)

        p = get_diagnostic_save_name(t_ns[ds], path_save_diagnostics)
        if p.suffix != ".npz":
            p = p.with_suffix(".npz")
        if p := save_time_corr_diagnostics(
            t_ns[ds],
            t_c[ds],
            action[ds],
            stats,
            cfg_in,
            p,
            is_first_chunk=not diag_first,
        ):  # Store resolved path so csv_read_gen can produce the final consolidated plot
            cfg_in["_diag_npz_path"] = str(p)

    t_out = t_out_ns.view("datetime64[ns]")
    t_good = t_out[b_out]
    if (
        cfg_in.get("corr_time_mode") != "interpolate_dup_time"
        and t_good.size
        and (n_dup := t_good.size - np.unique(t_good).size)
    ):
        # Find first duplicate via sorted adjacent comparison
        sorted_idx = np.argsort(t_good.view(np.int64))
        t_sorted = t_good[sorted_idx]
        dup_at = np.flatnonzero(np.diff(t_sorted.view(np.int64)) == 0)[0]
        raise ValueError(
            f"time_corr produced {n_dup} duplicate timestamp(s). "
            f"First duplicate: {t_sorted[dup_at]} (n_good={t_good.size})"
        )
    return t_out, b_out


# =============================================================================
# Diagnostics – save
# =============================================================================


def save_time_corr_diagnostics(
    t_obs_ns: NDArray[np.int64],
    t_corr_ns: NDArray[np.int64],
    action: NDArray[np.uint8],
    stats: dict,
    cfg_in: Mapping[str, Any],
    p,
    *,
    is_first_chunk: bool = False,
) -> Path | None:
    p = Path(p)
    if p.is_dir():
        p = get_diagnostic_save_name(t_obs_ns, p)
    if p.suffix != ".npz":
        p = p.with_suffix(".npz")
    """
    Save sparse NPZ at positions where action ≠ 0 (algorithmic decisions only).

    **Append-merge**: when the target NPZ already exists, arrays are accumulated
    — new ``index`` values are offset by the stored ``n`` (series length),
    ``action`` / ``dt_s`` are concatenated, and ``n`` is summed.  ``freq`` /
    ``rms_theory`` keep the latest non-zero value.  This enables chunked CSV
    loading to produce a single consolidated diagnostics file per probe.

    Sparsity relies on flags, not |dt_s| magnitude: floor-reconstruction inherently gives
    most corrected points in 1 s-floored data a large |dt_s| (up to ~1 s, RMS≈rms_theory)
    even when nothing is wrong — that's the algorithm's normal output, not an anomaly.
    A magnitude threshold therefore cannot separate "expected" from "flagged" here; DiagBit
    is the only reliable criterion. DiagBit.ALARM is assigned point-wise (|dt_s| > threshold
    per sample, see DiagBit docstring) rather than by segment-average, so every individually
    anomalous position is captured — a segment's mean RMS can hide such points entirely.

    Stored arrays:
        index      int32[k]    flagged positions (sorted; see DiagBit for what sets a flag)
        action     uint8[k]    DiagBit bitmask (see class docstring for row 0/1 semantics)
        dt_s       float32[k]  t_corr−t_obs [s]
        freq       float64[]   scalar — estimated frequency (from latest chunk)
        rms_theory float64[]   scalar — RMS_q(freq), unavoidable quantisation floor
        n          int64[]     scalar — full series length (sum across chunks; needed for
                                build_show_diag column alignment)
    NOT stored (trivially re-derivable):
        dt_obs_s = np.ediff1d(t_obs_ns) / 1e9   (one-liner from source)

    Load: d=np.load(p); dropped = (d['action'] & _ROW_MASKS[1]) != 0; dt_s = d['dt_s']
    """
    try:
        if not (sig := np.flatnonzero(action)).size:
            lf.debug("no significant events — skip diagnostics")
            return None
        dt_s = ((t_corr_ns[sig] - t_obs_ns[sig]).astype(np.float64) / NS_F).astype(np.float32)
        # Fate-bit points (TRIM|SPIKE|BACKWARD) were dropped+interpolated — correction undefined
        dt_s[(action[sig] & _ROW_MASKS[1]) != 0] = np.float32(np.nan)

        # Clear stale NPZ from previous run on first chunk of this file.
        # Without this, append-merge accumulates events/n across runs → n grows
        # unbounded → build_show_diag(n) creates (2, n) matrix exceeding 2^23 columns.
        if is_first_chunk and p.is_file():
            p.unlink()
            lf.debug("Cleared stale diagnostics from previous run: {}", p.name)

        # Prepare new chunk arrays
        new_index = sig.astype(np.int32)
        new_action = action[sig]
        new_dt_s = dt_s
        new_n = np.int64(t_obs_ns.size)
        freq_val = np.float64(stats.get("freq", 0))
        rms_val = np.float64(stats.get("rms_theory", 0))

        # Append-merge: accumulate diagnostics across CSV chunks into one NPZ.
        # Chunked CSV loading calls time_corr per block; without merge, each
        # block would overwrite the previous diagnostics file.
        if p.is_file():
            try:
                old = np.load(p, allow_pickle=False)
                offset = int(old["n"].item())
                new_index = np.concatenate([old["index"], new_index + offset])
                new_action = np.concatenate([old["action"], new_action])
                new_dt_s = np.concatenate([old["dt_s"], new_dt_s])
                new_n = np.int64(offset + t_obs_ns.size)
                # Keep non-zero freq/rms from latest chunk; fall back to stored
                freq_val = freq_val if freq_val else old["freq"]
                rms_val = rms_val if rms_val else old["rms_theory"]
            except Exception:
                lf.warning("Could not merge existing diagnostics — overwriting", exc_info=True)

        np.savez_compressed(
            p,
            index=new_index,
            action=new_action,
            dt_s=new_dt_s,
            freq=freq_val,
            rms_theory=rms_val,
            n=new_n,
        )
        # Per-flag event counts via direct DiagBit iteration — names double as legend labels
        counts = {bit.name: ((new_action & bit) != 0).sum().item() for bit in DiagBit}
        lf.debug(
            "diagnostics {} saved ({} events): {}",
            p,
            len(new_index),
            ", ".join(f"{k}={v}" for k, v in counts.items() if v),
        )
        return p
    except Exception:
        lf.warning("Could not save diagnostics", exc_info=True)
        return None


def get_diagnostic_save_name(t_obs_ns, p: Path):
    if p.is_dir():
        ts0 = datetime.fromtimestamp(t_obs_ns[0] // 1e9, tz=UTC)
        ts1 = datetime.fromtimestamp(t_obs_ns[-1] // 1e9, tz=UTC)
        p = p / f"{ts0:%y%m%d_%H%M}-{ts1:%H%M}_dt"
    return p
