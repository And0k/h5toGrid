"""
test_time_corr_new.py — pytest suite for time_corr_new.py

Covers: rms_quantization_theory, _make_range_mask, _estimate_freq_np,
        _trim_overlong_runs, _bilateral_check / _hwm_check,
        _snap_segment_np / _snap_to_grid, _correct_time (delete_inversions,
        time_ranges HWM-isolation regression, whole-segment ALARM flagging),
        save_time_corr_diagnostics, build_show_diag / build_diag_cmap.

Run:  pytest test_time_corr_new.py -v
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from csv_io.plot_time_corr_diagnostics import build_diag_cmap, build_show_diag, plot_time_corr_diagnostics

# import importlib.util, logging, sys, types
# # ---------------------------------------------------------------------------
# # Bootstrap: stub package, load module directly from sibling file
# # ---------------------------------------------------------------------------
# _pkg   = types.ModuleType("tcm")
# _utils = types.ModuleType("utils.init")
# # Null adapter: avoids %-vs-{} format conflict between stdlib logging and LoggingStyleAdapter
# _NullLog = type("L", (), {m: (lambda *a, **k: None) for m in ("debug","info","warning","error","exception")})
# _utils.LoggingStyleAdapter  = lambda n: _NullLog()                    # type: ignore[attr-defined]
# _utils.dir_create_if_need   = lambda p: (p.mkdir(parents=True, exist_ok=True), p)[-1]  # type: ignore
# sys.modules.update({"tcm": _pkg, "utils.init": _utils})
# _spec = importlib.util.spec_from_file_location(
#     "csv_io.time_corr", Path(__file__).with_name("utils/time_corr.py"))
# _m = importlib.util.module_from_spec(_spec)      # type: ignore[arg-type]
# _m.__package__ = "tcm"
# sys.modules["csv_io.time_corr"] = _m
# _spec.loader.exec_module(_m)                      # type: ignore[union-attr]
from csv_io.time_corr import (
    _ROW_MASKS,
    GRID_ORIGIN_NS,
    NS,
    DiagBit,
    TimeLike,
    _bilateral_check,
    _ceil_to_precision,
    _correct_time,
    _estimate_freq_np,
    _exact_int_grid,
    _hwm_check,
    _resolve_freq,
    _snap_segment_np,
    _snap_to_grid,
    _trim_overlong_runs,
    drain_burst_values,
    drain_freq_values,
    drain_used_freq_values,
    edge_drops,
    format_time_ranges,
    make_range_mask as _mask_datetime64,
    parse_time_ranges,
    robust_freq,
    robust_span,
    rms_quantization_theory,
    save_time_corr_diagnostics,
    split_sections,
    time_corr,
)

# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------
_CFG: dict = {"corr_time_outlier_threshold_s": 0.6}


def make_range_mask(t_ns: np.ndarray, time_ranges: Sequence[TimeLike] | None) -> np.ndarray:
    """Test-side text boundary: mixed time-like input → canonical datetime64[ns], then the primitive."""
    return _mask_datetime64(t_ns, parse_time_ranges(time_ranges))


def _floor(t: np.ndarray) -> np.ndarray:
    """Floor int64 ns timestamps to second boundary."""
    return (t // NS) * NS


def _seq(freq: float = 5.0, n: int = 200, t0: int = 0) -> np.ndarray:
    """Floored N-Hz sequence of n samples."""
    return _floor(np.arange(t0, t0 + n * int(round(1e9 / freq)), int(round(1e9 / freq)), np.int64))


def _fractional(freq: float, n_secs: int) -> np.ndarray:
    """floor(freq) or ceil(freq) samples/s, proportion matching frac(freq)."""
    N = int(freq)
    frac = freq - N
    hi = set(np.round(np.linspace(0, n_secs - 1, int(n_secs * frac))).astype(int))
    return np.array([m * NS for m in range(n_secs) for _ in range(N + (1 if m in hi else 0))], np.int64)


def _burst(
    freq: float = 5.0, n: int = 20, blen: int = 10, gap_s: float = 5.0, aligned: bool = False
) -> np.ndarray:
    """Floored burst: blen pts at freq, gap_s silence, repeat n times."""
    dt = int(round(1e9 / freq))
    parts: list[np.ndarray] = []
    t0 = 0
    for _ in range(n):
        if aligned:
            t0 = ((t0 + NS - 1) // NS) * NS
        parts.append(np.arange(t0, t0 + blen * dt, dt, np.int64))
        t0 = parts[-1][-1] + int(gap_s * NS)
    return _floor(np.concatenate(parts))


# ===========================================================================
class TestRmsQuantization:
    # ===========================================================================

    @pytest.mark.parametrize(
        "N, exp", [(1, 0.0), (2, 0.354), (4, 0.468), (5, 0.490), (6, 0.505), (10, 0.534)]
    )
    def test_known_values(self, N: int, exp: float) -> None:
        assert abs(rms_quantization_theory(float(N)) - exp) < 0.002

    def test_below_2_is_zero(self) -> None:
        assert rms_quantization_theory(1.4) == 0.0  # round(1.4)=1 < 2

    def test_noninteger_uses_round(self) -> None:
        # round(5.6) = 6, so result should match N=6
        assert rms_quantization_theory(5.6) == pytest.approx(rms_quantization_theory(6.0))


# ===========================================================================
class TestMakeRangeMask:
    # ===========================================================================
    _BASE = pd.Timestamp("2000-01-01 10:00", tz="UTC").value

    def _t(self, *offsets_s: int) -> np.ndarray:
        return np.array([self._BASE + o * NS for o in offsets_s], np.int64)

    def test_empty_all_true(self) -> None:
        assert make_range_mask(self._t(0, 60, 120), []).all()

    def test_inside_interval(self) -> None:
        t = self._t(0, 300, 600)
        tr = [pd.Timestamp("2000-01-01 10:00", tz="UTC"), pd.Timestamp("2000-01-01 10:10", tz="UTC")]
        assert make_range_mask(t, tr).all()

    def test_outside_interval(self) -> None:
        t = self._t(0, 300)
        tr = [pd.Timestamp("2000-01-01 11:00", tz="UTC"), pd.Timestamp("2000-01-01 12:00", tz="UTC")]
        assert not make_range_mask(t, tr).any()

    def test_nat_start_open_lower(self) -> None:
        t = self._t(-3600, 0, 3601)
        tr = [pd.NaT, pd.Timestamp("2000-01-01 10:30", tz="UTC")]
        m = make_range_mask(t, tr)
        assert m[0] and m[1] and not m[2]

    def test_nat_end_open_upper(self) -> None:
        t = self._t(0, 3600, 7200)
        tr = [pd.Timestamp("2000-01-01 10:30", tz="UTC"), pd.NaT]
        m = make_range_mask(t, tr)
        assert not m[0] and m[1] and m[2]

    def test_multi_range(self) -> None:
        t = self._t(0, 300, 3600, 3900, 7200)
        tr = [
            pd.Timestamp("2000-01-01 10:00", tz="UTC"),
            pd.Timestamp("2000-01-01 10:10", tz="UTC"),
            pd.Timestamp("2000-01-01 11:00", tz="UTC"),
            pd.Timestamp("2000-01-01 11:10", tz="UTC"),
        ]
        np.testing.assert_array_equal(make_range_mask(t, tr), [True, True, True, True, False])

    def test_odd_length_padded_nat_end(self) -> None:
        """Odd-length time_ranges → NaT appended = open upper bound."""
        t = self._t(0, 300)
        tr = [pd.Timestamp("2000-01-01 10:00", tz="UTC")]  # single start → open end
        assert make_range_mask(t, tr).all()

    def test_pandas2_us_unit(self) -> None:
        """pandas ≥2.0 infers datetime64[us] from Python datetime; ns conversion required."""
        t = self._t(3600)  # 11:00 UTC
        tr = [datetime(2000, 1, 1, 10, 0), datetime(2000, 1, 1, 12, 0)]
        assert make_range_mask(t, tr).all(), "us→ns conversion missing: precision mismatch vs ns timestamps"

    def test_inclusive_end_includes_sub_second(self) -> None:
        """Second-precision end bound includes sub-second data within that second.

        User specifies ``end='10:00:05'`` meaning "through 10:00:05".
        Data at 10:00:05.071, 10:00:05.270, … must NOT be dropped.
        """
        NS = 10**9
        base = pd.Timestamp("2000-01-01 10:00:00", tz="UTC").value
        # 5 data points with sub-second parts just after 10:00:05
        t = np.array(
            [
                base + 5 * NS + 71_365_888,
                base + 5 * NS + 270_155_520,
                base + 5 * NS + 468_945_152,
                base + 5 * NS + 667_734_784,
                base + 5 * NS + 866_524_672,
            ],
            dtype=np.int64,
        )
        # Second-precision end = 10:00:05 (inclusive → internally exclusive +1 s)
        tr = ["2000-01-01T10:00:00", "2000-01-01T10:00:05"]
        m = make_range_mask(t, tr)
        assert m.all(), (
            f"Sub-second rows at second boundary dropped by inclusive end: "
            f"mask={m}, diffs={t - (base + 5 * NS)} ns"
        )

    def test_exclusive_sub_second_end_excludes_next_ns(self) -> None:
        """Sub-second end bound gets +1 ns: data exactly at next ns is excluded."""
        NS = 10**9
        base = pd.Timestamp("2000-01-01 10:00:00", tz="UTC").value
        end_val = base + 500_000_000  # 10:00:00.500
        t = np.array([end_val, end_val + 1], dtype=np.int64)
        tr = [
            pd.Timestamp("2000-01-01 10:00:00", tz="UTC"),
            pd.Timestamp("2000-01-01 10:00:00.500", tz="UTC"),
        ]
        m = make_range_mask(t, tr)
        np.testing.assert_array_equal(m, [True, False], err_msg="end_val and end_val+1")


# ===========================================================================
class TestTimeRangesBoundary:
    """parse/format is the one boundary between mixed time-like text and datetime64[s]."""

    def test_parse_canonicalizes_mixed_input(self) -> None:
        r = parse_time_ranges(["2000-01-01T00:00:00", pd.Timestamp("2000-01-01T01:00:00"), None])
        assert r.dtype == np.dtype("datetime64[ns]"), f"canonical unit expected: {r.dtype}"
        assert np.isnat(r[-1]), "None must map to NaT (open bound)"

    def test_format_returns_plain_str(self) -> None:
        r = parse_time_ranges([np.str_("2000-01-01T00:00:00"), np.str_("2000-01-01T01:00:00")])
        out = format_time_ranges(r)
        assert out == ["2000-01-01T00:00:00", "2000-01-01T01:00:00"], f"ISO seconds expected: {out=!r}"
        assert all(type(v) is str for v in out), f"no np.str_ past the boundary: {list(map(type, out))}"

    def test_mixed_fractional_bounds_parse_and_format(self) -> None:
        """Whole+fractional ISO mix parses per element (format inference would fail)."""
        r = parse_time_ranges(["2000-01-01T00:00:00.6", "2000-01-01T01:00:00", None])
        assert str(r[0]) == "2000-01-01T00:00:00.600000000", f"fraction must survive parse: {r=}"
        assert format_time_ranges(r) == ["2000-01-01T00:00:00.6", "2000-01-01T01:00:00", None], (
            "fraction preserved trimmed, whole seconds plain"
        )

    def test_empty_round_trip(self) -> None:
        assert format_time_ranges(parse_time_ranges(None)) == [], "open window stays empty"


# ===========================================================================
class TestEstimateFreq:
    # ===========================================================================

    @pytest.mark.parametrize(
        "t, exp, tol",
        [
            (_seq(5.0, 2000), 5.0, 0.01),  # exact 5 Hz continuous
            (_burst(5.0), 5.0, 0.01),  # burst non-aligned
            (_burst(5.0, aligned=True), 5.0, 0.01),  # burst second-aligned
            (_fractional(5.3, 1000), 5.3, 0.05),  # genuine 5.3 Hz
            (_fractional(5.5, 1000), 5.5, 0.02),  # genuine 5.5 Hz
            (_fractional(5.8, 1000), 5.8, 0.05),  # genuine 5.8 Hz
            # 0.36 % extra seconds → mean of {5,6} gives 5.003, not rounded to 5.0
            (_fractional(5.003, 30000), 5.003, 0.005),
        ],
        ids=["5Hz-cont", "5Hz-burst", "5Hz-burst-align", "5.3Hz", "5.5Hz", "5.8Hz", "5.003Hz"],
    )
    def test_regime_b(self, t: np.ndarray, exp: float, tol: float) -> None:
        assert abs(_estimate_freq_np(t) - exp) <= tol, f"got {_estimate_freq_np(t):.4f}"

    @pytest.mark.parametrize(
        "freq, tol",
        [
            (10.0, 0.01),  # exact sub-second
            (4.975, 0.01),  # was rounded to 5.0 with old round(x*2)/2.0
        ],
        ids=["10Hz", "4.975Hz"],
    )
    def test_regime_a(self, freq: float, tol: float) -> None:
        dt = int(round(1e9 / freq))
        t = np.arange(0, 5000 * dt, dt, np.int64)
        assert abs(_estimate_freq_np(t) - freq) <= tol

    def test_regime_a_burst_sub_second(self) -> None:
        dt5 = int(1e9 / 5)
        t = np.concatenate(
            [
                np.arange(t0, t0 + 10 * dt5, dt5, np.int64)
                for t0 in range(0, 30 * (10 * dt5 + 5 * NS), 10 * dt5 + 5 * NS)
            ]
        )
        assert abs(_estimate_freq_np(t) - 5.0) < 0.02

    def test_resolve_freq_keeps_fractional_by_default(self) -> None:
        """Default precision (2) keeps a fractional grid: 5.0005 -> 5.01, not an integer snap."""
        t = np.array([m * NS for m in range(2000) for _ in range(6 if m == 1000 else 5)], np.int64)
        cfg: dict = {}
        f = _resolve_freq(t, cfg)
        assert abs(f - 5.01) < 5e-3
        assert abs(cfg["fs_last"] - 5.0005) < 5e-3  # raw estimate stored, not the rounded grid

    def test_resolve_freq_ceils_to_allowed_precision(self) -> None:
        """Allowed precision limits grid variants; ceiling to a higher rate reduces drops."""
        t = np.array([m * NS for m in range(2000) for _ in range(6 if m == 1000 else 5)], np.int64)
        assert _resolve_freq(t, {"fs_rounding": 0.001}) == pytest.approx(5.001)  # Hz step
        assert _resolve_freq(t, {"fs_rounding": 3}) == pytest.approx(5.001)  # decimal places

    def test_resolve_freq_zero_precision_is_exact(self) -> None:
        t = _fractional(5.0005, 2000)
        assert _resolve_freq(t, {"fs_rounding": 0}) == _estimate_freq_np(t)

    @pytest.mark.parametrize("rounding", [2, 3, 4])
    def test_ceil_to_precision_exact_multiples_not_bumped(self, rounding: int) -> None:
        """Float error must not push exact k/10^r multiples up one whole step."""
        step = 10.0**-rounding
        bad = [k for k in range(1, 2286) if abs(_ceil_to_precision(k * step, rounding) - k * step) > 1e-12]
        assert not bad, f"{len(bad)} exact multiples bumped, e.g. {bad[:5]}"

    def test_ceil_to_precision_sigma_guard(self) -> None:
        """Noisy 5.00012±1e-4 must ceil to 5.0 at 1 Hz, not jump to 6.0."""
        assert _ceil_to_precision(5.00012, 1, 1e-4) == 5.0
        assert _ceil_to_precision(5.00012, 1) == 6.0  # without the guard

    def test_fs_rounding_2_policy(self) -> None:
        """The requested policy: 4.997->5.00 (standard), 5.029 stays 5.03 (not 5.00)."""
        assert _ceil_to_precision(4.99704, 2) == pytest.approx(5.00)
        assert _ceil_to_precision(5.02945, 2) == pytest.approx(5.03)

    def test_robust_freq_uses_median_and_same_rounding(self) -> None:
        f, med, sigma = robust_freq([4.9970, 4.9971, 4.9972], 2)
        assert f == pytest.approx(5.00)
        assert 4.9970 <= med <= 4.9972
        assert sigma >= 0
        f2, _, _ = robust_freq([5.028, 5.029, 5.030], 2)
        assert f2 == pytest.approx(5.03)  # not forced to 5.00
        # One outlying 5.029 chunk must not inflate the robust scale and drag 4.997 below 5.0
        f3, _, _ = robust_freq([4.997, 5.029, 4.997], 2)
        assert f3 == pytest.approx(5.00)
        assert robust_freq([], 2)[0] is None

    def test_freq_collectors_keep_raw_estimates_when_locked(self) -> None:
        """Locked grid frequency must not suppress per-chunk raw estimates for the global mean."""
        drain_freq_values()
        drain_used_freq_values()
        cfg = {"_grid_state": {"align_chunks": True}}
        f1 = _resolve_freq(_fractional(5.0, 1000), cfg)
        f2 = _resolve_freq(_fractional(5.2, 1000), cfg)
        assert f2 == f1  # grid locked
        raw = drain_freq_values()
        used = drain_used_freq_values()
        assert len(raw) == 2 and abs(raw[1] - 5.2) < 0.1
        assert used == pytest.approx([f1, f1])

    def test_input_fs_overrides_estimate_and_warns(self, caplog) -> None:
        drain_freq_values()
        drain_used_freq_values()
        f = _resolve_freq(_fractional(5.2, 1000), {"fs": 4.997})
        assert f == pytest.approx(4.997)
        assert any("input.fs" in r.message for r in caplog.records)

    @pytest.mark.parametrize("n", [3, 5, 6, 7, 10, 16])
    def test_exact_int_grid_tolerates_ns_rounding(self, n: int) -> None:
        """N=3/6/7: round(1e9/N)·N differs from 1 s by 1–2 ns, still an exact integer grid."""
        assert _exact_int_grid(float(n), int(round(NS / n))) == n

    def test_exact_int_grid_rejects_fractional(self) -> None:
        assert _exact_int_grid(5.001, int(round(NS / 5.001))) is None

    def test_resolve_freq_uses_sigma_for_integer_step(self, monkeypatch) -> None:
        monkeypatch.setattr("csv_io.time_corr._estimate_freq_np_with_sigma", lambda t: (5.00012, 1e-4))
        assert _resolve_freq(np.zeros(2, np.int64), {"fs_rounding": 1}) == 5.0

    def test_resolve_freq_locks_first_estimate_per_probe(self) -> None:
        cfg = {"_grid_state": {"align_chunks": True}}
        f1 = _resolve_freq(_fractional(5.0, 1000), cfg)
        f2 = _resolve_freq(_fractional(5.2, 1000), cfg)
        assert f1 == pytest.approx(5.0)
        assert f2 == f1  # locked; a later chunk's different estimate is ignored

    def test_empty_returns_zero(self) -> None:
        assert _estimate_freq_np(np.array([], np.int64)) == 0.0

    def test_single_point_returns_zero(self) -> None:
        assert _estimate_freq_np(np.array([0], np.int64)) == 0.0


# ===========================================================================
class TestTrimOverlong:
    # ===========================================================================

    def test_clean_5hz_untouched(self) -> None:
        assert _trim_overlong_runs(_seq(5.0, 200), 5.0).all()

    def test_single_surplus_sample_kept(self) -> None:
        """A 6-sample second is placeable: the extra sample lands on the next second's first node."""
        t = np.array([m * NS for m in range(2000) for _ in range(6 if m == 1000 else 5)], np.int64)
        assert _trim_overlong_runs(t, 5.0).all()

    def test_trims_only_unplaceable_surplus(self) -> None:
        """3 consecutive 6-sample seconds: only the 2 samples pushed past label+1s are dropped."""
        extra = {1000, 1001, 1002}
        t = np.array([m * NS for m in range(2000) for _ in range(6 if m in extra else 5)], np.int64)
        b = _trim_overlong_runs(t, 5.0)
        assert (~b).sum().item() == 2

    def test_short_second_absorbs_surplus(self) -> None:
        """A 4-sample second re-anchors the parking scan, so a later surplus sample stays placeable."""
        extras = {1000, 1001, 2000}

        def make(short: set[int]) -> np.ndarray:
            return np.array(
                [m * NS for m in range(3000) for _ in range(4 if m in short else 6 if m in extras else 5)],
                np.int64,
            )

        assert (~_trim_overlong_runs(make(set()), 5.0)).sum().item() == 2
        assert (~_trim_overlong_runs(make({1500}), 5.0)).sum().item() == 1

    def test_genuine_fractional_untouched(self) -> None:
        """5.3 Hz: fractional grid handles 5/6-sample seconds; no trim."""
        assert _trim_overlong_runs(_fractional(5.3, 500), 5.3).all()

    def test_near_integer_fractional_untouched(self) -> None:
        """5.0005 Hz is a fractional grid (not 5 Hz N+1 runs); surplus is absorbed, not dropped."""
        t = np.array([m * NS for m in range(2000) for _ in range(6 if m == 1000 else 5)], np.int64)
        assert _trim_overlong_runs(t, 5.0005).all()

    @pytest.mark.parametrize("n", [3, 6, 7])
    def test_integer_grid_tolerates_ns_rounding(self, n: int) -> None:
        """N=3/6/7 grids are exact within N ns; trim must still drop the 2 unplaceable samples."""
        extra = {1000, 1001, 1002}
        t = np.array([m * NS for m in range(2000) for _ in range(n + 1 if m in extra else n)], np.int64)
        assert (~_trim_overlong_runs(t, float(n))).sum().item() == 2

    def test_trim_bounds_parking_scan_offset(self) -> None:
        """Trim keeps every sample within 1 s of its label; untrimmed drift exceeds that bound."""
        rng = np.random.default_rng(42)
        n = 5_000
        extra = set(rng.choice(n, 30, replace=False))
        t = np.array([m * NS for m in range(n) for _ in range(6 if m in extra else 5)], np.int64)
        dt = np.int64(NS // 5)

        def max_off(tt: np.ndarray) -> float:
            snapped = _snap_segment_np(tt, np.int64(tt[0]), dt)
            return (np.abs((snapped - tt).astype(float)) / NS).max()

        t2 = t[_trim_overlong_runs(t, 5.0)]
        assert max_off(t2) <= 1.0 + 1e-9
        assert max_off(t) > 1.0  # without trim, accumulated shift drifts past the window


# ===========================================================================
class TestBilateral:
    # ===========================================================================

    def test_forward_spike_detected(self) -> None:
        t = _seq()
        t = t.copy()
        t[50] += 3 * NS
        b = _bilateral_check(t, NS // 5, int(0.6 * NS))
        assert not b[50] and b[:50].all() and b[51:].all()

    def test_backward_spike_detected(self) -> None:
        t = _seq()
        t = t.copy()
        t[50] -= 3 * NS
        assert not _bilateral_check(t, NS // 5, int(0.6 * NS))[50]

    def test_misses_backward_section_interior(self) -> None:
        """Sustained backward: internal diffs ≈ +dt → bilateral silent inside the section."""
        t = _seq(n=150)
        t = t.copy()
        t[30:80] -= 20 * NS
        b = _bilateral_check(t, NS // 5, int(0.6 * NS))
        assert b[35:75].any(), "bilateral must miss interior of backward section"

    def test_clean_all_true(self) -> None:
        assert _bilateral_check(_seq(n=300), NS // 5, int(0.6 * NS)).all()


# ===========================================================================
class TestHwm:
    # ===========================================================================

    def test_detects_backward_section(self) -> None:
        t = _seq(n=200)
        t = t.copy()
        t[80:120] -= 30 * NS
        b = _hwm_check(t, np.ones(t.size, bool), int(0.6 * NS))
        assert not b[80:120].any() and b[:80].all() and b[120:].all()

    def test_forward_spike_not_contaminating_hwm(self) -> None:
        """Spike already in b_ok=False must not elevate HWM and flag downstream data."""
        t = _seq(n=200)
        t = t.copy()
        t[50] += 50 * NS
        b_bil = np.ones(t.size, bool)
        b_bil[50] = False
        b_hwm = _hwm_check(t, b_bil, int(0.6 * NS))
        assert b_hwm[51:].all(), "data after forward spike falsely flagged by HWM"

    def test_clean_all_true(self) -> None:
        t = _seq(n=200)
        assert _hwm_check(t, np.ones(t.size, bool), int(0.6 * NS)).all()


# ===========================================================================
class TestSnapSegment:
    # ===========================================================================

    def test_5hz_rms_matches_theory(self) -> None:
        t = _seq(5.0, 1000)
        s = _snap_segment_np(t, np.int64(t[0]), np.int64(NS // 5))
        rms = (np.sqrt(np.mean((t - s).astype(float) ** 2)) / NS).item()
        assert abs(rms - rms_quantization_theory(5.0)) < 0.001

    def test_fractional_5_3hz_rms_matches_theory(self) -> None:
        """5.3 Hz floored: snap RMS ≈ RMS_q(5.3); no parking-scan drift."""
        t = _fractional(5.3, 500)
        dt = np.int64(round(1e9 / 5.3))
        s = _snap_segment_np(t, np.int64(t[0]), dt)
        rms = (np.sqrt(np.mean((t - s).astype(float) ** 2)) / NS).item()
        assert rms < rms_quantization_theory(5.3) * 1.5, f"RMS {rms:.4f}s >> theory (drift?)"
        assert (np.diff(s) > 0).all(), "snap must be strictly monotone"

    def test_strictly_monotone(self) -> None:
        assert (np.diff(_snap_segment_np(_seq(5.0, 500), np.int64(0), np.int64(NS // 5))) > 0).all()

    def test_common_origin_aligns_fractional_chunks(self) -> None:
        """Two chunks starting at different whole seconds share one fractional node lattice."""
        freq = 5.3
        dt = np.int64(round(NS / freq))
        for offset_s in (0, 100):
            t = _fractional(freq, 50) + offset_s * NS
            out, b_mono, _ = _snap_to_grid(
                t,
                np.ones(t.size, bool),
                freq,
                np.array([0, t.size]),
                origin_ns=GRID_ORIGIN_NS,
            )
            assert (out % dt == 0).all(), "nodes must lie on the common epoch lattice"
            assert b_mono.all()


# ===========================================================================
class TestCorrectTime:
    # ===========================================================================

    # ── delete_inversions ────────────────────────────────────────────────────

    def test_delete_inv_timestamps_unchanged(self) -> None:
        t = _seq(n=200)
        t_bad = t.copy()
        t_bad[80:120] -= 10 * NS
        t_out, *_ = _correct_time(t_bad, dict(_CFG), "delete_inversions")
        np.testing.assert_array_equal(t_out, t_bad)

    def test_delete_inv_backward_masked(self) -> None:
        t = _seq(n=200)
        t_bad = t.copy()
        t_bad[80:120] -= 10 * NS
        _, b_ok, stats, act = _correct_time(t_bad, dict(_CFG), "delete_inversions")
        assert (~b_ok[80:120]).any()  # backward section masked
        assert stats["rms_max"] == 0.0  # no snap → zero RMS
        assert (act & DiagBit.BACKWARD).any()
        assert (act & DiagBit.NOT_MONO).any()

    def test_delete_inv_vs_snap_timestamp_difference(self) -> None:
        t = _seq()
        t_di, b_di, *_ = _correct_time(t, dict(_CFG), "delete_inversions")
        t_sn, b_sn, *_ = _correct_time(t, dict(_CFG), True)
        np.testing.assert_array_equal(t_di[b_di], t[b_di])  # d_inv: unchanged ✓
        assert not np.array_equal(t_sn[b_sn], t[b_sn])  # snap: modified  ✓

    # ── time_ranges HWM isolation (regression) ───────────────────────────────

    def test_oor_cannot_elevate_hwm(self) -> None:
        """
        Regression: OOR 12:xx data formerly elevated max_accumulate(t_clean),
        causing subsequent in-range 10:xx data to receive DiagBit.BACKWARD.
        b_in_range subsetting must fully isolate the HWM from OOR data.
        """
        base = pd.Timestamp("2000-01-01 10:00", tz="UTC").value
        t = np.array(
            [base + i * NS for i in range(5)]  # 10:00–10:04  in-range ✓
            + [base + 120 * NS + i * NS for i in range(5)]  # 12:00–12:04  OOR    ✗
            + [base + 5 * NS + i * NS for i in range(5)],  # 10:05–10:09  in-range ✓
            np.int64,
        )
        b_range = np.array([True] * 5 + [False] * 5 + [True] * 5)
        _, b_ok, _, act = _correct_time(t, dict(_CFG), True, b_range)

        assert not (act[:5] & DiagBit.BACKWARD).any(), "pre-OOR block falsely backward-flagged"
        assert not (act[10:] & DiagBit.BACKWARD).any(), "post-OOR block falsely backward-flagged"
        assert (act[5:10] & DiagBit.OUT_OF_RANGE).all(), "OOR positions not DiagBit.OUT_OF_RANGE"
        assert b_ok[10:].all(), "post-OOR in-range points must be valid"

    def test_without_b_in_range_hwm_is_corrupted(self) -> None:
        """Without b_in_range, OOR data DOES corrupt HWM — demonstrates the regression."""
        base = pd.Timestamp("2000-01-01 10:00", tz="UTC").value
        t = np.array(
            [base + i * NS for i in range(5)]
            + [base + 120 * NS + i * NS for i in range(5)]
            + [base + 5 * NS + i * NS for i in range(5)],
            np.int64,
        )
        _, _, _, act = _correct_time(t, dict(_CFG), True, None)  # no range mask
        assert (act[10:] & DiagBit.BACKWARD).any(), (
            "Without b_in_range, post-OOR block should be falsely backward-flagged"
        )

    # ── snap mode ────────────────────────────────────────────────────────────

    def test_snap_rms_matches_theory(self) -> None:
        _, _, stats, _ = _correct_time(_seq(5.0, 1000), dict(_CFG), True)
        assert abs(stats["rms_max"] - rms_quantization_theory(5.0)) < 0.01

    def test_trim_count_zero_for_placeable_surplus(self) -> None:
        # 1 extra in 2000 s: placeable on the next node → no deletion
        t = np.array([m * NS for m in range(2000) for _ in range(6 if m == 1000 else 5)], np.int64)
        _, _, stats, _ = _correct_time(t, dict(_CFG), True)
        assert stats["n_trim"] == 0

    def test_fractional_grid_prevents_trim(self) -> None:
        # 5.003 Hz: fractional grid (ceiled to 5.01) absorbs the 5/6-sample pattern; no samples dropped
        t = _fractional(5.003, 3000)
        _, _, stats, _ = _correct_time(t, dict(_CFG), True)
        assert stats["n_trim"] == 0
        assert abs(stats["freq"] - 5.01) < 5e-3

    def test_burst_values_collected_and_drained(self) -> None:
        """Burst metadata travels via the module collector, not through the saved config."""
        drain_burst_values()
        _, _, stats, _ = _correct_time(_burst(5.0), dict(_CFG), True)
        assert stats["Burst_dt"] is not None
        assert drain_burst_values() == [(stats["Burst_dt"], stats["Bursts_t"])]
        assert drain_burst_values() == []

    def test_holes_segmented_and_flagged(self) -> None:
        dt5 = int(1e9 / 5)
        t1 = _seq(5.0, 100)
        t2 = _seq(5.0, 100, t0=t1[-1] + 10 * NS)  # gap > dt_hole
        _, _, stats, act = _correct_time(np.concatenate([t1, t2]), dict(_CFG), True)
        assert stats["n_holes"] == 1
        assert ((act & DiagBit.HOLE) != 0).sum().item() == 1

    # ── process=None uses corr_time_mode ─────────────────────────────────────

    def test_none_process_with_corr_time_mode_snaps(self) -> None:
        t = _seq()
        cfg = {**_CFG, "corr_time_mode": "increase"}
        _, _, stats, _ = _correct_time(t, cfg, None)
        assert stats["rms_max"] > 0, "corr_time_mode=increase → should snap"

    # ── unknown process ───────────────────────────────────────────────────────

    def test_unknown_process_mask_only(self) -> None:
        t = _seq()
        t_out, _, stats, _ = _correct_time(t, dict(_CFG), "unknown_mode")
        np.testing.assert_array_equal(t_out, t)
        assert stats["rms_max"] == 0.0

    # ── action bitmask coverage ───────────────────────────────────────────────

    def test_action_spike(self) -> None:
        t = _seq()
        t[50] += 5 * NS
        _, _, _, act = _correct_time(t, dict(_CFG), True)
        assert act[50] & DiagBit.SPIKE

    def test_action_oor(self) -> None:
        t = _seq(n=10)
        b = np.array([True, True, False, False, True, True, True, True, True, True])
        _, _, _, act = _correct_time(t, dict(_CFG), True, b)
        assert (act[2:4] & DiagBit.OUT_OF_RANGE).all()
        assert not (act[[0, 1, 4]] & DiagBit.OUT_OF_RANGE).any()


# ===========================================================================
class TestSaveDiagnostics:
    # ===========================================================================

    @staticmethod
    def _data_with_backward() -> tuple[np.ndarray, np.ndarray, dict, np.ndarray]:
        t = _seq(n=200)
        t_bad = t.copy()
        t_bad[80:120] -= 10 * NS
        t_out, _, stats, action = _correct_time(t_bad, dict(_CFG), "delete_inversions")
        return t_bad, t_out, stats, action

    def test_saves_npz(self, tmp_path: Path) -> None:
        t, t_out, stats, action = self._data_with_backward()
        p = save_time_corr_diagnostics(t, t_out, action, stats, {}, str(tmp_path))
        assert p is not None and p.suffix == ".npz" and p.exists()

    def test_required_keys_present(self, tmp_path: Path) -> None:
        t, t_out, stats, action = self._data_with_backward()
        p = save_time_corr_diagnostics(t, t_out, action, stats, {}, str(tmp_path))
        assert {"index", "action", "dt_s", "freq", "rms_theory"} <= set(np.load(p).keys())

    def test_dropped_pts_have_nan_dt_s(self, tmp_path: Path) -> None:
        t, t_out, stats, action = self._data_with_backward()
        p = save_time_corr_diagnostics(t, t_out, action, stats, {}, str(tmp_path))
        d = np.load(p)
        dropped = (d["action"] & _ROW_MASKS[1]) != 0  # any row-1 fate bit ⟹ dropped+interpolated
        assert np.isnan(d["dt_s"][dropped]).all()

    def test_dt_obs_s_not_stored(self, tmp_path: Path) -> None:
        """dt_obs_s = np.diff(t_in)/1e9 is a one-liner → must NOT be in NPZ."""
        t, t_out, stats, action = self._data_with_backward()
        p = save_time_corr_diagnostics(t, t_out, action, stats, {}, str(tmp_path))
        assert "dt_obs_s" not in np.load(p)

    def test_no_events_returns_none(self, tmp_path: Path) -> None:
        # snap of clean data → no trim/spike/backward/alarm/not_mono → action all-zero → None
        t = _seq()
        t_out, _, stats, action = _correct_time(t, dict(_CFG), True)
        assert save_time_corr_diagnostics(t, t_out, action, stats, {}, str(tmp_path)) is None

    def test_index_sorted_and_subset(self, tmp_path: Path) -> None:
        t, t_out, stats, action = self._data_with_backward()
        p = save_time_corr_diagnostics(t, t_out, action, stats, {}, str(tmp_path))
        d = np.load(p)
        assert (np.diff(d["index"]) > 0).all(), "index must be sorted"
        assert d["index"].size < t.size, "only significant positions stored"

    def test_n_stored_equals_full_series_length(self, tmp_path: Path) -> None:
        """n is genuinely non-derivable from sparse index — must be stored exactly."""
        t, t_out, stats, action = self._data_with_backward()
        p = save_time_corr_diagnostics(t, t_out, action, stats, {}, str(tmp_path))
        assert np.load(p)["n"].item() == t.size

    @pytest.mark.parametrize("diag_first", [0, 10], ids=["no_overlap", "with_overlap"])
    def test_append_merge_across_chunks(self, tmp_path: Path, diag_first: int) -> None:
        """Calling save_time_corr_diagnostics twice on the same path accumulates."""
        t1, t_out1, stats1, act1 = self._data_with_backward()
        p = save_time_corr_diagnostics(t1, t_out1, act1, stats1, {}, str(tmp_path))
        assert p is not None
        d1 = np.load(p)
        n1, k1 = int(d1["n"].item()), len(d1["index"])

        # Chunk 2: different data, optionally with overlap trimmed
        t2, t_out2, stats2, act2 = self._data_with_backward()
        skip = slice(diag_first, None) if diag_first else slice(None)
        save_time_corr_diagnostics(t2[skip], t_out2[skip], act2[skip], stats2, {}, str(tmp_path))

        d2 = np.load(p)
        n2_actual = t2[skip].size
        assert d2["n"].item() == n1 + n2_actual, f"n should be sum of both chunks: {n1} + {n2_actual}"
        # index of chunk 2 is offset by n1
        k2_chunk2 = len(d2["index"]) - k1
        assert k2_chunk2 > 0, "second chunk should add events"
        np.testing.assert_array_equal(d2["index"][k1:], np.load(p)["index"][k1:])  # self-consistent
        assert (d2["index"][k1:] >= n1).all(), f"chunk 2 indices must be offset by n1={n1}"
        # total action + dt_s length matches total index length
        assert len(d2["action"]) == len(d2["index"]) == len(d2["dt_s"])


# ===========================================================================
class TestRobustSpan:
    """robust_span: outlier-free (min, max) used for edge validation / time_ranges generation."""

    def test_clean_sequence_keeps_bounds(self) -> None:
        t = _seq(n=1000)
        assert robust_span(t) == (t.min().item(), t.max().item())

    def test_backward_section_excluded(self) -> None:
        """A big block whose clock moved back must not set the lower bound."""
        t = _seq(n=2000).copy()
        t[1200:] -= 365 * 24 * 3600 * NS  # a year back for the last 40%
        lo, hi = robust_span(t)
        assert lo == t[0].item(), "lower bound must stay on the dominant timeline"
        assert hi == t[:1200].max().item()

    def test_short_backward_tail_excluded(self) -> None:
        """The real-file shape: a handful of rows at the end with an older clock."""
        t = _seq(n=2000).copy()
        t[-5:] -= 2 * 365 * 24 * 3600 * NS
        lo, hi = robust_span(t)
        assert lo == t[0].item() and hi == t[:-5].max().item()

    def test_forward_garbage_excluded(self) -> None:
        """Forward junk survives the HWM (it raises it) ⇒ the tail clamp must remove it (small fraction)."""
        t = _seq(n=2000).copy()
        t[1000] += 100 * 365 * 24 * 3600 * NS
        lo, hi = robust_span(t)
        # the outer 0.1% is clamped, so compare with a few-sample tolerance
        assert abs(lo - t[0].item()) <= 10 * NS and abs(hi - t[-1].item()) <= 10 * NS

    def test_bursts_covered(self) -> None:
        """Hole-separated bursts are real data: the span covers the whole record."""
        t = np.concatenate([_seq(n=100) + k * 600 * NS for k in range(5)])
        lo, hi = robust_span(t)
        assert lo == t.min().item() and hi == t.max().item()

    def test_tiny_input_trusted(self) -> None:
        t = np.array([5 * NS, 1 * NS], dtype=np.int64)
        assert robust_span(t) == (1 * NS, 5 * NS)


# ===========================================================================
class TestSplitSections:
    """split_sections: a big back-shifted section starts a new part; small shifts stay outliers."""

    def test_big_backward_section_starts_a_part(self) -> None:
        t = np.r_[_seq(n=2000), _seq(n=2000) - 365 * 24 * 3600 * NS]
        assert split_sections(t) == [2000]

    def test_small_backward_tail_is_outlier(self) -> None:
        t = _seq(n=2000).copy()
        t[-5:] -= 2 * 365 * 24 * 3600 * NS
        assert split_sections(t) == []

    def test_small_shift_not_split(self) -> None:
        t = _seq(n=2000).copy()
        t[1000:] -= 60 * NS  # one minute back: clock drift, not a new regime
        assert split_sections(t) == []

    def test_forward_garbage_not_split(self) -> None:
        t = _seq(n=2000).copy()
        t[1000:1010] += 100 * 365 * 24 * 3600 * NS
        assert split_sections(t) == []

    def test_no_jumps(self) -> None:
        assert split_sections(_seq(n=500)) == []


# ===========================================================================
class TestEdgeDrops:
    """edge_drops: short out-of-span edge runs are dropped; long ones are parts."""

    def test_short_tail_is_dropped(self) -> None:
        t = _seq(n=2000).copy()
        t[-5:] -= 2 * 365 * 24 * 3600 * NS
        assert edge_drops(t) == [(1995, 2000)]

    def test_short_head_is_dropped(self) -> None:
        t = _seq(n=2000).copy()
        t[:7] += 100 * 365 * 24 * 3600 * NS
        assert edge_drops(t) == [(0, 7)]

    def test_both_short_edges_are_dropped(self) -> None:
        t = _seq(n=2000).copy()
        t[:3] += 100 * 365 * 24 * 3600 * NS
        t[-4:] -= 100 * 365 * 24 * 3600 * NS
        assert edge_drops(t) == [(0, 3), (1996, 2000)]

    def test_long_edge_is_left_to_split_sections(self) -> None:
        t = _seq(n=4000).copy()
        t[-2000:] -= 365 * 24 * 3600 * NS
        assert edge_drops(t) == [], "a real regime change must stay a part, not be dropped"

    def test_threshold_is_exclusive(self) -> None:
        t = _seq(n=3000).copy()
        t[-1000:] -= 2 * 365 * 24 * 3600 * NS
        assert edge_drops(t, min_rows=1000) == [], "exactly min_rows is kept"
        assert edge_drops(t, min_rows=1001) == [(2000, 3000)]

    def test_interior_outlier_is_not_an_edge(self) -> None:
        t = _seq(n=2000).copy()
        t[1000:1010] += 100 * 365 * 24 * 3600 * NS
        assert edge_drops(t) == []

    def test_monotone_file_has_no_drops(self) -> None:
        assert edge_drops(_seq(n=500)) == []


# ===========================================================================
class TestDisplayMatrix:
    # ===========================================================================

    def test_show_diag_shape(self) -> None:
        idx = np.array([2, 5, 9])
        act = np.array([DiagBit.TRIM, DiagBit.HOLE, DiagBit.ALARM], np.uint8)
        assert build_show_diag(10, idx, act).shape == (2, 10)

    def test_show_diag_zero_outside_events(self) -> None:
        idx = np.array([3])
        act = np.array([DiagBit.SPIKE], np.uint8)
        m = build_show_diag(10, idx, act)
        assert not m[:, [i for i in range(10) if i != 3]].any()

    def test_show_diag_row_split(self) -> None:
        """Row 0 gets property bits only; row 1 gets fate bits only (masked, not shifted)."""
        idx = np.array([0])
        act = np.array([DiagBit.HOLE | DiagBit.TRIM], np.uint8)  # one property + one fate bit
        m = build_show_diag(1, idx, act)
        assert m[0, 0] == DiagBit.HOLE  # row 0 = act & _ROW_MASKS[0]
        assert m[1, 0] == DiagBit.TRIM  # row 1 = act & _ROW_MASKS[1] (unshifted)

    def test_diag_cmap_has_128_colors(self) -> None:
        pytest.importorskip("matplotlib")
        assert build_diag_cmap().N == 128

    def test_diag_cmap_zero_is_transparent(self) -> None:
        pytest.importorskip("matplotlib")
        assert tuple(build_diag_cmap().colors[0]) == (0.0, 0.0, 0.0, 0.0)

    def test_diag_cmap_every_bit_distinct_from_zero(self) -> None:
        """Every DiagBit member must map to a non-transparent, distinguishable colour."""
        pytest.importorskip("matplotlib")
        colors = build_diag_cmap().colors
        for bit in DiagBit:
            assert tuple(colors[bit.value]) != (0.0, 0.0, 0.0, 0.0), f"{bit.name} is transparent"

    def test_diag_cmap_row1_never_blends(self) -> None:
        """Row-1 (fate) colours must be pure per-bit hues, unaffected by row-0 bits present."""
        pytest.importorskip("matplotlib")
        colors = build_diag_cmap().colors
        pure_trim = colors[DiagBit.TRIM.value]
        trim_plus_hole = colors[(DiagBit.TRIM | DiagBit.HOLE).value]  # row-1 dominates by design
        np.testing.assert_array_equal(pure_trim, trim_plus_hole)


# ===========================================================================
class TestPlotDiagnostics:
    # ===========================================================================

    def test_all_out_of_range_skips_empty_plot(self, tmp_path: Path) -> None:
        """A misconfigured window (every event OUT_OF_RANGE, zero correction) draws no plot."""
        pytest.importorskip("matplotlib")
        t = _seq(n=20)
        act = np.full(t.size, DiagBit.OUT_OF_RANGE, np.uint8)
        p = save_time_corr_diagnostics(t, t, act, {"freq": 0.0, "rms_theory": 0.0}, {}, str(tmp_path))
        assert plot_time_corr_diagnostics(p) is None, "all-OUT_OF_RANGE diagnostics must be skipped"

    def test_fate_only_still_draws(self, tmp_path: Path) -> None:
        """Backward-only events have no correction magnitude but Panels 2–3 remain useful."""
        pytest.importorskip("matplotlib")
        t = _seq(n=20)
        act = np.zeros(t.size, np.uint8)
        act[5:10] = DiagBit.BACKWARD  # row-1 fate → dt_s stored as NaN
        p = save_time_corr_diagnostics(t, t, act, {"freq": 5.0, "rms_theory": 0.01}, {}, str(tmp_path))
        out = plot_time_corr_diagnostics(p)
        assert out is not None and out.exists(), (
            "fate-only diagnostics must still render Panels 2–3 instead of being skipped"
        )


class TestTimeCorrMaskOnly:
    """``process=False`` keeps raw timestamps but the kept index must stay unique."""

    def test_duplicate_hidden_by_backward_row(self) -> None:
        # A forward spike equal to a later good row: the adjacent check keeps both
        # (the backward rows between them are dropped).  The duplicate pass keeps the
        # occurrence fitting its neighbours (the spike is isolated by huge gaps).
        spike = np.datetime64("2022-11-03T08:52:06", "ns")
        t = np.array(
            [
                np.datetime64("2022-11-03T08:12:05", "ns"),
                np.datetime64("2022-11-03T08:12:10", "ns"),
                spike,
                np.datetime64("2022-11-03T08:52:05", "ns"),
                spike,
                np.datetime64("2022-11-03T08:52:07", "ns"),
                np.datetime64("2022-11-03T08:52:08", "ns"),
            ]
        )
        t_out, b_ok = time_corr(t, {}, process=False)
        np.testing.assert_array_equal(t_out, t)  # mask-only never changes timestamps
        assert b_ok.tolist() == [True, True, False, False, True, True, True]
