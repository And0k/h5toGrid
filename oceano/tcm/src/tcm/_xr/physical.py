"""
Physical-parameter calculations (:class:`xarray.Dataset` backend).

Pure ``xarray.Dataset`` / ``dask.array`` implementations.
"""

import time as _time
from collections.abc import Mapping, Sequence
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from numpy.polynomial.polynomial import polyval, polyval2d
from tqdm.auto import tqdm

try:
    from tcm_gui.progress_bridge import get_tqdm_class
except ImportError:
    get_tqdm_class = lambda: None

from utils import log_init

import tcm.calibration.orientation
from tcm import config as _config
from tcm import stage_ctx as _stage_ctx
from tcm._xr import calc as calc_xr
from tcm._xr.filters import filter_nan_out
from tcm.incl_calc import calc

lf = log_init.LoggingStyleAdapter(__name__)


# --------------------------------------------------------------------------- #
# Velocity
# --------------------------------------------------------------------------- #


def calc_velocity(
    ds: xr.Dataset,
    *,
    Ag: np.ndarray,
    Cg: np.ndarray,
    Ah: np.ndarray,
    Ch: np.ndarray,
    kVabs: Sequence | None = None,
    azimuth_shift_deg: float = 0,
    calc_version: str = "trigonometric(incl)",
    kVabs_switch_to_linear: float | None = None,
    filt_max: Mapping[str, float] | None = None,
    **kwargs,
) -> xr.Dataset:
    """
    Calculates velocity from raw accelerometer/magnetometer data.

    Parameters
    ----------
    ds
        Dataset containing ``Ax, Ay, Az, Mx, My, Mz`` data variables.
    Ag, Cg, Ah, Ch
        Calibration matrices.
    kVabs
        Velocity-conversion coefficients.
    azimuth_shift_deg
        Azimuth offset in degrees.
    calc_version
        Method passed to ``v_abs_from_incl``.
    kVabs_switch_to_linear
        Θ_last override (°) passed to ``v_abs_from_incl``; ``None`` keeps
        the legacy ``kVabs[-1]`` fallback inside the kernel.
    filt_max
        Process-stage NaN-out thresholds from ``processing.nan_out.max``.
        ``g_minus_1`` → NaN inclination where |‖Gxyz‖ − 1| > threshold.
        ``h_minus_1`` → NaN Vdir where |‖Hxyz‖ − 1| > threshold.
        Detailed despike/recover port deferred (see ``dtdr-todo.md`` D).

    Returns
    -------
    xr.Dataset
        Same dataset with ``v, u, inclination`` added;
        raw ``Ax..Mz`` columns removed.
        ``Vabs``/``Vdir`` are computed internally (needed for ``v``/``u``)
        but NOT assigned — use :func:`add_vabs_vdir` for TSV export.
    """
    coefs_local = {
        "Ag": Ag,
        "Cg": Cg,
        "Ah": Ah,
        "Ch": Ch,
        "kVabs": kVabs,
        "azimuth_shift_deg": azimuth_shift_deg,
        "calc_version": calc_version,
        "kVabs_switch_to_linear": kVabs_switch_to_linear,
    }
    cc = calibrated_components(ds, coefs=coefs_local, filt_max=filt_max)
    incl = cc.get("incl")
    if kVabs is not None and "v" in cc:
        v, u = cc["v"], cc["u"]
        ds = ds.assign(v=v, u=u, inclination=np.degrees(incl))
        ds = ds.drop_vars(["Ax", "Ay", "Az", "Mx", "My", "Mz"])
    return ds


def add_vabs_vdir(ds: xr.Dataset) -> xr.Dataset:
    """Compute ``Vabs`` and ``Vdir`` on-the-fly from ``v``/``u`` for TSV export.

    Vabs/Vdir are never persisted in NC files; this helper reconstructs them
    from the cartesian velocity components (``v`` = north, ``u`` = east).
    Returns *ds* unchanged when ``v``/``u`` are absent (e.g. ``kVabs=None``).
    """
    if "v" not in ds or "u" not in ds:
        return ds
    Vabs = np.hypot(ds["v"], ds["u"])
    Vdir = np.degrees(np.arctan2(ds["u"], ds["v"]))
    return ds.assign(Vabs=Vabs, Vdir=Vdir % 360)


# --------------------------------------------------------------------------- #
# Pressure
# --------------------------------------------------------------------------- #


def temperature_channels(ds: xr.Dataset, *, PTemp: Sequence | None = None) -> dict[str, xr.DataArray]:
    """Physical temperature channels from the raw temperature columns.

    ``T`` from ``Temp`` and ``Tp`` from ``TempP``, each through the legacy linear
    correction triple ``PTemp`` (``y = PTemp[0] + PTemp[1]·x``; the default
    ``[0, 1]`` is the identity, so the result then coincides with the raw
    column).  Only columns present in *ds* yield a channel.  This is the single
    implementation of the temperature correction: the pressure polynomial
    consumes ``Tp`` (else ``T``) from here, and the plot displays the same values.
    """
    coef = np.asarray(PTemp if PTemp is not None else [0.0, 1.0], dtype=float)
    return {dst: polyval(ds[src], coef) for src, dst in (("Temp", "T"), ("TempP", "Tp")) if src in ds}


def calc_pressure(
    ds: xr.Dataset,
    P_t: np.ndarray | None = None,
    bad_p_at_bursts_starts_period: str = "",
    PTemp: Sequence | None = None,
    **kwargs,
) -> xr.Dataset:
    """
    Convert raw ``P`` / ``P_counts`` to physical pressure.

    Parameters
    ----------
    ds
        Dataset with ``P`` or ``P_counts`` and the temperature columns.
    P_t
        2-D polynomial coefficients for temperature compensation.  ``None``
        behaves as an all-zero matrix (zero pressure), exactly like the zeros
        shown in the GUI sheet: the channel disappears only with no pressure
        column.
    bad_p_at_bursts_starts_period
        Pandas offset alias (e.g. ``'1h'``, ``'30min'``) for pressure burst
        NaN-out — nulls the first 2 points of each burst period.  Empty string
        disables.  Ported from legacy ``incl_calc/physical.py:440-449``.
    PTemp
        Linear temperature correction triple for :func:`temperature_channels`.

    The polynomial's temperature input is the physical ``Tp`` (from ``TempP``)
    when that column exists, else ``T`` (from ``Temp``) — the same values the
    plot shows.
    """
    col = "P" if "P" in ds else "P_counts" if "P_counts" in ds else None
    if col is None:  # no pressure data: no channel
        return ds
    temps = temperature_channels(ds, PTemp=PTemp)
    t = temps.get("Tp", temps.get("T"))
    if t is None:  # no temperature column: the polynomial still runs at t = 0
        lf.debug("calc_pressure: no temperature column, using t = 0")
        t = xr.zeros_like(ds[col], dtype=float)
    matrix = np.zeros((3, 3)) if P_t is None else P_t

    arr = xr.apply_ufunc(
        polyval2d,
        ds[col].astype(float),
        t,
        matrix,
        dask="parallelized",
    )
    ds = ds.drop_vars(col)
    ds["Pressure"] = arr

    # Port: bad_p_at_bursts_starts_period — null first 2 of each burst period
    if bad_p_at_bursts_starts_period and "Pressure" in ds:
        ds = _null_first2_per_period(ds, "Pressure", bad_p_at_bursts_starts_period)
    return ds


def _null_first2_per_period(
    ds: xr.Dataset,
    var: str,
    period: str,
) -> xr.Dataset:
    """Null the first 2 points of each resampled period for *var*.

    Mirrors legacy ``calc_and_rem2first`` (``physical.py:443-447``) which
    repartitions by *period* and sets ``pressure[:2] = np.nan`` per partition.
    Uses xr.resample + a per-group mask to propagate to the original index.
    """
    pd_bin = pd.Timedelta(period) if not isinstance(period, str) or period.isdigit() else pd.Timedelta(period)
    # Group by period, identify global first-2 indices of each group, null them
    groups = ds[var].resample(time=pd_bin).groups
    mask = xr.ones_like(ds[var], dtype=bool)
    for _label, idx_slice in groups.items():
        # idx_slice is a slice into the original time axis
        start = idx_slice.start if idx_slice.start is not None else 0
        stop = min(start + 2, idx_slice.stop if idx_slice.stop is not None else len(ds[var]))
        if stop > start:
            # Null the first 2 of this group
            time_vals = ds["time"].values[start:stop]
            mask = mask.where(~ds["time"].isin(time_vals), other=False)
    n_nulled = int((~mask).sum())
    if n_nulled:
        lf.info("Burst nulling: {} point(s) nulled at the start of each {} period", n_nulled, period)
    else:
        lf.debug("Burst nulling: no points nulled for {} period", period)
    ds[var] = ds[var].where(mask)
    return ds


# --------------------------------------------------------------------------- #
# Calibrated components (shared by calc_velocity and plot_bundle)
# --------------------------------------------------------------------------- #


def calibrated_components(
    ds: xr.Dataset,
    *,
    coefs: Mapping[str, Any],
    filt_max: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Compute calibrated (gain+offset) components from *ds* raw variables.

    Returns a dict with ``Gxyz``/``Hxyz`` (axis-first DataArrays), ``incl``
    (radians), ``GsumMinus1``, and, when ``kVabs`` is present, ``Vabs``,
    ``Vdir``, ``v``, ``u``.  ``filt_max`` applies the same NaN-out thresholds
    as :func:`calc_velocity`.  Does not mutate *ds*.
    """
    result: dict[str, Any] = {}
    if not all(c in ds for c in ("Ax", "Ay", "Az")):
        return result
    Ag = None if coefs.get("Ag") is None else np.asarray(coefs["Ag"], dtype=float)
    Cg = None if coefs.get("Cg") is None else np.asarray(coefs["Cg"], dtype=float)
    Ah = None if coefs.get("Ah") is None else np.asarray(coefs["Ah"], dtype=float)
    Ch = None if coefs.get("Ch") is None else np.asarray(coefs["Ch"], dtype=float)

    Axyz = ds[["Ax", "Ay", "Az"]].to_dataarray(dim="axis")
    Mxyz = (
        ds[["Mx", "My", "Mz"]].to_dataarray(dim="axis") if all(c in ds for c in ("Mx", "My", "Mz")) else None
    )

    Gxyz = (
        xr.apply_ufunc(calc.fG, Axyz, Ag, Cg, dask="parallelized", output_dtypes=[np.float64])
        if (Ag is not None and Cg is not None)
        else Axyz
    )
    Hxyz = (
        xr.apply_ufunc(calc.fG, Mxyz, Ah, Ch, dask="parallelized", output_dtypes=[np.float64])
        if (Mxyz is not None and Ah is not None and Ch is not None)
        else Mxyz
    )
    incl = calc_xr._axis_first_reduce(tcm.calibration.orientation.tilt_from_vertical)(Gxyz)
    GsumMinus1 = np.sqrt((Gxyz**2).sum("axis")) - 1

    # g_minus_1 NaN-out
    if filt_max and "g_minus_1" in filt_max and filt_max["g_minus_1"] is not None:
        bad_g = np.abs(GsumMinus1) > filt_max["g_minus_1"]
        if int(bad_g.sum()):
            lf.warning(
                "Acceleration |‖G‖−1| > {} in {:d} points ({:.1f}%) => inclination nulled",
                filt_max["g_minus_1"],
                int(bad_g.sum()),
                100 * int(bad_g.sum()) / max(GsumMinus1.size, 1),
            )
        incl = incl.where(~bad_g)

    result.update(Gxyz=Gxyz, Hxyz=Hxyz, incl=incl, GsumMinus1=GsumMinus1)

    kVabs = coefs.get("kVabs")
    if kVabs is not None and Hxyz is not None:
        kvabs = np.asarray(kVabs, dtype=float)
        calc_version = str(coefs.get("calc_version") or "trigonometric(incl)")
        kVabs_switch = coefs.get("kVabs_switch_to_linear")
        Vabs = xr.apply_ufunc(
            calc.v_abs_from_incl,
            incl,
            kwargs={"coefs": kvabs, "calc_version": calc_version, "kVabs_switch_to_linear": kVabs_switch},
            dask="parallelized",
            output_dtypes=[np.float64],
        )
        Gx, Gy, Gz = Gxyz.isel(axis=0), Gxyz.isel(axis=1), Gxyz.isel(axis=2)
        Hx, Hy, Hz = Hxyz.isel(axis=0), Hxyz.isel(axis=1), Hxyz.isel(axis=2)
        az = np.asarray(coefs.get("azimuth_shift_deg") or 0, dtype=float).ravel()
        az_shift = float(az[0]) if az.size else 0.0
        Vdir = az_shift - np.degrees(
            np.arctan2(
                (Gx * Hy - Gy * Hx) * (GsumMinus1 + 1),
                Hz * (Gx**2 + Gy**2) - Gz * (Gx * Hx + Gy * Hy),
            )
        )
        # h_minus_1 NaN-out
        if filt_max and "h_minus_1" in filt_max and filt_max["h_minus_1"] is not None:
            HsumMinus1 = np.sqrt((Hxyz**2).sum("axis")) - 1
            bad_h = np.abs(HsumMinus1) > filt_max["h_minus_1"]
            if int(bad_h.sum()):
                lf.warning(
                    "Magnetometer |‖H‖−1| > {} in {:d} points ({:.1f}%) => Vdir nulled",
                    filt_max["h_minus_1"],
                    int(bad_h.sum()),
                    100 * int(bad_h.sum()) / max(HsumMinus1.size, 1),
                )
            Vdir = Vdir.where(~bad_h)
        v, u = calc.polar2dekart(Vabs, Vdir)
        result.update(Vabs=Vabs, Vdir=Vdir, v=v, u=u)

    return result


def plot_bundle(
    ds_raw: xr.Dataset,
    *,
    coefs: Mapping[str, Any],
    cfg_processing: Mapping[str, Any] | None = None,
    coef_zeroing_matrix: np.ndarray | None = None,
    processed: xr.Dataset | None = None,
) -> dict[str, Any]:
    """Build a plot bundle (raw + computed channels) from *ds_raw*.

    Returns ``{"time": ndarray, "raw": {name: ndarray}, "computed": {name: ndarray}}``.
    When *processed* is supplied, velocity/pressure are taken from it instead
    of being recomputed.  Never mutates *ds_raw* or *processed*.
    """
    # plot_bundle reads every channel into NumPy anyway; materialise dask once so
    # the kernels never see a mixed dask/numpy call (dask infers with empty coefs).
    if getattr(ds_raw, "chunks", None):
        ds_raw = ds_raw.compute()

    c = dict(coefs or {})
    if coef_zeroing_matrix is not None and all(k in c for k in ("Ag", "Ah")):
        c = {
            **c,
            "Ag": coef_zeroing_matrix @ np.asarray(c["Ag"], dtype=float),
            "Ah": coef_zeroing_matrix @ np.asarray(c["Ah"], dtype=float),
        }

    proc = cfg_processing or {}
    filt_max = (proc.get("nan_out") or {}).get("max")
    # Never-loaded coefficients (schema defaults, no dates): live computation is
    # meaningless — persisted outputs (processed=…) still pass through below.
    defaults_only = processed is None and _config.coefs_are_defaults(c)
    cc = {} if defaults_only else calibrated_components(ds_raw, coefs=c, filt_max=filt_max)

    time = np.asarray(ds_raw["time"].values)
    # normalise to datetime64 ns when the coordinator has a non-datetime dtype
    if time.dtype.kind != "M":
        time = pd.to_datetime(time, errors="coerce").to_numpy("datetime64[ns]")

    raw: dict[str, np.ndarray] = {
        name: np.asarray(ds_raw[name].values, dtype=float)
        for name in ds_raw.data_vars
        if np.issubdtype(ds_raw[name].dtype, np.number)
    }

    computed: dict[str, np.ndarray] = {}
    G = cc.get("Gxyz")
    if G is not None:
        computed["Ax"] = np.asarray(G.isel(axis=0).values, dtype=float)
        computed["Ay"] = np.asarray(G.isel(axis=1).values, dtype=float)
        computed["Az - 1"] = np.asarray(G.isel(axis=2).values, dtype=float) - 1.0
        computed["GsumMinus1"] = np.asarray(cc["GsumMinus1"].values, dtype=float)
        computed["Inclination"] = np.degrees(np.asarray(cc["incl"].values, dtype=float))
    H = cc.get("Hxyz")
    if H is not None:
        computed["Mx"] = np.asarray(H.isel(axis=0).values, dtype=float)
        computed["My"] = np.asarray(H.isel(axis=1).values, dtype=float)
        computed["Mz"] = np.asarray(H.isel(axis=2).values, dtype=float)

    if processed is not None:
        # velocity / pressure from processed (no recompute)
        if "v" in processed:
            computed["Vn"] = np.asarray(processed["v"].values, dtype=float)
        if "u" in processed:
            computed["Ve"] = np.asarray(processed["u"].values, dtype=float)
        if "inclination" in processed:
            computed["Inclination"] = np.asarray(processed["inclination"].values, dtype=float)
        if "Pressure" in processed:
            computed["Pressure"] = np.asarray(processed["Pressure"].values, dtype=float)
        try:
            pv = add_vabs_vdir(processed)
            if "Vabs" in pv:
                computed["Vabs"] = np.asarray(pv["Vabs"].values, dtype=float)
            if "Vdir" in pv:
                computed["Direction"] = np.asarray(pv["Vdir"].values, dtype=float)
        except Exception:  # noqa: BLE001
            lf.debug("plot_bundle: add_vabs_vdir failed", exc_info=True)
    else:
        if "Vabs" in cc:
            computed["Vabs"] = np.asarray(cc["Vabs"].values, dtype=float)
        if "Vdir" in cc:
            computed["Direction"] = np.asarray(cc["Vdir"].values, dtype=float) % 360.0
        if "v" in cc:
            computed["Vn"] = np.asarray(cc["v"].values, dtype=float)
        if "u" in cc:
            computed["Ve"] = np.asarray(cc["u"].values, dtype=float)
        # pressure
        if not defaults_only:
            try:
                p_ds = calc_pressure(
                    ds_raw,
                    P_t=None if c.get("P_t") is None else np.asarray(c["P_t"], dtype=float),
                    bad_p_at_bursts_starts_period=(proc.get("pressure") or {}).get(
                        "bad_p_at_bursts_starts_period"
                    )
                    or "",
                    PTemp=c.get("PTemp"),
                )
                if "Pressure" in p_ds:
                    computed["Pressure"] = np.asarray(p_ds["Pressure"].values, dtype=float)
            except Exception:  # noqa: BLE001
                lf.debug("plot_bundle: pressure computation failed", exc_info=True)

    # Physical temperature channels: the same correction the pressure input uses
    # (no raw column is copied into the computed set).
    if not defaults_only:
        for name, values in temperature_channels(ds_raw, PTemp=c.get("PTemp")).items():
            computed[name] = np.asarray(values.values, dtype=float)

    return {"time": time, "raw": raw, "computed": computed}


# --------------------------------------------------------------------------- #
# Full pipeline
# --------------------------------------------------------------------------- #


def process(
    ds_raw: xr.Dataset,
    *,
    coefs: Mapping[str, Any],
    coef_zeroing_matrix: np.ndarray | None = None,
    cfg_processing: Mapping[str, Any] | None = None,
    dt_bins: Sequence[timedelta] = (timedelta(0),),
    dt_min_binning_proc: timedelta = timedelta(seconds=2),
    pcid: str = "",
) -> list[xr.Dataset | None]:
    """
    Full pipeline: filter → velocity → pressure → binning.

    Parameters
    ----------
    ds_raw
        Raw sensor dataset (Ax..Mz, optionally P_counts, Temp).
    coefs
        Calibration coefficients dict (Ag, Cg, Ah, Ch, kVabs, P_t, …).  When
        they are schema defaults with no calibration dates
        (:func:`tcm.config.coefs_are_defaults`), velocity/pressure computation
        and computed-column NaN-out are skipped — outputs carry raw channels only.
    coef_zeroing_matrix
        Optional rotation matrix applied to Ag, Ah before velocity calc.
    cfg_processing
        The ``processing`` config section: ``nan_out`` (min/max NaN thresholds,
        passed to :func:`filter_nan_out`) and ``pressure`` (burst cleanup period).
    dt_bins
        Binning intervals.  ``timedelta(0)`` means no-averaging output.
    dt_min_binning_proc
        Bins with ``dt ≤ dt_min_binning_proc`` are computed on raw data
        (bin-then-calc); larger bins compute on processed data (calc-then-bin).
    pcid
        Probe ID for logging.

    Returns
    -------
    list
        ``[no_avg_result] + [binned_result, ...]``  — one entry per dt_bin.
        ``None`` entries mean no data survived that binning step.
    """
    if not dt_bins:
        return [None]

    # 1. Apply rotation if needed
    if coef_zeroing_matrix is not None:
        coefs = {
            **coefs,
            **{c: coef_zeroing_matrix @ coefs[c] for c in ("Ag", "Ah")},
        }

    proc = cfg_processing or {}
    nan_out = proc.get("nan_out") or {}

    # Never-loaded coefficients (schema defaults, no dates): velocity/pressure
    # computation and computed-column NaN-out (filt_max inside calc_velocity)
    # are disabled; raw-column filtering and binning still run.
    compute_physical = not _config.coefs_are_defaults(coefs)
    if not compute_physical:
        lf.info(
            "{} coefficients are schema defaults (never loaded, no calibration dates)"
            " — velocity/pressure computation and computed nan_out disabled",
            pcid or "probe",
        )

    # 2. Filter
    _stage_ctx.set_sublevel("filter_nan_out", "process-stage NaN filtering")
    ds = filter_nan_out(ds_raw, nan_out, ignore_absent={"h_minus_1", "g_minus_1"})
    bad_p_period = (proc.get("pressure") or {}).get("bad_p_at_bursts_starts_period") or ""

    need_d_out = dt_bins[0] == timedelta(0)
    dt_bins_remaining = list(dt_bins)

    d = None  # the "calc-then-bin" source (physical domain)
    d_avgs: list[xr.Dataset | None] = []

    if need_d_out:
        dt_bins_remaining = dt_bins_remaining[1:]

    # 3. Compute velocity/pressure per output dataset; raw bins are counted on
    # ``binning_raw`` and the averaging of already computed channels on
    # ``binning_calc`` (Pressure is one computed channel, not the averaging pass).
    velocity_computed = pressure_computed = False
    n_rows = ds.sizes.get("time", 0)
    # Suppress tqdm for small data — avoids visual blink when each bin < ~1s
    show_progress = n_rows >= 100_000
    _bar_cls = get_tqdm_class() or tqdm  # GuiTqdm when GUI active, else terminal tqdm
    pbar = _bar_cls(
        dt_bins_remaining,
        desc=f"{pcid} bins",
        unit="bin",
        leave=False,
        disable=not show_progress,
    )
    n_out = len(dt_bins)
    n_raw = sum(1 for b in dt_bins if timedelta(0) < b <= dt_min_binning_proc)
    n_post = sum(1 for b in dt_bins if b > dt_min_binning_proc)
    dt_min_s = int(dt_min_binning_proc.total_seconds())
    raw_i = post_i = vel_i = press_i = 0
    if need_d_out:
        # noAvg is assembled after the loop but is output pass 1; reserve its
        # velocity/pressure passes so the live counters stay monotonic.
        vel_i, press_i = 1, 1
    if n_raw:
        _stage_ctx.set_sublevel("binning_raw", "%d raw bin(s) ≤ %ds", n_raw, dt_min_s)
    for dt_bin in pbar:
        bin_label = f"{int(dt_bin.total_seconds())}s"
        bin_before_physical = dt_bin <= dt_min_binning_proc
        t0 = _time.monotonic()
        # Every output dataset advances the velocity/pressure pass counters; a
        # skipped bin still consumes its pass so the tree never reports a gap.
        vel_i, press_i = vel_i + 1, press_i + 1

        if bin_before_physical:
            raw_i += 1
            pbar.set_postfix_str(f"raw {bin_label}-binning ")
            _stage_ctx.set_sublevel(
                "binning_raw",
                "raw %s ≤ %ds",
                bin_label,
                dt_min_s,
                chunk=raw_i,
                chunk_total=n_raw,
            )
            ds_binned = calc_xr.binning(ds, dt_bin, progress=show_progress)
            if ds_binned is None:
                lf.error("No {} data after {}-binning of raw => Skipping", pcid, dt_bin)
                d_avgs.append(None)
                pbar.set_postfix_str(f"{bin_label}: no data after binning")
                continue
            pbar.set_postfix_str(f"velocity {bin_label} ({ds_binned.sizes.get('time', 0):} rows)")
            _stage_ctx.set_sublevel("velocity", "...", chunk=vel_i, chunk_total=n_out)
            d_avg = (
                calc_velocity(ds_binned, filt_max=nan_out.get("max"), **coefs)
                if compute_physical
                else ds_binned
            )
        else:
            # Compute velocity once on raw, then reuse it for every large bin.
            if not velocity_computed:
                pbar.set_postfix_str(f"velocity raw ({n_rows:} rows)")
                lf.debug("Computing velocity on raw data ({} rows)", n_rows)
                _stage_ctx.set_sublevel("velocity", "...", chunk=vel_i, chunk_total=n_out)
                d = calc_velocity(ds, filt_max=nan_out.get("max"), **coefs) if compute_physical else ds
                velocity_computed = True
            else:
                _stage_ctx.set_sublevel("velocity", "...", chunk=vel_i, chunk_total=n_out)
            d_avg = d

        if bin_before_physical:
            _stage_ctx.set_sublevel("pressure", "...", chunk=press_i, chunk_total=n_out)
            if compute_physical:
                d_avg = calc_pressure(d_avg, bad_p_at_bursts_starts_period=bad_p_period, **coefs)
        else:
            # The physical channels are computed once on raw data; each large bin
            # then only averages them.  That averaging is its own pass, not
            # Pressure work (Pressure is just one of the computed channels).
            if not pressure_computed:
                _stage_ctx.set_sublevel("pressure", "...", chunk=press_i, chunk_total=n_out)
                if compute_physical:
                    d = calc_pressure(d, bad_p_at_bursts_starts_period=bad_p_period, **coefs)
                pressure_computed = True
            post_i += 1
            _stage_ctx.set_sublevel(
                "binning_calc",
                "averaging %s",
                bin_label,
                chunk=post_i,
                chunk_total=n_post,
            )
            pbar.set_postfix_str(f"{bin_label}-binning")
            if (d_avg := calc_xr.binning(d, dt_bin, progress=show_progress)) is None:
                lf.error("No {} data after {}-binning of processed => Skipping", pcid, dt_bin)

        d_avgs.append(d_avg)
        dt_s = _time.monotonic() - t0
        pbar.set_postfix_str(f"{bin_label} done ({dt_s:.1f}s)")

    if raw_i < n_raw:
        _stage_ctx.set_sublevel("binning_raw")
        lf.error("Raw binning incomplete for {}: {} of {} bin(s)", pcid, raw_i, n_raw)
    if vel_i < n_out:
        _stage_ctx.set_sublevel("velocity")
        lf.error("Velocity passes incomplete for {}: {} of {}", pcid, vel_i, n_out)
    if press_i < n_out:
        _stage_ctx.set_sublevel("pressure")
        lf.error("Pressure passes incomplete for {}: {} of {}", pcid, press_i, n_out)
    if post_i < n_post:
        _stage_ctx.set_sublevel("binning_calc")
        lf.error("Post-calculation binning incomplete for {}: {} of {}", pcid, post_i, n_post)

    # 4. Assemble: noAvg (if requested) + binned results
    result: list[xr.Dataset | None] = []
    if need_d_out:
        _stage_ctx.set_sublevel("velocity", "velocity noAvg", chunk=vel_i, chunk_total=n_out)
        if d is None and not velocity_computed:
            t0 = _time.monotonic()
            n_rows = ds.sizes.get("time", 0)
            lf.debug("Computing velocity for noAvg ({} rows)", n_rows)
            d = calc_velocity(ds, filt_max=nan_out.get("max"), **coefs) if compute_physical else ds
            velocity_computed = True
            lf.debug("noAvg velocity done ({:.1f}s)", _time.monotonic() - t0)
        _stage_ctx.set_sublevel("pressure", "pressure noAvg", chunk=press_i, chunk_total=n_out)
        if not pressure_computed:
            if compute_physical:
                d = calc_pressure(d, bad_p_at_bursts_starts_period=bad_p_period, **coefs)
            pressure_computed = True
        result.append(d)
    result.extend(d_avgs)
    pbar.close()

    # 5. Reorder columns: v, u, inclination first (legacy cols_out_h5 order; Vabs/Vdir excluded from NC)
    _cols_first_names = ("v", "u", "inclination")
    for i, r in enumerate(result):
        if r is not None:
            first = [c for c in _cols_first_names if c in r.data_vars]
            remaining = [c for c in r.data_vars if c not in first]
            if first:
                result[i] = r[first + remaining]

    return result
