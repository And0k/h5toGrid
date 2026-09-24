"""Index/limits math, binning, smoothing, direction wrap, magnetic helpers.

Note: Annotations not used as not supported in Veusz 3.2 (see package docstring).
"""

import numpy as np
import builtins
import operator
from subprocess import check_output
from itertools import zip_longest
from logging import warning
from .misc import sl


def row_jumps_if_small_dx(x, dx_min):
    """
    Changes row if distance to previous element on row is too small:
    for preventing overlapping of many close graphical elements if they would be placed on one row
    """
    p_prev = [-np.inf] * 10  # can distribute to 10 rows maximum
    x_row = []
    for p in x:
        for row in range(len(p_prev)):
            if p - p_prev[row] > dx_min:
                x_row.append(row)
                p_prev[row] = p
                break
    return x_row


def sum_of_scaled_gaussians(x, peaks=[60, 120], sigmas=[30, 30], scales=[1, 1, 1]):
    """
    Sum of scaled gaussians and base shifts useful to create weights array of x
    :param x: input array
    :param peaks: Центры пиков
    :param sigma: std of norm distibutin: область без резкого спада widths = sigma*2
    :param scales: for elements which has no pair in peaks the addition term will be constant equal to that
    scale
    Note: for generating weights for hue (range=360) peaks x=[60, 120](цветов, которые лучше различаются)
    with sigma=30 output will be ≈0 in > than half of range if call with all arguments of same length and
    equal scales.
    :
    """
    y = 0
    for mu, sigma, scale in zip_longest(peaks, sigmas, scales):
        term = scale if mu is None else scale * np.exp(-0.5 * ((x - mu) / sigma) ** 2)
        y += term
    # Нормализация
    y /= y.sum()
    return y


def dim_bug_cor(dim):
    """former BugDimCorr"""
    if len(dim) > 1:
        d_edges = np.array(dim)[[0, -1]]
        return d_edges - operator.sub(*d_edges) * np.array([0.25, -0.25])
    else:
        warning("len(dim) < 1")
        return dim + [-1e-08, 1e-08]


def i_positive(i, lim):
    """Return positive indices within the limit."""
    ii = np.int64(i)
    return np.where(ii < 0, lim + ii, ii)


def i_ranges(
    t,
    t_ranges,  # : Union[list[Union[list[Union[str, np.datetime64, int]], int]], np.ndarray]
    t_shift_s=0,
    t_units="ns",
):
    """
    Find indexes of (useful) time ranges specified by t_ranges
    :param t: raw datetime64[ns] array or veusz time (in this case you should add 1230768000 to t_shift_s)
    :param t_ranges: iterable of ranges (iterables of 2 values) or single values. Values may be:
    - datetime64[ns] time - to search its integer index in `t` or
    - integer index - to return such elements without changes or
    - mix of described above
    :param t_shift_s: time shift [s], used to find indexes of t shifted on this value (after adding to t)
    :param t_units: units of t: can be 's', 'ns', ...
    return: list of 2-el. sequences ranges indexes
    """
    if (builtins.any if isinstance(t_ranges, list) else np.any)(t_ranges):
        t = np.int64(t)
    else:
        return [[0, t.size]]

    def to_two_elements(x):
        return x if len(x) == 2 else [x, x + 1] if len(x) == 1 else [0, t.size]

    out = [
        to_two_elements(
            [
                i_or_t
                if isinstance(i_or_t, int)
                else np.searchsorted(
                    t, np.int64(np.array(i_or_t, f"datetime64[{t_units}]") - np.timedelta64(t_shift_s, "s"))
                )
                for i_or_t in time_iter
            ]
        )
        for time_iter in t_ranges
    ]
    return out


def i_use(t, time_iter, t_shift_s=0, t_units="ns"):
    """
    Same as i_ranges() but for t_ranges replaced with time_iter that can be 1D or 2D.
    :param t: raw datetime64[t_units] array or its directly converted to float64 version
    :param time_iter: 1D or 2D values (in that case will be taken 1st 1D el. only) of same type as
    `t_ranges `parameter of i_ranges()
    :param t_shift_s: time shift [s], used to find indexes of t shifted on this value (after adding to t)
    :param t_units:
    :return: 1D array of indexes of time_iter in t or [0, t.size]
    """
    t = np.int64(t)
    time_iter = time_iter[0] if len(np.shape(time_iter)) > 1 else time_iter
    dtime_shift = np.timedelta64(t_shift_s, "s").astype(f"m8[{t_units}]")
    out = [
        i_positive(x, t.size)
        if isinstance(x, int)
        else t.size
        if x is None
        else np.searchsorted(t, np.int64(np.array(x, f"M8[{t_units}]") - dtime_shift))
        for x in time_iter
    ]
    if len(out):
        n_out = -operator.sub(*out)
        if n_out <= 1:
            warning(
                "Souse time range: [{}] is completely out of user selected time range ({})!".format(
                    ", ".join(
                        (
                            f'"{ti}"'
                            for ti in np.array(t[[0, -1]] + np.int64(dtime_shift), f"M8[{t_units}]").astype(
                                "M8[s]"
                            )
                        )
                    ),
                    time_iter,
                )
            )
        return out
    else:
        return [0, t.size]


def lim_range_min(range, min_range):
    dat_min, dat_max = range
    lim_min, lim_max = min_range
    if dat_min < lim_min:
        return [dat_min, dat_min - operator.sub(*min_range)]
    elif dat_max > lim_max:
        return [dat_max + operator.sub(*min_range), dat_max]
    else:
        return min_range


def min_range(range1, range2, l=np.nan):
    """accounts for negative indexes"""
    st, en = i_positive([np.take(range1, [0, -1]), np.take(range2, [0, -1])], l).T
    return [np.transpose([np.max(st), np.min(en)])]


def min_range_2d(*args):
    """The min_range_2d_no_check(se1, se2) replace. Still no check negative indexes"""
    a_any = [a for a in args if np.any(a)]
    if a_any:
        return np.atleast_2d([np.nanmax([a[:, 0] for a in a_any]), np.nanmin([a[:, -1] for a in a_any])])
    else:
        return [[]]


def max_range(range1, range2):
    """Maximum range from input ranges limits"""
    st1, en1 = range1
    st2, en2 = range2
    return np.append(np.fmin(st1, st2), np.fmax(en1, en2))


def ceil_log(x, div=2):
    """Good maximum for axis limit to display x values
    >> ceil_log(x) for x in [0.01, 0.013, 0.017, 0.2, 0.8, 1.2, 1.8, 2.2, 2.8, 11, 44]]
    ... [0.01, 0.015, 0.02, 0.2, 0.8, 1.5, 2.0, 2.5, 3.0, 15.0, 45.0]
    >> ceil_log(x, 1) for x in [0.01, 0.013, 0.017, 0.2, 0.8, 1.2, 1.8, 2.2, 2.8, 11, 44]]
    ... [0.01, 0.02, 0.02, 0.2, 0.8, 2.0, 2.0, 3.0, 3.0, 20.0, 50.0]
    """
    r = div * 10 ** (-np.floor(np.log10(x)))
    return np.ceil(x * r) / r


def power_ceil(x):
    return np.int32(np.floor(np.log10(x)))


def round_ceil_signed(x, n: float = None):
    """n: if positive should be float (not numpy type like float32)"""
    s = np.sign(x)
    abs_x = np.absolute(x)
    p = 10 ** (-(power_ceil(abs_x) if n is None else n))
    return s * np.ceil(abs_x * p) / p


def shift_or_extend_lims(lim_in, x_in, e=None, scale=1):
    """Shifts range to include x if can, else extend range"""
    lim = np.float64(lim_in)
    x = np.float64(x_in)
    x_range = -operator.sub(*x).item()
    if x_range > 0:
        if e is None:
            # add 0.05 * x-range rounded to 1 decade
            e = 10 ** (int(np.floor(np.log10(x_range))) - 1) / 2
        dl = max_range(lim, (x + [-e, e]) * scale) - lim
        lim_out = (
            max_range(lim + dl[0], x * scale)
            if dl[0]
            else max_range(lim + dl[1], x * scale)
            if dl[1]
            else lim
        )
        return lim_out
    else:
        return lim


def min2nan(a, minLim):
    return np.where(a < minLim, np.nan, a)


def max2nan(a, maxLim):
    return np.where(a > maxLim, np.nan, a)


def minmax2nan(a, minLim, maxLim):
    return np.where((a < minLim) | (a > maxLim), np.nan, a)


def movavg_1d(a, n):
    if n > 2 and np.size(a) >= n:
        n_m2 = np.int32(n // 2) + 1
        n_p2 = np.int32((1 + n) // 2)
        cum_a = np.cumsum(a)
        diff_width_n = cum_a[np.int32(n) :] - cum_a[: -np.int32(n)]
        return np.hstack(
            (
                np.cumsum(a[:n_m2]) / np.arange(1, n_m2 + 1),
                diff_width_n / n,
                np.cumsum(a[:-n_p2:-1])[::-1] / np.arange(n_p2 - 1, 0, -1),
            )
        )
    elif n == 2:
        return np.hstack((a[0], (a[1:] + a[:-1]) / 2.0))
    else:
        return a


def moving_std(data: np.ndarray, window: int):

    # Compute cumulative sums
    cumsum1 = np.cumsum(data)
    cumsum2 = np.cumsum(data**2)

    # Calculate sums over the moving window
    sum_window = cumsum1[window:] - cumsum1[:-window]
    sum2_window = cumsum2[window:] - cumsum2[:-window]

    # Calculate means and variances
    mean_window = sum_window / window
    var_window = sum2_window / window - mean_window**2

    # Return the standard deviation
    std_window = np.sqrt(var_window)

    # Use numpy.pad to pad edges with the first and last valid standard deviation
    std_full = np.pad(std_window, (window - 1, len(data) - len(std_window) - (window - 1)), mode="edge")
    return std_full


def rep2mean(x, b_ok=None, left=None, right=None):
    if b_ok is None:
        b_ok = np.isfinite(x)
        return np.interp(np.arange(len(x)), np.flatnonzero(b_ok), x[b_ok])
    return np.interp(np.arange(len(x)), np.flatnonzero(b_ok), x[b_ok], left, right)


def rep2mean_dir2rad(x, b_ok):
    return np.interp(np.arange(len(x)), np.flatnonzero(b_ok), np.radians(x[b_ok]), period=2 * np.pi)


def rep2prev(x, b_ok=None):
    if b_ok is None:
        b_ok = np.isfinite(x)
    ok = np.asarray(b_ok, dtype=np.int8)
    i_before_nan = np.flatnonzero(np.diff(ok) < 0)
    i_last_nan = np.flatnonzero(np.diff(ok) > 0)
    if i_before_nan.size and i_last_nan.size:
        # Prepare closed NaN regions to have equal values on edges:
        # delete edges for which opposite edge is open end delete them
        if np.isnan(x[0]):  # 1st NaNs have no finite value before
            del i_before_nan[0]
        if i_before_nan.size:  # last NaNs have no finite value after
            if np.isnan(x[-1]):
                del i_last_nan[0]
            out = x.copy()
            out[i_last_nan] = out[i_before_nan]
            b_ok[i_last_nan] = True
    out = np.interp(np.arange(len(x)), np.flatnonzero(b_ok), out[b_ok])
    return out


def b1spike(a, max_spike=0):
    """
    Single spike detection
    Note: change of a at edge bigger than max_spike is treated as spike too
    :param a:
    :param max_spike:
    :return: boolean array of where is spike in a
    """
    b_single_spike_1 = lambda bad_u, bad_d: np.logical_or(
        np.logical_and(np.append(bad_d, True), np.append(True, bad_u)),  # spike to down
        np.logical_and(np.append(bad_u, True), np.append(True, bad_d)),
    )  # spike up
    diff_x = np.diff(a)
    return b_single_spike_1(diff_x < -max_spike, diff_x > max_spike)


def bin_avg(a: np.ndarray, edges, st=0):
    """
    Bin average of ``a[st:after_last]`` inside edges where ``after_last = int(edges[-1])`` - index of the end of the last interval
    :param a: numpy ndarray
    :param edges: ``a`` indexes relative to ``st`` to calculate mean(a) between
    :param st: ``edges`` origin in ``a`` indexes
    """
    edges_int = np.int32(edges)
    starts, after_last = np.array_split(edges_int, [-1])
    return (
        np.add.reduceat(a[st : after_last.item()], starts - st if st else starts) / np.ediff1d(edges_int)
    )[:, None if a.ndim > 1 else ...]


def bin_std(a: np.ndarray, edges: np.ndarray, st=0):
    """
    Bin average of ``a[st:after_last]`` inside edges where ``after_last = int(edges[-1])`` - index of the end of the last interval
    :param a: numpy ndarray
    :param edges: ``a`` indexes relative to ``st`` to calculate mean(a) between
    :param st: ``edges`` origin in ``a`` indexes
    """
    edges_int = np.int32(edges)
    starts, after_last = np.array_split(edges_int, [-1])

    # Calculate sums over intervals
    sum_bin = np.add.reduceat(a[st : after_last.item()], starts - st if st else starts)
    sum_sq = np.add.reduceat(a[st : after_last.item()] ** 2, starts - st if st else starts)

    n = np.ediff1d(edges_int)  # bin length
    variance = (sum_sq - sum_bin**2 / n) / n

    # Return the standard deviation
    return np.sqrt(variance)[:, None if a.ndim > 1 else ...]


def grid(z, y, grid_y, st, en, reverse: builtins.bool = False):
    return np.transpose(
        [
            np.interp(grid_y, y[s:e], z[s:e], np.nan, np.nan) if np.any(z[s:e]) else np.nan + grid_y
            for s, e in (
                zip(np.int32(st)[::-1], np.int32(en)[::-1]) if reverse else zip(np.int32(st), np.int32(en))
            )
        ]
    )


def i_whole_time(time, dt, dt_shift: int = 0):
    """
    :param time: numpy array of time values
    :param dt: units str to get f'M8[{dt}]' date type directly or seconds to find it
    :param dt_shift: shift, s
    :return: time array converted to dt units shifted on dt_shift
    """
    if not isinstance(dt, str):
        unit_sym, unit_dt = (("s", 1), ("m", 60), ("h", 3600), ("D", 24 * 3600))[
            np.searchsorted([60, 3600, 24 * 3600], dt)
        ]
        dt = f"{np.fmax(dt // unit_dt, 1)}{unit_sym}"
    return np.array(np.int64(time + dt_shift), "M8[s]").astype(f"M8[{dt}]")


def i_whole_time_intervals(time, dt, dt_shift=0, dt_burst=0):
    """
    Returns indexes where time values are nearest to whole and edges indexes,
    Makes 1st and last intervals > dt/2
    Note: NaNs near edges will lead to big intervals near start and finish. So delete NaNs before use
    :param time:
    :param dt:
    :param dt_shift: to find indexes of shifted time. 1st and last intervals lengths will be constrained relative to original time
    :param dt_burst: if not 0 then allow smaller 1st interval: makes it > dt_burst/2
    :return:
    """
    ind = np.flatnonzero(np.diff(np.int8(i_whole_time(time, dt, dt_shift)))) + 1
    try:
        _slice = slice(
            1 if 2 * np.subtract(*time[[ind[0], 0]]) < (dt_burst or dt) else 0,
            -1 if 2 * np.subtract(*time[[-1, ind[-1]]]) < dt else len(time),
        )
        return np.hstack([0, ind[_slice], len(time) - 1])
    except IndexError:
        return 0


def stretch_time(t, packet_st):
    """
    Stretch time values between packets starts
    last interval: to packet_st[-1]
    :param t: numpy array of time values
    :param packet_st: Sequence of packets starts time
    return: stretched time array
    """
    o = np.copy(t)
    inds_found_st = np.searchsorted(t, packet_st)
    inds_found_en = inds_found_st[1:] + 1
    inds_found_en[-1] = t.size
    for ind_s, ind_e, *se in zip(inds_found_st[:-1], inds_found_en, packet_st[:-1], packet_st[1:]):
        o[np.arange(ind_s, ind_e, dtype=np.int32)] = np.linspace(*se, ind_e - ind_s)
    return o


def i_closest(a, values):
    """
    a: numpy array
    values: should be sorted
    https://stackoverflow.com/a/46184652/2028147
    """
    # get insert positions
    idxs = np.searchsorted(a, values, side="left")

    # find indexes where previous index is closer
    prev_idx_is_less = (idxs == len(a)) | (
        np.fabs(values - a[np.maximum(idxs - 1, 0)]) < np.fabs(values - a[np.minimum(idxs, len(a) - 1)])
    )
    idxs[prev_idx_is_less] -= 1
    return idxs


def rose_table(v_abs, v_dir, rose_bins, nsectors=32):
    sector = 360.0 / nsectors
    angles = np.arange(-sector / 2, 360.0 + sector, sector, dtype=float)
    t = np.histogram2d(x=v_abs, y=v_dir % 360, bins=[rose_bins, angles], normed=False)[0]
    t2 = np.column_stack((np.nansum(t[:, [0, -1]], axis=1), t[:, 1:-1]))
    np.info(t)
    return np.flipud(np.cumsum(np.flipud(t2 * 100 / np.nansum(t2)), axis=0))


def rotate(r_from, r_to):
    """
    Rotation matrix to rotate 1st vector to second
    """
    if np.all(r_from == r_to):
        return np.eye(3)
    a = np.ravel(r_from)
    b = np.ravel(r_to)
    c = np.cross(a, b)
    scc_cross_ab = np.float64([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]])
    return np.eye(3) + scc_cross_ab + np.linalg.matrix_power(scc_cross_ab, 2) * (1 - a @ b) / np.sum(c**2)


def mag_dec(lat, lon, time_iso, depth=0):
    """
        Returns magnetic declination using wmm2020 library

    :param lat, lon: coordinates in degrees WGS84
    :param time_iso: # like '2020-09-20'
    :param depth: in km (negative below sea surface)
    """
    run_commands = f'''c:/Users/and0k/conda/Scripts/activate.bat py3.10x64h5togrid && python -c "from datetime import datetime; import wmm2020 as wmm; _year_fraction = lambda date: (lambda start: date.year + float(date.toordinal() - start) / (datetime(date.year + 1, 1, 1).toordinal() - start))(datetime(date.year, 1, 1).toordinal()); mag = wmm.wmm({lat}, {lon}, {depth}, _year_fraction(datetime.fromisoformat('{time_iso}'))); print(mag.decl.item(0))"'''
    decl_str = check_output(
        f"c:/Users/and0k/conda/Scripts/activate.bat py3.10x64h5togrid && {run_commands}",
        shell=True,
        text=True,
    )
    return float(decl_str)


def wrap_dir(x, disp_central_dir=180):
    """Wrap directions around central direction."""
    dir0 = disp_central_dir - 180
    return (x - dir0) % 360 + dir0


def wrap_dir_unwrap180(x, disp_central_dir, pass_over):
    s = wrap_dir(x, disp_central_dir)
    bs = np.abs(s - disp_central_dir) < 180 - pass_over
    return np.where(
        (np.abs(np.interp(np.arange(len(s)), np.flatnonzero(bs), s[bs]) - s) > 90) & ~bs,  # , period=360
        np.where(s < disp_central_dir, s + 360, s - 360),
        s,
    )


def norm_field(raw3d, coef_a2d, coef_c, raw3d_helps_recover=None):
    """

    :param raw3d: data
    :param coef_c: shift part of coef
    :param coef_a2d: multiplier part of coef
    If some diagonal element is zero, then corresponding channel data will be recovered
    :param raw3d_helps_recover: used if need to recover raw3d data channel by copying its sign
    # todo: get initial sign such that most of raw3d_helps_recover sign will match recovering channel data
    :return:
    """
    if coef_c.ndim < 2:
        coef_c = coef_c.reshape(-1, 1)
    # Apply coefs
    s = np.dot(coef_a2d, raw3d - coef_c)

    # If gain for some channel is zero
    i_ch_bad = np.flatnonzero(coef_a2d.diagonal() == 0)
    if i_ch_bad.size:
        # Recover channel
        i_ch_ok = [i for i in range(3) if i != i_ch_bad]
        s[i_ch_bad] = np.square(1 - (s[i_ch_ok] ** 2).sum(axis=0))
        if (s[i_ch_bad].imag != 0).any():
            s[i_ch_bad] = s[i_ch_bad].real

        # Sign of recovering channel
        if raw3d_helps_recover is not None:
            s[i_ch_bad] *= np.sign(raw3d_helps_recover[i_ch_bad])
            return s

        # Select sign in inverse gradient points so that we minimise changes of gradient
        s_dif = np.ediff1d(s[i_ch_bad], to_begin=0)
        # where gradient reverse
        b_reversed = s_dif < 0
        b_reversed &= np.append(~b_reversed[1:], False)
        # Keep reversed where diff(s_dif) of inverted signal will be less than of not inverted (where gradient reversed)
        # diff of reversed signal (after b_reversed points)
        _ = s[i_ch_bad, b_reversed] + s[i_ch_bad, np.roll(b_reversed, 1)]
        # diff in point before gradient reverse:
        s_dif_prev = s_dif[np.roll(b_reversed, -1)]
        # select sign of signal with minimum change of |gradient|
        b_reversed[b_reversed] = np.abs(s_dif_prev - _) < np.abs(s_dif_prev - s_dif[b_reversed])

        # Consequently invert signal in b_reversed points
        s_rev_sign = np.zeros_like(s_dif)
        s_rev_sign[0] = 1
        n_reversed = np.sum(b_reversed)
        s_rev_sign[b_reversed] = np.tile([-2, 2], int(np.ceil(n_reversed / 2)))[:n_reversed]
        s_rev_sign = np.cumsum(s_rev_sign)
        s[i_ch_bad] = s_rev_sign * s[i_ch_bad]
    return s


def xy_or_y(x, y, use_x_if=lambda x: np.bool(x), f_xy=operator.add):
    return f_xy(x, y) if (use_x_if(x) if callable(use_x_if) else use_x_if) else y


def xy_or_x(x, y, use_y_if=lambda y: np.bool(y), f_xy=operator.add):
    return f_xy(x, y) if (use_y_if(y) if callable(use_y_if) else use_y_if) else x


def xy_sel(x, y, use_x_if=lambda x: np.bool(x), use_y_if=lambda y: np.bool(y), f_xy=operator.add, nothing=""):
    use_x = use_x_if(x) if callable(use_x_if) else use_x_if
    use_y = use_y_if(y) if callable(use_y_if) else use_y_if
    if use_x:
        return f_xy(x, y) if use_y else x
    else:
        return y if use_y else nothing


def cor_where_run_p(arr, dict_i_p, inds, pres, fun=lambda x: np.nan):
    """
    Apply function to array elements within specified pressure ranges for each run.

    Parameters:
    - arr: input array to modify
    - dict_i_p: {run#: [min_pressure, max_pressure]}
    - inds: array assigning each element of `arr` to a run number
    - pres: pressure values
    - fun: function to apply (default: set to nan)
    """
    ac = arr.copy()
    for i, (p_st, p_en) in dict_i_p.items():
        b = (inds == i) & (p_st < pres) & (pres < p_en)
        ac[b] = fun(arr[b])
    return ac


def where_run_p(arr, dict_i_p, inds, pres, fun=np.nanmean, val_for_fun_of_empty=None):
    """Same args as for cor_where_run_p()"""
    ac = []
    for i, (p_st, p_en) in dict_i_p.items():
        b = (inds == i) & (p_st < pres) & (pres < p_en)
        ac.append(fun(arr[b]) if b.any() else val_for_fun_of_empty)
    return ac


def zaborrunsselect(use_ranges, use_runs_in_used_range, runs_st, runs_lengths, data_indexes, time_shift_s=0):
    """
        Select specific data runs from multiple sources based on time ranges and run indices.
    :param use_ranges: Time ranges to use from joined source data
    :param use_runs_in_used_range: Run indices to select (supports int, negative indexing, ranges)
        Examples: [[0, -3], -2, -1] or [[0, None]] (None means all remaining)
    :param runs_st: Run start time indexes in joined source data
    :param runs_lengths: Length of each run
    :param data_indexes: Time index of joined source data
    :param time_shift_s: Time shift in seconds
    :return: 2D array with columns `[idatasel_st, idatasel_en, idata_st_n, idata_en, j_table]`
    where:
    - prefixes: `idatasel` - selected combined data, `idata` - raw data,
    - suffixes: `en` - runs ends, `st` - starts, `st_n` - next runs starts;
    - j_table: device table index.

    # Example run:
    import builtins; from logging import info, warning
    USEranges__ = [['2023-05-09T17:54:23', '2023-05-11T23:38:43']]
    USEruns_in_used_range = [[0, 5], -1]
    TimeShiftedFromUTC_s = 0
    l0index = GetData('l0index')[0]
    l0rows = GetData('l0rows')[0]
    l0rows_filtered = GetData('l0rows_filtered')[0]
    t = GetData('l0/CTD_SST_48Mc#1253/table/index')[0]
    sl = lambda x: slice(*int32(ravel(x)))
    #def i_ranges():...
    zabor_runs_edges(
        [USEranges__], USEruns_in_used_range,
        runs_st=(l0index,), runs_lengths=(l0rows + l0rows_filtered,), data_indexes=(t,), time_shift_s=TimeShiftedFromUTC_s
    )
    # or better:
     use_ranges, use_runs_in_used_range, runs_st, runs_lengths, data_indexes, time_shift_s = [
        USEranges__], USEruns_in_used_range, (l0index,), (l0rows + l0rows_filtered,), (t,), TimeShiftedFromUTC_s
    """
    # Runs' time ranges and indexes from log tables
    n_st_i = []
    for i, (r_st, r_n, tranges) in enumerate(zip(runs_st, runs_lengths, use_ranges)):
        i_log_use = i_ranges(r_st, tranges, time_shift_s - 10, t_units="ns")
        # next start:
        n_st_i.append([r_n[sl(i_log_use)], r_st[sl(i_log_use)], np.full(np.ediff1d(i_log_use).item(), i)])

    # device index, run' start time, run' end time, run' up end time (= next run start):
    n_st_j = np.vstack(n_st_i)
    # sort by run start time
    j_sort = np.argsort(n_st_j[1, :])

    # List of selected runs
    i_runs = [
        i
        for se in use_runs_in_used_range
        for i in (
            [se]
            if isinstance(se, int)
            else range(*[n_st_j.shape[1] if j is None else j + n_st_j.shape[1] if j < 0 else j for j in se])
        )
    ]
    # same effect expression: sum([[se] if isinstance(se, int) else
    # list(range(*[((i + n_st_j.shape[1]) if i < 0 else i) for i in se])) for se in use_runs_in_used_range])

    n_st_j_use = n_st_j[:, j_sort[i_runs]]
    # warning('zabor runs indexes selected: %s', repr(arange(n_st_j.shape[1])[j_sort[i_runs]]))
    j_use = n_st_j_use[-1, :]

    # Data runs indexes
    # - in raw data
    idata_st = np.hstack(
        [
            np.searchsorted(data_indexes[int(j.item(0))], starts)
            for starts, j in np.hsplit(n_st_j_use[1:, :], np.flatnonzero(np.diff(j_use)) + 1)
        ]
    )  # if i > 0 else n_st_j_use[1:, :].T
    idata_en = idata_st + n_st_j_use[0, :]

    # - in selected runs we will combine (except 1st = 0)
    idatasel_en = np.cumsum(n_st_j_use[0, :])
    idatasel_st = np.append(0, idatasel_en[:-1])
    out = np.column_stack([idatasel_st, idatasel_en, idata_st, idata_en, j_use])
    # warning('zabor_runs_edges() result has shape %s: %s', repr(out.shape), repr(out))
    return out


def dx_dy_dist_bearing(lon1, lat1, lon2, lat2):
    """
    Distance and bearing between two points
    :param lon1: degrees, 1st point "lon"-coordinate(s)
    :param lat1: degrees, 1st point "lat"-coordinate(s)
    :param lon2: degrees, 2nd point "lon"-coordinate(s)
    :param lat2: degrees, 2nd point "lat"-coordinate(s)
    :return: array with 4 columns:(s)
     - dx: m, distance along "lon" coord line
     - dy: m, distance along "lat" coord line
     - dist: m, distance between points
     - bearing: degrees, in the range ``[-180, 180]``
    """
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    # radius of the earth in m
    R = 6371000
    klon = np.cos((lat2 + lat1) / 2)
    dx = R * klon * dlon
    dy = R * dlat
    d = np.hypot(dx, dy)
    angle = np.arctan2(dx, dy)
    # or use atan2[(sin Δλ ⋅ cos φ₂), (cos φ₁ ⋅ sin φ₂ − sin φ₁ ⋅ cos φ₂ ⋅ cos Δλ)] from https://www.omnicalculator.com/other/azimuth
    return np.column_stack((dx, dy, d, np.degrees(angle)))


def skewness(data):
    n = len(data)
    mean_ = np.mean(data)
    std_ = np.std(data, ddof=1)  # Set ddof=1 for sample standard deviation
    third_moment = ((data - mean_) ** 3).sum() / n
    out = third_moment / std_**3
    return out


def kurtosis(data):
    """
    Excess kurtosis (where the kurtosis of the normal distribution is zero).
    If you want the Fisher kurtosis (which would be three for a normal distribution), you can simply remove the - 3
    """
    n = len(data)
    mean_ = np.mean(data)
    std_ = np.std(data, ddof=1)
    fourth_moment = ((data - mean_) ** 4).sum() / n
    out = fourth_moment / std_**4 - 3  # Subtract 3 for excess kurtosis
    return out
