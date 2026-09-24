"""Boolean-range and burst/CTD filtering utilities.

Note: Annotations not used as not supported in Veusz 3.2 (see package docstring).
"""

import numpy as np
import operator
from numpy.lib.stride_tricks import sliding_window_view
from typing import Optional
from .num import min_range


def bool2ranges(b_ok, min_range, min_range_bad=None, pressure=None):
    """
    Get changing edges ignoring short intervals between (set ``min_range``s 0 to not ignore), set:
    - ``min_range``     larger to del wider data,
    - ``min_range_bad`` larger to del wider spikes.
    :param b_ok:
    :param min_range:     min number of elements in intervals where b_ok is True
    :param min_range_bad: min number of elements in intervals where b_ok is False
    :return:
    """
    d_ok = np.diff(b_ok, prepend=False, append=False)
    edges = np.flatnonzero(d_ok != 0)
    n_rows = np.diff(edges)
    # Delete too short bad data intervals
    if pressure is None:
        b_del_bad_interval = n_rows[1::2] < (min_range_bad or min_range)
    else:
        dp = np.abs(np.diff(pressure[edges]))
        b_del_bad_interval = n_rows[1::2] + dp[1::2] < (min_range_bad or min_range)
    if b_del_bad_interval.any():
        edges = edges[np.hstack((True, ~np.repeat(b_del_bad_interval, 2), True))]
        n_rows = np.diff(edges)
    # Delete too short good data intervals
    if pressure is None:
        b_del_good_interval = n_rows[::2] < min_range
    else:
        dp = np.abs(np.diff(pressure[edges]))
        b_del_good_interval = n_rows[::2] - dp[::2] < min_range
    if b_del_good_interval.any():
        edges = edges[~np.repeat(b_del_good_interval, 2)]
    return edges


def ranges2bool(st_en, length):
    a = np.zeros(length, np.bool_)
    for se in np.int32(st_en):
        a[slice(*se)] = True
    return a


def put_nans(x, st_ends):
    """
    x: any dimensional array of size n
    st_ends: integer array (n, 2) of starts and ends
    return x copy with NaNs from st to end along last axis
    """
    xc = x.copy()
    for se in st_ends:
        xc[..., slice(*se)] = np.nan
    return xc


def put_in_nans(x, st_ends, x_len=None):
    if x_len is None:
        x_len = x.shape[1]
    elif x_len != x.shape[1] or st_ends[0, 0] != 0:
        xc = np.empty((x.shape[0], x_len)) + np.nan()
        xc[..., st_ends[0, 0] : x_len] = x
    else:
        xc = x.copy()
    for se in zip([0] + st_ends[:, 1].tolist(), st_ends[:, 0].tolist() + [x_len]):
        xc[..., slice(*se)] = np.nan
    return xc


def at_or_other(arr, index=0, other=0):
    """
    index: index of ``arr`` element to return it if ``arr`` is not empty/zero
    other: return value if ``arr`` is empty/zero

    Useful when, for example, arr is a result of flatnonzero() and we need 1st (or last) value of it, but if it is empty we replace it to ``other``
    """
    return arr[index] if arr.size else other


def in_ranges(arr, fun, st_ends, where_no_fun_out=None):
    """
    Return array having elements: fun(arr[start:end]) where start and end are elements of ``st_ends``
    fun: function(arr, other=0) if where_no_fun_out not None else function(arr)
    st_ends: int32
    where_no_fun_out: int32 array of st_ends length, int, or None. Set to not None to use as 2nd argument of fun.
    Note: if not None and start >= end then element will be assigned to ``where_no_fun_out`` (or its element if array)
    and fun() will not be executed.
    Example:
    # index of max dens in pres_range before imin_ddens
    vf.in_ranges(dens, nanargmax, st_ends)
    """
    if where_no_fun_out is None:
        where_no_fun_out = np.nan

        def fun_in(se):
            return fun(arr[slice(*se)])

    elif hasattr(where_no_fun_out, "__len__"):

        def fun_in(se, other):
            return fun(arr[slice(*se)], other=other)

        return np.int32(
            [fun_in(se, other) if operator.lt(*se) else other for se, other in zip(st_ends, where_no_fun_out)]
        )
    else:

        def fun_in(se):
            return fun(arr[slice(*se)], other=where_no_fun_out)

    return [fun_in(se) if operator.lt(*se) else where_no_fun_out for se in st_ends]


def i_before(pres, pres_range, st_ends):
    """
    Start index of ``pres_range`` in ``pres`` before "ends" in ``st_ends``
    :param pres:
    :param pres_range:
    :param st_ends:
    :return:
    """
    p_inv = -np.flip(pres)
    st_ends_inv = pres.size - np.fliplr(st_ends)
    i_st = pres.size - (
        np.flip(
            in_ranges(
                p_inv,
                lambda d, other: np.searchsorted(d, d[0] + pres_range),
                st_ends_inv,
                where_no_fun_out=pres.size,
            )
        )
        + st_ends_inv[:, 0]
    )
    return i_st


def bad_bot_by_diff(
    x: np.ndarray, fun, i_en, i_st=None, p_range=None, p: np.ndarray = None, speed: np.ndarray = 1
):
    """
    Identify and replace "bad" data segments in `x` based on a detection function `fun`,
    using pressure-based constraints (if provided) and velocity scaling (`speed`).

    This function locates intervals defined by `i_st` (start) and `i_en` (end), then
    searches within each interval for points where `fun(x)` returns True. If `p_range`
    and `p` are provided, the search window is adjusted to be within `[p[i_en] - p_range, p[i_en]]`.

    The detected "bad" regions are then replaced with NaNs.

    x : ndarray
        The signal array to filter (e.g., sensor readings).
    fun : Callable[[ndarray], ndarray]
        A function that takes a segment of `ediff1d(x, to_begin=0)/speed` and returns a boolean mask or
        indices indicating positions of "bad" data.
    i_en : ndarray
        End indices of intervals to analyze. Must be 1D.
    i_st : Optional[Union[int, ndarray]], default None
        Start indices of intervals. If None, defaults to:
        - `0` if `p` is not provided,
        - Otherwise, the first finite index in `p` followed by `i_en[:-1] + 1`.
        If an integer is given, it is used as a fixed offset from `i_en[:-1]`.
    p_range : Optional[float], default None
        If provided, defines the pressure range backward from `p[i_en]` to define
        the search window: `[p[i_en] - p_range, p[i_en]]`. Requires `p` to be provided.
    p : Optional[ndarray], default None
        Pressure (or coordinate) array corresponding to `x`. Required if `p_range` is set.
    speed : ndarray, default 1
        Velocity or scaling factor applied to differences in `x`. Should have length `len(x) - 1`.
        Used to normalize the difference signal before applying `fun`.

    :return: A copy of `x` with identified "bad" segments replaced by NaN.

    Original lambda call:
    (lambda st_ends: st_ends[:,0] + int32([searchsorted(_Pres[slice(*se)], p_max - 2) for se, p_max in zip(st_ends, fd2_Pmax)])(int32(column_stack((d04_ist_en[:,0], fd1_iPmax))) )
    """
    have_p = p is not None
    st_ends = np.int32(
        np.column_stack(
            (
                i_st
                if hasattr(i_st, "__len__")
                else np.append(
                    np.flatnonzero(np.isfinite(p))[0] if have_p else 0,
                    i_en[:-1] + (1 if i_st is None else i_st),
                ),
                i_en,
            )
        )
    )

    # Adjust search start points based on pressure range (if applicable)
    if have_p:
        st_ends[:, 0] = i_before(p, p_range, st_ends)

    # Search fun() points and replace starting search points with them
    st_ends[:, 0] += in_ranges(
        np.ediff1d(x, to_begin=0) / speed,
        lambda xr, other: at_or_other(np.flatnonzero(fun(xr)), 0, other=other),
        st_ends,
        where_no_fun_out=x.size,
    )
    return put_nans(x, st_ends)


def bad_top_by_diff(
    x: np.ndarray, fun, i_en, i_st=None, p_range=None, p: np.ndarray = None, speed: np.ndarray = 1
):
    """
    :param x: _description_
    :param fun: _description_
    :param i_st: _description_, defaults to None
    :param i_en: _description_

    :param p_range: _description_, defaults to None
    :param p: _description_, defaults to None
    :param speed: _description_, defaults to 1
    Example:
    # vf.bad_bot_by_diff(CTD_Sal_f, lambda x: (x<-0.1)| (x>5), CTDends, i_st=CTDstarts, p_range=1, p=CTD_Pres, speed=CTDspeedDown_MA)
    # lambda x: (x<-0.001)|(x>0.01)
    """
    x_len = x.size
    return np.flip(
        bad_bot_by_diff(
            np.flip(x),
            fun,
            i_en=x_len - i_st,
            i_st=x_len - i_en,
            p_range=p_range,
            p=-np.flip(p) if p is not None else None,
            speed=-np.flip(speed) if speed is not None else None,
        )
    )


def loop_filt(p, i_st: int = 1) -> np.ndarray:
    """
    Remove loops from CTD profile using global accumulate from anchor.

    Algorithm:
    1. Downward pass (anchor to end): keeps points strictly greater than all previous
    2. Upward pass (anchor to start): keeps points strictly less than all previous

    Anchor point itself is included only if it passes monotonicity checks

    :param p: sequence of depth values from CTD profile
    :param i_st: anchor index to start monotonic selection
    :return: Boolean mask indicating which points to keep (True = keep)

    Examples:
    >>> p = array([1, 2, 4, 3, 1, 5, 6, 7])
    >>> p[loop_filt(p, 3)]  # doctest: +ELLIPSIS
    Downward pass indexes: ...
    ...
    array([1, 2, 4, 5, 6, 7])
    >>> p[loop_filt(p, 7)]  # doctest: +ELLIPSIS
    Downward pass indexes: ...
    ...
    array([1, 5, 6, 7])

    """
    n = len(p)
    mask = np.zeros(n, dtype=np.bool)
    if i_st > 0:
        # Downward pass: anchor to end
        if i_st < n:
            p_down = p[i_st - 1 :]
            max_acc = np.maximum.accumulate(p_down)[:-1]
            mask[i_st:] = p_down[1:] > max_acc
            i_down = np.flatnonzero(mask[i_st:])
            p0down = p_down[i_down[0] + 1] if i_down.size else None
        else:
            p0down = None

        # Upward pass: anchor to start
        p_up = p[i_st::-1]
        # If there is a selected point down, we limit the anchor to it
        if p0down is not None:
            p_up[0] = np.fmax(p_up[0], p0down)
        min_acc = np.minimum.accumulate(p_up)[:-1]
        mask[i_st - 1 :: -1] = p_up[1:] < min_acc
    elif i_st < n:
        # Downward pass: anchor to end
        max_acc = np.maximum.accumulate(p)
        mask[1:] = p[1:] > max_acc[:-1]
        i_down = np.flatnonzero(mask)
        mask[0] = p[0] < p[i_down[0]] if i_down.size else True
    return mask


def filt_ctd_surface(
    c: np.ndarray,
    pres: np.ndarray,
    *,
    dt: Optional[float] = None,
    max_depth: float = 3.0,
    win: int = 7,
    k_mad: float = 5.0,
    k_d: float = 8.0,
) -> np.ndarray:
    """
    Boolean quality mask for removing air-bubble-contaminated salinity - **not tested**
    (or conductivity) measurements near the surface.


    :param max_depth: only samples with pres[i] ≤ max_depth are eligible for rejection.
    :param pres: pressure, used also to remove any data acquired before the (last) minimum pressure, i.e.
     good[i] = False for all i < argmin(pres)

    :param c: parameter to filter - use conductivity (preferred) if available else use salinity
    :param win: odd window to filter `c` by calculating local robust reference (level) for each eligible
    index i with a full window:
        median(c)_i = median{c_j | j ∈ [i−h, i+h]} - rolling median,
        MAD(c)_i = median{|c_j − median(c)_i| | j ∈ [i−h, i+h]} - rolling MAD,
        where h = (win−1)/2
        i = 0..N−1 index the samples.

    Reject sample if it satisfies either:
    1. Level-based spike condition (asymmetric):
    A sample i is considered contaminated if
        c_i < median(c)_i − k_mad · MAD(c)_i
    Only negative deviations are tested, reflecting the physical signature of air bubbles (conductivity loss).

    2. Dynamic spike (derivative) condition (if dt is provided):
        v_i < median(v)_i − k_d · MAD(v)_i,
    where
        v_i = (c_i − c_{i−1}) / dt - discrete time derivative
        median and MAD of v computed using the same rolling window
    This detects sharp negative transitions even for wide spikes.

    Notes
    -----
    - No assumption is made about monotonic pressure, cast direction, or existence of a continuous downcast.
    - No explicit wet/dry pressure threshold is used.
    - Spike length is not constrained: both short and long air events are rejected purely by robust statistics.
    """
    n = c.size
    good = np.ones(n, dtype=np.bool)
    i0 = int(np.argmin(pres))
    good[:i0] = False
    good &= pres <= max_depth
    if win % 2 == 0:
        raise ValueError("win must be odd")
    h = win // 2
    good[:h] = False
    good[-h:] = False
    xw = sliding_window_view(c, win)
    med = np.median(xw, axis=1)
    mad = np.median(np.abs(xw - med[:, None]), axis=1)
    mad[mad == 0] = np.nan
    idx = np.arange(h, n - h)
    level_spike = c[idx] < med - k_mad * mad
    if dt is not None:
        dxdt = np.diff(c, prepend=c[0]) / dt
        dw = sliding_window_view(dxdt, win)
        dmed = np.median(dw, axis=1)
        dmad = np.median(np.abs(dw - dmed[:, None]), axis=1)
        dmad[dmad == 0] = np.nan
        deriv_spike = dxdt[idx] < dmed - k_d * dmad
    else:
        deriv_spike = np.zeros_like(level_spike)
    bad = level_spike | deriv_spike
    good[idx[bad]] = False
    return good


def f_iBadBefore(arr, fun_bad, i_en, to_end=50):
    """
    to_end: int32
    """
    st_ends = np.int32(np.column_stack((i_en - to_end, i_en)))
    return (
        np.int32([at_or_other(np.flatnonzero(fun_bad(arr[slice(*se)])), 0, to_end) for se in st_ends])
        - to_end
    )


def bad_bot_by_diff_old(x, fun_bad, i_en=None, speed=1):
    """
    old variant: fBotNansDiff = lambda(x,fun_bad,i_en):
    fPutNans(x, f_iBadBefore(x, fun_bad, i_en)                    , i_en)
    fPutNans(x, f_iBadBefore(diff(x)/speed[:-1], funBad, i_en, 50), i_en)
    where f_iBadBefore(arr,funBad,i_en,to_end) = int32([append(flatnonzero(funBad(arr[int32(En-to_end):int32(En)])), to_end)[0] for En in i_en]) - to_end
    """
    return put_nans(x, f_iBadBefore(np.diff(x) / speed[:-1], fun_bad, i_en), i_en)
