import bisect
from collections.abc import Mapping, Sequence
from pathlib import PurePath
from typing import Any

import numpy as np
import pandas as pd
from numba import njit, typed
from scipy.ndimage import gaussian_filter1d

from ctd2odv.utils import log_ask, log_class

lf = log_class.styled_logger(__name__)


@njit
def numba_bisect_left(arr, x, lo, hi):
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit
def filter_ctd_pressure_loops(pressure: np.ndarray, density: np.ndarray) -> np.ndarray:
    """
    Numba-optimized version of the CTD loop filter that:
    1. Finds longest strictly increasing pressure subsequence
    2. Among equal-length options, selects sequence with highest densities at lower pressures
    3. Among those, removes minimal number of points
    """
    n = pressure.size
    if n == 0:
        return np.empty(0, dtype=np.int64)

    # Pre-allocate arrays for tracking subsequences
    parent = np.full(n, -1, dtype=np.int64)
    pressure_vals = np.empty(n, dtype=pressure.dtype)
    density_vals = np.empty(n, dtype=density.dtype)
    index_vals = np.empty(n, dtype=np.int64)
    length = 0

    for i in range(n):
        current_p = pressure[i]
        current_d = density[i]

        # Binary search for insertion point
        pos = numba_bisect_left(pressure_vals, current_p, 0, length)
        if pos > 0:
            parent[i] = index_vals[pos - 1]

        # Check if we can replace existing entry
        if pos < length:
            if current_p < pressure_vals[pos] or (
                current_p == pressure_vals[pos] and current_d > density_vals[pos]
            ):
                pressure_vals[pos] = current_p
                density_vals[pos] = current_d
                index_vals[pos] = i
        else:
            pressure_vals[length] = current_p
            density_vals[length] = current_d
            index_vals[length] = i
            length += 1

    # Reconstruct the sequence
    result = np.empty(length, dtype=np.int64)
    k = index_vals[length - 1]
    for i in range(length - 1, -1, -1):
        result[i] = k
        k = parent[k]

    return result



def filter_ctd_pressure_loops_nonumba(pressure: np.ndarray, density: np.ndarray) -> list[Any]:
    """
    Finds the longest subsequence where pressure is strictly increasing. Among all such
    subsequences of maximum length, selects the one with higher densities at lower pressures.
    :param pressure: Pressure values for the profile
    :param density: Density values for the profile
    :return: Indices of the longest subsequence
    Implementation details:
    Each element in smallest_end is a tuple (pressure, density, index)
    This list is maintained in increasing order of pressure. For the same pressure,
    the entry with higher density is kept to favor higher densities at the same pressure.
    """
    n = len(pressure)
    if n == 0:
        return []

    smallest_end = []
    parent = [-1] * n

    for i in range(n):
        current_p = pressure[i]
        current_d = density[i]

        # Binary search for the largest index where pressure < current_p
        left, right = 0, len(smallest_end)
        while left < right:
            mid = (left + right) // 2
            if smallest_end[mid][0] < current_p:
                left = mid + 1
            else:
                right = mid
        pos = left - 1

        if pos >= 0:
            parent[i] = smallest_end[pos][2]

        # Check if we can replace an existing element in smallest_end
        replace_pos = bisect.bisect_left([e[0] for e in smallest_end], current_p)
        if replace_pos < len(smallest_end):
            # Replace if current_p is smaller or same pressure but higher density
            if current_p < smallest_end[replace_pos][0] or (
                current_p == smallest_end[replace_pos][0] and current_d > smallest_end[replace_pos][1]
            ):
                smallest_end[replace_pos] = (current_p, current_d, i)
        else:
            smallest_end.append((current_p, current_d, i))

    # Reconstruct the longest subsequence
    if not smallest_end:
        return []
    result = []
    current_idx = smallest_end[-1][2]
    while current_idx != -1:
        result.append(current_idx)
        current_idx = parent[current_idx]
    result.reverse()
    return result


def filter_ctd_loops(pressure: np.ndarray, density: np.ndarray) -> list[Any]:
    """
    Finds the longest subsequence where pressure is strictly increasing and density is non-decreasing.
    Prioritizes lower pressure rows with higher density when possible.
    """
    n = len(pressure)
    parent = [-1] * n
    # longest subsequence found so far (having smallest end to subsequence of length)
    sm = []
    tails_pressures = []

    for elem in range(n):
        current_p = pressure[elem]
        current_d = density[elem]

        if not sm:
            sm.append(elem)
            tails_pressures.append(current_p)
            continue

        # Check if we can append to the end of the current longest subsequence
        last_elem = sm[-1]
        last_p = pressure[last_elem]
        last_d = density[last_elem]
        if current_p > last_p and current_d >= last_d:
            parent[elem] = last_elem
            sm.append(elem)
            tails_pressures.append(current_p)
            continue

        # Binary search to find the insertion point for current_p
        pos = bisect.bisect_left(tails_pressures, current_p)
        j = pos - 1

        # Search backwards for the first valid j where density[j] <= current_d
        found_j = -1
        while j >= 0:
            candidate_j = sm[j]
            if density[candidate_j] <= current_d:
                found_j = j
                break
            j -= 1

        if found_j != -1:
            new_length = found_j + 1
            parent[elem] = sm[found_j]

            if new_length < len(sm):
                existing_elem = sm[new_length]
                existing_p = pressure[existing_elem]
                existing_d = density[existing_elem]
                # Replace if current_p is smaller or same p and current_d is larger
                if (current_p < existing_p) or (current_p == existing_p and current_d > existing_d):
                    sm[new_length] = elem
                    tails_pressures[new_length] = current_p
            else:
                sm.append(elem)
                tails_pressures.append(current_p)
        else:
            # Check if replacing the first element is beneficial
            if sm:
                first_elem = sm[0]
                first_p = pressure[first_elem]
                first_d = density[first_elem]
                if (current_p < first_p) or (current_p == first_p and current_d > first_d):
                    sm[0] = elem
                    tails_pressures[0] = current_p
                    parent[elem] = -1

    # Reconstruct the resulting subsequence indices
    if not sm:
        return []
    result = []
    current = sm[-1]
    while current != -1:
        result.append(current)
        current = parent[current]
    result.reverse()
    return result


@njit
def longest_increasing_subsequence_i(seq: np.ndarray) -> list[Any]:
    """
    Finds the longest increasing subsequence in sequence using dynamic
    programming and binary search (per http://en.wikipedia.org/wiki/Longest_increasing_subsequence).
    :param seq: sequence of supported type for numba
    :return: subseq indexes of seq

    This is O(n log n) optimized_dynamic_programming_solution from
    https://stackoverflow.com/questions/2631726/how-to-determine-the-longest-increasing-subsequence-using-dynamic-programming/36836767#36836767
    """
    result = typed.List()  # np.float64
    l = len(seq)
    # if ~l:  # empty sequence of same type as input:
    #     return result  # NOT WORKS!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! HELP

    # Both of these lists hold the indices of elements in sequence and not the
    # elements themselves.

    # This list will always be sorted.
    smallest_end_to_subseq_of_length = typed.List()

    # This array goes along with sequence (not smallest_end_to_subseq_of_length).
    # Following the corresponding element in this array repeatedly will generate
    # the desired subsequence.
    parent = typed.List([-1] * l)  # -np.ones(l, np.int32)  # [None] * l

    for elem in range(l):
        # We're iterating through sequence in order, so if elem is bigger than the
        # end of longest current subsequence, we have a new longest increasing subsequence.
        if (
            len(smallest_end_to_subseq_of_length) == 0
            or seq[elem] > seq[smallest_end_to_subseq_of_length[-1]]
        ):
            # If we are adding the first element, it has no parent.  Otherwise, we
            # need to update the parent to be the previous biggest element.
            if len(smallest_end_to_subseq_of_length) > 0:
                parent[elem] = smallest_end_to_subseq_of_length[-1]
            smallest_end_to_subseq_of_length.append(elem)
        else:
            # If we can't make a longer subsequence, we might be able to make a
            # subsequence of equal size to one of our earlier subsequences with a
            # smaller ending number (which makes it easier to find a later number that
            # is increasing).
            # Thus, we look for the smallest element in
            # smallest_end_to_subsequence_of_length that is at least as big as elem
            # and replace it with elem.
            # This preserves correctness because if there is a subsequence of length n
            # that ends with a number smaller than elem, we could add elem on to the
            # end of that subsequence to get a subsequence of length n+1.
            location_to_replace = find_smallest_elem_as_big_as(seq, smallest_end_to_subseq_of_length, elem)
            smallest_end_to_subseq_of_length[location_to_replace] = elem
            # If we're replacing the first element, we don't need to update its parent
            # because a subsequence of length 1 has no parent.  Otherwise, its parent
            # is the subsequence one shorter, which we just added onto.
            if location_to_replace != 0:
                parent[elem] = smallest_end_to_subseq_of_length[location_to_replace - 1]

    # Generate the longest increasing subsequence by backtracking through parent.

    icur_parent = smallest_end_to_subseq_of_length[-1]

    if False:  # if need its values
        while icur_parent != -1:  # is not None:
            result.append(seq[icur_parent])
            icur_parent = parent[icur_parent]
    else:  # if need its indices
        while icur_parent != -1:
            result.append(icur_parent)
            icur_parent = parent[icur_parent]

    result.reverse()
    return result



def detect_edge_anomalies(
    profile: np.ndarray,
    pressure: np.ndarray,
    speed: np.ndarray,
    edge_type: str,
    pres_range: float,
    dz_exclude: float,
    thresh_limits: tuple[float, float],
) -> int:
    """
    Detect surface/bottom anomalies using robust gradient analysis.

    Args:
        profile: Density values (sigma0) for a single profile
        pressure: Pressure values for the profile
        speed: Smoothed vertical speed values
        edge_type: 'surface' or 'bottom'
        pres_range: Pressure window for analysis (meters)
        dz_exclude: Edge exclusion thickness (meters)
        thresh_limits: (min, max) allowable threshold bounds

    Returns:
        Cutoff index marking valid data boundary
    """
    is_bottom = edge_type == "bottom"
    ref_p = pressure[-1] if is_bottom else pressure[0]

    # Define valid analysis region (stable water column)
    valid_mask = pressure <= (ref_p - dz_exclude) if is_bottom else pressure >= (ref_p + dz_exclude)
    valid_profile = profile[valid_mask]

    if len(valid_profile) < 2:
        return len(profile) if is_bottom else 0

    # Calculate baseline gradients using MAD
    gradients = np.diff(valid_profile)
    med = np.median(gradients)
    mad = np.median(np.abs(gradients - med))

    # Calculate anomaly thresholds with safety limits
    if is_bottom:
        lower = np.clip(med - 3 * mad, *thresh_limits)
        upper = np.clip(med + 3 * mad, *thresh_limits)
    else:  # Surface - only check positive anomalies
        upper = np.clip(med + 3 * mad, *thresh_limits)
        lower = -np.inf  # No lower limit for surface

    # Find analysis window
    analysis_p = ref_p - pres_range if is_bottom else ref_p + pres_range
    idx = np.searchsorted(pressure, analysis_p, side="left" if is_bottom else "right")
    window = slice(idx, None) if is_bottom else slice(None, idx)

    # Calculate gradients in analysis window
    grad = np.diff(profile[window]) / speed[window][:-1]

    # Detect anomalies based on edge type
    if is_bottom:
        anomalies = np.flatnonzero((grad < lower) | (grad > upper))
    else:
        anomalies = np.flatnonzero(grad > upper)

    return (
        (idx + anomalies[0])
        if is_bottom and anomalies.any()
        else (anomalies[-1] + 1 if anomalies.any() else (len(profile) if is_bottom else 0))
    )


def process_ctd_profiles(
    df: pd.DataFrame,
    starts: np.ndarray,
    ends: np.ndarray,
    bottom_params: dict = None,
    surface_params: dict = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Process CTD profiles to remove sediment/surface artifacts with bidirectional bottom checks.

    Args:
        df: DataFrame with 'Pres' (pressure) and 'sigma0' (density)
        starts: Profile start indices
        ends: Profile end indices
        bottom_params: Dictionary containing bottom processing parameters:
            pres_range: 2.0, dz_exclude: 1.0, thresh_limits: (-0.5, 0.5)
        surface_params: Dictionary containing surface processing parameters:
            pres_range: 2.0, dz_exclude: 1.0, thresh_limits: (0.1, 0.5)

    Returns:
        Adjusted (new_starts, new_ends) indices marking valid profile boundaries
    """
    # Set default parameters
    bottom_params = bottom_params or {"pres_range": 2.0, "dz_exclude": 1.0, "thresh_limits": (-0.5, 0.5)}
    surface_params = surface_params or {"pres_range": 2.0, "dz_exclude": 1.0, "thresh_limits": (0.1, 0.5)}

    pres, sigma0 = df["Pres"].values, df["sigma0"].values
    time_sec = df.index.view(np.int64) // 1e9
    new_starts, new_ends = starts.copy(), ends.copy()

    for i, (start, end) in enumerate(zip(starts, ends)):
        slc = slice(start, end + 1)
        p_pres, p_sigma0 = pres[slc], sigma0[slc]

        # Calculate profile-specific descent speed
        dp = np.ediff1d(p_pres, to_begin=0)
        dt = np.ediff1d(time_sec[slc], to_begin=1)
        speed = gaussian_filter1d(np.divide(dp, dt, out=np.zeros_like(dp), where=dt != 0), 3)

        # Process both edges
        bottom_cut = detect_edge_anomalies(p_sigma0, p_pres, speed, "bottom", **bottom_params)
        surface_cut = detect_edge_anomalies(p_sigma0, p_pres, speed, "surface", **surface_params)

        # Update indices with boundary protection
        new_starts[i] = start + max(surface_cut, 0)
        new_ends[i] = start + min(bottom_cut, len(p_pres) - 1)

    return new_starts, new_ends


def get_non_decreasing_mask(arr: np.ndarray) -> np.ndarray:
    """
    Create a boolean mask for non-decreasing values in a 1D NumPy array,
    suitable for filtering CTD data with local inversions.

    arr: 1D input array
    Returns: Boolean mask where True indicates valid, non-decreasing values
    """
    # Calculate the cumulative maximum
    cum_max = np.maximum.accumulate(arr)
    # Create the mask: True where the value equals the cumulative maximum
    mask = arr == cum_max
    return mask


## actual function

def clean_ctd(
    df, min_dict: Mapping[str, float] | None = None, dens_filt_edges_m: Sequence[float] | None = [1, 1],
density_noise = 0.003, col_p = "Pressure (Decibar)", col_den = "Sigma (kg/m3)", dist_to_edge_where_to_del_all_from_last_dens_inversion=0) -> pd.DataFrame:
    """
    Чистка данных
    :param df: pandas DataFrame with columns `col_p` and `col_den`
    :param min_dict: {col_name: min_value} - минимальные значения для фильтрации
    :param dist_to_edge_where_to_del_all_from_last_dens_inversion: if != 0, and have density inversion at less distance to the edge, then delete data after this inversion.
    Caution! Use only if priority of deleting bad data is more important than keeping data at such distance
    :return: filtered df
    """
    # Отделить и оставить downcast
    i_max = df[col_p].to_numpy().argmax()
    df = df.iloc[:i_max]

    # Фильтрация по минимальным значениям, например, для удаления данных, полученных на воздухе
    if min_dict is not None:
        b_ok = None
        for col, param_min in min_dict.items():
            if param_min is not None:
                b_ok = (
                    df[col] > param_min if b_ok is None else b_ok & (df[col] > param_min)
                ) & df[col].notna()  # useful if bad values already was set to NaN (as in Castaway firmware)

        df = log_ask.del_bad_and_log(df, b_ok, "Out of limits filtering result")

    # Удаление строк с инверсиями давления
    b_ok = get_non_decreasing_mask(df[col_p].to_numpy())
    df = log_ask.del_bad_and_log(df, b_ok, "Pressure inversions deletion result")

    # Удаление оставшихся строк с инверсиями плотности у поверхности и дна при движении вниз
    if dens_filt_edges_m:
        b_ok = np.ones(len(df), dtype=bool)  # pd.Series(True, index=df.index)
        p = df[col_p].to_numpy()
        for i_st, inv in zip(np.searchsorted(p, dens_filt_edges_m), (True, False)):
            if inv:  # going from i_st to the top edge
                # (else if start from 0, then possible 1st higher density (dirty) samples
                # will erase next good data)
                sl = slice(i_st.item(), None, -1)
                vals = -df.loc[df.index[sl], col_den].to_numpy()
            else:
                sl = slice(i_st.item())
                vals = df.loc[df.index[sl], col_den].to_numpy()
            n = vals.size
            # Allow some density noise
            vals += np.linspace(start=0, stop=n * density_noise, num=n, endpoint=False)
            # mask values that decreases bigger than density_noise
            b_to_edge = get_non_decreasing_mask(vals)

            if dist_to_edge_where_to_del_all_from_last_dens_inversion:
                # Not believe that small number of data at edge after bad data is good
                try:
                    # Last bad data index (in direction to the edge):
                    i_last = np.flatnonzero(~b_to_edge)[-1].item()
                except IndexError:
                    pass  # ok, no bad data
                else:
                    # if distance to the edge is small, delete all data from last inversion to the edge
                    if abs(np.diff(*p[[i_last, -1]])) < dist_to_edge_where_to_del_all_from_last_dens_inversion:  # (n - i_last) < 0.5 * n: #?
                        b_to_edge[i_last:] = False

                    b_ok[sl] = b_to_edge
            else:
                b_ok[sl] = b_to_edge
        if any(~b_ok):
            pass  # debug
        df = log_ask.del_bad_and_log(df, b_ok, "Sigma inversions deletion result")
    return df


# todo: use these functions from h5toGrid\shared\hdf5_pandas\src\hdf5_pandas\csv2h5.py

def filter_nan_out_with_file_name_settings(
    d: pd.DataFrame, cfg: Mapping[str, Any], path_csv: PurePath, meta=None
) -> pd.DataFrame:
    """
    Apply general filtering and optional file-name-based column filtering.

    If `cfg['filter']['b_bad_cols_in_file_name']` is True, parses the file name for
    column names to set to NaN. The file name should contain a pattern like:
    `{separator}no_[up_|down_]{Name1[, Name2...]}`.

    Args:
        d: Input DataFrame (pandas or Dask)
        cfg: Configuration mapping, must contain 'filter' key
        path_csv: Path to the file, used to extract filtering instructions from the file name

    Returns:
        DataFrame with specified columns set to NaN based on file name instructions
    Filtering Expression Rules:
        - Separators: `;`, `(`, `)`, `[`, `]` (can be around the expression)
        - Column name separators: `-`, `,`, or space
        - Special case: 'Ox' is treated as 'O2' and 'O2ppm'
        - Optional prefixes: 'up_' or 'down_' to filter only ascending/descending pressure rows
    """
    # General filtering
    d = filter_nan_out(d, cfg["filter"])

    # File-name-based filtering
    if cfg["filter"].get("b_bad_cols_in_file_name"):
        cols_bad_direction = _parse_bad_columns_and_direction_from_filename(path_csv.stem, d.columns)
        if cols_bad_direction:
            d = _apply_column_filter(d, cols_bad_direction, meta=meta)
    return d


def _parse_bad_columns_and_direction_from_filename(stem: str, columns: list[str]) -> Mapping[str, str | None]:
    """
    Extract column names and direction instruction from file name.
    """
    # Split by the pattern that identifies filtering instructions
    splitted_str = re.split(r"[-_,;\(\[]no_", stem)
    if len(splitted_str) < 2:
        return {}  # No filtering instructions found

    # Extract the last part and clean it from trailing separators
    cols_str = re.split(r"[;\)\]]", splitted_str[-1])[0]
    # Parse column names
    cols_with_prefix = re.split(r"[-,\s]+", cols_str)

    # Check for direction prefixes for each column
    bad_cols = {}
    for col in cols_with_prefix:
        for dir_prefix in ("up_", "down_"):
            if col.startswith(dir_prefix):
                direction = dir_prefix[:-1]
                col = col[len(dir_prefix) :]
                bad_cols[col] = direction
                break
        else:
            bad_cols[col] = None

    # Handle special column cases
    if "Ox" in bad_cols:
        bad_cols["O2"] = bad_cols["O2ppm"] = bad_cols["Ox"]
        del bad_cols["Ox"]

    if "Sal" in bad_cols:
        bad_cols["Cond"] = bad_cols["Sal"]

    # Validate against actual columns
    bad_cols_checked = set(columns).intersection(bad_cols)

    # Log warnings for unmatched columns
    unmatched = set(bad_cols).difference(bad_cols_checked)
    if unmatched:
        lf.warning("Not found columns to set bad: {}", unmatched)

    return {k: v for k, v in bad_cols.items() if k in bad_cols_checked}
