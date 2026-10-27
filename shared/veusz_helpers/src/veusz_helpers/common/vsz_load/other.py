"""Other instrument loaders: CTD profile, GMX500, ADV stub.

Note: bare Veusz builtins are rewritten to ``ctx.*`` (:mod:`vsz_ctx` bridge).
"""
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import vsz_ctx as ctx

l = logging.getLogger(__name__)


def veusz_load_adv_vector(
    file: Path,
    time_range,
    time_shift_s=0,
    fun_get_time_ranges: Callable[[tuple[np.ndarray]], np.ndarray] | None = None,
    db=None,
    **kwargs,
):
    """
    Loads ADV Vector data from text *.dat and *.sen files.
    Examples (speed units: m/s, dir: degrees):
    .dat:
    1     1    0.602    0.110   -0.017    55    54    51    2.1    1.7    0.4    14    12     5   0.000     0     0  0
    .sen:
    10 15 2026 16 27 23 00000000 00100010  15.4 1498.5 348.2   4.5  -4.2  13.41     0  0
    :param file: data file
    :param time_range: Not implemented: any 2-element sequence convertible to datetime64 array in displaying zone. For example ['2020-08-19T21:59:22', '2020-08-20T06:05:04']
    :param time_shift_s: Not implemented: shift in seconds You'll add to loaded time to display data, here used to set input range correctly
    :param db: Not implemented, path to hdf5 data with 'navigation' and CTD data tables
    :return: (time_range_raw, time, a1d, icol):
    - time_range_raw: loaded time range in displaying zone
    """
    if any(np.isfinite(time_range)) or fun_get_time_ranges:
        # Need limiting of data loading to Veusz
        if fun_get_time_ranges:
            raise NotImplementedError("Limiting of data loading to Veusz")  # todo
            # b_ok = fun_get_time_ranges(
            #     *a1d[:, [icol[col] for col in fun_get_time_ranges.__code__.co_varnames]].T
            # )
            # edges = vf.bool2ranges(b_ok, min_range, min_range_del)
            # try:
            #     time_ranges = time[edges]
            # except IndexError:
            #     time_ranges = np.append(time[edges[edges < time.size]], time[-1] + np.timedelta64(1, "s"))

            # print(
            #     "Time ranges of data found:",
            #     ", ".join([f"{st} - {en}" for st, en in zip(time_ranges[::2], time_ranges[1::2])]),
            # )
            # time_range_raw = time_ranges[[0, -1]]
        else:
            time_ranges = []
    else:
        time_ranges = []
    # Get data to Veusz allowing to save vsz without copying data

    ctx.ImportFile(
        file.with_suffix(".dat"),  # "../230825@ADV.dat",
        ",Ens(float),u(float),v(float),Vz(float),Int1(float),Int2(float),Int3(float),SNR1(float),SNR2(float),SNR3(float),Corr1(float),Corr2(float),Corr3(float),P(float),,,",
        encoding="ascii",
        ignoretext=True,
        linked=True,
        prefix="_",
        suffix="__",
    )
    ctx.ImportFile(
        file.with_suffix(".sen"),  # "../230825@ADV.sen",
        "mm(text) dd(text) yyyy(text) HH(number) MM(number) SS(number) ErrorC StatusC Power SoundV Heading Pitch Roll Temp__,,",
        encoding="ascii",
        ignoretext=True,
        linked=True,
        prefix="_",
    )

    return (time_ranges,)
