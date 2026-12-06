# !/usr/bin/env python

# from hdf5_pandas.csv_specific_proc import deg_min_float_as_text2deg

"""
Author:  Andrey Korzh <korzh@n_extmail.ru>
Purpose: load CTD data from hdf5 PyTables store, calc Sal / find runs
Created: 18.10.2016
Updated: 15:07.2019
"""

import logging
from collections.abc import Mapping, MutableMapping, Sequence
from datetime import datetime, timedelta
from os import path as os_path
from pathlib import Path, PurePath
from sys import stdout as sys_stdout
from typing import Any

import numpy as np
import pandas as pd
from utils.errors import Ex_nothing_done
from utils.log_init import LoggingStyleAdapter, init_logging

if __debug__:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
import gsw
from utils.filters import inearestsorted, rep2mean

# my
from utils.init import (
    FakeContextIfOpen,
    cfg_from_args,
    dir_create_if_need,
    init_file_names,
    my_argparser_common_part,
    set_field_if_no,
    this_prog_basename,
)
from utils.time import timezone_view

from hdf5_pandas import h5
from hdf5_pandas.csv2h5 import set_filter_drop_rows

date_format_ISO9115 = "%Y-%m-%dT%H:%M:%S"  # for Obninsk
lf = LoggingStyleAdapter(logging.getLogger(__name__))

if __name__ == "__main__":
    l = None  # see main(): l = init_logging('', cfg['program']['log'], cfg['program']['verbose'])
else:
    l = logging.getLogger(__name__)
version = "0.0.1"


# noinspection PyUnresolvedReferences
def my_argparser():
    """
    Configuration parser
    - add here common options for different inputs
    - add help strings for them
    :return p: configargparse object of parameters
    All p arguments are of type str (default for add_argument...), because of
    custom postprocessing based of args names in ini2dict
    """

    p = my_argparser_common_part(
        {
            "description": f"csv2h5 version {version}"
            + """
----------------------------
Extract data from Pandas HDF5 store*.h5 files,
process it and save HDF5/CSV
----------------------------"""
        },
        version,
    )

    # , 'default_config_files': [os_path.join(os_path.dirname(__file__), name) for name in
    #                            ('ctd_calc.ini', 'ctd_calc.json')]

    # Configuration sections
    s = p.add_argument_group("in", "all about input files")
    s.add(
        "--db_path",
        default=".",  # nargs=?,
        help="path to pytables hdf5 store to load data. May use patterns in Unix shell style",
    )
    s.add(
        "--tables_list",
        help="table name in hdf5 store to read data. If not specified then will be generated on base of path of input files",
    )
    s.add(
        "--tables_log",
        help='table name in hdf5 store to read data intervals. If not specified then will be "{}/logFiles" where {} will be replaced by current data table name',
    )
    s.add(
        "--table_nav",
        default="navigation",
        help='table name in hdf5 store to add data from it to log table when in "find runs" mode. Use empty strng to not add',
    )
    s.add(
        "--dt_from_utc_hours",
        default="0",
        help='add this correction to loading datetime data. Can use other suffixes instead of "hours"',
    )
    s.add(
        "--b_incremental_update",
        default="True",
        help='exclude processing of files with same name and which time change is not bigger than recorded in database (only prints ">" if detected). If finds updated version of same file then deletes all data which corresponds old file and after it brfore procesing of next files',
    )
    s.add(
        "--b_temp_on_its90",
        default="True",
        help='When calc CTD parameters treat Temp have red on ITS-90 scale. (i.e. same as "temp90")',
    )
    s.add("--path_coef", help="path to file with coefficients. Used for processing of Neil Brown CTD data")
    s.add("--lat_float", help="Latitude used to calc SA if no such data column")
    s.add("--lon_float", help="Longitude used to calc SA if no such data column")

    s = p.add_argument_group("out", "all about output files")
    # info_default_path = "[in] path from *.ini"
    s.add("--out.db_path", help="hdf5 store file path")
    s.add(
        "--out.tables_list",
        help="table name in hdf5 store to write data. If not specified then it is same as input tables_list (only new subtable will created here), else it will be generated on base of path of input files",
    )
    s.add(
        "--out.tables_log_list",
        help='table name in hdf5 store to save intervals. If contains "logRuns" then runs will be found first',
    )
    s.add("--path_csv", help="path to output directory of csv file(s)")
    s.add("--data_columns_list", help="list of columns names used in output csv file(s)")
    s.add("--b_insert_separator", default="True", help="insert NaNs row in table after each file data end")
    s.add("--b_remove_duplicates", default="False", help="Set True if you see warnings about")
    s.add(
        "--text_date_format",
        default="%Y-%m-%d %H:%M:%S.%f",
        help="Format of date column in csv files. Can use float or string representations",
    )

    s = p.add_argument_group("extract_runs", "program behavior")
    s.add(
        "--cols_list",
        default="Pres",
        help='column for extract_runs (other common variant besides default is "Depth")',
    )
    s.add("--dt_between_min_minutes", default="1", help="")
    s.add("--min_dp", default="20", help="")
    s.add("--min_samples", default="200", help="100 use small value (10) for binned (averaged) samples")
    s.add(
        "--b_keep_minmax_of_bad_files",
        default="False",
        help="keep 1 min before max and max of separated parts of data where movements insufficient to be runs",
    )
    s.add("--b_save_images", default="True", help="to review split result")

    s = p.add_argument_group("filter", "filter all data based on min/max of parameters")
    s.add(
        "--min_dict",
        help='List with items in  "key:value" format. Sets to NaN data of ``key`` columns if it is below ``value``',
    )
    s.add(
        "--max_dict",
        help='List with items in  "key:value" format. Sets to NaN data of ``key`` columns if it is above ``value``',
    )

    s = p.add_argument_group("program", "program behavior")
    s.add(
        "--return",
        default="<end>",  # nargs=1,
        choices=["<cfg_from_args>", "<gen_names_and_log>", "<end>"],
        help="<cfg_from_args>: returns cfg based on input args only and exit, <gen_names_and_log>: execute init_input_cols() and also returns fun_proc_loaded function... - see main()",
    )
    return p


def extractRuns(P: np.ndarray, cfg_extract_runs: Mapping[str, Any]) -> tuple[list[int], list[int]]:
    """
        Extract runs based on length and amplitude of intervals with sign of gradient(P)
        :param P: z coordinate - negative is below surface
        :param cfg_extract_runs: dict with fields:
            min_samples
            min_dp
        :return: [imin,imax]
        todo: replace with one based on famous line simplification algorithm
    #                          min_samples
    #surface -----------------|-|----+---------------
    #          x     x         x     |
    #           x   x x       x x    |min_dp
    #            x x   x     x   x   |
    #             x     x    x    x  |
    #                    x   x     x-+
    #                     x  x      x x
    #                      xx        x
    #result separation:
    #          0>>>>>>>>>>>><<<>>>>>0%%%%%%%%%%%%%%%%+
    #positions: |imin(1)  |imax(1)
    #                          |imin(2)
    #                               |imax(2)
    """
    min_samples = (
        np.array(cfg_extract_runs["min_samples"])
        if (cfg_extract_runs.get("min_samples"))
        else 0
    )
    min_dp = (
        np.array(cfg_extract_runs["min_dp"])
        if (cfg_extract_runs.get("min_dp"))
        else 0
    )

    dP = np.ediff1d(P, to_end=-np.diff(P[-2:]))  # add opposite extremum to end
    bok = dP < 0  # direction is "down" (if negative pressure)

    # Extrema + edges
    bex = np.ediff1d(bok.view(np.int8), to_begin=True).view(np.bool_)
    pex = P[bex]
    iex = np.flatnonzero(bex)
    # n_ex= len(iex)
    bt = bok[bex]  # True if it is a top extremum
    bl = ~bt  # bot (low) extrema

    # if __debug__ and cfg_extract_runs['path_image'].endswith('155551.png'):
    #     print('stop')

    # Removing bad extremes
    n_ok = len(iex)
    if __debug__:
        fig = None
        # b_plot_started = False
    while True:
        # bbad - mask of candidates to remove from extrema
        if min_samples:
            # length samples of each up/down interval:
            s = np.ediff1d(iex, to_end=0)
            # find intervals with insufficient number of samples:

            # if np.size(min_samples) > 1: bok = s > min_samples[np.int64(bl)] else: ?

            bok = s > min_samples
        else:
            bok = np.ones_like(bt)
        if min_dp:
            # height of each up/down interval:
            s = np.abs(np.ediff1d(pex, to_end=0))
            # find intervals with insufficient height:

            # if np.size(min_dp) > 1:    bok &= s > min_dp[np.int64(bl)] else: ? # down

            bok &= s > min_dp

        bok2 = np.zeros_like(bt)

        # Terminal extrema:
        bok2[bt] = np.ediff1d(pex[bt], to_end=1) < 0  # next highland lower, last is not terminal
        # (not save low highland near end)
        bok2[bl] = np.ediff1d(pex[bl], to_end=1) > 0  # next lowland higher, last is terminal

        # Deleting extrema only if not terminal:
        bok |= bok2  # print(repr(np.vstack((bt, bok, bok2, iex, np.int64(pex))).T))
        bbad = ~bok
        # Deleting not terminal opposite extrema near deleted extrema:
        # near:
        b_near = np.logical_or(np.hstack((False, bbad[:-1])), np.hstack((bbad[1:], False)))
        bbad |= np.logical_and(b_near, ~bok)

        bok = ~bbad
        bt = bt[bok]
        iex = iex[bok]
        if bt.size <= 1:
            lf.warning(
                "no good extrema in run{}",
                (": " + cfg_extract_runs["path_image"]) if "path_image" in cfg_extract_runs else "",
            )
            bl = ~bt
            break
        else:
            pex = pex[bok]

            # Deleting smaller adjacent extrema of one type
            bbad = np.ediff1d(bt.view(np.int8), to_begin=-1, to_end=-1) == 0  # False ... False
            ist_en = np.flatnonzero(np.ediff1d(bbad.view(np.int8))).reshape((-1, 2))
            ist_en[:, 1] += 1
            ist = ist_en[:, 0]
            max_min = lambda a, bmax: np.argmax(a) if bmax else np.argmin(a)
            iok = [st + max_min(pex[slice(*st_en)], b) for st, st_en, b in zip(ist, ist_en, bt[ist])]
            bbad = bbad[:-1] | bbad[1:]
            bbad[iok] = False  # print(repr(np.vstack((bt, bbad, pex)).T))

            assert np.all(~bl[bok][~bbad] == bt[~bbad])
            bok = ~bbad
            bt = bt[bok]
            bl = ~bt
            pex = pex[bok]
            iex = iex[bok]

        n_ok_cur = bok.size
        if n_ok_cur == n_ok:  # must decrease to continue
            if __debug__ and cfg_extract_runs.get("b_save_images"):  # result should be logged:
                if fig is None:
                    fig = plt.figure(111)
                    # b_plot_started = True
                plt.cla()  # plt.hold(False) get AttributeError on TkAgg backend
                plt.plot(P, color="c", alpha=0.5)  # '.',
                # plt.hold(True)
                # plt.plot(iex[bt&~bbad], P[iex[bt&~bbad]], 'og', alpha=0.5)
                # plt.plot(iex[bl&~bbad], P[iex[bl&~bbad]], '+r', alpha=0.5)
                plt.plot(iex[bt], P[iex[bt]], "og", alpha=0.5)
                plt.plot(iex[bl], P[iex[bl]], "+r", alpha=0.5)
                if "path_image" in cfg_extract_runs:
                    plt.savefig(cfg_extract_runs["path_image"])
                plt.close("all")

            break
        else:
            n_ok = n_ok_cur  # save

    return (iex[bt].tolist(), iex[bl].tolist())  # imin, imax


def CTDrunsExtract(P: np.ndarray, dnT: np.ndarray, cfg_extract_runs: dict[str, Any]) -> np.ndarray:
    """
    Find profiles ("mainas"). Uses extractRuns()
    :param P: Pressure/Depth
    :param dnT: Time
    :param cfg_extract_runs: settings dict with fields:
    - dt_between_min or dt_hole_max: split runs where dt between adjacent samples bigger (dt_hole_max
    priority)
    - min_dp
    - min_samples
    - b_do - if it is set to False interpret all data as one run
    - b_keep_minmax_of_bad_files, optional - keep 1 min before max and max of separated parts of data where
    movements insufficient to be runs
    :return: iminmax: 2D numpy array np.int64([[minimums], [maximums]])
    """
    # not do only if b_do is set to False
    if ("do" not in cfg_extract_runs) or cfg_extract_runs["b_do"]:
        P = np.abs(rep2mean(P))
        if "dt_hole_max" not in cfg_extract_runs:
            cfg_extract_runs["dt_hole_max"] = cfg_extract_runs["dt_between_min"]
        dt64_hole_max = np.timedelta64(cfg_extract_runs["dt_hole_max"], "ns")
        # time_holes= np.flatnonzero(np.ediff1d(dnT, dt64_hole_max, dt64_hole_max) >= dt64_hole_max) #bug in numpy
        time_holes = np.hstack((0, np.flatnonzero(np.diff(dnT) >= dt64_hole_max), len(dnT)))
        imin = []
        imax = []
        i_keep_bad_runs = []
        for ist, ien in zip(time_holes[:-1], time_holes[1:]):
            se = slice(ist, ien)
            if (ien - ist) < cfg_extract_runs["min_samples"]:
                continue

            if (P[se].max() - P[se].min()) < cfg_extract_runs["min_dp"]:
                if cfg_extract_runs.get("b_keep_minmax_of_bad_files"):
                    i_keep_bad_runs.append(len(imax))
                    _ia_rel = int(P[se].argmax())
                    _ib_rel = int(P[se].argmin())
                    _lo, _hi = sorted((_ia_rel, _ib_rel))
                    if _hi > _lo:
                        imax.append(_hi + ist)
                        imin.append(_lo + ist)
                    else:
                        imax.append(ien - 1)
                        imin.append(ist)
            else:
                if "path_images" in cfg_extract_runs:
                    cfg_extract_runs["path_image"] = (
                        os_path.join(
                            cfg_extract_runs["path_images"],
                            "extract_runs{:%y%m%d_%H%M%S}".format(
                                np.datetime64(dnT[ist], "s").astype(datetime)
                            ),
                        )
                        + ".png"
                    )
                [it, il] = extractRuns(-P[se], cfg_extract_runs)
                # Detect whether extractRuns found no good extrema (empty result on
                # either side) BEFORE any length-equalisation adds synthetic entries
                # that would mask this condition.
                _no_good_extrema = not (it and il)
                # Correct `extractRuns` result for `min`s and `max`s be alternating,
                # make 1st `min` be less than 1st `max` (only when good extrema exist):
                if it and il and not _no_good_extrema:
                    if il[0] < it[0]:
                        del il[0]
                # make length of min and max be equal (only when good extrema exist):
                if not _no_good_extrema:
                    if len(it) > len(il):
                        del it[-1]
                        il.append(ien - ist - 1)
                    elif len(it) < len(il):
                        if it and it[0] > il[0]:
                            del il[0]
                        else:
                            it.append(ien - ist - 1)
                # If extractRuns found no good extrema but the user asked to keep
                # min/max of bad files, keep a single min->max run for this segment.
                if _no_good_extrema and cfg_extract_runs.get("b_keep_minmax_of_bad_files"):
                    i_keep_bad_runs.append(len(imax))
                    lf.debug(
                        "keeping min->max because b_keep_minmax_of_bad_files is True%s",
                        (": " + cfg_extract_runs["path_image"]) if "path_image" in cfg_extract_runs else "",
                    )
                    _ia_rel = int(P[se].argmax())
                    _ib_rel = int(P[se].argmin())
                    _lo, _hi = sorted((_ia_rel, _ib_rel))
                    if _hi > _lo:
                        it = [_lo]
                        il = [_hi]
                    else:
                        it = [0]
                        il = [ien - ist - 1]
                imin.extend([i + ist for i in it])
                imax.extend([i + ist for i in il])
        # Fallback for short/bad files when no runs were found but the user asked
        # to keep min/max of bad files: create a single run from the whole file.
        if not imin and cfg_extract_runs.get("b_keep_minmax_of_bad_files") and len(P) >= 2:
            _ia = int(np.argmax(P))
            _ib = int(np.argmin(P))
            _lo, _hi = sorted((_ia, _ib))
            if _hi > _lo:
                imin.append(_lo)
                imax.append(_hi)
            else:
                imin.append(0)
                imax.append(len(P) - 1)
            i_keep_bad_runs.append(len(imin) - 1)
        # Filter run down intervals:
        if len(imin):
            iminmax = np.vstack((imin, imax))
            bok = np.logical_and(
                np.diff(iminmax, 1, 0) >= cfg_extract_runs["min_samples"],
                np.diff(P[iminmax], 1, 0) >= cfg_extract_runs["min_dp"],
            ).flatten()
            bok[i_keep_bad_runs] = True
            if ~np.all(bok):
                iminmax = iminmax[:, bok]
        else:
            lf.warning("no runs!")
            return np.int64([[], []])
        # N= min(len(imax), len(imin))
        # iminMax = [imin, imax]
    else:
        # N= 0
        iminmax = np.int64([[0], [len(P)]])

    # # make mask with ends set to -1
    # b_maina = np.zeros(len(P), 'int8')
    # for k in range(N):
    #     b_maina[imin[k]:imax[k]] = 1
    # b_maina[imax] = -1

    # Runs.PMax= P(imax)
    return iminmax  # , b_maina


# %% Functions to prepare cycle ###################################################
def load_coef(cfg):
    """
    Load old sonde configuration in cfg['for']
    :param cfg:
    :return:
    """
    set_field_if_no(cfg, "for", {})
    cfg["for"]["k_names"], cfg["for"]["kk"] = np.loadtxt(
        cfg["in"]["path_coef"], dtype=[("name", "S10"), ("k", "4<f4")], skiprows=1, unpack=True
    )  # k0	k1*x      	k2*x^2     	k3*x^3	CKO
    cfg["for"]["kk"] = np.fliplr(cfg["for"]["kk"])


# %% Functions for execute in cycle ################################################
# - output will be saved
def process_brown(df_raw, cfg: Mapping[str, Any]):
    """
    Calc physical values from codes
    :param df_raw:
    :param cfg:
    :return: pandas dataframe
    # todo: use signs. For now our data haven't negative values and it is noise if signs!=0. Check: df_raw.signs[df_raw.signs!=0]
    """
    Val = {}
    if b"Pres" in cfg["for"]["k_names"] and "Pres" not in df_raw.columns:
        df_raw = df_raw.rename(columns={"P": "Pres"})

    for nameb in np.intersect1d(np.array(df_raw.columns, "S10"), cfg["for"]["k_names"]):
        name = nameb.decode("ascii")
        Val[name] = np.polyval(cfg["for"]["kk"][nameb == cfg["for"]["k_names"]].flat, df_raw[name])

    # Practical Salinity PSS-78
    Val["Sal"] = gsw.SP_from_C(Val["Cond"], Val["Temp"], Val["Pres"])
    df = pd.DataFrame(Val, columns=cfg["out"]["data_columns"], index=df_raw.index)

    # import seawater as sw
    # T90conv = lambda t68: t68/1.00024
    # Val['sigma0'] sw.pden(s, T90conv(t), p=0) - 1000
    return df


def get_last_finite_index(arr_slice, i_default=0):
    finite_indices = np.flatnonzero(np.isfinite(arr_slice))
    return finite_indices[-1] if len(finite_indices) > 0 else i_default


def bad_bot_filter(
    df_raw,
    imin: np.ndarray,
    imax: np.ndarray,
    min_ddens_per_dv=-0.2,
    pres_range=1,
    speed_smooth_sigma=3,
    cfg=None,
):
    """
    Deletes bad values near bottom of profile
    :param df_raw:
    :param imin:
    :param imax:
    :param min_ddens_per_dv:
    :param pres_range:
    :param speed_smooth_sigma:
    :param cfg:
    :return:
    """
    import sys

    drive_d = "D:" if sys.platform == "win32" else "/mnt/D"  # to run on my Linux/Windows systems both
    scripts_path = Path(drive_d + "Work/Python/AB_SIO_RAS/h5toGrid/shared/veusz_helpers")
    sys.path.append(str(Path(scripts_path).parent.resolve()))
    try:
        import vsz_func as vf
    except ImportError:  # path in h5toGrid monorepo:
        from veusz_helpers.common import vsz_func as vf

    def bad_bot_by_diff(
        pres: np.ndarray,
        dens: np.ndarray,
        imin: np.ndarray,
        imax: np.ndarray,
        speed_down: np.ndarray = None,
        min_ddens_per_dv=-0.2,
        pres_range=1,
        time: np.ndarray = None,
        speed_smooth_sigma=3,
    ):
        """
        Exclude data from near bottom of runs

        Functionality is copied from C:/Work/Python/AB_SIO_RAS/h5toGrid/shared/veusz_helpers, which used in
        zabor.vsz files:
        ```
        bad_bot_by_diff(x, fun, i_en, i_st=None, dp_en=None, p=None, speed=1)
        CTD_SigmaTh_fbot = vf.bad_bot_by_diff(
            CTD_SigmaTh, lambda dxPerdv: dxPerdv < -0.2, CTDends,
            i_st=CTDstarts, dp_en=1, p=CTD_Pres, speed=CTDspeedDown_MA
        )
        ```
        :param pres: pressure
        :param dens: density
        :param imin: indexes of runs starts (surface)
        :param imax: indexes of runs ends (bottom)
        :param speed_down: speed = ∆p/∆time - if provided then time and std_smooth_sigma will not be used
        :param min_ddens_per_dv:
        :param pres_range: parameter specifies search range: from pres = pres(imax) - pres_range to pres(imax)
        :param time: time, specify to calculate speed_down if latter is not provided
        :param speed_smooth_sigma: optional gaussian smooth parameter to smooth calculated speed_down if it is not provided
        :return: imax shifted before 1st bad value found in pres_range
        """

        if speed_down is None:
            from scipy.ndimage import gaussian_filter1d
            from utils.filters import rep2mean

            speed_down_not_filt = np.append(np.ediff1d(pres) / np.ediff1d(time), 0)
            # filter big values:
            speed_down = rep2mean(speed_down_not_filt, speed_down_not_filt < 5)
            if speed_smooth_sigma:
                speed_down = gaussian_filter1d(speed_down, speed_smooth_sigma)
            # negative or near 0 speed_down where dens increases is probably due to speed_down is bad, replacing:
            bad = (speed_down < 0.001) | (np.ediff1d(dens, 0) > 0)
            # not use rep2mean(speed_down, ok) - not replaces all near 0 values, for example as in [1,0,-1]
            speed_down[bad] = 0.005  # to find 1st ddens < min_ddens_per_dv*speed, default -0.2*0.005 = -0.001

        i_en = imax + 1  # slice end to include end of run
        dens_filt = vf.bad_bot_by_diff(
            dens,
            lambda dx_per_dv: dx_per_dv < min_ddens_per_dv,
            i_en,
            i_st=imin,
            p_range=pres_range,
            p=pres,
            speed=speed_down,
        )
        return dens_filt

    def imax_dens_near_bot(
        pres: np.ndarray, dens: np.ndarray, imin: np.ndarray, imax: np.ndarray, pres_range=1
    ):
        # Max dens criteria
        st_ends = np.column_stack((imin, imax + 1))
        i_st = vf.i_before(pres, pres_range, st_ends)
        # index of max dens in pres_range before imin_ddens
        st_ends[:, 0] = i_st
        try:  # imax_dens
            return i_st + vf.in_ranges(dens, np.nanargmax, st_ends)
        except ValueError:
            return i_st

    if "sigma0" in df_raw.columns:
        sigma0 = df_raw["sigma0"]
    else:
        t90 = (
            df_raw["Temp90"]
            if "Temp90" in df_raw.columns
            else (
                df_raw["Temp"]
                if cfg["in"].get("b_temp_on_its90")
                else gsw.conversions.t90_from_t68(df_raw["Temp"])
            )
        )
        sa = gsw.SA_from_SP(df_raw["Sal"].values, df_raw["Pres"].values, lon=16.7, lat=55.2)
        sigma0 = gsw.sigma0(sa, gsw.CT_from_t(sa, t90.values, df_raw["Pres"].values))

    dens_filt = bad_bot_by_diff(
        df_raw["Pres"].values,
        sigma0,
        imin,
        imax,  # speed_down=None,
        min_ddens_per_dv=-0.2,
        pres_range=1,
        time=(lambda x: x - x[0])(df_raw.index.to_numpy(np.int64)) / 1e9,
        speed_smooth_sigma=3,
    )  # df_raw.index.to_numpy(np.int64) equal to df_raw.index.to_numpy('M8[ns]').astype(np.int64)

    imin_ddens = imin + [get_last_finite_index(dens_filt[slice(*ise)]) for ise in zip(imin, imax + 1)]

    imax_dens = imax_dens_near_bot(df_raw["Pres"].values, dens_filt, imin, imax, pres_range=1)

    imax_new = np.fmin(imin_ddens, imax_dens)  # imax_dens always less, but can be NaN
    di = imax - imax_new
    if any(di):
        lf.info("Bottom values filtered(sigma0): {}", di if len(di) > 1 else di.sum())
        imax = imax_new
    return imax


def log_runs(
    df_raw: pd.DataFrame, cfg: Mapping[str, Any], log: MutableMapping[str, Any] | None = None
) -> pd.DataFrame:
    """
    Changes ``log``
    :param df_raw: DataFrame of parameters (data)
    :param cfg: dict with fields:
    - extract_runs:
    - `in` dict
    -
    :param log: here result is saved in fields:
    - 'Date0', 'DateEnd', 'rows', 'rows_filtered', 'fileName', 'fileChangeTime', and df_raw column names
    :return: empty DataFrame (for compatibility)
    """
    # Ensure log is the live cfg["out"]["log"] (not a stale reference).
    log = cfg["out"]["log"]
    log = cfg["out"]["log"]  # always use live cfg log
    imin, imax = CTDrunsExtract(
        df_raw[cfg["extract_runs"]["cols"][0]].values, df_raw.index.values, cfg["extract_runs"]
    )
    if not len(imin):
        # Prevent stale rows/Date0 from a previous file leaking into the log
        # when this file produced no runs.
        if isinstance(log, MutableMapping):
            log.pop("rows", None)
            log.pop("rows_filtered", None)
            log.pop("Date0", None)
            log.pop("DateEnd", None)
        cfg["out"]["log"] = log
        return pd.DataFrame(data=None, columns=df_raw.columns, index=df_raw.index[[]]), log  # empty dataframe

    imax = bad_bot_filter(
        df_raw, imin, imax, min_ddens_per_dv=-0.2, pres_range=1, speed_smooth_sigma=3, cfg=cfg
    )

    if log is None:
        lf.debug("not updating log")
        log = {"fileName": None, "fileChangeTime": None}
    else:
        # Do not reuse any per-run metadata from a previous file/run; it leaks stale
        # values (e.g. fileName_st) into the next record.
        for _k in ("rows", "rows_filtered", "Date0", "DateEnd", "fileName_st"):
            log.pop(_k, None)

    # Set Date0/DateEnd up front so they survive even if get_runs_parameters fails.
    log["Date0"] = timezone_view(df_raw.index[imin], cfg["in"].get("dt_from_utc", timedelta(0)))
    log["DateEnd"] = timezone_view(df_raw.index[imax], cfg["in"].get("dt_from_utc", timedelta(0)))
    log.update(
        {  # pd.DataFrame(, index=log_update['_st'].index).rename_axis('Date0')
            "rows": imax - imin,
            "rows_filtered": np.append(imin[1:], len(df_raw))
            - imax,  # rows between runs down. old: imin - np.append(0, imax[:-1])
            "fileName": [os_path.basename(cfg["in"]["file_stem"])] * len(imin),
            "fileChangeTime": [cfg["in"]["fileChangeTime"]] * len(imin),
        }
    )

    log.update(
        get_runs_parameters(
            df_raw,
            df_raw.index[imin],
            df_raw.index[imax],
            cols_good_data=cfg["extract_runs"]["cols"],
            add_tables_cols={
                cfg["in"]["table_nav"]: ("Lat", "Lon", "DepEcho", "Speed", "Course"),
                cfg["in"]["tables_log"].format(cfg["in"]["tables"][0]): ["fileName_st"],
            },
            dt_search_tolerances=[
                cfg["out"].get("dt_search_nav_tolerance", timedelta(minutes=2)),
                timedelta(hours=2),
            ],
            **{k: cfg["in"].get(k) for k in ["dt_from_utc", "db", "db_path"]},
        )
    )
    # Ensure Date0/DateEnd/rows are populated even if get_runs_parameters
    # failed to set them (e.g. nav table lookup raised).
    if log.get("Date0") is None and len(imin):
        log["Date0"] = timezone_view(df_raw.index[imin], cfg["in"].get("dt_from_utc", timedelta(0)))
    if log.get("DateEnd") is None and len(imax):
        log["DateEnd"] = timezone_view(df_raw.index[imax], cfg["in"].get("dt_from_utc", timedelta(0)))
    if log.get("rows") is None and len(imin):
        log["rows"] = imax - imin
    cfg["out"]["log"] = log
    l.info("updating log with %d row%s...", imin.size, "s" if imin.size > 1 else "")

    # list means save only log but not data
    lf.debug("runs lengths, initial filtered counts: {rows}, {rows_filtered}".format_map(log))

    # isinstance(cfg_out['log']['rows'], int) and
    # log.update(**dict([(i[0], i[1].values) for st_en in zip(
    #     *(dfNpoints.iloc[sl].add_suffix(sfx).items() for sfx, sl in (
    #         ('_st', slice(0, len(log_update['_st']))),
    #         ('_en', slice(len(log_update['_st']), len(dfNpoints)))
    #     )
    # )) for i in st_en]))

    # log.update(
    #     Date0=timezone_view(df_raw.index[imin], cfg['in']['dt_from_utc']),
    #     DateEnd=timezone_view(df_raw.index[imax], cfg['in']['dt_from_utc']),
    #     fileName=[os_path.basename(cfg['in']['file_stem'])]*len(imin),
    #     fileChangeTime=[cfg['in']['fileChangeTime']]*len(imin),
    #     rows=imax - imin,                            #rows down
    #     rows_filtered=imin - np.append(0, imax[:-1]) #rows up from previous down (or start)
    # )
    # adding nothing to main table:
    return pd.DataFrame(data=None, columns=df_raw.columns, index=df_raw.index[[]]), log  # empty dataframe
    # df_raw.ix[[]] gets random error - bug in pandas


def get_runs_parameters(
    df_raw,
    times_min,
    times_max,
    cols_good_data: str | Sequence[str] | None,
    dt_from_utc: timedelta = timedelta(0),
    db=None,
    db_path=None,
    add_tables_cols: Mapping[str | None, Sequence[str]] = None,
    dt_search_tolerances=timedelta(minutes=2),
) -> Mapping[str, Any]:
    """

    :param df_raw:
    :param times_min:
    :param times_max:
    :param cols_good_data: cols of essential data that must be good (depth)
    :param dt_from_utc:
    :param db:
    :param db_path:
    :param add_tables_cols: {table: cols}: tables names to add starting and ending data from corresponding
    columns. Not adds '_en' fields for `cols` items that ends with '_st',
    Usually 1st element is 'navigation' table to find data absent in df_raw.
    Note: tries to find only positive vals (?)
    :param dt_check: sequence of tolerance values for each table or single value
    :return: log
    """

    log = {}
    log_update = {}  # {_st: DataFrame, _en: DataFrame} - dataframes of parameters for imin and imax

    for times_lim, suffix, log_time_col, i_search in (
        (times_min, "_st", "Date0", 0),
        (times_max, "_en", "DateEnd", -1),
    ):
        log_update[suffix] = df_raw.asof(times_lim, subset=cols_good_data)  # rows of last good data
        log[log_time_col] = timezone_view(log_update[suffix].index, dt_from_utc)

        # Search for nearest good values if have bad parameter p
        for p, *isnan in log_update[suffix].isna().T.itertuples(name=None):
            if i_search == -1:
                log_update[suffix].loc[isnan, p] = df_raw[p].asof(times_max[isnan])
            else:
                # "asof()"-alternative for 1st notna: take 1st good element in each interval
                for time_nan, time_min, time_max in zip(times_lim[isnan], times_min[isnan], times_max[isnan]):
                    s_search = df_raw.loc[time_min:time_max, p]
                    try:
                        log_update[suffix].at[time_nan, p] = s_search[s_search.notna()].iat[
                            0
                        ]  # same as .at[s_search.first_valid_index()]
                    except IndexError:
                        l.warning('no good values for parameter "%s" in run started %s', p, time_nan)
                        continue
        log_update[suffix] = log_update[suffix].add_suffix(suffix)

    log.update(
        {
            **dict(
                [  # flatten pairs # pd.DataFrame(, index=log_update['_st'].index).rename_axis('Date0')
                    (k, v.values)
                    for st_en in zip(log_update["_st"].items(), log_update["_en"].items())
                    for k, v in st_en
                ]
            )
        }
    )

    for (table_add, cols_add_), dt_search_tolerance in zip(
        add_tables_cols.items(),
        _ if isinstance(_ := dt_search_tolerances, Sequence) else [_] * len(add_tables_cols),
    ):
        if not table_add:
            continue
        cols_add = []
        cols_need_st_only = []
        b_all_st_only = True
        for col in cols_add_:
            # if not isinstance(col, str):
            #     # todo: allow funcs in cols of add_tables_cols: {table: cols} instead just names
            #     # to call them after loading when assinging to log: log[name] = func(col data)?
            #     ...
            if col.endswith("_st"):  # need start only
                col = col[: -len("_st")]
                cols_need_st_only.append(col)
            else:
                b_all_st_only = False
            cols_add.append(col)

        time_points = log_update["_st"].index
        if not b_all_st_only:
            time_points = time_points.append(log_update["_en"].index)

        try:
            with FakeContextIfOpen(lambda f: pd.HDFStore(f, mode="r"), db_path, db) as store:
                df_add, dt = h5.load_points(
                    store,
                    table_add,
                    columns=cols_add,
                    time_points=time_points,
                    dt_check_tolerance=dt_search_tolerance,  # warns if'l found far from query
                    to_edge=max(timedelta(hours=2), dt_search_tolerance),  # amount of data to query DB
                )
                # {:0.0f}s'.format(dt_search_tolerance.total_seconds())

                if not any(df_add.columns.difference(df_raw.columns)):
                    continue  # todo: only if close data exist

                # Replacing all NaNs with nearest data in each column
                isnan = df_add.isna()
                for col in df_add.columns[isnan.any(axis=0)]:
                    # Load column from same table again: now all data from our range
                    # todo: replace findilng only positive vals with NaN filtering
                    try:
                        df_add_col = store.select(
                            table_add,
                            where="index>='{}' & index<='{}' & {} > 0".format(
                                *(time_points + np.array(dt_search_tolerance, "m8[s]") * [-1, 1]), col
                            ),
                            columns=[col],
                        )
                    except ValueError:  # pandas can get NameError: name 'DepEcho' is not defined
                        continue
                    try:
                        vals = df_add_col[col].values
                        vals = vals[inearestsorted(df_add_col.index, time_points[isnan[col]])]
                    except IndexError:
                        continue  # not found
                    if vals.any():
                        df_add.loc[isnan[col], col] = vals
        except Exception:
            l.exception("Error -> Can not add nav data. Continue...")
            return log  # todo: check if log items not expanded
        # df_add['nearestNav'] = dt.astype('m8[s]').view(np.int64)
        _ = (
            ("_st", df_add.iloc[: len(log_update["_st"])]),
            ("_en", df_add.iloc[len(log_update["_st"]) : len(df_add)]),
        )
        df_edges_items_list = [df_edge.add_suffix(suffix).items() for suffix, df_edge in _]
        for st_en in zip(*df_edges_items_list):
            for name, series in st_en:
                # If have from data table already => update needed elements only
                if name in log:
                    b_need = np.isnan(log.get(name))
                    if b_need.any():
                        b_have = np.isfinite(series.values)
                        # from loaded nav in points
                        b_use = b_need & b_have
                        if b_use.any():
                            log[name][b_use] = series.values[b_use]
                        # # from all nav (not loaded)
                        # b_need &= ~b_have
                        #
                        # if b_need.any():
                        #     # load range to search nearest good val. for specified fields and tolerance
                        #     df = cfg['in']['db'].select(cfg['in']['table_add'], where=query_range_pattern.format(st_en.index), columns=name)

                        # df_add = h5select(  # for current parameter's name
                        #     cfg['in']['db'], cfg['in']['table_add'],
                        #     columns=name,
                        #     query_range_lims=st_en
                        #     time_points=log_update['_st'].index.append(log_update['_en'].index),
                        #     dt_check_tolerance=dt_search_tolerance
                        #     )
                    continue
                # else:
                #     b_need = np.isnan(series.values)
                #     for

                # Else update all elements at once
                if not series.empty:
                    log[name] = series.values
    return log


def coord_data_col_ensure(df: pd.DataFrame, log_row, cfg=None):
    for coord in ["Lat", "Lon"]:
        if coord in df.columns:
            ok = df[coord].notna()
            if any(ok):
                df[coord].interpolate(method="time", inplace=True)
                continue
        else:
            params_to_calc = set(cfg["out"]["data_columns"]).difference(df.columns)
            if "Lat" in params_to_calc:
                add_nav_params(df, cfg)
                break
        # Not found coord in existed data => Try copy from log_row's start coordinate
        for col in [coord, f"{coord}_st"]:
            try:
                df[coord] = getattr(log_row, col)
                break
            except AttributeError:
                continue
        else:
            l.warning("No nav %s in log table", coord)


def add_ctd_params(df_in: MutableMapping[str, Sequence], cfg: Mapping[str, Any], lon=16.7, lat=55.2):
    """
    Calculate parameters specified in cfg['out']['data_columns'], that could be:
    - 'sigma0', 'depth', 'soundV', 'SA' from existed columns
    :param df_in: DataFrame with columns:
    - 'Pres', 'Temp90' or 'Temp', and may be others:
    - 'Lat', 'Lon': to use instead cfg['in']['lat'] and lat and -//- lon
    :param cfg: dict with fields:
        ['out']['data_columns'] - list of columns in output dataframe
        ['in'].['b_temp_on_its90'] - optional
    :param lat:  # 54.8707   # least priority values
    :param lon:  # 19.3212
    :return: DataFrame with only columns specified in cfg['out']['data_columns']
    """
    ctd = df_in
    params_to_calc = set(cfg["out"]["data_columns"]).difference(ctd.columns)

    if "Depth" in ctd.columns:
        # This sorts by "Depth" (need?)
        ctd, params_to_calc = add_adcp_params(ctd, params_to_calc)  # shoud add (Ve,Vn)/(Vabs,Vdir) if needed
    if not any(params_to_calc):
        return ctd[cfg["out"]["data_columns"]]

    params_coord_needed_for = params_to_calc.intersection(
        (
            "depth",
            "sigma0",
            "SA",
            "soundV",
        )
    )  # need for all cols?
    if any(params_coord_needed_for):
        # todo: load from nav:
        if np.any(ctd.get("Lat")):
            lat = ctd["Lat"]
            lon = ctd["Lon"]
        else:
            if "lat" in cfg["in"]:
                lat = cfg["in"]["lat"]
                lon = cfg["in"]["lon"]
            else:
                print(
                    "Calc",
                    "/".join(params_coord_needed_for),
                    f"using MANUAL INPUTTED coordinates: lat={lat}, lon={lon}",
                )

    pd_chained_assignment, pd.options.mode.chained_assignment = pd.options.mode.chained_assignment, None
    if "Temp90" not in ctd.columns:  # if isinstance(ctd, pd.DataFrame)
        if cfg["in"].get("b_temp_on_its90", True):
            ctd["Temp90"] = ctd["Temp"]
        else:
            ctd["Temp90"] = gsw.conversions.t90_from_t68(df_in["Temp"])
    if "Sal" not in ctd.columns:
        ctd["Sal"] = gsw.SP_from_C(ctd["Cond"], ctd["Temp90"], ctd["Pres"])
    try:
        ctd["SA"] = gsw.SA_from_SP(
            ctd["Sal"], ctd["Pres"], lat=lat, lon=lon
        )  # or Sstar_from_SP() for Baltic where SA=S*
    except (
        NotImplementedError
    ):  # Cannot apply ufunc <ufunc 'sa_from_sp'> to mixed DataFrame and Series inputs
        ctd["SA"] = gsw.SA_from_SP(ctd["Sal"].values, ctd["Pres"].values, lat=lat, lon=lon)
    # Val['Sal'] = gsw.SP_from_C(Val['Cond'], Val['Temp'], Val['P'])
    if "soundV" in params_to_calc:
        ctd["soundV"] = gsw.sound_speed_t_exact(ctd["SA"], ctd["Temp90"], ctd["Pres"])

    if "depth" in params_to_calc:
        ctd["depth"] = np.abs(
            gsw.z_from_p(np.abs(ctd["Pres"].to_numpy()), lat)
        )  # to_numpy() works against NotImplementedError: Cannot apply ufunc <ufunc 'z_from_p'> to mixed DataFrame and Series inputs.
    if "sigma0" in params_to_calc:
        CT = gsw.CT_from_t(ctd["SA"], ctd["Temp90"], ctd["Pres"])
        ctd["sigma0"] = gsw.sigma0(ctd["SA"], CT)
        # ctd = pd.DataFrame(ctd, columns=cfg['out']['data_columns'], index=df_in.index)
    if "Lat" in params_to_calc and "Lat" not in ctd.columns:
        ctd["Lat"] = lat
        ctd["Lon"] = lon

    pd.options.mode.chained_assignment = pd_chained_assignment

    return ctd[cfg["out"]["data_columns"]]


def add_nav_params(df: MutableMapping[str, Sequence], cfg: Mapping[str, Any]):
    from utils.filters import inearestsorted_around

    tbl_name = cfg["in"]["table_nav"]
    params_to_calc = set(cfg["out"]["data_columns"]).difference(df.columns)
    cols_add = params_to_calc.intersection(("Lat", "Lon", "DepEcho", "Speed", "Course"))
    # todo check/correct Course interpolation
    time_points = df.index
    tol = cfg["out"].get("dt_search_nav_tolerance", timedelta(minutes=2))
    n_found = 0
    with FakeContextIfOpen(
        lambda f: pd.HDFStore(f, mode="r"), cfg["in"]["db_path"], cfg["in"]["db"]
    ) as store:
        for tol_use in [tol, tol * 2]:
            df_index_range, i0, i_queried = h5.coords(
                store,
                tbl_name,
                time_points[np.ediff1d(time_points.view(np.int64), to_end=1) != 0],
                (time_points[:: len(time_points) - 1] if len(time_points) > 1 else time_points[0])
                + np.array([-tol_use, tol_use], "m8")
                if tol_use
                else None,
                # query_range_pattern_default
            )
            n_found = df_index_range.size
            if n_found:  # if n_found > 1 - better
                break
            else:
                l.warning(
                    f"{tbl_name} data not found! -> Decreasing tolearance ({tol}) x2 to try search again..."
                )

        i_queried = inearestsorted_around(df_index_range, time_points) + i0

        df_nav = h5.sel_interpolate(
            i_queried, store, tbl_name, columns=cols_add, time_points=time_points, method="pchip"
        )  # 'linear' 'time'
        # df_out = pd.concat([df, df_nav], axis=1)
        # Same as above implicetly:
        df[df_nav.columns] = df_nav

        # df_nav, dt = h5.load_points(
        #     store, tbl_name, columns=cols_add, time_points=time_points,
        #     dt_check_tolerance=tol
        # )

        # qstr = "index>='{}' & index<='{}'".format(
        # navp_d['indexs'][0], navp_d['time_poss_max'])
        # nav = cfg['in']['db'].select(tbl_name, qstr, columns=['DepEcho', 'Lat', 'Lon'])

        # df_add_col, dt_col = h5select(
        #         cfg['in']['db'], cfg['in']['table_add'],
        #         columns=[col],
        #         query_range_lims=time_points[[0,-1]],
        #         time_points=time_points[isnan[col]],
        #         query_range_pattern = f"index>=Timestamp('{{}}') & index<=Timestamp('{{}}') & {col} > 0 ",
        #         dt_check_tolerance=dt_search_tolerance
        #         )

        # df.join(df_nav, how='left', inplace=True)
        # df_nav_unique = df_nav.groupby(df_nav.index).first()
        # df_out = df.join(df_nav, how='left')  # df.merge on dup index will give cross product


def add_adcp_params(df: MutableMapping[str, Sequence], params_to_calc: Sequence[str]):
    # b_have_u = 'u' in df
    # da_np = da if isinstance(df.get('u' if b_have_u else 'Vabs'), da.Array) else np
    if "u" in params_to_calc or "Ve" in params_to_calc:
        import sys

        drive_d = "D:" if sys.platform == "win32" else "/mnt/D"  # to run on my Linux/Windows systems both
        for path in [
            "/Work/Python/AB_SIO_RAS/h5toGrid/shared/veusz_helpers",
            "/Work/_Python3/And0K/tcm/tcm",
        ]:
            scripts_path = Path(drive_d + path)
            sys.path.append(str(Path(scripts_path).parent.resolve()))

        from tcm.tcm.incl_h5clc_hy import polar2dekart

        df[["v", "u"]] = pd.concat(polar2dekart(df["Vabs"], df["Vdir"]), axis=1)
        cols_priority = ["Depth", "Vabs", "Vdir", "u", "v"]
        params_to_calc = set(params_to_calc).difference(cols_priority[1:] + ["Ve", "Vn"])
        return df[
            [c for c in cols_priority if c in df.columns] + [c for c in df.columns if c not in cols_priority]
        ], params_to_calc

    return df.sort_values(by=["Depth"]).sort_index(), params_to_calc


##################################################################################
def main(new_arg=None):
    """

    :param new_arg: returns cfg if new_arg=='<cfg_from_args>' but it will be None if argument
     argv[1:] == '-h' or '-v' passed to this code
    argv[1] is cfgFile. It was used with cfg files:
        'csv2h5_nav_supervisor.ini'
        'csv2h5_IdrRedas.ini'
        'csv2h5_Idronaut.ini'
    :return:
    """

    global l
    cfg = cfg_from_args(my_argparser(), new_arg)
    if not cfg or not cfg["program"].get("return"):
        print("Can not initialise")
        return cfg
    elif cfg["program"]["return"] == "<cfg_from_args>":  # to help testing
        return cfg

    l = init_logging("", cfg["program"]["log"], cfg["program"]["verbose"])
    print("\n", this_prog_basename(__file__), end=" started. ")
    try:
        cfg["in"]["paths"], cfg["in"]["nfiles"], cfg["in"]["path"] = init_file_names(
            **{**cfg["in"], "path": cfg["in"]["db_path"]}, b_interact=cfg["program"]["b_interact"]
        )
        set_field_if_no(
            cfg["in"], "tables_log", "{}/logFiles"
        )  # will be filled by each table from cfg['in']['tables']
        cfg["in"]["query"] = h5.time_range_query(**cfg["in"])
        set_field_if_no(cfg["out"], "db_path", cfg["in"]["db_path"])
        # cfg['out'] = init_file_names(cfg['out'], , path_field='db_path')
    except Ex_nothing_done as e:
        print(e.message)
        return ()

    # args = parser.parse_args()
    # args.verbose= args.verbose[0]
    # try:
    #     cfg= ini2dict(args.cfgFile)
    #     cfg['in']['cfgFile']= args.cfgFile
    # except IOError as e:
    #     print('\n==> '.join([a for a in e.args if isinstance(a,str)])) #e.message
    #     raise(e)
    # Open text log
    if "log" in cfg["program"].keys():
        dir_create_if_need(os_path.dirname(cfg["program"]["log"]))
        flog = open(cfg["program"]["log"], "a+", encoding="cp1251")

    cfg["out"]["log"] = {"fileName": None, "fileChangeTime": None}

    # Prepare saving to csv
    if "file_names_add_fun" in cfg["out"]:
        file_names_add = eval(compile(cfg["out"]["file_names_add_fun"], "", "eval"))
    else:
        file_names_add = lambda i: ".csv"  # f'_{i}.csv'

    # Prepare data for output store and open it
    if cfg["out"]["tables"] == ["None"]:
        # will not write new data table and its log
        cfg["out"]["tables"] = None
        # for _runs cfg will be redefined (this only None case that have sense?):
        # cfg['out']['tables_log'] = None

    h5.out_init(cfg["out"], **cfg["in"])
    # store, df_log_old = h5.temp_open(**cfg['out'])

    cfg_fileN = os_path.splitext(cfg["in"]["cfgFile"])[0]
    out_tables_log = cfg["out"].get("tables_log")
    if cfg_fileN.endswith("_runs") or (bool(out_tables_log) and "logRuns" in out_tables_log[0]):
        # Will calculate only after filter  # todo: calculate derived parameters before were they are bad
        # (or replace all of them if any bad?)
        func_before_cycle = lambda x: None
        func_before_filter = lambda df, log_row, cfg: df
        # Update cfg["out"]["log"] by `get_runs_parameters()` internally:
        func_after_filter = lambda df, cfg: log_runs(df, cfg, cfg["out"]["log"])
        # this table will be added:
        cfg["out"]["tables_log"] = [(cfg["out"]["tables"] or cfg["in"]["tables"])[0] + "/logRuns"]
        cfg["out"]["b_log_ready"] = (
            True  # to not update time range in h5.append() from data having only metadata
        )

        # Settings to not affect main data table and switch off not compatible options:
        cfg["out"]["tables"] = []
        cfg["out"]["b_incremental_update"] = (
            False  # todo: If False check it: need delete all previous result of ctd_calc() or set min_time > its last log time. True not implemented?
        )
        cfg["program"]["b_log_display"] = False  # can not display multiple rows log
        if "b_save_images" in cfg["extract_runs"]:
            cfg["extract_runs"]["path_images"] = cfg["out"]["db_path"].with_name("_subproduct")
            dir_create_if_need(cfg["extract_runs"]["path_images"])
    else:
        if "brown" in cfg_fileN.lower():
            func_before_cycle = load_coef
            if "Lat" in cfg["in"]:
                func_before_filter = lambda *args, **kwargs: add_ctd_params(
                    process_brown(*args, **kwargs), kwargs["cfg"]
                )
            else:
                func_before_filter = process_brown
        else:
            func_before_cycle = lambda x: None

            def ctd_coord_and_params(df: pd.DataFrame, log_row, cfg):
                coord_data_col_ensure(df, log_row, cfg)
                return add_ctd_params(df, cfg)

            func_before_filter = ctd_coord_and_params
        func_after_filter = lambda df, cfg: df  # nothing after filter

    func_before_cycle(cfg)  # prepare: usually assign data to cfg['for']
    if cfg["out"].get("path_csv"):
        dir_create_if_need(cfg["out"]["path_csv"])

    # #########################################
    # Open input store to load data and cycle through input table log records
    df_log_old, cfg["out"]["db"], cfg["out"]["b_incremental_update"] = h5.temp_open(**cfg["out"])
    b_out_db_is_different = (
        cfg["out"]["db"] is not None and cfg["out"]["temp_db_path"] != cfg["in"]["db_path"]
    )
    iSt = 1
    with FakeContextIfOpen(
        lambda f: pd.HDFStore(f, mode="r"),
        cfg["in"]["db_path"],
        None if b_out_db_is_different else cfg["out"]["db"],
    ) as cfg["in"]["db"]:  # not opens ['in']['db'] if already opened to write
        # Cycle for each table
        for tbl in cfg["in"]["tables"]:
            if False:  # Show table info
                nodes = sorted(cfg["out"]["db"].root.__members__)  # , key=number_key
                print(nodes)
            print(tbl, end=". ")

            df_log = cfg["in"]["db"].select(
                cfg["in"]["tables_log"].format(tbl) or tbl, where=cfg["in"]["query"]
            )
            if True:  # try:
                if "log" in cfg["program"].keys():
                    nRows = df_log.rows.size
                    flog.writelines(
                        datetime.now().strftime("\n\n%d.%m.%Y %H:%M:%S> processed ")
                        + f"{nRows} row"
                        + ("s:" if nRows > 1 else ":")
                    )
                # Cycle for each row in log
                for i_row, r in enumerate(df_log.itertuples(), start=iSt):  # name=None
                    print(".", end="")
                    sys_stdout.flush()

                    path_raw = PurePath(r.fileName)  # row file name which is source of data we will load
                    # Reset per-file log metadata to avoid stale values from previous files
                    # (e.g. Date0/rows) leaking into no-run or bad-run records.
                    cfg["out"]["log"] = {"fileName": path_raw.name, "fileChangeTime": r.fileChangeTime}

                    # Save current state (for exmple to can extract date in subprogram)
                    cfg["in"]["file_stem"] = cfg["out"]["log"]["fileName"]
                    cfg["in"]["fileChangeTime"] = cfg["out"]["log"]["fileChangeTime"]

                    if cfg["in"]["b_incremental_update"]:
                        b_stored_newer, b_stored_dups = h5.del_obsolete(
                            cfg["out"], cfg["out"]["log"], df_log_old
                        )
                        if b_stored_newer:
                            continue
                        if b_stored_dups:
                            cfg["out"]["b_remove_duplicates"] = True
                    print(f"{i_row}. {path_raw.name}", end=": ")

                    # Load data from tbl
                    qstr = h5.query_range_pattern_default.format(r.Index, r.DateEnd)
                    df_raw = cfg["in"]["db"].select(tbl, qstr)
                    cols = df_raw.columns.tolist()

                    # Add useful metadata from current row Lat/Lon+ existed metadata values if no Lat/Lon cols
                    # in `df_raw`: Lat/Lon - to cfg['in'], with suffix st/en - to cfg["out"]["log"]
                    if "Lat" not in cols:
                        if "Lat_en" in df_log.columns:
                            cfg["in"]["lat"] = np.nanmean((r.Lat_st, r.Lat_en))
                            cfg["in"]["lon"] = np.nanmean((r.Lon_st, r.Lon_en))
                            for k in ["Lat_st", "Lat_en", "Lon_st", "Lon_en"]:
                                cfg["out"]["log"][k] = getattr(r, k)
                        elif "Lat" in df_log.columns:
                            cfg["in"]["lat"] = r.Lat
                            cfg["in"]["lon"] = r.Lon
                        if "Station" in df_log.columns:  # to copy to runs_log:
                            cfg["out"]["log"]["Station"] = r.Station

                    df = func_before_filter(df_raw, log_row=r, cfg=cfg)

                    if df.size:  # if size == 0 we save only log but not data
                        # filter, updates cfg['out']['log']['rows']
                        df, _ = set_filter_drop_rows(df, cfg["filter"], cfg["out"]["log"])
                    if "rows" not in cfg["out"]["log"]:
                        l.warning("no data!")
                        continue
                    elif isinstance(cfg["out"]["log"]["rows"], int):
                        print("filtered out {rows_filtered}, remains {rows}".format_map(cfg["out"]["log"]))
                        if cfg["out"]["log"]["rows"]:
                            print(".", end="")
                        else:
                            l.warning("no data!")
                            continue

                    _res = func_after_filter(df, cfg=cfg)
                    df = _res[0] if isinstance(_res, tuple) else _res
                    if isinstance(_res, tuple) and len(_res) > 1 and _res[1] is not None:
                        cfg["out"]["log"] = _res[1]

                    # Append to Store
                    h5.append(cfg["out"], df, cfg["out"]["log"], log_dt_from_utc=cfg["in"]["dt_from_utc"])

                    # Copy to csv
                    if cfg["out"].get("path_csv"):
                        fname = f"{r.Index:%y%m%d_%H%M}-{r.DateEnd:%d_%H%M}" + file_names_add(i_row)
                        if "data_columns" not in cfg["out"]:
                            cfg["out"]["data_columns"] = slice(0, -1)  # all cols
                        df.to_csv(  # [cfg['out']['data_columns']]
                            cfg["out"]["path_csv"] / fname,
                            date_format=cfg["out"]["text_date_format"],
                            float_format="%5.6g",
                            index_label="Time",
                        )  # to_string, line_terminator='\r\n'

                        # save last row
                        if i_row == iSt:
                            f_last = open(cfg["out"]["path_csv"] / "bot.csv", "a", newline="")
                        df.iloc[[-1], :].to_csv(  # [cfg['out']['data_columns']]
                            f_last,
                            date_format=cfg["out"]["text_date_format"],
                            float_format="%5.6g",
                            index_label="Time",
                            header=(i_row == iSt),
                        )

                    # Log to screen (if not prohibited explicitly)
                    if cfg["out"]["log"].get("Date0") is not None and (
                        ("b_log_display" not in cfg["program"]) or cfg["program"]["b_log_display"]
                    ):
                        str_log = (
                            "{fileName}:\t{Date0:%d.%m.%Y %H:%M:%S}-"
                            "{DateEnd:%d.%m %H:%M:%S%z}\t{rows}rows".format_map(cfg["out"]["log"])
                        )  # \t{Lat}\t{Lon}\t{strOldVal}->\t{mag}
                        l.info(str_log)
                    else:
                        str_log = str(cfg["out"]["log"].get("rows", "0"))
                    # Log to logfile
                    if "log" in cfg["program"].keys():
                        flog.writelines("\n" + str_log)

    if b_out_db_is_different:
        try:
            if cfg["out"]["tables"] is not None:
                print()
                if cfg["out"]["b_remove_duplicates"]:
                    h5.remove_duplicates(cfg["out"], cfg_table_keys=("tables", "tables_log"))
                # Create full indexes. Must be done because of using ptprepack in h5.move_tables() below
                l.debug("Create index")
                for tblName in cfg["out"]["tables"] + cfg["out"]["tables_log"]:
                    try:
                        cfg["out"]["db"].create_table_index(tblName, columns=["index"], kind="full")
                    except Exception as e:
                        l.warning(
                            f": table {tblName}. Index not created - error",
                            "\n==> ".join([s for s in e.args if isinstance(s, str)]),
                        )
        except Exception:
            l.exception("The end. There are error ")

            import code
            import traceback
            from sys import exc_info as sys_exc_info

            tb = sys_exc_info()[2]  # type, value,
            traceback.print_exc()
            last_frame = lambda tb=tb: last_frame(tb.tb_next) if tb.tb_next else tb
            frame = last_frame().tb_frame
            ns = dict(frame.f_globals)
            ns.update(frame.f_locals)
            code.interact(local=ns)
        finally:
            cfg["out"]["db"].close()
            cfg["out"]["db"] = None
            cfg["in"]["db"] = None
            if cfg["program"]["log"]:
                flog.close()
            import gc

            gc.collect()
            from time import sleep

            sleep(3)
            failed_storages = h5.move_tables(cfg["out"])
            print("Finishing..." if failed_storages else "Ok.", end=" ")
            h5.index_sort(
                cfg["out"],
                out_storage_name=f"{cfg['out']['db_path'].stem}-resorted.h5",
                in_storages=failed_storages,
            )


if __name__ == "__main__":
    main()

""" trash ##############################################

timeit('max(P[se])', number= 1000, globals=globals())
timeit('P[se].max()', number= 1000, globals=globals())

iex = np.flatnonzero(np.diff(bbad))  # will be edges + extrema indices
if iex[0] != 0:
    iex = np.insert(iex, 0, 0)  # start edge added

if iex[-1] != N:
    bt = bbad[iex]  # top extrema (which starts to go "Down")
    iex = np.append(iex, N)  # end edge added
else:
    bt = bbad[iex[:-1]]  # top extrema

bl = ~bt  # bot extrema

# Removing bad extrema
Nremoved = 0
while True:
    # bbad - mask of candidates to remove from extrema
    if 'min_samples' in cfg_extract_runs and cfg_extract_runs['min_samples']:
        # length samples of each up/down interval:
        s = np.diff(iex)
        # find intervals with insufficient number of samples:
        if np.size(cfg_extract_runs['min_samples']) > 1:
            bbad = np.zeros_like(bt)
            bbad[bt] = s[bt] < cfg_extract_runs['min_samples'][0]  # down
            bbad[bl] = s[bl] < cfg_extract_runs['min_samples'][1]  # up
        else:
            bbad = s < cfg_extract_runs['min_samples']
    else:
        bbad = np.zeros_like(bt)

    if 'min_dp' in cfg_extract_runs and cfg_extract_runs['min_dp']:
        # height of each up/down interval:
        s = np.abs(np.diff(P[iex]))
        # find intervals with insufficient height:
        if np.size(cfg_extract_runs['min_dp']) > 1:
            bbad2 = np.zeros_like(bt)
            bbad2[bt] = s[bt] < cfg_extract_runs['min_dp'][0]  # down
            bbad2[bl] = s[bl] < cfg_extract_runs['min_dp'][1]  # up
            bbad = bbad | bbad2
        else:
            bbad = bbad | (s < cfg_extract_runs['min_dp'])

    n_bad_cur = np.sum(bbad)
    imin = iex[bt]
    imax = iex[bl]
    if Nremoved == n_bad_cur:  # nothing changed
        if __debug__ and cfg_extract_runs.get("b_save_images"):  # result should be logged:
            plt.figure(111)
            plt.plot(P, ".", color="c", alpha=0.5)
            plt.plot(iex[bt], P[iex[bt]], ".g")
            plt.plot(iex[bl], P[iex[bl]], ".r")
            if "path_image" in cfg_extract_runs:
                plt.savefig(cfg_extract_runs["path_image"])
            plt.close("all")
        break
    else:
        Nremoved = np.sum(bbad)
        #     iminIn= find(bt)
        #     imaxIn= find(bl)
        #     bbad2(iminIn([false, (diff(P(imin))<0)]))= false
        #     bbad2(imaxIn([false, (diff(P(imax))>0)]))= false
        #     bbad2(~bbad)= true
        # Delete extrema only if not bok:
        bok = np.zeros_like(bt)
        bok[bt] = np.ediff1d(P[imin], to_end=-1) < 0  # continues up
        bok[bl] = np.ediff1d(P[imax], to_end=1) > 0  # continues down
        bok |= ~bbad
        bok[0] = True
        # Deleting
        iex = iex[np.append(bok, True)]
        bt = bt[bok]
        bl = bl[bok]

        # bok= np.insert(((np.diff(bt)!=0)&(np.diff(bl)!=0)), True, 0)
        ---
        # bok= np.logical_and(np.ediff1d(bt, to_begin= True)!=0,
        #                     np.ediff1d(bl, to_begin= True)!=0)

        # iex= iex[np.append(bok, True)]
        # bt= bt[bok]
        # bl= bl[bok]



                    #if bbad[ 0]: bbad[ 1]= True
            #if bbad[-1]: bbad[-2]= True

            bbadt = np.logical_and(bt, bbad)[1:-1]
            bbadl = np.logical_and(bl, bbad)[1:-1]

            # del higest lowlands near deleted highlands:
            bbad= bbad|~bok

            b_after = np.hstack((False,False, bbadt))
            b_befor = np.hstack((bbadt, False,False))
            bbad[np.where(pex[b_after] > pex[b_befor],
                          np.flatnonzero(b_after), np.flatnonzero(b_befor))]= True

            # del lowest highlands near deleted lowlands:
            b_after = np.hstack((False,False, bbadl))
            b_befor = np.hstack((bbadl, False,False))
            bbad[np.where(pex[b_after] < pex[b_befor],
                          np.flatnonzero(b_after), np.flatnonzero(b_befor))]= True

"""

# %%
