"""Meteo loaders: ECMWF/CMEMS H5 + CSV wind, veusz_load_meteo dispatcher.

Note: bare Veusz builtins are rewritten to ``ctx.*`` (:mod:`vsz_ctx` bridge).
"""

from collections.abc import Callable
import logging

l = logging.getLogger(__name__)

import vsz_ctx as ctx
import numpy as np
import re
import h5py
import vsz_func as vf
from typing import Callable
from typing import Optional
from typing import Tuple
from .core import NaT, search_time_range_indexes


def get_velocity_stat_from_nc(h, cols, i_range, scalers):
    """Statistics. Used to display message instead of draw separate graphs if we have only 1 or 2 vectors
    :return wind_stat: dict with keys "mean_uv", "max_abs"
    """
    wind_uv = [  # cdouble(real=0, imag=0) not works
            np.polyval(
                scalers[col],
                h[col][slice(*i_range)],  # , :, :]
            )
            for col in ["eastward_wind", "northward_wind"]
        ]
    return {
        "mean_uv": complex(*np.mean(wind_uv, axis=1)),
        "max_abs": np.linalg.norm(wind_uv, axis=0).max().item()
    }


def veusz_load_hdf5_cmems(file, time_range, time_shift_s: int = 0, load_map=False, **kwargs):
    """
    :param file: like "../CMEMS/cmems_obs-wind_glo_phy_nrt_l4_0.125deg_PT1H_multi-vars_20.31E_54.94N_2023-08-20-2023-09-20.nc"
    :param time_range: any 2-element sequence convertible to datetime64 array in displaying zone. For example ['2020-08-19T21:59:22', '2020-08-20T06:05:04']
    :param time_shift_s: shift in seconds You'll add to loaded time to display data, here used to set input range correctly
    :return loaded time range in displaying zone, wind_stat_dict
    """
    # required_name_part = "_(P1D-m|PT1H)[-_]multi-vars"
    # m = re.match(
    #     fr"(?P<file_name_prefix>[^P]+){required_name_part}(?P<file_name_suffix>.*\.nc)", file.name
    # )
    # prefix = m.group("file_name_prefix")
    # file_name_suffix = m.group("file_name_suffix")
    # files = [
    #     f for f in file.parent.glob(
    #         re.sub(  # regex to glob pattern:
    #             r"\([^)]+\)",
    #             "*",
    #             f"{prefix}{required_name_part}{file_name_suffix}"
    #         )
    #     )
    # ]

    index_name = "time"
    # files_params = {
    #     f"{prefix}_obs-wind_glo_phy_nrt_l4": [
    #         "eastward_wind",
    #         "northward_wind",
    #         "air_density",
    #         "eastward_wind_sdd",
    #         "northward_wind_sdd"
    #         index_name,
    #     ],
    #     f"{prefix}_mod_bal_phy_anfc": [
    #         "bottomT", "so", "sob", "thetao", "uo", "vo", "wo",
    #     ]
    # }

    grp = ""  # root
    cols_namemap = {
        grp: {
            index_name: "timeUnix",
            "eastward_wind": "u_cm",
            "northward_wind": "v_cm",
            "air_density": "air_density",
            "eastward_wind_sdd": "u_cm_sdd",
            "northward_wind_sdd": "v_cm_sdd",
        },
    }
    suffix = "_Wind"
    scalers = {}
    with h5py.File(file, "r") as h:
        shape = None
        for col_in, col in cols_namemap[grp].items():
            # Get the add_offset and scale_factor values
            try:
                attributes = h[col_in].attrs
                scalers[col] = [attributes[k].item() for k in ["scale_factor", "add_offset"]]
            except KeyError:
                continue

            if shape is None and col_in != index_name:
                shape = h[col_in].shape
        t_shift_to_unix = 599616000 - 1230768000
        index = h[index_name]
        if any(np.isfinite(time_range)):
            have_timedelta = isinstance(time_range[0], np.timedelta64)
            time_range_raw = np.array(time_range).astype(np.int64) + (
                index[-1] if have_timedelta else (t_shift_to_unix - time_shift_s)
            )
            i_range = np.searchsorted(index, time_range_raw).tolist()
        else:
            time_range_raw = index[[0, -1]]
            i_range = [0, None]
            time_range = np.int64(time_range_raw - t_shift_to_unix + time_shift_s)

        wind_stats = get_velocity_stat_from_nc(
            h,
            cols=(cols := ["eastward_wind", "northward_wind"]),
            i_range=i_range,
            scalers={c: scalers[cols_namemap[grp][c]] for c in cols},
        )

    # Veusz document environment functions

    ctx.ImportFileHDF5(
        file,
        [grp],
        linked=True,
        namemap={"/".join([grp, col_in]): col for col_in, col in cols_namemap[grp].items()},
        slices={
            f"/{col}": (
                ((i_range + [None]),) + (0,) * (len(shape) - 1) if col != "time" else (i_range + [None],)
            )
            for col in cols_namemap[grp]
        },
        suffix="_Wind",  # "_CM"
    )
    # Select time range and convert time to Veusz format
    ctx.SetData2DExpression(
        "iu_Wind",
        (
            "atleast_2d(vf.i_positive(vf.i_use(timeUnix_Wind, USEtime_Wind, 1230768000 - 599616000 + "
            "Wind_timeShift_s, t_units='s'), timeUnix_Wind.size))"
        ),
        linked=True,
    )
    ctx.SetDataExpression(
        "time_Wind",
        "timeUnix_Wind[vf.sl(iu_Wind if diff(iu_Wind) > 1 else iu_Wind + [0, 1])] "
        "- 599616000 + Wind_timeShift_s",
        linked=True,
    )
    # Convert NetCDF stored values to physical
    for col in scalers:
        col_scaled = col.replace("_cm", "")
        if col_scaled != col:
            ctx.SetDataExpression(
                f"{col_scaled}{suffix}",
                f"polyval({scalers[col]}, {col}{suffix})",
                linked=True,
            )

    return time_range, wind_stats


def veusz_load_hdf5_ecmwf(file, time_range, time_shift_s: int = 0, load_map=False, **kwargs):
    """
    :param file: file with mask `data_stream-(oper|wave)_stepType-(instant|max|accum)(.*).nc`
    like "../ECMWF/data_stream-oper_stepType-instant_20.31E_54.94N_2023-08-20-2023-09-20.nc"
    (.*) part should be constant for each of required files
    :param time_range: any 2-element sequence convertible to datetime64 array in displaying zone. For example ['2020-08-19T21:59:22', '2020-08-20T06:05:04']
    :param time_shift_s: shift in seconds You'll add to loaded time to display data, here used to set input range correctly (usually you must set it equal to `cus.Wind_timeShift_s`)
    :return loaded time range in displaying zone, wind_stat
    """
    if file.is_dir():
        file = next(file.glob("*-oper_stepType-instant.nc"))

    required_name_part = "-(oper|wave)_stepType-(instant|max|accum)"
    m = re.match(rf"(?P<file_name_prefix>[^-]+){required_name_part}(?P<file_name_suffix>.*\.nc)", file.name)

    try:
        prefix = m.group("file_name_prefix")
        file_name_suffix = m.group("file_name_suffix")
        files = [
            f
            for f in file.parent.glob(
                re.sub(  # regex to glob pattern:
                    r"\([^)]+\)", "*", f"{prefix}{required_name_part}{file_name_suffix}"
                )
            )
        ]
        index_name = "valid_time"
    except AttributeError:  # 'NoneType' object has no attribute 'group'
        l.warning("trying to load all from one file (old style input)")
        prefix = ""
        files = [file]
        file_name_prefix = file.name
        file_name_suffix = ""
        index_name = "time"

    files_params = {
        f"{prefix}-oper_stepType-instant": [
            "u10",
            "v10",
            "sp",
            "sst",
            index_name,
        ],  # 10 metre U&V wind component, Surface pressure, Sea surface temperature
        f"{prefix}-oper_stepType-max": ["fg10"],  # Maximum 10 metre wind gust since previous post-processing
        f"{prefix}-wave_stepType-instant": [
            "mwd",
            "mwp",
            "pp1d",
            "swh",
        ],  # Mean wave direction, Mean wave period, Peak wave period, Significant height of combined wind
        # waves and swell
        f"{prefix}-oper_stepType-accum": ["tp"],  # Total precipitation
    }
    # everywhere: valid_time  # seconds since 1970-01-01
    # longitude, latitude metadata

    var_suffix = "_Wind"
    var_prefix = "_"
    var_time = "time_s"

    # ImportFileHDF5() parameters
    grp = ""  # root
    cols_namemap = {
        grp: {
            **{p: p for params in files_params.values() for p in params},
            index_name: var_time,
            "u10": "u",
            "v10": "v",
            # "eastward_wind_sdd": "u_cm_sdd",
            # "northward_wind_sdd": "v_cm_sdd",
        },
    }

    scalers = {}
    with h5py.File(file, "r") as h:
        for col_in, col in cols_namemap[grp].items():
            # Get the add_offset and scale_factor values
            try:
                attributes = h[col_in].attrs
                scalers[col] = [attributes[k].item() for k in ["scale_factor", "add_offset"]]
            except KeyError:
                continue

        index = h[index_name]
        raw_time_units = index.attrs["units"].decode()
        try:
            time_scaler = scalers.pop(index_name)
        except KeyError:
            time_scaler = [1, 0]  # assume seconds from 1900-01-01

        t_shift_to_unix = -np.datetime64(raw_time_units.split("since ", 1)[-1], "s").astype(int)
        # old: 599616000 - 1230768000
        time_scaler[1] += time_shift_s - t_shift_to_unix

        if raw_time_units[0] == "h":
            time_scaler[0] *= 3600
            # time_scaler[1] *= 3600
        # raw_time_units = "s"

        if False:
            if any(np.isfinite(time_range)):
                # Check below is equal to:
                have_timedelta = isinstance(time_range[0], np.timedelta64)
                time_range_raw = np.array(time_range).astype(np.int64) + (
                    index[-1] if have_timedelta else (t_shift_to_unix - time_shift_s)
                )
                i_range = np.searchsorted(index, time_range_raw).tolist()
            else:
                i_range = [0, -1]

        i_range = search_time_range_indexes(
            index,
            time_range,
            time_scaler[1],
            raw_time_units=raw_time_units[0],  # "s" or "h"
        )
        if np.diff(i_range) == 0:
            i_range[1] += 1
            if i_range[1] == index.size:
                i_range[0] -= 1
                i_range[1] -= 1

        time_range = np.array(np.polyval(time_scaler, index[i_range]), "M8[s]")

        # For number of vector records <= 2 we will not draw in separate graphs, but display message?
        # if np.diff(i_range) <= 2:

        try:
            wind_stats = get_velocity_stat_from_nc(
                h,
                cols=(cols := ["u10", "v10"]),
                i_range=i_range,
                scalers={c: scalers.get(cols_namemap[grp][c], [1, 0]) for c in cols},
            )
            print("wind_mean_uv =", wind_stats["mean_uv"])
        except KeyError:
            wind_stats = {}
            print('"wind_mean_uv" not calculated as not found "u10" or "v10" in', file.name)

    print(f"loading params from {len(files)} files: ", end="")
    for file in files:
        if file_name_suffix:
            file_name_prefix = file.name.removesuffix(file_name_suffix)
            try:
                params = files_params[file_name_prefix]
                print(str(params), end=", ")
            except KeyError as e:
                print(f'Not known file prefix/suffix in "{file_name_prefix}", skipping file...')
                continue
        else:
            params = [p for params in files_params.values() for p in params]
        ctx.ImportFileHDF5(
            file,
            [grp],
            linked=True,
            namemap={
                "/".join([grp, col_in]): col for col_in, col in cols_namemap[grp].items() if col_in in params
            },
            slices={
                f"/{col_in}": (((i_range + [None]), 0, 0) if col_in != index_name else (i_range + [None],))
                for col_in, col in cols_namemap[grp].items()
                if col_in in params
            },
            suffix=var_suffix,  # "_EC"
            prefix=var_prefix,
        )

    # Select time range and convert time to Veusz format with displaying time zone

    ctx.SetData2DExpression(
        "iu_Wind",
        (
            f"atleast_2d(vf.i_positive(vf.i_use({var_prefix}{var_time}{var_suffix}, "
            f"USEtime_Wind, Wind_timeShift_s, t_units='s'), {var_prefix}{var_time}{var_suffix}.size))"
        ),
        linked=True,
    )
    ctx.SetDataExpression(
        "time_Wind",
        "".join(
            ["vf.dt64s2vsz("]
            + ([f"{t_shift_to_unix} + "] if t_shift_to_unix != 0 else [])
            + ([f"{time_scaler[0]}*"] if time_scaler[0] != 1 else [])
            + [var_prefix, var_time, var_suffix]
            + ["[vf.sl(iu_Wind if diff(iu_Wind) > 1 else iu_Wind + [0, 1])]) + Wind_timeShift_s"]
        ),
        linked=True,
    )
    # Convert NetCDF stored values to physical
    if any(scalers):
        for col in scalers:
            col_scaled = col.replace("_cm", "")
            if col_scaled != col:
                ctx.SetDataExpression(
                    f"{col_scaled}{var_suffix}",
                    f"polyval({scalers[col]}, {var_prefix}{col}{var_suffix})",
                    linked=True,
                )
        print("NetCDF scaler attributes applied:", scalers)
    return time_range, wind_stats


def veusz_load_csv_ecmwf(
    file,
    time_range,
    time_shift_s=0,
    fun_get_time_ranges: Optional[Callable[[Tuple[np.ndarray]], np.ndarray]] = None,
    db=None,
    **kwargs,
):
    """
    Loads GMX 500 data from text *.csv file (example below, speed units: m/s, dir: degrees, blow from):
    Time	u10	v10	mwd	mwp	pp1d	swh	sp
    2023-11-01 00:00	8.1045	4.625	253.39	5.1031	5.8709	1.5198	99660
    :param file: data file
    :param time_range: Not implemented: any 2-element sequence convertible to datetime64 array in displaying zone. For example ['2020-08-19T21:59:22', '2020-08-20T06:05:04']
    :param time_shift_s: Not implemented: shift in seconds You'll add to loaded time to display data, here used to set input range correctly
    :param db: Not implemented, path to hdf5 data with 'navigation' and CTD data tables
    :return: (time_range_raw, time, a1d, icol):
    - time_range_raw: time range of raw data
    """
    if any(np.isfinite(time_range)) or fun_get_time_ranges:
        # Need limiting of data loading to Veusz
        if fun_get_time_ranges:
            raise NotImplementedError("Limiting of data loading to Veusz")  # todo
            # a1d = np.genfromtxt(file, usecols=list(range(n_start_cols)) + i_cols, **kwargs)
            # time = np.datetime64("%02.0f-%02.0f-%02.0f" % tuple(a1d[0, icols_date_reorder]), "s") + np.array(
            #     (np.append(0, np.cumsum(np.diff(a1d[:, idd]) != 0) * 24) + a1d[:, iHH]) * 3600
            #     + a1d[:, iMM] * 60
            #     + a1d[:, iSS],
            #     "m8[s]",
            # )
            # if any(np.isfinite(time_range)):
            #     iu = np.searchsorted(time, time_range).tolist()
            #     time = time[slice(*iu)]
            #     a1d = a1d[slice(*iu), n_start_cols:]
            # else:
            #     a1d = a1d[:, n_start_cols:]

            # b_ok = fun_get_time_ranges(
            #     *a1d[:, [icol[col] for col in fun_get_time_ranges.__code__.co_varnames]].T
            # )
            # edges = vf.bool2ranges(b_ok, min_range, min_range_del)
            # try:
            #     time_ranges = time[edges]
            # except IndexError:
            #     time_ranges = np.append(time[edges[edges < time.size]], time[-1] + np.timedelta64(1, "s"))

            # print(
            #     f"Time ranges of data found:",
            #     ", ".join([f"{st} - {en}" for st, en in zip(time_ranges[::2], time_ranges[1::2])]),
            # )
            # time_range_raw = time_ranges[[0, -1]]
        else:
            time_ranges = []
    else:
        time_ranges = []

    # Get data to Veusz allowing to save vsz without copying data
    ctx.ImportFileCSV(
        file,
        blanksaredata=True,
        dateformat="YYYY-MM-DD hh:mm",
        delimiter="\t",
        encoding="cp1251",
        headermode="1st",
        linked=True,
        renames={"Time": "_timeUTC__", "u10": "_u__", "v10": "_v__"},  # UTC_Wind
    )
    return (time_ranges,)


def veusz_load_meteo(
    time_range, coords=None, time_shift_s=0, dev_wind=None, folder_name=None, dir_parent=None, msg_for=""
):
    """
    Load meteo DB data (netcdf data downloaded from CMEMS/ECMWF servers) which are in hdf5 files named by
    coordinates.
    :param folder_name: if not None loads data directly from `dir_parent / folder_name` else searches first
    folder (among ECMWF, CMEMS) with data in `dir_parent`
    :param coordinates: try to find nearest DB file
    :return: dev_wind, time_range_raw_wind, wind_stats dict
    """
    file_wind = None
    coord_patterns = [
        r"E(?P<lon>\d+.?\d*)[,_]N(?P<lat>\d+.?\d*)",
        r"N(?P<lat>\d+.?\d*)[,_]E(?P<lon>\d+.?\d*)",
        r"(?P<lon>\d+.?\d*)E[,_](?P<lat>\d+.?\d*)N",
        r"(?P<lat>\d+.?\d*)N[,_](?P<lon>\d+.?\d*)E",
    ]

    choices = {}  # {folder: (dev_wind, fun_load)}
    if (dev_wind and "CMEMS" not in dev_wind) and folder_name != "CMEMS":
        choices["ECMWF"] = ("'ECMWF ERA5'", veusz_load_hdf5_ecmwf)
    if (dev_wind and not dev_wind.startswith("ECMWF")) and folder_name != "ECMWF":
        choices["CMEMS"] = ("ESCAPE('CMEMS WIND_GLO_PHY_L4_NRT_012_004')", veusz_load_hdf5_cmems)

    time_range_raw_wind = [NaT, NaT]
    wind_stats = {}
    for suffix in [".nc", ".tsv"]:
        for folder, (dev_wind, fun_load) in choices.items():
            _ = dir_parent / (folder_name if folder_name else folder)

            # Find coordinates from file names to select file nearest to probe
            coords_to_path = {}
            coords = None

            files = list(_.glob(f"*{suffix}"))
            if not files:
                try:
                    files = [d for d in _.iterdir() if d.is_dir() and d.name.startswith("area(")]
                except FileNotFoundError:
                    if not _.is_dir():
                        l.warning(
                            f"Can not load meteo ({_} is not a dir) required for {[dev_wind]} {msg_for}"
                        )

            for file in files:
                for coord_pattern in coord_patterns:
                    try:
                        coord_wind = re.search(coord_pattern, file.name).groupdict()
                        coords_to_path[(float(coord_wind["lat"]), float(coord_wind["lon"]))] = file
                    except AttributeError:
                        continue
            if files:  # Wind file have been found
                if len(files) > 1:  # Select file nearest to probe
                    if coords_to_path and coords:
                        # Check the distance to probe
                        coords_wind = list(coords_to_path.keys())
                        (dx, dy, dist_m, bearing) = vf.dx_dy_dist_bearing(
                            *coords[::-1],
                            *np.fliplr(coords_wind).T,
                        ).T
                        if len(coords_to_path) > 1:
                            print("Selecting file with coordinates nearest to coordinates of 1st probe")
                            i_coord = np.argmin(dist_m)
                            file_wind = coords_to_path[coords_wind[i_coord]]
                        else:
                            file_wind = next(iter(coords_to_path.values()))
                            i_coord = 0
                        print(
                            f"Found nearest {dev_wind} data point with distance to 1st probe point: "
                            f"{(dist_m[i_coord] if isinstance(dist_m, np.ndarray) else dist_m) / 1e3:g}km"
                        )
                    else:
                        # prefer "wind" in name
                        file_wind = next(f for f in files if "wind" in f.name) or files[0]
                        if not coords_to_path:
                            print(
                                f"No coords found for {dev_wind} data. Selecting 1st file. Consider "
                                f"to include coordinates into file name ({coord_patterns[0]}) to enable "
                                "assess data distance"
                            )
                        if not coords:
                            print(
                                f"No coords found for {msg_for} data. Selecting 1st file."
                                "Consider to include coordinates into device_info.json to enable assess "
                                "data distance"
                            )
                else:  # no coordinates match currently - todo: calc. and print distance wind to probes
                    file_wind = files[0]
                print(f"Loading wind from {file_wind}...")
                if suffix == ".nc":
                    time_range_raw_wind, wind_stats = fun_load(
                        file_wind,
                        time_range,
                        time_shift_s=time_shift_s,
                    )
                elif folder == "CMEMS":
                    print("loading *.tcv from CMEMS not implemented")
                    file_wind = None
                    continue
                break  # to load tcv from ECMWF
            else:
                continue
        if file_wind:
            break

    if file_wind:
        if file_wind.suffix == ".tcv" and file_wind.parent == "ECMWF":
            # '../../meteo/220601wind@ECMWF-ERA5(N55.875,E19.116).tsv'
            print("loading wind from", file_wind)
            ctx.ImportFileCSV(
                file_wind,
                blanksaredata=True,
                dateformat="YYYY-MM-DD hh:mm",
                delimiter="\t",
                encoding="cp1251",
                headermode="1st",
                linked=True,
                renames={
                    "Time": "stimeUTC_Wind",
                    "u10": "u_Wind",
                    "v10": "v_Wind",
                },
            )
            # Select time range and convert time to Veusz
            ctx.SetData2DExpression(
                "iu_Wind",
                (
                    "atleast_2d(vf.i_positive(vf.i_use(stimeUTC_Wind, USEtime_Wind, 1230768000 +"
                    " Wind_timeShift_s, t_units='s'), stimeUTC_Wind.size))"
                ),
                linked=True,
            )
            ctx.SetDataExpression(
                "time_Wind",
                "stimeUTC_Wind[vf.sl(iu_Wind)] + Wind_timeShift_s",
                linked=True,
            )
            dev_wind = "'ECMWF ERA5'"  # for "info_wind" Custom Definition
    else:
        print("No wind data found!")

    if dev_wind:
        pid = "_Wind"
        ctx.SetDataExpression(f"dt{pid}", f"min(diff(time{pid}[1:4]))", linked=True)
        bin = "bin2_"
        ctx.SetDataExpression(
            f"{bin}i0st{pid}",
            f"vf.i_whole_time_intervals(time{pid}, WIND_bin_average_s)",
            linked=True,
        )
        ctx.SetDataExpression(f"{bin}t0st{pid}", f"time{pid}[int32({bin}i0st{pid})]", linked=True)
        ctx.SetDataExpression(
            f"{bin}u{pid}",
            f"vf.bin_avg(u{pid}[vf.sl(iu{pid})], {bin}i0st{pid})",
            linked=True,
        )
        ctx.SetDataExpression(
            f"{bin}v{pid}",
            f"vf.bin_avg(v{pid}[vf.sl(iu{pid})], {bin}i0st{pid})",
            linked=True,
        )
        ctx.SetDataExpression(f"{bin}iu{pid}", "None", linked=True)  # to plot all wind?

        ctx.SetData2DExpression(
            f"{bin}iu_cmn{pid}",
            f"[searchsorted({bin}t0st{pid}, time_span_i_common) + int32([0, -1])]",
            linked=True,
        )

    return dev_wind, np.asarray(time_range_raw_wind, "M8[s]"), wind_stats


def veusz_load_csv_gmx500(
    file,
    time_range,
    time_shift_s=0,
    fun_get_time_ranges: Callable[[tuple[np.ndarray]], np.ndarray] | None = None,
    db=None,
    **kwargs,
):
    """
    Loads GMX 500 data from text *.csv file (example below, speed units: m/s, dir: degrees, blow from):
    ,Vdir-,Vabs,Vdir,Pa,Humidity,Temp,Dewpoint,time,               ,Voltage,,,Y,m,d,H,M,S,
    Q,161,000.04,027,1017.3,021,+022.6,-000.2,2023-11-21T10:00:21.8,+08.1,0000,33,2000,3,29,16,41,59
    Q,161,000.06,027,1017.3,021,+022.6,-000.3,2023-11-21T10:00:22.8,+08.1,0000,33,2000,3,29,16,42,0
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
    ctx.ImportFileCSV(
        file,
        blanksaredata=True,
        dateformat="YYYY-MM-DD|T|hh:mm:ss",
        encoding="ascii",
        headermode="none",
        linked=True,
        dsprefix="_",
        renames={
            "_col10__": "_Voltage__",
            "_col13__": "_Y__",
            "_col14__": "_m__",
            "_col15__": "_d__",
            "_col16__": "_H__",
            "_col17__": "_M__",
            "_col18__": "_S__",
            "_col2__": "_Vdir__-",
            "_col3__": "_Vabs__",
            "_col4__": "_Vdir__",
            "_col5__": "_Pa__",
            "_col6__": "_Humidity__",
            "_col7__": "_Temp__",
            "_col8__": "_Dew_point__",
            "_col9__": "_time__",
        },
        skipwhitespace=True,
        dssuffix="__",
        textdelimiter="\x03",
    )

    # ctx.ImportFileCSV(
    #     file,
    #     blanksaredata=True,
    #     dateformat="YYYY-MM-DD|T|hh:mm:ss",
    #     encoding="ascii",
    #     headermode="none",
    #     linked=True,
    #     dsprefix="_",
    #     dssuffix="__",
    # )


    # # Load navigation
    # veusz_load_hdf5_nav(db, time_range_raw, time_shift_s=time_shift_s, **kwargs)

    # # Load SBE CTD to correct ADV bad pressure (partly missed because of bad calibration)
    # existed_devs, time_range, i_ranges = veusz_load_hdf5(
    # db, ['CTD_SBE_911plus@Rozeta'], cols_namemap={'table': {'index', 'Pres', 'AltM'}},
    # grp_d_rename_funs={'table': lambda col, device_id: f'_{col}_ctd'},
    # time_range=time_range_raw, **kwargs
    # )

    return (time_ranges,)
