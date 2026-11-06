"""TCM data loaders: processed H5/NC and raw CSV/TXT (via Veusz ImportFile*).

Note: bare Veusz builtins are rewritten to ``ctx.*`` (:mod:`vsz_ctx` bridge).
"""

import logging

l = logging.getLogger(__name__)

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import h5py
import layout_env as env
import metadata
import numpy as np
import vsz_ctx as ctx

from .core import DumbMapping, _cf_to_dt_ns, _config_text_header_dtype, load_tcm_config, pcid_from_parts


def veusz_load_hdf5(
    file,
    device_ids: Sequence[str],
    grp_d: Mapping[str, str] | None = None,
    cols_namemap: Mapping[str, Mapping[str, str] | Iterable[str]] | None = None,
    grp_d_rename_funs: Mapping[str, Callable[[str, str], str]] = None,
    time_range=tuple(),
    time_shift_s: int = 0,
    b_load_to_veusz=True,
    decimation: int | None = None,
    prefix: str | None = "",
    suffix: str | None = "",
) -> tuple[Mapping[str, Any], tuple[np.timedelta64, np.timedelta64], Mapping[str, list | np.ndarray]]:
    """
    Finds integer index slice from specified time range and loads hdf5 data to Veusz.
    Intended to be executed in caller's vsz workspace

    :param file: db path, i.e. r'../200819incl.h5'
    :param device_ids: [id1, id2, ... id#, ...] top level groups in hdf5
    :param grp_d: {grp: val} dict to form hdf5 subgroups for each id#: "/{id#}{grp_d.value}". If None, then
    one default group will be loaded: {'table': '/table/'} useful for simple pandas tables
    :param cols_namemap: maps hdf5 vars to output cols (or list of vars if not need rename) for each of grp
    :param grp_d_rename_funs: dict of functions(col, device_id) for each of grp_d group to further rename
    output cols (useful to add prefixes / suffixes)
    :param time_range: either:
    - any 2-element sequence convertible to datetime64 array. For example ['2020-08-19T21:59:22', '2020-08-20T06:05:04']
    - timedelta instance: then it is dt_to_last: time interval to last db data to find t_start (using index[-1] from 1st table)
    :param time_shift_s: shift in seconds You'll add to loaded time, here used to set input range correctly
    :param b_load_to_veusz:
    :param decimation:
    :param prefix: "",
    :param suffix: ""
    :return: (existed_devs, timerange, i_ranges):
    - existed_devs: dict with fields [device_id][grp]
    - timerange: time range [start, end] with account to time_shift_s that you'll add to loaded time in Veusz
    - i_ranges:
    Usage: insert next rows into top of vsz (and delete old ImportFileHDF5...):
    # Next 8 rows will be replaced by the hard to edit code if You save the file in Veusz's GUI!
    ### Loading part of hdf5 data using time range ###
    # (method can also be used to load any vsz inside this)
    >> from pathlib import Path; from sys import argv
    >> time_range_selector_file = Path(argv[1]).parent / 'time_range_selector.vsz'
    >> exec(compile(time_range_selector_file.read_text(), time_range_selector_file, 'exec'))
    >> veusz_load_hdf5(r'../200819_AI56.h5', ['CTD_Idronaut_OS316#494'], ['2020-08-19T21:59:22', '2020-08-20T05:04:00'])
    # ('201202.raw.h5', ['/incl04], ['/coef', '/table']
    ImportFileHDF5('201202.raw.h5', ['/incl04/coef', '/incl04/table'], linked=True, namemap={'/incl04/coef/G/A': 'Ag0', '/incl04/coef/G/C': 'Cg', '/incl04/coef/H/A': 'Ah0', '/incl04/coef/H/C': 'Ch', '/incl04/coef/H/azimuth_shift_deg': 'azimuth_shift_deg', '/incl04/table/Ax': 'countsAx', '/incl04/table/Ay': 'countsAy', '/incl04/table/Az': 'countsAz', '/incl04/table/Mx': 'countsMx', '/incl04/table/My': 'countsMy', '/incl04/table/Mz': 'countsMz', '/incl04/table/Temp': 'sT'}, renames={'Vabs0': 'kVabs'})

    """
    # Determine whether `time_range` should be timedelta or time range and convert it to corresponding array
    b_ok = np.isfinite(time_range)
    if any(b_ok):
        print("Loading interval", np.datetime_as_string(time_range).tolist(), "from", file)
        have_timedelta = isinstance(time_range[0], np.timedelta64)
        time_range = np.array(time_range, f"{'m' if have_timedelta else 'M'}8[ns]")
        if not have_timedelta:
            # allow find maximum if NaT using np.searchsorted() correctly (because NaT is negative number)
            if np.isnat(time_range[-1]):
                time_range[-1] = np.datetime64(np.iinfo(np.int64).max, "ns")
    else:
        time_range = []
    time_raw_min = np.iinfo(np.int64).max  # not NaT because all our *_raw* data are int64
    time_raw_max = 0
    if file.suffix == ".h5":
        if grp_d is None:
            grp_d = {"table": "/table/"}
        time_var_name = "index"
    else:  # .nc
        if grp_d is None:
            grp_d = {"table": "/"}
        time_var_name = "time"

    # set default mappings where skipped
    if cols_namemap is None:
        cols_namemap = {grp: DumbMapping() for grp in grp_d}
    else:
        cols_namemap = {
            grp: {s: s for s in map_or_seq} if not isinstance(map_or_seq, Mapping) else map_or_seq
            for grp, map_or_seq in cols_namemap.items()
        }
    if grp_d_rename_funs is None:
        grp_d_rename_funs = {grp: lambda x, device_id: x for grp in grp_d}

    with h5py.File(file, "r") as h:
        # Existed parameters in DB
        existed_devs = {}
        grp_dev = {}
        i_ranges = {}
        for i, device_id in enumerate(device_ids, start=1):
            existed_devs[device_id] = {}
            grp_dev[device_id] = {}
            print(f"{i}. " if len(device_ids) > 1 else "", device_id, end=": ")
            try:
                for grp, t in grp_d.items():
                    cur_gr = f"/{device_id}{t}"
                    print(t, end=" ")
                    # updating grp_d
                    grp_dev[device_id][grp] = cur_gr

                    try:
                        if isinstance(h[cur_gr], h5py.Group):
                            existed_devs[device_id][grp] = set()
                            for k, val in h[cur_gr].items():
                                if isinstance(val, h5py.Group):
                                    for k1, val1 in val.items():
                                        existed_devs[device_id][grp].add(f"{k}/{k1}")
                                else:
                                    existed_devs[device_id][grp].add(f"{k}")
                            existed_devs[device_id][grp] &= set(cols_namemap[grp])
                        else:
                            existed_devs[device_id][grp] = set(h[cur_gr].dtype.fields.keys())

                            no_cols = set(cols_namemap[grp]).difference(existed_devs[device_id][grp])
                            if no_cols:
                                print(f"No columns: {no_cols}, existed_devs: {existed_devs[device_id][grp]}")
                                # for k in no_cols:
                                #     # del existed_devs[device_id][grp][k]
                                #     del cols_namemap[grp][k]
                    except KeyError:
                        existed_devs[device_id][grp] = None
                        continue

                print(end=", " if i < len(device_ids) else ". ")
                t_ns = _cf_to_dt_ns(h[grp_dev[device_id]["table"]][time_var_name], int=True)
                # todo: check this to replace code below:
                # i_ranges[device_id] = search_time_range_indexes(index, time_range, time_shift_s)
                if any(np.isfinite(time_range)):
                    time_range_raw_cur = np.int64(time_range) + (
                        t_ns[-1] if have_timedelta else -1e9 * time_shift_s
                    )

                    i_ranges[device_id] = np.searchsorted(t_ns, time_range_raw_cur).tolist()
                    try:
                        time_range_raw = t_ns[i_ranges[device_id]]
                    except (IndexError, TypeError):  # `TypeError: Indexing elements must be in increasing
                        # order` in addition and before IndexError if both indexes not increasing and above limit
                        _ = min(i_ranges[device_id][-1], len(t_ns) - 1)
                        if _ <= i_ranges[device_id][0]:
                            raise IndexError(
                                f"Required time range {time_range} is after the data range {_cf_to_dt_ns(t_ns[[0, -1]])}"
                            )
                        try:
                            time_range_raw = t_ns[[i_ranges[device_id][0], _]]
                        except IndexError:
                            raise IndexError(
                                f"Required time range: {time_range}, data range: {_cf_to_dt_ns(t_ns[[0, -1]])}"
                            )
                else:
                    time_range_raw = t_ns[[0, -1]]
                    i_ranges[device_id] = [0, len(t_ns)]

                time_raw_min = np.fmin(time_range_raw[0], time_raw_min)
                time_raw_max = np.fmax(time_range_raw[-1], time_raw_max)
            except Exception:
                l.exception(f'Working with HDF5 file "{file}", {grp_dev[device_id]}')
                raise
    time_range_raw = _cf_to_dt_ns(np.array([time_raw_min, time_raw_max]))
    # if time_range was specified this will be for last device_id:
    time_range_out = time_range_raw.astype("M8[s]") + time_shift_s if any(time_range_raw) else []
    if any(time_range_out):
        print(
            "Max of",
            "selected" if any(np.isfinite(time_range)) else "DB",
            f"time ranges for all used devices: {time_range_out}.",  # ?
            "Corresponding data indexes found:",
            i_ranges,
        )
    else:
        print("No time ranges found")

    # Load to Veusz

    if b_load_to_veusz:

        def cols_spec_or_existed(device_id, grp):
            if not cols_namemap[grp]:
                return existed_devs[device_id][grp]
            elif existed_devs[device_id][grp] is None:
                raise KeyError(f'No "{grp}" group in {device_id}!')
            else:
                return set(existed_devs[device_id][grp]).intersection(cols_namemap[grp])

        slices = {
            f"{grp_dev[device_id][grp]}{col}": (i_range + [decimation],)
            for col in cols_spec_or_existed(device_id, grp)
            for device_id, i_range in i_ranges.items()
        }  # print('slices:', slices)
        namemap = {
            f"{t}{name}": grp_d_rename_funs[grp](cols_namemap[grp][name], device_id)
            for device_id in device_ids
            for grp, t in grp_dev[device_id].items()
            for name in cols_spec_or_existed(device_id, grp)
        }
        ctx.ImportFileHDF5(
            file,
            (list(namemap) or [_ for device_id in device_ids for _ in grp_dev[device_id].values()]),
            linked=True,
            namemap=namemap,
            slices=slices,
            **{k: v for k, v in [("prefix", prefix), ("suffix", suffix)] if v},
        )
        # Add tag "loaded"
        ctx.TagDatasets(
            "loaded",
            sorted(
                [
                    grp_d_rename_funs["table"](cols_namemap["table"][col], device_id)
                    for device_id in device_ids
                    for col in cols_spec_or_existed(device_id, "table")
                ]
            ),
        )
    return existed_devs, time_range_out, i_ranges


def veusz_load_hdf5_tcm_raw(
    file, devices, time_range, time_shift_s: int = 0, dev_dir=None, decimation: int | None = None
):
    """
    :param devices: dict with fields equal to pids. Each value is a dict of parts of probe name, here used
    to construct pandas data table name '{type}{_}{pid}'
    :param file: data file
    :param time_range: any 2-element sequence convertible to datetime64 array in displaying zone. For example ['2020-08-19T21:59:22', '2020-08-20T06:05:04']
    :param time_shift_s: shift in seconds You'll add to loaded time to display data, here used to set input range correctly
    :param dev_dir: use filtered db from this dir where coef. already applied
    :return:
    """
    # take 1st probe
    _ = iter(devices.items())
    pid, probe = next(_)
    _ = [(pid, probe)] + list(_)
    p_type = probe["type"]
    device_ids = [
        f"incl{pid[1:]}"
        if pid[0] == "i"
        else "_".join(
            (["incl"] if p_type == "i" else [p_type] if p_type and p_type[0] != pid[0] else []) + [pid]
        )
        for pid, probe in _
    ]

    if file.suffix == ".h5":
        t_name = "t_ns"
        t_orig_name = "index"
        t_mul = " * 1e-9"
        group_data = "/table/"
    else:
        t_name = "t_s"
        t_orig_name = "time"
        t_mul = ""
        group_data = "/"

    grp_d = {
        "coef": "/coef/",
        "table": group_data,
    }
    table_cols_to_slice_namemap_common = {  # common parameters which time slice is need to load
        t_orig_name: t_name,
        "P_counts": "_P_counts",
        "P": "_P_counts",
        "Temp": "Temp",
        "Battery": "Battery",
    }
    if p_type == "w":
        cols_namemap = {
            "coef": {
                p: (f"coef_{p}__" if p[0].islower() else f"coef{p}__")
                for p in (
                    "P",
                    "PTemp",
                    "Battery_ok_min",
                    "PBattery",
                    "PBattery_min",
                    "pid",
                )
            },
            "table": table_cols_to_slice_namemap_common,
        }

        if dev_dir:
            file = dev_dir / f"{dev_dir.stem}.proc_noAvg{file.suffix}"
            if not Path(file).is_file():  # try & except not works here (OSError)
                file = dev_dir.stem / f"{dev_dir.stem}@w.proc_noAvg{file.suffix}"

            del grp_d["coef"]
            ctx.SetDataExpression("kP", "[1, 0]", linked=True)  # 1:1
            # ctx.SetDataExpression('i', '1', linked=True)

    else:
        cols_namemap = {
            "coef": {
                "G/A": "Ag0",
                "G/C": "Cg",
                "H/A": "Ah0",
                "H/C": "Ch",
                "H/azimuth_shift_deg": "azimuth_shift_deg",
                "Rz": "Rz",
                "Vabs0": "coefs_Vabs",
                "kVabs_switch_to_linear": "coefs_Vabs_switch_to_linear",
                "i": "pid_",
            },
            "table": {
                **{k: f"{k}_counts" for k in ["Ax", "Ay", "Az", "Mx", "My", "Mz"]},
                **table_cols_to_slice_namemap_common,
            },
        }
        if "p" in probe["model"]:
            cols_namemap["coef"]["P_t"] = "P_t"
            cols_namemap["table"]["TempP"] = "TempP"

    # prefixes and suffixes for columns of each grp_d group
    def f_table_cols_fmt(col, device_id):
        return col if col.endswith("counts") else f"_{col}__"

    grp_d_rename_funs = {"coef": "{}".format, "table": f_table_cols_fmt}

    existed_devs, time_range, i_ranges = veusz_load_hdf5(
        file,
        device_ids,
        grp_d,
        cols_namemap,
        grp_d_rename_funs,
        time_range,
        time_shift_s=time_shift_s,
        decimation=decimation,
    )

    # Dummy coef if not existed in DB:
    for device_id, grp_d in existed_devs.items():
        if "coef" not in grp_d.keys():
            print(f'No "coef" in DB table {device_id} => assinging dummy in Custom Definitions.')
            ctx.AddCustom(
                "definition",
                "Ag0",
                "[[0.00173, 0, 0], [0, 0.00173, 0], [0, 0, 0.00173]]  # coef. before rotate with Rz",
            )
            ctx.AddCustom("definition", "Cg", "[[10], [10], [10]]")

            ctx.AddCustom(
                "definition",
                "Ah0",
                "[[1, 0, 0], [0, 1, 0], [0, 0, 1]]  # coef. before rotate with Rz",
            )
            ctx.AddCustom("definition", "Ch", "[[10],[10],[10]]")
            ctx.AddCustom("definition", "Rz", "[[1, 0, 0], [0, 1, 0], [0, 0, 1]]")
            ctx.AddCustom("definition", "azimuth_shift_deg", "180")
            ctx.AddCustom("definition", "coefs_Vabs", "[10, -10, -10, -3, 3, 70]")
            ctx.AddCustom("definition", "pid", "0")
            # del grp_d['coef']
            # del cols_namemap['coef']
            # del grp_d_rename_funs[0]

        if "coef" in grp_d:
            try:
                ctx.TagDatasets("coefficient", [cols_namemap["coef"][k] for k in grp_d["coef"]])
            except KeyError as e:  # not all possible coef must exists
                print("KeyError:", e, "Skipping TagDatasets and continue...")

    # Add time which should be used by all functions used for ~drawer@i.vsz as veusz_load_csv_tcm_raw give it
    if file.suffix != ".h5":  # for legacy expressions
        ctx.SetDataExpression("_t_ns__", "1E9*_t_s__", linked=True)
    ctx.SetDataExpression(
        "time__", f"vf.dt64s2vsz(_{t_name}__[vf.sl(iu__)]{t_mul}) + USE_timeShift_s", linked=True
    )

    return (
        existed_devs,
        time_range,
        file,
        cols_namemap,
        grp_d_rename_funs,
        f_table_cols_fmt,
    )


def veusz_load_csv_tcm_raw(
    file,
    db,
    time_range,
    time_shift_s=0,
    probe_info: dict | None = None,
    fun_get_time_ranges: Callable[[tuple[np.ndarray]], np.ndarray] | None = None,
    # ImportFileCSV kwargs:
    rowsignore=3,  # same as default `skiprows` in tcm.csv_load
    encoding="ascii",
    headermode="none",
    skipwhitespace=True,
    cnt_range=None,  # start - used as addition to `rowsignore`, end - ignored as not supported
    # decimation=None, not supported
    **kwargs,  # other
):
    """
    Loads TCM data from text *.csv file (example below is for p-model, but may be other models):
    Inkl P01
    Y,M,D,H,M,S,Ax,Ay,Az,Mx,My,Mz,ADC,T,Bat
    2023,4,25,12,24,11,160,-2576,-13808,-111,62,547,1849841,21.63,5.42
    :param db: path to hdf5 data with coefs
    :param time_range: Not implemented: any 2-element sequence convertible to datetime64 array in displaying zone. For example ['2020-08-19T21:59:22', '2020-08-20T06:05:04']
    :param file: text file to load data
    :param time_shift_s: Not implemented: shift in seconds You'll add to loaded time to display data, here used to set input range correctly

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

    # Determine probe type and get configuration

    if probe_info:
        probe_type = probe_info.get("type", "i")
        probe_model = probe_info.get("model", probe_type)
        # raw data historical naming
        probe_id = pcid_from_parts(**probe_info, b_raw=True)
    else:
        # Default probe type if not specified
        probe_model = "i"
        probe_id = "i00"

    ## Get text header and dtype configuration based on probe type
    config = _config_text_header_dtype(probe_model[0] if probe_model else probe_type, file)

    ## Determine column mappings based on probe type
    cols = config.get("header", "").split(",")

    # Create renames mapping based on the header configuration

    ## Map date/time columns (keep one letter and add prefix to get ['_y', '_m', '_d', '_H', '_M', '_S'])
    len_date_cols = 6
    renames = {
        f"col{i}": f"_{date_col[0]}".removesuffix("(text)")
        for i, date_col in enumerate(cols[:len_date_cols], start=1)
    }

    ## Map data columns
    data_col_mapping = {
        "Ax": "Ax_counts",
        "Ay": "Ay_counts",
        "Az": "Az_counts",
        "Mx": "Mx_counts",
        "My": "My_counts",
        "Mz": "Mz_counts",
        # 'Battery': 'Battery',
        "Temp": "_Temp__",
        # 'P_counts': 'P_counts'
    }

    ## Process remaining columns based on header
    renames.update(
        {
            f"col{i}": data_col_mapping.get(field, field)
            for i, field in enumerate(cols[len_date_cols:], start=len_date_cols + 1)
        }
    )

    ## Not supported - write own plugin to able:
    # kwargs["slices"] = (
    #     {
    #         f"{col}": (cnt_range + [decimation],)
    #         for col in data_col_mapping  # .keys()
    #     }
    #     if cnt_range
    #     else None
    # )


    # Get data to Veusz allowing to save vsz without copying data
    ctx.ImportFileCSV(
        file,  # f"@i_{probe_n:>03}.TXT"
        renames=renames,
        rowsignore=rowsignore + cnt_range[0] if cnt_range else rowsignore,
        encoding=encoding,
        headermode=headermode,
        skipwhitespace=skipwhitespace,
        linked=True,
        **kwargs,
    )

    # Convertion variables to that used with hdf5 drawers
    ctx.SetDataExpression(
        "time__",
        "(lambda x: vf.rep2mean(x, ediff1d(x, to_end=0)!=0))(fdate([_y, _m, _d]) + 3600*_H + 60*_M + _S) + "
        "USE_timeShift_s",
        linked=True,
    )
    ctx.SetDataExpression("_t_ns__", "(time__ + 1230768000)*1E9", linked=True)

    if db and Path(db).is_file():
        ctx.ImportFileHDF5(
            db,
            [f"/{probe_id}/coef"],
            linked=True,
            namemap={
                f"/{probe_id}/coef/G/A": "Ag0",
                f"/{probe_id}/coef/G/C": "Cg",
                f"/{probe_id}/coef/H/A": "Ah0",
                f"/{probe_id}/coef/H/C": "Ch",
                f"/{probe_id}/coef/H/azimuth_shift_deg": "azimuth_shift_deg",
                f"/{probe_id}/coef/Vabs0": "coefs_Vabs0",
            },
        )
    else:
        # Load coefficients from hydra yaml configuration
        dir_raw = metadata.get_path_in_parents(file, env.dlc.raw_dir, target_is_dir=True)
        dir_cfgs = dir_raw / env.dlc.cfg_proc_dir / "run"  # "defaults" - legacy
        cfgs_existed, cfgs = metadata.select_cfgs(
            dir_cfgs=dir_cfgs, incl_type_nums={pcid_from_parts(**probe_info, b_raw=False).lower()}
        )
        if cfgs:
            print(f"=== Using {len(cfgs)}/{len(cfgs_existed)} user configurations in {dir_cfgs}")
            content = load_tcm_config(dir_cfgs / next(iter(cfgs.values())))
            renames = {"Ag": "Ag0", "Ah": "Ah0", "kVabs": "coefs_Vabs(numeric)"}
            if not "azimuth_shift_deg" in content["input"]["coefs"]:
                content["input"]["coefs"]["azimuth_shift_deg(numeric)"] = [180]
            for k, v in content["input"]["coefs"].items():
                try:
                    k = renames[k]
                except KeyError:
                    pass
                if isinstance(v, list):
                    if isinstance(v[0], list):
                        ctx.ImportString2D(
                            k,
                            "xrange 0.0 3.0\nyrange 0.0 3.0\n"
                            + "\n".join(" ".join(str(item) for item in v0) for v0 in v),
                        )
                    else:
                        ctx.ImportString(f"{k}(numeric)", "\n".join(str(item) for item in v))

    return (time_ranges,)
