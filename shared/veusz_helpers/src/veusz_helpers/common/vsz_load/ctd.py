import vsz_ctx as ctx


import h5py
import numpy as np


def veusz_load_hdf5_ctd_profile(
    file,
    time_range,
    device=None,
    time_shift_s: int = 0,
    n_runs=1,
    params_d=None,
    renames_no_prefix={
        "table_log": {"index": "DateSt", "rows": "downcast_len"},
        "table": {"O2": "O2sat", "Turb": "Turb_nof", "Fluor": "ChlA_nof"},  # 'Pres': 'Pres_NoSep',
    },
    prefix_d={
        "table_log": "_log_",
        "table": "_",
    },
    fun_custom=None,
) -> None:
    """
    Find integer index slice from specified time range and loads data needed to draw "Zabor".
    Intended to be executed in caller's vsz workspace
    :param file: hdf5 data file with data table and log table
    :param time_range: any 2-element sequence convertible to datetime64 array in displaying zone. If 2nd
    element is not finite, then searches row >= 1st time in table_log and get time_en at n_runs-th row after
    found row. After we have 2 finite time values, the program searches indexes of rows in data table.
    :param time_shift_s: shift in seconds You'll add to loaded time to display data, here used to set input range correctly
    :param params_d: columns to load from each table. For example {
        "table_log": ["index", "DateEnd", "rows"]
        + [f"{p}_{sfx}" for p in "Lat Lon DepEcho".split() for sfx in ["st", "en"]],
        "table": "index Pres Temp Cond Sal O2 O2ppm Turb Fluor".split(),
    }
    :param renames_no_prefix:
    :param prefix_d:
    :param fun_custom: in not None, then return result of executing this function instead exec Veusz commands.
    Function receives:
    - h: opened file handle,
    - i_ranges = {
        "table_log": [log_i_st, log_i_st + n_runs],
        "table": [i_time_st, i_time_st + len_last_run]
    },
    - time_range_raw

    Usage: insert next rows into top of vsz (and delete old ImportFileHDF5...):
    # Next 8 rows will be replaced by the hard to edit code if You save the file in Veusz's GUI!
    ### Loading part of hdf5 data using time range ###
    # (method can also be used to load any vsz inside this)
    >> from pathlib import Path; from sys import argv
    >> time_range_selector_file = Path(argv[1]).parent / 'time_range_selector.vsz'
    >> exec(compile(time_range_selector_file.read_text(), time_range_selector_file, 'exec'))
    >> import_hdf5(['2020-08-19T21:59:22', '2020-08-20T05:04:00'], r'../200819_AI56.h5', 'CTD_Idronaut_OS316#494')
    """
    # or '{type}_{model}#{id}'.format_map(probe).replace(' ', '_')
    grp_d = {"table": f"/{device}/table/", "table_log": f"/{device}/logRuns/table/"}
    if params_d is None:
        params_d = {tbl: [] for tbl in grp_d}

    with h5py.File(file, "r") as h:
        try:
            tbl_cols_exist = {tbl: h[grp_d[tbl]].dtype.fields.keys() for tbl in params_d}
        except KeyError as e:

            def safe_inspect_h5(file: str):
                """Safely enumerate all accessible paths in HDF5 file"""
                accessible_paths = []

                def visitor(name, obj):
                    accessible_paths.append((name, type(obj).__name__, getattr(obj, "shape", "N/A")))

                with h5py.File(file, "r") as h:
                    h.visititems(visitor)

                print("Accessible HDF5 paths:")
                for name, obj_type, shape in accessible_paths:
                    print(f"/{name} ({obj_type}): {shape}")

                return accessible_paths

            # Run diagnostic
            paths = safe_inspect_h5(file)
            print(f"Error: {e}. Only following paths exist ", "\n".join(paths))

        log_index = h[grp_d["table_log"]]["index"]
        if not np.isfinite(time_range[-1]):
            if np.isfinite(time_range[0]):  # loading n runs
                time_range_raw0 = np.int64(np.array(time_range[0], "M8[ns]") - np.timedelta64(time_shift_s, "s"))
                # Better time accuracy is in log file:
                log_i_st = np.searchsorted(log_index, time_range_raw0)
                if log_i_st < log_index.size:
                    log_i_en = log_i_st + n_runs - 1
                    if log_i_en >= log_index.size:
                        log_i_en = log_index.size - 1
                        print("len(table_log) exceeded => get slice to last element")
                else:
                    print("len(table_log) exceeded => get last element")
                    log_i_en = log_i_st = log_index.size - 1

                i_ranges = {"table_log": [log_i_st, log_i_en + 1]}
                time_range_raw = log_index[[log_i_st, log_i_en]]
                try:
                    # last time may be too far, so not used (to do: remove it):

                    # print('Start to next start (raw time):', np.array(time_range_raw, 'M8[ns]'))
                    # i_ranges['table'] = np.searchsorted(h[grp_d['table']]['index'], time_range_raw).tolist()

                    # Start row of 1st run (and last if n_runs > 1):
                    i_time_st = np.searchsorted(
                        h[grp_d["table"]]["index"],
                        time_range_raw[0] if log_i_st == log_i_en else time_range_raw,
                    )
                    # length of last run
                    len_last_run = (
                        h[grp_d["table_log"]]["rows"][log_i_en]
                        + h[grp_d["table_log"]]["rows_filtered"][log_i_en]
                    )
                    # add it to start row of last run (to next start or data end):
                    i_ranges["table"] = (i_time_st + [0, len_last_run]).tolist()

                except IndexError:
                    print("len(table) exceeded => set slice to last element")
                    time_range_raw = np.int64([log_index[log_i_st], h[grp_d["table"]]["index"][-1]])
                    i_ranges["table"] = [
                        np.searchsorted(h[grp_d["table"]]["index"], time_range_raw[0]),
                        None,
                    ]
                # output (displaying) time zone:
                time_range = time_range_raw + np.timedelta64(time_shift_s, "s")
            else:
                time_range_raw = time_range
                i_ranges = {
                    grp: np.int64([0, h[grp_d["table"]]["index"].size - 1]) for grp, tbl_path in grp_d.items()
                }
        else:  # loading specified interval
            try:
                time_range_raw = np.int64(np.array(time_range, "M8[ns]") - np.timedelta64(time_shift_s, "s"))
                # if not limit:
                i_ranges = {
                    grp: np.searchsorted(h[tbl_path]["index"], time_range_raw).tolist()
                    for grp, tbl_path in grp_d.items()
                }
            except Exception as e:
                time_range_raw = time_range
                i_ranges = {
                    grp: np.int64([0, h[grp_d["table"]]["index"].size - 1]) for grp, tbl_path in grp_d.items()
                }
        if fun_custom:
            return fun_custom(h, i_ranges, grp_d, time_range_raw)
        else:
            for tbl in grp_d:
                _ = params_d[tbl]
                params_d[tbl] = list(tbl_cols_exist[tbl] if not _ else set(_) & tbl_cols_exist[tbl])
            ctx.SetData("_log_Lats_st", h[grp_d["table_log"]]["Lat_st"])
            ctx.SetData("_log_Lons_st", h[grp_d["table_log"]]["Lon_st"])
            ctx.SetData(
                "_log_t64s_st",
                np.int64(np.array(log_index, "M8[ns]").astype("M8[s]")) + time_shift_s,
            )
    print(f"corresponding data indices in {file}:", i_ranges)
    if not fun_custom:
        ctx.ImportFileHDF5(
            str(file),
            [f"{grp_d[t]}{p}" for t, pp in params_d.items() for p in pp] + ["/map"],
            linked=True,
            namemap={f"{grp_d[t]}{p}": f"{prefix_d[t]}{p}" for t, pp in params_d.items() for p in pp},
            slices={f"{grp_d[t]}{p}": (i_ranges[t] + [None],) for t, pp in params_d.items() for p in pp},
            renames={
                f"{prefix_d[t]}{p}": f"{prefix_d[t]}{p_new}"
                for t, remap in renames_no_prefix.items()
                for p, p_new in remap.items()
            },
        )

        # Add tag "loaded"
        for tbl, remap in renames_no_prefix.items():
            cols_set = set(tbl_cols_exist[tbl])
            remap_checked = remap.copy()
            for p in remap.keys():
                if p in cols_set:
                    params_d[tbl].remove(p)
                else:
                    del remap_checked[p]
            params_d[tbl].extend(remap_checked.values())
        ctx.TagDatasets(
            "loaded",
            [f"{prefix_d[t]}{p}" for t, pp in params_d.items() for p in pp]
            + ["_log_Lats_st", "_log_Lons_st", "_log_t64s_st", "_log_downcast_len"],
        )
    return time_range