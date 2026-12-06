from vsz_ctx import NaT
from types import SimpleNamespace
import logging
import numpy as np
import json
import re
from itertools import groupby
import vsz_ctx as ctx

try:
    import vsz_load  # Veusz flat; loaders (was vsz_add_data), builtins via vsz_ctx
except ImportError:  # package mode (tcm/tests): parent __init__ may not have flat-aliased it yet
    from . import vsz_load

l = logging.getLogger(__name__)

#: Legacy Veusz-name prefixes for loaded bin datasets; bin sizes come from the file, not from here
BIN_PREFIXES = ("", "bin_", *(f"bin{i}_" for i in range(2, 12)))
#: Finest bin keeps the ``""`` prefix only up to this averaging [s]; coarser minima start at ``"bin_"``
RAW_BIN_MAX_S = 5
#: Fallback bins [s] when the processed file carries no ``{type}_bin{N}s`` groups (docs: cfg.bins)
DEFAULT_BINS = {"": 2, "bin_": 600, "bin2_": 3600}
_BIN_GROUP_RE = re.compile(r"[iw]_bin(\d+)s")


def bins_from_sizes(sizes, max_bins=len(BIN_PREFIXES)) -> dict[str, int]:
    """``{veusz_prefix: bin_s}`` for ascending *sizes*, reserving ``""`` for a finest bin ≤5 s.

    Without such a high-rate bin there is no ``""`` key: the finest existing bin takes
    ``"bin_"``, then ``"bin2_"``, ``"bin3_"`, …
    """
    ordered = sorted(sizes)[:max_bins]
    prefixes = list(BIN_PREFIXES[: len(ordered) + 1])
    if ordered and ordered[0] > RAW_BIN_MAX_S:
        prefixes = prefixes[1:]
    return dict(zip(prefixes, ordered))


def bins_from_proc_nc(db, max_bins=len(BIN_PREFIXES)) -> dict[str, int]:
    """``{veusz_prefix: bin_s}`` for ``{type}_bin{N}s`` groups found in *db* (NC/H5).

    Makes the default ``cfg.bins`` follow the actually written ``out.dt_bins`` instead of the
    hardcoded legacy set. Prefixes only distinguish datasets in Veusz names (see
    :func:`bins_from_sizes` for the ``""`` rule). ``{}`` when the file is unreadable or has
    no bin groups (caller falls back to :data:`DEFAULT_BINS`).
    """
    try:
        import h5py
    except ImportError:
        l.warning("h5py unavailable — cannot inspect {} for bin groups", db)
        return {}
    try:
        with h5py.File(db, "r") as h:
            sizes = sorted({int(m.group(1)) for name in h if (m := _BIN_GROUP_RE.fullmatch(name))})
    except OSError:
        l.exception(f"cannot read bin groups from {db}")
        return {}
    if not sizes:
        return {}
    return bins_from_sizes(sizes, max_bins)


def _is_time_range(obj) -> bool:
    """Heuristic: *obj* looks like a time range (array of datetimes/NaT)."""
    try:
        arr = np.asarray(obj)
    except (TypeError, ValueError):
        return False
    return arr.dtype.kind in ("M", "m")


def _format_model_part(model) -> str:
    """Veusz-name model infix: ``""`` for plain inclinometers, ``_{model}`` otherwise."""
    return "" if model in ["i", ""] else f"_{model}"


def build_disp_devices_info(probes, ids_all, device_info) -> tuple:
    """Build drawer-facing ``DISPdevices_info`` from already-extracted device info.

    Maps each formatted device id in *ids_all* (``_i03``, ``_i_p06``, ...) back to its
    probe key and stores the extracted dict (``metadata._meta_array_to_dict``) itself —
    no conversion back to the raw ``info_devices`` array layout. Non-dict values
    (legacy raw arrays) pass through as lists.
    :return: (``{id_without_underscore: info_dict}``, ``{formatted_id: None}`` order)
    """
    id_to_device_key = {}
    if isinstance(probes, dict):
        for pid, probe in probes.get("devices", {}).items():
            try:
                formatted = "_{type}{_model}{number:02d}".format(
                    **probe, _model=_format_model_part(probe["model"])
                )
            except (KeyError, TypeError, ValueError):
                continue
            id_to_device_key[formatted] = pid

    if not isinstance(device_info, dict):
        device_info = {}

    meta_devices, order = {}, {}
    for id_to_load in ids_all:
        dev_key = id_to_device_key.get(id_to_load)
        val = device_info.get(dev_key) if dev_key is not None else None
        if val is None:
            val = device_info.get(id_to_load[1:])
        if val is None:
            # Last resort: substring match among device-info keys (legacy meta-file keys).
            for key, candidate in device_info.items():
                if key != "zone" and isinstance(key, str) and key in id_to_load[1:]:
                    val = candidate
                    break
        if val is None:
            continue
        order[id_to_load] = None
        meta_devices[id_to_load[1:]] = val if isinstance(val, dict) else list(val)
    return meta_devices, order


def vsz_draw_init_tcm(
    probes,
    *args,
    time_range=None,
    cfg=None,
    cus=None,
    b_old_format_in_h5: bool = True,
    meta_devices_all=None,
):
    """Load processed TCM data to draw with default drawer `vsz_drawer.py`

    Device info is taken from ``cus.DISPdevice_info`` (already extracted in the loader),
    which removes the repeated probe extraction from the raw meta file.

    Set needed inclinometers IDs for types of devices:
    - cus.USE_bursts: inclinometers working in burst mode
    - ids.i: all inclinometers (burst and continuous),
    - ids.w: wave gauges
    Note: to easier distinguish probe in veusz object names (and replace probe names later) we use in
    probe names "_"-prefix and probe number suffix formatted as 2 digits filled left with 0
    f'_{n}' for n in 'i03,i04,i19,i37,i38,i_p06,i_p05'.split(',')
    :param probes:
    :param time_range:
    :param cfg:
    - db,
    - bins: bin average intervals and corresponding data names prefixes, defaults to [s]:
    {"": 2, "bin_": 600, "bin2_": 3600}.
    - other fields
    :param cus: holds ``DISPdevice_info`` (extracted device info incl. ``zone``)

    You can exclude high resolution data to load/edit faster
    :param b_old_format_in_h5: , defaults to True
    :param meta_devices_all: deprecated raw meta dict, only used to (re)build
    ``cus.DISPdevice_info`` when it is missing (backwards compatibility)
    :globals: cruise_dir, ...
    :retrun: probe IDs and dict of their order:
    - i,
    - ip,
    - p,
    - w,
    - order,
    Updates cus with USE_bursts, DISPdevices_info,
    Updates cfg with:
    - disp_time_range,
    - bins_w,
    - bin0name


    """
    # Resolve positional/keyword arguments (backwards- and forwards-compatible).
    positional = list(args)
    meta_candidate = None
    for arg in positional:
        if isinstance(arg, dict):
            meta_candidate = arg
        elif hasattr(arg, "bins") and hasattr(arg, "db"):
            if cfg is None:
                cfg = arg
        elif hasattr(arg, "add") or hasattr(arg, "add_later"):
            if cus is None:
                cus = arg
        else:
            if time_range is None:
                time_range = arg
    if meta_devices_all is None:
        meta_devices_all = meta_candidate
    if time_range is None:
        time_range = np.array([], dtype="datetime64[s]")
    if cfg is None or cus is None:
        raise TypeError("vsz_draw_init_tcm requires cfg and cus")

    # Reuse the already-extracted device info from the loader; rebuild it from a raw
    # meta dict only when it is missing (backwards compatibility).
    if cus is not None and not (
        isinstance(getattr(cus, "DISPdevice_info", None), dict)
        and any(isinstance(v, dict) and "p" in v for v in cus.DISPdevice_info.values())
    ):
        if isinstance(meta_devices_all, dict):
            try:
                try:
                    import metadata as _metadata
                except ImportError:
                    from . import metadata as _metadata
                extracted = _metadata.extract_devices_info(
                    meta_devices_all, probes.get("devices", {}) if isinstance(probes, dict) else {}
                )
                base = {"zone": "UTC"}
                base.update(extracted)
                cus.DISPdevice_info = base
            except Exception:
                l.exception("could not build DISPdevice_info from meta_devices_all")

    ids = SimpleNamespace(i=[], ip=[], p=[], w=[], order={})
    if b_old_format_in_h5:
        format_model_part_old = lambda model: "" if model in ["i", ""] else model
        ids_i_old = [  # f'_i{i}' for n in ''.split(',') if n '5,19,11,15'
            "_{type}{_model}{number:02d}".format(**probe, _model=format_model_part_old(probe["model"]))
            for pid, probe in probes["devices"].items()
            if pid
        ]
    ids.i = [  # f'_i{i}' for n in ''.split(',') if n '5,19,11,15'
        "_{type}{_model}{number:02d}".format(**probe, _model=_format_model_part(probe["model"]))
        for pid, probe in probes["devices"].items()
        if pid
    ]
    _ = set(f"_{k}" for k, v in probes["devices"].items() if hasattr(v, "get") and v.get("w"))
    if _:
        print(f"Devices in burst mode found from metadata: {_}")
        cus.add_later(USE_bursts=_ & set(ids.i))  # Set which of ids.i is in burst mode  | {"_i04"}
    else:
        cus.add_later(USE_bursts=set())
        # todo: autoget and use pulse ratio

    ids.w = [pid for pid in ids.i if pid.startswith("_w")]
    if ids.w:
        ids.i = [pid for pid in ids.i if not pid.startswith("_w")]
        # f'_w{int(n):02d}' for n in ''.split(',') if n]

    print(f"Prepare processed data for inclinometers {ids.i} & wavegauges {ids.w}")
    # Load all devices info {id: extracted info dict} ({id: point, bottom, depth, symbol, ...})

    # Get probes from `info_devices.json` config to draw in that order, after loading from `hdf5`
    ids.order = {}  # temporary dict is for uniqueness: will be converted to list
    ids_all = ids.i + ids.w
    device_info = getattr(cus, "DISPdevice_info", None) if cus is not None else None
    if not isinstance(device_info, dict):
        device_info = {}

    meta_devices, ids.order = build_disp_devices_info(probes, ids_all, device_info)

    # Flat single-device info (no nested per-device dict): use it for the first device.
    if not meta_devices and isinstance(device_info, dict) and "p" in device_info and ids_all:
        id_to_load = ids_all[0]
        ids.order[id_to_load] = None
        meta_devices[id_to_load[1:]] = device_info

    print("Info loaded from info_devices.json:", meta_devices)
    if cus is not None:
        if hasattr(cus, "add"):
            cus.add(DISPdevices_info=meta_devices, comments="p, b, d, s, c, r, t, T")
        else:
            cus.DISPdevices_info = meta_devices

    ids.ip = [n for n in ids.i if n.startswith("_i_p")]
    # names different from ids.i to combine with
    ids.p = [n.replace("i_p", "p") for n in ids.ip]
    # For inclinometers with pressure sensor put pressure graphs before velocities
    ids.order = [i for n in ids.order for i in ([ids.p[ids.ip.index(n)], n] if n in ids.ip else [n])]
    # ids.order = [i for n in ids.order for i in ([n, ids.p[ids.ip.index(n)]] if n in ids.ip else [n])]
    print("Devices draw order:", ids.order)

    # Loading

    ## Define bin averaged data to load

    if cfg.bins is None:
        # Follow the bins actually written to the processed file; legacy set only as fallback
        cfg.bins = bins_from_proc_nc(cfg.db) or DEFAULT_BINS
    # Use raw data sampling frequency if time range is small
    if any(np.isfinite(time_range)) and len(time_range) >= 2 and time_range[-1] is not NaT:
        dtime_range_s = np.diff(time_range).astype("m8[s]").astype(int).item()
        # <=> np.subtract(*time_range[::-1]).astype(int).item()

        # Exclude too big bins for our time range
        cfg.bins = {n: dt for n, dt in cfg.bins.items() if dt < dtime_range_s / 2}
        if dtime_range_s <= 3600 or not cfg.bins:  # < 1H  # may be need < 10min
            cfg.bins = {"": 0}  # , 'bin_': 2  # 0 means raw data sampling frequency
    else:
        dtime_range_s = None
    # todo: make needed averaging in Veusz if not found in db-data

    cfg.bins_w = cfg.bins if any(ids.w) or any(ids.p) else {}

    if cus.postponed["USE_bursts"]:
        cfg.bins["binB_"] = 1800
        if dtime_range_s and cfg.bins["binB_"] and dtime_range_s < cfg.bins["binB_"]:
            cus.add_later(USE_bursts=set())
    cus.add_postponed()
    _ = len(cfg.bins)
    # Define variables containing names of minimum and burst or (else) max bin for incl/wavegauges
    if _ > 1:
        cfg.bin0name, cfg.bin_burst_name = list(cfg.bins)[:: (_ - 1)]  # 'bin2_'
    else:
        cfg.bin0name = cfg.bin_burst_name = list(cfg.bins)[0]

    # - inclinometers

    # load db with one table for all devices if binned data will be needed

    b_one_table = cfg.db.stem.endswith(".proc")  # still may load other db with separate table for each device
    cfg.b_one_table = b_one_table
    b_load_all_data = False
    if b_load_all_data:
        # try:
        #     ImportFileHDF5(
        #         db,
        #         [f"/i_bin{dt_s}s/table"],
        #         linked=True,
        #         namemap={
        #             f"/i_bin{dt_s}s/table/index": "t_ns",
        #             **{
        #                 f"/i_bin{dt_s}s/table/Pressure{idci}": f"P{idc}"
        #                 for idci, idc in zip(ids.ip, ids.p)
        #             },
        #             **{
        #                 f"/i_bin{dt_s}s/table/{prm}{idci}": f"{prm}{idci}"
        #                 for idci in ids.i
        #                 for prm in ("u", "v", "Temp")
        #             },
        #         },
        #         prefix=bin,
        #     )
        # except Exception as e:
        #     print("Can not load", f"/i_bin{dt_s}s/table", "from", db)
        #     raise e

        # # - wave gauges
        # if any(ids.w):
        #     # cfg.bins_w = {'': 2, 'bin_': 300, 'bin2_': 3600}
        #     print("Loading", ids.w, "from", db)
        #     namemap = {
        #         f"/w_bin{dt_s}s/table/{v}{'' if v == 'index' else idc}": "".join(
        #             bin,
        #             'P' if v == 'Pressure' else 't_ns' if v == 'index' else v,
        #             '_w' if v == 'index' else idc
        #         )
        #         for idc in ids.w
        #         for v in ("Pressure", "Temp", "index")
        #         for bin, dt_s in cfg.bins_w.items()
        #     }
        #     ImportFileHDF5(
        #         db,
        #         [f"/w_bin{dt_s}s/table" for dt_s in cfg.bins_w.values()],
        #         linked=True,
        #         namemap=namemap,
        #     )
        #     print(namemap)

        # try:
        #     TagDatasets(
        #         "loaded",
        #         [
        #             f"{bin}{param}{pid}"
        #             for pid in ids.i
        #             for param in ("u", "v", "Temp")
        #             for bin in cfg.bins
        #         ]  # inclinometers
        #         + [
        #             f"{bin}{param}{pid}"
        #             for pid in ids.w
        #             for param in (["P"] if pid in ids.p else ("P", "Temp"))
        #             for bin in cfg.bins_w
        #         ]  # wave gauges
        #         + [
        #             f"{bin}t_ns{sfx_w}"
        #             for sfx_w, bins in (("", cfg.bins), ("_w", cfg.bins_w))
        #             for bin in bins
        #             if pid not in ids.p and cfg.bins[bin]
        #         ],  # indexes
        #     )  # todo: add all f't_ns{pid}' when not cfg.bins[bin]
        # except Exception as e:
        #     print("TagDatasets Error: ", e)
        pass
    elif ids_all:
        params = (["u", "v"] if ids.i else []) + ["Temp"]
        for is_binning, ub in groupby(cfg.bins.items(), lambda x: x[1] > 0):
            if is_binning:  # bin > 0
                cols_name_map = {cfg.t_orig_name: cfg.t_name}
                if b_one_table:
                    h5_group_to_bin_prefix = {
                        f"{'i' if ids != ids.w else 'w'}_bin{dt_s}s": bin for bin, dt_s in ub
                    }
                    top_groups = list(h5_group_to_bin_prefix.keys())

                    if cfg.db.suffix == ".h5":
                        if b_old_format_in_h5:
                            for idci, idci_old in zip(ids.i, ids_i_old):
                                for prm in params:
                                    cols_name_map[f"{prm}{idci_old}"] = f"{prm}{idci}"
                        else:
                            for idci in ids.i:
                                for prm in params:
                                    cols_name_map[f"{prm}{idci}"] = f"{prm}{idci}"  # need?
                        for id_p, idc in zip(ids.ip, ids.p):
                            cols_name_map[f"Pressure{id_p}"] = f"P{idc}"
                        # if any(ids.w) or any(ids.p):
                        #     # - wave gauges

                    else:
                        cols_name_map.update({f"{prm}": f"{prm}" for prm in params})
                        # if len(probes["devices"]) > 1 else params
                        for id_p in ids.p:
                            cols_name_map[f"Pressure{id_p}"] = f"P{id_p}"
                        cols_name_map["probe"] = "probe"
                else:
                    h5_group_to_bin_prefix = {
                        f"{pid.removeprefix('_')}bin{dt_s}s": (bin, pid)
                        for bin, dt_s in ub
                        for pid in ids_all  # ids.i
                    }
                    top_groups = list(h5_group_to_bin_prefix.keys())
                    cols_name_map.update({f"{prm}": f"{prm}" for prm in params})
                    # if len(probes["devices"]) > 1 else params
                    for id_p in ids.p:
                        cols_name_map[f"Pressure{id_p}"] = f"P{id_p}"
                if any(ids.w):
                    top_groups += [f"w_bin{dt_s}s" for bin, dt_s in ub]

                def f_table_cols_fmt(col, device_id):
                    """Add prefixes / suffixes for columns of each grp_d group"""
                    if b_one_table:
                        bin = h5_group_to_bin_prefix[device_id]
                        if device_id in ids.w:
                            if col == cfg.t_orig_name:  # 't_ns'?
                                prefix = ""
                                sfx = "_w"
                            else:
                                prefix = "w_"
                                sfx = ""
                        else:
                            prefix = ""
                            sfx = ""
                    else:
                        prefix = ""
                        bin, device_id = h5_group_to_bin_prefix[device_id]
                        sfx = device_id

                    return f"{prefix}{bin}{col}{sfx}"

                db_for_bin = cfg.db
            else:  # no binning (bin = 0 means this): loading from *.proc_noAvg.h5 db
                cols_name_map = {cfg.t_orig_name: cfg.t_name, **dict(zip(params, params))}
                if ids.p or ids.w:
                    cols_name_map["Pressure"] = "P"
                top_groups = {pid.removeprefix("_") for pid in ids_all}  # ids.i

                def f_table_cols_fmt(col, device_id):
                    """Add prefixes / suffixes for columns of each grp_d group"""
                    # old: col_out = col.replace("ip", "i_p").replace("ib", "i_b")
                    if col == "P":
                        device_id = device_id.replace("i_", "")
                    return f"{col}_{device_id}"

                db_for_bin = cfg.db.with_name(
                    cfg.db.name.replace(
                        ".proc." if len(probes["devices"]) > 1 else ".proc_Avg.",
                        ".proc_noAvg.",
                        1,
                    )
                )
            existed_devs, time_range_raw, i_ranges = vsz_load.veusz_load_hdf5(
                db_for_bin,
                top_groups,
                grp_d={"table": cfg.group_data},  # veusz_load_hdf5 defaults
                cols_namemap={"table": cols_name_map},
                grp_d_rename_funs={"table": f_table_cols_fmt},
                time_range=time_range,
                time_shift_s=cus.USE_timeShift_s,
                decimation=probes.get("decimation"),
            )
    else:
        time_range_raw = np.array([np.datetime64("NaT"), np.datetime64("NaT")])
    # Simplify loaded data indexing expressions in Veusz document environment
    if b_one_table and cfg.db.suffix != ".h5":
        ctx.AddCustom("import", "types", "SimpleNamespace")
        cus.iprobe = f'SimpleNamespace(**{{f"_{{k}}": i for i, k in enumerate(DATA("{probe_column_name(cfg.bin0name)}"))}})'
        cfg.fpix = lambda pid: f"[iprobe.{pid}]" if pid != "_Wind" else pid
        cfg.fpix_is_identity = False
    else:
        cfg.fpix = lambda x: x
        cfg.fpix_is_identity = True

    # Set not defined `time_range` elements from raw time range
    if not any(np.isfinite(time_range)):
        time_range = time_range_raw
    elif len(time_range_raw) == 2:
        time_range = np.where(np.isnat(time_range), time_range_raw, time_range)

    # Calculation
    # ###########
    if any(ids.p):
        ids.w += ids.p
    if ids.w:
        bin_max_w = list(cfg.bins_w)[-1]

    # separately for inclinometers and wave gauges
    for devs, sfx_w, ub, bin0 in [  # devices, w suffix for wave gauges, bins to use, name of min bin
        (ids.i, "", cfg.bins, cfg.bin0name),  # inclinometers
        (ids.w, "w", *((cfg.bins_w, next(iter(cfg.bins_w))) if ids.w else ([], None))),  # wave gauges
    ]:
        # Pid time suffix needed if loaded data is not of one device per type (w/i) or data is not combined
        b_t_sfx_is_pid = not b_one_table  # not (b_one_table and (bin0 or (ub and ub[bin0])))?
        t_sfx = (devs[0] if devs else None) if b_t_sfx_is_pid else ("_w" if sfx_w else "")
        for i_bin, bin in enumerate(ub):
            if (
                not bin
            ):  # raw / finest sampling bin only ("" prefix); binned bins always go through the branch below
                ## Minimum/no bin
                if t_sfx is not None:
                    ctx.SetDataExpression(
                        "dt" if not bin else f"{bin[:-1]}{sfx_w}",
                        f"min(diff({bin}{cfg.t_name}{t_sfx}[:3])){cfg.t_mul}",
                        linked=True,
                    )
                # Intervals for each device
                for i_pid, pid in enumerate(devs):
                    if b_t_sfx_is_pid:
                        t_sfx = pid
                    if sfx_w:
                        try:
                            _w = ""
                            ip = ids.p.index(pid)
                        except ValueError:  # pid is not in list
                            _w = "_w"
                            ctx.SetData2DExpression(
                                f"iUseAuto{pid}",
                                f"[flatnonzero(isfinite({bin0}P{cfg.fpix(pid)}))[[0,-1]]]",
                                linked=True,
                            )
                            ctx.SetData2DExpression(
                                f"iu{pid}",
                                f"vf.min_range_2d(atleast_2d(vf.i_positive(vf.i_use({cfg.t_name}_w, "
                                f"USEtime{pid}, t_shift_s=USE_timeShift_s, t_units='{cfg.t_orig_units}'), "
                                f"{cfg.t_name}_w.size)), iUseAuto{pid})",
                                linked=True,
                            )
                        ctx.SetDataExpression(
                            f"mean_P{pid}",
                            f"nanmean({bin_max_w}P{cfg.fpix(pid)}[sl_({bin_max_w}iu{pid if _w else ids.ip[ip]})])",
                            linked=True,
                        )
                    else:
                        ctx.SetData2DExpression(
                            f"iUseAuto{pid}",
                            f"[flatnonzero(isfinite({bin}u{cfg.fpix(pid)}))[[0,-1]]]",
                            linked=True,
                        )
                        ctx.SetData2DExpression(
                            f"iu{pid}",
                            f"vf.min_range_2d(atleast_2d(vf.i_positive(vf.i_use({cfg.t_name}{t_sfx}, "
                            f"USEtime{pid}, t_shift_s=USE_timeShift_s, t_units='{cfg.t_orig_units}'), "
                            f"{cfg.t_name}{t_sfx}.size)), iUseAuto{pid})",
                            linked=True,
                        )
                        # ctx.SetData2DExpression(
                        #     f"iu{pid}",
                        #     f"searchsorted({bin}{ cfg.t_name}{t_sfx}, (float64(array(DISPtime, 'datetime64[ns]'))) - "
                        #     f"USE_timeShift_s*1E9) if len(DISPtime)>0 else [[0, {bin}{ cfg.t_name}{sfx_w}.size]]",
                        #     linked=True
                        # )
                        ctx.SetDataExpression(
                            f"time_span{pid}",
                            f"around(vf.dt64s2vsz({bin}{cfg.t_name}{t_sfx}[sl_(iu{pid})][[0, -1]]{cfg.t_mul} + "
                            "USE_timeShift_s) / 60) * 60",
                            linked=True,
                        )
            elif devs:
                ## Binning
                for pid in devs:
                    # - other bins data:
                    t_sfx = ("_w" if sfx_w else "") if b_one_table else pid

                    if sfx_w:
                        try:
                            _w = ""
                            ip = ids.p.index(pid)
                        except ValueError:  # pid is not in list
                            _w = "_w"
                    else:
                        _w = ""
                    # Suffix is used if we've loaded not combined bin0name data:
                    t0sfx = pid if b_t_sfx_is_pid else _w

                    ctx.SetData2DExpression(
                        f"{bin}iu{pid}",
                        (
                            f"[searchsorted({bin}{cfg.t_name}{t_sfx}, {bin0}{cfg.t_name}{t0sfx}[int32(clip("
                            f"iu{pid}[0], 0, {bin0}{cfg.t_name}{t0sfx}.size - 1))]) + int32([0, -1])]"
                        ),
                        linked=True,
                    )
                    # Mininum interval of all devs
                    ctx.SetData2DExpression(
                        f"{bin}iu_cmn{pid}",
                        (
                            f"[searchsorted({bin}{cfg.t_name}{t_sfx}, vf.vsz2dt64s(time_span_i_common)"
                            f".astype(int){f'/(1{cfg.t_mul})' if cfg.t_mul else ''}) + int32([0, -1])]"
                        ),
                        linked=True,
                    )

                    # Time for individual devices
                    ctx.SetDataExpression(
                        f"{bin}t0st{pid}",
                        f"vf.dt64s2vsz({bin}{cfg.t_name}{t_sfx}[sl_({bin}iu{pid})]{cfg.t_mul}) + USE_timeShift_s",
                        linked=True,
                    )

                    ctx.SetDataExpression(
                        f"{bin}Vabs{pid}",
                        f"absolute({bin}u{cfg.fpix(pid)}+1j*{bin}v{cfg.fpix(pid)})[sl_({bin}iu{pid})]",
                        linked=True,
                    )
                    ctx.SetDataExpression(
                        f"{bin}Vdir{pid}",
                        f"vf.wrap_dir(degrees(arctan2({bin}u{cfg.fpix(pid)}, {bin}v{cfg.fpix(pid)})[sl_({bin}iu{pid})]), disp_central_dir)",
                        linked=True,
                    )
                ctx.SetDataExpression(
                    f"{bin[:-1]}{sfx_w}",
                    f"min(diff({bin}{cfg.t_name}{t_sfx}[:3])){cfg.t_mul}",
                    linked=True,
                )
    ctx.SetDataExpression(
        "time_span_i",
        "(lambda time_st, time_en: [min(time_st), max(time_en)])(*column_stack(({})))".format(
            "".join(f"time_span{pid}, " for pid in ids.i)
        ),
        linked=True,
    )
    ctx.SetDataExpression(
        "time_span_i_common",
        "(lambda time_st, time_en: [max(time_st), min(time_en)])(*column_stack(({})))".format(
            "".join(f"time_span{pid}, " for pid in ids.i)
        ),
        linked=True,
    )
    ctx.SetDataExpression(
        "disp_time_span",
        "vf.dt64s2vsz(array(DISPtime[0], 'M8[s]')) if len(DISPtime)>0 else time_span_i",
        linked=True,
    )
    # Burst data
    for pid in cus.USE_bursts:
        # Suffix is needed for bins which corresponding loaded data is not combined
        t0sfx = "" if b_one_table and cfg.bins[cfg.bin0name] else pid
        t_sfx = "" if b_one_table else pid
        ctx.SetData2DExpression(
            f"binB_iu{pid}",
            f"[searchsorted(binB_{cfg.t_name}{t_sfx}, {cfg.bin0name}{cfg.t_name}{t0sfx}[int32("
            f"clip(iu{pid}[0], 0, {cfg.bin0name}{cfg.t_name}{t0sfx}.size - 1))]) + int32([0, -1])]",
            linked=True,
        )
        ctx.SetDataExpression(
            f"binB_t0st{pid}",
            f"vf.dt64s2vsz(binB_{cfg.t_name}{t_sfx}[sl_(binB_iu{pid})]{cfg.t_mul} + USE_timeShift_s)",
            linked=True,
        )
        ctx.SetDataExpression(
            f"disp_ones_burst_st{pid}",
            f"ones_like({cfg.bin_burst_name}t0st{pid}) if '{pid}' in USE_bursts else []",
            linked=True,
        )

    ctx.SetDataExpression(
        "disp_central_dir",
        "0  # f(lambda result: result + (-180 if result > 0 else 180), f(lambda angle, n: "
        "floor_divide(360,n)*(floor_divide(n*(angle + 180) + 180, 360)%n), "
        f"mean_bin_Vdir{ids.i[0] if ids.i else 0}, 4))",
        linked=True,
    )

    # Propose default time range for vsz_drawer:
    #  time_range, for time_range > 1D rounded to hours + 1h to edges
    if any(np.isfinite(time_range)):
        cfg.disp_time_range = np.array(time_range, "M8[s]")
        t_float = cfg.disp_time_range.astype(np.float64)
        cfg.disp_time_range += np.array(
            (
                [0 if r == 0 else (a - r) for a, r in zip([-3600, 3600], t_float % 3600)]
                if np.diff(t_float) > 24 * 3600  # time range > np.timedelta64(1, "D")
                else 0
            ),
            "m8[s]",
        )
    else:
        cfg.disp_time_range = []

    return ids


def probe_column_name(bin0name) -> str:
    """Veusz dataset holding device ids: ``{bin0name}probe`` (plain ``"probe"`` for the legacy fine bin)."""
    return f"{bin0name}probe"


def pick_vector_bins(bins, graph_width_scale, dtime_range_s, vector_count_min=24, vector_density_max=4):
    """Prefixes of (main, background) averaged bins for the vectors page.

    Picks the coarsest bin that still yields ``vector_count_min`` main vectors, but no
    denser than ``vector_density_max`` vectors per cm, then the next finer bin as
    background, so used bins follow the graph width scale at any (arbitrary, ascending)
    ``bins``: wide graphs (large scale) skip mushy-dense mains, narrow graphs keep the
    count-based pair.
    :param bins: {Veusz prefix: averaging interval [s]}, e.g. ``{"": 2, "bin_": 600}``
    :param graph_width_scale: [cm/s] final ``cfg_plot.graph_width_scale``
    :param dtime_range_s: [s] displayed time range
    :param vector_count_min: want at least this many main vectors on the page (tuned in drawer cfg)
    :param vector_density_max: ... but no more than this many main vectors per cm of graph width
    :return: (main prefix, background prefix or None when main is already the finest bin)
    """
    if not bins:
        return None, None
    order = sorted(bins, key=lambda key: bins[key])
    positive = [key for key in order if bins[key] > 0]
    ceil = (dtime_range_s / vector_count_min) if np.isfinite(dtime_range_s) else np.inf
    floor = (
        1 / (graph_width_scale * vector_density_max)
        if np.isfinite(graph_width_scale) and graph_width_scale > 0
        else 0
    )
    ok = [key for key in positive if bins[key] <= ceil and bins[key] >= floor]
    if not ok:  # density target unreachable on narrow graphs: keep the count-based pair
        ok = [key for key in positive if bins[key] <= ceil]
    main = ok[-1] if ok else order[0]
    finer = [key for key in order if bins[key] < bins[main]]
    return main, (finer[-1] if finer else None)
