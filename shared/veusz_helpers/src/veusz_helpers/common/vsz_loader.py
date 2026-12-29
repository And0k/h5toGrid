"""
Globals used:
- parent: Path of executed file
- basename: vsz file base name
parent.name dir string (or basename with bigger priority) is used to get interval [s] of data to load.
Before digits and after units may be any characters that will not be used here (see re_dt)
Date units: years 'Y', months 'M', weeks 'W', and days 'D',
time units: hours 'h', minutes 'm', seconds 's'
"""
import importlib

# import importlib.util
import logging
import re
import sys
from dataclasses import dataclass
from functools import partial
from itertools import dropwhile
from pathlib import Path
from time import strptime

import layout_env as env
import metadata
import numpy as np
import vsz_ctx
import vsz_func as vf
import vsz_load.ctd
import vsz_load.meteo
import vsz_names
from data_layout import device_ids as dli
from vsz_ctx import NaT
from vsz_draw_init_tcm import vsz_draw_init_tcm

try:
    import vsz_load  # Veusz flat (common/ on sys.path); builtins come via vsz_ctx.veusz_bridge
except ImportError:  # package mode (tcm/tests): parent __init__ may not have flat-aliased it yet
    from . import vsz_load

l = logging.getLogger(__name__)
cruise_dir = None
stats = {}  # todo: collect statistics similar to how we do in common.vsz_load.meteo.veusz_load_hdf5_cmems() into one var
sfx_db = [".h5", ".nc"]

cus = vsz_ctx.Custom()


def identity(x):
    return x


def exec_module_into_globals(name: str, g: dict) -> None:
    """
    Load with globals (Veusz-document layer: executes module code in the caller's globals).

    Effect of exec_module_into_globals("vsz_load", globals()) equivalent to
    ```
    globals_ = run_module("vsz_load", globals(), run_name=__name__)
    ```
    Note: py modules are normally IMPORTED (builtins come via vsz_ctx bridge); this stays for
    cruise-local/legacy ``vsz*`` modules and Veusz-native documents only (see docs/vsz_contract.md).

    :param name: module name resolvable via ``sys.path``
    :param g: globals to execute into
    :raises ImportError: module not found
    """
    spec = importlib.util.find_spec(name)
    if spec is None or spec.loader is None:
        raise ImportError(name)

    # minimal module context required for proper imports
    g.setdefault("__name__", name)
    g.setdefault("__package__", spec.parent)
    g.setdefault("__loader__", spec.loader)
    g.setdefault("__spec__", spec)

    code = spec.loader.get_code(name)
    print(f"Running  {__name__}->{name}", end="... ")
    exec(code, g)


def exec_document(path: Path) -> None:
    """Execute a Veusz-native document (``~drawer@*.vsz``) in the loader's globals.

    These files are GUI-saved documents whose code calls bare Veusz commands — the one place
    where exec-into-globals is legitimate (see ``docs/vsz_contract.md`` §Exec policy). Py modules
    are imported normally and reach builtins via :mod:`vsz_ctx`.
    """
    exec(compile(path.read_text(encoding="utf-8"), path.name, "exec"))  # noqa: S102 — Veusz document layer


def local_drawer_cfg_name(suffix: str) -> str:
    """``sys.modules`` alias for a data-dir ``vsz_drawer_cfg{suffix}.py`` override.

    Suffixes contain ``@``/``,`` (not valid in module names), so the stem is sanitized and
    prefixed — the alias can never collide with the shared ``vsz_drawer_cfg`` module.
    """
    return "_vsz_local_" + re.sub(r"\W", "_", f"vsz_drawer_cfg{suffix}")


def resolve_local_drawer_cfg(parent: Path, suffixes) -> tuple | None:
    """First ``vsz_drawer_cfg{suffix}.py`` existing in *parent*, following suffix priority.

    Filesystem check only (suffixes are not valid module names, so the import system is never
    asked about them). Returns ``(suffix, path)`` or ``None`` when no data-dir override exists
    and the shared fallback applies.
    """
    for suffix in suffixes:
        candidate = parent / f"vsz_drawer_cfg{suffix}.py"
        if candidate.is_file():
            return suffix, candidate
    return None


def import_file_module_once(path: Path, name: str, seed: dict | None = None):
    """Execute a ``.py`` file exactly once, cached in :data:`sys.modules` under *name*.

    Later ``importlib.import_module(name)`` calls (e.g. from ``vsz_drawer``) reuse the cached
    module instead of running the file again. *seed* pre-populates the module namespace
    (loader inputs + bridged Veusz commands) before execution.
    """
    cached = sys.modules.get(name)
    if cached is not None and getattr(cached, "__file__", None) == str(path):
        return cached
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    if seed:
        module.__dict__.update(seed)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def zone_to_seconds_offset(zone: str):
    hours = zone.removeprefix("UTC")
    if not hours:
        return 0
    return strptime(f"{hours[0]}{f'{hours[1:]:>02s}':<04s}", "%z").tm_gmtoff


def get_fun_load_end_ext(probe, db, parent=None, time_range=tuple(), time_shift_s=None, data_file_ext=None):
    """
    Loading parameters and function: veusz_load_hdf5_ctd_profile, veusz_load_csv_gmx500, veusz_load_csv_ecmwf
    :param probe: controls selection process
    """
    b_allow_many_sources = False
    if probe["model"].startswith("GMX"):
        data_file_ext = ".csv"
        fun_load = partial(vsz_load.meteo.veusz_load_csv_gmx500, time_range=time_range, db=db)
    elif probe["type"] in ("ECMWF", "CMEMS") and data_file_ext and data_file_ext != ".nc":
        data_file_ext = ".tsv"
        fun_load = partial(vsz_load.meteo.veusz_load_csv_ecmwf, time_range=time_range, db=db)
    elif probe["model"] in ("ECMWF", "CMEMS"):
        data_file_ext = ".nc"
        fun_load = partial(  # or globals()["veusz_load_hdf5_{model}".format_map(probe).lower()]
            getattr(sys.modules[__name__], "veusz_load_hdf5_{model}".format_map(probe).lower()),
            time_range=time_range,
            db=db,
        )
        b_allow_many_sources = True
    elif probe["type"] == "ADV":
        if probe["model"] in ("Vector", "", "ADV"):  # remove '', 'ADV' fallbacks when have more models
            data_file_ext = ".dat"
            fun_load = partial(vsz_load.other.veusz_load_adv_vector, time_range=time_range, db=db)

    elif probe["model"] == "Nortek_AquadoppDW":  # and probe['type'] == 'ADV'
        raise NotImplementedError("ADV (Sontek) probe loader is not implemented yet")
    elif probe["type"] == "CTD":  # and probe['type'] == 'ADV'
        data_file_ext = ".txt"
        # re_n_runs = '(?P<n_runs>\d*)(?:run)s?'
        if not probe["id"]:
            if probe["model"] == "SST48":
                probe["model"] = "SST_48Mc"
                probe["id"] = "#1253"

        # hdf5 data group name must be equal to dir name of current file?
        time_range_raw = vsz_load.ctd.veusz_load_hdf5_ctd_profile(
            db,
            time_range,
            device="{type}_{model}{id}".format_map(probe),
            time_shift_s=time_shift_s,
            n_runs=1,
        )
        # Set dumb loading function (data already loaded) and prepare DISPinfo__ metadata
        probe_data = {k: v.replace("_", " ") for k, v in probe.items()}
        probe_data["id_expr"] = "'{}'.format_map(I)".format(probe_data["id"].replace("#", "{#}"))
        if parent.name == "profiles_vsz":
            fun_load = None
            # todo: extract info from folder name
            try:
                cruise = re.match(
                    r"(?P<year>\d\d)\d+_*(?P<vessel>\D+)(?P<num>\d+)", cruise_dir.stem
                ).groupdict()
            except:
                cruise = {"vessel": "", "num": ""}
            probe_data["st_expr"] = "".join(
                [
                    "'{}{}'.format(",
                    "LANG({{'ru': '{}', 'default': '{}'}}), ".format(
                        vf.translit_en_ru(cruise["vessel"]), cruise["vessel"]
                    ),
                    "(lambda st: st if len(st) > 4 and st.startswith('{num}') else f'{num}{{st}}')".format_map(
                        cruise
                    ),
                    "(DATA('_log_fileName_st')[0].split('/')[-1].split('st')[-1]"
                    ").replace('_', r'\\underline{ }'))",
                ]
            )
        else:
            fun_load = lambda x: [time_range_raw]
            probe_data["st_expr"] = ""

        # AddCustom('import', 'importlib', 'util')
        # AddCustom('import', 'itertools', 'dropwhile')
        AddCustom(
            "definition",
            "DISPtime",
            "[['{:%Y-%m-%d %H:%M}', '{:%Y-%m-%d %H:%M}']]  # graph auto range, UTC".format(
                *np.array(time_range_raw, "M8[ns]").astype("M8[s]").tolist()
            ),
        )
        AddCustom("definition", "f", "lambda fun, *args: fun(*args)")
        AddCustom(
            "definition",
            "argv1",
            "argv[1] if argv[1]!='--embed-remote' else ENVIRON.get('VSZ_PATH', FILENAME())",
        )
        # AddCustom('definition', 'import_file(path, module_name)',
        #     "( lambda spec: (lambda mod: ( spec.loader.exec_module(mod), mod, warning(f'loading {mod}'))[1] )(util.module_from_spec(spec)) )(util.spec_from_file_location(module_name, (lambda fpy: fpy(next(dropwhile(lambda p: not fpy(p).is_file(), path.parents))))(lambda p: (p / module_name).with_suffix('.py'))))")
        # AddCustom('definition', 'vf', "import_file(Path(argv1), 'vsz_func')")
        # AddCustom('definition', 'I',
        #     "type('ClassI', (dict,), {'__getitem__': lambda self, key: self.get(key, key)})({n: LANG({'default': n, 'ru': u}) for n, u in vf.en2ru.items()})")
        AddCustom(
            "definition",
            "DISPinfo__",
            "{{'id': {id_expr}, 'type': I['{type}'], 'model': '{model}', 'zone': 'UTC', 'st': {st_expr}}}".format_map(
                probe_data
            ),
        )

        AddCustom(
            "definition",
            "fDisp_date_u(ax, t_span_var, **kwargs)",
            "vf.str_date_unit_with_suffix([f(lambda l: l if l!='Auto' else t, SETTING(f'{ax}/{lim:s}')) for lim, t in zip(('min', 'max'), DATA(f'{t_span_var}'))], str_zone=DISPinfo__['zone'], lang=LANG({'default': 'en', 'ru': 'ru'}), **kwargs)",
        )
        """ Old code
                device_model = device.replace('_', ' ')
                if '#' in device_model:
                    device_model, _id = device_model.rsplit('#', 1)
                    _id = f' #{_id}'
                else:
                    _id = ''
                _type, _model = device_model.split(' ', 1)
                AddCustom('definition', 'DISPinfo__',
                    f"{{'id': '{_id}', 'type': I['{_type}'], 'model': '{_model}'}}")
                """
    elif probe["type"] == "i":
        # def data_file_ext(probe, name_prefix="", name_suffix=""):
        #     return f"{name_prefix}@{{type}}_{{model}}{{number:0>2}}{name_suffix}.txt".format_map(probe)
        data_file_ext = ".txt"
        fun_load = partial(
            vsz_load.veusz_load_csv_tcm_raw,
            db=db,
            time_range=time_range,
            time_shift_s=time_shift_s,
            probe_info=probe,
            cnt_range=probes["cnt_range"],
        )
    else:  # not known file type or inclinometer from db
        fun_load = None
    return fun_load, data_file_ext, b_allow_many_sources


device_wind = None


def remove_meteo_device(basename):
    """Replace wind device part and store it the global variable"""

    def replace_and_capture(match):
        """
        Replace matching groups (starting from 1st) in string argument of re.sub to ""
        and capture 1st not None group to `device_wind`
        """
        global device_wind
        device_wind = next(dropwhile(lambda x: x is None, match.groups()), None)
        return ""  # Replacement string

    # Parameters from file name
    pattern = r"[@,](?:(wind)|(?:(?:wind)?(ECMWF|ERA5|CMEMS)))\b"  # see re.search(pattern, basename).groups()
    basename = re.sub(pattern, replace_and_capture, basename, count=1)
    return basename


# max_time_span_s_strings = [
#     np.datetime_as_string(_) if np.isfinite(_) else NaT if isinstance(_, np.datetime64) else _
#     for _ in t
# ]

##############################################################################################################
# Run
##############################################################################################################

if __name__ in ("__main__", "builtins"):
    if __name__ == "__main__":
        import os

        from veusz_helpers.veuszPropagate import load_vsz_closure

        try:
            parent, basename = (lambda p: (p.parent, p.name))(Path(sys.argv[1]))
        except IndexError:
            raise IndexError("Path of vsz file as command line argument is required")

        ## This should be done in runner to search "drawer" locally or in PYTHONPATH environment var settings
        sys.path[:0] = [str(parent)] + os.environ.get("PYTHONPATH", "").split(os.pathsep)
        load_vsz = load_vsz_closure(
            # cfg['program']['veusz_path'],
            # cfg['program']['load_timeout_s'],
            # cfg['program']['b_execute_vsz'],
            # cfg['program']['hidden']
        )
        vsze, ctd_dict = load_vsz()  # vsz_path, vsze, prefix=vsz_vars_prefixes
        globals().update(vsze.__dict__)

        #  exec_module_into_globals("vsz_load", globals()) — obsolete: normal import + vsz_ctx bridge below
    import vsz_ctx

    vsz_ctx.veusz_bridge(
        globals()
    )  # capture Veusz builtins once; loaders use ctx.* (see docs/vsz_contract.md)

    AddCustom("import", "logging", "warning")  # type: ignore
    AddCustom("import", "pathlib", "Path")  # type: ignore
    AddCustom("import", "sys", "argv")  # type: ignore
    AddCustom("import", "vf", "*")  # type: ignore
    AddCustom("import", "vf", "I")  # type: ignore

    # Common info in vsz_ctx.Custom Definitions
    ###################################

    # 1. `DISPdevice_info` (will be added to vsz_ctx.Custom Definition from updated `device_info` later)
    # Displaying time zone:
    device_info = {"zone": "UTC"}  # "UTC+2"

    # 2. `USE_timeShift_s`: Time shift to add to loading data
    if False:  # Set True to manual control time shift of source not UTC data to displaying time zone
        # Loading data zone is not UTC
        cus.USE_timeShift_s = 0
    else:
        # Loading data zone is UTC, automatically determine time shift
        try:
            cus.USE_timeShift_s = zone_to_seconds_offset(device_info["zone"])
        except IndexError:
            # no shift to zone was set => draw in same zone as input data (local)
            cus.USE_timeShift_s = 0
        except ValueError:
            raise NotImplementedError(
                'Can not parse time shift to UTC from zone "{zone}"'.format_map(device_info)
            )

    # Default parameters from folder name (get if possible)
    time_range_0, dt_0, probes_0 = vsz_names.parse_parent(parent)

    basename = remove_meteo_device(basename)  # Assigns wind device to global variable for further processing
    if len(basename) <= 5:  # ".vsz" or @.vsz: no more info in basename => need draw wind only
        time_range, probes = time_range_0, {"devices": {}}
    else:
        print("Extracting time range, device from file name", end=" ")
        time_range, probes = vsz_names.get_info_from_filename(basename=basename)
        if not any(np.isfinite(time_range)):  # set to value from folder / default
            # warning(f'File name: "{basename}" not matches regex "{re_exp}"')
            time_range = time_range_0  # if any(time_range_0) else [time_start, time_start+np.timedelta64(3600 * 3, 's')]
        else:
            dt = np.diff(time_range)
            if (dt > np.timedelta64(0, 's')).item():  # time_range obtained now
                print(f": [{', '.join(f'{t.item()}' for t in time_range)}] (duration: {dt.item()})")
            elif (dt_0 > np.timedelta64(0, 's')).item():  # start obtained now, duration earlier
                dt = dt_0
                print(f": [{', '.join(f'{t.item()}' for t in time_range)} + duration from folder name]")
                time_range = [time_range[0], time_range[0] + dt]
            else:
                time_range = [time_range[0], NaT]
        for k, v in (devices := probes["devices"]).items():
            if (t := v["type"]) == v["model"]:
                try:
                    if t != (v0 := probes_0["devices"][k]["model"]) and v0:
                        v["model"] = v0
                except KeyError:
                    pass
    probes = {**probes_0, **probes}

    # Resolve the device directory from the stub parent, stripping _raw/vsz/txt/exported/clear wrappers.
    device_dir = env.dla.resolve_device_dir(parent)
    files_meta_possible = list(env.dlc.info_devices_search_names)
    try:
        file_meta = metadata.get_path_in_parents(device_dir, *files_meta_possible)
        device_dir = file_meta.parent
        print(f"from device_dir ({device_dir}) as {file_meta.name} found")
    except FileNotFoundError:
        print(f"from device_dir ({device_dir}) as no {files_meta_possible} found:")
        file_meta = None

    # dir where search this device and other devices/meteo dirs
    cruise_dir = env.dld.resolve_cruise_dir(device_dir)

    # Parent folder encodes folder where get data `data_dir` relative to current dir `parent` if has "vsz"
    # - by ".." before "vsz" in its name: means the number of parent levels relative to vsz folder
    # - by "vsz({dir})" to point on sibling folder {dir}. "vsz" alone means that data in parent folder
    if "vsz" in parent.name:
        # 1. Check/use "..vsz" parent dir encoding: '..' used to encode data_dir location
        _ = parent.name.rsplit("..", 1)[-1]
        m = parent.name.count("..")
        data_dir = parent.parents[m]
        if m := re.match(r"_?vsz\(([^)=]+)\)", _[-1]) or re.match(r"_?vsz\(dir=([^,)=]+)", _[-1]):
            data_dir = data_dir.with_name(m.group(1))  # if m else device_dir
    elif "_raw" in parent.parts:
        data_dir = parent
    else:
        data_dir = device_dir

    # if any(probes["devices"]):
    #    # Probes have been determined from file name or parent dir - add common info to each probe?
    #    for pid, probe in probes["devices"].items():
    #        probe.update(device_info)

    if not any(probes["devices"]):  # Probes have not been determined from file name or parent dir
        # One probe name equal to `device_dir` folder name
        # Set its drawing info in probes["devices"]

        if not (probe := re.match(
            r"(?:(?P<type>[^_#@\d\.]+)?)_(?P<model>[\w]+)?([#@](?P<id>[\w]+))?",
            device_dir.name,
        )):  # ?
            t = "" if env.dld.is_dated_dir_name(device_dir.name) else device_dir.parent.name if (
                device_dir.parent != cruise_dir) else device_wind if device_wind else ""
            probe = {
                    "model": device_dir.name if not device_dir.name.startswith("inclinometer") else "",
                    "type": t,
                    "id": "",
                }
        else:
            probe = probe.groupdict()

        if probe["id"] is None:
            # correct to exact model and id we use to can construct exact table name from type+model+id later
            if probe["model"] == "SST48":
                probe["model"] = "SST_48Mc"
                probe["id"] = "#1253"
            else:
                probe["id"] = ""
        probes["devices"] = {probe["id"]: probe}

    # get 1st pid & probe
    pid, probe = next(iter(probes["devices"].items()))

    #################################################################
    # Check whether default DB file exist to load data from it
    #################################################################
    try:  # DB specified in dir name?
        db_stem = re.match(".*,db_stem=([^,)]+)", parent.name).group(1)
        print(f"DB from dir name: {db_stem}")
    except Exception:
        db_stem = (
            device_dir
            if env.dld.is_dated_dir_name(device_dir.name)
            else (device_dir.parent if parent.name != "profiles_vsz" else cruise_dir)
        ).name.split("@")[0]

    use_bins = None  # not used for raw data but required to construct `Cfg`
    # Does it must be raw DB? - search "*.raw.h5" or skip if parent (up to 2 levels) folder contain "txt"
    b_use_db_raw = "_raw" in parent.parent.parts
    if (b_txt := "txt" in parent.name or "txt" in parent.parent.name or basename.endswith(".txt.vsz")):
        b_use_db_raw = False
        db_stem = ""
    time_range_raw = []  # time range from raw data
    if b_device_is_tcm := (
        any(p for p in device_dir.parts if p.startswith("inclinometer")) or probe["type"] == "i"
    ):
        # DB stem should not contain "_" (but dir can)
        db_stem = db_stem.split("_", maxsplit=1)[0]
        if b_use_db_raw:
            db_stem = f"{db_stem}.raw"
            for sfx in sfx_db:
                db = device_dir / "_raw" / f"{db_stem}{sfx}"
                if b_db_ok := db.is_file():
                    break
            else:
                raise (FileNotFoundError(f"{db.stem}{'|'.join(sfx_db)} not found!"))
            # Load raw TCM data in Veusz
            existed_devs, time_range_raw, file, cols_namemap, grp_d_rename_funs, f_table_cols_fmt = (
                vsz_load.veusz_load_hdf5_tcm_raw(
                    db,
                    probes["devices"],
                    time_range,
                    time_shift_s=cus.USE_timeShift_s,
                    decimation=probes.get("decimation"),
                )
            )
        elif "_raw" not in parent.parts:
            # Whether we need raw data sampling frequency? (i.e. set use_bins = {"": 0} to use .proc_noAvg.h5)
            if any(np.isfinite(time_range)) and len(time_range) >= 2 and time_range[-1] is not NaT:
                dtime_range_s = np.diff(time_range).astype("m8[s]").astype(int).item()
                use_bins = {"": 0} if dtime_range_s <= 3600 else None  # < 1H  # may be need < 10min
            # else:  Won't not use raw data if no `time_range` yet (always when range was not set by file/dir)
            # will be set to default in prepare_draw_tcm()

            # Search in best DB order for our case
            dbs = []
            for sfx in (
                [".proc_noAvg"]
                if use_bins
                else [".proc", ".proc_Avg"]
                if len(probes["devices"]) > 1
                else [".proc_Avg", ".proc"]
            ):
                for sfx_last in sfx_db:
                    _ = list(device_dir.glob(f"*{sfx}{sfx_last}"))
                    if any(_):
                        dbs += _
                        _ = [f.name for f in _]
                        try:
                            db = dbs[_.index(f"{db_stem}{sfx}{sfx_last}")]
                            b_db_ok = True
                            break
                        except ValueError:  # file name with `db_stem` - not found, other with `sfx` - exist
                            continue
                else:
                    continue
                break
            else:
                _ = len(dbs)
                if b_db_ok := _ > 0:
                    if _ > 1:
                        dbs_check_1st = [
                            f
                            for f in dbs
                            if any(f.name.endswith(f"{probe['type']}{sfx}{sfx_last}") for sfx_last in sfx_db)
                        ]
                        if dbs_check_1st:
                            dbs = dbs_check_1st
                            _ = len(dbs)
                        if _ > 1:
                            l.warning(
                                f"No {db_stem}.proc.{'|'.join(sfx_db)} or {db_stem}.proc_Avg."
                                f"{'|'.join(sfx_db)} found, other variants number "
                                f"with this suffixes > 1 ({_}): {dbs}. Selecting 1st"
                            )
                    db = dbs[0]
                else:
                    db = "pre sfx is .proc or .proc_Avg"
                # todo: fail back to other db if current db loading will be failed
            if b_db_ok:
                db_stem = db.stem
        else:
            db = None
            b_db_ok = False

        @dataclass
        class Cfg:
            if b_db_ok:
                if db.suffix == ".h5":
                    t_name: str = "t_ns"
                    t_orig_name: str = "index"
                    t_orig_units: str = "ns"
                    t_mul: str = " * 1e-9"
                    group_data: str = "/table/"
                else:
                    t_name: str = "t_s"
                    t_orig_name: str = "time"
                    t_orig_units: str = "s"
                    t_mul: str = ""
                    group_data: str = "/"
                db: Path = db
            else:
                db: bool = None
            bins = use_bins
            b_one_table: bool = False
            fpix_is_identity: bool = True
            fpix: object = None

        cfg = Cfg()
        cfg.fpix = identity

    if not b_device_is_tcm or b_txt:
        if db_stem:
            # DB stem should be equal to the name of parent folder and DB file will be under _raw dir or
            # device_dir
            for sfx_last in sfx_db:
                db = (
                    # Special folder name to draw profiles in device dir taking data from common cruise DB
                    cruise_dir / f"{db_stem}{sfx_last}"
                    if parent.name == "profiles_vsz"
                    else device_dir / ("_raw" if b_use_db_raw else "") / f"{db_stem}{sfx_last}"
                )
                if b_db_ok := db.is_file():
                    print("Raw data DB found:", db)
                    existed_devs = {}  # dict with existed data in db (fields [device_id][grp])
                    break
            else:
                if not device_wind:
                    raise (FileNotFoundError(f"{db.stem}{'|'.join(sfx_db)} not found!"))
        else:
            db = None
            b_db_ok = False
            # we still will search DBs specially for device_wind

        # if not b_use_db_raw:  # still need to load data

        ## Load known file types into Veusz if any in `probes["devices"]` (except TCM DB, which proc. later)

        b_allow_many_sources = False  # unique 1 source file allowed
        for pid, probe in probes["devices"].items():
            # [] if b_device_is_tcm and b_db_ok and not b_use_db_raw else?
            fun_load, data_file_ext, b_allow_many_sources = get_fun_load_end_ext(
                probe, db, parent=parent, time_range=time_range, time_shift_s=cus.USE_timeShift_s
            )
            if fun_load:
                # Search data files
                # 1. Try exact match
                data_file = (
                    (data_dir / basename).with_suffix(data_file_ext)
                    if isinstance(data_file_ext, str)
                    else data_dir / data_file_ext(probe)
                )
                if not data_file.is_file():
                    if not (
                        _type := "?".join([  # "?" is to allow "_" separator
                            str(t) if t else "" for t in (probe["type"], probe["model"], probe["number"])
                        ])
                    ):
                        if "@" in basename:
                            # _type should be in dir or in data file name
                            _type = re.match("([^+&.-]+).*", basename.split("@", 1)[1]).group(1)
                            _type = "" if data_dir.name.startswith(_type) else f"@{_type}*"  # glob pattern part
                        else:  # _type not needed in data file name
                            _type = ""
                    # Data files named as starting part of vsz
                    # (vsz files names can contain extra text after part equal to data file name beginning with +- or &)
                    data_file = ""
                    name_splitted = [basename, ""]
                    while len(name_splitted) > 1:
                        name_prefix = re.match("([^+&.-]+)*", name_splitted[0]).group(1)
                        data_file = list(
                            data_dir.glob(
                                f"{name_prefix}*{_type}{data_file_ext}"
                                if isinstance(data_file_ext, str)
                                else data_file_ext(probe, name_prefix=f"{name_prefix}*")
                            )
                        )
                        if any(data_file):
                            if (not b_allow_many_sources) and len(data_file) > 1:
                                raise FileExistsError(
                                    "Not possible to find unique data from vsz path: found %s files",
                                    data_file,
                                )
                            data_file = data_file[0]
                            break
                        name_splitted = name_splitted[0].rsplit("_", 1)
                    else:
                        # 1 data file with name started from digits and that includes needed type + ext

                        def search_file(data_dir, _type, data_file_ext):
                            # 1 data file with name that includes needed type + ext in priority order
                            data_globs = (
                                f"[0-9][0-9][0-9][0-9][0-9][0-9]*{_type}",  # started from digits
                                f"@{_type}",  # checked/corrected for syntax errors
                                f"{_type}",  # any other
                            )
                            data_files = []
                            if isinstance(data_file_ext, str):
                                for name_prefix in data_globs:
                                    for p in data_dir.glob(f"{name_prefix}{data_file_ext}"):
                                        data_files.append(p)
                            else:  # (probe, name_prefix="", name_suffix="")
                                pure_data_file_name = Path(data_file_ext(probe))
                                name_suffix = "*"  # todo: get exact string form vsz name
                                for name_prefix in data_globs:
                                    for p in data_dir.glob(
                                        f"{name_prefix}{pure_data_file_name.stem}"
                                        f"{name_suffix}{pure_data_file_name.suffix}"
                                    ):
                                        data_files.append(p)
                            return data_files

                        data_file = None
                        for _type in [_type, ""]:
                            data_files = search_file(data_dir, _type, data_file_ext)
                            max_len = 0
                            for _ in data_files:
                                if len(_.stem) > max_len:  # if basename > data_file.stem:  # ?
                                    data_file = _
                                    max_len = len(data_file.stem)
                            if data_file:
                                break
                        else:
                            if not device_wind:
                                raise FileNotFoundError(
                                    f"No files match {data_dir}/[0-9][0-9][0-9][0-9][0-9][0-9]*{_type}"
                                    f"{data_file_ext} found: {data_files}"
                                    if data_dir.is_dir()
                                    else f"{data_dir} is not a directory!"
                                )
                            else:
                                break  # we will search DBs specially for device_wind
                time_range_raw, *wind_mean_uv = fun_load(data_file)
                if wind_mean_uv:
                    stats[probe["type"]]["mean_uv"] = wind_mean_uv[0]  # check me

    # Load device info `id: (p d s)` to `DISPdevice_info` from "info_devices.json":
    # p: point
    # d, s: device's depth and type symbol
    if file_meta:
        print(
            f"Loading {file_meta.name} data for devices ",
            list(probes["devices"]),
            end=": ",
        )
        meta_arrays = metadata.load_file_meta(file_meta)
        if _ := metadata.extract_devices_info(meta_arrays, probes["devices"]):
            device_info.update(_)
            cus.DISPdevice_info = device_info
            print(device_info)
        else:
            print(f'No device info in "{file_meta.name}" file found')
            file_meta = None
            point_name = ""
    else:
        meta_arrays = None
        if b_db_ok:
            print(f"No {'|'.join(files_meta_possible)} files found")
            try:
                point_name = (
                    re.match(r"[\d_]*([^_@]*)", device_dir.stem).group(1)
                    if b_use_db_raw
                    else re.sub(r"([^_]*)(\w)_(\d)(.*)", r"\1\2\3\4", data_file.stem)
                )
            except NameError:  # if data_file not defined
                point_name = ""
        else:
            point_name = ""

    if not file_meta:
        # Single (from last used `pid` from `probes`) device info with placeholders
        cus.DISPdevice_info = {
            **device_info,
            "p": point_name,
            "b": None,
            "d": None,
            "s": "",
            **probes["devices"][pid],
            "model": probes["devices"][pid]["model"].replace("_", " "),
        }
    AddCustom("definition", "pid", f"'{pid}'")

    # Load text file with time intervals if exist: with pid suffix (more priority) or without
    logs_txt_prefix = "intervals_selected"
    log_txt = None
    for p in parent.glob(f"{logs_txt_prefix}*.txt"):
        if not (sfx := p.stem[len(logs_txt_prefix) + 1 :]):
            # Save but continue to search until 1st file found with `sfx` that matches `probe` to overwrite
            log_txt = p
        elif pid == sfx or "{type}{model}{number}".format_map(probe) == dli.normalize_device_id(sfx):
            log_txt = p
            break
    if log_txt:
        ImportFileCSV(
            log_txt.name,
            blanksaredata=True,
            delimiter="\t",
            encoding="ascii",
            headermode="1st",
            linked=True,
            dsprefix="area_",
        )

    # %% Prepare TCM drawer or load other device specific drawer
    models = set()  # to define drawers `~drawer@{model}.vsz`
    if b_device_is_tcm and b_db_ok and not b_use_db_raw:
        # Load processed TCM data to draw with default drawer `vsz_drawer.py`

        # exec_module_into_globals("vsz_draw_init_tcm", globals())
        # vsz_draw_init_tcm does its own `import vsz_load` (module cached — no injection needed)
        ids = vsz_draw_init_tcm(
            probes,
            time_range,
            cfg,  # cfg.bins = {'': 2, 'bin_': 600, 'bin2_': 3600, 'bin3_': 7200}  # sorted
            cus,
            # b_old_format_in_h5 = True
        )
        # # Back-compat globals for cruise-local document-layer files (exec'd into these globals)
        # ids_i, ids_ip, ids_p, ids_w, ids_order = ids.i, ids.ip, ids.p, ids.w, ids.order
        # use_bins = cfg.bins
        # bin0name = cfg.bin0name
        # disp_time_range = cfg.disp_time_range
        # wind_mean_uv = stats.get("wind", {}).get("mean_uv") if isinstance(stats, dict) else None
        # b_one_table = cfg.b_one_table
        # fpix = cfg.fpix
        # fpix_is_identity = cfg.fpix_is_identity

        # Load data that contains wind or useful for wave gauges P_a data
        if device_wind or ids.w or ids.p:
            try:
                t = (ids.w + ids.p)[0][1:]
            except IndexError:
                # meta_devices, pid_info?
                coords_probe = None
                t = "[not specified probe]"
            else:
                coords_probe = device_info[t].get("c")  # Lat, Lon
            device_wind, time_range_raw_wind, stats["wind"] = vsz_load.veusz_load_meteo(
                time_range,
                coords_probe,
                zone_to_seconds_offset(device_info["zone"]),
                dev_wind=device_wind,
                dir_parent=cruise_dir / "meteo",
                msg_for=ids.w + ids.p,
            )
    else:
        # Gather used probe models. They are corresponds to specific raw drawer file names we will call.
        for pid, probe in probes["devices"].items():
            # i: inclinometer drawer, # p: pressure drawer
            m = probe["model"]
            if m != "i" and probe["type"] == "i":
                models.add("i")
            models.add(m or probe["type"])

        if models:
            models = list(models)
            models.sort()
            try:  # draw i 1st (as i-drawer was already developed we include only additional function in next)
                models.remove("i")
                models = ["i"] + models
            except ValueError:
                pass  # other models only
            if probes.get("is_type_mod"):
                models[0] = "-".join([probe["type"], models[0]])

            # vsz_ctx.Custom Definitions of time ranges
            if device_wind and len(models) == 1:
                device_wind, time_range_raw, stats["wind"] = vsz_load.veusz_load_meteo(
                    time_range,
                    None,
                    zone_to_seconds_offset(device_info["zone"]),
                    dev_wind=device_wind,
                    dir_parent= cruise_dir / "meteo",  # parent.parent,
                    folder_name=None if parent.name == "vsz" else parent.name,
                    msg_for="",
                )

                _ = "Wind"
                cus.Wind_timeShift_s = cus.USE_timeShift_s
                # cus.USE_timeShift_s is no more need
            else:
                _ = "_"
            for range_name, t in [("DISPtime", time_range), (f"USEtime_{_}", time_range_raw)]:
                # max_time_span_s_strings = (
                #     [str(_) if isinstance(_, np.datetime64) else _ for _ in t]
                #     if t is not None and len(t)
                #     else []
                # )
                setattr(
                    cus,
                    range_name,
                    f"[{np.datetime_as_string(t.astype('M8[s]')).tolist()}]"
                    if isinstance(t, np.ndarray)
                    else [],
                )

    # # Ensure a cfg container exists for drawer modules in non-TCM branches
    # if "cfg" not in globals():
    #     + = globals().get("db")
    #     _is_h5 = getattr(_db, "suffix", "") == ".h5"
    #     cfg = SimpleNamespace(
    #         bins={},
    #         bins_w={},
    #         b_one_table=False,
    #         fpix=identity,
    #         fpix_is_identity=True,
    #         t_name="t_ns" if _is_h5 else "t_s",
    #         t_orig_name="index" if _is_h5 else "time",
    #         t_orig_units="ns" if _is_h5 else "s",
    #         t_mul=" * 1e-9" if _is_h5 else "",
    #         group_data="/table/" if _is_h5 else "/",
    #         db=_db,
    #         bin_burst_name="",
    #     )

    # Draw loaded data
    if True:  # __name__ == "__main__":
        if models:
            # Run pid drawers instead of model drawer if exist
            for pid, probe in probes["devices"].items():
                _ = parent / f"~drawer@{pid}.vsz"
                if _.is_file():
                    print(f"Running {__name__} drawer specific to current pid {pid}...")
                    m = probe["model"] or probe["type"]
                    models.remove(m)
                    exec_document(_)

            print(f"Running {__name__} drawer for models {models}...")

            # Execute local drawers for model part parameters
            for model in models:  # i: inclinometer drawer, # p: pressure drawer
                for f in parent.glob(f"~drawer@{model}*.vsz"):
                    print("Drawer", f'"{model}": "{f.name}"')
                    for i_try in range(3):
                        try:
                            exec_document(f)
                        except ConnectionResetError:
                            l.exception("Trying again because of weird error!")
                        else:
                            break

        else:
            # Run default py-drawer (where same vsz_ctx.Custom Definitions as for models above are specified)

            # # Ensure containers exist for the default (non-TCM) path.
            # ids = globals().get("ids", SimpleNamespace(i=[], ip=[], p=[], w=[], order={}))
            # ids.i = getattr(ids, "i", [])
            # ids.ip = getattr(ids, "ip", [])
            # ids.p = getattr(ids, "p", [])
            # ids.w = getattr(ids, "w", [])
            # ids.order = getattr(ids, "order", [])
            # stats = globals().get("stats", {})
            # device_wind = globals().get("device_wind", None)
            # probes = globals().get("probes", {"devices": {}})
            # time_range = globals().get("time_range", [])

            # Expose the inputs drawer modules need through vsz_ctx (normal imports read them at import time).
            import vsz_ctx as _ctx

            for _k, _v in (
                ("cfg", cfg),
                ("ids", ids),
                ("cus", cus),
                ("stats", stats),
                ("device_wind", device_wind),
                ("probes", probes),
                ("time_range", time_range),
            ):
                setattr(_ctx, _k, _v)
            _ctx.drawer_cfg_module = None

            # Execute drawer (currently defined only for inclinometers)
            parts = Path(sys.argv[1]).stem.rsplit("@")
            suffix_search_first = [
                f"{'@' if len(parts) > 1 else ''}{parts[-1]}",
                "",
            ]
            print(
                f"Checking vsz_drawer_cfg{{sfx}} with sfx={suffix_search_first} inside {sys.path}...", end=" "
            )

            # Data-dir overrides (e.g. vsz_drawer_cfg.py next to the stub) win by suffix priority
            # and run exactly once: the drawer below re-imports the registered alias from the
            # sys.modules cache instead of executing the file again.
            if (resolved := resolve_local_drawer_cfg(parent, suffix_search_first)) is not None:
                suffix, cfg_path = resolved
                _ctx.drawer_cfg_module = local_drawer_cfg_name(suffix)
                sys.modules.pop(_ctx.drawer_cfg_module, None)  # fresh run per load, once per load
                print(f"Loading vsz_drawer_cfg{suffix} from {cfg_path}...", end=" ")
                try:
                    import_file_module_once(
                        cfg_path,
                        _ctx.drawer_cfg_module,
                        {
                            "cfg": cfg,
                            "ids": ids,
                            "cus": cus,
                            "stats": stats,
                            "device_wind": device_wind,
                            "probes": probes,
                            "time_range": time_range,
                            **getattr(_ctx, "VEUSZ_ENV", {}),
                        },
                    )
                except ImportError:
                    print(f"vsz_drawer_cfg{suffix} - failed to load", end="... ")
                    _ctx.drawer_cfg_module = None
            else:
                for suffix in suffix_search_first:
                    print(f"vsz_drawer_cfg{suffix} - not found", end="... ")

            if _ctx.drawer_cfg_module is None:
                importlib.import_module("vsz_drawer_cfg")
                _ctx.drawer_cfg_module = "vsz_drawer_cfg"

            # The drawer defines pages at import and draws in run_pages() (its __main__ guard is
            # False for a normally imported module). It must execute afresh on every load — a
            # cached import would draw nothing on repeat runs in one session. The cfg alias above
            # stays cached within this load — exactly once.
            sys.modules.pop("vsz_drawer", None)
            import vsz_drawer  # normal import; adopts the resolved cfg module from sys.modules cache

            vsz_drawer.run_pages()
