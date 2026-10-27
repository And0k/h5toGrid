from pathlib import Path
from typing import Any, Dict, Sequence, Set, Tuple
import re


import layout_env as env
import vsz_func as vf


def load_file_meta(path_in: Path) -> dict:
    with path_in.open(encoding="utf8") as f:
        if path_in.suffix == ".yaml":
            from yaml import safe_load

            content = safe_load(f.read())
            return {
                device_id: [
                    # Nested dict structure with station_id keys -> convert to single list compatible with
                    # single interval device
                    # todo: use dicts as from _meta_array_to_dict() instead of arrays
                    # instantly, to not loss data as in code below:
                    seq[0]
                    if all(s == seq[0] for s in seq)
                    else min(seq)
                    if col == "time_st"
                    else max(seq)
                    if col == "time_en"
                    else np.mean(seq)
                    if col in ["lat", "lon"]
                    else ",".join(str(s) for s in seq)
                    for col, seq in zip(
                        ["p", "b", "bd", "s", "lat", "lon", "time_st", "time_en", "burst_dt", "bursts_t"],
                        zip(*meta.values()),
                    )
                ]
                if isinstance(meta, dict)
                # Single interval device (list/tuple) - convert to nested dict with key "0"
                else meta
                for device_id, meta in content.items()
            }
        else:
            import json

            return json.load(f)


def select_cfgs(dir_cfgs: Path, incl_type_nums: Set[str]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Search existed hydra configs of tcm package and filter them by incl_type_nums
    parsing config name is nearly as cfg_name2pcid = lambda name: name.rsplit("_", 2)[0]
    """
    cfgs_existed = {re.match(r"(^.+?\d)_", f.stem).group(1): f.stem for f in (dir_cfgs).glob("*.yaml")}
    #     next(iter(get_info_from_filename(f.stem)[1]["devices"]))["number"]: f.stem
    #     # int(csv_specific_proc.parse_name(f.stem)["number"]): f.stem
    #     for f in dir_cfgs.glob("*.yaml")
    # }
    if not incl_type_nums:
        cfgs = {}
    elif incl_type_nums in ({"*"}, "*"):
        cfgs = cfgs_existed
    else:  # incl_type_nums without config
        missing = incl_type_nums.difference(cfgs_existed)
        if missing:
            raise FileNotFoundError(f"No config files for {len(missing)} probes {missing}!")
        cfgs = {num: stem for num, stem in cfgs_existed.items() if num in incl_type_nums}
    return cfgs_existed, cfgs


_NAN_LIKE = frozenset({"?", "-", "", "~"})


def _nan_to_none(v):
    """Documented NaN-equivalents (``?, -, "", ~``) map to None."""
    return None if (v is None or (isinstance(v, str) and v in _NAN_LIKE)) else v


def _meta_array_to_dict(
    p,
    b,
    bd,
    s,
    lat=None,
    lon=None,
    time_st="",
    time_en="",
    burst_dt=None,
    bursts_t=None,
    comment=None,
    *rest,
):
    """Convert a flat metadata array into a labelled dict.

    Keys follow the Veusz ``vsz_drawer`` convention:
    ``p`` (point/station), ``b`` (bottom depth), ``bd`` (height above bottom),
    ``s`` (device type&model symbol), ``c`` (coordinates), ``r`` (time range),
    ``t`` (burst_dt), ``T`` (bursts_t).

    Trailing ``comment`` (11th ``info_devices`` element) and any further extras are accepted
    and ignored — deployment notes must not break time-range (``r``) extraction.
    Documented NaN-equivalents (``?, -, "", ~``) in numeric fields map to None.
    String fields holding None sanitizes to ""
    """
    (b, bd, lat, lon) = (_nan_to_none(v) for v in (b, bd, lat, lon))
    return dict(
        zip(
            "pbdscrtT",
            [
                p.format_map(vf.I) if p else "",
                b,
                None if None in (b, bd) else round(b - bd, 1),
                s or "",
            ]
            + ([(lat, lon)] if lat else [None])
            + [(time_st, time_en)]
            + ([burst_dt, bursts_t] if bursts_t else []),
        )
    )


def device_height_above_bottom(info) -> "float | None":
    """``bd`` (height above bottom) from an extracted device-info dict.

    Inverse of the ``d = round(b - bd, 1)`` device depth stored by
    :func:`_meta_array_to_dict`; ``None`` when bottom or depth is unknown.
    """
    b, d = info.get("b"), info.get("d")
    return None if b is None or d is None else b - d


def get_path_in_parents(dir: Path, *file_names, target_is_dir=False) -> Path:
    """Delegate to :func:`data_layout.ancestors.get_path_in_parents`."""
    return env.dla.get_path_in_parents(dir, *file_names, target_is_dir=target_is_dir)


def extract_devices_info(meta: dict, devices: Sequence[str]) -> dict:
    """
    Load device information from a JSON file and map it to the provided probes.
    :param probes: A dictionary containing probe information, including a "devices" key with a list of device IDs.
    :param device_dir: The directory where the info_devices.json file is located.
    :return: A dictionary mapping device IDs to their respective information.
    """
    device_info = {}
    pid_array = None
    for pid_cur in devices:
        try:
            pid_array = meta[pid_cur]
        except KeyError:
            if not pid_cur or pid_cur[0] == "i":
                continue
            try:
                pid_array = meta[f"i{pid_cur}"]
                # pid_cur = piid if piid[1].isdigit() else piid[1:]
            except KeyError:
                continue
        device_info[pid_cur] = _meta_array_to_dict(*pid_array)
    return device_info
