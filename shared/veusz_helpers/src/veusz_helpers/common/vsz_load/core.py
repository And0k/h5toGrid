"""Loader-agnostic helpers + shared names (NaT, pcid, time-range index search, TCM text config).

Note: bare Veusz builtins are rewritten to ``ctx.*`` (:mod:`vsz_ctx` bridge).
"""

import logging

import vsz_ctx as ctx
import numpy as np
from pathlib import Path
from typing import Any
from typing import Union


l = logging.getLogger(__name__)


NaT = np.datetime64("NaT")  # datetime64 NaT, mirrors vsz_ctx.NaT

__all__ = [
    "NaT",
    "DumbMapping",
    "search_time_range_indexes",
    "pcid_from_parts",
    "_config_text_header_dtype",
    "load_tcm_config",
    "_cf_to_dt_ns",
]


class DumbMapping(dict):
    def __getitem__(self, key):
        return self.get(key, key)


def search_time_range_indexes(index, time_range, raw_time_shift_s, raw_time_units="ns"):
    """
    :param index:
    :param time_range: [s] or convertible
    :param time_shift_s:
    :param raw_time_units: , defaults to "ns"
    :return: list
    """
    if any(np.isfinite(time_range)):
        have_timedelta = isinstance(time_range[0], np.timedelta64)
        if have_timedelta:
            raw_search_add = index[-1]
        else:
            if raw_time_shift_s:
                to_raw_time_units = 1 / np.timedelta64(1, raw_time_units).astype("m8[s]").astype(int).item()
                # ns?
                raw_search_add = -to_raw_time_units * raw_time_shift_s
            else:
                raw_search_add = 0
        if np.isfinite(time_range[-1]):
            time_range_raw_search = np.array(time_range, f"M8[{raw_time_units}]").astype(np.int64)
            i_range = np.fmin(
                np.searchsorted(index, time_range_raw_search + raw_search_add),
                len(index) - 1,
            ).tolist()
        else:
            time_range_raw_search = np.array(time_range[0]).astype(np.int64)
            i_range = [np.searchsorted(index, time_range_raw_search + raw_search_add).item(), len(index) - 1]
    else:
        i_range = [0, -1]
    return i_range


def pcid_from_parts(type: str = "i", model: str = None, number: str | int = None, b_raw=False, **kwargs):
    """
    Get Probe Column ID name (PCID)
    :param type: probe type ('i' for inclinometers)
    :param b_raw: return PCID for raw data tables
    :return: pcid string:
    if type=model="i", then set model="", then place "_" between type and model only if both not in ("i", "")
    """
    if type == "i":
        if model:
            if model == "i":
                model = ""  # not repeat "i"
                _ = ""
            else:
                _ = "_"
        else:
            _ = ""
    elif type == "" and model == "i":
        type, model = model, type
        _ = ""
    else:
        _ = "_"
    if b_raw and type == "i":
        type = "incl"
    return f"{type}{_}{model}{number:0>2}"


def _config_text_header_dtype(text_type, file_path=None) -> dict[str, Any]:
    try:
        from tcm import csv_load

        return csv_load.config_text_params(
            text_type, file_path
        )  # renamed there: config_text_header_dtype → config_text_params
    except ImportError as e:
        l.warning(f"{e} -> Using freezed version of TCM column definition. May be not up to date")

    if text_type is None:
        return {}
    known = ("i", "p", "b", "d", "w")
    if text_type.lower() not in known:
        raise TypeError(f"Probe model {text_type} not recognized! Known: {known}")
    b_default_type = text_type in ("i", "", "b")
    cfg_for_type = {
        "header": "yyyy(text),mm(text),dd(text),HH(text),MM(text),SS(text),Ax,Ay,Az,Mx,My,Mz"
        + (",Battery,Temp" if b_default_type else ",P_counts,Temp,Battery"),
        "dtype": "|S4 |S2 |S2 |S2 |S2 |S2 i2 i2 i2 i2 i2 i2 f8 f8".split()
        + ([] if b_default_type else ["f8"]),
    }
    return cfg_for_type


def load_tcm_config(path_in: Path) -> dict:
    if path_in.suffix != ".yaml":
        path_in = path_in.with_suffix(".yaml")
        # raise ValueError(f"The configuration must be *.yaml file, got {path_in}")

    with path_in.open(encoding="utf8") as f:
        from yaml import safe_load

        content = safe_load(f.read())
        return content

        {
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


def _cf_to_dt_ns(
    raw: np.ndarray, units: Union[str, bytes] = "seconds since 1970-01-01", int=False
) -> np.ndarray:
    """float64 seconds OR legacy int64 ns → datetime64[ns] (for h5py read).

    Backward-compatible: inspects dtype to handle both CF-float64 and
    legacy-int64 formats.  For float64, parses the epoch date from *units*
    (e.g. ``"seconds since 1970-01-01"``).  When *units* is empty the
    legacy-1970 path is used.  Accepts ``bytes`` (from h5py attrs).
    """
    if isinstance(units, bytes):
        units = units.decode()
    if raw.dtype.kind == "f":  # Float path — seconds since 1970 (NetCDF format)
        epoch_ns = np.datetime64(units.removeprefix("seconds since "), "ns").astype(np.int64) if units else 0
        out_int = ((raw[:] if any(raw.shape) else raw) * 1e9).astype(np.int64) + epoch_ns
    else:  # Legacy int64 path — nanoseconds since 1970 (h5py format)
        out_int = raw.astype(np.int64)
    return out_int if int else out_int.astype("datetime64[ns]")
