"""TCM instrument specification: naming, column formats and row loaders."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path, PurePath
from typing import Any

import numpy as np
import pandas as pd
from csv_io import clean as csv_clean
from csv_io import time_corr
from csv_io.formats import ColumnFormats
from data_layout import device_ids as dli
from utils import errors, init, log_init

lf = log_init.my_logging(__name__)

century = b"20"


def parse_name(name: str) -> dict[str, str] | None:
    """Extract logical probe parts from a TCM source name or glob.

    Configuration-free parser shared by discovery, TCM naming and corrected-file
    generation.  Leading text is ignored up to the first probe marker; a glob
    keeps its ``*``/``[`` characters for reconstruction.
    """
    name = name.lower()
    pattern = (
        r"[^iw]*(?P<type>[iw])(?P<chars1>((?:nkl|ncl|))_?)"
        r"(?P<model>[bdp]|[0bdp]{1,4}]|)(?P<chars2>_?0*)(?P<number>\d{1,4})(?P<comment>.*)"
    )
    if m := dli.parse_device_id(name, pattern=pattern):
        m["chars0"] = ""
        return m
    if m := re.match(
        r"[^iw\*\[]*(?P<chars0>\*?\[?)(?P<type>[iw])(?P<chars1>((?:nkl|ncl|))_?\[?)"
        r"(?P<model>[bdpw]{0,4})(?P<chars2>\]?\*?0*)(?P<number>\d{0,4})(?P<chars3>\D*)",
        name,
    ):
        return m.groupdict()
    if m := re.match(r"@?(?P<type>voln_v)(?P<chars2>\D*0*)(?P<number>\d\d)(?P<comment>.*)", name):
        m = m.groupdict()
        m["chars0"] = m["chars1"] = ""
        m["type"] = "w"
        m["model"] = ""
        return m
    return None


def probe_from_name(name: str) -> tuple[str, int] | None:
    """Extract ``(model, number)`` probe identity from *name*."""
    parts = parse_name(name.lower())
    if not parts:
        return None
    model = parts.get("model", "") or parts.get("type", "")
    return model, int(parts["number"]) if parts.get("number") else 0


def mod_name(file_in: str | PurePath, add_prefix: str = "", parse: bool = True) -> tuple[str | None, Path]:
    """Normalize a TCM filename to ``{add_prefix}{pcid}-{comment}.{ext}``.

    Leading zeros in the probe number are stripped; a trailing suffix becomes a
    ``-`` delimited comment.  Glob patterns retain wildcard characters.
    """
    file_in = PurePath(file_in)
    name = file_in.stem.lower().replace("inkl", "incl")
    model = None
    if parse:
        b_pattern = "*" in name or "?" in name
        if m := parse_name(name):
            model = m["model"] or m["type"]
            if b_pattern:
                name = "{chars0}{type}{chars1}{model}{chars2}{number}{chars3}".format_map(m)
            else:
                name = "{type}_{model}{number}".format_map(m)
                if comment := m.get("comment", "").lstrip("_-"):
                    name = f"{name}-{comment}"
                if not m["number"]:
                    lf.debug("Bad probe name {}: probe number not detected", file_in)
        elif not b_pattern:
            lf.debug("Not known probe name: {}", file_in)
        if add_prefix:
            name = re.sub(r"^\*?([^*.]*)", lambda match: f"{add_prefix}{match.group(0)}", name)
    else:
        name = f"{add_prefix}{name.lstrip(add_prefix)}"
    return model, file_in.with_name(name).with_suffix(file_in.suffix)


# ``pd.to_datetime`` component name → raw byte-string date column.  Parsing integer
# components avoids the per-value decode/zfill/str.cat cost of building ISO strings.
_DATE_COMPONENT_COLUMNS: tuple[tuple[str, str], ...] = (
    ("year", "yyyy"),
    ("month", "mm"),
    ("day", "dd"),
    ("hour", "HH"),
    ("minute", "MM"),
    ("second", "SS"),
)


# =========================================================================== #
# Low-level helpers
# =========================================================================== #


def chars_array_to_datetimeindex(
    date: np.ndarray | pd.Series, dtype: np.dtype, format: str = "%Y-%m-%dT%H:%M:%S"
) -> pd.DatetimeIndex:
    """Error-corrected conversion of byte/string date arrays to DatetimeIndex.

    Bad or unparseable entries are forward-filled with the previous good value.
    """
    try:
        is_series = isinstance(date, pd.Series)
        if isinstance(date.iat[0] if is_series else date[0], bytes):
            date = (date.str.decode if is_series else (lambda **kw: np.char.decode(date, **kw)))(
                encoding="utf-8", errors="replace"
            )
    except Exception:
        pass

    try:
        date = date.astype(dtype)
    except TypeError as e:
        print(f"Date strings converting to {dtype} error: ", errors.standard_error_info(e))
    except ValueError as e:
        print("Bad date: ", errors.standard_error_info(e))

    try:
        date = pd.to_datetime(date, format=format, errors="coerce")
        t_is_bad = date.isna()
        if t_is_bad_sum := t_is_bad.sum():
            lf.warning("replacing {:d} bad strings with previous", t_is_bad_sum)
            date.ffill(inplace=True)
        if date.dtype != dtype:
            date = date.astype(dtype)
    except Exception as e:
        print("to_datetime not works", errors.standard_error_info(e))
        raise
    return pd.DatetimeIndex(date)


def fill0(arr: np.ndarray, width: int) -> np.ndarray:
    """Right-justify byte array with ``b'0'``."""
    return np.char.rjust(arr.astype(f"|S{width}"), width, fillchar=b"0")


def out_fields(
    types: Mapping[str, type],
    keys_del: Iterable[str] | None = (),
    add_before: Mapping[str, type] | None = None,
    add_after: Mapping[str, type] | None = None,
) -> dict[str, type]:
    """Remove ``keys_del`` from ``types`` and add ``add_before`` / ``add_after``."""
    if add_before is None:
        add_before = {}
    if add_after is None:
        add_after = {}
    return {**add_before, **{k: v for k, v in types if k not in keys_del}, **add_after}


def log_csv_specific_param_operation(key_logged: str, functions_str: Sequence[str], cfg_in) -> None:
    """Log csv_specific_param operations once per cfg_in session."""
    key_logged_full = f"csv_specific_param_logged{'-' if key_logged else ''}{key_logged}"
    if not cfg_in.get(key_logged_full):
        cfg_in[key_logged_full] = True
        lf.info(f"csv_specific_param {list(functions_str)} modifications applied")


def param_funs_closure(
    csv_specific_param: Mapping[str, Callable[[str], Any] | float],
    cfg_in: Mapping[str, Any],
) -> Mapping[str, Callable[[str], Any]]:
    """Convert ``csv_specific_param`` dict to per-column assignment functions.

    Suffix ``_fun`` → apply callable; suffix ``_add`` → add constant.
    Used by :func:`loaded_corr`.
    """
    params_funs: dict[str, Callable] = {}
    for k, fun_or_const in csv_specific_param.items():
        param, fun_id = k.rsplit("_", 1)
        if fun_id == "fun":

            def fun(prm, f):
                param_closure = prm
                v_closure = f
                params_closure = f.__code__.co_varnames

                if len(params_closure) <= 1:

                    def fun_closure(x):
                        return v_closure(x[param_closure])
                else:
                    params_closure = list(params_closure)

                    def fun_closure(x):
                        return v_closure(*x[params_closure].T.values)

                return fun_closure

        elif fun_id == "add":

            def fun(prm, const):
                param_closure = prm
                v_closure = const

                def fun_closure(x):
                    return x[param_closure] + v_closure

                return fun_closure
        else:
            continue
        params_funs[param] = fun(param, fun_or_const)
    if params_funs:
        log_csv_specific_param_operation("", params_funs.keys(), cfg_in)
    return params_funs


# =========================================================================== #
# day_jumps_correction — correct day-boundary jumps in corrupted time series
# =========================================================================== #


def day_jumps_correction(
    cfg_in: Mapping[str, Any],
    t: np.ndarray | pd.DatetimeIndex,
    path_save_image: str = "day_jumps_corr",
):
    """Correct day jumps (up/down) caused by unsynchronised date+time sources."""
    dT_day_jump = np.timedelta64(1, "D")
    init.set_field_if_no(cfg_in, "time_last", t[0])

    dT = np.diff(
        np.insert(
            t if isinstance(t, np.ndarray) else t.to_numpy(),
            0,
            0 if cfg_in["time_last"] is pd.NaT else cfg_in["time_last"],
        )
    )
    dT_resolution = max(np.timedelta64(1, "s"), np.median(dT)) * 10

    def _b_day_jump(dT_arr, dT_day=dT_day_jump, dT_res=dT_resolution, *, up: bool):
        return np.logical_and(
            (dT_day - dT_res < dT_arr) if up else (-dT_day + dT_res > dT_arr),
            (dT_arr <= dT_day + dT_res) if up else (dT_arr >= -dT_day - dT_res),
        )

    jumpU = np.flatnonzero(_b_day_jump(dT, up=True))
    jumpD = np.flatnonzero(_b_day_jump(dT, up=False))

    lU, lD = len(jumpU), len(jumpD)
    if lU or lD:
        jumps = np.hstack((jumpU, jumpD))
        ijumps = np.argsort(jumps)
        jumps = np.append(jumps[ijumps], len(t))
        bjumpU = np.append(np.ones(lU, np.bool_), np.zeros(lD, np.bool_))[ijumps]
        t_orig = t
        for bjU, jSt, jEn in zip(bjumpU[::2], jumps[:-1:2], jumps[1::2]):
            t_datetime = (
                datetime.fromtimestamp(t[jSt].astype(datetime) * 1e-9, UTC)
                if isinstance(t, np.ndarray)
                else t[jSt]
            )
            if bjU:
                t[jSt:jEn] -= dT_day_jump
                print(
                    f"Date correction to {t_datetime:%d.%m.%y}UTC: day jumps up was detected in [{jSt}:{jEn}] rows"
                )
            else:
                t[jSt:jEn] += dT_day_jump
                print(
                    f"Date correction to {t_datetime:%d.%m.%y}UTC: day jumps down was detected in [{jSt}:{jEn}] rows"
                )
        if t_orig is not None and path_save_image:
            try:
                # Pass int64 nanoseconds — same convention as time_corr's call at csv_io.time_corr:872
                time_corr.save_time_corr_diagnostics(
                    t_orig.view("i8"), t.view("i8"), np.ones_like(t, np.bool_), cfg_in, "day_jumps_corr"
                )
            except Exception:
                lf.debug("failed to save diagnostics", exc_info=True)
    return t


# =========================================================================== #
# concat_to_iso8601 — byte-string date/time columns → ISO 8601 series
# =========================================================================== #


def concat_to_iso8601(a: pd.DataFrame) -> pd.Series:
    """Concatenate ``yyyy,mm,dd,HH,MM,SS`` byte-string columns → ISO 8601 series."""
    d = a["yyyy"].str.decode("utf-8")
    d = d.str.cat([a[c].str.decode("utf-8").str.zfill(2) for c in ["mm", "dd"]], sep="-")
    t = a["HH"].str.decode("utf-8").str.zfill(2)
    t = t.str.cat([a[c].str.decode("utf-8").str.zfill(2) for c in ["MM", "SS"]], sep=":")
    return d.str.cat(t, sep="T")


# =========================================================================== #
# Public API — loaded_tcm
# =========================================================================== #


def loaded_tcm(
    a: pd.DataFrame,
    cfg_in: Mapping[str, Any] = None,
    csv_specific_param: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """TCM inclinometer post-load processing.

    - Converts ``yyyy..SS`` byte columns → ``datetime64[ns]`` ``Time``.
    - Applies ``time_shift`` bad-time correction (linear or affine).
    - Inverts magnetometer channels if ``invert_magnetometer`` is set.
    """
    # Fast path: parse the six byte-string date columns directly into integer
    # components (avoids the slow decode/zfill/str.cat pipeline in
    # concat_to_iso8601).  Bad values make the integer cast fail; fall back to
    # the legacy string parser, which forward-fills unparseable entries.
    try:
        tim_index = pd.DatetimeIndex(
            pd.to_datetime(
                {unit: a[col].to_numpy().astype(int) for unit, col in _DATE_COMPONENT_COLUMNS},
                errors="coerce",
            )
        )
        if tim_index.isna().any():
            tim_index = pd.DatetimeIndex(pd.Series(tim_index).ffill())
    except (ValueError, TypeError) as exc:
        lf.debug("Fast date-component parsing failed ({}); using ISO string parser", exc)
        try:
            date = concat_to_iso8601(a)
        except Exception:
            lf.exception("Can not convert date in {}", a)
            raise
        tim_index = chars_array_to_datetimeindex(date, "datetime64[ns]")

    # time_shift correction
    if csv_specific_param is not None:
        key = "time_shift"
        try:
            cfg_dt = csv_specific_param[key]
        except KeyError:
            cfg_dt = None
        if cfg_dt:
            dt0 = pd.Timedelta(cfg_dt.get("dt0", "0s"))
            time_raw_st = cfg_in.get("time_raw_st")
            if not time_raw_st:
                time_raw_st = tim_index[0]
                cfg_in["time_raw_st"] = time_raw_st

            time_st = time_raw_st + dt0
            time_en = pd.Timestamp(cfg_dt["time_en"])
            dt_full = (time_en - time_st).as_unit("ns")

            linear_len = cfg_dt.get("linear_len")
            if linear_len:
                dt = np.arange(cfg_in["n_rows"], cfg_in["n_rows"] + len(tim_index)) * (dt_full / linear_len)
                tim_index = pd.DatetimeIndex(time_st + dt)
                lf.info(
                    "{} applied: replacing time by series of {:g} Hz from {:%y-%m-%d %H:%M:%S} + {}",
                    key,
                    linear_len / dt_full.total_seconds(),
                    time_st,
                    dt0 or "0s",
                )
            else:
                dt_end = pd.Timedelta(cfg_dt.get("dt_end", pd.NaT))
                if pd.isna(dt_end):
                    time_raw_en = pd.Timestamp(cfg_dt["time_raw_en"])
                    try:
                        dt_end = time_en - time_raw_en
                    except KeyError:
                        lf.info(
                            "Can not apply {} to data: (time_en and time_raw_en) or dt_end must be specified. "
                            "time_raw_st={:%y-%m-%d %H:%M:%S}, dt0={}, linear_len={}",
                            key,
                            time_raw_st,
                            dt0 or "0s",
                            linear_len,
                        )
                else:
                    time_raw_en = time_en - dt_end
                    dt_raw_full = (time_raw_en - time_raw_st).as_unit("ns")

                dt_end_ns = dt_end.as_unit("ns")
                dt = (tim_index - time_raw_st) * (dt_end_ns / dt_raw_full)
                tim_index += dt0 + dt
                lf.info(
                    "{} applied. Parameters: time_st={:%y-%m-%d %H:%M:%S} + {}, dt_end={}",
                    key,
                    time_raw_st,
                    dt0 or "0s",
                    dt_end or "0s",
                )

        try:
            msg_time_rng = "{:%y-%m-%d %H:%M} – {:%m-%d %H:%M} ".format(*tim_index[[0, -1]].to_pydatetime())
        except KeyError:
            lf.warning("bad edge time")
            msg_time_rng = ""
        lf.debug("Time {}({} values) converted{}", msg_time_rng, tim_index.size, log_init.context_tag("file"))

        # invert_magnetometer
        key = "invert_magnetometer"
        try:
            invert_flag = csv_specific_param[key]
        except KeyError:
            invert_flag = False
        if invert_flag and "Mx" in a.columns:
            magnetometer_channels = ["Mx", "My", "Mz"]
            # Once per file: "once" keys on the message and the log_context scope.
            lf.debug(
                "'{key}' applied{file}",
                {"key": key, "file": log_init.context_tag("file"), "filter_same": "once"},
            )
            a.loc[:, magnetometer_channels] = -a.loc[:, magnetometer_channels].values
            # no .copy() here: assign(Time=…) on return rebuilds the frame;
            # deep-copying a 5M-row float64 frame triggers _consolidate_inplace
            # → _merge_blocks → argsort which doubles peak memory (~150 MiB
            # transient for a single 2-col float64 block), causing
            # _ArrayMemoryError when heap is already strained.
        elif invert_flag:
            lf.debug("'{}' skipped — no magnetometer columns{}", key, log_init.context_tag("file"))

    return a.assign(Time=tim_index)


# =========================================================================== #
# Public API — loaded_corr
# =========================================================================== #


def loaded_corr(
    a: pd.DataFrame | np.ndarray,
    cfg_in: Mapping[str, Any],
    csv_specific_param: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Apply oneliner ``csv_specific_param`` corrections (``_fun`` / ``_add`` suffixes)."""
    if csv_specific_param is not None:
        params_funs = param_funs_closure(csv_specific_param, cfg_in)
        if params_funs:
            return a.assign(**params_funs)
    return a


# =========================================================================== #
# TCM column formats
# =========================================================================== #

format_parts_all = {
    "yyyy(text),mm(text),dd(text),HH(text),MM(text),SS(text)": {
        "regex": century + rb"\d{2}(,\d{1,2}){5}",
        "dtype": "|S4 |S2 |S2 |S2 |S2 |S2",
    },
    "Ax,Ay,Az,Mx,My,Mz": {
        "regex": rb"(,\-?\d{1,6}){6}",
        "dtype": "i2 i2 i2 i2 i2 i2",
    },
    "P_counts": {"regex": rb"(,\-?\d{1,8})", "dtype": "i4"},
    "Temp": {"regex": rb",\-?\d{1,3}(\.\d{1,2})?", "dtype": "f8"},
    "TempP": {"regex": rb",\-?\d{1,3}(\.\d{1,2})?", "dtype": "f8"},
    "Battery": {"regex": rb",\d{1,2}(\.\d{1,2})?", "dtype": "f8"},
}

aliases = {
    "Y,M,D,H,M,S": "yyyy(text),mm(text),dd(text),HH(text),MM(text),SS(text)",
    "ADC": "P_counts",
    "T": "Temp",
    "TP": "TempP",
    "Tempr": "Temp",
    "TemprPres": "TempP",
    "Bat": "Battery",
}

column_formats = ColumnFormats(format_parts_all, aliases, default_skiprows=3)

# Bytes of a valid data row besides the separator: signed numbers, exponent and
# padding.  Text lines inside the data area (repeated header, units, noise) are
# flagged by ``csv_io.clean``.
DATA_BYTES = b"0123456789+-.eE \t"
# Keep at most this many head lines in a corrected file (the newest ones).
KEEP_HEADER_ROWS = 3


def clean_fmt(file_params: Mapping[str, Any], sep: str = ",", ncols: int | None = None) -> csv_clean.Fmt:
    """Cleaner layout for TCM text files ⇒ the header line is the last head row.

    ``ncols`` is the raw field count; ``None`` lets the cleaner infer it from the
    last head line.  ``keep_head`` trims older head lines, and ``row`` enables
    trimming junk after a valid data row.
    """
    skiprows = int(file_params.get("skiprows") or 0)
    return csv_clean.Fmt(
        sep=sep,
        n_head=skiprows,
        keep_head=min(KEEP_HEADER_ROWS, skiprows) or None,
        ncols=ncols,
        allowed=DATA_BYTES,
        row=file_params.get("text_line_regex"),
    )


def format_parts_select(text_type: str) -> list[str]:
    """Default column groups for a TCM probe model in raw-file order."""
    date = "yyyy(text),mm(text),dd(text),HH(text),MM(text),SS(text)"
    return [date] + (
        (["Ax,Ay,Az,Mx,My,Mz"] if text_type != "w" else [])
        + (["Battery", "Temp"] if text_type in ("i", "", "b") else ["P_counts", "Temp", "TempP", "Battery"])
    )


loaded_row = loaded_tcm
