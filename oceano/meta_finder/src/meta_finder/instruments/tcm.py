"""TCM instrument specification: naming, column formats and row loaders."""

from __future__ import annotations

import itertools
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

# Limits of datetime64[ns] (the pipeline's time dtype), with one day of slack.
_NS_MIN_TS = pd.Timestamp("1677-09-22")
_NS_MAX_TS = pd.Timestamp("2262-04-11")


def _ns_index(date: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """NaT for out-of-ns-range values, previous-good fill for unparseable ones.

    Out-of-range values are **not** filled: ``input.time_ranges`` / NaN handling
    drops them, while filling would silently move future/garbage rows into range.
    """
    oob = (date < _NS_MIN_TS) | (date > _NS_MAX_TS)
    s = pd.Series(date).where(~oob)
    if n_bad := int(s.isna().sum() - oob.sum()):
        lf.warning("replacing {:d} unparseable timestamp(s) with previous", n_bad)
        s = s.ffill()
    if n_oob := int(oob.sum()):
        lf.warning("leaving {:d} out-of-range timestamp(s) empty (dropped by input.time_ranges)", n_oob)
    return pd.DatetimeIndex(s.where(~oob))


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


def has_probe_number(name: str) -> bool:
    """Whether *name* carries a probe number (a real probe, not a prefix-only match).

    ``parse_name`` matches many non-probe names by their first type letter
    (``info_devices`` ⇒ type ``i``, empty number); corrected-name helpers must
    treat those as non-probes instead of normalizing them.
    """
    return bool((parts := parse_name(name.lower())) and parts.get("number"))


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


# Corrected names carry the start of their content as a ``yymmdd_HHMM@`` prefix
# (the same prefix as the run YAML) and an optional ``.partN`` suffix when one
# source line block was split off (see csv_io.clean).
_CORR_DATE_RE = re.compile(r"^(?P<date>\d{6}_\d{4})@")
_CORR_PART_RE = re.compile(r"\.part(?P<part>\d+)$")


def is_corrected_name(name: str | PurePath) -> bool:
    """Whether *name* denotes a corrected file (``@`` before the probe identity, any date prefix)."""
    return "@" in PurePath(name).stem


def split_corrected_stem(stem: str) -> tuple[str | None, str, int]:
    """``221003_0752@i_b28.part2`` ⇒ ``("221003_0752", "i_b28", 2)``; defaults ``(None, stem, 1)``."""
    m = _CORR_DATE_RE.match(stem)
    rest = stem[m.end() :] if m else stem.lstrip("@")
    if pm := _CORR_PART_RE.search(rest):
        return (m["date"] if m else None), rest[: pm.start()], int(pm["part"])
    return (m["date"] if m else None), rest, 1


def corrected_name(file_in: str | PurePath, date_prefix: str | None = None, part: int | None = None) -> Path:
    """Canonical corrected name ``{yymmdd_HHMM}@{pcid}[-comment][.partN].{ext}``.

    *date_prefix* (``yymmdd_HHMM``) overrides a prefix already in *file_in*; *part*
    overrides an existing ``.partN`` (the existing one is kept when None, and part 1
    has no suffix).
    """
    p = PurePath(file_in)
    date_old, stem, part_old = split_corrected_stem(p.stem)
    if not has_probe_number(stem):
        return p  # not a probe file: nothing to correct
    date = date_prefix or date_old
    _, norm = mod_name(stem, parse=True, add_prefix="")
    n = part_old if part is None else part
    name = f"{date}@{norm.stem}" if date else f"@{norm.stem}"
    suffix = p.suffix.lower()  # corrected files are always created with a lower-case extension
    return p.with_name(f"{name}.part{n}{suffix}" if n > 1 else f"{name}{suffix}")


def date_prefix(value: Any) -> str:
    """``yymmdd_HHMM`` of one time value or of a window's first edge (``""`` when absent).

    A string is one timestamp (never a sequence of characters); a list/tuple is
    a window and only its first edge is used.  This is the single prefix rule
    shared by corrected data names and run YAML stems.
    """
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        value = value[0] if value else None
    if not value:
        return ""
    dt = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace(" ", "T", 1))
    return dt.strftime("%y%m%d_%H%M")


def dated_stem(stem: str, window: Sequence[Any]) -> str:
    """Replace/add the ``yymmdd_HHMM@`` prefix of *stem*; an empty window keeps ``@``.

    The pcid/comment text after ``@`` is preserved, so a renamed config keeps its
    identity while the date prefix follows the window.
    """
    rest = stem.split("@", 1)[-1]
    prefix = date_prefix(window)
    return f"{prefix}@{rest}" if prefix else f"@{rest}"


def corrected_candidates(path: str | PurePath) -> list[Path]:
    """Existing corrected files of *path*'s probe beside it: any date prefix, parts in order.

    This is the probe-wide question (rarely needed).  A probe may own several source
    files, so prefer :func:`corrected_for` when one specific file is meant.
    """
    p = Path(path)
    if not p.parent.is_dir() or not has_probe_number(p.stem):
        return []
    core = mod_name(p.name, parse=True, add_prefix="")[1]
    pat = re.compile(
        rf"^(\d{{6}}_\d{{4}})?@{re.escape(core.stem)}(\.part\d+)?{re.escape(core.suffix.lower())}$",
        re.IGNORECASE,
    )
    return sorted(
        {f for f in p.parent.glob(f"*@{core.stem}*{core.suffix}") if f.is_file() and pat.match(f.name)},
        key=lambda f: (split_corrected_stem(f.stem)[2], f.name),
    )


def corrected_for(path: str | PurePath, date_prefix: str | None = None) -> Path | None:
    """The corrected counterpart of **one** source file (not the whole probe).

    Matching order: the exact spelling, then the same ``yymmdd_HHMM@`` prefix,
    then the only corrected file sharing the core.  Several files with different
    prefixes and no exact/prefix hit ⇒ ambiguous ⇒ ``None``: only the config
    decides which source file is meant, so a probe-wide guess is never made.
    """
    p = Path(path)
    if not (cands := corrected_candidates(p)):
        return None
    wanted = p.name.lower()
    if exact := [c for c in cands if c.name.lower() == wanted]:
        return exact[0]
    prefix = date_prefix or split_corrected_stem(p.stem)[0]
    if prefix and (by_prefix := [c for c in cands if split_corrected_stem(c.stem)[0] == prefix]):
        return by_prefix[0]
    if len(cands) == 1:
        return cands[0]
    lf.debug(
        "{}: {} corrected variants with different prefixes ⇒ ambiguous",
        p.name,
        len(cands),
    )
    return None


def raw_for(path: str | PurePath) -> Path | None:
    """The raw counterpart of **one** corrected file beside it (mirror of :func:`corrected_for`).

    A config may reference the ``@`` name before the first read creates it, so
    a corrected path whose file is absent resolves to the unique non-corrected
    sibling sharing its normalized core stem; several candidates ⇒ ``None``
    (never a probe-wide guess).  A non-corrected path resolves to itself when
    it exists.
    """
    p = Path(path)
    if not is_corrected_name(p):
        return p if p.is_file() else None
    if not p.parent.is_dir() or not has_probe_number(p.stem):
        return None
    core = mod_name(p.name, parse=True, add_prefix="")[1]
    cands = [
        f
        for f in p.parent.glob(f"*{core.suffix}")
        if f.is_file()
        and not is_corrected_name(f)
        and mod_name(f.name, parse=True, add_prefix="")[1].stem == core.stem
    ]
    return cands[0] if len(cands) == 1 else None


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


def frame_time_ns(frame: pd.DataFrame) -> np.ndarray | None:
    """Timestamp ns of a raw TCM frame from its date component columns (``None`` when unparseable)."""
    try:
        return (
            pd.DatetimeIndex(
                pd.to_datetime(
                    {unit: frame[col].to_numpy().astype(int) for unit, col in _DATE_COMPONENT_COLUMNS},
                    errors="coerce",
                )
            )
            .as_unit("ns")
            .asi8
        )
    except (KeyError, TypeError, ValueError):
        return None


# =========================================================================== #
# Low-level helpers
# =========================================================================== #


def chars_array_to_datetimeindex(
    date: np.ndarray | pd.Series, dtype: np.dtype, format: str = "%Y-%m-%dT%H:%M:%S"
) -> pd.DatetimeIndex:
    """Error-corrected conversion of byte/string date arrays to DatetimeIndex.

    Unparseable **and out-of-ns-range** entries become NaT and are forward-filled
    from the previous good value; a bad instrument date never raises here (the
    time-range mask downstream drops NaT rows).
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
        date = date.astype(dtype)  # fast path: clean ISO arrays convert directly
    except (TypeError, ValueError):
        pass  # fall through to the coercion below

    try:
        date = pd.to_datetime(date, format=format, errors="coerce")
    except (TypeError, ValueError) as exc:
        lf.warning("timestamps unparseable ({}); all values set to NaT", errors.standard_error_info(exc))
        date = pd.Series(pd.NaT, index=range(len(date)))
    idx = pd.DatetimeIndex(date)
    return _ns_index(idx).astype(dtype)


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
        tim_index = _ns_index(
            pd.DatetimeIndex(
                pd.to_datetime(
                    {unit: a[col].to_numpy().astype(int) for unit, col in _DATE_COMPONENT_COLUMNS},
                    errors="coerce",
                )
            )
        )
    except (ValueError, TypeError) as exc:
        lf.debug("Fast date-component parsing failed ({}); using ISO string parser", exc)
        try:
            date = concat_to_iso8601(a)
        except Exception:
            # Never dump a chunk (a 200k-row frame formats to tens of MB) into the log.
            lf.exception("Can not convert date in {} shape={}", type(a).__name__, getattr(a, "shape", None))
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
# Pre-data records kept (the last ones) above the column header in a corrected file.
KEEP_HEAD_OTHER = 2
# Head lines inspected for the first data row (mirrors the header detector's window).
HEAD_SCAN_ROWS = 100


def clean_head(
    lines: Sequence[bytes], file_params: Mapping[str, Any], sep: str = ","
) -> tuple[int | None, tuple[bytes, ...] | None]:
    """Normalise the pre-data head of a TCM text file ⇒ ``(first data line, replacement head)``.

    Lines are bytes with terminators.  The first line matching the load row regex
    (`text_line_regex`) starts the data; every line before it is classified:

    - ``HEADER`` — as many fields as the first data row and every field starts with
      an ASCII letter (the last such line wins; an earlier *different* one counts
      as OTHER, an earlier copy of the chosen one — same fields, spacing aside —
      is dropped so a corrected file never carries the same header twice);
    - ``DATA_LIKE`` — at least 6 fields, the first not letter-led and a majority of
      fields not starting with a letter (digits/signs/junk-prefixed numbers): a
      corrupted data row (its field count may differ — separators themselves get
      corrupted/merged) ⇒ replaced by one ``corrected {today}`` marker line;
    - ``OTHER`` — anything else (preamble, units, an earlier header): the last
      `KEEP_HEAD_OTHER` ones are kept verbatim.

    The clean head is ``OTHER``(≤2) + marker (only when a DATA_LIKE line existed or
    OTHER+header would be a single line — always ≥2 lines) + the original HEADER, or
    the synthetic header built from the load format (`header`, ``(text)`` stripped)
    when no HEADER matched — so the next load detects the header instead of falling
    back to the `text_type` defaults.  ``(None, None)`` ⇒ no layout/no data row in
    the window (caller keeps the old `skiprows` policy); a replacement identical to
    the source head ⇒ ``(data_start, None)``.  A synthetic header is refused when
    the load layout's width disagrees with the actual data row (wrong default ⇒
    keeping the old head is no worse, and the mismatch is logged).
    """
    row, canonical = file_params.get("text_line_regex"), file_params.get("header")
    if not row or not canonical:
        return None, None
    pat = re.compile(row) if isinstance(row, (bytes, bytearray)) else row
    sep_b = sep.encode()
    content = lambda ln: ln[:-2] if ln.endswith(b"\r\n") else ln[:-1] if ln.endswith(b"\n") else ln  # noqa: E731
    data_start = next((i for i, ln in enumerate(lines) if pat.match(content(ln))), None)
    if data_start is None:
        return None, None
    ncols = len(content(lines[data_start]).split(sep_b))

    def is_header(ln: bytes) -> bool:
        """Column-name row ⇒ data width, every field starting with an ASCII letter."""
        fs = content(ln).split(sep_b)
        return len(fs) == ncols and all(f.strip()[:1].isalpha() for f in fs)

    def is_data_like(ln: bytes) -> bool:
        """Corrupted data row(s) ⇒ ≥6 fields, first not letter-led, majority not letter-led.

        No width requirement: corrupted separators merge/split fields (10 or 25 fields for a
        14-column row both occur in the wild), while a letter-led line (header/units/preamble
        text) can never look like data this way.
        """
        fs = content(ln).split(sep_b)
        return (
            len(fs) >= 6
            and not fs[0].strip()[:1].isalpha()
            and sum(1 for f in fs if not f.strip()[:1].isalpha()) * 2 > len(fs)
        )

    pre = lines[:data_start]
    header_idx = next((i for i in range(data_start - 1, -1, -1) if is_header(pre[i])), None)
    # Fields of the chosen header ⇒ earlier copies of it (same fields, spacing aside) are dropped,
    # so the clean head never repeats the same header (a device may emit it around a banner line).
    chosen = [f.strip() for f in content(pre[header_idx]).split(sep_b)] if header_idx is not None else None
    has_data_like = any(is_data_like(ln) for ln in pre)
    others = [
        ln
        for i, ln in enumerate(pre)
        if i != header_idx
        and content(ln).strip()
        and not is_data_like(ln)
        and not (chosen is not None and [f.strip() for f in content(ln).split(sep_b)] == chosen)
    ]
    term = b"\r\n" if pre and pre[0].endswith(b"\r\n") else b"\n"
    if header_idx is not None:
        header_line = pre[header_idx]
    else:
        names = [c.strip() for c in str(canonical).split(sep)]
        if len(names) != ncols:
            lf.warning(
                "clean_head: load layout has {} columns but data row has {} ⇒ no synthetic header",
                len(names),
                ncols,
            )
            return data_start, None
        header_line = sep.join(c.removesuffix("(text)") for c in names).encode() + term
    clean_lines = [*others[-KEEP_HEAD_OTHER:]]
    if has_data_like or not clean_lines:  # marker replaces DATA_LIKE rows; also the ≥2-lines filler
        clean_lines.append(f"corrected {datetime.now().date().isoformat()}".encode() + term)
    clean_lines.append(header_line)
    return data_start, (None if clean_lines == list(pre) else tuple(clean_lines))


def clean_fmt(
    file_params: Mapping[str, Any],
    sep: str = ",",
    ncols: int | None = None,
    *,
    head_lines: tuple[bytes, ...] | None = None,
    n_head: int | None = None,
) -> csv_clean.Fmt:
    """Cleaner layout for TCM text files ⇒ the header line is the last head row.

    ``ncols`` is the raw field count; ``None`` lets the cleaner infer it from the
    last head line.  ``row`` enables trimming junk after a valid data row.

    The pre-data head is normalised by `clean_head` (see its contract) whenever
    the head bytes are available: explicitly via ``head_lines``/``n_head`` (the
    caller read them, archives included), else via a loose ``head_path`` entry in
    *file_params*.  A normalised head replaces `keep_head` (the cleaner rewrites
    it as one undoable head hunk); without one, `keep_head` trims older head lines.
    """
    skiprows = int(file_params.get("skiprows") or 0)
    if head_lines is None and n_head is None and (hp := file_params.get("head_path")):
        try:
            with open(hp, "rb") as f:
                head_src = [ln for ln in itertools.islice(f, HEAD_SCAN_ROWS)]
        except OSError:
            head_src = []
        n_head, head_lines = clean_head(head_src, file_params, sep)
    n_head = skiprows if n_head is None else n_head
    return csv_clean.Fmt(
        sep=sep,
        n_head=n_head,
        keep_head=None if head_lines is not None else (min(KEEP_HEADER_ROWS, n_head) or None),
        ncols=ncols,
        allowed=DATA_BYTES,
        row=file_params.get("text_line_regex"),
        head_lines=head_lines,
    )


def format_parts_select(text_type: str) -> list[str]:
    """Default column groups for a TCM probe model in raw-file order."""
    date = "yyyy(text),mm(text),dd(text),HH(text),MM(text),SS(text)"
    return [date] + (
        (["Ax,Ay,Az,Mx,My,Mz"] if text_type.lower() != "w" else [])
        + (
            ["Battery", "Temp"]
            if text_type.lower() in ("i", "", "b")
            else ["P_counts", "Temp", "TempP", "Battery"]
        )
    )


loaded_row = loaded_tcm
