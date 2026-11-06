"""Veusz entry-point name syntax — single source for stub/file/dir name parsing.

Stub name encodes time range, devices, decimation
(:func:`get_info_from_filename`); parent ``vsz*`` folder name supplies defaults
(:func:`parse_parent`). Consumed by :mod:`vsz_loader` and mirrored by
``tcm/vsz_gen.py`` stub generation.

Name units: years 'Y', months 'M', weeks 'W', days 'D'; hours 'h', minutes 'm', seconds 's'.
"""

import re
from calendar import monthrange
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, Final

import layout_env as env
import numpy as np

re_dt_val = r"(?P<dt>\d+\.?\d*)(?P<dt_u>[YMWDhms])(?:in)?"  # `(?:in)` for `min` (minutes alternative to `m`)


def add_months(t: np.timedelta64, months: int):
    """Add months to a numpy.datetime64[s] object."""
    # Convert numpy.datetime64 to a datetime object
    ts = t.item()
    year, month, day, *time_part, _, _, _ = ts.timetuple()
    # Add months handling year overflow
    year, month = divmod(year * 12 + month + months - 1, 12)
    month += 1  # Month is 1-based
    day = min(day, monthrange(year, month)[1])  # Handle month day overflow

    # Construct new datetime with the new year, month, day
    new_dt = datetime(year, month, day, *time_part)

    # Convert back to numpy datetime64
    return np.datetime64(new_dt.strftime("%Y-%m-%dT%H:%M:%S"))


def get_info_from_filename(basename) -> tuple[tuple[Any] | None, Mapping[str, Any]]:
    """
    :param basename: vsz file base name - string to get interval [s] of data to load.
    After units may be any characters that will not be used here
    {t_start or dt_to_last}{dt}[d{decimation}][@{type}{model}{number}], where:
    - t_start: start date and time,
    - dt_to_last: time interval to last db data to find t_start.
    - dt: time interval to overwrite ``dt`` argument,
    - {type}{model}{number} - optional device info for allowed devices
    (for example, "wind" is not allowed: You need remove it before call)
    Date units are years ('Y'), months ('M'), weeks ('W'), and days ('D'), while the time units are hours ('h'), minutes ('m'), seconds ('s')
    :return: (time_range, out_info) where out_info dict of info extracted from basename, without info about
    time_range
    Prints '"{basename}" -> {time_range}, {out_info}'
    Example
    If dt = '5min' then converts:
    - If dt = '5min':  200917_2000i03.vsz -> (['2020-09-17T20:00:00', '2020-09-17T20:05:00'], 'incl03')
    - If last data in db was at '2020-09-17T20:20:00'
    3h_to_last_tr0 -> (['2020-09-17T20:15:00', '2020-09-17T20:20:00'], 'tr0')
    """

    MAX_DEV: Final[int] = 9  # allow comma separated list of this + 1 number of devices
    _TYPE: Final[str] = r"(?:i(?:ncl)?|INKL|w|tr|ADV|ECMWF|CMEMS)"
    _NUM: Final[str] = r"\d+(?:-\d+)?"
    print(f'"{basename}"', end=" ")
    custom_device_types = ("i", "w", "tr")  # our devices which pids will have zero prefix if `number` < 2

    def _time(suffix: str = "", date_mandatory: bool = False) -> str:
        opt_date = "" if date_mandatory else "?"
        return "[_T]?".join(
            "".join(rf"(?P<{t}{suffix}>\d\d){opt}" for t in time_fields)
            for time_fields, opt in [(("yy", "mm", "dd"), opt_date), (("HH", "MM", "SS"), "?")]
        )

    def _device(i: int, allow_type_only: bool = False, last: bool = False) -> str:
        """
        Regex to get `model` and `number`
        Must ends with number except for last device where allowed any [A-Za-z_-] chars
        optionally ending with numbers (for `number`)
        """
        # some allowed types&models are switches under "Load text file(s) in Veusz" below
        return (
            (  # Intended use: Single identifier; ≥1 of type|model required (number alone is rejected)
                rf"(?P<type{i}>{_TYPE})?_?(?P<model{i}>[A-Za-z][A-Za-z_-]*)?"
                rf"(?(type{i})|(?(model{i})|(?!)))"  # type ✓ → ok; else model ✓ → ok; else ✗
                rf"(?P<number{i}>{_NUM})?"
            )
            if allow_type_only
            # Intended use: One of multiple identifiers
            else (
                rf"(?=[A-Za-z0-9])"
                rf"(?P<type{i}>{_TYPE})?_?"
                rf"(?P<model{i}>[DBPdbp])?"
                rf"(?P<number{i}>{_NUM}){'?' if last else ''}"
            )
        )

        # add if need: Regex field `is_type_mod` for last (used only if one) device just denotes that user
        # wants the type and model be used together

    def _devices(last: int) -> str:
        return "".join(
            rf"(?:{',' if i else ''}{_device(i, last=i == last)}){'?' if i else ''}" for i in range(last + 1)
        )

    re_cnt = r"(?:cnt=)(?P<cnt_st>\d+)(?:\-(?P<cnt_en>\d+))?"

    re_exp: Final[str] = "?".join([
        f"(?:{expr})"
        for expr in [
            rf"{_time(date_mandatory=True)}|(?P<dt_to_last>\d+(?:h|s))_to_last",
            rf"(?:\.\.|-){_time(suffix='e')}",
            rf"[_,]? ?(?:dt=)?{re_dt_val}",
            re_cnt,
            r"[,_]?d(?P<decimation>\d+)",
            r"[Ss]t_?(?P<st0>[A-Za-z\d_]+[^-,_])",  # station can be before devices
            rf"@(?:{_devices(MAX_DEV - 1)}|{_device(MAX_DEV, allow_type_only=True)})",
            r"[Ss]t_?(?P<st>[A-Za-z\d_]+[^-,_])",  # or station can be after devices
            r"[-,_] ?(?P<descr>[^@\d][^@]*)",
            r"\.vsz",
        ]
    ])

    if (re_parts := re.match(re_exp, basename)) is not None:
        re_parts = re_parts.groupdict()
    if re_parts is None:
        raise (NameError(f'File name: "{basename}" not matches regex "{re_exp}"'))
    elif re_parts["dt_to_last"]:
        t_start = np.timedelta64(-1, re_parts["dt_to_last"])
    elif re_parts["dd"]:
        for re_time_part in ["SS", "MM", "HH"]:
            if not re_parts[re_time_part]:
                re_parts[re_time_part] = "00"
        t_start = np.datetime64("20{yy}-{mm}-{dd}T{HH}:{MM}:{SS}".format_map(re_parts))
    else:
        t_start = None

    if t_start:
        if re_parts["dt"]:
            # Overwrite time_range
            if "." in re_parts["dt"]:
                re_parts["dt"], _ = re_parts["dt"].split(".", 1)
                dt = np.timedelta64(_, re_parts["dt_u"]).astype("m8[s]") / 10 ** len(_)
            else:
                dt = 0
            dt += np.timedelta64(re_parts["dt"], re_parts["dt_u"])
            time_range = [
                t_start,
                add_months(t_start, dt.astype("m8[M]").astype(int))
                if dt.dtype.str[-1] in ["Y", "M", "W"]
                else t_start + dt.astype("m8[s]"),
            ]
        elif re_parts["yye"]:
            # Parse end date
            n_add_months = 0
            if re_parts["dde"] is None:
                # Some date parts skipped in basename and regex returned them shifted to variables of bigger
                # time scale. => Shift back, replacing skipped with corresponding parts of start date
                if re_parts["mme"] is None:  # shift on 2 vars: (yye) mme dde -> yye mme (dde)
                    re_parts["mme"], re_parts["dde"] = re_parts["mm"], re_parts["yye"]
                    if re_parts["dde"] < re_parts["dd"]:  # need to increase mme by 1
                        n_add_months = 1
                else:  # shift on 1 var: (yye) [mme] dde -> yye (mme) [dde]
                    re_parts["mme"], re_parts["dde"] = re_parts["yye"], re_parts["mme"]
                    if re_parts["mme"] < re_parts["mm"]:  # need to increase yye by 1
                        n_add_months = 12
                re_parts["yye"] = re_parts["yy"]
            # replace skipped end time parts in basename with '00'
            if re_parts["SSe"] is None:
                re_parts["SSe"] = "00"
            if re_parts["MMe"] is None:
                re_parts["MMe"] = "00"
            if re_parts["HHe"] is None:
                re_parts["HHe"] = "00"
            t_end = np.datetime64("20{yye}-{mme}-{dde}T{HHe}:{MMe}:{SSe}".format_map(re_parts))
            if n_add_months:
                t_end = add_months(t_end, n_add_months)
            time_range = [t_start, t_end]
        else:
            time_range = [t_start, t_start]
    else:
        time_range = []

    devices = {}
    model = None
    device_type = None
    for i in range(MAX_DEV + 1):
        if not (number := re_parts.pop(f"number{i}")):
            device_type_cur = re_parts.pop(f"type{i}")
            if (model := re_parts.pop(f"model{i}")) is None:
                model = ""
            continue
        if "-" in number:
            st, en = number.split("-")
            numbers = range(int(st), int(en) + 1)
        else:
            numbers = [number]
        for number in numbers:
            number = int(number)
            try:
                device_type_cur = re_parts.pop(f"type{i}")
            except KeyError:
                pass
            else:
                if device_type_cur:
                    device_type = device_type_cur.replace("incl", "i", 1).replace("INKL", "i", 1)
            try:
                # model if is not specified: if device type is specified then set to default 'i' else previous
                model = re_parts.pop(f"model{i}")  # or device_type_cur or model or "i"
            except KeyError:
                pass
            else:
                if model is None:
                    model = ""
                if model == "i" and not device_type:
                    device_type_cur = device_type = model
                    model = ""

            pid = f"{model or device_type}{number:{'02d' if device_type in custom_device_types else 'd'}}"
            devices[pid] = {"type": device_type, "model": model, "number": number}

    out_info = {
        "devices": devices
        or {
            device_type_cur: {
                "type": device_type_cur,
                "model": model or device_type_cur,
                "number": number,
            }
        },
        "descr": re_parts["descr"],
        "is_type_mod": model and ("-" in model),  # re_parts[f"model{MAX_DEV}"] (?P<is_type_mod>-?)
    }
    if (d := re_parts["decimation"]):
        out_info["decimation"] = int(d)

    out_info["cnt_range"] = (
        ([int(i), int(d) if (d := re_parts["cnt_st"]) is not None else None])
        if (i := re_parts["cnt_st"]) is not None
        else None
    )

    if re_parts["st0"]:  # was temporary
        re_parts["st"] = re_parts.pop("st0")

    print("-> ", time_range, out_info, end="")
    return time_range, out_info



def parse_parent(parent: Path) -> tuple[list, np.timedelta64, dict]:
    """
    Defaults from a ``vsz*`` parent folder name: (time_range, dt, probes).

    Folder name may carry ``vsz(dir=...)`` navigation, ``range=...`` duration or date parts —
    normalized (``fake_in_stem``) to the same syntax :func:`get_info_from_filename` accepts.
    Folder without date keeps empty ``time_range`` (only ``dt`` duration matters).

    Algorithm:
      - ``fake_in_stem`` strips the ``vsz``/``vsz(...)`` wrapper and rewrites ``range``→``dt``.
      - ``control`` normalises a comma separated device part (``fake_in_stem[:ich].replace(",", "_")``)
        when the folder already carries ``@device`` info; otherwise it is the whole stem.
      - A date prefix is taken from the first of up to three ancestor names whose first six
        characters are digits; otherwise the current date is used (so a duration-only folder still
        yields a finite window).
      - A device suffix is taken from the remainder of that dated ancestor (or from an
        alpha-starting ancestor) and appended as ``@{suffix}`` only when ``control`` has no
        ``@device`` part, allowing type/model discovery from path layout:
        ``{date}@{device}/_raw/vsz(...)``, ``{date}/{device}/_raw/vsz(...)``,
        ``{device}/{date}/_raw/vsz(...)``.
      - Unparseable folder info (e.g. ``vsz(range=full)``) raises :class:`NameError` inside
        :func:`get_info_from_filename` and is ignored (empty range, zero duration, no probes).
    """
    if not re.search(r"[=@\(]", parent.name):  # no additional info in folder
        return [], np.timedelta64(0, 's'), {}
    print("Extracting from folder name", end=" ")

    # Make folder match regex (?P<yy>\d\d)(?P<mm>\d\d)(?P<dd>\d\d)[_T](?P<HH>\d\d)(?P<MM>\d\d)
    # for func. that works with such file names
    fake_in_stem = (
        parent.name.lstrip(".")
        .removeprefix("vsz(")
        .removeprefix("vsz")
        .replace("txt", "", 1)
        .replace("range", "dt", 1)
        .replace(")", "")
        .replace("__", "_")
    )
    ich_start_device = fake_in_stem.find("@")
    b_dir_have_device = ich_start_device != -1
    b_dir_have_date = env.dld.parse_dated_dir_name(fake_in_stem, require_day=True) is not None

    control = (
        fake_in_stem[:ich_start_device].replace(",", "_").removesuffix("_") + fake_in_stem[ich_start_device:]
        if b_dir_have_device
        else fake_in_stem
    )

    # Up to three ancestor names may carry a date prefix and/or a device suffix.
    ancestors = [parent.name, parent.parent.name]
    try:
        ancestors.append(parent.parent.parent.name)
    except (AttributeError, IndexError, ValueError):
        pass

    dated_name = next(
        (
            name
            for name in ancestors
            if env.dld.parse_dated_dir_name(name, require_day=True) is not None
            and "vsz" not in name.lower()
        ),
        None,
    )

    date_prefix = (
        ""
        if b_dir_have_date
        else dated_name[:6]
        if dated_name is not None
        else np.datetime64("now").item().strftime("%y%m%d")
    )

    device_suffix = ""
    if dated_name is not None:
        remainder = dated_name[6:].lstrip("_@")
        if remainder and remainder[0].isalpha():
            device_suffix = remainder.split()[0].split(",")[0]
    if not device_suffix:
        for name in ancestors:
            if name is dated_name or "vsz" in name.lower() or name == "_raw":
                continue
            token = name.split()[0].split(",")[0] if name else ""
            if token and token[0].isalpha():
                device_suffix = token
                break

    composed_parts = [date_prefix, control]
    if not b_dir_have_device and device_suffix:
        composed_parts.append(f"@{device_suffix}")
    composed_parts.append(".vsz")

    dt_0 = np.timedelta64(0, 's')
    try:
        time_range_0, probes_0 = get_info_from_filename("".join(composed_parts))
    except NameError:  # e.g. 'vsz(range=full)': unparsable dir info is only a default => ignore it
        print(" (no parseable dir info — folder defaults ignored)")
        return [], np.timedelta64(0, "s"), {}
    if not (b_dir_have_device or (b_dir_have_device := bool(probes_0))):
        try:
            del probes_0["devices"]
        except KeyError:
            pass
    if len(time_range_0) >= 2 and all(np.isfinite(time_range_0)):
        dt_0 = np.diff(time_range_0)[0]
        print(f" (duration: {dt_0.item()})")
        if not (b_dir_have_date or (b_dir_have_date := bool(time_range_0[0]))):
            time_range_0 = []
    else:
        print()

    return time_range_0, dt_0, probes_0
