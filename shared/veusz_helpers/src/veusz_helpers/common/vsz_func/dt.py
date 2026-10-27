"""Date/time formatting and datetime64 <-> Veusz time conversions.

Note: Annotations not used as not supported in Veusz 3.2 (see package docstring): delete if need to support it
"""

import numpy as np
import operator
from datetime import datetime
from numpy.typing import NDArray
from .misc import I, lang


dt64s2vsz = lambda dt64: (
    np.float64(dt64) - 1230768000
)  # 1230768000=int32(datetime64('2009-01-01T00:00:00'))")


vsz2dt64s = lambda t_vsz: np.array(np.int32(t_vsz) + 1230768000, "M8[s]")  # to offset from 1970-01-01


def str_date_unit_fmt(dt, next_fmt, lang=lang):
    """
    Display label of recommended time Units (You need manually set axis properties in accordance to it)
    :param dt: switching interval: 70min, ~2D, 10D, 50D, 2.5*Y  (this definition may not be in sync with code)
    """
    return (
        [
            ("мм:сс", ":%Y-%m-%d %H:00"),
            ("Время", ":%Y-%m-%d"),
            ("День, время", ":%Y-%m"),
            ("День", ":%Y-%m"),
            ("Месяц/день", ":%Y"),
            ("Месяц", ":%Y"),
        ]
        if lang == "ru"
        else [
            ("MM:SS", ":%Y-%m-%d %H:00"),
            ("Time", ":%Y-%m-%d"),
            ("Day, time", ":%Y-%m"),
            ("Day", ":%Y-%m"),
            ("Month/day", ":%Y"),
            ("Month", ":%Y"),
        ]
    )[
        np.fmax(
            np.searchsorted(np.int32([70, 50 * 60, 240 * 60, 1200 * 60, 2.5 * 525600]), dt // 60) + next_fmt,
            0,
        )
    ]


def str_date_unit(t_se_vsz, lang=lang, **kwargs):
    """
    kwargs:
    - next_fmt:
    - lang: if 'ru' then русские else English unit names. Default: 'en'
    """
    t_se = vsz2dt64s(np.array(t_se_vsz) + [1, -1]).tolist()
    # - adds 1s shifts is useful for unit intervals starting from round unit make it the same for start and end:
    # this then will be detected and kept only one

    dt = -operator.sub(*t_se_vsz)
    unit, fmt = str_date_unit_fmt(dt, kwargs.get("next_fmt", 0), lang)
    st, en = [f"{{{fmt}}}".format(t) for t in t_se]
    unit_minutes = unit.startswith(("MM", "мм"))
    if st == en or unit_minutes:
        s = st
    else:
        idiff = [i for i, (left, right) in enumerate(zip(st, en)) if left != right][0]
        s_diff = st[idiff:]
        if "-" not in s_diff and " " not in s_diff:  # can remove part from en before isplit
            isplit = st[:idiff].rfind(" ")
            if isplit != -1:
                s = "\u2009–\u2009".join((st, en[isplit + 1 :]))
            else:
                isplit = st[:idiff].rfind("-")
                if isplit != -1 and int(en[isplit + 1 :]) - int(st[isplit + 1 :]) == 1:
                    s = ",\u2009".join((st, en[isplit + 1 :]))
                else:
                    s = "\u2009–\u2009".join((st, en))
        else:
            s = "\u2009–\u2009".join((st, en))
    preposition = (" {past} " if unit_minutes else " {of_}").format_map(I)
    return "".join([unit, preposition, s])


def str_date_unit_nl(*args, allow3rows=False, no_blank_at_end=False, **kwargs):
    """
    Make label shorter for short graphs splitting row (with aligning digits by inserting ``blank``)
    """
    s = str_date_unit(*args, **kwargs)
    blank = "\\color{transparent}{\u2009–}"
    if "–" in s and allow3rows:
        return s.replace("of", f"of{blank}\\\\").replace("–\u2009", "–\\\\") + (
            "" if no_blank_at_end else blank
        )
    else:
        return s.replace("2", "\\\\2", 1)


def str_date_unit_with_suffix(t_range, str_zone, **kwargs):
    """
    Used in Veusz Custom Definition as:
    str_date_u = (
    lambda ax, t_span_var, **kwargs:
    str_date_unit_with_suffix([f(lambda l: l if l!='Auto' else t, SETTING(f'{ax}/{lim:s}')) for lim, t in zip(('min', 'max'), DATA(f'{t_span_var}'))], str_zone='UTC+02:00', lang=LANG({'default': 'en', 'ru': 'ru'}), **kwargs)
    """
    b_nl = kwargs.pop("b_nl", False)
    higher = kwargs.pop("higher", False)
    str_date_unit_result = (str_date_unit_nl if b_nl else str_date_unit)(
        t_range, no_blank_at_end=str_zone, **kwargs
    )
    if str_zone and ":" not in str_date_unit_result:
        str_zone = ""
    return (
        f"{str_date_unit_result}{(chr(92) * 2 if higher else chr(8201))}"
        f"{('^' if str_date_unit_nl and str_zone else '')}{str_zone}{chr(92) * 2 * (higher - 1)}"
    )


def decompose_duration(dt_s: float) -> tuple[int, int, int, int, int, int, int]:
    """
    Decompose scalar seconds into chronological tuple:
    (years, months, days, hours, minutes, seconds, microseconds).

    Employs cascading `divmod` for O(1) zero-allocation projection.
    Resolves month/year ambiguity via Gregorian mean constants.
    """

    # Gregorian mean invariants
    _Y = 365.2425  # Mean year in days
    _M = _Y / 12  # Mean month in days

    # Integer µs → exact sub-second part, no float residue downstream
    s, us = divmod(round(dt_s * 1_000_000), 1_000_000)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    d, h = divmod(h, 24)

    # Calendar units from mean constants
    y, d = divmod(d, _Y)
    mo, d = divmod(d, _M)

    return int(y), int(mo), int(d), h, m, s, us


def str_dt(dt_s: float | NDArray, lang: str = lang) -> str:
    """
    Time interval → readable string, e.g. `1years 2days 3h`.

    Whole units ≻ sub-second remainder: if nothing ≥ 1 s exists, µs → s shown as `.3g` (3 significant digits).

    :param dt_s: time, s
    :param lang: "ru" → Russian labels, otherwise English
    """

    # Unit labels, seconds last
    units = (
        ("лет", "месяцев", "дней", "ч", "мин", "с")
        if lang == "ru"
        else ("years", "months", "days", "h", "min", "s")
    )

    *whole, us = decompose_duration(dt_s.item() if hasattr(dt_s, "item") else dt_s)

    # Sub-second fallback is always non-empty, even for 0 → "0s"; µs is an exact int, so `.3g` leaves no float
    # residue
    return (
        " ".join(f"{v}{u}" for v, u in zip(whole, units) if v)
        if any(whole)
        else f"{us * 1e-06:.3g}{units[-1]}"
    )


def day_sfx(d):
    return {1: "st", 2: "nd", 3: "rd"}.get(d % 20, "th") if lang != "ru" else ""


def str_time_range(
    st: datetime,
    en: datetime,
    date_format: str = "%d.%m.%Y",
    time_format: str = "%H:%M",
    str_zone: str = "",
    sep: str = "\u2009",
    sep_interval: str = "\u2009–\u2009",
):
    """
    Time range string without repeating not changed time units in date format
    :param st:
    :param en:
    :param date_format:  After %d there may be {sfx} that will be replaced to appropriate day suffix
    :param str_zone: time text suffix
    :param sep: output white space separator between date and time: default - unicode "\u2009" (short space)
    :param sep_interval: separator between 1st and last datetime
    :return:
    """
    if not isinstance(st, datetime):
        return ""
    str_st_date = f"{st:{date_format}}"
    str_en_date = f"{en:{date_format}}"
    if "{sfx}" in date_format:
        str_st_date = str_st_date.replace("{sfx}", day_sfx(st.day))
        str_en_date = str_en_date.replace("{sfx}", day_sfx(en.day))
        if "%e" in date_format:
            str_st_date = str_st_date.replace(". ", ".").replace("- ", "-").strip()
            str_en_date = str_en_date.replace(". ", ".").replace("- ", "-").strip()
    b_ddate = str_st_date != str_en_date
    if b_ddate:  # - Keep only different parts
        i_split = 0  # previous date part separator index
        b_inc = "%d" == date_format[:2]  # date parts (units) in increased order
        for i, (left, right) in enumerate(
            zip(reversed(str_st_date), reversed(str_en_date)) if b_inc else zip(str_st_date, str_en_date)
        ):
            if left in ".- \\":
                i_split = i
            elif left != right:
                if i_split:
                    if b_inc:
                        str_st_date = f"{str_st_date[slice(0, -i_split - 1)]}"
                    else:
                        str_en_date = f"{str_en_date[slice(i_split + 1, None)]}"
                break
        str_en_date = [str_en_date]
    else:
        str_en_date = []
    st, en = [[f"{t:{time_format}}"] for t in (st, en)] if time_format else [[], []]
    return (
        sep_interval.join([sep.join(d_t) for d_t in ([str_st_date] + st, str_en_date + en) if d_t]) + str_zone
    )


def str_deg_min(degfloat, strpattern="{:d}°\u2009{:0.4f}'", *args):
    """equiv. old variant: strpattern % (trunc(degfloat), abs(degfloat - trunc(degfloat))*60)"""
    part_rem, part_trunc = np.modf(degfloat)
    return strpattern.format(int(part_trunc), np.abs(part_rem) * 60, *args)


def str_deg_min_join(degfloat, strpattern="{:d}°\u2009{:0.4f}'", add_strs="NE", joiner=", "):
    return joiner.join((str_deg_min(d, strpattern, a) for d, a in zip(degfloat, add_strs)))


T68conv = lambda t90: t90 * 1.00024


T90conv = lambda t68: t68 / 1.00024
