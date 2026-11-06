"""Mapping between ``info_devices.yaml`` 11-array and GUI paired ``metadata`` rows."""

from __future__ import annotations

from typing import Any

from meta_finder.io_info_files import (
    _remove_trailing_empty_fields,
    display_to_storage,
    is_placeholder,
    placeholder_to_display,
)

# Display pairing: label → tuple of 11-array indices (single index → comment).
PAIRS: list[tuple[str, tuple[int, ...]]] = [
    ("point, symbol", (0, 3)),
    ("sea depth, h_above", (1, 2)),
    ("lat, lon", (4, 5)),
    ("time_range", (6, 7)),
    ("burst_dt/t", (8, 9)),
    ("comment", (10,)),
]

# 11-array indices holding numeric fields (sea_depth, h_above, lat, lon,
# burst_dt, bursts_t) — per meta_finder/io_info_files.info_devices_field_names_extended.
NUMERIC_IDXS = frozenset({1, 2, 4, 5, 8, 9})
_ARRAY_LEN = max(i for _, idxs in PAIRS for i in idxs) + 1  # 11 = through comment

# Example values for gray placeholder hints (realistic, from user's info_devices.yaml).
# Dates use the GUI display spelling; stored YAML keeps ISO-T seconds.
EXAMPLES: dict[str, list[str]] = {
    "point, symbol": ["P3", "↟"],
    "sea depth, h_above": ["7.5", "0"],
    "lat, lon": ["54.62", "19.84"],
    "time_range": ["YYYY-MM-DD HH:MM:SS", "YYYY-MM-DD HH:MM:SS"],
    "burst_dt/t": ["60", "600"],
    "comment": ["deployment note"],
}


def to_display_val(v: Any) -> str:
    """Map a storage scalar to the GUI cell text (placeholders → ``?``)."""
    return placeholder_to_display(v)


def to_display(list11: list[Any] | tuple[Any, ...]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for label, idxs in PAIRS:
        out[label] = [to_display_val(list11[i] if i < len(list11) else None) for i in idxs]
    return out


def display_to_val(s: Any, idx: int | None = None) -> Any:
    """Map a GUI cell back to storage, numericising only *idx* numeric fields.

    ``None`` is the only placeholder representation written to YAML (→ ``~``).
    Free-form fields keep their text, so a quoted ``"123"`` or ``"1"`` is not
    silently turned into a number.  Numeric fields accept ``nan``/``inf`` too.
    """
    t = display_to_storage(s)
    if t is None or idx not in NUMERIC_IDXS:
        return t
    if isinstance(t, (int, float)):
        return t
    try:
        fv = float(t)
    except (TypeError, ValueError):
        return t
    return int(fv) if isinstance(t, str) and "." not in t and "e" not in t.lower() and fv.is_integer() else fv


def to_storage(paired: dict[str, list[str]], base: list[Any] | None = None) -> list[Any]:
    """Read paired GUI rows back into an ``info_devices`` array.

    ``base`` supplies the loaded types and any extra tail; unchanged cells keep
    the exact Python scalar from *base* (int point stays int, quoted text stays
    text).  Edited cells are converted by :func:`display_to_val`, then the
    optional tail is trimmed exactly like :mod:`meta_finder.io_info_files`
    before YAML serialisation.
    """
    arr: list[Any] = list(base) if base is not None else []
    if len(arr) < _ARRAY_LEN:
        arr.extend([None] * (_ARRAY_LEN - len(arr)))
    for label, idxs in PAIRS:
        vals = paired.get(label, [])
        for j, idx in enumerate(idxs):
            if j >= len(vals):
                continue
            disp = vals[j]
            orig = arr[idx] if idx < len(arr) else None
            arr[idx] = (
                orig
                if orig is not None and not is_placeholder(orig) and disp == placeholder_to_display(orig)
                else display_to_val(disp, idx)
            )
    return list(_remove_trailing_empty_fields(arr))


def station_id(stem: str, stems_sorted: list[str]) -> str:
    try:
        return str(stems_sorted.index(stem))
    except ValueError:
        return "0"
