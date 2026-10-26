"""Dated-directory parsing and cruise resolution."""

from __future__ import annotations

import re
from pathlib import Path
from typing import NamedTuple


class DatedDirName(NamedTuple):
    """Parsed date prefix of a directory name.

    ``yy`` is always two digits. For ISO names it is the last two digits of the
    four-digit year, preserving meta_finder's existing convention. ``dd`` is
    empty for ``YYMM`` / ISO-month-only names.
    """

    yy: str
    mm: str
    dd: str
    rest: str

    @property
    def yymmdd(self) -> str:
        """``YYMMDD`` when a day exists, otherwise ``YYMM``."""
        return f"{self.yy}{self.mm}{self.dd}" if self.dd else f"{self.yy}{self.mm}"

    @property
    def has_day(self) -> bool:
        return bool(self.dd)


# ISO alternative must come first: otherwise "2023-06" would be parsed as
# YY=20, MM=23, rest="-06".
dated_dir_re = re.compile(
    r"^(?:"
    r"(?P<iso_year>\d{4})-(?P<iso_month>\d{2})(?:-(?P<iso_day>\d{2}))?"
    r"|(?P<YY>\d{2})(?P<MM>\d{2})(?P<DD>\d{2})?"
    r")(?P<rest>.*)$"
)


def parse_dated_dir_name(name: str, *, require_day: bool = False) -> DatedDirName | None:
    """Parse a dated directory name.

    Returns ``None`` for non-dated names. ``require_day=True`` rejects names
    without a complete day component (``YYMM`` or ISO month-only).
    """
    match = dated_dir_re.match(name)
    if match is None:
        return None
    groups = match.groupdict()
    if groups["iso_year"] is not None:
        yy = groups["iso_year"][-2:]
        mm = groups["iso_month"]
        dd = groups["iso_day"] or ""
    else:
        yy = groups["YY"]
        mm = groups["MM"]
        dd = groups["DD"] or ""
    if require_day and not dd:
        return None
    return DatedDirName(yy=yy, mm=mm, dd=dd, rest=groups["rest"] or "")


def is_dated_dir_name(name: str, *, require_day: bool = False) -> bool:
    return parse_dated_dir_name(name, require_day=require_day) is not None


def find_dated_ancestor(
    path: Path | str,
    *,
    include_self: bool = False,
    max_levels: int | None = None,
    require_day: bool = False,
) -> Path | None:
    """Return the nearest dated ancestor of *path* (or *path* itself if allowed)."""
    current = Path(path)
    if not include_self:
        current = current.parent
    levels = 0
    while True:
        if current == current.parent:
            break
        if is_dated_dir_name(current.name, require_day=require_day):
            return current
        if max_levels is not None and levels >= max_levels:
            break
        current = current.parent
        levels += 1
    return None


def resolve_cruise_dir(device_dir: Path | str, *, max_levels: int = 4) -> Path:
    """Return nearest dated ancestor excluding *device_dir*, or *device_dir* itself."""
    ancestor = find_dated_ancestor(
        device_dir, include_self=False, max_levels=max_levels, require_day=False
    )
    return ancestor if ancestor is not None else Path(device_dir)
