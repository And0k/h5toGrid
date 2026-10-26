"""Shared data-layout primitives.

This package owns directory-role constants and generic path/name helpers used by
meta_finder, tcm, veusz_helpers and ctd2odv. It is intentionally stdlib-only and
must not import any project package.
"""

from . import ancestors, constants, dates, device_ids

__all__ = ["ancestors", "constants", "dates", "device_ids"]
