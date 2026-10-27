"""Veusz-side access to shared/data_layout.

Veusz runs these modules flat, while tests/package mode import them as
``veusz_helpers.common.*``.  This module makes the shared layout package
importable in both modes without forcing h5py.
"""

from __future__ import annotations

import sys
from pathlib import Path

candidate = Path(__file__).resolve().parents[4] / "data_layout" / "src"
if candidate.is_dir() and str(candidate) not in sys.path:
    sys.path.insert(0, str(candidate))

from data_layout import ancestors as dla
from data_layout import constants as dlc
from data_layout import dates as dld
from data_layout import device_ids as dli

__all__ = ["dla", "dlc", "dld", "dli"]
