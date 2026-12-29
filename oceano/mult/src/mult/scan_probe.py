"""Scan probe: cheap anchor discovery before full config composition.

Tk source: ``tcm_gui/worker.py:_scan`` (shallow probe → ``scan_list`` vs full
tab-fill), ``tcm/anchors.py:collect_anchors`` (filtered ``meta_finder``, never
unfiltered rglob), ``data_layout/archive_paths.py:split_archive_path``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from utils import log_init

lf = log_init.LoggingStyleAdapter(__name__)

#: The raw-data directory name the pipeline itself keys on (``tcm.paths``).
DIR_RAW: Final = "_raw"


@dataclass(frozen=True, slots=True)
class ScanList:
    """Multi-anchor trigger: the pane shows an anchor picker, no configs yet."""

    path: str
    anchors: tuple[str, ...]


def split_input(value: str) -> tuple[str, str | None]:
    """Archive composite → ``(archive, rel)``; anything else → ``(value, None)``."""
    from data_layout.archive_paths import split_archive_path

    if split := split_archive_path(Path(value)):
        return str(split[0]), split[1].as_posix()
    return value, None


def discover_anchors(path: str) -> list[Path]:
    """``_raw`` anchors for *path* — raises, never fabricates (EAFP)."""
    from tcm import anchors, paths

    absolute = Path(path).absolute()
    return anchors.collect_anchors(absolute, paths.find_dir_raw_absolute(absolute))


def is_parent_dir(path: str, anchors: Sequence[Path]) -> bool:
    """Is *path* a **parent** of its anchors rather than the data dir itself?

    Tk's rule (``tcm_gui/worker.py:174-198``) is data-driven, not a count: a directory whose
    own name is not ``_raw`` and which resolves to anchors is a parent — **even when there is
    exactly one**.  A cruise folder holds ``_raw`` and no probes of its own, so composing
    against it finds nothing; the anchor is what the pipeline can read.

    A **file** is never a parent: a single data file scans perfectly well, and offering a
    picker there would hide a working scan behind an extra click.
    """
    if not anchors or not (as_path := Path(path)).is_dir():
        return False
    if as_path.name.lower() == DIR_RAW:
        return False
    return any(a.resolve() != as_path.resolve() for a in anchors)


def lightweight_row(stem: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Stub row with empty ``time_ranges`` — mirrors Tk ``LIGHTWEIGHT_KEYS``."""
    row = dict(cfg)
    raw_cfg = row.get("raw")
    if isinstance(raw_cfg, dict):
        row["raw"] = {**raw_cfg, "time_ranges": []}
    return {"stem": stem, "cfg": row}

