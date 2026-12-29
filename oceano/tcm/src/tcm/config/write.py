"""Write stage: NC/TSV targets, Veusz stubs and the combine output.

Mirrors the runtime ``Write`` stage operations ``NC → TSV → Combine``:
``nc`` owns the processed database family and its overwrite policy, ``tsv`` the
text export, ``veusz`` the optional stub generation.  ``combine`` has no
settings of its own: it is derived from ``nc.db_path`` plus positive bins.

Reference: ``docs/reference/config_reference.md`` (``write`` section);
re-run behaviour: ``docs/reference/config_tuning.md#re-run-behavior``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

from tcm.config.types import OverwriteDb, Period, Render, RenderKind


@dataclass
class NcWriteConfig:
    """NetCDF targets (``write.nc``); all paths default-resolved by ``PathLayout`` when unset."""

    #: Per-probe full-resolution output (``.proc_noAvg.nc``).
    not_joined_db_path: Path | None = None
    #: Per-probe binned output (``.proc_Avg.nc``).
    avg_db_path: Path | None = None
    #: Combined multi-probe output (``.proc.nc``).
    db_path: Path | None = None
    #: Existing-output policy: append (safe), splice, trim or export-only.
    overwrite_db: Annotated[str, OverwriteDb] = OverwriteDb.APPEND


@dataclass
class TsvWriteConfig:
    """Text export (``write.tsv``)."""

    text_path: Path | None = Path("text_output")
    text_date_format: str = "%Y-%m-%d %H:%M:%S.%f"
    #: Column allow-list for TSV output; empty = all available.
    text_columns: list[str] = field(default_factory=list)
    #: Split output into time blocks by this period (pandas alias); None = one file.
    split_period: Period | None = None
    b_overwrite_text: bool = True


@dataclass
class VszTargets:
    """Veusz entry-point opt-ins — one bool per target; all ``False`` = disabled."""

    raw: bool = False
    proc: bool = False
    diagnostics: bool = False


@dataclass
class ConfigWrite:
    """Write stage settings."""

    nc: NcWriteConfig = field(default_factory=NcWriteConfig)
    tsv: TsvWriteConfig = field(default_factory=TsvWriteConfig)
    veusz: Annotated[VszTargets, Render(RenderKind.BOOL_GROUP)] = field(default_factory=VszTargets)
