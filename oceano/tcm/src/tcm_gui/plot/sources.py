"""Discovery of persisted plot sources (NC and TSV).

The source selector must not depend on the stage-tree journal: existing output
files are resolved from the config's output paths and the filesystem.  Scanning
only stats files and reuses :mod:`tcm._xr.storage` group inspection; no plot
arrays are read here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr

from tcm import paths, plan, to_omegaconf
from tcm._xr import storage

from ..cli_cfg import NO_DEFAULT


@dataclass(frozen=True, slots=True)
class OutputSource:
    """One selectable persisted result file/group.

    ``paths`` holds all files for a split-period TSV group.  ``tbl`` is the NC
    group for ``kind="nc"``; ``bin_s`` is the output bin (0 = noAvg).
    """

    kind: Literal["nc", "tsv"]
    paths: tuple[Path, ...]
    tbl: str
    bin_s: int | None

    @property
    def name(self) -> str:
        """Visible file name; split TSV groups use their newest file name."""
        if not self.paths:
            return ""
        return self.paths[-1].name

    @property
    def mtime_ns(self) -> int:
        """Newest modification time across the group (0 when unavailable)."""
        return max((_mtime(path) for path in self.paths), default=0)

    @property
    def cache_key(self) -> tuple:
        """Stable identity for page/cache lookup."""
        return (self.kind, tuple((str(path), _mtime(path)) for path in self.paths), self.tbl, self.bin_s)


def _mtime(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


@dataclass(frozen=True, slots=True)
class TimeBounds:
    """First/last sample time of a source and its sampling step (seconds)."""

    start: np.datetime64 | None
    end: np.datetime64 | None
    step_s: float

    def covers(self, start, end, *, tol_s: float = 0.0) -> bool:
        """True when the source spans ``[start, end]`` within *tol_s* seconds.

        *tol_s* absorbs the source's own discretisation: a bound short by one
        sampling period (or output bin) still counts as covering.
        """
        if self.start is None or self.end is None or start is None or end is None:
            return False
        tol = np.timedelta64(int(round(float(tol_s) * 1e9)), "ns")
        return self.start <= np.datetime64(start, "ns") + tol and self.end >= np.datetime64(end, "ns") - tol


def _time_column(frame: pd.DataFrame) -> str:
    """The time column of a processed TSV frame (``Time`` or the first one)."""
    return "Time" if "Time" in frame.columns else str(frame.columns[0])


def _tsv_head_time(path: Path, n: int = 2) -> tuple[np.datetime64 | None, float]:
    """First sample time and step (s) from the file head (header + *n* rows)."""
    head = pd.read_csv(path, sep="\t", nrows=n, low_memory=False)
    if head.empty:
        return None, 0.0
    time = pd.to_datetime(head[_time_column(head)], errors="coerce").dropna()
    if time.empty:
        return None, 0.0
    step = (time.iloc[1] - time.iloc[0]).total_seconds() if len(time) > 1 else 0.0
    return time.iloc[0].to_datetime64(), max(0.0, step)


_TAIL_BYTES = 1 << 16


def _tsv_tail_time(path: Path) -> np.datetime64 | None:
    """Timestamp of the last data row, from a bounded binary tail read."""
    with path.open("rb") as f:
        f.seek(0, 2)
        end = f.tell()
        f.seek(max(0, end - _TAIL_BYTES))
        lines = [line for line in f.read().splitlines() if line.strip()]
    if not lines:
        return None
    if end > _TAIL_BYTES:
        lines = lines[1:]  # the first line of the tail block may be cut
    for line in reversed(lines):
        field = line.split(b"\t", 1)[0].strip()
        try:
            stamp = pd.to_datetime(field.decode("ascii", "replace"))
        except (ValueError, TypeError):
            continue  # a header line
        return None if pd.isna(stamp) else stamp.to_datetime64()
    return None


def _tsv_time_bounds(paths: tuple[Path, ...]) -> TimeBounds | None:
    """Bounds of a split TSV group: head of the first file, tail of the last."""
    start, step = _tsv_head_time(paths[0])
    end = _tsv_tail_time(paths[-1])
    if start is None and end is None:
        return None
    return TimeBounds(start, end, step)


def _nc_time_bounds(path: Path, tbl: str) -> TimeBounds | None:
    """Time extent of one NC group; only the coordinate's ends are read."""
    with xr.open_dataset(path, group=tbl, engine=storage.nc_engine) as ds:
        # A real TCM group has ``time`` as a dimension coordinate; a bare dataset
        # may hold it as a plain variable on a phony dimension - both are the axis.
        if "time" not in ds.variables or not ds["time"].size:
            return None
        time, n = ds["time"], int(ds["time"].size)
        axis = time.dims[0]
        start, end = (pd.Timestamp(time.isel({axis: i}).item()).to_datetime64() for i in (0, n - 1))
    step = float((end - start) / (n - 1) / np.timedelta64(1, "s")) if n > 1 else 0.0
    return TimeBounds(start, end, step)


_BOUNDS_CACHE: dict[tuple, TimeBounds | None] = {}
_BOUNDS_MAX = 64


def source_time_bounds(source: OutputSource) -> TimeBounds | None:
    """Cached time coverage of *source* (``None`` when it cannot be read).

    TSV groups read the first file's head and the last file's tail; NC groups
    read only the time coordinate's ends.  The cache is keyed by file version,
    so a rewritten output is inspected once.
    """
    if not source.paths:
        return None
    key = (source.kind, tuple((str(path), _mtime(path)) for path in source.paths), source.tbl)
    if key in _BOUNDS_CACHE:
        return _BOUNDS_CACHE[key]
    try:
        bounds = (
            _tsv_time_bounds(source.paths)
            if source.kind == "tsv"
            else _nc_time_bounds(source.paths[0], source.tbl)
        )
    except (OSError, ValueError, TypeError, KeyError):
        bounds = None
    if len(_BOUNDS_CACHE) >= _BOUNDS_MAX:
        _BOUNDS_CACHE.pop(next(iter(_BOUNDS_CACHE)))
    _BOUNDS_CACHE[key] = bounds
    return bounds


def _out_path(cfg: dict, entity: str) -> Path | None:
    """Configured/default output path resolved like the stage tree.

    An explicit ``None`` still disables the file.  A relative configured path is
    resolved through :class:`tcm.paths.PathLayout` (against ``proc_dir``), not
    against the process working directory, so the dropdown and stage tree name
    the same file.
    """
    cur = to_omegaconf.select_path(cfg, paths.PathLayout.ENTITY_CFG_PATH[entity], NO_DEFAULT)
    if cur is not NO_DEFAULT and not cur:
        return None
    try:
        if (resolved := paths.PathLayout.from_cfg(cfg).resolve(entity)) is not None:
            return Path(resolved)
    except (OSError, TypeError, ValueError):
        pass
    value = paths.resolve_out_default(cfg, entity)
    return Path(value) if value else None


def _text_dir(cfg: dict) -> Path | None:
    """Resolve the text-output directory from the config layout."""
    if not to_omegaconf.select_path(cfg, "write.tsv.text_path"):
        return None
    try:
        return paths.PathLayout.from_cfg(cfg).resolve("text")
    except (OSError, TypeError, ValueError):
        return None


def _has_nc_group(path: Path | None, tbl: str) -> bool:
    if path is None or not path.is_file():
        return False
    try:
        return storage.has_time_group(path, tbl)
    except (OSError, KeyError, ValueError):
        return False


def _nc_sources(cfg: dict, pcid: str) -> list[OutputSource]:
    """Existing per-probe noAvg and highest-resolution binned NC outputs."""
    if not plan.resolve(cfg).has_nc:
        return []
    sources: list[OutputSource] = []
    noavg = _out_path(cfg, "not_joined_db")
    if _has_nc_group(noavg, pcid):
        sources.append(OutputSource(kind="nc", paths=(noavg,), tbl=pcid, bin_s=0))

    avg = _out_path(cfg, "avg_db")
    if avg is not None and avg.is_file():
        for dt_bin in sorted(plan.dt_bins(to_omegaconf.select_path(cfg, "processing.binning") or {})):
            bin_s = int(dt_bin.total_seconds())
            if bin_s <= 0:
                continue
            tbl = f"{pcid}bin{bin_s}s"
            if _has_nc_group(avg, tbl):
                sources.append(OutputSource(kind="nc", paths=(avg,), tbl=tbl, bin_s=bin_s))
                break
    return sources


def _probe_bin(group: str, pcid: str) -> int | None:
    """Bin seconds for a group belonging to *pcid* (noAvg is 0), else ``None``."""
    if group == pcid:
        return 0
    suffix = group.removeprefix(pcid)
    if suffix.startswith("bin") and suffix.endswith("s") and suffix[3:-1].isdigit():
        return int(suffix[3:-1])
    return None


def source_from_path(path: Path, pcid: str) -> OutputSource | None:
    """Build one selectable processed source from an arbitrary file.

    TSV is accepted as-is.  For NC/HDF5 only groups of the current probe
    *pcid* are considered: the noAvg group when present, otherwise the
    highest-resolution binned group.  Other probes in a shared file are never
    selected.
    """
    path = Path(path)
    if not path.is_file():
        return None
    if path.suffix.lower() == ".tsv":
        return OutputSource(kind="tsv", paths=(path,), tbl=pcid, bin_s=None)
    if not pcid or path.suffix.lower() not in {".nc", ".h5", ".hdf5"}:
        return None
    groups = (
        (group, bin_s)
        for group in storage.nc_time_groups(path)
        if (bin_s := _probe_bin(group, pcid)) is not None
    )
    found = min(groups, key=lambda item: (item[1], item[0]), default=None)
    if found is None:
        return None
    tbl, bin_s = found
    return OutputSource(kind="nc", paths=(path,), tbl=tbl, bin_s=bin_s)


def _tsv_sources(cfg: dict, pcid: str) -> list[OutputSource]:
    """Existing TSV files grouped by bin; split-period files are one source."""
    binning = to_omegaconf.select_path(cfg, "processing.binning") or {}
    text_dir = _text_dir(cfg)
    if text_dir is None or not text_dir.is_dir():
        return []
    min_save = plan.dt_min_save(binning)
    sources: list[OutputSource] = []
    for dt_bin in sorted(plan.dt_bins(binning)):
        if dt_bin < min_save:
            continue
        bin_s = int(dt_bin.total_seconds())
        suffix = f"bin{bin_s}s" if bin_s else ""
        found = {
            path
            for pattern in (f"*{suffix}@{pcid}.tsv", f"*{suffix}@{pcid}_*.tsv")
            for path in text_dir.glob(pattern)
            if path.is_file()
        }
        if found:
            paths_found = tuple(sorted(found, key=lambda p: (p.name, _mtime(p))))
            sources.append(OutputSource(kind="tsv", paths=paths_found, tbl=pcid, bin_s=bin_s))
    return sources


def _source_rank(source: OutputSource) -> tuple:
    """Best resolution first; NC wins a resolution tie, then newest.

    ``noAvg`` (bin 0 / unknown TSV bin) is the finest result, followed by
    increasing bins.  A TSV may therefore beat a coarser NC, while an equally
    resolved NC is always preferred.
    """
    bin_s = source.bin_s or 0
    return (bin_s != 0, bin_s, source.kind != "nc", -source.mtime_ns, source.name)


def discover_output_sources(
    cfg: dict,
    pcid: str,
    *,
    extra_paths: tuple[Path | None, ...] = (),
    extra_tbl: str = "",
) -> tuple[OutputSource, ...]:
    """All existing persisted outputs, best result first.

    NC noAvg/binned are listed once per file (the binned NC file uses its
    highest-resolution existing group).  TSV split-period files are grouped by
    their bin.  All candidates are ranked by resolution, with NC winning a tie.
    Explicitly disabled paths and missing groups are ignored; ``extra_paths``
    accepts processed NC/TSV paths from the stage tree or a completed Run even
    when the sheet config has no output paths yet.
    """
    has_nc = plan.resolve(cfg).has_nc
    tbl = extra_tbl or pcid
    parsed = tuple(
        source
        for candidate in extra_paths
        if candidate is not None and (source := source_from_path(Path(candidate), tbl)) is not None
    )
    sources = [
        *_nc_sources(cfg, pcid),
        *_tsv_sources(cfg, pcid),
        *(source for source in parsed if source.kind == "nc" and has_nc),
        *(source for source in parsed if source.kind == "tsv"),
    ]
    sources.sort(key=_source_rank)
    seen: set[Path] = set()
    unique: list[OutputSource] = []
    for source in sources:
        if seen.intersection(source.paths):
            continue  # a split TSV group already covers this explicit file
        seen.update(source.paths)
        unique.append(source)
    return tuple(unique)


__all__ = ["OutputSource", "TimeBounds", "discover_output_sources", "source_from_path", "source_time_bounds"]
