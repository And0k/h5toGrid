"""Repair of corrected TCM CSV files: one edge/consensus policy and its durable write-back.

A corrected ``@`` file can still be non-monotonic (a misread edge row, a back-shifted
section).  Every consumer decides through this module: the cleaner at ``@`` creation
passes `edge_ranges` as its ``drop_at`` hook, `repair_source` passes `edge_keep` as its
``validate`` hook, so a file is judged the same way wherever it is repaired.

Import direction: this module never imports :mod:`tcm.csv_load` or :mod:`tcm.scan_probe`
(they import it); ``config_yaml`` is imported lazily inside the functions that need it.
"""

from __future__ import annotations

import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from csv_io import clean as csv_clean
from csv_io import time_corr
from meta_finder import data_proc_funcs as dpf
from meta_finder.instruments import tcm as tcm_instrument
from utils import log_init

lf = log_init.LoggingStyleAdapter(__name__)

_TIME_FMT = "%Y-%m-%dT%H:%M:%S"
_NAT = np.iinfo(np.int64).min  # pandas NaT sentinel


def frame_time_ns(frame: pd.DataFrame) -> np.ndarray | None:
    """Timestamp ns of a raw TCM frame ⇒ tolerant of corrupt text in the date cells.

    The shared instrument parser requires integer-convertible components; a cleaned
    file may still hold junk bytes in some rows.  Coercing those cells to NaN keeps
    the good rows available to the edge analysis instead of disabling it.
    """
    if (t := tcm_instrument.frame_time_ns(frame)) is not None:
        return t
    cols = ("yyyy", "mm", "dd", "HH", "MM", "SS")
    if not all(c in frame.columns for c in cols):
        return None
    parts = dict(
        zip(
            ("year", "month", "day", "hour", "minute", "second"),
            (pd.to_numeric(frame[c], errors="coerce") for c in cols),
        )
    )
    ok = (
        parts["year"].between(1677, 2262)
        & parts["month"].between(1, 12)
        & parts["day"].between(1, 31)
        & parts["hour"].between(0, 23)
        & parts["minute"].between(0, 59)
        & parts["second"].between(0, 59)
    )
    parts = {k: v.where(ok) for k, v in parts.items()}  # garbage rows become NaT, never overflow ns
    return pd.DatetimeIndex(pd.to_datetime(parts, errors="coerce")).as_unit("ns").asi8


def edge_ranges(frame: pd.DataFrame) -> list[tuple[int, int]]:
    """Short out-of-consensus runs at the file edges ⇒ the ONE drop policy (``drop_at`` hook).

    Longer runs are regime changes for ``split_sections``, never silently dropped.
    """
    t = frame_time_ns(frame)
    return time_corr.edge_drops(t) if t is not None else []


def edge_keep(frame: pd.DataFrame) -> tuple[np.ndarray, list[str] | None]:
    """``validate`` hook: `edge_ranges` as a keep mask + the consensus span of the rows.

    A frame without date components keeps every row (the byte/field rescan still drops
    lines).  Longer edge runs are kept and logged: they are regime changes, not junk.
    """
    t = frame_time_ns(frame)
    if t is None:
        return np.ones(len(frame), dtype=bool), None
    keep = np.ones(t.size, dtype=bool)
    for lo, hi in (drops := time_corr.edge_drops(t)):
        keep[max(0, lo) : min(t.size, hi)] = False
    if not drops and (long_runs := time_corr.edge_drops(t, min_rows=t.size + 1)):
        lf.error(
            "long edge run(s) {} kept outside the consensus span; "
            "split the file into parts or set time_ranges",
            long_runs,
        )
    span = None
    if (good := t[t != _NAT]).size:
        lo, hi = time_corr.robust_span(good)  # consensus span, not the raw edge
        span = [pd.Timestamp(int(lo)).strftime(_TIME_FMT), pd.Timestamp(int(hi)).strftime(_TIME_FMT)]
    return keep, span


def has_undo_diff(corrected: pathlib.Path) -> pathlib.Path | None:
    """Unique ``*({corrected name}).diff`` beside a corrected file ⇒ lineage record, or None."""
    matches = sorted(corrected.parent.glob(f"*({corrected.name}).diff"))
    return matches[0] if len(matches) == 1 else None


def _same_bytes(a: pathlib.Path, b: pathlib.Path) -> bool:
    """Byte equality of two existing files (size first, streamed compare)."""
    import filecmp

    try:
        return a.stat().st_size == b.stat().st_size and filecmp.cmp(a, b, shallow=False)
    except OSError:
        return False


def _rename_file(src: pathlib.Path, dst: pathlib.Path) -> bool:
    """Rename *src* to *dst*; an identical existing target drops *src*, any other collision aborts."""
    if dst == src:
        return True
    if dst.exists():
        if not _same_bytes(src, dst):
            lf.warning("{}: rename target {} exists with different content ⇒ kept", src.name, dst.name)
            return False
        src.unlink(missing_ok=True)
        lf.info("{}: identical {} already exists ⇒ dropped the old name", src.name, dst.name)
        return True
    try:
        src.replace(dst)
    except OSError:
        lf.warning("{}: rename to {} failed", src.name, dst.name, exc_info=True)
        return False
    return True


def commit_data_edges(
    data: pathlib.Path, edges: Sequence[Any], yaml_path: pathlib.Path | None = None
) -> pathlib.Path:
    """Rename a corrected data file (and its undo diff) from its own first data row.

    The ``@`` prefix always follows the first valid data row (falling back to
    *edges*), never ``input.time_ranges``.  When *yaml_path* is the run YAML of
    this data, its ``input.path`` always follows the renamed data; its stored
    window and its own name move only while the window is still the auto default
    (empty, or prefixed like the old data name) — a real user crop keeps both.
    Same-directory renames only, no copies.  Returns the (possibly unchanged)
    data path.
    """
    data = pathlib.Path(data)
    if not tcm_instrument.is_corrected_name(data.name):
        return data
    data_old = data
    old_prefix = tcm_instrument.split_corrected_stem(data.stem)[0]
    prefix = tcm_instrument.date_prefix(dpf.first_row_stamp(data)) or tcm_instrument.date_prefix(edges)
    new_data = (
        csv_clean.lower_ext(tcm_instrument.corrected_name(data, date_prefix=prefix)) if prefix else data
    )

    # The undo diff name embeds the data name ⇒ it moves with the data file; a
    # failed diff rename restores the data name (has_undo_diff matches by name).
    if new_data != data:
        old_diff = has_undo_diff(data)
        if old_diff is None:
            if _rename_file(data, new_data):
                data = new_data
        else:
            marker = f"({data.name})".lower()
            pos = old_diff.name.lower().find(marker)
            if pos < 0:  # unexpected diff spelling: never rename data without its lineage
                lf.warning(
                    "{}: undo diff {} does not embed the data name ⇒ data kept", data.name, old_diff.name
                )
                return data
            new_diff = old_diff.with_name(
                old_diff.name[:pos] + f"({new_data.name})" + old_diff.name[pos + len(marker) :]
            )
            if _rename_file(data, new_data):
                if _rename_file(old_diff, new_diff):
                    data = new_data
                elif _rename_file(new_data, data):
                    lf.warning("{}: diff rename failed ⇒ data rename aborted", data.name)

    # The YAML always follows the data file it points at; its own name and the
    # stored window move only while the window is still the auto default (empty,
    # or prefixed like the old data name).  A user crop is never touched here.
    if yaml_path is not None and pathlib.Path(yaml_path).is_file():
        from tcm import config_yaml  # local: config_yaml imports csv_load

        yaml_path = pathlib.Path(yaml_path)
        try:
            with yaml_path.open(encoding="utf-8") as fp:
                doc = config_yaml._ry(write=False).load(fp) or {}
        except Exception:  # noqa: BLE001 - a broken YAML must not abort the repair
            lf.warning("{}: unreadable run YAML ⇒ kept", yaml_path.name, exc_info=True)
            return data
        inp = doc.get("input") or {}
        stored = inp.get("time_ranges") or []
        patch: dict[str, Any] = {}
        if (
            data != data_old
            and pathlib.Path(str(inp.get("path") or "")).name.lower() == data_old.name.lower()
        ):
            patch["path"] = data.as_posix()
        auto = not stored or (old_prefix is not None and tcm_instrument.date_prefix(stored) == old_prefix)
        if auto and edges:
            new_tr = [str(edges[0]).replace(" ", "T", 1), str(edges[-1]).replace(" ", "T", 1)]
            patch["time_ranges"] = new_tr
        elif stored:
            lf.debug("{}: user crop {} kept after data edges changed", yaml_path.name, stored)
        if patch:
            new_yaml = (
                yaml_path.with_name(f"{tcm_instrument.dated_stem(yaml_path.stem, patch['time_ranges'])}.yaml")
                if "time_ranges" in patch
                else yaml_path
            )
            config_yaml.update_run_yaml(
                yaml_path,
                {"input": patch},
                backup=False,
                target_path=new_yaml if new_yaml != yaml_path else None,
            )
    return data


def repair_source(
    yp: pathlib.Path | None,
    src: pathlib.Path,
    *,
    fmt: csv_clean.Fmt | None = None,
    read_kwargs: Mapping[str, Any] | None = None,
) -> tuple[pathlib.Path, list[str] | None] | None:
    """Refilter a corrected source into its lineage and commit its new data edges.

    The edge hook (`edge_keep`) drops short out-of-consensus runs at the file edges
    through the same ``refilter_csv`` that merges them into the single undo diff.
    The remaining robust span is committed with :func:`commit_data_edges`:
    the ``@`` name and its undo diff follow the data, and a run YAML still holding
    the auto default is retargeted to the new prefix (a user crop is kept).
    Returns ``(data path after the repair, span)``, or None when *src* is not a
    corrected file.  The span is None when nothing usable remained.
    """
    src = pathlib.Path(src)
    if not tcm_instrument.is_corrected_name(src.name):
        return None
    span: list[str] | None = None

    def edge_hook(frame) -> np.ndarray:
        nonlocal span
        keep, found = edge_keep(frame)
        span = found or span
        return keep

    csv_clean.refilter_csv(src, fmt=fmt or csv_clean.Fmt(), validate=edge_hook, **(read_kwargs or {}))
    new_src = commit_data_edges(src, span or [], yp)
    if new_src != src:
        lf.info("{}: repair done (data renamed to {})", src.name, new_src.name)
    return new_src, span
