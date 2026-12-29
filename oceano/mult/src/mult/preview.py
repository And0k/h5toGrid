"""Preview compute — full-resolution window over the tcm kernels.

Recorded decision: preview compute is a **full-resolution short window**, not a
decimated sample.  Each probe is loaded once and the user-selected window is
sliced at native sampling, then the pure kernels are re-run synchronously.

Every step is a call into ``tcm`` with the arguments Run would use, so the
preview can never drift from the pipeline:

=====================  ====================================================
Step                   Reused implementation
=====================  ====================================================
load one window        :func:`tcm._xr.io.load_raw` (window via ``cfg_raw``),
                       guarded by :func:`tcm.processing._load_raw_nc_if_covered`
coefficients           :func:`tcm._xr.coefs.prepare_coefs`
velocity + binning     :func:`tcm._xr.physical.process`
TSV-shaped view        :func:`tcm._xr.physical.add_vabs_vdir`
inverted-pair guard    :func:`csv_io.time_corr.sanitize_time_ranges`
=====================  ====================================================

Writes are never performed here; ``Run`` still goes through
:func:`tcm.processing.run` (NC+TSV, dask chunks, stage progress).
"""

from __future__ import annotations

import time as _time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from csv_io import time_corr
from tcm._xr.coefs import prepare_coefs
from tcm._xr.physical import add_vabs_vdir, process
from tcm.format import pcid_to_raw_name
from tcm.processing import _load_raw_nc_if_covered
from utils import log_init

lf = log_init.LoggingStyleAdapter(__name__)

DT_BINS = (timedelta(0), timedelta(seconds=2))  # noAvg + one avg bin for judging
DT_MIN_BINNING_PROC = timedelta(seconds=2)


@dataclass(frozen=True, slots=True)
class PreviewRequest:
    """Everything one preview pass needs — the lab's single input record.

    Attributes
    ----------
    path
        Raw source for the probe (CSV/TXT/NC/HDF5).
    pcid
        Canonical probe id (``i_p01``) — selects the raw table name and logs.
    cfg_raw
        Resolved ``load`` stage section (post-``main_init``); its
        ``read.time_ranges`` is overwritten with *window*.
    window
        ``(start, end)`` ISO strings; ``None`` on either side means open.
    coefs
        Coefficients resolved by :func:`tcm.incl_calc.coefs.get_coefs_from_cfg`.
    cfg_processing
        The ``processing`` stage section handed to :func:`tcm._xr.physical.process`
        (``nan_out`` thresholds and ``pressure`` cleanup).
    corrections
        ``coefficients.corrections`` one-shot triggers, translated by
        :func:`tcm.config.correction_kwargs` for :func:`tcm._xr.coefs.prepare_coefs`.
    text_type
        Probe model letter for CSV parsing.
    raw_nc
        Existing ``*.raw.nc``; a coverage check may serve the window from it.
    """

    path: Path
    pcid: str
    cfg_raw: Mapping[str, Any]
    window: tuple[str | None, str | None]
    coefs: Mapping[str, Any]
    cfg_processing: Mapping[str, Any] | None = None
    corrections: Mapping[str, Any] | None = None
    text_type: str = "i"
    raw_nc: Path | None = None


@dataclass(frozen=True, slots=True)
class PreviewResult:
    """One preview pass: the processed window plus timing and tuning state.

    ``after`` carries the active ``processing`` thresholds, ``before`` the
    unfiltered baseline — the overlay pair the lab draws.  ``msg`` and
    ``dates`` come from :func:`tcm._xr.coefs.prepare_coefs` unchanged, so the
    log line and the YAML promotion see exactly what Run would.

    ``ds_raw`` is the window as *loaded* — raw columns, unprocessed.  It is
    carried rather than dropped because the lab session holds one window and every
    pane reads it (the ellipsoid needs the raw triple); re-reading would be a second
    pass over the budgeted region.  It is a different thing from ``after``.
    """

    after: xr.Dataset
    before: xr.Dataset
    n_points: int
    seconds: float
    coefs: dict[str, Any]
    coef_zeroing_matrix: np.ndarray | None
    dates: dict[str, Any]
    msg: str
    window: tuple[str, str] = ("", "")
    ds_raw: xr.Dataset | None = None


def point_count(ds: xr.Dataset) -> int:
    """Native sample count of the time axis (0 when absent)."""
    return int(ds.sizes.get("time", 0))


def sanitize_window(window: Sequence[str | None]) -> tuple[str | None, str | None]:
    """Normalize one window pair, dropping an inverted ``(start > end)`` pair.

    Inverted pairs match no sample at all, so an empty preview would be
    reported as a data failure; the pair is dropped instead and the window
    stays open-ended.  Delegates to :func:`csv_io.time_corr.sanitize_time_ranges`
    — the same guard Run applies — rather than re-parsing bounds here.
    """
    valid, dropped = time_corr.drop_inverted_pairs(list(window))
    if dropped:
        lf.warning("Dropped inverted window pair {} — loading full range", dropped)
    pair = (valid + [None, None])[:2]
    return pair[0], pair[1]


def load_window(req: PreviewRequest) -> xr.Dataset:
    """Load *req*'s window at native sampling, in full; raise when it holds no data.

    A ``*.raw.nc`` that already covers the window is preferred (it is the
    post-processed read Run would do); otherwise the raw file is read through
    :func:`tcm._xr.io.load_raw` with ``time_ranges`` pinned to *req.window*.

    **No size limit here, on purpose.**  A point budget on the *compute* conflated two different
    questions — what to process and what to draw — and the report was "it hangs": a nine-day
    inclinometer file is 3.8 M samples over 8 variables, so the window the user selected was
    refused rather than processed, and narrowing had to happen by hand first.  What is selected is
    now processed at full rate; **:mod:`mult.preview_plot` owns the display resolution** and
    rasterises the whole series through Datashader, which is the layer that adapts to the canvas.
    :func:`point_count` is still reported, so the pane can say what it is showing.

    :raises FileNotFoundError: window empty after filtering — the same
        fail-fast contract as :func:`tcm.processing.run_processing`, so an
        empty preview is never mistaken for a successful one.
    """
    start, end = sanitize_window(req.window)
    pass  # raw-section overrides below
    cfg_raw = {**req.cfg_raw, "time_ranges": [start, end]}
    tbl = pcid_to_raw_name(req.pcid)

    # raw.nc coverage check mirrors the pipeline fast-path (log-provenance aware)
    if req.raw_nc is not None and (
        covered := _load_raw_nc_if_covered(req.raw_nc, tbl, cfg_raw, source_path=req.path)
    ):
        ds_raw, _ = covered
    else:
        from csv_io.read import NoTimeSelectedError
        from tcm._xr.io import load_raw

        try:
            ds_raw, _ = load_raw(req.path, tbl=tbl, text_type=req.text_type, cfg_raw=cfg_raw)
        except NoTimeSelectedError as exc:  # every row outside the window: an empty preview
            raise FileNotFoundError(
                f"No data for {req.pcid} in window [{start}, {end}] — all filtered out or file empty"
            ) from exc

    n = point_count(ds_raw) if ds_raw is not None else 0
    if n == 0:
        raise FileNotFoundError(
            f"No data for {req.pcid} in window [{start}, {end}] — all filtered out or file empty"
        )
    lf.info("Loaded {} — {} points in window [{}, {}]", req.pcid, n, start, end)
    return ds_raw


def _pass(
    ds_raw: xr.Dataset,
    coefs: Mapping[str, Any],
    rz: np.ndarray | None,
    cfg_processing: Mapping[str, Any] | None,
    dt_bins: Sequence[timedelta],
    pcid: str,
) -> xr.Dataset:
    """One synchronous :func:`tcm._xr.physical.process` pass → TSV-shaped view.

    The first surviving result is the no-average output (``dt_bins[0] ==
    timedelta(0)``) — the same ordering the pipeline assembles.
    """
    results = process(
        ds_raw,
        coefs=coefs,
        coef_zeroing_matrix=rz,
        cfg_processing=cfg_processing,
        dt_bins=dt_bins,
        dt_min_binning_proc=DT_MIN_BINNING_PROC,
        pcid=pcid,
    )
    d = next((r for r in results if r is not None), None)
    if d is None:
        raise FileNotFoundError(f"Preview produced no data for {pcid or 'window'} after filtering")
    return add_vabs_vdir(d)


def recompute(
    ds_raw: xr.Dataset,
    coefs: Mapping[str, Any],
    *,
    pcid: str = "",
    cfg_processing: Mapping[str, Any] | None = None,
    corrections: Mapping[str, Any] | None = None,
    dt_bins: Sequence[timedelta] = DT_BINS,
) -> tuple[xr.Dataset, xr.Dataset, np.ndarray | None, dict, str]:
    """Run the process kernels twice — active filter and unfiltered baseline.

    Returns ``(after, before, Rz, dates, msg)``.  Both datasets are
    ``add_vabs_vdir``-shaped, i.e. exactly the columns a TSV export carries.
    """
    from tcm.config import correction_kwargs

    coefs_m, rz, dates, msg = prepare_coefs(dict(coefs), ds_raw, **correction_kwargs(corrections))
    after = _pass(ds_raw, coefs_m, rz, cfg_processing, dt_bins, pcid)
    before = _pass(ds_raw, coefs_m, rz, None, dt_bins, pcid)
    return after, before, rz, dates, msg


def preview(req: PreviewRequest) -> PreviewResult:
    """Full preview pass: load the window, re-run kernels, time it.

    The point budget is enforced on the loaded window, before any compute, so
    an oversized region costs one read and not a full recompute.
    """
    t0 = _time.monotonic()
    ds_raw = load_window(req)
    start, end = sanitize_window(req.window)
    after, before, rz, dates, msg = recompute(
        ds_raw, req.coefs, pcid=req.pcid, cfg_processing=req.cfg_processing, corrections=req.corrections
    )
    elapsed = _time.monotonic() - t0
    lf.info(
        "Preview {} — {} points in {:.2f}s {}", req.pcid, point_count(ds_raw), elapsed, msg or "no tuning"
    )
    return PreviewResult(
        after=after,
        before=before,
        n_points=point_count(ds_raw),
        seconds=elapsed,
        coefs=dict(req.coefs),
        coef_zeroing_matrix=rz,
        dates=dates,
        msg=msg,
        window=(str(start or ""), str(end or "")),
        ds_raw=ds_raw,  # the session hands this to every pane; re-reading is a second pass
    )

