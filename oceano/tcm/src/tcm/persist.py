"""Processed-bin persistence (NC + TSV) for one probe.

Extracted from :mod:`tcm.processing` to keep the orchestrator module under the
project's 1500-line ceiling.  :mod:`tcm.processing` re-exports
:func:`_process_and_persist`.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping
from datetime import timedelta
from pathlib import Path
from typing import Any

import xarray as xr
from csv_io import time_corr
from tqdm.dask import TqdmCallback
from utils import log_init

from tcm import _constants, cli, config, plan, stage_ctx
from tcm._proc_common import (
    _build_filter_params_text,
    _output_nc_paths,
    _text_date_fmt,
    progress_bridge,
)
from tcm._xr import io as xr_io
from tcm._xr import physical, storage
from tcm._xr.plot import RunPlotMeta, processing_signature
from tcm.states import Stage
from tcm.to_omegaconf import select_path

lf = log_init.LoggingStyleAdapter(__name__)


def _publish_run_plot_meta(
    ds_raw,
    results: list,
    cfg: Mapping,
    coefs: Mapping,
    coef_zeroing_matrix: Any | None,
    dt_bins: list[timedelta],
    pcid: str,
    has_nc: bool,
) -> None:
    """Publish the tiny Run→GUI output descriptor after persistence.

    This intentionally carries no arrays: the GUI later reads only the visible
    window from the persisted noAvg NC when the output source is selected.
    The signature lets an unchanged Run skip an output reload.
    """
    rt = progress_bridge.get_runtime()
    if rt is None:
        return
    noavg_path, _avg_path, _combined_path = _output_nc_paths(cfg)
    # The noAvg output only exists when a 0s bin is actually processed.
    has_zero_bin = any(bin_dt == timedelta(0) for bin_dt in dt_bins)
    if has_noavg := bool(has_nc and noavg_path and has_zero_bin):
        reason = ""
    elif not has_nc:
        reason = "NC output disabled (no_h5 / use_h5=off)"
    elif noavg_path is None:
        reason = "no noAvg output path"
    elif not has_zero_bin:
        reason = "no 0s bin"
    else:
        reason = "no noAvg output"
    processed = next((result for result in results if result is not None), None)
    n_rows = int(
        processed.sizes.get("time", 0)
        if processed is not None
        else getattr(ds_raw, "sizes", {}).get("time", 0)
    )
    meta = RunPlotMeta(
        signature=processing_signature(coefs, coef_zeroing_matrix, cfg),
        path=noavg_path if has_noavg else None,
        tbl=pcid,
        has_noavg=has_noavg,
        n_rows=n_rows,
        reason=reason,
    )
    rt.run_plot_meta = meta
    if isinstance(by_pcid := getattr(rt, "run_plot_meta_by_pcid", None), dict):
        by_pcid[pcid] = meta
    lf.info(
        "Run plot meta for {}: noAvg={} rows={} signature={}",
        pcid,
        has_noavg,
        n_rows,
        meta.signature[:12],
    )


def _process_and_persist(
    ds_raw,
    coefs: Mapping[str, Any],
    cfg: Mapping[str, Mapping[str, Any]],
    pcid: str,
    *,
    coef_zeroing_matrix: Any | None = None,
    tick: Callable[[Stage, int, int], None] | None = None,
    has_nc: bool = False,
    has_tsv: bool = False,
    run_params_text: str | None = None,
    overwrite_db: str | None = None,
    saved_paths: list[str] | None = None,
    skipped_reasons: list[str] | None = None,
) -> None:
    """Apply physical conversion + binning, persist results.

    Saves each bin result to netCDF using shared files with per-probe groups:
    - no-avg (dt_bin=0): writes to ``not_joined_db_path`` (``.proc_noAvg.nc``)
      with group ``/{pcid}/``
    - binned (dt_bin>0): writes to ``avg_db_path`` (``.proc_Avg.nc``)
      with group ``/{pcid}bin{bin_s}s/``

    Combined output (``db_path`` = ``.proc.nc``) is written later by
    ``_combine_probes()``.

    Exports CSV/TSV for bins ≥ ``dt_bins_min_save_text`` to ``text_path``.

    *cfg* is a plain ``dict`` (post-:func:`main_init`); use ``[]`` / ``.get()``
    access, never OmegaConf attribute access.
    """

    if ds_raw is None:
        return

    binning = select_path(cfg, "processing.binning") or {}
    nan_out = select_path(cfg, "processing.nan_out") or {}
    processing = select_path(cfg, "processing") or {}
    tsv = select_path(cfg, "write.tsv") or {}
    dt_bins = plan.dt_bins(binning)

    # M shorthand → Mx/My/Mz expansion in process-stage NaN-out dicts (shared helper)
    if nan_out:
        cli.sugar_expand_m(nan_out)

    # Build run_params text when not precomputed by caller (process_inmemory compat)
    if run_params_text is None:
        run_params_text = _build_filter_params_text(cfg, coefs=coefs)

    results = physical.process(
        ds_raw,
        coefs=coefs,
        coef_zeroing_matrix=coef_zeroing_matrix,
        cfg_processing=processing,
        dt_bins=dt_bins,
        pcid=pcid,
        dt_min_binning_proc=(
            v
            if isinstance(v := binning.get("dt_min_binning_proc"), timedelta)
            else timedelta(seconds=int(v or 2))
        ),
    )
    if tick:
        tick(Stage.PROC)  # process done
    stage_ctx.done("Processed %s (%d bins)", pcid, len(dt_bins), sub=False)

    text_path = tsv.get("text_path")
    dt_min_save = plan.dt_min_save(binning)
    split_period = tsv.get("split_period") or None
    text_columns = tsv.get("text_columns") or []

    # Resolve shared output files once
    noavg_path, avg_path, _combined_path = _output_nc_paths(cfg)
    return_ = select_path(cfg, "control.execution.return_")

    # Persistence pass numbers are 1-based and counted per output kind: NC runs
    # once per bin, TSV only for bins at/above the text threshold.  Denominators
    # therefore match the actual pass count instead of the raw bin count.
    n_bins = len(dt_bins)
    n_tsv_bins = sum(1 for b in dt_bins if b >= dt_min_save) if text_path else 0
    nc_i = tsv_i = 0

    def _mark_saved(path: str | Path) -> None:
        if saved_paths is not None:
            saved_paths.append(str(Path(path).resolve()))

    def _mark_skipped(reason: str) -> None:
        if reason and skipped_reasons is not None:
            skipped_reasons.append(reason)

    def _store_incremental(ds_bin: xr.Dataset, path: Path, group: str) -> None:
        """Persist one bin, or record why the covered group was left untouched."""
        out_path, reason = storage.store_processed_incremental(
            ds_bin,
            path,
            group=group,
            filter_params=run_params_text,
            force_reprocess=overwrite_db == "splice",
        )
        _mark_skipped(reason)
        if not reason:
            _mark_saved(out_path)

    for _bin_i, (ds_out, dt_bin) in enumerate(zip(results, dt_bins)):
        if ds_out is None:
            continue
        ds_out = storage._drop_aux(ds_out)  # Battery/TempP live in raw.nc only
        bin_s = int(dt_bin.total_seconds())

        # --- netCDF: shared files with per-probe groups ---
        # Wrap with TqdmCallback when ds_out still has dask arrays (triggers
        # .compute() inside to_netcdf) — gives task-level progress per bin.
        _is_dask = any(ds_out[v].chunks is not None for v in ds_out.data_vars)
        _nc_label = f"bin{bin_s}s" if bin_s else "noAvg"
        if tick and has_nc:
            nc_i += 1
            # Visible boundary: tick() is intentionally silent, so the tree
            # would otherwise keep the previous Process/Pressure live row.
            stage_ctx.set_stage(4, Stage.WRITE, "Writing %s for %s", _nc_label, pcid)
            tick(Stage.NC, nc_i, n_bins)  # NC stage start for this bin
        with (
            TqdmCallback(
                desc=f"[{pcid}] {_nc_label} NC write",
                leave=False,
                **({"tqdm_class": _tc} if (_tc := progress_bridge.get_tqdm_class()) else {}),
            )
            if _is_dask
            else contextlib.nullcontext()
        ):
            if bin_s == 0 and noavg_path:
                _store_incremental(ds_out, noavg_path, pcid)
                # Phase-stopping: return after noAvg save
                if return_ == config.Return.SAVED_NOAVG:
                    lf.info("return_={} — stopping after noAvg save for {}", return_, pcid)
                    return
            elif bin_s > 0 and avg_path:
                _store_incremental(ds_out, avg_path, f"{pcid}bin{bin_s}s")
            else:
                # Fallback: no PathLayout resolved paths
                out_dir = Path("./out")
                out_path = out_dir / f"{'@' + pcid + f'_bin{bin_s}s' if bin_s else '@' + pcid}.nc"
                storage.store_processed(ds_out, out_path)
                _mark_saved(out_path)

            # --- CSV/TSV export ---
            if text_path and dt_bin >= dt_min_save:
                # The pass starts before the overwrite check: an existing file
                # still satisfies this bin's TSV output and keeps the counter
                # aligned with the planned denominator.
                if tick and has_tsv:
                    tsv_i += 1
                    # Visible boundary before the potentially long
                    # add_vabs_vdir + to_dataframe + to_csv sequence.
                    stage_ctx.set_stage(4, Stage.WRITE, "Writing TSV for %s", pcid)
                    tick(Stage.TSV, tsv_i, n_tsv_bins)
                # Shorten date format for integer-second bins (strip .%f)
                fmt = _text_date_fmt(tsv, bin_s)

                suffix_csv = f"bin{bin_s}s" if bin_s else ""
                # TSV source: read from NC after splice when overwrite_db="splice"
                # (spliced data may include head/tail not in ds_out)
                if overwrite_db == "splice":
                    nc_tsv_path = avg_path if bin_s > 0 and avg_path else noavg_path
                    nc_tsv_group = f"{pcid}bin{bin_s}s" if bin_s > 0 else pcid
                    try:
                        ds_tsv = xr.open_dataset(nc_tsv_path, group=nc_tsv_group, engine=_constants.nc_engine)
                    except (OSError, KeyError):
                        ds_tsv = ds_out
                else:
                    ds_tsv = ds_out
                # First-sample label via to_utc (M8[ns] cast handles any datetime64 unit —
                # int() on NumPy-2 datetime64[us] scalars raises TypeError).
                ts = time_corr.first_time_str(ds_tsv["time"].values[0], "%y%m%d_%H%M")
                csv_name = f"{ts}{suffix_csv}@{pcid}.tsv"
                csv_out = Path(text_path) / csv_name

                if not tsv.get("b_overwrite_text", True) and csv_out.exists():
                    lf.debug("TSV exists, b_overwrite_text=False — preserving {}", csv_out)
                    _mark_skipped("TSV exists (b_overwrite_text=False)")
                else:
                    xr_io.ds_to_csv(
                        physical.add_vabs_vdir(ds_tsv),
                        csv_out,
                        split_period=split_period,
                        text_date_format=fmt,
                        text_columns=text_columns or None,
                    )
                    lf.info("Saved TSV {} to {}", pcid, csv_out)
                    if ds_tsv is not ds_out:
                        ds_tsv.close()
                    _mark_saved(csv_out)

    # A finished pass must reach its denominator; surface a missing bin in the
    # probe log (the stage tree paints the corresponding Write child red).
    if tick and has_nc and nc_i < n_bins:
        stage_ctx.set_stage(4, Stage.WRITE)
        stage_ctx.set_sublevel(Stage.NC)
        lf.error("NC save incomplete for {}: {} of {} bins", pcid, nc_i, n_bins)
    if tick and has_tsv and tsv_i < n_tsv_bins:
        stage_ctx.set_stage(4, Stage.WRITE)
        stage_ctx.set_sublevel(Stage.TSV)
        lf.error("TSV save incomplete for {}: {} of {} bins", pcid, tsv_i, n_tsv_bins)

    # Phase-stopping: return after all NC writes (before combined output)
    if return_ == config.Return.SAVED_ALL:
        lf.info("return_={} — stopping after all NC saves for {}", return_, pcid)
        return

    # Only a completed Write publishes the output descriptor; phase stops and
    # failed writes leave the previous GUI state untouched.
    _publish_run_plot_meta(
        ds_raw,
        results,
        cfg,
        coefs,
        coef_zeroing_matrix,
        dt_bins,
        pcid,
        has_nc,
    )


__all__ = ["_process_and_persist"]
