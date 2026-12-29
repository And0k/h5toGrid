"""Calibration entry point — reuses shared loaders, dispatches to calibration pipeline.

The loading path is shared with :mod:`tcm.processing`:
:func:`tcm._xr.io.load_raw` — one dispatch by suffix, no reimplementation.

Two entry points
----------------
* :func:`run_calibration` — **programmatic API** (no hydra, no sys.argv).

  ::

      from tcm.calibration.run import run_calibration
      run_calibration(cfg)

* ``python -m tcm.calibration.run "_raw/*i*.txt"`` — CLI via
  :func:`tcm.cli.call_in_raw_dir` (same pattern as ``scripts/tcm_proc.py``)
  with primary config ``run.yaml`` (``tcm/cfg/cfg_proc/``).

Structured config
-----------------
The calibration parameters are the ``extensions.calibration`` document of the
unified model (:class:`tcm.config.CalibrationConfig`) — the same schema the GUI
calibration sidecar uses:

- ``channels``, ``data`` (load-stage overrides), ``despike`` (apex, per-axis
  A/M overrides, limits), ``fit`` (robust/plots/legacy rejection).
- Data source and coefficient targets stay in the ``raw`` section
  (``raw.save.db_paths``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import utils.log_init
import xarray as xr
from utils import init

from tcm import cli, config, h5inclinometer_coef
from tcm._xr import io as xr_io
from tcm.calibration import filtering, pipeline, robust, visualization
from tcm.calibration.calibrate import to_unit_vector
from tcm.to_omegaconf import select_path

lf = utils.log_init.LoggingStyleAdapter(__name__)


# =================================================================== #
# Programmatic API — no hydra, no sys.argv
# =================================================================== #


def _calib_load(cfg: Mapping[str, Any], data: Mapping[str, Any]) -> dict[str, Any]:
    """Merge ``extensions.calibration.data`` overrides into the raw stage."""
    raw = {**dict(select_path(cfg, "raw") or {})}
    for key in ("time_ranges", "min", "max", "tables", "text_type"):
        if (value := data.get(key)) is not None:
            raw[key] = value
    tc = dict(raw.get("time_correction") or {})
    for key in ("mode", "dt_from_utc"):
        if (value := data.get(key)) is not None:
            tc[key] = value
    raw["time_correction"] = tc
    return raw


def _fit_config(fit: Mapping[str, Any] | None) -> tuple[pipeline.PipelineConfig, dict | None]:
    """``FitConfig`` → :class:`PipelineConfig` plus the freeform per-channel magnitudes."""
    flat = {
        key: value
        for group in ("robust", "plots", "legacy_rejection")
        for key, value in ((fit or {}).get(group) or {}).items()
    }
    ch_field_magnitudes = flat.pop("field_magnitudes", None)
    pc = pipeline.PipelineConfig(
        **{k: v for k, v in flat.items() if k in pipeline.PipelineConfig.__dataclass_fields__}
    )
    return pc, ch_field_magnitudes


def run_calibration(
    cfg: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict]:
    """Calibrate inclinometer channels for the given tables.

    This is the **primary entry point** — called by Hydra (via
    :func:`cli.call_in_raw_dir`) and by test fixtures directly.

    Parameters
    ----------
    cfg
        Hydra-composed top-level config (``DictConfig`` or plain dict).
        Calibration parameters live in ``extensions.calibration``
        (:class:`tcm.config.CalibrationConfig`).

        Supported ``+`` overrides (freeform, not in structured schema):

        ``+extensions.calibration.fit.robust.field_magnitudes.M=52000``
            Per-channel reference magnitude override.  When a channel
            key is present, its value replaces ``fit.robust.field_magnitude``
            for that channel only (via :func:`dataclasses.replace`).
            Channels absent from the dict use the global
            ``field_magnitude`` (default ``1.0``).

    Returns
    -------
    dict
        ``{table: {channel: {"A": gain, "b": bias}}}`` — computed
        coefficients for all successfully calibrated tables.
    """
    cfg = cli.main_init(cfg)

    calib = select_path(cfg, "extensions.calibration") or {}
    channels = [str(c) for c in (calib.get("channels") or [config.Channel.M, config.Channel.A])]
    cfg_raw = _calib_load(cfg, calib.get("data") or {})
    base_pc, ch_field_magnitudes = _fit_config(calib.get("fit"))
    despike = calib.get("despike") or {}
    apex = {k: v for k, v in (despike.get("apex") or {}).items() if v is not None}

    db_paths = [Path(p) for p in select_path(cfg, "raw.save.db_paths") or []]

    if not cfg_raw["tables"]:
        raise ValueError("tables must list at least one table name")
    (fig_dir := Path(cfg_raw["path"]).parent / "images-channels_calibration").mkdir(exist_ok=True)

    lf.info(
        "Begin {:s}({:s}) for channels: {}",
        init.this_prog_basename(__file__),
        ", ".join(cfg_raw["tables"]),
        channels,
    )

    # Build per-channel despike overrides.
    def _ch_overrides(channel: str) -> dict:
        ch_cfg = despike.get(channel) or {}
        return {
            axis: {k: v for k, v in (ch_cfg.get(axis) or {}).items() if v is not None}
            for axis in "xyz"
            if ch_cfg.get(axis)
        }

    coefs: dict[str, dict] = {}
    fig_filt, fig_fit = None, None
    for tbl in cfg_raw["tables"]:
        # ── Load using shared infrastructure ─────────────────────────────
        lf.info("Loading table '{}' from {}", tbl, Path(cfg_raw["path"]).name)
        ds, _coefs_from_file = xr_io.load_raw(cfg_raw["path"], tbl=tbl, cfg_raw=cfg_raw)
        if ds is None or ds.sizes.get("time", 0) == 0:
            lf.error("No data for {} — skipping", tbl)
            continue

        coefs[tbl] = {}
        for channel in channels:
            print(f' channel "{channel}"', end=" ")
            data_3d = _extract_channel(ds, channel)
            if data_3d is None:
                lf.warning("Channel '{}' columns not in {} — skipping", channel, tbl)
                continue

            # ── Despike ──────────────────────────────────────────────────
            ch_cfg = _ch_overrides(channel)
            data_3d_filt, mask_good = filtering.despike_channels(
                data_3d,
                **{**apex, **ch_cfg},  # apex defaults, per-axis overrides win
            )
            lf.info("despike({}): {}/{} points kept", channel, mask_good.sum(), data_3d.shape[1])

            # ── Plot filtered channels ───────────────────────────────────
            fig_filt, _ = visualization.plot_despiked_channels(
                ds["time"].values,
                data_3d,
                mask_good=mask_good,
                fig=fig_filt,
                fig_save_prefix=str(fig_dir / tbl) + f"-'{channel}'",
                window_title=f"channel {channel}",
            )

            # ── Calibrate pipeline (fit → reject) ────────────────────────
            pc = (  # Per-channel field_magnitude override (e.g. +extensions.calibration.fit.robust.field_magnitudes.M=52000)
                replace(base_pc, field_magnitude=ch_field_magnitudes[channel])
                if ch_field_magnitudes and channel in ch_field_magnitudes
                else base_pc
            )
            result = pipeline.calibrate_pipeline(data_3d_filt, pc)

            # ── Coverage diagnostic ──────────────────────────────────────
            query_dirs, density = robust.coverage_at(
                data_3d_filt, result.calibration, query_directions=int(max(200, result.n_inliers / 9))
            )  # number of bins selected to get 9 points per segment (in average if ideal spread)
            n_zero = (density == 0).sum().item()
            lf.info(
                "'{}' directional coverage: {}/{}, density range=[{:.3g}, {:.3g}]",
                channel,
                query_dirs.shape[1] - n_zero,
                query_dirs.shape[1],
                density.min(),
                density.max(),
            )

            # ── Plot calibration result ──────────────────────────────────
            if (
                fig_fit := visualization.calibrate_plot(
                    data_3d_filt,
                    result.gain,
                    result.bias,
                    fig=fig_fit,
                    window_title=f'{tbl} "{channel}"-channel ellipse',
                    projection=pc.calibration_projection,
                    field_magnitude=pc.field_magnitude,
                )
            ) is not None:
                fig_fit.savefig(
                    fig_dir / f"{tbl} {channel}-channel ellipse.png", dpi=300, bbox_inches="tight"
                )

            # ── Uncertainty diagnostic ──────────────────────────────────
            _, uncertainty = robust.uncertainty_at(
                data_3d_filt,
                pc.field_magnitude,
                query_directions=query_dirs,
                weighted=pc.weighted,
            )

            # ── Plot coverage + uncertainty ──────────────────────────────
            if (
                fig_cov := visualization.coverage_heatmap(
                    query_dirs,
                    density,
                    fig=None,
                    projection=pc.coverage_projection,
                    window_title=f"{tbl} '{channel}' coverage",
                    sample_directions=to_unit_vector(data_3d_filt, result.calibration),
                    uncertainty=uncertainty,
                )
            ) is not None:
                fig_cov.savefig(fig_dir / f"{tbl} '{channel}' coverage.png", dpi=300, bbox_inches="tight")

            coefs[tbl][channel] = {"A": result.gain, "b": result.bias}

        # ── Save coefficients ────────────────────────────────────────────
        if not coefs[tbl]:
            lf.warning("No coefficients computed for {}", tbl)
            continue

        ds.close()  # Release xarray's netCDF4 file handle before h5py opens the same file for writing.
        for db_path in db_paths:
            lf.info("Writing coefs to {}/{}", db_path, tbl)
            dict_matrices = h5inclinometer_coef.dict_matrices_for_h5(coefs[tbl], tbl, channels)
            h5inclinometer_coef.h5copy_coef(None, db_path, tbl, dict_matrices=dict_matrices, dates=True)

    if not coefs:
        lf.warning("No probes calibrated from {}", cfg_raw["path"])
    else:
        lf.info("Calibration complete for {} table(s)", len(coefs))
    return coefs


# --------------------------------------------------------------------------- #
# Channel extraction helper
# --------------------------------------------------------------------------- #


def _extract_channel(ds: xr.Dataset, channel: str) -> np.ndarray | None:
    """Extract 3×N array ``(Mx,My,Mz)`` or ``(Ax,Ay,Az)`` from a Dataset.

    Returns ``None`` if any column is missing.
    """
    col_str, _ = h5inclinometer_coef.channel_cols(channel)
    cols = [f"{col_str}{c}" for c in "xyz"]
    if not all(c in ds.data_vars for c in cols):
        return None
    return np.vstack([ds[c].values for c in cols])


if __name__ == "__main__":
    cli.call_in_raw_dir(run_calibration, config_name="run")

