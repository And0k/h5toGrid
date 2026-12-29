"""Combined-probe output merging (probe dimension).

Extracted from :mod:`tcm.processing` to keep the orchestrator module under the
project's 1500-line ceiling.  :mod:`tcm.processing` re-exports these names.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import xarray as xr
from csv_io import time_corr
from utils import log_init

from tcm import _constants, plan
from tcm._proc_common import _output_nc_paths, _text_date_fmt
from tcm._xr import io as xr_io
from tcm._xr import nc_utils, storage
from tcm.to_omegaconf import select_path

lf = log_init.LoggingStyleAdapter(__name__)


def _combine_probes(pcids: list[str], cfg: dict, *, log_completion: bool = True) -> str:
    """Merge per-probe groups into combined output with probe dimension.

    Reads per-probe groups from proc_noAvg.nc and proc.nc, merges along
    a new ``probe`` dimension, writes combined groups. Also writes
    combined TSV with joined pcid suffix.

    Output naming:
    - NC noAvg (proc_noAvg.nc): group ``/{probe_type}/`` (probe dim)
    - NC binned (proc.nc): group ``/{probe_type}_bin{N}s/`` (probe dim)
    - TSV: ``{ts}bin{N}s@{joined}.tsv``

    *probe_type* is the short probe prefix derived from the first pcid
    (e.g. ``"i"`` for inclinometers, ``"w"`` for wave gauges). All probes
    combined in a single call must share the same type.  Returns the summary
    tail; *log_completion* is disabled when the caller moves that text into
    the ``[# Write›Combine done]`` boundary.
    """

    def _skip(reason: str) -> str:
        if log_completion:
            lf.info(reason)
        return reason

    binning = select_path(cfg, "processing.binning") or {}
    tsv = select_path(cfg, "write.tsv") or {}
    _noavg_path, avg_path, combined_path = _output_nc_paths(cfg)
    if not combined_path:
        return _skip("Combine skipped — write.nc.db_path not configured")
    # noAvg (bin 0) is per-probe only — combine needs ≥1 positive bin
    if not (dt_bins := [dt for dt in plan.dt_bins(binning) if dt > timedelta(0)]):
        return _skip("Combine skipped — no positive processing.binning.dt_bins (noAvg is per-probe only)")
    if not (avg_path and avg_path.exists()):
        return _skip(
            f"Combine skipped — avg file {avg_path.name if avg_path else '(write.nc.avg_db_path unset)'} not found"
        )

    text_path = tsv.get("text_path")
    text_columns = tsv.get("text_columns") or []
    joined = ",".join(pcids)
    probe_type = pcids[0][0] if pcids else "i"
    if any(p[0] != probe_type for p in pcids):
        lf.debug("Combined probes have mixed types — using type '{}' from first pcid", probe_type)

    lf.info("Combine {} probes → {}", len(pcids), combined_path.name)
    # Combine binned groups from proc_Avg.nc → proc.nc; combined TSVs are
    # exported below from the freshly merged groups (never from a stale file).
    storage.ensure_dim_scales(avg_path)
    n_merged = 0
    for dt_bin in dt_bins:
        bin_s = int(dt_bin.total_seconds())
        n_merged += _merge_groups_to_combined(
            avg_path,
            pcids,
            f"/{probe_type}_bin{bin_s}s/",
            f"bin{bin_s}s",
            bin_s=bin_s,
            combined_nc_path=combined_path,
        )

    # Combined TSV (for each binned result only — no noAvg combined TSV)
    n_tsv = 0
    if text_path:
        dt_min_save = plan.dt_min_save(binning)
        for dt_bin in dt_bins:
            if dt_bin < dt_min_save:
                continue
            bin_s = int(dt_bin.total_seconds())
            combined_group = f"/{probe_type}_bin{bin_s}s/"
            try:
                ds_combined = xr.open_dataset(
                    combined_path, group=combined_group, engine=_constants.nc_engine
                )
            except (AttributeError, KeyError, OSError, ValueError):
                lf.debug("Combined group {} not found or malformed — skipping TSV", combined_group)
                continue

            # First-sample label via to_utc (see same pattern in persist).
            ts = time_corr.first_time_str(ds_combined["time"].values[0], "%y%m%d_%H%M")
            csv_name = f"{ts}bin{bin_s}s@{joined}.tsv"
            csv_out = Path(text_path) / csv_name
            # Combined TSV: exclude Vabs/Vdir/inclination (never saved to combined)
            _drop_combined = [v for v in ("Vabs", "Vdir", "inclination") if v in ds_combined]
            xr_io.ds_to_csv(
                ds_combined.drop_vars(_drop_combined) if _drop_combined else ds_combined,
                csv_out,
                text_date_format=_text_date_fmt(tsv, bin_s),
                text_columns=text_columns or None,
            )
            lf.info("Saved combined TSV {} to {}", joined, csv_out)
            ds_combined.close()
            n_tsv += 1

    summary = f"{n_merged} bin group(s) merged, {n_tsv} combined TSV → {combined_path.name}"
    if log_completion:
        lf.info("Combine complete: {}", summary)
    return summary


def _combined_group_is_current(
    combined_path: Path,
    per_probe_path: Path,
    combined_grp: str,
    pcids: list[str],
    bin_s: int,
) -> bool:
    """Quick metadata check: is the combined group readable and covering all per-probe ranges?

    Uses h5netcdf for readability (catches corrupted dimension scales) and
    h5py for time-range comparison (lightweight — no full data load).

    Parameters
    ----------
    combined_path
        File containing the combined group (e.g. ``.proc.nc``).
    per_probe_path
        File containing per-probe groups (e.g. ``.proc_Avg.nc``).
        May be the same as *combined_path* when both live in one file.
    combined_grp
        NetCDF group name of the combined output.
    pcids
        Probe identifiers whose per-probe groups must be covered.
    bin_s
        Bin interval in seconds — used to construct per-probe group names.
    """
    if not combined_path.exists():
        return False

    # 1. Readability check — h5netcdf validates dimension-scale metadata
    import gc

    try:
        ds = xr.open_dataset(combined_path, group=combined_grp, engine=_constants.nc_engine)
        ds.close()
        del ds
        gc.collect()
    except (ValueError, AttributeError, KeyError, OSError):
        return False

    # 2. Time-range coverage check via h5py (reads only time datasets).
    #    Combined group lives in *combined_path*; per-probe groups live in
    #    *per_probe_path* — they are typically different files.
    _h5py = _constants._h5py
    if _h5py is None:
        return True
    try:
        # Read combined time range from the combined file
        with _h5py.File(str(combined_path), "r") as f:
            if combined_grp not in f or "time" not in f[combined_grp]:
                return False
            td_c = f[combined_grp]["time"]
            if td_c.shape[0] == 0:
                return False
            c_vals = storage.cf_to_dt_ns(
                td_c[:],
                td_c.attrs.get("units", ""),
            ).astype(np.int64)
            combined_min, combined_max = c_vals[0], c_vals[-1]

        # Read per-probe time ranges from the per-probe source file
        with _h5py.File(str(per_probe_path), "r") as f:
            for pcid in pcids:
                grp_name = f"{pcid}bin{bin_s}s" if bin_s > 0 else pcid
                if grp_name not in f or "time" not in f[grp_name]:
                    return False
                td = f[grp_name]["time"]
                if td.shape[0] == 0:
                    return False
                t_vals = storage.cf_to_dt_ns(
                    td[:],
                    td.attrs.get("units", ""),
                ).astype(np.int64)
                if t_vals[0] < combined_min or t_vals[-1] > combined_max:
                    return False
    except (OSError, KeyError, AttributeError):
        return False

    return True


def _merge_groups_to_combined(
    nc_path: Path,
    pcids: list[str],
    combined_group: str,
    label: str,
    *,
    bin_s: int = 0,
    combined_nc_path: Path | None = None,
) -> bool:
    """Read per-probe groups from *nc_path*, merge with probe dimension, write combined group.

    *combined_nc_path* (default: same as *nc_path*) is where the combined
    group is written — allows per-probe data to live in a different file
    (e.g. ``.proc_Avg.nc``) from the combined output (``.proc.nc``).
    Returns ``True`` when the combined group was (re)written, ``False`` when
    it was already current or fewer than 2 per-probe groups were found.
    """

    combined_grp = combined_group.strip("/")
    out_path = combined_nc_path or nc_path

    # Quick metadata check — avoids loading per-probe data when the combined
    # group is already valid.  Old groups with corrupted dimension scales will
    # fail the h5netcdf readability test → rewrite.
    if _combined_group_is_current(out_path, nc_path, combined_grp, pcids, bin_s):
        lf.debug("Combined group {} is current — skipping", combined_grp)
        return False

    groups_to_merge = []
    for pcid in pcids:
        grp_name = f"{pcid}bin{bin_s}s" if bin_s > 0 else pcid
        try:
            ds = xr.open_dataset(nc_path, group=grp_name, engine=_constants.nc_engine)
            groups_to_merge.append(ds.expand_dims(probe=[pcid]))
        except (AttributeError, KeyError, OSError):
            lf.debug("Group {} not found in {} — skipping for combined {}", grp_name, nc_path.name, label)
            continue

    if len(groups_to_merge) < 2:
        for ds in groups_to_merge:
            ds.close()
        lf.debug("Combine {}: {} group(s) found — need ≥2, nothing merged", label, len(groups_to_merge))
        return False

    combined = xr.concat(groups_to_merge, dim="probe", join="outer")
    for ds in groups_to_merge:
        ds.close()

    storage.delete_h5py_group(out_path, combined_grp)
    # Use to_netcdf directly — it handles multi-dimensional data with string
    # coordinates (like "probe") natively, producing correct dimension-scale
    # metadata.  _write_dataset_to_nc_group (h5py-only) can produce malformed
    # byte-string dimension scales that h5netcdf misinterprets on read.
    combined = nc_utils.strip_tz_datetime(combined)
    combined = nc_utils.downcast_float32(combined)
    enc = {**nc_utils.force_epoch(combined), **nc_utils.compression_encoding(combined)}
    combined.to_netcdf(out_path, group=combined_grp, mode="a", engine=_constants.nc_engine, encoding=enc)
    lf.info("Combined {} to {} (probe dim with {} probes)", label, out_path.name, len(groups_to_merge))
    return True


__all__ = ["_combine_probes", "_combined_group_is_current", "_merge_groups_to_combined"]
