"""Shared processing helpers (config paths, trim/export, progress bridge).

Extracted from :mod:`tcm.processing` to keep the orchestrator module under the
project's 1500-line ceiling.  Consumers import through :mod:`tcm.processing`,
which re-exports every name here for backward compatibility.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr
from csv_io import time_corr
from data_layout import archive_paths as layout_ap
from utils import log_init

from tcm import _constants, format, plan, policy
from tcm._xr import io as xr_io
from tcm._xr import physical, storage

lf = log_init.LoggingStyleAdapter(__name__)

# GUI progress bridge; a no-op stand-in keeps tcm importable without the GUI.
try:
    from tcm_gui import progress_bridge
except ImportError:

    class DumbChain:
        """Attributes as no-op callables."""

        __slots__ = ()

        def __getattr__(self, _):
            return self

        def __call__(self, *_, **_kw):
            return None

    progress_bridge = DumbChain()  # fallback (GUI not installed)


def _source_fs_path(path: Path) -> Path:
    """Return the real filesystem path behind a source path.

    Archive composites (``…/archive.7z/inner/@i_004.TXT``) are not real files;
    their metadata (``stat``/``exists``) belongs to the archive itself.
    """
    if layout_ap.is_archive_composite(path) and (sp := layout_ap.split_archive_path(path)) is not None:
        return sp[0]
    return path


def _output_nc_paths(cfg_out) -> tuple[Path | None, Path | None, Path | None]:
    """Resolve ``(noavg_path, avg_path, combined_path)`` from config.

    - ``noavg_path``: per-probe no-averaged groups (``.proc_noAvg.nc``)
    - ``avg_path``: per-probe averaged/binned groups (``.proc_Avg.nc``)
    - ``combined_path``: combined groups with probe dimension (``.proc.nc``)
    """
    noavg = Path(p) if (p := cfg_out.get("not_joined_db_path")) else None
    avg = Path(p) if (p := cfg_out.get("avg_db_path")) else None
    combined = Path(p) if (p := cfg_out.get("db_path")) else None
    return noavg, avg, combined


def _text_date_fmt(cfg_out, bin_s: int) -> str:
    """``text_date_format`` with ``.%f`` stripped for integer-second bins > 0."""
    fmt = cfg_out.get("text_date_format", "%Y-%m-%d %H:%M:%S.%f")
    if bin_s > 0 and isinstance(fmt, str) and fmt.endswith(".%f"):
        return fmt[: -len(".%f")]
    return fmt


def _build_filter_params_text(cfg_in: dict, cfg_filter: dict, coefs: dict | None = None) -> str:
    """Build sorted text of resolved filter + window + coefficients for re-run warning.

    Used as ``_run_params`` attr on processed NC groups: on skip, stored
    text is diff-compared to current — mismatch triggers a unified diff
    warning so users know filter / coefficients / window changed.

    *cfg_in* is ``cfg["input"]`` (plain dict, post-:func:`main_init`).
    *coefs* is the prepared coefficients dict (post-:func:`prepare_coefs`);
    keys with array values render via ``np.array2string``.
    """
    params: dict[str, str] = {}
    # Filter params (process-stage NaN-out)
    if cfg_filter:
        for lim in ("min", "max"):
            if cfg_filter.get(lim):
                for k, v in sorted(cfg_filter[lim].items()):
                    params[f"filter.{lim}.{k}"] = str(v)
        if cfg_filter.get("bad_p_at_bursts_starts_period"):
            params["filter.bad_p_at_bursts_starts_period"] = cfg_filter["bad_p_at_bursts_starts_period"]
    # Window params (load-stage)
    if (tr := cfg_in.get("time_ranges")) and len(tr) >= 2:
        params["input.time_ranges"] = f"[{tr[0]}, {tr[1]}]"
    for lim in ("min", "max"):
        if cfg_in.get(lim) and isinstance(cfg_in[lim], dict):
            for k, v in sorted(cfg_in[lim].items()):
                params[f"input.{lim}.{k}"] = str(v)
    # dt_min_binning_proc affects binning → include for reproducibility.
    # After main_init/ini2dict the '_s' suffix is stripped by type_fix.
    if dt_bp := cfg_in.get("dt_min_binning_proc"):
        params["input.dt_min_binning_proc"] = str(dt_bp)
    # Coefficients (sorted keys, ndarray rendered via %g-format for stable diff
    # across magnitudes — handles very large and very small values uniformly)
    _G_FMT = "{:.8g}".format
    if coefs:
        _SKIP_COEF_KEYS = frozenset({"dates", "Rz"})
        for k, v in sorted(coefs.items()):
            if k in _SKIP_COEF_KEYS:
                continue
            if isinstance(v, np.ndarray):
                params[f"coef.{k}"] = np.array2string(
                    v.astype(float), separator=", ", formatter={"float_kind": _G_FMT}
                )
            elif isinstance(v, (int, float, np.floating, np.integer)):
                params[f"coef.{k}"] = _G_FMT(float(v))
            else:
                params[f"coef.{k}"] = str(v)

    # Sort by key for stable diff
    return "\n".join(f"{k}={params[k]}" for k in sorted(params))


# ---------------------------------------------------------------------------
# Trim fast-path helpers — used by run_processing for overwrite_db="trim"
# and by _export_tsv_from_nc for overwrite_db=False.
# ---------------------------------------------------------------------------


def _read_run_params(nc_path: str | Path, tbl: str) -> str:
    """Read the latest stored param_spans entry from *tbl* in *nc_path*.

    Returns ``""`` when the file/group is missing.
    """
    from tcm._xr.store_params import get_latest_params, read_param_spans

    return get_latest_params(read_param_spans(nc_path, tbl))


def _time_ranges_in_nc(nc_path: str | Path, tbl: str, time_ranges: list) -> bool:
    """Check whether *time_ranges* is a subset of the existing NC time extent.

    Returns ``True`` when the NC group's time range fully covers *time_ranges*
    (i.e. no data outside the stored range is requested).  Used to decide
    whether a trim fast-path is safe.
    """
    if not time_ranges or len(time_ranges) < 2:
        return True
    nc_path = Path(nc_path)
    if not nc_path.exists():
        return False
    try:
        with _constants._h5py.File(str(nc_path), "r") as f:
            if tbl not in f or "time" not in f[tbl]:
                return False
            td = f[tbl]["time"]
            if td.shape[0] == 0:
                return False
            ex_min, ex_max = float(td[0]), float(td[-1])
    except OSError, KeyError:
        return False
    # Convert time_ranges endpoints to CF float64 seconds for comparison
    _EPOCH_NS = np.datetime64("1970-01-01", "ns").astype(np.int64)
    tr_min = (
        (np.datetime64(time_ranges[0], "ns").astype(np.int64) - _EPOCH_NS) / 1e9 if time_ranges[0] else ex_min
    )
    tr_max = (
        (np.datetime64(time_ranges[-1], "ns").astype(np.int64) - _EPOCH_NS) / 1e9
        if time_ranges[-1]
        else ex_max
    )
    return bool(tr_min >= ex_min and tr_max <= ex_max)


def _source_file_in_nc_log(nc_path: Path, tbl: str, source_path: Path) -> bool:
    """Check if ``/{tbl}/logFiles`` in *nc_path* has a ``fileName`` matching *source_path*.

    The log ``fileName`` format is ``{parent_name}/{stem}`` (first 255 chars).
    """
    log = storage.read_nc_log(nc_path, tbl)
    if log.sizes.get("Date0", 0) == 0:
        return False
    expected = f"{source_path.parent.name}/{source_path.stem}"[-255:]
    return bool((log["fileName"].values == expected).any())


def _load_raw_nc_if_covered(
    raw_nc: str | Path,
    tbl: str,
    cfg_in: dict,
    *,
    source_path: Path | None = None,
) -> tuple[xr.Dataset | None, dict | None] | None:
    """Load ``ds_raw`` + coefs from ``*.raw.nc`` when it covers ``time_ranges``.

    Returns ``(ds_raw, coefs_from_file)`` on success, or ``None`` when
    the fast-path cannot be taken (file missing, group absent, range not
    covered, log mismatch, or empty result).

    When *source_path* is given and the file does **not** exist on disk,
    verifies that the NC's ``/{tbl}/logFiles`` contains a ``fileName``
    entry matching the source file — prevents loading from an NC built
    from a different file with an overlapping time range.
    """
    if not policy.io():
        return None
    nc_path = Path(raw_nc)
    if not nc_path.exists():
        return None
    if not _time_ranges_in_nc(nc_path, tbl, cfg_in.get("time_ranges")):
        return None
    # When source file is absent, verify NC log provenance
    if (
        source_path is not None
        and not _source_fs_path(source_path).exists()
        and not _source_file_in_nc_log(nc_path, tbl, source_path)
    ):
        lf.debug("Raw NC log has no entry for {} — skipping fast-path", source_path.name)
        return None
    lf.debug("Raw NC covers time_ranges — loading from {}", nc_path.name)
    ds, coefs = xr_io.load_raw(path=nc_path, tbl=tbl, cfg_in=cfg_in)
    if ds is None or ds.sizes.get("time", 0) == 0:
        lf.warning("Raw NC {} group {} is empty after time filter — falling back to text", nc_path.name, tbl)
        return None
    return ds, coefs


def _trim_all_nc(cfg: dict, pcid: str, time_ranges: list) -> None:
    """Trim all NC output files (raw, noavg, all bins) to *time_ranges*.

    Operates on the same NC files that :func:`tcm.persist._process_and_persist` writes to.
    """
    tr_start = np.datetime64(time_ranges[0]) if time_ranges[0] else None
    tr_end = np.datetime64(time_ranges[-1]) if time_ranges[-1] else None
    cfg_out = cfg["out"]

    # raw NC
    if raw_nc := cfg_out.get("raw_db_path"):
        tbl = format.pcid_to_raw_name(pcid)
        storage.trim_group_to_range(raw_nc, tbl, tr_start, tr_end)

    # proc_noAvg NC
    noavg_path, avg_path, _ = _output_nc_paths(cfg_out)
    if noavg_path:
        storage.trim_group_to_range(noavg_path, pcid, tr_start, tr_end)

    # proc NC (all bins)
    if avg_path:
        for dt_bin in plan.dt_bins(cfg_out):
            bin_s = int(dt_bin.total_seconds())
            if bin_s > 0:
                storage.trim_group_to_range(avg_path, f"{pcid}bin{bin_s}s", tr_start, tr_end)


def _export_tsv_from_nc(cfg: dict, pcid: str) -> None:
    """Re-export TSV files from NC data after trim fast-path.

    Reads each processed NC group and writes TSV — used when data was trimmed
    but not reprocessed, so the in-memory ``ds_out`` is stale.
    """
    cfg_out = cfg["out"]
    text_path = cfg_out.get("text_path")
    if not text_path:
        return
    time_ranges = cfg.get("input", {}).get("time_ranges")
    text_columns = cfg_out.get("text_columns") or []
    split_period = cfg_out.get("split_period") or None
    dt_min_save = plan.dt_min_save(cfg_out)
    noavg_path, avg_path, _ = _output_nc_paths(cfg_out)

    for dt_bin in plan.dt_bins(cfg_out):
        bin_s = int(dt_bin.total_seconds())
        if dt_bin < dt_min_save:
            continue
        nc_path = avg_path if bin_s > 0 and avg_path else noavg_path
        if not nc_path:
            continue
        group = f"{pcid}bin{bin_s}s" if bin_s > 0 else pcid
        try:
            raw = xr.open_dataset(nc_path, group=group, engine=_constants.nc_engine)
        except OSError, KeyError:
            lf.debug("Trim TSV export: group {} not found in {}", group, nc_path.name)
            continue
        with raw:
            if raw.sizes.get("time", 0) == 0:
                continue
            ds_tsv = raw
            if time_ranges:
                t_ns = time_corr.to_utc(raw["time"].values).view(np.int64)
                mask = time_corr.make_range_mask(t_ns, time_corr.parse_time_ranges(time_ranges))
                if not mask.any():
                    lf.debug(
                        "Trim TSV export: group {} / {} has no samples in time_ranges",
                        group,
                        nc_path.name,
                    )
                    continue
                if not mask.all():
                    lf.debug(
                        "Trim TSV export: kept {} of {} samples for {} / {}",
                        int(mask.sum()),
                        mask.size,
                        group,
                        nc_path.name,
                    )
                    ds_tsv = raw.isel(time=mask)
            fmt = _text_date_fmt(cfg_out, bin_s)
            suffix_csv = f"bin{bin_s}s" if bin_s else ""
            # First-sample label after range filtering: old groups cannot leak a stale TSV name.
            ts = time_corr.first_time_str(ds_tsv["time"].values[0], "%y%m%d_%H%M")
            csv_name = f"{ts}{suffix_csv}@{pcid}.tsv"
            csv_out = Path(text_path) / csv_name
            xr_io.ds_to_csv(
                physical.add_vabs_vdir(ds_tsv),
                csv_out,
                split_period=split_period,
                text_date_format=fmt,
                text_columns=text_columns or None,
            )
            lf.info("Re-exported TSV {} after trim", csv_out)


__all__ = [
    "_build_filter_params_text",
    "_export_tsv_from_nc",
    "_load_raw_nc_if_covered",
    "_output_nc_paths",
    "_read_run_params",
    "_source_file_in_nc_log",
    "_source_fs_path",
    "_text_date_fmt",
    "_time_ranges_in_nc",
    "_trim_all_nc",
    "lf",
    "progress_bridge",
]
