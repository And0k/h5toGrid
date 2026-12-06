"""Processing pipeline entry point for the xr-native workflow.

:func:`run` is the canonical orchestrator: discover → generate configs → process.
:func:`run_processing` processes a single run YAML.
:func:`process_inmemory` is a standalone API for callers with an existing Dataset.
"""

from __future__ import annotations

import contextlib
import re
import statistics
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import xarray as xr
from csv_io import time_corr
from data_layout import archive_paths as dlap
from omegaconf import DictConfig, OmegaConf
from tqdm.dask import TqdmCallback
from utils import log_init

from tcm import (
    _constants,
    anchors,
    cli,
    config_yaml,
    format,
    paths,
    plan,
    policy,
    recovery,
    schema,
    stage_ctx,
)
from tcm._xr import coefs as xr_coefs
from tcm._xr import dataset, nc_utils, physical, storage
from tcm._xr import io as xr_io
from tcm.csv_load import estimate_n_chunks
from tcm.incl_calc.coefs import get_coefs_from_cfg
from tcm.states import ScanStage, Stage

try:
    from tcm_gui import progress_bridge
except ImportError:

    class DumbChain:
        """Attributes as no-op callables"""

        __slots__ = ()

        def __getattr__(self, _):
            return self

        def __call__(self, *_, **_kw):
            return None

    progress_bridge = DumbChain()  # fallback (GUI not installed)

lf = log_init.LoggingStyleAdapter(__name__)

# Shared binary extension set (single source: tcm._constants.EXT_BINARY).
_EXT_BINARY = _constants.EXT_BINARY

# Calibration-retirement rebinds ``{old_stem: normal_yaml_path}`` for the current run().
# run_processing() may be called directly, so the default is None and nothing is recorded
# outside a pipeline run.
_CALIB_REBINDS: ContextVar[dict[str, str] | None] = ContextVar("_CALIB_REBINDS", default=None)

# Collected (Burst_dt, Bursts_t) pairs from time correction during a run — consumed
# by ``run()`` to compute a robust (median) metadata update for the GUI.
_BURST_VALUES_COLLECTED: list[tuple[Any, Any]] = []
# Robust (median) burst parameters from the most recent run — consumed by the GUI.
_LAST_BURST_MEAN: tuple[Any, Any] | None = None
_LAST_FREQ_MEAN: float | None = None
_LAST_FREQ_BY_PCID: dict[str, float] = {}
_LAST_USED_FREQ_MEAN: float | None = None
_LAST_USED_FREQ_BY_PCID: dict[str, float] = {}


def _report_determined_fs(
    cfg: Mapping[str, Any],
    pcid: str,
    freq_vals: list[float],
    used_vals: list[float],
) -> None:
    """Compute and publish the probe-global robust fs (log, warnings, GUI state).

    The per-chunk grid remains locked; this value is only offered to the GUI
    ``input.fs`` cell / metadata comment or reported as a warning outside the GUI.
    """
    if not freq_vals:
        return
    global _LAST_FREQ_MEAN, _LAST_USED_FREQ_MEAN
    inp = cfg.get("input") or {}
    rounding = inp.get("fs_rounding")
    rounding = 2 if rounding is None else float(rounding)
    determined, robust, sigma = time_corr.robust_freq(freq_vals, rounding)
    if determined is None:
        return
    _LAST_FREQ_MEAN = determined
    _LAST_FREQ_BY_PCID[pcid] = determined
    used_grid = statistics.median(used_vals) if used_vals else None
    if used_grid is not None:
        _LAST_USED_FREQ_MEAN = used_grid
        _LAST_USED_FREQ_BY_PCID[pcid] = used_grid
    tol = max(3.0 * sigma, 0.01 * determined)
    if used_grid is not None and abs(used_grid - determined) > tol:
        lf.warning(
            "Determined fs={:.6g}Hz differs from the grid used in this run {:.6g}Hz by {:.3g}Hz; "
            "press Run again to re-snap with the determined fs (GUI offers input.fs; CLI: set it "
            "manually in the run YAML)",
            determined,
            used_grid,
            abs(used_grid - determined),
        )
    configured = inp.get("fs")
    if configured is not None and abs(float(configured) - determined) > tol:
        lf.warning(
            "input.fs={:.6g}Hz differs from determined {:.6g}Hz by {:.3g}Hz; "
            "this run used input.fs — update it and press Run again to re-snap",
            configured,
            determined,
            abs(float(configured) - determined),
        )
    lf.info(
        "Determined fs={:.6g}Hz from {} chunk(s) (robust mean {:.6g}±{:.2g}Hz)",
        determined,
        len(freq_vals),
        robust,
        sigma,
    )


def _source_fs_path(path: Path) -> Path:
    """Return the real filesystem path behind a source path.

    Archive composites (``…/archive.7z/inner/@i_004.TXT``) are not real files;
    their metadata (``stat``/``exists``) belongs to the archive itself.
    """
    if dlap.is_archive_composite(path):
        sp = dlap.split_archive_path(path)
        if sp is not None:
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
    except (OSError, KeyError):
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


def _source_file_in_nc_log(nc_path: Path, tbl: str, source_path: Path) -> bool:
    """Check if ``/{tbl}/logFiles`` in *nc_path* has a ``fileName`` matching *source_path*.

    The log ``fileName`` format is ``{parent_name}/{stem}`` (first 255 chars).
    """
    log = storage.read_nc_log(nc_path, tbl)
    if log.sizes.get("Date0", 0) == 0:
        return False
    expected = f"{source_path.parent.name}/{source_path.stem}"[-255:]
    return bool((log["fileName"].values == expected).any())


def _trim_all_nc(cfg: dict, pcid: str, time_ranges: list) -> None:
    """Trim all NC output files (raw, noavg, all bins) to *time_ranges*.

    Operates on the same NC files that :func:`_process_and_persist` writes to.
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
        except (OSError, KeyError):
            lf.debug("Trim TSV export: group {} not found in {}", group, nc_path.name)
            continue
        with raw:
            if raw.sizes.get("time", 0) == 0:
                continue
            ds_tsv = raw
            if time_ranges:
                t_ns = time_corr.to_utc(raw["time"].values).view(np.int64)
                mask = time_corr.make_range_mask(t_ns, time_ranges)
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


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def run(cfg: DictConfig) -> tuple[list[str], list[str], DictConfig | None, list[tuple[str, str, Any]]] | None:
    """
    Canonical pipeline: discover → generate configs → process.

    :param cfg: Hydra-composed top-level configuration (from ``@hydra.main``),
    cfg.input.path - input data path:
    - **Text ** (``.txt/.csv/.tsv``) — discovery sweep:
        1. Generate missing/stale YAML configs via :func:`config_yaml.save_config_to_yaml`.
        2. Sync ``time_ranges`` from device metadata into run YAMLs (idempotent:
        configs with existing ``input.time_ranges`` are skipped).
        3. Filter by ``input.ids``, ``yaml_path`` (YAML stem glob), and
        ``input.path`` (matches stored YAML's ``input.path`` filename).
        4. Dispatch one :func:`run_processing` per YAML via
        :func:`cli.process_loading_yaml`.
        5. Log completion summary with ok/skipped/failed counts.

    - **Binary** (``.nc/.h5``) — direct dispatch, no config sweep:
        Binary formats carry their own coefficients; skip config search/generation/sync.
        Calls :func:`run_processing` once per ``input.tables`` entry (a single
        NC/HDF5 may hold several probes). Each call pins ``tables=[tbl]`` so
        :func:`run_processing` derives the correct pcid/output group.  Use
        ``cli.call_in_raw_dir(processing.run, input={...}, yaml_path=...)`` to pass
        an explicit per-probe YAML override if needed.

    All Hydra groups (input, out, filter, program) are fully resolved — no MISSING sentinels.
    Per-probe YAMLs use ``@package _global_`` and are merged on top.

    :returns: ``(processed_pcids, failed_pcids, last_cfg, collected)`` after
    processing, or ``None`` for binary inputs.  Non-scan runs append a 5th
    element ``{old_stem: normal_yaml_path}`` with calibration rebinds; scan
    tuples keep their existing 4/5/6 shapes (``collected``, sync, bursts).  Where:
    ``collected`` is  ``[(stem, yaml_path_str, result), ...]`` — populated only when
    ``program.return_ == Return.CFG_FROM_ARGS`` (early exit before data load);
    ``result`` is the **full** per-probe config (all fields, not just non-defaults) — unlike YAMLs on disk
    which strip defaults.

    See also: :doc:`CLI </docs/project_developer_guide/CLI.md>`, :doc:`config_reference
    </docs/reference/config_reference.md>`.
    """
    if (raw_input := cfg.input.path) is None:
        raise ValueError("cfg.input.path must be provided")
    raw_input = str(raw_input)
    raw_path = Path(raw_input).expanduser()
    raw_abs = raw_path.absolute()
    raw_suffix = raw_path.suffix.lower()
    is_archive = dlap.is_archive_composite(raw_path)
    is_binary = not is_archive and raw_suffix in _EXT_BINARY
    if is_archive:
        path_in = raw_abs
        root = path_in.parent
        rel_pattern = path_in.name
        concrete_file: Path | None = path_in
        input_is_dir = False
    else:
        root, rel_pattern = paths.split_path_pattern(raw_input)
        root = root.expanduser().absolute()
        concrete_file = raw_abs if raw_path.is_file() else None
        input_is_dir = raw_path.is_dir()
        path_in = raw_abs if is_binary else (concrete_file or root)
    # Search receives the explicit tuple: root is always filesystem-only and
    # the relative pattern never goes through Path.
    search_target: Path | paths.PathPattern = path_in if is_archive else (root, rel_pattern)

    # Binary members inside archives are not supported as direct inputs.
    if is_archive and raw_suffix in _EXT_BINARY:
        raise ValueError("Binary archive members are not supported; extract them first")

    # Generation-only ``out`` overrides (GUI simplified Scan); empty for Run,
    # CLI and full mode, so omitted YAML keys keep the structured defaults.
    # ``Mapping`` guard also covers the no-GUI ``DumbChain`` fallback.
    _gen_out_raw = getattr(progress_bridge.get_runtime(), "config_gen_out", None)
    _gen_out = dict(_gen_out_raw) if isinstance(_gen_out_raw, Mapping) else {}

    # Binary: NC/HDF5 carry their own coefs — direct dispatch, but still create
    # one discoverable config per table probe so a later Scan finds them.
    if is_binary:
        try:
            config_yaml.save_config_to_yaml(cfg, [path_in], out_overrides=_gen_out)
        except Exception:
            lf.warning("Config generation for {} failed — continuing", path_in, exc_info=True)
        # One probe per table group (a single NC/HDF5 may hold several);
        # pin ``tables=[tbl]`` per call so run_processing derives correct pcid.
        tables = list(cfg.input.tables) if cfg.input.tables else []
        for tbl in tables or [""]:
            cfg_pc = OmegaConf.merge(cfg, OmegaConf.create({"input": {"tables": [tbl]}})) if tables else cfg
            run_processing(cfg_pc)
        summary = f"processed {len(tables)} table{'' if len(tables) == 1 else 's'} from {path_in.name}"
        if _rt := progress_bridge.get_runtime():
            _rt.run_summary = summary
        stage_ctx.finish(summary)
        stage_ctx.clear()
        return

    # YAML config: skip data discovery, filter to this stem.
    # When ``input.path`` ends with ``.yaml``, the stem (filename
    # without extension, or regex/glob before ``.yaml``) is used as the
    # ``yaml_path`` filter.  This replaces the removed ``input.yaml_path``
    # config field — callers pass ``input.path=<dir>/(stems).yaml`` instead.
    # Merge order: per-probe YAML wins over base_cfg — use
    # ``call_in_raw_dir(yaml_path=...)`` when kwargs must take priority.
    yaml_path: str | None = None
    if concrete_file is not None and concrete_file.suffix.lower() == ".yaml":
        yaml_path = concrete_file.stem
    elif not is_archive and raw_suffix == ".yaml":
        yaml_path = rel_pattern[:-5]
    if yaml_path is not None:
        lf.debug("input.path ends with .yaml → yaml_path filter='{}'", yaml_path)

    ids = list(cfg.input.ids) if cfg.input.ids else None
    pcids_requested = format.normalize_probes(set(ids)) if ids else {format.PROBE_WILDCARD}

    dir_raw = paths.find_dir_raw_absolute(path_in)
    # Single-anchor: one _raw per run(); trigger dir with N>1 _raw descendants raises, GUI picks one.
    lf.info("Processing trigger={} dir_raw={}", path_in, dir_raw)
    _anchors = anchors.collect_anchors(path_in, dir_raw)
    if len(_anchors) > 1:
        raise FileNotFoundError(
            f"No data: {path_in} contains {len(_anchors)} _raw anchors"
            f" — pass a single _raw path: {', '.join(map(str, _anchors))}"
        )
    lf.debug("Processing anchor={} for trigger={}", _anchors[0], path_in)
    # Explicit ``…yaml`` selection may target a retired ``-calib`` config.
    include_temporary = yaml_path is not None
    cfgs_existed, dir_cfgs = anchors.merge_existed_cfgs(_anchors, include_temporary=include_temporary)

    # Scan progress — update progress_stage so the GUI overlay shows activity.

    if _rt := progress_bridge.get_runtime():
        _rt.progress_overall.set(0, 1, ScanStage.SCAN)

    # ── Config generation (skipped when yaml_path derived from .yaml suffix) ──
    _newly_generated: set[str] = set()
    if yaml_path is None:
        # Step 1: regenerate on stale configs OR new source files missing configs.
        stale = config_yaml.find_stale_cfgs(cfgs_existed, dir_cfgs)
        regenerate = bool(stale) or not cfgs_existed
        discovered = None
        if not regenerate:
            if _rt:
                _rt.progress_stage.set(0, 3, "stage.discovering")
            try:  # lightweight: check for source files lacking config
                from tcm import csv_load

                discovered = csv_load.search_csv_files(search_target, trigger=raw_input)
                # A new source is one whose (pcid, comment) identity is not
                # already represented by an existing config.  Probe number alone
                # is not enough: a copied file such as ``@i_p5-... — копия.TXT``
                # has the same probe but a new comment and must get its own YAML.
                source_idents = {
                    format.pcid_key(Path(f).stem) for files in discovered.values() for f in files
                }
                existing_idents = {format.pcid_key(stem) for stems in cfgs_existed.values() for stem in stems}
                new_idents = source_idents - existing_idents
                new_pcids = {ident[0] for ident in new_idents}
                if new_idents and (pcids_requested == {format.PROBE_WILDCARD} or pcids_requested & new_pcids):
                    lf.info("Source files without configs: {} — will generate", new_idents)
                    regenerate = True
            except (FileNotFoundError, OSError):
                pass  # discovery fails → skip regeneration check
        if regenerate:
            if _rt:
                _rt.progress_stage.set(1, 3, "stage.generating")
            reason = (
                f"regenerating {len(stale)} stale config(s): {', '.join(stale)}"
                if stale
                else "no configs exist — generating from scratch"
                if not cfgs_existed
                else "new source files found"
            )
            lf.info("Config generation: {}", reason)
            stems_before = {stem for stems in cfgs_existed.values() for stem in stems}
            generation_paths: list[Path | paths.PathPattern] = (
                [search_target] if isinstance(search_target, tuple) and rel_pattern else [path_in]
            )
            config_yaml.save_config_to_yaml(
                cfg, generation_paths, discovered=discovered, out_overrides=_gen_out
            )
            # Refresh after generation (single anchor — picks up newly written run dir).
            cfgs_existed, dir_cfgs = anchors.merge_existed_cfgs(_anchors, include_temporary=include_temporary)
            _newly_generated = {stem for stems in cfgs_existed.values() for stem in stems} - stems_before
        # Sync time_ranges for the single anchor.
        sync_result = config_yaml.sync_yamls_devmeta_and_hydra(dir_raw.parent, dir_cfgs, cfgs_existed)
        # Stash for GUI scan path (CFG_FROM_ARGS) — picked up after process_loading_yaml.
        _sync_result = sync_result
        # Warn about orphan configs pointing to non-existing files.
        still_stale = config_yaml.find_stale_cfgs(cfgs_existed, dir_cfgs) if stale else {}
        if still_stale:
            stale_pcids = set(still_stale)
            ignored = stale_pcids - pcids_requested if pcids_requested != {format.PROBE_WILDCARD} else set()
            actionable = stale_pcids - ignored
            parts = []
            if actionable:
                stale_details = "; ".join(
                    f"{pcid}: {', '.join(f'{s}.yaml' for s in stems)}"
                    for pcid, stems in still_stale.items()
                    if pcid in actionable
                )
                parts.append(f"stale config(s): {stale_details}")
            if ignored:
                parts.append(f"not in input.ids: {ignored} — will be skipped")
            lf.warning(
                "Orphan configs (input.path points to not existing file): {} — ignored!",
                "; ".join(parts),
            )
    else:
        stale = {}
        still_stale = {}

    # Step 2: select configs to run by requested pcids.
    if pcids_requested == {format.PROBE_WILDCARD}:
        cfgs_to_run = cfgs_existed
    elif pcids_requested:
        if not_found := pcids_requested - set(cfgs_existed):
            raise ValueError(
                f"Requested probes have no configs: {not_found}. Available: {sorted(cfgs_existed)}"
            )
        cfgs_to_run = {k: v for k, v in cfgs_existed.items() if k in pcids_requested}
    else:
        cfgs_to_run = {}

    # Drop stale stems so run_processing never sees them.
    if still_stale:
        cfgs_to_run = {
            pcid: [s for s in stems if s not in still_stale.get(pcid, [])]
            for pcid, stems in cfgs_to_run.items()
        }
        cfgs_to_run = {pcid: stems for pcid, stems in cfgs_to_run.items() if stems}

    # ── Filter: yaml_path pattern ↔ YAML stem ───────────────────────────
    from tcm.csv_load import _pattern_to_regex as _ptr

    if yaml_path:
        _yp_re = re.compile(_ptr(yaml_path), re.IGNORECASE)
        # Parenthesized alternation composites (tcm_gui.worker builds
        # "(s1|s2).yaml" from literal stems) match alternatives verbatim —
        # file-name specials ("(tube)") are not regex groups; any other
        # pattern keeps its regex/glob semantics.
        _alt = yaml_path[1:-1].split("|") if yaml_path.startswith("(") and yaml_path.endswith(")") else []
        cfgs_to_run = {
            pcid: [s for s in stems if s in _alt or _yp_re.fullmatch(s) or _yp_re.fullmatch(f"{s}.yaml")]
            for pcid, stems in cfgs_to_run.items()
        }
        cfgs_to_run = {k: v for k, v in cfgs_to_run.items() if v}
        lf.debug("yaml_path filter '{}' → {} probes", yaml_path, len(cfgs_to_run))

    # ── Scope/filter: entered path ↔ stored YAML input.path ─────────────
    # Uses ruamel YAML directly — lightweight read, avoids OmegaConf.load's
    # full resolution overhead.  Skipped when yaml_path already filtered
    # by stem (``.yaml`` suffix).
    if not yaml_path:
        from data_layout.archive_paths import is_archive_composite as _is_comp
        from data_layout.archive_paths import split_archive_path as _split_comp

        def _fs_base(ip: str) -> Path:
            p = Path(ip)
            if _is_comp(p) and (sp := _split_comp(p)) is not None:
                return sp[0]
            return p

        def _under(ip: str, scope: Path) -> bool:
            try:
                b = _fs_base(ip)
                b = b if b.is_absolute() else dir_raw / b
                return b.resolve().is_relative_to(scope)
            except (ValueError, OSError):
                return False

        _ry = config_yaml._ry(write=False)
        if input_is_dir:
            # Directory trigger: keep only YAMLs whose data lives under it —
            # orphans from sibling subfolders (e.g. h5-old) stay out.
            try:
                _scope = path_in.resolve()
            except OSError:
                _scope = path_in.absolute()
            filtered = {}
            for pcid, stems in cfgs_to_run.items():
                matched = []
                for s in stems:
                    with contextlib.suppress(Exception):
                        y = _ry.load((dir_cfgs / f"{s}.yaml").open(encoding="utf-8"))
                        if (ip := (y or {}).get("input", {}).get("path", "")) and _under(ip, _scope):
                            matched.append(s)
                if matched:
                    filtered[pcid] = matched
            if filtered != cfgs_to_run:
                lf.debug("input.path scope '{}' → {} (was {})", path_in, len(filtered), len(cfgs_to_run))
            cfgs_to_run = filtered
        else:
            # Concrete file / pattern: match the relative POSIX path under root.
            from meta_finder.instruments import tcm as _fl

            def _filename_variants(name: str) -> set[str]:
                """Stored filename plus its corrected/raw counterpart spellings."""
                variants = {name}
                for prefix in ("", "@"):
                    with contextlib.suppress(Exception):
                        variants.add(_fl.mod_name(name, add_prefix=prefix)[1].name)
                return variants

            if is_archive:
                # Archive member: compare the inner filename; no directory scope.
                _ip_re = re.compile(re.escape(path_in.name), re.IGNORECASE)
                entered_key: tuple[str, str] | None = format.pcid_key(path_in.name)
                _match_root: Path | None = None
            else:
                _ip_re = re.compile(
                    _ptr(rel_pattern) if rel_pattern else re.escape(path_in.name),
                    re.IGNORECASE,
                )
                entered_key = format.pcid_key(concrete_file.name) if concrete_file is not None else None
                _match_root = root.resolve()

            def _stored_rel_variants(ip: str) -> set[str]:
                """Relative POSIX spellings of a stored input path under root."""
                if _match_root is None:
                    return set()
                p = _fs_base(ip)
                try:
                    if _is_comp(p) and (sp := _split_comp(p)) is not None:
                        archive, inner = sp
                        archive_rel = archive.resolve().relative_to(_match_root).as_posix()
                        rel = PurePosixPath(archive_rel + "/" + inner.as_posix())
                    else:
                        p = p if p.is_absolute() else dir_raw / p
                        rel = PurePosixPath(p.resolve().relative_to(_match_root).as_posix())
                except (ValueError, OSError):
                    return set()
                variants = {rel.as_posix()}
                for mod in _filename_variants(rel.name):
                    variants.add(rel.with_name(mod).as_posix())
                    # A pattern without a separator targets the filename only.
                    if "/" not in rel_pattern:
                        variants.add(mod)
                return variants

            filtered = {}
            for pcid, stems in cfgs_to_run.items():
                matched = []
                for s in stems:
                    with contextlib.suppress(Exception):
                        y = _ry.load((dir_cfgs / f"{s}.yaml").open(encoding="utf-8"))
                        ip = (y or {}).get("input", {}).get("path", "")
                        if not ip:
                            continue
                        stored_name = Path(ip).name
                        same_identity = (
                            entered_key is not None and format.pcid_key(stored_name) == entered_key
                        )
                        if same_identity or any(_ip_re.fullmatch(v) for v in _stored_rel_variants(ip)):
                            matched.append(s)
                if matched:
                    filtered[pcid] = matched
            if filtered != cfgs_to_run:
                lf.debug(
                    "input.path filter '{}' → {} probes (was {})",
                    raw_input,
                    len(filtered),
                    len(cfgs_to_run),
                )
                cfgs_to_run = filtered

    # Burst metadata is no longer written to info_devices.yaml automatically here:
    # time-correction collects per-chunk Burst_dt/Bursts_t during the run and the
    # GUI updates the tksheet metadata (marking it dirty when values differ) so the
    # YAML is persisted only on user confirmation or the next Run.  Scan
    # (CFG_FROM_ARGS) stays read-only.

    # Step 3: process each config; early-exit (CFG_FROM_ARGS) returns before data load.
    n_cfgs_total = sum(len(s) for s in cfgs_to_run.values())
    if _rt:
        _rt.progress_stage.set(0, max(n_cfgs_total, 1), "stage.composing")
    _rebinds: dict[str, str] = {}
    _token = _CALIB_REBINDS.set(_rebinds)
    # Reset frequency collection for every run (scan included), so a stale value can never be
    # appended to metadata by a scan-triggered _on_run_done.
    global _LAST_BURST_MEAN, _LAST_FREQ_MEAN, _LAST_USED_FREQ_MEAN
    _LAST_FREQ_MEAN = None
    _LAST_USED_FREQ_MEAN = None
    _LAST_FREQ_BY_PCID.clear()
    _LAST_USED_FREQ_BY_PCID.clear()
    time_corr.drain_freq_values()
    time_corr.drain_used_freq_values()
    # Reset burst collection for non-scan runs only.
    if OmegaConf.select(cfg, "program.return_") != schema.Return.CFG_FROM_ARGS:
        _BURST_VALUES_COLLECTED.clear()
        time_corr.drain_burst_values()  # drop leftovers from an aborted/previous run
        _LAST_BURST_MEAN = None
    try:
        processed_pcids, failed_pcids, last_cfg, collected = cli.process_loading_yaml(
            run_processing,
            base_cfg=cfg,
            dir_cfgs=dir_cfgs,
            cfgs=cfgs_to_run,
            n_cfgs_existed=len(cfgs_existed),
            explicit_stems=(
                {stem for stems in cfgs_to_run.values() for stem in stems} if yaml_path else None
            ),
        )
    finally:
        _CALIB_REBINDS.reset(_token)
    if _rt:
        _rt.progress_overall.set(1, 1, ScanStage.DONE)
    if OmegaConf.select(cfg, "program.return_") == schema.Return.CFG_FROM_ARGS:
        # One distinct terminal line for a completed scan: green when clean,
        # red when any config failed (log_bridge classifies it).
        # Identify failed YAML attempts (a probe that also succeeded on another
        # config is excluded entirely).  When a probe has several configs, list
        # the config stems instead of the bare probe id — pcids are only useful
        # with one config per probe.
        _failed_probes = set(failed_pcids) - set(processed_pcids)
        _cfg_counts = {p: len(s) for p, s in cfgs_to_run.items()}
        _failed_entries = [(p, s) for (p, s) in cli._FAILED_CFGS if p in _failed_probes] or [
            (p, p) for p in failed_pcids if p in _failed_probes
        ]
        scan_failed = sorted((s if _cfg_counts.get(p, 1) > 1 else p) for (p, s) in _failed_entries)
        scan_skipped = (
            sorted(pcids_requested - set(cfgs_existed)) if pcids_requested != {format.PROBE_WILDCARD} else []
        )
        scan_parts = [
            *([f"{len(collected)} config(s) collected"] if collected else []),
            *([f"{len(scan_skipped)} skipped ({', '.join(scan_skipped)})"] if scan_skipped else []),
            *([f"{len(scan_failed)} failed ({', '.join(scan_failed)})"] if scan_failed else []),
        ]
        lf.info("Scan done — {}", " | ".join(scan_parts) or "nothing collected")
        # Burst for display is lazy-filled on row-select (scan creates stubs without file reads).
        burst_map: dict[str, tuple[Any, Any]] = {}
        # Attach sync_result as 5th element and bursts as 6th for GUI scan
        sr = locals().get("_sync_result")
        if _newly_generated:
            # Mark scan-generated identities so the GUI overlays info_devices
            # endpoints on them without touching the generated YAML.
            sr = dict(sr) if isinstance(sr, dict) else {}
            for _stem in _newly_generated:
                _entry = sr.setdefault(_stem, {"status": "new", "meta_tr": None})
                _entry["newly_generated"] = True
                # Cache the generated (edge-derived) time range so the GUI can pre-check
                # edited time_ranges without re-reading the source file.
                try:
                    _yp = dir_cfgs / f"{_stem}.yaml"
                    _cfg_cur = (OmegaConf.load(_yp) if _yp.is_file() else {}) or {}
                    if _tr := (_cfg_cur.get("input", {}) or {}).get("time_ranges"):
                        _entry["edge_tr"] = list(_tr)
                except Exception:
                    lf.debug("edge_tr capture failed for {}", _stem, exc_info=True)
        if burst_map:
            if sr is not None:
                return (processed_pcids, failed_pcids, last_cfg, collected, sr, burst_map)
            return (processed_pcids, failed_pcids, last_cfg, collected, burst_map)
        return (
            (processed_pcids, failed_pcids, last_cfg, collected, sr)
            if sr is not None
            else (processed_pcids, failed_pcids, last_cfg, collected)
        )

    # Combine distinct probes. Requires HDF5/netCDF4 backend.
    distinct_pcids = list(dict.fromkeys(processed_pcids))
    if len(distinct_pcids) > 1 and last_cfg is not None and policy.io():
        if not _constants.NC4_AVAILABLE:
            lf.debug("Combine skipped — netCDF4 not available")
        else:
            # Run-level phase: detach per-config attribution so its stage_desc /
            # GuiTqdm ticks don't re-run the last config's finished bank cell.
            progress_bridge.set_cfg(None)
            if not stage_ctx.probe_id():
                # Combine is run-level; keep a probe identity so the journal
                # records its Write›Combine boundary (the tree reads it).
                stage_ctx.set_probe(distinct_pcids[-1], 1, 1, len(distinct_pcids), len(distinct_pcids))
            stage_ctx.set_stage(0, Stage.WRITE, "Combining %d probes", len(distinct_pcids))
            # Emit the combine sublevel immediately; a lazy mark would be
            # overwritten by the later terminal [# Done] boundary.
            stage_ctx.set_sublevel("combine", "Merging probe groups")
            # Logged + swallowed (burst-write precedent): a combine crash must
            # not erase the run summary — per-probe data is already persisted.
            try:
                combine_summary = _combine_probes(distinct_pcids, last_cfg, log_completion=False)
            except Exception:
                lf.exception("Combine failed")
            else:
                stage_ctx.done(combine_summary, sub=True, probe=False)
                stage_ctx.done("Write complete", sub=False, probe=False)

    lf.debug(
        "Run stats: cfgs_existed={}, cfgs_to_run={}, processed={}, failed={}, distinct={}, last_cfg={}",
        len(cfgs_existed),
        len(cfgs_to_run),
        processed_pcids,
        failed_pcids,
        distinct_pcids,
        OmegaConf.select(last_cfg, "_yaml_path") if last_cfg else None,
    )
    # Final progress: last probe's tick should have reached frac=100.
    # Log the computed value so mismatches are visible without GUI.
    if last_cfg:
        _fb = plan.dt_bins(last_cfg["out"])
        _has_tsv_f = bool(last_cfg["out"].get("text_path"))
        _n_tsv_f = sum(1 for b in _fb if b >= plan.dt_min_save(last_cfg["out"])) if _has_tsv_f else 0
        _n_nc_f = 3 + len(_fb) + _n_tsv_f  # LOAD+COEFS+PROC + NC_bins + TSV_bins
        lf.debug("Final progress plan: n_active={}, tsv_bins={}", _n_nc_f, _n_tsv_f)
    # A probe failed on one YAML but succeeded on another = success (config, not data, failed).
    # List config stems instead of bare probe ids when a probe has several configs,
    # so duplicate configs of one probe are not collapsed into a vague entry.
    _failed_probes = set(failed_pcids) - set(processed_pcids)
    _cfg_counts = {p: len(s) for p, s in cfgs_to_run.items()}
    _failed_entries = [(p, s) for (p, s) in cli._FAILED_CFGS if p in _failed_probes] or [
        (p, p) for p in failed_pcids if p in _failed_probes
    ]
    truly_failed = sorted((s if _cfg_counts.get(p, 1) > 1 else p) for (p, s) in _failed_entries)
    skipped = (
        sorted(pcids_requested - set(cfgs_existed)) if pcids_requested != {format.PROBE_WILDCARD} else []
    )
    parts = [
        *([f"{len(distinct_pcids)} probes: {', '.join(distinct_pcids)} ok"] if distinct_pcids else []),
        *([f"{len(skipped)} skipped ({', '.join(skipped)})"] if skipped else []),
        *([f"{len(truly_failed)} failed ({', '.join(truly_failed)})"] if truly_failed else []),
    ]
    if (return_ := OmegaConf.select(cfg, "program.return_", default=None)) and return_ != schema.Return.END:
        parts.append(f"return_={return_}")
    # Veusz entry-points (stub *.vsz names only; loader/drawers already exist) — opt-in per out.vsz_targets
    from tcm import vsz_gen as _vsz_gen  # lazy: keeps hot pipeline import light

    if last_cfg is not None and (
        targets := _vsz_gen.enabled_targets(OmegaConf.select(last_cfg, "out.vsz_targets"))
    ):
        _layout = paths.PathLayout.from_cfg(last_cfg.input, last_cfg.out)
        from tcm.schema import Return as _Return  # local: phase-gate on structured values, not raw strings

        (_want, _rt) = (targets, OmegaConf.select(cfg, "program.return_"))
        if _rt == _Return.SAVED_RAW:
            _want = [t for t in _want if t != "proc"]
        if OmegaConf.select(last_cfg, "out.overwrite_db") == "export":
            _want = [t for t in _want if t != "proc"]
        try:
            if _want and (
                _spans := _vsz_gen.flatten_spans(_vsz_gen.spans_from_run_yamls(dir_cfgs, cfgs_to_run))
            ):
                _written = _vsz_gen.generate(
                    _layout.proc_dir,
                    _layout.raw_dir,
                    _spans,
                    _vsz_gen.n_points_from_raw_nc(_layout.resolve("raw_db")),
                    _want,
                    distinct_pcids,
                )
                if _written:
                    lf.info("Saved vsz stubs: {}", ", ".join(str(path) for path in _written))
        except (OSError, ValueError):
            lf.exception("vsz stub generation failed")
    summary = " | ".join(parts) if parts else "nothing processed"
    if _rt := progress_bridge.get_runtime():
        _rt.run_summary = summary
    # Run-level terminal edge, after combine and summary: [# Done] {summary}
    # is the last record; the journal uses it to close the final stage.
    stage_ctx.finish(summary)
    stage_ctx.clear()
    # Non-scan runs append the calibration rebind map as the 5th element and the
    # robust (median) burst parameters as the 6th; the scan path above keeps its
    # sync/bursts shapes for GUI tab-fill.
    burst_mean = None
    try:
        from tcm import bursts as _bursts_mod

        burst_mean = _bursts_mod.robust_mean(_BURST_VALUES_COLLECTED)
    except Exception:
        lf.debug("Burst mean computation failed", exc_info=True)
    _LAST_BURST_MEAN = burst_mean
    # Non-scan runs append the calibration rebind map as the 5th element; the
    # scan path above keeps its sync/bursts shapes for GUI tab-fill.
    return processed_pcids, failed_pcids, last_cfg, collected, _rebinds


def _retire_calibration(
    cfg: Mapping[str, Any],
    calib_yaml: Path,
    src_path: Path,
    coefs: Mapping[str, Any],
    dates: Mapping[str, Any],
    changed: Mapping[str, Any],
    changed_dates: Mapping[str, Any],
    date: str | None,
) -> Path | None:
    """Persist calibrated coefs to the normal YAML, then retire the calib config.

    Returns the normal YAML path on success, ``None`` when the normal write
    failed (the calibration config and its ``input.calib`` are kept for retry).
    """
    calib_yaml = Path(calib_yaml)
    dir_cfgs = calib_yaml.parent
    created = not config_yaml.find_normal_cfgs(dir_cfgs, src_path, calib_yaml.stem, exclude=calib_yaml)
    retired = calib_yaml
    try:
        if created:
            # Move the trigger-carrying config aside so generation sees no
            # normal identity, then rebuild the normal config from data edges.
            retired = config_yaml.retire_calib_file(calib_yaml)
            gen_cfg = dict(cfg)
            gen_cfg["input"] = dict(gen_cfg.get("input") or {})
            gen_cfg["input"].pop("calib", None)  # normal config must stay trigger-free
            config_yaml.save_config_to_yaml(gen_cfg, [src_path])
        normal = config_yaml.find_normal_cfgs(dir_cfgs, src_path, calib_yaml.stem, exclude=retired)
        if not normal:
            raise FileNotFoundError(f"No normal config for {src_path}")
        # A freshly generated normal config needs the full coef set; an existing
        # one only the calibration changes.
        payload, date_payload = (coefs, dates) if created else (changed, changed_dates)
        for normal_path in normal:
            config_yaml.update_coefs_in_run_yaml(
                normal_path,
                dict(payload),
                dates=date_payload,
                date=date,
                consume_calib=False,
                newly_generated=created,
            )
        # One-shot triggers are consumed only after the normal config is safely written.
        if not created:
            retired = config_yaml.retire_calib_file(calib_yaml)
        config_yaml.update_coefs_in_run_yaml(retired, {}, consume_calib=True)
        lf.info(
            "Calibration config {} retired as {}; coefs written to {}",
            calib_yaml.name,
            retired.name,
            ", ".join(path.name for path in normal),
        )
        return normal[0]
    except Exception:
        lf.warning(
            "Calibration retirement failed for {} — keeping input.calib for retry",
            calib_yaml.name,
            exc_info=True,
        )
        # Restore the original name only when no normal config was created.
        if retired != calib_yaml and not config_yaml.find_normal_cfgs(dir_cfgs, src_path, calib_yaml.stem):
            with contextlib.suppress(OSError):
                if retired.exists() and not calib_yaml.exists():
                    retired.rename(calib_yaml)
        return None


# ---------------------------------------------------------------------------
# Single-file processing
# ---------------------------------------------------------------------------


def run_processing(cfg: DictConfig):
    """Process one run YAML — single file or batch.

    Derives probe identity from ``input.path`` filename (text CSV) or, for
    binary inputs (NC/HDF5), from ``input.tables[0]`` (explicit table group
    pinned per call by :func:`run`).
    Resolves coefs: ``input.coefs.path`` → ``input.coefs`` (highest priority).
    Resolves output paths via :class:`paths.PathLayout`.
    Streams chunks, applies physical conversion + binning, persists (NC + CSV).

    Returns the merged ``DictConfig`` for early-exit modes; ``None`` for
    normal processing.
    """
    src_path = Path(cfg.input.path)
    is_archive = dlap.is_archive_composite(src_path)
    if is_archive and src_path.suffix.lower() in _EXT_BINARY:
        raise ValueError("Binary archive members are not supported; extract them first")
    if not is_archive and src_path.suffix.lower() in _EXT_BINARY and (tables := list(cfg.input.tables or [])):
        # Binary: pcid ← explicit table name (e.g. "incl_p05" → "i_p05").
        # Fall back to path-stem inference when tables is only the default
        # glob ["incl*"] — avoids pcid='*' in output groups.
        if tables == ["incl*"]:
            pcid = format.to_pcid_from_name(format.stem_to_pcid(src_path.stem))
            tbl = format.pcid_to_raw_name(pcid)
        else:
            pcid = format.to_pcid_from_name(tables[0])
            tbl = tables[0]
    else:
        # Text: pcid ← path stem (1 CSV file = 1 probe)
        pcid = format.to_pcid_from_name(format.stem_to_pcid(src_path.stem))
        tbl = format.pcid_to_raw_name(pcid)

    lf.debug("Loading {} data for processing...", pcid)
    # Set per-config progress base (injected by process_loading_yaml).
    # Extract early for logging context — before main_init for minimal latency.
    _stem_idx = cfg.get("_stem_idx") or 0
    _n_cfgs = cfg.get("_n_cfgs") or 0
    if _stem_idx and _n_cfgs:
        stage_ctx.set_probe(pcid, stem_idx=_stem_idx, n_cfgs_total=_n_cfgs)
    cfg = cli.main_init(cfg)
    # Early-exit: main_init returns DictConfig before ini2dict; propagate upstream.
    if not isinstance(cfg, dict):
        return cfg
    cfg_in = cfg["input"]  # already type-converted plain dict after main_init

    # Active stage plan for upper-bar ticks (NC only if io().h5; TSV if text_path).
    # Each active stage gets an equal slice of the 100-unit per-probe scale.
    # NC ticks fire for every bin (incl. noAvg); TSV only for bins ≥ dt_min_save
    # (noAvg at dt_bin=0 is skipped when dt_min_save=1s) — count matches actual ticks.
    _plan = plan.resolve(cfg)
    _n_bins = _plan.n_bins
    _has_nc = _plan.has_nc
    _has_tsv = _plan.has_tsv
    _min_save_ts = _plan.min_save
    _n_tsv_bins = _plan.n_tsv_bins
    _stages = list(_plan.tick_stages)
    _n_active = len(_stages)
    stage_ctx.set_stage_plan(_n_active, _stages)
    lf.debug(
        "Stage plan: n_active={}, bins={}, nc={}, tsv={}, min_save_ts={}",
        _n_active,
        _n_bins,
        _has_nc,
        _n_tsv_bins,
        _min_save_ts,
    )

    # Load begins — boundary record carries the full data source path for the
    # stage tree's file icons (journal readers must not re-derive it).
    _src = cfg_in.get("path", "")
    _src_path = Path(str(_src)) if _src else src_path
    if not _src_path.is_absolute() and (raw_db := cfg["out"].get("raw_db_path")):
        _src_path = Path(raw_db).parent / _src_path
    stage_ctx.set_stage(1, Stage.LOAD, "Loading %s", _src_path.resolve() if _src else pcid)

    # Estimate chunk count for intra-Load progress (cheap: samples first 1 MB per file).
    _n_load_chunks = 0
    if src_path.suffix.lower() not in _EXT_BINARY:
        _bs = cfg_in.get("blocksize", 500_000)
        _sk = cfg_in.get("skiprows", 0)
        if cfg.get("files"):
            _n_load_chunks = sum(estimate_n_chunks(Path(f["path"]), _bs, _sk) for f in cfg["files"])
        else:
            _n_load_chunks = estimate_n_chunks(src_path, _bs, _sk)
        stage_ctx.set_work(_n_load_chunks)

    # Batch mode (cfg.files exists): iterate and concatenate.
    # Single-file mode: try the raw NC fast-path first for text sources; if
    # *.raw.nc already covers time_ranges, skip text parsing entirely.
    def _load() -> tuple[xr.Dataset | None, dict[str, Any] | None, bool]:
        """Load raw data; the flag marks the raw-NC fast-path for Phase 4 skip."""
        if cfg.get("files"):
            return (*_load_batch(cfg, pcid), False)
        if (
            src_path.suffix.lower() not in _EXT_BINARY
            and (raw_nc := cfg["out"].get("raw_db_path"))
            and (fast_path := _load_raw_nc_if_covered(raw_nc, tbl, cfg_in, source_path=src_path)) is not None
        ):
            return (*fast_path, True)
        return (*xr_io.load_raw(tbl=tbl, text_type=pcid[:1] if pcid else "i", cfg_in=cfg_in), False)

    ds_raw, coefs_from_file, _loaded_from_raw_nc = recovery.retry_recoverable(
        _load,
        label=f"Loading {pcid}",
        log=lf,
        before_retry=lambda: stage_ctx.set_work(_n_load_chunks),
    )
    stage_ctx.finalize_work()  # estimated chunk count → actual
    stage_ctx.tick()  # load done
    # The load boundary owns the data-source statistics; load_raw itself stays silent.
    _loaded_path = Path(
        cfg["out"].get("raw_db_path") or _src if _loaded_from_raw_nc else _src or src_path
    ).resolve()
    if ds_raw is not None and (n_rows := ds_raw.sizes.get("time", 0)) and not cfg.get("files"):
        if _loaded_from_raw_nc:
            stage_ctx.done(
                "%s → %s: *%s %d vars, %d rows; text read and raw save skipped (raw NC covers time_ranges)",
                _src_path.resolve() if _src else src_path,
                _loaded_path,
                _loaded_path.suffix.lower(),
                len(ds_raw.data_vars),
                n_rows,
                sub=False,
            )
        else:
            stage_ctx.done(
                "%s: *%s %d vars, %d rows",
                _loaded_path,
                _loaded_path.suffix.lower(),
                len(ds_raw.data_vars),
                n_rows,
                sub=False,
            )
    else:  # batch/no-data: no single source file to describe
        stage_ctx.done("Loaded %s", pcid, sub=False)
    # Collect per-chunk burst params gathered during time correction for a robust
    # metadata update after the run (GUI).  Binary inputs never run time_corr.
    _BURST_VALUES_COLLECTED.extend(time_corr.drain_burst_values())

    _report_determined_fs(
        cfg,
        pcid,
        time_corr.drain_freq_values(),
        time_corr.drain_used_freq_values(),
    )

    # Inverted-ranges fallback report: main_init dropped start > end pairs and
    # loaded the full file — surface actual data bounds next to the bad filter.
    if (
        (dropped := cfg.get("_dropped_time_ranges"))
        and ds_raw is not None
        and ds_raw.sizes.get("time", 0)
        and "time" in ds_raw
    ):
        t_vals = ds_raw["time"].values
        lf.warning(
            "Inverted time_ranges {} ignored for {} — full-file data range {} → {}",
            dropped,
            pcid,
            t_vals.min(),
            t_vals.max(),
        )

    # Fail fast if no data was loaded (e.g., all filtered out by time_ranges)
    if ds_raw is None or ds_raw.sizes.get("time", 0) == 0:
        lf.error("No data loaded for {} — processing aborted", pcid)
        raise FileNotFoundError(f"No data loaded for {pcid} (all filtered out or file empty)")

    # Coefs: input.coefs.path (file) → input.coefs (run YAML override wins)
    stage_ctx.set_stage(2, Stage.COEFS)
    coefs = get_coefs_from_cfg(cfg_in, pcid)
    if coefs_from_file:
        coefs = {**coefs, **{k: v for k, v in coefs_from_file.items() if v is not None}}
        lf.debug("Merged coefs from data file: {} extra keys", len(coefs_from_file))

    # ── Phase 1b: extract coefs from .raw.h5 if .raw.nc absent (HDF5 auto-migrate)
    if (raw_nc_path := cfg["out"].get("raw_db_path")) and policy.io():
        raw_nc_path = Path(raw_nc_path)
        # Collapse existence checks: both must hold before importing the HDF5 coefs loader.
        if (
            not raw_nc_path.exists()
            and (h5_path := raw_nc_path.with_suffix("").with_suffix(".raw.h5")).exists()
        ):
            from tcm.incl_calc.coefs import load_coefs

            if h5_coefs := load_coefs(h5_path, tbl):
                coefs = {**h5_coefs, **{k: v for k, v in coefs.items() if v is not None}}
                lf.info("Auto-migrate: extracted coefs from {}", h5_path)

    # Prepare coefs: zeroing rotation, azimuth correction
    lf.debug("Preparing coefs for {}...", pcid)

    calib = cfg_in.get("calib") or {}  # kwargs mirror ConfigInCalib_InclProc fields
    # One-shot triggers are consumed by the retirement step, not by the plain
    # coef writes below (a failed normal-YAML write must keep them for retry).
    calib_active = config_yaml.calib_is_active(cfg)
    stage_ctx.set_sublevel("prepare")
    coefs_merged, coef_zeroing_matrix, dates, msg = xr_coefs.prepare_coefs(
        coefs,
        ds_raw,
        **{k: v for k, v in calib.items() if v},
    )
    lf.info("Coefs prepared for {}: {}", pcid, msg or "no zeroing/azimuth adjustments")
    stage_ctx.tick()  # coefs done

    # Compute run params text once — used by incremental skip, trim fast-path,
    # and passed to _process_and_persist for storage attrs.
    cfg_filter = cfg.get("filter") or {}
    run_params_text = _build_filter_params_text(cfg_in, cfg_filter, coefs=coefs_merged)
    overwrite_db = cfg["out"].get("overwrite_db")

    # ── Phase 3: Save coefs
    # Two triggers: (a) coefs changed (zeroing/azimuth), (b) raw NC being created for the first time.
    # NC sources: always write back changed coefs to source file.
    # CSV/HDF5 sources: write all coefs on first creation, or changed coefs on re-run.
    # YAML is ALWAYS updated when yaml_path exists and coefs changed (not just noh5 fallback).
    changed_coefs = {k for k, v in dates.items() if v is True}
    changed_payload = {k: coefs_merged[k] for k in changed_coefs}
    changed_dates = (
        config_yaml.stamp_coef_dates({k: dates[k] for k in changed_coefs}) if changed_coefs else {}
    )
    yaml_path = cfg.get("_yaml_path")
    stage_ctx.set_sublevel("save")
    lf.debug(
        "Coef write decision for {}: changed={} yaml_path={} binary_src={} has_raw_db={} from_raw_nc={}",
        pcid,
        sorted(changed_coefs),
        yaml_path,
        src_path.suffix.lower() in _EXT_BINARY,
        bool(cfg["out"].get("raw_db_path")),
        _loaded_from_raw_nc,
    )
    if changed_coefs:
        # Timestamp the changed entries in place; dates may alias coefs_merged["dates"].
        # The overall date is the latest ISO timestamp, mirroring GUI manual-edit behavior.
        dates.update(changed_dates)
        prior_dates = [str(v) for v in dates.values() if isinstance(v, str) and v]
        if isinstance(previous_date := coefs_merged.get("date"), str) and previous_date:
            prior_dates.append(previous_date)
        coefs_merged["date"] = max(prior_dates) if prior_dates else next(iter(changed_dates.values()))
    coefs_to_write: dict | None = None  # filled only when write is needed
    yaml_written = False  # track whether YAML was the primary write target

    if src_path.suffix.lower() in _EXT_BINARY:
        if changed_coefs and policy.io():
            # Release xr's read-only netCDF4/HDF5 file handle before h5py opens in
            # append mode.  Only materialise when coefs actually changed — avoids
            # unnecessary memory pressure on large files.
            if ds_raw is not None:
                ds_raw.load()
                ds_raw.close()
            try:
                xr_coefs.save_coefs_to_nc(src_path, tbl, coefs_merged, pcid=pcid, dates=dates)
                lf.info("Overwrote coefs {} in {}", sorted(changed_coefs), src_path.name)
            except OSError:
                lf.warning(
                    "Could not write coefs to {} (file locked) — coefficients may "
                    "be stale; close other readers and re-run",
                    src_path.name,
                )
        elif changed_coefs and yaml_path:
            config_yaml.update_coefs_in_run_yaml(
                yaml_path,
                changed_payload,
                dates=changed_dates,
                date=coefs_merged.get("date"),
                consume_calib=not calib_active,
            )
            yaml_written = True
        elif changed_coefs:
            lf.warning("Coefs changed ({}) but no write target available", sorted(changed_coefs))
        else:
            lf.debug("Coefs unchanged for {} — skipping write", pcid)
    elif policy.io() and (raw_nc := cfg["out"].get("raw_db_path")):
        # CSV source + H5: write coefs to raw_db_path.
        # Multiple probes may share one *.raw.nc — each needs its own
        # /{tbl}/coef/ group.  save_coefs_to_nc (called AFTER Phase 4)
        # is idempotent: h5copy_coef handles both create and overwrite.
        if _loaded_from_raw_nc:
            # Autoload fast-path: coefs group already exists in NC —
            # only overwrite when prepare_coefs detected a difference.
            if changed_coefs:
                coefs_to_write = coefs_merged
            else:
                lf.debug("Coefs unchanged for {} — skipping write", pcid)
        else:
            # CSV text → NC: always write (group may not exist yet).
            coefs_to_write = coefs_merged
    elif yaml_path and changed_coefs:
        # noh5 fallback: write only changed coefs to run YAML
        config_yaml.update_coefs_in_run_yaml(
            yaml_path,
            changed_payload,
            dates=changed_dates,
            date=coefs_merged.get("date"),
            consume_calib=not calib_active,
        )
        yaml_written = True
    elif changed_coefs:
        lf.warning("Coefs changed ({}) but no write target available", sorted(changed_coefs))
    else:
        lf.debug("Coefs unchanged for {} — skipping write", pcid)

    # Always mirror changed coefs to YAML when available (keeps config readable).
    # Skip if YAML was already the primary write target above.
    if changed_coefs and yaml_path and not yaml_written:
        config_yaml.update_coefs_in_run_yaml(
            yaml_path,
            changed_payload,
            dates=changed_dates,
            date=coefs_merged.get("date"),
            consume_calib=not calib_active,
        )

    # ── Calibration retirement: normal YAML first, then one-shot triggers ──
    if calib_active and yaml_path:
        _normal = _retire_calibration(
            cfg,
            Path(yaml_path),
            src_path,
            coefs_merged,
            dates,
            changed_payload,
            changed_dates,
            coefs_merged.get("date"),
        )
        if _normal is not None and (bus := _CALIB_REBINDS.get()) is not None:
            bus[Path(yaml_path).stem] = str(_normal)

    # ── Phase 4: Save raw data (skip for NC sources — data already there,
    #   or when loaded from *.raw.nc fast-path — covers time_ranges already)
    _raw_skip_reason = ""
    if src_path.suffix.lower() not in _EXT_BINARY and ds_raw is not None and not _loaded_from_raw_nc:
        raw_nc_path = cfg["out"].get("raw_db_path")
        if raw_nc_path:
            # Release xarray read handle so h5py can open the same file.
            # On Windows, HDF5 uses mandatory locking — any open handle
            # (even read-only) blocks new opens (read or write).
            if ds_raw is not None:
                ds_raw.load()
                ds_raw.close()
            # fileName convention (no tables dependency):
            file_meta = {
                "fileName": f"{src_path.parent.name}/{src_path.stem}"[-255:],
                # Naive local mtime mirrors tcm.h5.file_name_and_time_to_record; storage
                # comparisons rely on the same naive convention — UTC would shift records.
                "fileChangeTime": datetime.fromtimestamp(_source_fs_path(src_path).stat().st_mtime),
            }
            _raw_skip_reason = storage.nc_incremental_update(ds_raw, Path(raw_nc_path), tbl, file_meta)

    # Write coefs after data (raw NC may have been created by Phase 4)
    if coefs_to_write is not None and (raw_nc := cfg["out"].get("raw_db_path")):
        if _loaded_from_raw_nc and ds_raw is not None:
            # Autoload fast-path with changed coefs: ds_raw still holds a
            # netCDF4 read handle on the same NC file.  close() releases the
            # file lock without materialising all data into memory (unlike
            # load()+close()).  save_coefs_to_nc writes via h5py, then we
            # reopen from the same file for _process_and_persist.
            ds_raw.close()
        xr_coefs.save_coefs_to_nc(Path(raw_nc), tbl, coefs_to_write, pcid=pcid, dates=dates)
        # save_coefs_to_nc logs "Coefs saved to ..."
        if _loaded_from_raw_nc:
            # Reopen after h5py released its handle — restores lazy access
            # for _process_and_persist without full materialisation.
            ds_raw, _ = xr_io.load_raw(path=Path(raw_nc), tbl=tbl, cfg_in=cfg_in)

    stage_ctx.done("Coefs ready for %s", pcid, sub=False)

    # Helper: fire remaining ticks (PROC + NC×n_bins + TSV×n_tsv_bins) for
    # fast-paths that skip _process_and_persist — keeps progress at 100%.
    def _fire_remaining_ticks() -> None:
        stage_ctx.tick(Stage.PROC)
        if _has_nc:
            for _ in range(_n_bins):
                stage_ctx.tick(Stage.NC)
        if _has_tsv:
            for _ in range(_n_tsv_bins):
                stage_ctx.tick(Stage.TSV)

    # Phase-stopping: stop after coefs saved or raw data saved (before processing).
    if (return_ := cfg["program"]["return_"]) in (schema.Return.SAVED_COEFS, schema.Return.SAVED_RAW):
        lf.info("return_={} — stopping {} now", return_, pcid)
        _fire_remaining_ticks()
        stage_ctx.done("Stopped early: %s", return_, sub=False)
        return

    # ── overwrite_db mode dispatch (export-only / trim / splice or extend)
    raw_nc_dispatch = cfg["out"].get("raw_db_path")
    tr_dispatch = cfg_in.get("time_ranges")

    if overwrite_db == "export":
        # Export-only: block all NC writes, just export TSV from existing data
        if raw_nc_dispatch:
            _export_tsv_from_nc(cfg, pcid)
            lf.info("Export-only (overwrite_db=export) TSV for {}", pcid)
        _fire_remaining_ticks()
        return

    if overwrite_db == "trim":
        if tr_dispatch and raw_nc_dispatch and _time_ranges_in_nc(raw_nc_dispatch, tbl, tr_dispatch):
            _trim_all_nc(cfg, pcid, tr_dispatch)
            _export_tsv_from_nc(cfg, pcid)
            lf.info("Trimmed {} to time_ranges (overwrite_db=trim)", pcid)
            _fire_remaining_ticks()
            return  # no reprocess
        if not tr_dispatch:
            lf.warning("overwrite_db=trim but no time_ranges — skipping {}", pcid)
            _fire_remaining_ticks()
            return
        # time_ranges extends existing → fall through to _process_and_persist (append new data)

    # overwrite_db == "splice" or None → fall through to _process_and_persist

    # ── tick adapter for _process_and_persist (PROC, NC×n_bins, TSV×n_bins).
    # Chunks are 1-based pass numbers supplied by the caller (not bin indexes).
    def _tick(stage: Stage, chunk: int | None = None, chunk_total: int | None = None) -> None:
        stage_ctx.tick(stage, chunk=chunk, chunk_total=chunk_total)

    def _reset_proc_progress() -> None:
        """Restart tick progress before reprocessing after an IO retry."""
        stage_ctx.reset_progress()
        stage_ctx.set_stage_plan(_n_active, _stages)
        stage_ctx.set_stage(3, Stage.PROC)

    saved_paths: list[str] = []
    skipped_reasons: list[str] = []

    def _process() -> None:
        _process_and_persist(
            ds_raw,
            coefs_merged,
            cfg,
            pcid,
            coef_zeroing_matrix=coef_zeroing_matrix,
            tick=_tick,
            has_nc=_has_nc,
            has_tsv=_has_tsv,
            run_params_text=run_params_text,
            overwrite_db=overwrite_db,
            saved_paths=saved_paths,
            skipped_reasons=skipped_reasons,
        )

    # Processing begins — start decoration at DEBUG (result INFO from _process_and_persist follows)
    stage_ctx.set_stage(3, Stage.PROC)
    lf.debug("Processing {:s} ({:d} bins)...", pcid, _n_bins)
    recovery.retry_recoverable(
        _process,
        label=f"Processing {pcid}",
        log=lf,
        before_retry=_reset_proc_progress,
    )
    write_closed = stage_ctx.snapshot()[6] == Stage.WRITE
    if write_closed:
        counts = f"{_n_bins} NC" if _has_nc else ""
        if _has_tsv:
            counts = f"{counts}, {_n_tsv_bins} TSV" if counts else f"{_n_tsv_bins} TSV"
        saved = ", ".join(dict.fromkeys(saved_paths))
        skipped = ", ".join(dict.fromkeys(skipped_reasons))
        parts = [
            f"{label}: {value}"
            for label, value in (("saved", saved), ("skipped", skipped), ("raw", _raw_skip_reason))
            if value
        ]
        detail = f" ({counts} bins)" if counts else ""
        detail += f"; {'; '.join(parts)}" if parts else ""
        stage_ctx.done(f"{'Persisted' if saved else 'No new output for'} %s%s", pcid, detail, sub=False)


def _load_batch(cfg: dict[str, dict[str, Any]], pcid: str) -> tuple[xr.Dataset | None, dict[str, Any] | None]:
    """Iterate ``cfg.files``, load each, concatenate progressively to limit peak memory."""

    ds_raw = None
    for file_cfg in cfg["files"]:
        src_path = Path(file_cfg["path"])
        if not _source_fs_path(src_path).is_file():
            lf.warning("Batch file {} does not exist — skipping", src_path)
            continue

        for ds_chunk, _meta in dataset.open_csv_chunks(
            src_path,
            text_type=pcid[:1] if pcid else "i",
            cfg_in=cfg["input"],
        ):
            ds_raw = ds_chunk if ds_raw is None else xr.concat([ds_raw, ds_chunk], dim="time")
            stage_ctx.advance()

    if ds_raw is None:
        lf.warning("No data loaded for batch {} — skipping", pcid)
        return None, None

    stage_ctx.set_sublevel("merge", "Merged %d batch file(s)", len(cfg["files"]))
    coefs = get_coefs_from_cfg(cfg["input"], pcid)
    return ds_raw, coefs


def _process_and_persist(
    ds_raw,
    coefs: Mapping[str, Any],
    cfg: Mapping[str, Mapping[str, Any]],
    pcid: str,
    *,
    coef_zeroing_matrix: np.ndarray | None = None,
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

    cfg_in = cfg["input"]
    cfg_out = cfg["out"]
    cfg_filter = cfg.get("filter") or {}
    dt_bins = plan.dt_bins(cfg_out)

    # M shorthand → Mx/My/Mz expansion in process-stage NaN-out dicts (shared helper)
    if cfg_filter:
        cli.sugar_expand_m(cfg_filter)

    # Build run_params text when not precomputed by caller (process_inmemory compat)
    if run_params_text is None:
        run_params_text = _build_filter_params_text(cfg_in, cfg_filter, coefs=coefs)

    results = physical.process(
        ds_raw,
        coefs=coefs,
        coef_zeroing_matrix=coef_zeroing_matrix,
        cfg_filter=cfg_filter,
        dt_bins=dt_bins,
        pcid=pcid,
        dt_min_binning_proc=(
            v
            if isinstance(v := cfg_in.get("dt_min_binning_proc"), timedelta)
            else timedelta(seconds=int(v or 2))
        ),
    )
    if tick:
        tick(Stage.PROC)  # process done
    stage_ctx.done("Processed %s (%d bins)", pcid, len(dt_bins), sub=False)

    text_path = cfg_out.get("text_path")
    dt_min_save = plan.dt_min_save(cfg_out)
    split_period = cfg_out.get("split_period") or None
    text_columns = cfg_out.get("text_columns") or []

    # Resolve shared output files once
    noavg_path, avg_path, _combined_path = _output_nc_paths(cfg_out)
    return_ = cfg["program"]["return_"]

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
                if return_ == schema.Return.SAVED_NOAVG:
                    lf.info("return_={} — stopping after noAvg save for {}", return_, pcid)
                    return
            elif bin_s > 0 and avg_path:
                _store_incremental(ds_out, avg_path, f"{pcid}bin{bin_s}s")
            else:
                # Fallback: no PathLayout resolved paths
                out_dir = Path(cfg_out.get("dir", "./out"))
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
                    tick(Stage.TSV, tsv_i, n_tsv_bins)
                # Shorten date format for integer-second bins (strip .%f)
                fmt = _text_date_fmt(cfg_out, bin_s)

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

                if not cfg_out.get("b_overwrite_text", True) and csv_out.exists():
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
    if return_ == schema.Return.SAVED_ALL:
        lf.info("return_={} — stopping after all NC saves for {}", return_, pcid)
        return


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

    cfg_out = cfg["out"]
    _noavg_path, avg_path, combined_path = _output_nc_paths(cfg_out)
    if not combined_path:
        return _skip("Combine skipped — out.db_path not configured")
    # noAvg (bin 0) is per-probe only — combine needs ≥1 positive bin
    if not (dt_bins := [dt for dt in plan.dt_bins(cfg_out) if dt > timedelta(0)]):
        return _skip("Combine skipped — no positive out.dt_bins (noAvg is per-probe only)")
    if not (avg_path and avg_path.exists()):
        return _skip(
            f"Combine skipped — avg file {avg_path.name if avg_path else '(out.avg_db_path unset)'} not found"
        )

    text_path = cfg_out.get("text_path")
    text_columns = cfg_out.get("text_columns") or []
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
        dt_min_save = plan.dt_min_save(cfg_out)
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

            # First-sample label via to_utc (see same pattern in _process_and_persist).
            ts = time_corr.first_time_str(ds_combined["time"].values[0], "%y%m%d_%H%M")
            csv_name = f"{ts}bin{bin_s}s@{joined}.tsv"
            csv_out = Path(text_path) / csv_name
            # Combined TSV: exclude Vabs/Vdir/inclination (never saved to combined)
            _drop_combined = [v for v in ("Vabs", "Vdir", "inclination") if v in ds_combined]
            xr_io.ds_to_csv(
                ds_combined.drop_vars(_drop_combined) if _drop_combined else ds_combined,
                csv_out,
                text_date_format=_text_date_fmt(cfg_out, bin_s),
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


# ---------------------------------------------------------------------------
# Standalone in-memory API
# ---------------------------------------------------------------------------


def process_inmemory(
    ds: xr.Dataset,
    coefs: dict,
    *,
    coef_zeroing_matrix: np.ndarray | None = None,
    dt_bins: list[timedelta] | None = None,
    out_path: Path | None = None,
    out_csv_path: Path | None = None,
    split_period: str | None = None,
) -> list[xr.Dataset]:
    """Process a single Dataset in-memory and optionally persist.

    Pass-through to :func:`_xr.physical.process` with optional persistence.
    Kept for callers/tests that already have a Dataset in hand; the main
    pipeline entry point is :func:`run`.
    """

    if dt_bins is None:
        dt_bins = [timedelta(0)]

    results = physical.process(ds, coefs=coefs, coef_zeroing_matrix=coef_zeroing_matrix, dt_bins=dt_bins)

    for ds_out, dt_bin in zip(results, dt_bins):
        if ds_out is None:
            continue
        ds_out = storage._drop_aux(ds_out)  # Battery/TempP live in raw.nc only
        bin_s = int(dt_bin.total_seconds())
        lf.info(
            "Bin {}s: {} time steps, {} vars",
            bin_s,
            ds_out.sizes.get("time", 0),
            len(ds_out.data_vars),
        )
        if out_path is not None:
            nc_path = out_path.with_stem(f"{out_path.stem}_bin{bin_s}s") if bin_s else out_path
            storage.store_processed(ds_out, nc_path)
        if out_csv_path is not None:
            suffix = f"_bin{bin_s}s" if bin_s else ""
            csv_path = out_csv_path.with_stem(f"{out_csv_path.stem}{suffix}")
            xr_io.ds_to_csv(physical.add_vabs_vdir(ds_out), csv_path, split_period=split_period)

    return [r for r in results if r is not None]


def _persist_fs_to_yaml(cfg: Mapping[str, Any], fs: float, yaml_path: str | Path | None) -> bool:
    """Persist a determined sampling frequency to a run YAML when possible.

    ``yaml_path`` overrides the active run YAML carried by ``cfg["_yaml_path"]``.
    Returns ``False`` when no target exists or the write is a no-op.
    """
    yaml_path = yaml_path or (cfg.get("_yaml_path") if hasattr(cfg, "get") else None)
    if not yaml_path:
        return False
    try:
        return config_yaml.update_run_yaml(Path(yaml_path), {"input": {"fs": fs}})
    except Exception:
        lf.debug("Could not persist fs to {}", yaml_path, exc_info=True)
        return False
