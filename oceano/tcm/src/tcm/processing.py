"""Processing pipeline entry point for the xr-native workflow.

:func:`run` is the canonical orchestrator: discover → generate configs → process.
:func:`run_processing` processes a single run YAML.
:func:`process_inmemory` is a standalone API for callers with an existing Dataset.
"""

from __future__ import annotations

import contextlib
import re
import statistics
from collections.abc import Mapping
from contextvars import ContextVar
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import xarray as xr
from csv_io import time_corr
from data_layout import archive_paths as layout_ap
from meta_finder import utils_sys
from omegaconf import DictConfig, OmegaConf
from utils import errors, log_init
from utils import paths as upaths

import tcm.scan_probe
from tcm import (
    _constants,
    anchors,
    cli,
    config,
    config_migrate,
    config_yaml,
    format,
    input_diagnosis,
    paths,
    plan,
    policy,
    recovery,
    stage_ctx,
    to_omegaconf,
)
from tcm._proc_common import (
    _build_filter_params_text,
    _export_tsv_from_nc,
    _load_raw_nc_if_covered,
    _output_nc_paths,
    _read_run_params,
    _source_file_in_nc_log,
    _source_fs_path,
    _text_date_fmt,
    _time_ranges_in_nc,
    _trim_all_nc,
    progress_bridge,
)
from tcm._xr import coefs as xr_coefs
from tcm._xr import dataset, physical, storage
from tcm._xr import io as xr_io
from tcm.calib_retire import _retire_calibration
from tcm.combine import _combine_probes, _combined_group_is_current, _merge_groups_to_combined
from tcm.csv_load import estimate_n_chunks
from tcm.incl_calc.coefs import get_coefs_from_cfg
from tcm.persist import _process_and_persist
from tcm.states import ScanStage, Stage
from tcm.to_omegaconf import select_path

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
    tc = select_path(cfg, "raw.time_correction") or {}
    rounding = tc.get("fs_rounding")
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
            "press Run again to re-snap with the determined fs (GUI offers raw.time_correction.fs; "
            "CLI: set it manually in the run YAML)",
            determined,
            used_grid,
            abs(used_grid - determined),
        )
    configured = tc.get("fs")
    if configured is not None and abs(float(configured) - determined) > tol:
        lf.warning(
            "raw.time_correction.fs={:.6g}Hz differs from determined {:.6g}Hz by {:.3g}Hz; "
            "this run used raw.time_correction.fs — update it and press Run again to re-snap",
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


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def run(cfg: DictConfig) -> tuple[list[str], list[str], DictConfig | None, list[tuple[str, str, Any]]] | None:
    """
    Canonical pipeline: discover → generate configs → process.

    :param cfg: Hydra-composed top-level configuration (from ``@hydra.main``),
    cfg.raw.path - input data path:
    - **Text ** (``.txt/.csv/.tsv``) — discovery sweep:
        1. Generate missing/stale YAML configs via :func:`config_yaml.save_config_to_yaml`.
        2. Sync ``time_ranges`` from device metadata into run YAMLs (idempotent:
        configs with existing ``raw.time_ranges`` are skipped).
        3. Filter by ``input.ids``, ``yaml_path`` (YAML stem glob), and
        ``raw.path`` (matches stored YAML's ``raw.path`` filename).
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
    processing, or ``None`` for binary full runs (a binary scan,
    ``CFG_FROM_ARGS``, falls through to the shared sweep below and returns
    the same tuple).  Non-scan runs append a 5th
    element ``{old_stem: normal_yaml_path}`` with calibration rebinds; scan
    tuples keep their existing 4/5/6 shapes (``collected``, sync, bursts).  Where:
    ``collected`` is  ``[(stem, yaml_path_str, result), ...]`` — populated only when
    ``control.execution.return_ == Return.CFG_FROM_ARGS`` (early exit before data load);
    ``result`` is the **full** per-probe config (all fields, not just non-defaults) — unlike YAMLs on disk
    which strip defaults.

    See also: :doc:`CLI </docs/project_developer_guide/CLI.md>`, :doc:`config_reference
    </docs/reference/config_reference.md>`.
    """
    if (raw_input := cfg.raw.path) is None:
        raise ValueError("cfg.raw.path must be provided")
    raw_input = str(raw_input)
    raw_path = Path(raw_input).expanduser()
    raw_abs = raw_path.absolute()
    raw_suffix = raw_path.suffix.lower()
    is_archive_member = layout_ap.is_archive_composite(raw_path)
    # A concrete archive file (zip/7z/rar/… recognized by content) is an archive source
    # too: its whole content is scanned like a directory, not filtered by its name.
    archive_source = (
        raw_abs if not is_archive_member and raw_path.is_file() and utils_sys.is_archive(raw_path) else None
    )
    is_archive = is_archive_member or archive_source is not None
    is_binary = not is_archive and raw_suffix in _EXT_BINARY
    if is_archive:
        path_in = raw_abs
        root = path_in.parent
        rel_pattern = path_in.name
        concrete_file: Path | None = path_in
        input_is_dir = False
    else:
        root, rel_pattern = upaths.split_user_path_pattern(raw_input)
        root = PurePosixPath(Path(root).expanduser().absolute().as_posix())
        concrete_file = raw_abs if raw_path.is_file() else None
        input_is_dir = raw_path.is_dir()
        path_in = raw_abs if is_binary else (concrete_file or Path(root))
    # Search receives the explicit tuple: root is always filesystem-only and
    # the relative pattern never goes through Path.
    search_target: Path | upaths.PathPattern = path_in if is_archive else (root, rel_pattern)

    # Binary members inside archives are not supported as direct inputs.
    if is_archive and raw_suffix in _EXT_BINARY:
        raise ValueError("Binary archive members are not supported; extract them first")

    # NC/HDF5 input outside this build's I/O policy: fail before any scan with
    # the same reason the GUI shows instead of a generic discovery miss.
    if reason := input_diagnosis.check_unsupported(raw_path):
        raise errors.UserInputError(reason)

    # Generation-only ``out`` overrides (GUI simplified Scan); empty for Run,
    # CLI and full mode, so omitted YAML keys keep the structured defaults.
    # ``Mapping`` guard also covers the no-GUI ``DumbChain`` fallback.
    _gen_out_raw = getattr(progress_bridge.get_runtime(), "config_gen_out", None)
    _gen_out = dict(_gen_out_raw) if isinstance(_gen_out_raw, Mapping) else {}

    # Binary full run: NC/HDF5 carry their own coefs — direct dispatch, but
    # still create one discoverable config per table probe so a later Scan
    # finds them.  A binary *scan* (``CFG_FROM_ARGS``) falls through to the
    # shared sweep below instead: generation creates the same per-table
    # YAMLs (``raw.path`` = this file, ``tables`` pinned) and the sweep
    # collects exactly those into GUI tabs — returning ``None`` here crashed
    # ``tcm_gui.worker`` (``ScanResult.from_raw(None)``) outside its try.
    if is_binary and OmegaConf.select(cfg, "control.execution.return_") != config.Return.CFG_FROM_ARGS:
        try:
            config_yaml.save_config_to_yaml(cfg, [path_in], out_overrides=_gen_out)
        except Exception:
            lf.warning("Config generation for {} failed — continuing", path_in, exc_info=True)
        # One probe per table group (a single NC/HDF5 may hold several);
        # pin ``tables=[tbl]`` per call so run_processing derives correct pcid.
        tables = list(cfg.raw.tables) if cfg.raw.tables else []
        for tbl in tables or [""]:
            cfg_pc = OmegaConf.merge(cfg, OmegaConf.create({"raw": {"tables": [tbl]}})) if tables else cfg
            run_processing(cfg_pc)
        summary = f"processed {len(tables)} table{'' if len(tables) == 1 else 's'} from {path_in.name}"
        if _rt := progress_bridge.get_runtime():
            _rt.run_summary = summary
        stage_ctx.finish(summary)
        stage_ctx.clear()
        return

    # YAML config: skip data discovery, filter to this stem.
    # When ``raw.path`` ends with ``.yaml``, the stem (filename
    # without extension, or regex/glob before ``.yaml``) is used as the
    # ``yaml_path`` filter.  This replaces the removed ``input.yaml_path``
    # config field — callers pass ``raw.path=<dir>/(stems).yaml`` instead.
    # Merge order: per-probe YAML wins over base_cfg — use
    # ``call_in_raw_dir(yaml_path=...)`` when kwargs must take priority.
    yaml_path: str | None = None
    if concrete_file is not None and concrete_file.suffix.lower() == ".yaml":
        yaml_path = concrete_file.stem
    elif not is_archive and raw_suffix == ".yaml":
        yaml_path = rel_pattern[:-5]
    if yaml_path is not None:
        lf.debug("raw.path ends with .yaml → yaml_path filter='{}'", yaml_path)

    # ``ids`` is override-only (``+ids=[…]``): popped before any typed conversion
    # so it never leaks into a per-probe config.  Only a run-level override can
    # select probes; a YAML's own ``ids`` would merge after selection.
    ids = cfg.pop("ids", None)
    ids = list(ids) if ids else None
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
        # A failed scan must not leave stale min/max columns or chunk plans.
        if OmegaConf.select(cfg, "control.execution.return_") == config.Return.CFG_FROM_ARGS:
            tcm.scan_probe.clear_scan_probes()
            _rt.scan_columns.clear()
            _rt.scan_chunks.clear()
            _rt.scan_metadata.clear()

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
                    lf.info(
                        "Source files without configs: {} — will generate",
                        ", ".join(map(format.ident_str, sorted(new_idents))),
                    )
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
            # Binary generation reads table groups from the concrete file
            # (``_gen_metadata`` maps ``Path`` over the inputs), so a binary
            # scan must pass ``path_in``, not the ``(root, pattern)`` tuple.
            generation_paths: list[Path | upaths.PathPattern] = (
                [search_target]
                if isinstance(search_target, tuple) and rel_pattern and not is_binary
                else [path_in]
            )
            config_yaml.save_config_to_yaml(
                cfg, generation_paths, discovered=discovered, out_overrides=_gen_out
            )
            # Refresh after generation (single anchor — picks up newly written run dir).
            cfgs_existed, dir_cfgs = anchors.merge_existed_cfgs(_anchors, include_temporary=include_temporary)
            _newly_generated = {stem for stems in cfgs_existed.values() for stem in stems} - stems_before
        # Sync time_ranges for the single anchor.
        sync_result = tcm.scan_probe.sync_yamls_devmeta_and_hydra(dir_raw.parent, dir_cfgs, cfgs_existed)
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
                parts.append(f"not in input.ids: {', '.join(sorted(ignored))} — will be skipped")
            lf.warning(
                "Orphan configs (raw.path points to not existing file): {} — ignored!",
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
                f"Requested probes have no configs: {', '.join(sorted(not_found))}. "
                f"Available: {', '.join(sorted(cfgs_existed))}"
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

    # ── Entered path ↔ replaced files ───────────────────────────────────
    # A repair may have replaced an explicitly entered file (raw → corrected,
    # possibly split into parts): rewrite its literal in the search pattern to
    # the replacement names (alternation) so the pattern — and the GUI search
    # field, via ``rt.search_path`` — names files that exist instead of the
    # deleted raw spelling.
    if not is_archive and not input_is_dir and rel_pattern and not yaml_path:
        from meta_finder.instruments import tcm as _fl

        def _replace_deleted_literals(pat: str) -> str:
            """*pat* with deleted entered literals swapped for their corrected names."""
            wrapped = pat.startswith("(") and pat.endswith(")")
            body = pat[1:-1] if wrapped else pat
            out: list[str] = []
            for alt in body.split("|"):
                lit = re.sub(r"\\(.)", r"\1", alt).strip()
                rel = PurePosixPath(lit)
                if (
                    not lit
                    or any(c in lit for c in "*?[]{}()^$+")
                    or (on_disk := Path(root) / rel).is_file()
                    or not (cands := _fl.corrected_candidates(on_disk))
                ):
                    out.append(alt)
                    continue
                out.extend(
                    re.escape((rel.parent / c.name).as_posix() if str(rel.parent) != "." else c.name)
                    for c in cands
                )
            joined = "|".join(out)
            return f"({joined})" if wrapped or len(out) > 1 else joined

        if (new_pattern := _replace_deleted_literals(rel_pattern)) != rel_pattern:
            lf.info("search path updated after file replacement: {} → {}", rel_pattern, new_pattern)
            rel_pattern = new_pattern
            if _rt := progress_bridge.get_runtime():
                _rt.search_path = upaths.path_str((root, rel_pattern))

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

    # ── Scope/filter: entered path ↔ stored YAML raw.path ─────────────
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
        if archive_source is not None:
            # Whole-archive trigger: keep only configs whose data lives in this archive.
            _scope = archive_source.resolve()
            filtered = {}
            for pcid, stems in cfgs_to_run.items():
                matched = []
                for s in stems:
                    with contextlib.suppress(Exception):
                        y = config_migrate.migrate_if_legacy(
                            _ry.load((dir_cfgs / f"{s}.yaml").open(encoding="utf-8")), source=s
                        )
                        if (ip := (y or {}).get("raw", {}).get("path", "")) and _under(ip, _scope):
                            matched.append(s)
                if matched:
                    filtered[pcid] = matched
            if filtered != cfgs_to_run:
                lf.debug(
                    "raw.path archive scope '{}' → {} probes (was {})",
                    archive_source,
                    len(filtered),
                    len(cfgs_to_run),
                )
            cfgs_to_run = filtered
        elif input_is_dir:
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
                        y = config_migrate.migrate_if_legacy(
                            _ry.load((dir_cfgs / f"{s}.yaml").open(encoding="utf-8")), source=s
                        )
                        if (ip := (y or {}).get("raw", {}).get("path", "")) and _under(ip, _scope):
                            matched.append(s)
                if matched:
                    filtered[pcid] = matched
            if filtered != cfgs_to_run:
                lf.debug("raw.path scope '{}' → {} (was {})", path_in, len(filtered), len(cfgs_to_run))
            cfgs_to_run = filtered
        else:
            # Concrete file / pattern: match the relative POSIX path under root.
            from meta_finder.instruments import tcm as _fl

            def _filename_variants(name: str, parent: Path | None = None) -> set[str]:
                """Filename plus every spelling of the same file (raw ↔ corrected).

                Canonical ``mod_name`` forms, the on-disk raw sibling (a config
                stores ``@i_58.txt`` while the pattern names ``I_058.TXT``), and
                corrected counterparts on disk via ``corrected_candidates`` —
                any date prefix, ``.partN`` included — so matching works both
                ways even after a repair renamed or split the entered file.
                """
                variants = {name}
                for prefix in ("", "@"):
                    with contextlib.suppress(Exception):
                        variants.add(_fl.mod_name(name, add_prefix=prefix)[1].name)
                if parent is not None:
                    from tcm.csv_load import _raw_sibling

                    with contextlib.suppress(Exception):
                        if (raw := _raw_sibling(parent / name)) is not None:
                            variants.add(raw.name)
                    with contextlib.suppress(Exception):
                        variants.update(c.name for c in _fl.corrected_candidates(parent / name))
                return variants

            def _literal_spellings(pat: str) -> dict[str, set[str]]:
                """Literal alternatives of *pat* expanded to all spellings of each file.

                ``INKL_B28.txt`` ⇒ itself, canonical forms, on-disk raw sibling,
                and corrected counterparts (date-prefixed, parts included) via
                :func:`_filename_variants`.  Applied to the entered side so a
                pattern naming the raw file matches the corrected ``raw.path``
                a repair stored — and vice versa — without any disk-state luck.
                """
                body = pat[1:-1] if pat.startswith("(") and pat.endswith(")") else pat
                out = {}
                for alt in body.split("|"):
                    lit = re.sub(r"\\(.)", r"\1", alt).strip()
                    if lit and not any(c in lit for c in "*?[]{}()^$+"):
                        out[lit] = _filename_variants(PurePosixPath(lit).name, dir_raw)
                return out

            if is_archive_member:
                # Archive member: compare the inner filename; no directory scope.
                _ip_re = re.compile(re.escape(path_in.name), re.IGNORECASE)
                entered_key: tuple[str, str] | None = format.pcid_key(path_in.name)
                entered_spellings: dict[str, set[str]] = {}
                _match_root: Path | None = None
            else:
                _ip_re = re.compile(
                    _ptr(rel_pattern) if rel_pattern else re.escape(path_in.name),
                    re.IGNORECASE,
                )
                entered_key = format.pcid_key(concrete_file.name) if concrete_file is not None else None
                entered_spellings = _literal_spellings(rel_pattern)
                _match_root = Path(root).resolve()
            entered_names = set().union(*entered_spellings.values()) if entered_spellings else set()
            # Binary trigger: the scope is the file's table probes, not its
            # filename.  A multi-probe NC/HDF5 selects, per table probe, its
            # best existing config — entered file > other binary > txt (the
            # txt original the table was built from), plain stem before
            # comment-bearing — so a txt-sourced config for a table probe
            # stays selectable (generation already skipped it as valid).
            table_pcids: set[str] = set()
            if is_binary and concrete_file is not None and not is_archive_member:
                for _pat in cfg.raw.tables or ["incl*"]:
                    with contextlib.suppress(Exception):
                        table_pcids.update(
                            format.to_pcid_from_name(t)
                            for t in config_yaml._discover_tables(concrete_file, str(_pat))
                        )
                if table_pcids:
                    lf.debug(
                        "Binary trigger {}: table probes {}",
                        concrete_file.name,
                        ", ".join(sorted(table_pcids)),
                    )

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
                for mod in _filename_variants(rel.name, dir_raw):
                    variants.add(rel.with_name(mod).as_posix())
                    # A pattern without a separator targets the filename only.
                    if "/" not in rel_pattern:
                        variants.add(mod)
                return variants

            filtered, stored_names = {}, set()
            matched_ip: dict[str, str] = {}  # stem -> stored raw.path basename (matched stems only)
            matched_paths: dict[str, str] = {}  # stem -> stored raw.path (best-source rank input)
            for pcid, stems in cfgs_to_run.items():
                matched = []
                for s in stems:
                    with contextlib.suppress(Exception):
                        y = config_migrate.migrate_if_legacy(
                            _ry.load((dir_cfgs / f"{s}.yaml").open(encoding="utf-8")), source=s
                        )
                        ip = (y or {}).get("raw", {}).get("path", "")
                        if ip:
                            stored_names.add(Path(ip).name)
                        if ip and (
                            pcid in table_pcids
                            or (entered_key is not None and format.pcid_key(Path(ip).name) == entered_key)
                            or Path(ip).name in entered_names
                            or any(_ip_re.fullmatch(v) for v in _stored_rel_variants(ip))
                        ):
                            matched.append(s)
                            matched_ip[s] = Path(ip).name
                            matched_paths[s] = ip
                if matched:
                    filtered[pcid] = matched
            if filtered != cfgs_to_run:
                lf.debug(
                    "raw.path filter {} → {} probes (was {})",
                    raw_input,
                    len(filtered),
                    len(cfgs_to_run),
                )
                cfgs_to_run = filtered
            if table_pcids:
                # One tab per table probe: best source wins (see table_pcids above).
                _entered = concrete_file.resolve() if concrete_file is not None else None

                def _best_rank(s: str) -> tuple[int, bool, str]:
                    _p = Path(matched_paths.get(s, ""))
                    with contextlib.suppress(Exception):
                        _p = _p.resolve()
                    return (
                        0
                        if _entered is not None and _p == _entered
                        else 1
                        if _p.suffix.lower() in _EXT_BINARY
                        else 2,
                        bool(format.pcid_key(s)[1]),
                        s,
                    )

                cfgs_to_run = {pcid: [min(stems, key=_best_rank)] for pcid, stems in cfgs_to_run.items()}
                lf.info(
                    "Binary trigger {}: {} table probe(s) → {} config(s) (best source per probe)",
                    concrete_file.name if concrete_file is not None else path_in.name,
                    len(table_pcids),
                    len(cfgs_to_run),
                )
                entered_spellings = {}  # identity-matched: the filename warning below must not fire
            # Only an explicitly named file that matched nothing is an error —
            # configs the pattern simply did not select are the normal case.  A
            # literal-spelling miss that still matched by identity (the stored
            # name is the dated corrected spelling) is a debug trace, not a warning.
            for lit, spellings in entered_spellings.items():
                if spellings & stored_names:
                    continue
                lit_key = format.pcid_key(Path(lit).name)
                hit = next(
                    (
                        matched_ip[s]
                        for stems in filtered.values()
                        for s in stems
                        if lit_key is not None and format.pcid_key(matched_ip[s]) == lit_key
                    ),
                    None,
                )
                if hit is not None:
                    lf.debug("entered file {} matched config via {}", lit, hit)
                else:
                    lf.warning("entered file {} matched no config — nothing to process", lit)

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
    if OmegaConf.select(cfg, "control.execution.return_") != config.Return.CFG_FROM_ARGS:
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
    if OmegaConf.select(cfg, "control.execution.return_") == config.Return.CFG_FROM_ARGS:
        # Build GUI sidecars from the per-scan probe cache: columns feed
        # ``input.min``/``input.max`` and chunk counts seed the Load row.
        from tcm import csv_load as _csv_load

        if (_rt := progress_bridge.get_runtime()) is not None:
            _rt.scan_columns.clear()
            _rt.scan_chunks.clear()
            _rt.scan_metadata.clear()
            _inp_global = to_omegaconf.section(cfg, "raw")
            _bs_global = _inp_global.get("blocksize", _csv_load.cfg_default["in"]["blocksize"])
            for _stem, _yp, _cfg_dc in collected:
                _cfg_plain = (
                    OmegaConf.to_container(_cfg_dc, resolve=True)
                    if OmegaConf.is_config(_cfg_dc)
                    else dict(_cfg_dc)
                )
                _inp = _cfg_plain.get("raw") or {}
                _ip = _inp.get("path")
                if not _ip:
                    continue
                _probe = tcm.scan_probe.probe_for_path(_ip)
                if _probe is not None:
                    from meta_finder.probe import snapshot_from_probe

                    _snap = snapshot_from_probe(_ip, _probe)
                    _keys = {str(_ip)}
                    with contextlib.suppress(OSError, ValueError):
                        _keys.add(str(Path(str(_ip)).expanduser().resolve()))
                    for _key in _keys:
                        _rt.scan_metadata[_key] = _snap
                _tt = _inp.get("text_type") or _inp_global.get("text_type")
                _cols = (
                    _csv_load.columns_from_text_probe(_probe, _inp, _tt)
                    if _probe is not None
                    else _csv_load.scan_columns_for_path(_ip, _inp, _tt)
                )
                _chunks = (
                    _csv_load.planned_chunks_from_probe(_probe, _bs_global)
                    if _probe is not None
                    else _csv_load.planned_chunks_for_path(_ip, _inp, _tt, _bs_global)
                )
                _rt.scan_columns[str(_ip)] = tuple(_cols)
                _rt.scan_chunks[str(_ip)] = int(_chunks)
            lf.debug(
                "Scan sidecars: {} column set(s), {} chunk plan(s)",
                len(_rt.scan_columns),
                len(_rt.scan_chunks),
            )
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
                    if _tr := select_path(_cfg_cur, "raw.time_ranges"):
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
        _binning = select_path(last_cfg, "processing.binning") or {}
        _fb = plan.dt_bins(_binning)
        _has_tsv_f = bool(select_path(last_cfg, "write.tsv.text_path"))
        _n_tsv_f = sum(1 for b in _fb if b >= plan.dt_min_save(_binning)) if _has_tsv_f else 0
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
    if (
        return_ := OmegaConf.select(cfg, "control.execution.return_", default=None)
    ) and return_ != config.Return.END:
        parts.append(f"return_={return_}")
    # Veusz entry-points (stub *.vsz names only; loader/drawers already exist) — opt-in per write.veusz
    from tcm import vsz_gen as _vsz_gen  # lazy: keeps hot pipeline import light

    if last_cfg is not None and (targets := _vsz_gen.enabled_targets(select_path(last_cfg, "write.veusz"))):
        _layout = paths.PathLayout.from_cfg(last_cfg)
        from tcm.config import Return as _Return  # local: phase-gate on structured values, not raw strings

        (_want, _rt) = (targets, OmegaConf.select(cfg, "control.execution.return_"))
        if _rt == _Return.SAVED_RAW:
            _want = [t for t in _want if t != "proc"]
        if select_path(last_cfg, "write.nc.overwrite_db") == "export":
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


# ---------------------------------------------------------------------------
# Single-file processing
# ---------------------------------------------------------------------------

_COEF_META_KEYS = frozenset(("dates", "date", "path", "pid"))


def _coef_file_drift(coefs_merged: Mapping, file_coefs: Mapping) -> set[str]:
    """Coef keys whose prepared value differs from the data-file layer.

    A key present in the file drifts on any difference; a key absent from
    the file drifts only when its prepared value differs from the schema
    default (defaults-filled leaves absent from the file are not drift).
    Used to write back config-layer edits (e.g. instant-calibrate ``Rz``)
    that ``prepare_coefs`` cannot flag as changed — they already equal the
    resolved input, they only differ from what is stored in the raw NC.
    """
    defaults = config.coef_defaults()
    return {
        k
        for k, v in coefs_merged.items()
        if k not in _COEF_META_KEYS
        and not xr_coefs.coefs_value_equal(v, file_coefs.get(k))
        and (k in file_coefs or not xr_coefs.coefs_value_equal(v, defaults.get(k)))
    }


def run_processing(cfg: DictConfig):
    """Process one run YAML — single file or batch.

    Derives probe identity from ``raw.path`` filename (text CSV) or, for
    binary inputs (NC/HDF5), from ``raw.tables[0]`` (explicit table group
    pinned per call by :func:`run`).
    Resolves coefs: ``coefficients.path`` → ``prepare`` overrides
    (highest priority).
    Resolves output paths via :class:`paths.PathLayout`.
    Streams chunks, applies physical conversion + binning, persists (NC + CSV).

    Returns the merged ``DictConfig`` for early-exit modes; ``None`` for
    normal processing.
    """
    src_path = Path(cfg.raw.path)
    is_archive = layout_ap.is_archive_composite(src_path)
    if is_archive and src_path.suffix.lower() in _EXT_BINARY:
        raise ValueError("Binary archive members are not supported; extract them first")
    if not is_archive and src_path.suffix.lower() in _EXT_BINARY and (tables := list(cfg.raw.tables or [])):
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
    if (_stem_idx := cfg.get("_stem_idx")) and (_n_cfgs := cfg.get("_n_cfgs")):
        stage_ctx.set_probe(pcid, stem_idx=_stem_idx, n_cfgs_total=_n_cfgs)
    cfg = cli.main_init(cfg)

    # Early-exit: main_init returns DictConfig before ini2dict; propagate upstream.
    if not isinstance(cfg, dict):
        return cfg
    cfg_raw = cfg["raw"]  # already type-converted plain dict after main_init
    read = cfg_raw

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
    _src = read.get("path", "")
    _src_path = Path(str(_src)) if _src else src_path
    if not _src_path.is_absolute() and (raw_db := select_path(cfg, "raw.save.raw_db_path")):
        _src_path = Path(raw_db).parent / _src_path
    stage_ctx.set_stage(1, Stage.RAW, "Loading %s", _src_path.resolve() if _src else pcid)

    # Estimate chunk count for intra-Load progress (cheap: samples first 1 MB per file).
    _n_load_chunks = 0
    if src_path.suffix.lower() not in _EXT_BINARY:
        _bs = read.get("blocksize", 500_000)
        _sk = read.get("skiprows", 0)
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
            and (raw_nc := select_path(cfg, "raw.save.raw_db_path"))
            and (fast_path := _load_raw_nc_if_covered(raw_nc, tbl, cfg_raw, source_path=src_path)) is not None
        ):
            return (*fast_path, True)
        return (*xr_io.load_raw(tbl=tbl, text_type=pcid[:1] if pcid else "i", cfg_raw=cfg_raw), False)

    ds_raw, coefs_from_file, _loaded_from_raw_nc = recovery.retry_recoverable(
        _load,
        label=f"Loading {pcid}",
        log=lf,
        before_retry=lambda: stage_ctx.set_work(_n_load_chunks),
    )
    _load_done_n, _load_total = stage_ctx.finalize_work()  # estimated chunk count → actual
    # The explicit counter closes the Load row at its actual count even when
    # the 300 ms poll missed the last advance; no counter for un-loaded inputs.
    _load_count = {"done_n": _load_done_n, "total": _load_total} if _load_total else {}
    stage_ctx.tick()  # load done
    # The load boundary owns the data-source statistics; load_raw itself stays silent.
    _loaded_path = Path(
        select_path(cfg, "raw.save.raw_db_path") or _src if _loaded_from_raw_nc else _src or src_path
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
                **_load_count,
            )
        else:
            stage_ctx.done(
                "%s: *%s %d vars, %d rows",
                _loaded_path,
                _loaded_path.suffix.lower(),
                len(ds_raw.data_vars),
                n_rows,
                sub=False,
                **_load_count,
            )
    else:  # batch/no-data: no single source file to describe
        stage_ctx.done("Loaded %s", pcid, sub=False, **_load_count)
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

    # Coefs: data-file layer (raw-NC/HDF5 embedded coefs) under run-config
    # overrides — resolve_prepared_coefs owns the precedence (run YAML wins)
    # and, without a file layer, the explicit coefficients.path search.
    stage_ctx.set_stage(2, Stage.COEFS)
    file_coefs = coefs_from_file or {}

    # ── Phase 1b: extract coefs from .raw.h5 if .raw.nc absent (HDF5 auto-migrate)
    if not file_coefs and (raw_nc_path := select_path(cfg, "raw.save.raw_db_path")) and policy.io():
        raw_nc_path = Path(raw_nc_path)
        # Collapse existence checks: both must hold before importing the HDF5 coefs loader.
        if (
            not raw_nc_path.exists()
            and (h5_path := raw_nc_path.with_suffix("").with_suffix(".raw.h5")).exists()
        ):
            from tcm.incl_calc.coefs import load_coefs

            if h5_coefs := load_coefs(h5_path, tbl):
                file_coefs = h5_coefs
                lf.info("Auto-migrate: extracted coefs from {}", h5_path)
    if not file_coefs:
        # No data-file layer: resolve the explicit coefficients.path document
        # + config overrides here (the one shared seam); resolve_prepared_coefs
        # then only applies run-config precedence over this layer.
        file_coefs = get_coefs_from_cfg(cfg["coefficients"], pcid)
    if file_coefs:
        lf.debug("Coefs layer from data file: {} keys", len(file_coefs))

    # Prepare coefs: zeroing rotation, azimuth correction
    lf.debug("Preparing coefs for {}...", pcid)

    # One-shot triggers are consumed by the retirement step, not by the plain
    # coef writes below (a failed normal-YAML write must keep them for retry).
    calib_active = config_yaml.calib_is_active(cfg)
    coefs_merged, coef_zeroing_matrix, dates, msg = xr_coefs.resolve_prepared_coefs(
        cfg, pcid, ds_raw, coefs_from_file=file_coefs or None
    )
    lf.info("Coefs prepared for {}: {}", pcid, msg or "no zeroing/azimuth adjustments")
    stage_ctx.tick()  # coefs done

    processing = cfg["processing"]

    # Plot phase-stop: load + coefs + plot_bundle only; no writes.
    if select_path(cfg, "control.execution.return_") == config.Return.PLOT:
        try:
            bundle = physical.plot_bundle(
                ds_raw,
                coefs=coefs_merged,
                cfg_processing=processing,
                coef_zeroing_matrix=coef_zeroing_matrix,
            )
        except Exception:  # noqa: BLE001
            lf.exception("plot_bundle failed for {}", pcid)
            bundle = None
        if (
            bundle is not None
            and (_rt := progress_bridge.get_runtime()) is not None
            and (sink := getattr(_rt, "plot_sink", None)) is not None
        ):
            try:
                sink(bundle, cfg, pcid)  # GUI sink forwards into Runtime.plot_queue
            except Exception:  # noqa: BLE001
                lf.debug("plot sink failed for {}", pcid, exc_info=True)
        stage_ctx.done("Plot bundle ready: %s", pcid, sub=False)
        lf.info("return_={} — plot bundle published for {}", config.Return.PLOT, pcid)
        return

    # Compute run params text once — used by incremental skip, trim fast-path,
    # and passed to _process_and_persist for storage attrs.
    run_params_text = _build_filter_params_text(cfg, coefs=coefs_merged)
    overwrite_db = select_path(cfg, "write.nc.overwrite_db")

    # ── Phase 3: Save coefs
    # Two triggers: (a) coefs changed (zeroing/azimuth), (b) raw NC being created for the first time.
    # NC sources: always write back changed coefs to source file.
    # CSV/HDF5 sources: write all coefs on first creation, or changed coefs on re-run.
    # YAML is ALWAYS updated when yaml_path exists and coefs changed (not just noh5 fallback).
    # Config-layer edits already equal the resolved input (prepare_coefs only
    # flags keys it itself changed) — flag drift vs the raw-NC layer so they
    # are written back instead of silently skipped as "unchanged".
    if _loaded_from_raw_nc and coefs_from_file:
        for k in _coef_file_drift(coefs_merged, coefs_from_file):
            dates[k] = True
    changed_coefs = {k for k, v in dates.items() if v is True}
    changed_str = ", ".join(sorted(changed_coefs))
    changed_payload = {k: coefs_merged[k] for k in changed_coefs}
    changed_dates = (
        config_yaml.stamp_coef_dates({k: dates[k] for k in changed_coefs}) if changed_coefs else {}
    )
    yaml_path = cfg.get("_yaml_path")
    # Save belongs to the Raw stage (the raw archive and stored coefs are raw-data
    # products): re-enter it so the sublevel journals as Raw›Save after preparation.
    stage_ctx.set_stage(1, Stage.RAW, "Saving %s", pcid)
    stage_ctx.set_sublevel("save")
    lf.debug(
        "Coef write decision for {}: changed={} yaml_path={} binary_src={} has_raw_db={} from_raw_nc={}",
        pcid,
        changed_str,
        yaml_path,
        src_path.suffix.lower() in _EXT_BINARY,
        bool(select_path(cfg, "raw.save.raw_db_path")),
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
                lf.info("Overwrote coefs {} in {}", changed_str, src_path.name)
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
            lf.warning("Coefs changed ({}) but no write target available", changed_str)
        else:
            lf.debug("Coefs unchanged for {} — skipping write", pcid)
    elif policy.io() and (raw_nc := select_path(cfg, "raw.save.raw_db_path")):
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
        lf.warning("Coefs changed ({}) but no write target available", changed_str)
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
        raw_nc_path = select_path(cfg, "raw.save.raw_db_path")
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
    if coefs_to_write is not None and (raw_nc := select_path(cfg, "raw.save.raw_db_path")):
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
            ds_raw, _ = xr_io.load_raw(path=Path(raw_nc), tbl=tbl, cfg_raw=cfg_raw)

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
    if (return_ := select_path(cfg, "control.execution.return_")) in (
        config.Return.SAVED_COEFS,
        config.Return.SAVED_RAW,
    ):
        lf.info("return_={} — stopping {} now", return_, pcid)
        _fire_remaining_ticks()
        stage_ctx.done("Stopped early: %s", return_, sub=False)
        return

    # Defaults-only coefficients (never loaded, no calibration dates): velocity/
    # pressure computation is meaningless, so stop here — raw data is already
    # saved above, but no computed output (.proc*.nc / TSV) is written.  Meta
    # keys are stripped first: a save date merged from a raw-NC coef group is
    # not a calibration date and must not resurrect the computation.
    _core_coefs = {k: v for k, v in (coefs_merged or {}).items() if k not in ("date", "dates", "pid", "path")}
    if config.coefs_are_defaults(_core_coefs):
        lf.warning(
            "Skipped processing for {}: no calibration coefficients (schema defaults only) — "
            "raw data saved, computed outputs (.proc*.nc/.tsv) not written",
            pcid,
        )
        _fire_remaining_ticks()
        stage_ctx.done("Stopped: no coefficients for %s", pcid, sub=False)
        return

    # ── overwrite_db mode dispatch (export-only / trim / splice or extend)
    raw_nc_dispatch = select_path(cfg, "raw.save.raw_db_path")
    tr_dispatch = read.get("time_ranges")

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


def plot_processing(cfg: DictConfig):
    """Plot-only entry point: load + coefs + ``physical.plot_bundle``, no writes.

    Thin wrapper over :func:`run_processing` for callers that must not touch the
    Run orchestrator.  The caller sets ``control.execution.return_ = Return.PLOT``
    (and optionally ``control.plot``); the bundle is published through the runtime
    ``plot_sink`` / ``plot_queue``.
    """
    return run_processing(cfg)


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
            cfg_raw=cfg["raw"],
        ):
            ds_raw = ds_chunk if ds_raw is None else xr.concat([ds_raw, ds_chunk], dim="time")
            stage_ctx.advance()

    if ds_raw is None:
        lf.warning("No data loaded for batch {} — skipping", pcid)
        return None, None

    stage_ctx.set_sublevel("merge", "Merged %d batch file(s)", len(cfg["files"]))
    coefs = get_coefs_from_cfg(cfg["coefficients"], pcid)
    return ds_raw, coefs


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


# Re-exported for callers/tests that import processing helpers directly.  Keeping
# them in ``__all__`` marks the imports above as used (ruff F401) and documents
# the compatibility surface after the persist/combine/trim split.
__all__ = [
    "_build_filter_params_text",
    "_combine_probes",
    "_combined_group_is_current",
    "_export_tsv_from_nc",
    "_load_raw_nc_if_covered",
    "_merge_groups_to_combined",
    "_output_nc_paths",
    "_process_and_persist",
    "_read_run_params",
    "_retire_calibration",
    "_source_file_in_nc_log",
    "_source_fs_path",
    "_text_date_fmt",
    "_time_ranges_in_nc",
    "_trim_all_nc",
    "process_inmemory",
    "progress_bridge",
    "run",
    "run_processing",
]
