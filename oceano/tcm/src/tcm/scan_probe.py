"""Scan-time probing and config preparation for TCM text sources.

Owns the per-scan probe cache, corrected ``@`` path resolution, probe-specific
config assembly, loose-file probing (:func:`probe_loose_cfgs`) and the
``info_devices`` → run-YAML time-range sync
(:func:`sync_yamls_devmeta_and_hydra`).  ``config_yaml`` (generation) and
``tcm_gui`` (lazy tab fill) both consume this module.
"""

from collections.abc import Iterable, Iterator, Mapping, MutableMapping, Sequence
from datetime import UTC, datetime
from pathlib import Path, PurePath
from typing import Any

import numpy as np
import pandas as pd
from csv_io import clean as csv_clean
from csv_io import time_corr
from data_layout import archive_paths as layout_ap
from meta_finder.instruments import tcm as tcm_instrument
from omegaconf import OmegaConf
from utils import log_init

from tcm import _constants, csv_load, format, incl_calc, metadata, schema, stage_ctx

lf = log_init.LoggingStyleAdapter(__name__)

# Per-scan probe cache: one file sample feeds scan columns and pre-Run chunk
# planning.  Cleared at the start of each Scan so a failed scan cannot leave
# stale values behind.
_SCAN_PROBES: dict[Path, Any] = {}


def clear_scan_probes() -> None:
    """Drop the per-scan probe cache before a new scan."""
    _SCAN_PROBES.clear()


def scan_probes() -> dict[Path, Any]:
    """Return the current per-scan ``{input.path: TextFileProbe}`` cache."""
    return dict(_SCAN_PROBES)


def probe_for_path(path) -> Any | None:
    """Look up a probe by an exact input path (raw or corrected spelling)."""
    return _SCAN_PROBES.get(Path(path)) if path else None


def corrected_source_path(
    path: str | PurePath | None, pcid: str | None = None, date_prefix: str | None = None
) -> Path | None:
    """Return *path* or the canonical corrected ``@`` name **without creating it**.

    Correction happens on the first read: a config may reference ``@`` before the
    file exists, and :func:`tcm.csv_load.resolve_csv_source` maps it back to the raw
    sibling.  *date_prefix* (``yymmdd_HHMM``) prefixes the name like the run YAML does;
    an already corrected file of the probe wins over the predicted name.
    Binary / archive / already-corrected inputs are returned unchanged; a path with
    neither a raw nor an ``@`` counterpart is returned as given.
    """
    del pcid  # kept for callers; the name no longer depends on the model letter
    if path is None:
        return None
    p = Path(str(path))
    if (
        tcm_instrument.is_corrected_name(p)
        or layout_ap.is_archive_composite(p)
        or p.suffix.lower() in _constants.EXT_BINARY
    ):
        return p
    predicted = csv_clean.lower_ext(tcm_instrument.corrected_name(p, date_prefix=date_prefix))
    if predicted.is_file():
        return predicted
    # Specific counterpart first (exact/prefix/unique), never a probe-wide guess.
    if (existing := tcm_instrument.corrected_for(p, date_prefix=date_prefix)) is not None:
        return existing
    return predicted if p.is_file() else p


def _frame_time_ns(frame: pd.DataFrame) -> np.ndarray | None:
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


def move_scan_probe(old: Path, new: Path) -> None:
    """Re-key the per-scan probe cache after a corrected file was renamed."""
    if old != new and (probe := _SCAN_PROBES.pop(Path(old), None)) is not None:
        _SCAN_PROBES[Path(new)] = probe


def repair_source(
    yp: Path | None,
    src: Path,
    *,
    fmt: csv_clean.Fmt | None = None,
    read_kwargs: Mapping[str, Any] | None = None,
) -> tuple[Path, list[str] | None] | None:
    """Refilter a corrected source into its lineage and commit its new data edges.

    The edge hook drops short out-of-consensus runs at the file edges through the
    same ``refilter_csv`` that merges them into the single undo diff.  The
    remaining robust span is committed with :func:`tcm.csv_load.commit_data_edges`:
    the ``@`` name and its undo diff follow the data, and a run YAML still holding
    the auto default is retargeted to the new prefix (a user crop is kept).
    Returns ``(data path after the repair, span)``, or None when *src* is not a
    corrected file.  The span is None when nothing usable remained.
    """
    src = Path(src)
    if not tcm_instrument.is_corrected_name(src.name):
        return None
    span: list[str] | None = None

    def edge_hook(frame) -> np.ndarray:
        nonlocal span
        t = _frame_time_ns(frame)
        if t is None:  # no date components ⇒ only the byte/field rescan can drop lines
            return np.ones(len(frame), dtype=bool)
        keep = np.ones(t.size, dtype=bool)
        drops = time_corr.edge_drops(t)
        for lo, hi in drops:
            keep[max(0, lo) : min(t.size, hi)] = False
        if not drops:  # longer runs are regime changes for split_sections, never silently dropped
            if long_runs := time_corr.edge_drops(t, min_rows=t.size + 1):
                lf.error(
                    "{}: long edge run(s) {} kept outside the consensus span; "
                    "split the file into parts or set time_ranges",
                    src.name,
                    long_runs,
                )
        good = t[t != np.iinfo(np.int64).min]
        if good.size:
            lo, hi = time_corr.robust_span(good)  # consensus span, not the raw edge
            fmt_t = "%Y-%m-%dT%H:%M:%S"
            span = [pd.Timestamp(int(lo)).strftime(fmt_t), pd.Timestamp(int(hi)).strftime(fmt_t)]
        return keep

    csv_clean.refilter_csv(src, fmt=fmt or csv_clean.Fmt(), validate=edge_hook, **(read_kwargs or {}))
    new_src = csv_load.commit_data_edges(src, span or [], yp)
    if new_src != src:
        lf.info("{}: repair done (data renamed to {})", src.name, new_src.name)
    return new_src, span


def extracted_time_ranges(t_st: str | None, t_en: str | None, pcid: str, src: str) -> list[str] | None:
    """Normalize extractor ``(t_st, t_en)`` to YAML ``time_ranges``.

    The extractor self-repairs inverted edges to min/max over parsed rows, so an
    inverted pair here only means repair was impossible (unreadable file) — keep
    it with an error; ``main_init`` strips it at Run so the probe degrades to a
    full load instead of filtering 100% out.
    Pure validator is :func:`csv_io.time_corr.drop_inverted_pairs`.
    """
    if not t_st or not t_en:
        return None
    # " "→"T" keeps YAML byte-identical to the old edge path (cosmetic only)
    norm = [t.replace(" ", "T", 1) for t in (t_st, t_en)]
    if time_corr.drop_inverted_pairs(norm)[1]:
        lf.error(
            "Inverted extracted time_ranges [{}, {}] for {} from {} — keeping pair "
            "(main_init strips it at Run: full load, no silent empty)",
            *norm,
            pcid,
            src,
        )
    # Nothing can be recorded after "now": a future edge is a misread year and
    # would otherwise filter the real data out (default upper bound = now).
    now = datetime.now(UTC).replace(tzinfo=None, microsecond=0)
    try:
        start, end = (datetime.fromisoformat(t) for t in norm)
    except ValueError:
        return norm  # unparseable: unchanged; main_init strips it at Run
    if start > now:
        lf.error(
            "Extracted time range [{}, {}] for {} from {} is entirely in the future (now {}) - ignored",
            *norm,
            pcid,
            src,
            now,
        )
        return None
    if end > now:
        lf.warning(
            "Extracted end {} for {} from {} is in the future ⇒ capped to now {}",
            norm[-1],
            pcid,
            src,
            now,
        )
        norm[-1] = now.isoformat()
    return norm


def _set_binary_time_ranges(cfg1: MutableMapping[str, Any], path: Path, table: str, pcid: str) -> None:
    """Set ``input.time_ranges`` from the shared binary edge reader when it is empty."""
    if cfg1["input"].get("time_ranges"):
        return  # an existing window is the user's crop
    try:
        from meta_finder.binary_processor import extract_time_range_from_binary_table as _edges

        if edges := _edges(path, table):
            start, end, _, _ = edges
            if ranges := extracted_time_ranges(start, end, pcid, Path(path).name):
                cfg1["input"]["time_ranges"] = ranges
    except Exception:
        lf.debug("Binary time-edge read failed for %s:%s", path, table, exc_info=True)


def _apply_corrected_input_path(cfg1: Any, pcid: str | None = None) -> Any:
    """Mutate ``cfg1['input']['path']`` to its corrected counterpart in place.

    Resolution is by probe identity only (exact name, existing date prefix, or
    the unique corrected file of the core) — never from ``input.time_ranges``:
    the window is the user's crop, not the data file's identity.
    """
    if not isinstance(cfg1, MutableMapping):
        return cfg1
    if not isinstance((inp := cfg1.get("input")), MutableMapping) or "path" not in inp:
        return cfg1
    inp["path"] = corrected_source_path(inp.get("path"), pcid if pcid is not None else inp.get("text_type"))
    return cfg1


def prep_cfg_for_probe(
    pcid: str,
    cfg_in_for_probes: Mapping[str, Any],
    cfg_in_common: Mapping[str, Any],
    cfg: Mapping[str, Any],
    path_csv: Path | None = None,
) -> MutableMapping[str, Any]:
    """Build probe-specific config with coefficients.

    :param pcid: Probe output Column ID (e.g. ``"i_01"``).
    :param cfg_in_for_probes: per-probe overrides keyed by pcid.
    :param cfg_in_common: input config common to all probes.
    :param cfg: top-level config dict (``cfg["input"]``, ``cfg["out"]``, ``cfg["filter"]``).
    :param path_csv: if set, overrides ``cfg1["input"]["path"]``; :func:`gen_metadata`
        later resolves it to the corrected ``@``-prefixed counterpart when available.
    :return: ``cfg1`` dict with keys ``input``, ``out``, ``filter``, and loaded coefs.
    """

    # Merge with deep coefs handling: per-probe coefs.path overrides common
    per_probe = cfg_in_for_probes.get(pcid, {})
    cfg_in = {**cfg_in_common.copy(), **per_probe}
    # Deep merge for coefs dict (path + overrides)
    if "coefs" in cfg_in_common or "coefs" in per_probe:
        merged_coefs = {**(cfg_in_common.get("coefs") or {}), **(per_probe.get("coefs") or {})}
        # OmegaConf containers → plain dict for consistent merging
        if OmegaConf.is_config(merged_coefs):
            merged_coefs = OmegaConf.to_container(merged_coefs, resolve=True)
        cfg_in["coefs"] = merged_coefs

    # Preserve source path before it is consumed by get_coefs_from_cfg
    _coefs_path = (cfg_in.get("coefs") or {}).get("path") if isinstance(cfg_in.get("coefs"), dict) else None

    # Build coefs dict: explicit coefs.path → class default → yaml_export dir.
    # The yaml_export fallback lets ``dist/tcm_proc`` packaging (without the
    # bundled ``calibration.h5`` file) load coefs silently from exported YAMLs.
    loaded_coefs = incl_calc.coefs.get_coefs_from_cfg(cfg_in, pcid)
    # Keep the source locator so it does not vanish after Run: explicit path
    # wins, otherwise the class-default source (calibration.h5 / yaml_export)
    # is recorded, matching where the shown coefs were actually loaded from.
    loaded_coefs["path"] = (
        _coefs_path
        if _coefs_path is not None
        else schema.ConfigInCoefs_InclProc.__dataclass_fields__["path"].default
    )
    cfg_in["coefs"] = loaded_coefs

    # Override path with the selected source path if provided.
    if path_csv is not None:
        cfg_in["path"] = path_csv

    # Expand glob "incl*" to the concrete raw table name for this probe
    if cfg_in.get("tables") and cfg_in["tables"][0] == "incl*":
        cfg_in["tables"] = [format.pcid_to_raw_name(pcid)]

    return {
        "input": cfg_in,
        "out": dict(cfg["out"]),
        "filter": dict(cfg["filter"]),
    }


def _probe_text_file(path_csv: Path, averaging_interval: Any) -> Any | None:
    """Probe one text file and log its final metadata line.

    Section boundaries (metadata sample → repair → done), repair progress and
    caption restore come from :func:`tcm.csv_load.probe_sections`.
    """
    try:
        probe = csv_load.probe_text_file(path_csv, averaging_interval=averaging_interval)
        if probe is not None and (info := probe.time_info) is not None:
            stage_ctx.note("Probe done for {}: edges=[{}, {}], burst=({}, {})", path_csv.name, *info)
        else:
            stage_ctx.note("Probe failed for {}: no time metadata", path_csv.name)
        return probe
    except Exception:
        lf.debug("probe_text_file failed for {}", path_csv, exc_info=True)
        stage_ctx.note("Probe failed for {}: unexpected error", path_csv.name)
        return None


def _fill_probe_metadata(cfg1: MutableMapping[str, Any], pcid: str, path_csv: Path, probe: Any) -> None:
    """Copy extracted edges/burst from *probe* into *cfg1* and log the summary.

    The data window fills ``input.time_ranges`` only when it is empty: an
    existing window is the user's crop (default written at generation, trimmed
    by hand) and is never overwritten by a probe.
    """
    if (info := probe.time_info) is None:
        lf.warning("Time extraction failed for {} from {} (unified reader)", pcid, path_csv)
        return
    t_st, t_en, burst_dt, bursts_t = info
    if tr := extracted_time_ranges(t_st, t_en, pcid, path_csv.name):
        if not cfg1["input"].get("time_ranges"):
            cfg1["input"]["time_ranges"] = tr
    if burst_dt != "-" or bursts_t != "-":
        lf.info("Burst for {}: burst_dt={} bursts_t={} (from {})", pcid, burst_dt, bursts_t, path_csv.name)
    else:
        lf.debug("Burst for {}: continuous (-/-) in {}", pcid, path_csv.name)


def probe_loose_cfgs(
    merged_loose: Mapping[tuple, Sequence[Path]],
    cfg_in_for_probes: Mapping[str, Any],
    cfg_in_common: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> Iterator[tuple[MutableMapping[str, Any], str]]:
    """Probe each loose text file once and yield ``(cfg1, pcid)``.

    Fills ``input.time_ranges`` from the shared sample, logs burst metadata and
    caches the probe under the source path for scan/page reuse.  ``pcid`` is the
    final output identity: ``cfg.out.table`` overrides the file-derived one when
    set.  A failing file is logged and skipped, never aborting the scan.
    """
    avg = cfg_in_common.get("averaging_interval")
    for key, files in merged_loose.items():
        for path_csv in files:
            pcid = format.pcid_from_parts(model=key[0], number=key[1])
            try:
                cfg1 = prep_cfg_for_probe(pcid, cfg_in_for_probes, cfg_in_common, cfg, path_csv=path_csv)
                if (probe := _probe_text_file(path_csv, avg)) is None:
                    lf.warning("Time extraction failed for {} from {} (unified reader)", pcid, path_csv)
                else:
                    _SCAN_PROBES[Path(path_csv)] = probe
                    _fill_probe_metadata(cfg1, pcid, path_csv, probe)

                # output pcid: an explicit out.table identity wins over the file one
                if cfg["out"]["table"]:
                    pcid = format.to_pcid_from_name(cfg["out"]["table"])
                cfg1["out"]["dt_bins"] = cfg["out"].get("dt_bins", [0, 2, 600, 3600, 7200])

                # Fields outside the structured config or enforced as explicit-only
                for field in (
                    "tables",
                    "nfiles",
                    "temp_db_path",
                    "overwrite_db",
                    "b_del_temp_db",
                    "b_incremental_update",
                ):
                    cfg1["out"].pop(field, None)
                for field in ("dt_min_binning_proc", "b_insert_separator", "cfgFile"):
                    cfg1["input"].pop(field, None)

                yield cfg1, pcid
            except Exception:
                lf.warning(
                    "Skipping config generation for probe {:s} (will use existing config if available)",
                    pcid,
                    exc_info=True,
                )


def _iso_seconds(value: Any) -> str | None:
    """Normalize a device-metadata timestamp to canonical ISO-T whole seconds."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value))
    except TypeError, ValueError:
        return None
    return dt.replace(tzinfo=None).isoformat(timespec="seconds")


def _load_devmeta_time_ranges(dev_dir: Path, pcids: Iterable[str]) -> dict[str, list[str | None]] | None:
    """Load ``info_devices`` ranges keyed by underscore-free pcid.

    ``None`` means the metadata file is absent/unreadable; an empty mapping means
    it was read but has no ranges for *pcids*.  Values are canonicalized through
    :func:`_iso_seconds` so every caller writes the same storage spelling.
    """
    try:
        devmeta_path = metadata.get_path_in_parents(dev_dir, "info_devices.yaml", "info_devices.json")
        meta_arrays = metadata.load_file_meta(devmeta_path)
        device_info = metadata.extract_devices_info(meta_arrays, [pcid.replace("_", "") for pcid in pcids])
    except FileNotFoundError:
        lf.debug("No info_devices.yaml/.json in {} — skipping time_ranges metadata", dev_dir)
        return None
    except Exception:
        lf.warning(
            'Failed to load or parse "info_devices" metadata from {} — skipping time_ranges sync',
            dev_dir,
            exc_info=True,
        )
        return None
    ranges: dict[str, list[str | None]] = {}
    for key, info in device_info.items():
        if raw := info.get("r"):
            edges = raw if isinstance(raw, (list, tuple)) else [raw]
            ranges[key] = [_iso_seconds(t) for t in edges]
    return ranges


def _sanitize_devmeta_time_ranges(ranges: list[str | None], pcid: str) -> list[str | None]:
    """Apply the shared inverted-pair policy to metadata time ranges."""
    valid, dropped = time_corr.drop_inverted_pairs(ranges)
    if not dropped:
        return list(ranges)
    if len(ranges) == 2:
        # Single inverted pair matches nothing downstream and its file bounds are
        # unknown here — keep it with a loud warning; main_init strips it at Run.
        lf.warning(
            "Inverted time_ranges [{}, {}] for {} in info_devices metadata — "
            "keeping pair (main_init strips it at Run: full load)",
            *ranges,
            pcid,
        )
        return list(ranges)
    lf.warning(
        "Inverted time_ranges pairs {} for {} in info_devices metadata — dropping them",
        dropped,
        pcid,
    )
    return valid


def sync_yamls_devmeta_and_hydra(dev_dir, dir_cfgs, cfgs: dict[str, list[str]]):
    """Load date ranges from ``info_devices.yaml/.json`` and update ``time_ranges``.

    For each probe (pcid), iterates all its config stems.  When multiple configs exist,
    synchronizes start time from the first config's ``time_ranges[0]`` and end time from
    the last config's ``time_ranges[-1]`` to the metadata file — using the minimum start
    and maximum end across sources.

    Bidirectional fill: if device metadata provides ``time_range`` [6,7] and the run
    YAML's ``input.time_ranges`` is missing or has <2 elements, absent ends are
    filled from metadata (existing elements are never overwritten).

    :param dev_dir: directory to search for ``info_devices`` metadata file.
    :param dir_cfgs: directory containing YAML config files.
    :param cfgs: ``{pcid: [cfg_stems, …]}`` from :func:`get_existed_cfgs`.
    :returns: ``SyncResult`` ``{stem: {status, meta_tr, existing_tr?}}`` or ``None``
        when no metadata file / no records. ``status`` in ``written, kept, broader``.
    """
    # Runtime import: config_yaml imports this module, so a module-level import
    # would close the cycle before either side is initialised.
    from tcm.config_yaml import _ry, _write_run_yaml

    lf.debug('Loading date range from "info_devices" metadata file')
    # ``cfgs`` keys are already canonical pcids (get_existed_cfgs normalizes via
    # probe_from_name and falls back to the raw stem). Reuse them instead of
    # re-parsing stems: parse_name() returns None for non-probe YAMLs and
    # _load_devmeta_time_ranges already strips underscores.
    devmeta_ranges = _load_devmeta_time_ranges(dev_dir, cfgs)
    if devmeta_ranges is None:
        return None
    if not devmeta_ranges:
        lf.debug("No time records in metadata file")
        return None

    ry = _ry(write=False)
    sync_result: dict[str, dict] = {}
    try:
        for pcid, stems in cfgs.items():
            pcid_key = pcid.replace("_", "")
            if not (ranges := devmeta_ranges.get(pcid_key)):
                lf.debug("  {}: no time ranges in metadata", pcid)
                continue
            if not any(time_ranges_devmeta := _sanitize_devmeta_time_ranges(ranges, pcid)):
                lf.warning("  {}: no usable info_devices time_ranges after validation — skipped", pcid)
                continue
            updated_stems: list[str] = []
            kept_stems: list[str] = []
            broader_stems: dict[str, list[str]] = {}
            for stem in stems:
                if format.is_explicit_only_stem(stem):
                    continue  # explicit-only configs (calib/backup/original) are not synced
                cfg_path = (dir_cfgs / stem).with_suffix(".yaml")
                try:
                    cfg_cur = ry.load(cfg_path)
                    tr_existing = (cfg_cur or {}).get("input", {}).get("time_ranges")
                    # Bidirectional: device time_range → input.time_ranges for absent ends
                    if (
                        time_ranges_devmeta[0]
                        and time_ranges_devmeta[-1]
                        and (
                            not tr_existing
                            or len(tr_existing) < 2
                            or not tr_existing[0]
                            or not tr_existing[-1]
                        )
                    ):
                        filled = list(tr_existing or [])
                        if not filled or not filled[0]:
                            filled = [time_ranges_devmeta[0]] + (filled[1:] if len(filled) > 1 else [])
                            if len(filled) == 1:
                                filled.append(time_ranges_devmeta[-1])
                        if len(filled) < 2 or not filled[-1]:
                            if len(filled) >= 2:
                                filled[-1] = time_ranges_devmeta[-1]
                            else:
                                filled.append(time_ranges_devmeta[-1])
                        if filled != (tr_existing or []):
                            cfg_cur.setdefault("input", {})["time_ranges"] = filled
                            _write_run_yaml(cfg_path, cfg_cur)
                            updated_stems.append(stem)
                            sync_result[stem] = {"status": "written", "meta_tr": time_ranges_devmeta}
                            continue
                    if tr_existing:
                        kept_stems.append(stem)
                        broader = (time_ranges_devmeta[0] and tr_existing[0] < time_ranges_devmeta[0]) or (
                            time_ranges_devmeta[-1] and tr_existing[-1] > time_ranges_devmeta[-1]
                        )
                        sync_result[stem] = {
                            "status": "broader" if broader else "kept",
                            "meta_tr": time_ranges_devmeta,
                            "existing_tr": list(tr_existing),
                        }
                        if broader:
                            broader_stems[stem] = tr_existing
                        continue
                    cfg_cur.setdefault("input", {})["time_ranges"] = time_ranges_devmeta
                    _write_run_yaml(cfg_path, cfg_cur)
                    updated_stems.append(stem)
                    sync_result[stem] = {"status": "written", "meta_tr": time_ranges_devmeta}
                except Exception:
                    # Per-stem isolation: one malformed YAML must not abort the sync.
                    lf.warning("  Skipping {} (load/write error)", stem, exc_info=True)
                    continue
            lf.debug(
                "  {}: [{}, {}] in info_devices metadata file",
                pcid,
                time_ranges_devmeta[0],
                time_ranges_devmeta[-1],
            )
            if updated_stems:
                lf.info("    written to {}", ", ".join(f"{s}.yaml" for s in updated_stems))
            if kept_stems:
                if broader_stems:
                    lf.warning(
                        "  found: {} - broader than in metadata file",
                        ", ".join(f"[{tr[0]}, {tr[-1]}] in {s}.yaml" for s, tr in broader_stems.items()),
                    )
                else:
                    lf.debug("    already configured: {}", ", ".join(f"{s}.yaml" for s in kept_stems))
    except Exception:
        lf.exception('Date range job from "info_devices" metadata file failed')
    return sync_result if sync_result else None
