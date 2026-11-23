"""Config-derived output paths that the stage tree treats as planned."""

from __future__ import annotations

from pathlib import Path

from tcm import config_yaml, paths, plan, vsz_gen


def planned_files(cfg, pcid: str) -> tuple[str, ...]:
    """Return the current configuration's expected NC/TSV/VSZ paths for *pcid*.

    TSV names reuse the processing rule: the first ``input.time_ranges`` edge
    plus the configured saved-bin suffix.  NC/VSZ names come from
    :class:`tcm.paths.PathLayout` and :func:`tcm.vsz_gen.plan_stubs`.
    """
    out = cfg.get("out") or {}
    cfg_in = cfg.get("input") or {}
    resolved = plan.resolve(cfg)
    layout = paths.PathLayout.from_cfg(cfg_in, out)
    planned: list[Path] = []

    if (p_in := cfg_in.get("path")) and Path(str(p_in)).is_file():
        planned.append(Path(str(p_in)))
    if resolved.has_nc:
        planned.extend(
            path
            for entity in paths.NC_DEFAULT_ENTITIES
            if out.get(f"{entity}_path") and (path := layout.resolve(entity)) is not None
        )
    if resolved.has_combine and (combined := layout.resolve("db")) is not None:
        planned.append(combined)

    if resolved.has_tsv and out.get("text_path") and (text_dir := layout.resolve("text")):
        prefix = config_yaml.date_prefix(cfg_in.get("time_ranges") or [])
        if prefix:
            for dt_bin in resolved.bins:
                if dt_bin < resolved.min_save:
                    continue
                bin_s = int(dt_bin.total_seconds())
                suffix = f"bin{bin_s}s" if bin_s else ""
                planned.append(Path(text_dir) / f"{prefix}{suffix}@{pcid}.tsv")

    times = cfg_in.get("time_ranges") or []
    if (targets := vsz_gen.enabled_targets(out.get("vsz_targets"))) and len(times) >= 2:
        spans = {str(pcid): [(str(times[0]), str(times[-1]))]}
        names = vsz_gen.plan_stubs(spans, None, targets, [str(pcid)])
        bases = {
            vsz_gen.PROC_VSZ_DIRNAME: layout.proc_dir,
            vsz_gen.RAW_VSZ_DIRNAME: layout.raw_dir,
            vsz_gen.RAW_FULL_DIRNAME: layout.raw_dir,
        }
        planned.extend(
            Path(bases.get(dirname, layout.proc_dir)) / dirname / name
            for dirname, filenames in names.items()
            for name in filenames
        )

    return tuple(str(path) for path in planned)
