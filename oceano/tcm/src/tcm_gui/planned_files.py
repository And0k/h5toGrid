"""Config-derived output paths that the stage tree treats as planned."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from meta_finder.instruments import tcm as tcm_instrument

from tcm import _constants, config_yaml, paths, plan, to_omegaconf, vsz_gen


@dataclass(frozen=True, slots=True)
class PlannedFiles:
    """Typed plan categories used by the stage tree and its change logger.

    ``raw`` drives the Raw stage icon; ``raw_nc`` is the raw archive written
    under Coefficients›Save (never a Write NC output); the remaining output
    categories are the only files that count in "planned out" diagnostics.
    """

    input: tuple[str, ...] = ()
    nc: tuple[str, ...] = ()
    raw_nc: tuple[str, ...] = ()
    tsv: tuple[str, ...] = ()
    vsz: tuple[str, ...] = ()

    @property
    def outputs(self) -> tuple[str, ...]:
        """All output paths (NC + raw NC + TSV + VSZ), excluding the input source."""
        return (*self.nc, *self.raw_nc, *self.tsv, *self.vsz)

    @property
    def all(self) -> tuple[str, ...]:
        """Every planned path, including the input source."""
        return (*self.input, *self.outputs)

    @property
    def by_stage(self) -> dict[str, tuple[str, ...]]:
        """Paths per stage-tree row; ``raw_nc`` stays separate for Coefficients›Save."""
        return {"input": self.input, "nc": self.nc, "tsv": self.tsv, "vsz": self.vsz}

    def __iter__(self):
        """Iterate every planned path (legacy flat-tuple callers/tests)."""
        return iter(self.all)

    def __len__(self) -> int:
        return len(self.all)


def planned_files(cfg, pcid: str) -> PlannedFiles:
    """Return the current configuration's expected input/NC/raw NC/TSV/VSZ paths for *pcid*.

    TSV names reuse the processing rule: the first ``raw.time_ranges`` edge
    plus the configured saved-bin suffix.  NC/raw NC/VSZ names come from
    :class:`tcm.paths.PathLayout` and :func:`tcm.vsz_gen.plan_stubs`.
    """
    resolved = plan.resolve(cfg)
    layout = paths.PathLayout.from_cfg(cfg)
    inputs: list[Path] = []
    nc: list[Path] = []
    raw_nc: list[Path] = []
    tsv: list[Path] = []
    vsz: list[Path] = []

    if (p_in := to_omegaconf.select_path(cfg, "raw.path")) and Path(str(p_in)).is_file():
        inputs.append(Path(str(p_in)))
    if resolved.has_nc:
        # Phase 4 writes the raw archive only for text sources; a binary source
        # already holds raw data, and its coefs are saved back into the source NC.
        text_source = bool(p_in) and Path(str(p_in)).suffix.lower() not in _constants.EXT_BINARY
        for entity in paths.NC_DEFAULT_ENTITIES:
            if (
                not to_omegaconf.select_path(cfg, paths.PathLayout.ENTITY_CFG_PATH[entity])
                or (path := layout.resolve(entity)) is None
            ):
                continue
            if entity == paths.RAW_NC_ENTITY:
                # The plot calls this same membership check on this same path;
                # a missing archive stays visible as planned until the first Run.
                raw_nc_source = config_yaml.raw_nc_for_probe(path, pcid) if text_source else None
                if raw_nc_source is not None:
                    raw_nc.append(raw_nc_source)
                elif text_source and not path.exists():
                    raw_nc.append(path)
            else:
                nc.append(path)
    if resolved.has_combine and (combined := layout.resolve("db")) is not None:
        nc.append(combined)

    if (
        resolved.has_tsv
        and to_omegaconf.select_path(cfg, "write.tsv.text_path")
        and (text_dir := layout.resolve("text"))
    ):
        prefix = tcm_instrument.date_prefix(to_omegaconf.select_path(cfg, "raw.time_ranges") or [])
        if prefix:
            for dt_bin in resolved.bins:
                if dt_bin < resolved.min_save:
                    continue
                bin_s = int(dt_bin.total_seconds())
                suffix = f"bin{bin_s}s" if bin_s else ""
                tsv.append(Path(text_dir) / f"{prefix}{suffix}@{pcid}.tsv")

    times = to_omegaconf.select_path(cfg, "raw.time_ranges") or []
    if (targets := vsz_gen.enabled_targets(to_omegaconf.select_path(cfg, "write.veusz"))) and len(times) >= 2:
        spans = {str(pcid): [(str(times[0]), str(times[-1]))]}
        names = vsz_gen.plan_stubs(spans, None, targets, [str(pcid)])
        bases = {
            vsz_gen.PROC_VSZ_DIRNAME: layout.proc_dir,
            vsz_gen.RAW_VSZ_DIRNAME: layout.raw_dir,
            vsz_gen.RAW_FULL_DIRNAME: layout.raw_dir,
        }
        vsz.extend(
            Path(bases.get(dirname, layout.proc_dir)) / dirname / name
            for dirname, filenames in names.items()
            for name in filenames
        )

    def _strs(items: list[Path]) -> tuple[str, ...]:
        return tuple(str(path) for path in items)

    return PlannedFiles(
        input=_strs(inputs), nc=_strs(nc), raw_nc=_strs(raw_nc), tsv=_strs(tsv), vsz=_strs(vsz)
    )

