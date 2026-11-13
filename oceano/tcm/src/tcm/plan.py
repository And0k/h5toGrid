"""Processing plan derived from a resolved configuration.

Single source of truth for the stage list shown by the GUI stage tree and
driven by :mod:`tcm.processing` progress ticks.  Keeping both consumers on one
resolver keeps the tree and the live tick count aligned for every
``out``/``program`` combination.

The plan separates the *logical* stages (``load``/``coefs``/``proc``/``write``)
from the *tick* stages (repeated ``NC``/``TSV`` passes): the tree renders one
``Write`` node whose children are the concrete persistence passes, while the
progress bar needs one tick per pass.

Usage::

    p = plan.resolve(cfg)
    p.logical_stages  # ("load", "coefs", "proc", "write")
    p.proc_subplan  # ("filter_nan_out", "binning_raw", "velocity", "pressure")
    p.write_subplan  # ("NC", "TSV", "combine")
    p.tick_stages  # ("load", "coefs", "proc", "NC", "NC", ...)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Final

from tcm import _constants, schema
from tcm.states import Stage

_ZERO: Final = timedelta(0)
_DEFAULT_BIN: Final = 0
_DEFAULT_MIN_SAVE: Final = 1
_DEFAULT_MIN_BINNING_PROC: Final = 2
_BASE_LOGICAL: Final = (Stage.LOAD, Stage.COEFS, Stage.PROC)


def dt_bins(cfg_out: Any) -> list[timedelta]:
    """``cfg.out.dt_bins`` normalised to ``list[timedelta]``, default ``[0]``.

    After :func:`tcm.cli.main_init`, ``dt_bins`` elements are already
    ``timedelta`` (``type_fix`` converts the ``dt_*`` prefix).  This helper
    guarantees ``timedelta`` regardless of source (int, float, or timedelta).
    """
    bins = (cfg_out or {}).get("dt_bins") or [_DEFAULT_BIN]
    return [b if isinstance(b, timedelta) else timedelta(seconds=int(b)) for b in bins]


def dt_min_save(cfg_out: Any) -> timedelta:
    """``cfg.out.dt_bins_min_save_text`` as timedelta, default 1 s.

    After ``main_init`` the value is already ``timedelta``; this helper
    handles both ``timedelta`` and raw ``int`` inputs.  Missing → 1 s
    (contract: schema default + config_reference/io_formats docs);
    explicit ``0``/``None`` → ``timedelta(0)`` (no-avg TSV enabled —
    simplified-mode Scan writes this explicitly into generated YAMLs, see
    cli_cfg.SIMPLE_OUT_DEFAULTS).
    """
    val = (cfg_out or {}).get("dt_bins_min_save_text", _DEFAULT_MIN_SAVE)
    if isinstance(val, timedelta):
        return val
    # explicit None/0 → timedelta(0) (no-avg TSV enabled); missing → 1 s
    return timedelta(seconds=int(val or 0)) if val is not None else _ZERO


def dt_min_proc(cfg_in: Any) -> timedelta:
    """``input.dt_min_binning_proc`` as timedelta, default 2 s.

    Bins at or below this threshold are binned on raw data before the physical
    calculation; larger bins are binned after it.  The value only affects the
    ``binning_raw`` progress row and its label.
    """
    val = (cfg_in or {}).get("dt_min_binning_proc", _DEFAULT_MIN_BINNING_PROC)
    return val if isinstance(val, timedelta) else timedelta(seconds=int(val or _DEFAULT_MIN_BINNING_PROC))


def _use_h5_request(cfg: Any) -> schema.UseH5:
    """Resolve ``program.use_h5`` tolerantly (enum, string, or absent)."""
    raw = ((cfg or {}).get("program") or {}).get("use_h5", schema.UseH5.AUTO)
    try:
        return schema.UseH5(getattr(raw, "value", raw))
    except (TypeError, ValueError):
        return schema.UseH5.AUTO


@dataclass(frozen=True, slots=True)
class OutputPlan:
    """Concrete output/stage plan for one processing configuration."""

    bins: tuple[timedelta, ...]
    min_save: timedelta
    dt_min_proc: timedelta
    n_tsv_bins: int
    has_nc: bool
    has_tsv: bool
    has_combine: bool

    @property
    def n_bins(self) -> int:
        """Number of ``dt_bins`` entries (NC tick count)."""
        return len(self.bins)

    @property
    def n_raw_bins(self) -> int:
        """Positive bins binned on raw data before the physical calculation."""
        return sum(1 for b in self.bins if _ZERO < b <= self.dt_min_proc)

    @property
    def n_calc_bins(self) -> int:
        """Output datasets that need a velocity/pressure pass (incl. noAvg)."""
        return len(self.bins)

    @property
    def proc_subplan(self) -> tuple[str, ...]:
        """Concrete process sublevels; ``binning_raw`` only when it will run."""
        return (
            "filter_nan_out",
            *(("binning_raw",) if self.n_raw_bins else ()),
            "velocity",
            "pressure",
        )

    @property
    def logical_stages(self) -> tuple[str, ...]:
        """Tree stages in canonical order; ``write`` only when it has children."""
        writes = self.write_subplan
        return (*_BASE_LOGICAL, Stage.WRITE) if writes else _BASE_LOGICAL

    @property
    def write_subplan(self) -> tuple[str, ...]:
        """Concrete persistence passes under ``write`` in display order."""
        return (
            *((Stage.NC,) if self.has_nc else ()),
            *((Stage.TSV,) if self.has_tsv else ()),
            *((Stage.COMBINE,) if self.has_combine else ()),
        )

    @property
    def tick_stages(self) -> tuple[str, ...]:
        """Tick list: one ``NC`` per bin, one ``TSV`` per min-save bin."""
        return (
            *_BASE_LOGICAL,
            *((Stage.NC,) * self.n_bins if self.has_nc else ()),
            *((Stage.TSV,) * self.n_tsv_bins if self.has_tsv else ()),
        )


def _section(cfg: Any, key: str) -> Any:
    """Return a nested config section as a mapping-like value (empty when absent)."""
    try:
        return (cfg or {}).get(key) or {}
    except AttributeError:
        return {}


def resolve(cfg: Any) -> OutputPlan:
    """Derive the stage/output plan from a resolved processing configuration.

    ``cfg`` may be an OmegaConf ``DictConfig`` or a plain mapping.  Missing
    sections are treated as defaults so the GUI can resolve a partially
    populated sheet.
    """
    out = _section(cfg, "out")
    cfg_in = _section(cfg, "input")
    bins = tuple(dt_bins(out))
    min_save = dt_min_save(out)
    dt_min = dt_min_proc(cfg_in)
    has_tsv_path = bool(out.get("text_path"))
    has_nc = _constants.H5_AVAILABLE and _use_h5_request(cfg) is not schema.UseH5.OFF
    has_tsv = has_tsv_path and any(b >= min_save for b in bins)
    has_combine = bool(out.get("db_path")) and has_nc and any(b > _ZERO for b in bins)
    n_tsv_bins = sum(1 for b in bins if b >= min_save) if has_tsv_path else 0
    return OutputPlan(
        bins=bins,
        min_save=min_save,
        dt_min_proc=dt_min,
        n_tsv_bins=n_tsv_bins,
        has_nc=has_nc,
        has_tsv=has_tsv,
        has_combine=has_combine,
    )
