"""States registry — StrEnum labels where value = transport key.

Single source of truth for all state labels used in progress bars,
status lines, and log context.  ``Stage`` values double as display
text (backend-owned); ``ScanStage`` values are ``str.yaml`` i18n keys
translated by the GUI (:meth:`App._translate_scan_stage`).

Hierarchy rendering is shared by the GUI state line and the stage tree:
:data:`HIER` separates levels, :func:`fmt_item` writes an index before a name
and a sibling total after it, and :func:`display_name` humanizes transport keys
(no underscores, no ``Calc_`` prefix, optional raw-binning threshold).  The log
prefix uses the same names without indexes or totals.
``NC``/``TSV``/``combine`` are substages of the single logical ``write`` stage —
never top-level.

Usage::

    from tcm.states import HIER, Stage, fmt_item
    stage_ctx.set_stage(1, Stage.RAW, "Loading %s", path.name)
    fmt_item(1, "raw", 4)  # "1. Raw/4"
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from typing import Final

# Hierarchy separator: no surrounding spaces; filesystem paths are never joined with it.
HIER: Final = "\u203a"  # ›
# Thin space between an index and its name (typographic, not the ASCII space).
THIN: Final = "\u2009"
# Run-level terminal boundary prefix: ``[# Done] {summary}``.  Not a stage.
DONE_MARK: Final = "Done"


class Stage(StrEnum):
    """Per-probe processing phase labels (value = transport key)."""

    RAW = "raw"  # xr_io.load_raw / _load_batch
    COEFS = "coefs"  # prepare_coefs + save
    PROC = "proc"  # physical.process (calc + binning)
    WRITE = "write"  # logical persistence stage
    NC = "NC"  # store_processed_incremental (per bin), use_h5 only
    TSV = "TSV"  # xr_io.ds_to_csv (per bin), text_path only
    COMBINE = "combine"  # _combine_probes (post-loop, run-level)


class ScanStage(StrEnum):
    """Scan lifecycle labels — value = ``scan_stage.*`` i18n key in
    ``tcm_gui/str.yaml`` (display text lives there only; the GUI
    translates via ``_translate_scan_stage`` / ``_translate_desc``).

    Driven by ``progress_overall.set()`` at scan boundaries in
    :func:`processing.run` — same mechanism as ``progress_stage`` updates.
    The GUI label shows ``progress_overall.desc`` when active (``tot > 0``),
    or the stored :attr:`App._cfg_state` enum when idle.
    """

    DEFAULT = "scan_stage.default"
    SCAN = "scan_stage.scan"
    DONE = "scan_stage.done"


# Substages emitted by the pipeline for each logical stage.  Order is the
# tree order and the position shown by the sublevel index.
SUBPLAN: Final[dict[str, tuple[str, ...]]] = {
    Stage.RAW: ("time_correction", "merge", "save"),
    Stage.COEFS: (),  # `fit` is inserted by the extensions plan when active
    Stage.PROC: ("filter_nan_out", "binning_raw", "velocity", "pressure", "binning_calc"),
    Stage.WRITE: (Stage.NC, Stage.TSV, Stage.COMBINE),
}
# Repeated persistence passes collapse into one logical stage for display.
STAGE_ALIAS: Final[dict[str, str]] = {
    Stage.NC: Stage.WRITE,
    Stage.TSV: Stage.WRITE,
    Stage.COMBINE: Stage.WRITE,
    "nc": Stage.WRITE,
    "tsv": Stage.WRITE,
    "combine": Stage.WRITE,
}
# Fixed logical order used to recover a stage number from an index-free log.
_STAGE_NUMBERS: Final[dict[str, int]] = {
    name.value: num
    for num, name in enumerate(
        (Stage.RAW, Stage.COEFS, Stage.PROC, Stage.WRITE),
        start=1,
    )
}


def cap(name: str) -> str:
    """Uppercase only the first letter; leave the rest of *name* untouched."""
    return name[:1].upper() + name[1:]


# Human-readable labels for transport keys.  Unknown keys fall back to
# ``cap(name.replace("_", " "))`` so new stages never leak underscores.
_DISPLAY: Final[dict[str, str]] = {
    "time_correction": "Time correction",
    "filter_nan_out": "NaN out",
    "binning_raw": "Binning raw",
    "binning_calc": "Binning calc",
    "velocity": "Velocity",
    "pressure": "Pressure",
    "merge": "Merge",
    "save": "Save",
    "nc": "NC",
    "tsv": "TSV",
    Stage.RAW: "Raw",
    Stage.COEFS: "Coefficients",
    Stage.PROC: "Processing",
    Stage.WRITE: "Write",
    Stage.NC: "NC",
    Stage.TSV: "TSV",
    Stage.COMBINE: "Combine",
}


_DISPLAY_REVERSE: Final[dict[str, str]] = {label.lower(): key for key, label in _DISPLAY.items()}


def canonical_name(name: str) -> str:
    """Map a log/display label back to its transport key.

    Log prefixes carry human labels (``Time correction``); journal parsing must
    recover the stable key (``time_correction``) so current-plan rows and
    restored history share one node.
    """
    lowered = str(name).strip().lower()
    return _DISPLAY_REVERSE.get(lowered, lowered)


def display_name(name: str, *, dt_min: object | None = None) -> str:
    """Human-readable stage/substage label for logs and tree rows.

    *dt_min* only affects ``binning_raw``: the raw-binning pass is configured by
    ``input.dt_min_binning_proc``, so its label carries the threshold.  Any
    ``timedelta``-like or numeric value is rendered as whole seconds.
    """
    base = _DISPLAY.get(name, cap(str(name).replace("_", " ")))
    if name == "binning_raw" and dt_min is not None:
        total_seconds = getattr(dt_min, "total_seconds", None)
        seconds = total_seconds() if callable(total_seconds) else float(dt_min)
        base = f"{base}\u2009\u2264\u2009{int(seconds)}s"
    return base


def fmt_item(num: int, name: str, total: int = 0, *, show_total: bool = True) -> str:
    """Render ``N/T.⁠Name``; a single sibling collapses to just ``Name``.

    The index precedes the name because only ``_overall_lbl`` shows counts.
    ``show_total=False`` keeps the index but never renders ``N/T`` (tree rows).
    """
    label = display_name(name)
    if total == 1:
        return label
    prefix = f"{num}/{total}" if show_total and total else f"{num}"
    return f"{prefix}.{THIN}{label}"


def stage_number(name: str) -> int:
    """Stable 1-based logical-stage number from a stage name (0 when unknown)."""
    return _STAGE_NUMBERS.get(logical_stage(name.lower()), 0)


def logical_stage(name: str) -> str:
    """Collapse a per-bin persistence phase to its logical stage (``write``)."""
    return STAGE_ALIAS.get(name, name)


def logical_plan(stages: Iterable[str]) -> list[str]:
    """Unique logical stages in first-occurrence order (drops repeated NC/TSV)."""
    return list(dict.fromkeys(logical_stage(str(s)) for s in stages))


def sub_plan(stage_name: str) -> tuple[str, ...]:
    """Substages planned for *stage_name* in their canonical order."""
    return SUBPLAN.get(logical_stage(stage_name), ())


def sub_index(stage_name: str, sub_name: str) -> int:
    """1-based substage index; 0 when *sub_name* is not in the plan."""
    subs = sub_plan(stage_name)
    return subs.index(sub_name) + 1 if sub_name in subs else 0
