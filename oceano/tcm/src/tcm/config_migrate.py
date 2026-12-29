"""One-way migration from the flat config model to the unified stage model.

The old model (``input``/``out``/``filter``/``program``/``proc``) is translated into
the stage spine of :mod:`tcm.config` (``load``/``coefficients``/``processing``/``write``/
``control``) plus the linked-document ``extensions``.  The tables below are the
authoritative data form of the mapping in
``.kilo/plans/1797889523198-unified-stage-config-hierarchy.md`` ("Old → new mapping").

Pure dict→dict: no file I/O.  ``tcm/scripts/migrate_configs.py`` performs the reads and
writes; :func:`migrate_mapping` is the transformation it applies.

Rules:

* keys in :data:`OLD_TO_NEW` move (possibly across sections); their values are renamed
  by :data:`VALUE_MIGRATIONS`;
* keys in :data:`REMOVED` have no effect anywhere and are dropped;
* keys in :data:`OVERRIDE_ONLY` still work as Hydra overrides but are never written back,
  so they are dropped from the document (and reported by :func:`legacy_keys`);
* unknown keys are preserved unchanged (hand-edited extras) and mappings that are not
  legacy leaves are walked recursively;
* idempotent: ``migrate_mapping(migrate_mapping(doc)) == migrate_mapping(doc)``.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, MutableMapping
from typing import Any

from utils import log_init

from tcm import config

lf = log_init.LoggingStyleAdapter(__name__)

# ---------------------------------------------------------------------------
# Old dotted key → new dotted path
# ---------------------------------------------------------------------------

#: Authoritative old→new mapping (run-config table plus the calibration table).
#: Targets are unique: no two old keys move onto the same new path.
OLD_TO_NEW: dict[str, str] = {
    # ── raw ──
    "input.path": "raw.path",
    "input.tables": "raw.tables",
    "out.table": "raw.pcid_override",
    "input.text_type": "raw.text_type",
    "input.blocksize": "raw.blocksize",
    "input.time_ranges": "raw.time_ranges",
    "input.min": "raw.min",
    "input.max": "raw.max",
    "input.dt_hole_warning": "raw.dt_hole_warning",
    # ── raw.time_correction ──
    "input.dt_from_utc": "raw.time_correction.dt_from_utc",
    "input.date_to_from": "raw.time_correction.date_to_from",
    "input.corr_time_mode": "raw.time_correction.mode",
    "input.corr_time_outlier_threshold_s": "raw.time_correction.outlier_threshold_s",
    "input.dt_interp_between": "raw.time_correction.dt_interp_between",
    "input.fs": "raw.time_correction.fs",
    "input.fs_rounding": "raw.time_correction.fs_rounding",
    # ── coefficients ──
    "input.coefs.path": "coefficients.path",
    "input.coefs.Ag": "coefficients.Ag",
    "input.coefs.Cg": "coefficients.Cg",
    "input.coefs.Ah": "coefficients.Ah",
    "input.coefs.Ch": "coefficients.Ch",
    "input.coefs.Rz": "coefficients.Rz",
    "input.coefs.azimuth_shift_deg": "coefficients.azimuth_shift_deg",
    "input.coefs.kVabs": "coefficients.Vabs.k",
    "input.coefs.kVabs_switch_to_linear": "coefficients.Vabs.switch_to_linear",
    "input.coefs.calc_version": "coefficients.Vabs.version",
    "input.coefs.P_t": "coefficients.P_t",
    "input.coefs.dates": "coefficients.dates.dates",
    "input.coefs.date": "coefficients.dates.date",
    "input.calib.auto_AgCgAhCh": "coefficients.corrections.auto_fit",
    "input.calib.g0xyz": "coefficients.corrections.zeroing.g0xyz",
    "input.calib.time_ranges_zeroing": "coefficients.corrections.zeroing.time_ranges",
    "input.calib.time_ranges_azimuth": "coefficients.corrections.azimuth.time_ranges",
    "input.calib.coordinates": "coefficients.corrections.azimuth.coordinates",
    "input.calib.azimuth_add": "coefficients.corrections.azimuth.azimuth_add",
    # ── raw.save ──
    "out.raw_db_path": "raw.save.raw_db_path",
    # ── processing ──
    "filter.min": "processing.nan_out.min",
    "filter.max": "processing.nan_out.max",
    "input.dt_min_binning_proc": "processing.binning.dt_min_binning_proc",
    "out.dt_bins": "processing.binning.dt_bins",
    "out.dt_bins_min_save_text": "processing.binning.dt_bins_min_save_text",
    "filter.bad_p_at_bursts_starts_period": "processing.pressure.bad_p_at_bursts_starts_period",
    # ── write ──
    "out.not_joined_db_path": "write.nc.not_joined_db_path",
    "out.avg_db_path": "write.nc.avg_db_path",
    "out.db_path": "write.nc.db_path",
    "out.overwrite_db": "write.nc.overwrite_db",
    "out.text_path": "write.tsv.text_path",
    "out.text_date_format": "write.tsv.text_date_format",
    "out.text_columns": "write.tsv.text_columns",
    "out.split_period": "write.tsv.split_period",
    "out.b_overwrite_text": "write.tsv.b_overwrite_text",
    "out.vsz_targets.raw": "write.veusz.raw",
    "out.vsz_targets.proc": "write.veusz.proc",
    "out.vsz_targets.diagnostics": "write.veusz.diagnostics",
    # ── control ──
    "program.return_": "control.execution.return_",
    "program.use_h5": "control.execution.use_h5",
    "program.plot.run_overlay": "control.plot.run_overlay",
    "program.plot.run_overlay_min_free_mb": "control.plot.run_overlay_min_free_mb",
    # ── extensions.calibration.despike ──
    "filter.calib.blocks": "extensions.calibration.despike.apex.blocks",
    "filter.calib.offsets": "extensions.calibration.despike.apex.offsets",
    "filter.calib.std_smooth_sigma": "extensions.calibration.despike.apex.std_smooth_sigma",
    "filter.calib.A": "extensions.calibration.despike.A",
    "filter.calib.M": "extensions.calibration.despike.M",
    "filter.calib.min": "extensions.calibration.despike.limits.min",
    "filter.calib.max": "extensions.calibration.despike.limits.max",
    "filter.calib.bad_p_at_bursts_starts_period": (
        "extensions.calibration.despike.limits.bad_p_at_bursts_starts_period"
    ),
    # ── extensions.calibration.fit ──
    "proc.robust": "extensions.calibration.fit.robust.robust",
    "proc.field_magnitude": "extensions.calibration.fit.robust.field_magnitude",
    "proc.weighted": "extensions.calibration.fit.robust.weighted",
    "proc.mad_threshold": "extensions.calibration.fit.robust.mad_threshold",
    "proc.n_iterations": "extensions.calibration.fit.robust.n_iterations",
    "proc.calibration_projection": "extensions.calibration.fit.plots.calibration_projection",
    "proc.coverage_projection": "extensions.calibration.fit.plots.coverage_projection",
    "proc.dist_outliers_max_pct": "extensions.calibration.fit.legacy_rejection.dist_outliers_max_pct",
    "proc.dist_check_range": "extensions.calibration.fit.legacy_rejection.dist_check_range",
    "proc.dist_check_steps": "extensions.calibration.fit.legacy_rejection.dist_check_steps",
}

# ---------------------------------------------------------------------------
# Keys without a new home
# ---------------------------------------------------------------------------

#: Legacy keys with no effect anywhere in the new pipeline: dropped on migration.
#: From the plan's "Remove" audit.
REMOVED: frozenset[str] = frozenset(
    {
        "input.text_line_regex",
        "out.b_split_by_time_ranges",
        "out.b_all_to_one_col",
        "out.b_del_temp_db",
        "filter.no_works_noise",
        "filter.calib.no_works_noise",
        "program.log",
        "program.b_interact",
    }
)

#: Old spelling → new override spelling.  Still accepted by the runtime, but never
#: written into a YAML document or rendered as a model row.
OVERRIDE_ONLY: dict[str, str] = {
    "input.ids": "+ids",
    "input.skiprows": "+raw.skiprows",
    "input.b_correct_raw": "+raw.b_correct_raw",
    "input.path_save_diagnostics": "+raw.path_save_diagnostics",
    # Pressure-temperature linear triple: consumed by temperature_channels from
    # the flat coef dict, but not a ConfigCoefficients field (file/override only).
    "input.coefs.PTemp": "+coefficients.PTemp",
    "program.verbose": "hydra.verbose",
}

# ---------------------------------------------------------------------------
# Renamed values (keyed by the new dotted path)
# ---------------------------------------------------------------------------

_MODE = config.TimeCorrectionMode
_OVERWRITE = config.OverwriteDb

#: New path → ``{old value: new value}``.  Unlisted values pass through unchanged.
VALUE_MIGRATIONS: dict[str, dict[Any, Any]] = {
    "raw.time_correction.mode": {
        True: _MODE.SNAP.value,  # also 'increase'
        "increase": _MODE.SNAP.value,
        "delete_inversions": _MODE.CLEANUP.value,
        "interpolate_dup_time": _MODE.INTERPOLATE_DUP.value,
        None: _MODE.MASK.value,
        False: _MODE.OFF.value,
    },
    "write.nc.overwrite_db": {None: _OVERWRITE.APPEND.value, "": _OVERWRITE.APPEND.value},
    "write.tsv.split_period": {"": None},
    "processing.pressure.bad_p_at_bursts_starts_period": {"": None},
}

#: Every known legacy key (mapped, removed or override-only).
_KNOWN: frozenset[str] = frozenset((*OLD_TO_NEW, *REMOVED, *OVERRIDE_ONLY))


def _prefixes(key: str) -> tuple[str, ...]:
    """All proper dotted prefixes of *key* (``a.b.c`` → ``a``, ``a.b``)."""
    parts = key.split(".")
    return tuple(".".join(parts[:i]) for i in range(1, len(parts)))


#: Container paths of legacy keys; a consumed section at one of these is dropped.
_SECTIONS: frozenset[str] = frozenset(prefix for key in _KNOWN for prefix in _prefixes(key))


def _set_path(root: dict, dotted: str, value: Any) -> None:
    """Assign *value* at *dotted*, creating intermediate mappings."""
    *parents, leaf = dotted.split(".")
    node = root
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = value


def _rename_value(target: str, value: Any) -> Any:
    """Apply :data:`VALUE_MIGRATIONS` for *target*; unknown/unhashable values pass through."""
    if not (renames := VALUE_MIGRATIONS.get(target)):
        return value
    try:
        return renames.get(value, value)
    except TypeError:  # unhashable value: never a renamed scalar
        return value


def _migrate_node(node: Mapping, prefix: str, root: dict, local: dict) -> None:
    """Walk one mapping level: legacy keys go to *root*, unknown ones stay in *local*."""
    for key, value in node.items():
        dotted = f"{prefix}{key}"
        if dotted in REMOVED or dotted in OVERRIDE_ONLY:
            continue
        if (target := OLD_TO_NEW.get(dotted)) is not None:
            _set_path(root, target, _rename_value(target, copy.deepcopy(value)))
        elif value is None and dotted in _SECTIONS:
            continue  # null legacy section carries no settings
        elif isinstance(value, Mapping):
            child: dict = {}
            _migrate_node(value, f"{dotted}.", root, child)
            # Keep unknown mappings (even empty ones), drop consumed legacy sections.
            if child or (not value and dotted not in _SECTIONS):
                local[key] = child
        else:
            local[key] = copy.deepcopy(value)


def migrate_mapping(old: Mapping) -> dict:
    """Migrate a nested old-model mapping into the unified stage model.

    Returns a new plain ``dict``; *old* is never mutated.  Unknown keys survive.
    """
    new: dict = {}
    _migrate_node(old, "", new, new)
    return new


def _collect_legacy(node: Mapping, prefix: str, found: list[str]) -> None:
    """Append dotted known legacy keys of *node* to *found* (a known key is a leaf)."""
    for key, value in node.items():
        dotted = f"{prefix}{key}"
        if dotted in _KNOWN:
            found.append(dotted)
        elif isinstance(value, Mapping):
            _collect_legacy(value, f"{dotted}.", found)


def legacy_keys(old: Mapping) -> list[str]:
    """Sorted dotted legacy keys present in *old* (mapped, removed or override-only)."""
    found: list[str] = []
    _collect_legacy(old, "", found)
    return sorted(found)


def prune_legacy(node: MutableMapping) -> list[str]:
    """Delete known legacy leaves from a parsed document in place; return dropped paths.

    Legacy containers left empty by the deletion are dropped too; unknown
    hand-edited extras survive.  The run-YAML write layer prunes before merging
    a patch, so replaced spellings (``input.time_ranges``) never sit next to
    their replacements (``raw.time_ranges``) in a saved file.
    """
    dropped: list[str] = []

    def _walk(current: MutableMapping, prefix: str) -> None:
        for key in list(current):
            dotted = f"{prefix}{key}"
            if dotted in _KNOWN:
                del current[key]
                dropped.append(dotted)
            elif isinstance(current[key], Mapping):
                _walk(current[key], f"{dotted}.")
                if not current[key] and dotted in _SECTIONS:
                    del current[key]

    _walk(node, "")
    return sorted(dropped)


def migrate_document(old: Mapping) -> tuple[dict, list[str]]:
    """Migrate *old* and report which of its keys were dropped as removed.

    :returns: ``(new_document, removed_present)`` with *removed_present* sorted.
    """
    legacy = legacy_keys(old)
    return migrate_mapping(old), [key for key in legacy if key in REMOVED]


def migrate_if_legacy(doc: Mapping | None, *, source: str = "") -> dict | None:
    """Migrate *doc* in memory when it still uses legacy keys (transition window).

    Returns the same mapping object when nothing is legacy (fast path), so
    callers never copy on the normal path.  ``cli.process_loading_yaml``
    persists the migrated YAML on the next Run, after which this read path can
    be removed.
    """
    if not isinstance(doc, Mapping) or not legacy_keys(doc):
        return doc
    new, removed = migrate_document(doc)
    lf.warning(
        "Legacy config{} migrated in memory (run scripts/migrate_configs.py to persist){}",
        f" {source}" if source else "",
        f"; removed keys: {removed}" if removed else "",
    )
    return new


#: First segment of every legacy key: an override starting with one is old-spelling.
LEGACY_ROOTS: frozenset[str] = frozenset(key.split(".")[0] for key in _KNOWN)


def override_hint(key: str) -> str | None:
    """New spelling for an old-style override key, or ``None`` when not legacy.

    *key* may carry a Hydra prefix (``+``/``++``/``~``) and an ``=value`` tail;
    only the dotted name is inspected.
    """
    name = key.split("=", 1)[0].lstrip("+~")
    if name.split(".", 1)[0] not in LEGACY_ROOTS:
        return None
    if (target := OVERRIDE_ONLY.get(name)) is not None:
        return target
    if (target := OLD_TO_NEW.get(name)) is not None:
        return target
    if name in REMOVED:
        return "<removed: no effect anywhere>"
    for known, target in sorted(
        (*OLD_TO_NEW.items(), *OVERRIDE_ONLY.items()), key=lambda item: -len(item[0])
    ):
        if name.startswith(known + "."):
            return f"{target}{name[len(known) :]}"
    return "<removed section>"


def raise_on_legacy_overrides(keys) -> None:
    """Reject old-spelling override names with the new path in one error."""
    hints = {str(key).split("=", 1)[0]: hint for key in keys if (hint := override_hint(str(key))) is not None}
    if hints:
        details = "; ".join(f"{name} → {hint}" for name, hint in hints.items())
        raise ValueError(
            f"Old config override spelling is not accepted: {details}. "
            "Run scripts/migrate_configs.py or use the new paths."
        )
