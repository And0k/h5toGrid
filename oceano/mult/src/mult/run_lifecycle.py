"""Run lifecycle: the gate, the pre-write, and the post-run reload.

Tk sources: ``tcm_gui/app/run.py`` (``_update_run_btn_state``/``_on_run``/
``_write_coefs``), ``app/pages.py:_on_run_done``, ``app/reload.py``
(``compose_reload_cfg``/``reload_tab_after_run``). The writes themselves are
``tcm.config_yaml``'s and :mod:`mult.metadata`'s — this module only decides
*whether*, *what* and *when*.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tcm import config_yaml, format, to_omegaconf
from utils import log_init

lf = log_init.LoggingStyleAdapter(__name__)


def blocking(trigger_states: Mapping[str, str]) -> list[str]:
    """Kinds whose trigger is *incomplete* — they block Run (Tk ``calib_blocking``).

    ``empty`` and ``ready`` never block: an untyped trigger is simply not applied,
    and a ready one has already produced its coefficients.
    """
    return [kind for kind, state in sorted(trigger_states.items()) if state == "incomplete"]


def config_patch(cfg: Any) -> dict[str, Any]:
    """The edited config as a merge patch (a ``DictConfig`` or a plain dict).

    The workbench sheet edits a *resolved* config, so every leaf it carries is the
    user's state — the whole tree is the patch.  ``control``/``defaults``/``hydra``
    are per-invocation artifacts, never probe state: ``control`` carries the phase
    stop and plot source (passed per call, like the old ``program`` block, which was
    dropped here for the same reason).
    """
    from mult.config_tree import plain

    return {k: v for k, v in plain(cfg).items() if k not in ("control", "defaults", "hydra")}


def write_configs(entries: Sequence[ConfigWrite]) -> list[str]:
    """Dirty rows only, through :func:`tcm.config_yaml.update_run_yaml`.

    A clean row is already on disk and a row whose YAML is gone cannot be written —
    both are skipped, and the written paths are returned so the caller can re-arm
    exactly those rows.
    """
    written = []
    for entry in entries:
        if not entry.dirty:
            continue
        path = Path(entry.yaml_path)
        if not path.is_file():
            lf.debug("skip config write for {}: no run YAML at {}", entry.stem, path)
            continue
        config_yaml.update_run_yaml(path, config_patch(entry.cfg))
        written.append(entry.yaml_path)
    if written:
        lf.info("pre-write: {} run YAML(s) updated", len(written))
    return written


def compose_reload_cfg(prev: Any, disk: Any) -> dict[str, Any]:
    """Post-Run config: *disk* deep-merged over the scan-time *prev*.

    Ported from ``tcm_gui.app.reload.compose_reload_cfg`` — that module's package
    imports ``tksheet``, so the merge is restated over the headless-safe
    ``tcm.config_yaml._deep_merge`` and pinned by a test.  When the on-disk YAML no
    longer carries ``coefficients.corrections`` the block is **dropped**: a
    successful pipeline consumes those one-shot triggers, and leaving them on
    screen would invite a second application.
    """
    merged = copy.deepcopy(config_patch(prev))
    if isinstance(disk, Mapping):
        disk_corrections = to_omegaconf.select_path(disk, "coefficients.corrections")
        config_yaml._deep_merge(merged, copy.deepcopy(dict(disk)))
        prepare = to_omegaconf.select_path(merged, "coefficients")
        if not disk_corrections and isinstance(prepare, dict):
            prepare.pop("corrections", None)
    return merged


def reloadable(
    stem: str, processed: Sequence[str], dirty_cfg: bool = False, dirty_meta: bool = False
) -> bool:
    """True when *stem* finished and carries no unsaved edits (Tk reload rule).

    Reloading a dirty row would discard the user's in-memory edits, so an edited row
    is never reloaded even when its probe completed.  Identity is the canonical pcid
    on both sides, because the pipeline reports probes, not run-YAML stems.
    """
    done = {_pcid_of(p) for p in processed}
    return _pcid_of(stem) in done and not (dirty_cfg or dirty_meta)


def _pcid_of(stem: str) -> str:
    """Canonical pcid for a run-YAML stem; the raw stem when it cannot be parsed."""
    try:
        return format.to_pcid_from_name(format.stem_to_pcid(stem))
    except Exception:  # noqa: BLE001 — an unparseable stem keeps its own name as identity
        return stem


def split_result(result: Any) -> tuple[list[str], list[str]]:
    """``processing.run``'s return → ``(processed, failed)``.

    The pipeline returns ``(processed_pcids, failed_pcids, last_cfg, collected, …)`` —
    the length varies with the stage (``None`` for binary inputs, 4 or 6 otherwise) —
    so only the two leading lists are read; anything else is empty, not an error.
    """
    if isinstance(result, (tuple, list)) and len(result) >= 2:
        return list(result[0] or ()), list(result[1] or ())
    return [], []


@dataclass(frozen=True, slots=True)
class ConfigWrite:
    """One row's contribution to the pre-write (read on the main thread)."""

    stem: str
    yaml_path: str
    cfg: Any
    dirty: bool = False


@dataclass(frozen=True, slots=True)
class PreRun:
    """The pre-run verdict — ``ok`` means the Run may be submitted."""

    ok: bool
    written: tuple[str, ...] = ()
    meta_written: tuple[str, ...] = ()
    blocked: tuple[str, ...] = ()
    error: str = ""

    @property
    def written_stems(self) -> tuple[str, ...]:
        return tuple(p for p in self.written)


def pre_run(
    trigger_states: Mapping[str, str] | None = None,
    configs: Sequence[ConfigWrite] = (),
    meta_entries: Sequence[Any] = (),
    exists: Mapping[str, bool] | None = None,
) -> PreRun:
    """Gate → write configs → write metadata, in that order, before any submit.

    A blocking trigger stops the sequence before the first write (no half-written
    session); a failing write aborts the Run rather than processing stale YAML — the
    failure is logged with ``lf.exception`` and returned, never raised into the UI.
    """
    from mult import metadata

    if blocked := blocking(trigger_states or {}):
        lf.warning("Run blocked by incomplete trigger(s): {}", ", ".join(blocked))
        return PreRun(ok=False, blocked=tuple(blocked))
    try:
        written = tuple(write_configs(configs))
        groups = metadata.group_for_write(meta_entries)
        meta_written = tuple(path for path, _ in metadata.write_metadata(groups, exists or {}))
    except Exception as exc:  # noqa: BLE001 — a write failure is a verdict, not a crash
        lf.exception("Run pre-write failed")
        return PreRun(ok=False, error=str(exc))
    return PreRun(ok=True, written=written, meta_written=meta_written)
