"""Reload processed GUI tabs from their updated run YAMLs after Run."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

from utils import log_init

from tcm import config_yaml, format, schema
from tcm_gui import cli_cfg
from tcm_gui._i18n import STRINGS as _S
from tcm_gui._i18n import fmt_status
from tcm_gui.const import set_widget_meta

from .close import dirty_flags

_lf = log_init.LoggingStyleAdapter(__name__)


def meta_for_stem(stem: str, device_meta: dict | None) -> list | None:
    """Return device metadata groups for *stem* from parsed device metadata."""
    if device_meta is None:
        return None
    try:
        pcid = format.to_pcid_from_name(format.stem_to_pcid(stem))
    except Exception:
        return None
    # Try normalized keys (meta_finder stores normalized ids)
    for cand in (pcid, pcid.replace("_", "")):
        if cand in device_meta:
            ent = device_meta[cand]
            if isinstance(ent, dict):
                groups = [[k, list(v)] for k, v in ent.items() if isinstance(v, (list, tuple))]
                return groups or None
            if isinstance(ent, (list, tuple)):
                return [[0, list(ent)]]
    return None


def _rebind_tabs(app: Any, rebinds: Mapping[str, str] | None) -> None:
    """Move processed tabs from a retired calibration stem to the normal YAML.

    All keyed maps are updated together (``_yaml_paths``, pages, frames, rail,
    muted set, current selection) so no orphan widgets are left behind.  A
    missing normal YAML keeps the old tab state with a warning.
    """
    for old, new_path_str in (rebinds or {}).items():
        if old not in app._tab_of:
            continue
        new_path = Path(new_path_str)
        if not new_path.is_file():
            _lf.warning("Rebound normal YAML missing for {}: {}", old, new_path)
            continue
        app._yaml_paths.pop(old, None)
        app._yaml_paths[new_path.stem] = new_path
        new = new_path.stem
        if new == old:
            continue
        frame = app._tab_of.pop(old, None)
        sheet = app._pages.pop(old, None)
        if frame is None or sheet is None:
            continue
        app._tab_of[new] = frame
        app._pages[new] = sheet
        if old in app._disabled_tabs:
            app._disabled_tabs.discard(old)
            app._disabled_tabs.add(new)
        if getattr(app, "_current", None) == old:
            app._current = new
        with suppress(Exception):
            app._rail.rename_tab(old, new)
        sheet._page_stem = new
        if isinstance(getattr(sheet, "_cfg", None), dict):
            sheet._cfg["_page_stem"] = new
        with suppress(Exception):
            set_widget_meta(frame, status=fmt_status(_S["tab.status"], path=new_path))
        _lf.info("Tab rebound {} -> {}", old, new)

    if hasattr(app, "_update_window_title"):
        app._update_window_title()


def reload_tab_after_run(app: Any, stem: str, sheet: Any, processed: set[str]) -> bool:
    """Reload one processed tab from the whole on-disk YAML.

    Only tabs whose probe completed successfully and that have no unsaved
    edits are rebuilt; the sheet then shows exactly the disk document plus
    resolved defaults/coefs, so keys deleted on disk disappear.  Post-run sync
    status is unknown, so reload intentionally omits ``sync_status``; the next
    scan refreshes it.
    """
    try:
        if not (yp := app._yaml_paths.get(stem)) or not yp.is_file():
            return False
        try:
            pcid = format.to_pcid_from_name(format.stem_to_pcid(stem))
        except Exception:
            return False
        if pcid not in processed:
            return False
        if any(dirty_flags(sheet)):
            _lf.info("Skipping post-run reload for tab {} with unsaved edits", stem)
            return False
        disk = config_yaml.load_run_cfg(yp)
        disk["_page_stem"] = stem
        if getattr(app, "_full_mode", False):
            cli_cfg.ensure_full_cfg(disk)
        device_meta_bundle = app._load_device_meta()
        device_meta = device_meta_bundle.content
        metadata_path = device_meta_bundle.path
        sheet.load(
            disk,
            full=getattr(app, "_full_mode", False),
            config_root=schema.Config,
            metadata=meta_for_stem(stem, device_meta),
            metadata_path=str(metadata_path) if metadata_path else None,
            preserve_plot=True,
        )
        return True
    except Exception:
        _lf.warning("Post-run reload failed for tab {}", stem, exc_info=True)
        return False


def reload_tabs_after_run(
    app: Any, processed: Iterable[str], rebinds: Mapping[str, str] | None = None
) -> int:
    """Apply calibration rebinds, then reload every eligible processed tab."""
    _rebind_tabs(app, rebinds)
    processed_pcids = set(processed or [])
    return sum(reload_tab_after_run(app, stem, sheet, processed_pcids) for stem, sheet in app._pages.items())
