"""Reload processed GUI tabs from their updated run YAMLs after Run."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

from utils import log_init

from tcm import config, config_yaml, format, to_omegaconf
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


def _norm_edge(value: Any) -> str:
    """Comparable text of one window edge (space and ``T`` spellings are equal)."""
    return str(value).strip().replace(" ", "T")


def _set_cell(sheet: Any, iid: Any, col: int, value: Any) -> None:
    """Write one tksheet cell by tree iid (tracked writer, no redraw)."""
    if (row := sheet._row_map().get(iid)) is None:
        return
    with suppress(Exception):
        sheet.sh.set_cell_data(row, col, value, redraw=False)


def _set_input_path(sheet: Any, path: str) -> None:
    """Point the sheet's ``raw.path`` cell and loaded cfg at *path*."""
    if isinstance(getattr(sheet, "_cfg", None), dict):
        cli_cfg.set_path(sheet._cfg, "raw.path", path)
    iid = next((i for i, m in sheet._meta.items() if m.get("type") == "input"), None)
    if iid is not None:
        _set_cell(sheet, iid, 0, path)


def _replace_auto_time_ranges(sheet: Any, old: list[str], new: list[str]) -> bool:
    """Replace ``raw.time_ranges`` cells only while they still mirror *old* (auto value).

    Hand-edited cells (a real crop) never match and stay untouched; empty cells keep
    their ghost default, which follows the new held window.
    """
    iid = sheet._time_ranges_iid()
    if iid is None:
        return False
    meta = sheet._meta[iid]
    n_cols = sheet._own_cols(meta)
    cells = [sheet._cell_str(iid, j) for j in range(n_cols)]
    if [_norm_edge(v) for v in cells if v] != [_norm_edge(v) for v in old if v]:
        return False
    for j in range(n_cols):
        _set_cell(sheet, iid, j, new[j] if j < len(new) else "")
    return True


def apply_data_edges(app: Any, sheet: Any, data: Path, edges: list[str] | None) -> None:
    """Refresh one tab after its corrected data file was renamed / its edges changed.

    Called on the Tk main thread with the result of a durable repair.  The tab
    maps follow the run YAML (which :func:`tcm.repair.commit_data_edges` may
    have retargeted), the ``raw.path`` cell and cfg point at the new data file,
    the held data window is updated, and an auto-written ``raw.time_ranges``
    (still equal to the old window) is replaced by the new default while a user
    crop survives.  Tint, ghost defaults, validations and the plot then follow
    the same holders; the old path's row-time map is dropped and the current view
    is re-requested.
    """
    data = Path(data)
    new_edges = [str(v).strip() for v in (edges or []) if v is not None and str(v).strip()]
    old_edges = [
        str(v)
        for v in (getattr(sheet, "_edge_time_range", None) or getattr(sheet, "_data_time_ranges", None) or [])
    ]
    old_path = str(to_omegaconf.select_path(getattr(sheet, "_cfg", {}) or {}, "raw.path") or "")
    stem = getattr(sheet, "_page_stem", "")
    yp = (getattr(app, "_yaml_paths", {}) or {}).get(stem)
    if (new_yp := yp if yp and Path(yp).is_file() else config_yaml.find_run_yaml(data)) is not None:
        if new_yp.stem != stem:
            _rebind_tabs(app, {stem: str(new_yp)})

    _set_input_path(sheet, str(data))
    if new_edges:
        sheet._data_time_ranges = list(new_edges)
        if getattr(sheet, "_edge_time_range", None) is not None:
            sheet._edge_time_range = list(new_edges)
    if new_edges and _replace_auto_time_ranges(sheet, old_edges, new_edges):
        if isinstance(getattr(sheet, "_cfg", None), dict):
            config_yaml.replace_auto_window(sheet._cfg, old_edges, new_edges)
        sheet._time_ranges_overlay = None
        sheet._newly_generated_overlay = False
        _lf.info("Tab {}: auto time_ranges replaced by {}", stem, new_edges)

    for name in (
        "_apply_placeholders",
        "_apply_time_ranges_tint",
        "_apply_combine_tint",
        "_apply_validations",
        "_apply_node_label_colors",
    ):
        with suppress(Exception):
            getattr(sheet, name)()
    with suppress(Exception):
        sheet.sh.redraw()

    # Plot caches key on (path, mtime): forget the old path and rebuild the view.
    if old_path and old_path != str(data):
        with suppress(Exception):
            from meta_finder.data_proc_funcs import forget_burst_times

            from tcm._xr.plot import forget_row_time_map

            forget_row_time_map(old_path)
            forget_burst_times(Path(old_path))
    with suppress(Exception):
        sheet._invalidate_base_cache()
        sheet._schedule_time_plot()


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
            config_root=config.Config,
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
