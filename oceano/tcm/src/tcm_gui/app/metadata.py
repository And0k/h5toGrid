"""Device metadata I/O + allowed-dir for :class:`tcm_gui.app.App` — mixin.

Device metadata I/O (``_load_device_meta``/``_write_metadata``) + allowed-dir confinement.
"""

from __future__ import annotations

from contextlib import suppress
from pathlib import Path

from utils import log_init
from utils import paths as upaths

from tcm import format, paths, to_omegaconf

from ..results import DeviceMeta

_lf = log_init.LoggingStyleAdapter(__name__)


class AppMetadataMixin:
    """Device metadata I/O (``_load_device_meta``/``_write_metadata``) + allowed-dir confinement."""

    def _device_anchors(self) -> list[Path]:
        """All anchor ``_raw`` dirs for the current path-field value.

        meta_finder discovery (multi-``_raw`` scan) with the single-anchor
        fallback; ``[]`` when the field is empty or discovery fails.
        """
        p = self._path_field.get().strip()
        if not p:
            return []
        # The field may hold a composite/regex selection: only its root is a
        # filesystem path (`\(` would otherwise become a directory separator).
        p_path = Path(upaths.path_root(p)).expanduser().absolute()
        try:
            from tcm.anchors import _anchors_via_meta_finder

            if (mf := _anchors_via_meta_finder(p_path)) is not None:
                return mf
        except Exception:
            pass
        return [paths.find_dir_raw_absolute(p_path)]

    def _resolve_allowed_dir(self, p: str) -> str:
        """Root for bare-path auto-linking from the field value *p*.

        Device dir of the scanned anchors — their common parent for
        multi-device scans (narrowing to the first would drop the others);
        fallback ``paths.link_root`` — the anchor ``_raw``'s parent when the
        value points into one.
        """
        device_dirs = [a.parent for a in self._device_anchors()]
        root = (
            device_dirs[0]
            if len(device_dirs) == 1
            else paths.common_ancestor(device_dirs)
            if device_dirs
            else None
        )
        if root is None:
            root = paths.link_root(Path(p)) if p else Path()
        return str(root)

    def _allowed_dir(self) -> str:
        """Allowed dir at call time — cached per field value.

        Device_dir changes with re-browse / ``raw.path`` edits, so the cache
        key is the field value itself; per-poll callers stay cheap.
        """
        p = self._path_field.get()
        if p != self._allowed_dir_key:
            self._allowed_dir_key = p
            self._allowed_dir_val = self._resolve_allowed_dir(p)
        return self._allowed_dir_val

    def _load_device_meta(self) -> tuple[dict | None, Path | None, Path | None]:
        """Resolve device dir + ``info_devices.yaml`` path + parsed content.

        Returns ``(device_meta, ddir, metadata_path)`` — all ``None`` when
        resolution fails.  Single source for scan + write paths (DRY).
        Handles parent-dir selection via filtered ``find_device_dirs``: when
        ``p`` is a cruise/parent dir containing ``_raw`` descendants, merges
        metadata from all anchors and returns the first anchor's dir/path for
        display/default-save.  ``path_field`` itself stays as user typed.
        """
        try:
            from meta_finder import io_info_files
            from meta_finder.config import DEVICES_FILE_NAME, DEVICES_FILE_NAME_YAML

            if anchors := self._device_anchors():
                p_path = Path(upaths.path_root(self._path_field.get().strip())).absolute()
                # anchors are _raw dirs; device_dir = parent
                merged: dict = {}
                first_ddir: Path | None = None
                first_cand: Path | None = None
                for anchor in anchors:
                    ddir = anchor.parent
                    if first_ddir is None:
                        first_ddir = ddir
                    for nm in (DEVICES_FILE_NAME_YAML, DEVICES_FILE_NAME):
                        cand = ddir / nm
                        if first_cand is None and ddir == first_ddir:
                            first_cand = cand
                        if cand.is_file():
                            try:
                                part = io_info_files.read_metadata_file(cand)
                            except Exception:
                                continue
                            # Merge per device, per station
                            for k, v in part.items():
                                if k not in merged:
                                    merged[k] = v
                                elif isinstance(v, dict) and isinstance(merged[k], dict):
                                    # Merge stations, preserve existing
                                    for sk, sv in v.items():
                                        if sk not in merged[k]:
                                            merged[k][sk] = sv
                            break
                if merged:
                    return DeviceMeta(merged, first_ddir, first_cand)
                if first_ddir is not None:
                    if first_cand is None:
                        first_cand = first_ddir / DEVICES_FILE_NAME_YAML
                    return DeviceMeta(None, first_ddir, first_cand)
                # Fallback single-anchor (legacy)
                ddir = paths.find_dir_raw_absolute(p_path).parent
                for nm in (DEVICES_FILE_NAME_YAML, DEVICES_FILE_NAME):
                    cand = ddir / nm
                    if cand.is_file():
                        return DeviceMeta(io_info_files.read_metadata_file(cand), ddir, cand)
                return DeviceMeta(None, ddir, ddir / DEVICES_FILE_NAME_YAML)
        except Exception:
            pass
        return DeviceMeta()

    def _write_meta_group(self, device_dir: Path, info_path: Path, group_content: dict) -> None:
        """Merge + write one device group, mark clean on success. Shared by single-file and multi-anchor paths."""
        if not group_content:
            return
        try:
            from meta_finder import io_info_files
            from meta_finder.create_info_files import _merge_device_metadata

            existing: dict = {}
            if info_path.is_file():
                try:
                    existing = io_info_files.read_metadata_file(info_path)
                except Exception:
                    _lf.warning("Failed to read {} — will overwrite", info_path, exc_info=True)
            if existing:
                merged = _merge_device_metadata(existing, group_content)
                # Forced-dirty overwrite: user edits win over existing file values
                for pcid, sids in group_content.items():
                    for sid, arr in sids.items():
                        if pcid in merged and isinstance(merged[pcid], dict):
                            merged[pcid][sid] = arr
                        else:
                            merged[pcid] = {sid: arr}
            else:
                merged = group_content
            io_info_files.write_metadata_file(device_dir, info_path, merged)
            _lf.info("Wrote metadata for {} to {}", ", ".join(group_content), info_path)
            for cs in self._pages.values():
                # Only mark clean for stems that contributed to this group
                try:
                    dp = (
                        to_omegaconf.select_path(cs._cfg, "raw.path", "") if hasattr(cs, "_cfg") else ""
                    )
                    ad = paths.anchor_for_fs_path(Path(dp).parent) if dp else None
                    dd = ad.parent if ad and ad.name.lower() == "_raw" else None
                    if hasattr(cs, "get_metadata_path"):
                        mp = cs.get_metadata_path()
                        in_group = dd == device_dir or (mp and Path(mp) == info_path)
                    else:
                        in_group = dd == device_dir
                    if in_group and getattr(cs, "is_metadata_dirty", False) and cs.is_metadata_dirty():
                        cs.mark_metadata_clean()
                        with suppress(Exception):
                            cs._apply_metadata_dirty_label()
                            cs._apply_validations()
                            cs.sh.redraw()
                except Exception:
                    pass
        except Exception:
            _lf.exception("Failed to write metadata to {}", device_dir)

    def _resolve_write_target(self, browsed: Path | None, anchors: list[Path], p_str: str, cs) -> Path | None:
        """Device dir a page writes to — the browsed file's parent, else the page's ``_raw`` anchor.

        Single discovery for both write modes: a browsed ``info_devices.yaml``
        pins every page to its parent; otherwise each page resolves its own
        anchor from ``raw.path``, falling back to the scan's first anchor /
        ``_raw`` lookup and finally to the device-meta probe.
        """
        if browsed is not None:
            return browsed.parent
        anchor: Path | None = None
        try:
            data_path = to_omegaconf.select_path(cs._cfg, "raw.path", "") if hasattr(cs, "_cfg") else ""
            anchor = paths.anchor_for_fs_path(Path(data_path).parent) if data_path else None
        except Exception:
            anchor = None
        if anchor is None or anchor.name.lower() != "_raw":
            anchor = (
                anchors[0]
                if anchors
                else paths.find_dir_raw_absolute(Path(p_str).absolute())
                if p_str
                else None
            )
        return (
            anchor.parent
            if anchor is not None and anchor.name.lower() == "_raw"
            else self._load_device_meta().device_dir
        )

    def _write_metadata(self) -> None:
        """Write edited ``metadata`` rows back to ``info_devices.yaml``.

        Collects per-stem 11-arrays from dirty ``metadata*`` nodes, merges into
        the device file via ``meta_finder`` (preserving other devices), and
        marks metadata clean on success.  Also writes autofilled metadata when
        the device file doesn't exist yet (dirty flag is True after load for
        autofilled metadata; the existence check covers edge cases).
        Frozen build includes ``meta_finder``
        (see ``pyproject.toml: tcm`` feature + ``tcm_gui.spec``).
        """
        # Resolve the target info_devices.yaml path(s) — parent-dir may have multiple anchors
        browsed: Path | None = next(
            (Path(cs.get_metadata_path()) for cs in self._pages.values() if cs.get_metadata_path().strip()),
            None,
        )
        # Per-anchor write when parent dir selected (multiple _raw)
        _pf = getattr(self, "_path_field", None)
        try:
            p_str = _pf.get().strip() if _pf and hasattr(_pf, "get") else ""
        except Exception:
            p_str = ""
        anchors: list[Path] = []
        if p_str and not browsed:
            try:
                from tcm.anchors import _anchors_via_meta_finder

                _mf = _anchors_via_meta_finder(Path(p_str).absolute())
                anchors = _mf if _mf is not None else []
            except Exception:
                anchors = []
        if browsed is not None and anchors and len(anchors) > 1:
            _lf.debug("Browsed info file overrides multi-anchor parent — single write to {}", browsed)
        from meta_finder.config import DEVICES_FILE_NAME_YAML as _Y

        # Group dirty pages by device dir; dedup by actual VALUES so synced tabs
        # with identical metadata don't write duplicate setups (first wins).
        groups: dict[Path, dict[str, dict[str, list]]] = {}
        _seen: set[tuple[Path, str, str, tuple]] = set()
        for stem, cs in self._pages.items():
            try:
                pcid = format.to_pcid_from_name(format.stem_to_pcid(stem))
            except Exception:
                continue
            device_dir = self._resolve_write_target(browsed, anchors, p_str, cs)
            if device_dir is None:
                continue
            info_path = browsed or device_dir / _Y
            is_dirty = getattr(cs, "is_metadata_dirty", False) and cs.is_metadata_dirty()
            if not is_dirty and info_path.is_file():
                continue  # nothing edited and the file already exists → no write
            meta_map = cs.get_edited_metadata_map() if hasattr(cs, "get_edited_metadata_map") else {}
            if not meta_map:
                continue
            group = groups.setdefault(device_dir, {})
            for sid, arr in meta_map.items():
                _key = (device_dir, pcid, sid, tuple(arr) if arr else ())
                if _key in _seen:
                    continue
                _seen.add(_key)
                group.setdefault(pcid, {})[sid] = arr

        for device_dir, group_content in groups.items():
            self._write_meta_group(device_dir, browsed or device_dir / _Y, group_content)
