"""Run/Pause/Resume path for :class:`tcm_gui.app.App` — mixin.

Run/Pause/Resume driver + pre-Run writes (coefs YAML, instant-apply triggers).
"""

from __future__ import annotations

from contextlib import suppress
from pathlib import Path
from typing import Any

from utils import log_init

from tcm import config_yaml

from .._i18n import (
    STRINGS as _S,
)  # Chrome with auto-detection of OS locale if LANG=auto
from ..sheet import ConfigSheet

_lf = log_init.LoggingStyleAdapter(__name__)


def _is_ctrl_pressed() -> bool:
    """Delegate to the browse-button helper so module/test patches are honoured."""
    try:
        import tcm_gui._browse_button as _bb

        fn = getattr(_bb, "_is_ctrl_pressed", None)
        if callable(fn):
            return bool(fn())
    except Exception:
        pass
    return False


def _retarget_generated_yaml(app: Any, stem: str, yp: Path, time_ranges: Any) -> str:
    """Rename a newly generated YAML to match ``time_ranges[0]``'s date prefix.

    The pre-write backup keeps the old stem, so only the live config moves (the
    backup is the pre-rename state).  A target collision or an OS error leaves
    the name unchanged rather than risking an overwrite.  All tab-keyed maps
    move with the stem via :func:`tcm_gui.app.reload._rebind_tabs`.
    """
    if not config_yaml.date_prefix(time_ranges):
        return stem
    new_stem = config_yaml.dated_run_yaml_stem(yp.stem, time_ranges)
    new_path = yp.with_name(new_stem + yp.suffix)
    if new_stem == yp.stem or new_path.exists():
        if new_stem != yp.stem:
            _lf.warning("Cannot rename {} to {} — target exists", yp.name, new_path.name)
        return stem
    try:
        yp.rename(new_path)
    except OSError:
        _lf.warning("Could not rename {} to {}", yp.name, new_path.name, exc_info=True)
        return stem
    app._yaml_paths.pop(stem, None)
    app._yaml_paths[new_stem] = new_path
    if hasattr(app, "_tab_of"):
        from . import reload as _reload

        _reload._rebind_tabs(app, {stem: str(new_path)})
    return new_stem


class AppRunMixin:
    """Run/Pause/Resume driver + pre-Run writes (coefs YAML, instant-apply triggers)."""

    def _update_run_btn_state(self) -> None:
        """Enable Run iff runnable pages exist (muted tabs excluded like on Run)."""
        runnable = [cs for s, cs in self._pages.items() if s not in self._disabled_tabs]
        ok = (
            bool(runnable)
            and all(cs.is_path_valid() and cs.is_dates_valid() for cs in runnable)
            and not any(cs.calib_blocking() for cs in runnable)
        )
        self._run_btn.config(state="normal" if ok else "disabled")

    def _raise_overlays(self) -> None:
        """Root `<Configure>` stacking: Run above pages, open anchor list above Run.

        A blind Run lift covered a tall open dropdown after every resize —
        the list opens downward from the top row and can reach the floating
        Run button.
        """
        with suppress(Exception):
            self._run_btn.lift()
        with suppress(Exception):
            self._log_debug_cb.lift()
        try:
            mt = self._path_field.sh.MT
            if mt.dropdown.open and mt.dropdown.window is not None:
                mt.dropdown.window.lift()
        except Exception:
            pass

    def _on_run(self, event=None, ctrl=False) -> None:
        # Ctrl+click forces a splice (overwrite) run instead of the default append.
        if not ctrl:
            try:
                ctrl = bool(getattr(event, "state", 0) & 0x0004)
            except Exception:
                ctrl = False
        if not ctrl:
            ctrl = _is_ctrl_pressed()
        if self.wk.busy:
            gate = self.rt.pause_gate
            (gate.resume if gate.paused else gate.pause)()
            self._run_btn.config(text=_S["run_btn.resume"] if gate.paused else _S["run_btn.pause"])
            return
        # Removed/muted tabs never run: removed left _pages, muted stay visible but skip save+stems.
        stems = [s for s in self._pages if s not in self._disabled_tabs]
        if (
            not stems
            or not all((cs := self._pages[s]).is_path_valid() and cs.is_dates_valid() for s in stems)
            or any(self._pages[s].calib_blocking() for s in stems)
        ):
            return
        try:
            _new_stems: list[str] = []
            for s in stems:
                _ns = self._write_coefs(s, self._pages[s])
                _new_stems.append(_ns if _ns else s)
            stems = _new_stems
            self._write_metadata()
        except Exception as exc:
            _lf.exception("Run pre-write failed")
            self._surface_error(exc, _S.get("error.run", "Run: {p}"))
            self._fail_stage_tree()
            return
        self._clear_log()  # resets _error_active + hides tip
        self._reader = None  # reopen the journal for this run
        self._stage_tree_h = 0
        self._run_active = True
        self._run_followed_cfg = None
        if (chunk := getattr(self.rt, "progress_chunk", None)) is not None:
            chunk.set(0, 0, "")  # no stale count from the previous run
        if getattr(self, "_stage_tree", None) is not None:
            try:
                stem = getattr(self, "_current", None)
                plan, subs = self._stage_plan_for(stem)
                self._point_stage_tree(stem, self._pcid_of(stem), plan=plan, write_subs=subs, fresh=True)
            except Exception:
                pass
        self._cfg_detail = ""
        self._run_btn.config(text=_S["run_btn.pause"])
        self.rt.progress_bank.run_start(stems)
        self._set_overall_text(_S["status.starting"])
        self._set_path_lbl_progress(0, "")
        self.rt.run_summary = ""
        # Search stays visible but cannot start a second (ignored) pipeline:
        # the drop-down list remains expandable, picks are muted.  No cursor
        # change — Run keeps the UI inspectable and metadata editable.
        self._set_search_locked(True)
        try:
            self.wk.run(
                self._path_field.get(),
                stems,
                overwrite_db="splice" if ctrl else None,
            )
        except BaseException:
            self._run_active = False
            self._set_search_locked(False)
            raise

    def _write_coefs(self, stem: str, cs: ConfigSheet) -> str:
        """Write sheet edits back to the run YAML — only if user changed something.

        ``input.path`` + ``input.coefs`` keep their dedicated write path (flat
        coefs contract of :func:`config_yaml.update_coefs_in_run_yaml`). Every
        other non-default leaf — ``input.calib``/``input.time_ranges`` (visible
        in simple mode too) plus ``out``/``filter``/``proc``/``program`` — comes
        from the generic :meth:`ConfigSheet.get_edited_full` (``sections=None``),
        merged by :func:`config_yaml.update_run_yaml`.

        :returns: the tab stem, possibly renamed when a newly generated config
            follows its persisted ``input.time_ranges[0]`` date prefix.
        """
        overlay_pending = bool(getattr(cs, "_newly_generated_overlay", False))
        newly_generated = bool(getattr(cs, "_newly_generated_config", False))
        if not cs.is_dirty and not overlay_pending:
            return stem
        if not (yp := self._yaml_paths.get(stem)):
            return stem
        coefs, dates, path = cs._current_state()
        coefs_date = getattr(cs, "get_coefs_date", lambda: "")()
        coefs_node: dict = dict(coefs)
        if dates:
            coefs_node["dates"] = dates
        if coefs_date:
            coefs_node["date"] = coefs_date
        patch: dict = {}
        if path:
            patch.setdefault("input", {})["path"] = path
        if coefs_node:
            patch.setdefault("input", {})["coefs"] = coefs_node
        if callable(get_full := getattr(cs, "get_edited_full", None)):
            for sec, sub in (get_full(None) or {}).items():
                if sub:
                    patch.setdefault(sec, {}).update(sub)
        if overlay_pending and not cs.is_dirty:
            # Automatic endpoint overlay is the only change — never spill
            # unrelated default-valued leaves into the YAML.
            tr = (patch.get("input") or {}).get("time_ranges")
            patch = {"input": {"time_ranges": tr}} if tr else {}
        if not patch:
            cs.mark_clean()
            cs._newly_generated_overlay = False
            cs._newly_generated_config = False
            cs._time_ranges_overlay = None
            return stem
        if newly_generated:
            config_yaml.update_run_yaml(yp, patch, newly_generated=True)
            stem = _retarget_generated_yaml(self, stem, yp, (patch.get("input") or {}).get("time_ranges"))
        else:
            config_yaml.update_run_yaml(yp, patch)
        cs.mark_clean()
        cs._newly_generated_overlay = False
        cs._newly_generated_config = False
        cs._time_ranges_overlay = None
        return stem

    def _on_instant_apply(self, stem: str, kind: str) -> None:
        """Apply data-independent calib in-sheet (no YAML write — Run persists).

        Each trigger applies fully on its own and clears only its own cells:
        ``g0xyz`` computes ``Rz`` from sheet Ag/Cg/g0xyz; ``coordinates``
        shifts ``azimuth_shift_deg`` by magnetic declination; ``azimuth_add``
        adds its manual offset. Coefs stay dirty for Run pre-write.
        """
        from tcm_gui.sheet import instant_calib as _ic

        cs = self._pages.get(stem)
        if cs is None:
            return
        tip = f"input.calib.{kind}"
        try:
            # Add to the *live* coefficient, never the changed-only diff: an
            # unedited loaded value is absent from get_edited_coefs().
            base = float(cs.current_coef("azimuth_shift_deg", 0) or 0)
            if kind == "g0xyz":
                cells = cs.get_instant_cells("g0xyz")["g0xyz"]
                g0 = _ic.parse_g0xyz(cells)  # type: ignore[arg-type]
                Ag, Cg = cs.current_coef("Ag"), cs.current_coef("Cg")
                if Ag is None or Cg is None:
                    raise KeyError("Ag/Cg coef rows absent")
                cs.write_instant_rz(_ic.rz_from_g0xyz(g0, Ag, Cg))
                self._set_status(_S.get("instant.ok.rz", "Rz updated from g0xyz — saved on Run"))
            elif kind == "coordinates":
                cells = cs.get_instant_cells("coordinates")["coordinates"]
                coords = _ic.parse_coords(cells)  # type: ignore[arg-type]
                cs.write_instant_shift(_ic.shift_with_tuning(base, None, coords), kind)
                self._set_status(_S.get("instant.ok.coords", "azimuth_shift_deg updated — saved on Run"))
            else:
                add = _ic.parse_add(cs.get_instant_cells("azimuth_add")["azimuth_add"])  # type: ignore[arg-type]
                cs.write_instant_shift(_ic.shift_with_tuning(base, add, None), kind)
                self._set_status(_S.get("instant.ok.add", "azimuth_shift_deg updated — saved on Run"))
        except Exception as e:
            _lf.exception("Instant apply failed")
            try:
                cs._sync_apply_boxes()
            except Exception:
                pass
            self._surface_error(e, _S.get("error.instant", "Instant apply: {p}"), tip_path=tip)

    def _on_run_error(self, exc: BaseException) -> None:
        try:
            self._run_active = False
            self._run_btn.config(text=_S["run_btn.text"])
            self._surface_error(exc, _S["error.run"])
            self._fail_stage_tree()
            self._reader = None
            if (chunk := getattr(self.rt, "progress_chunk", None)) is not None:
                chunk.set(0, 0, "")
        finally:
            self._set_search_locked(False)
