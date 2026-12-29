"""Run/Pause/Resume path for :class:`tcm_gui.app.App` — mixin.

Run/Pause/Resume driver + pre-Run writes (coefs YAML, instant-apply triggers).
"""

from __future__ import annotations

import threading
import time
import tkinter as tk
from contextlib import suppress
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

from meta_finder.instruments import tcm as tcm_instrument
from utils import errors, log_init

from tcm import config, config_yaml, stage_ctx, to_omegaconf

from .. import sheet
from .._i18n import STRINGS as _S  # Chrome with detection of OS locale if LANG=auto
from .._i18n import fmt_status, resolve_lang
from ..cli_cfg import set_path

_lf = log_init.LoggingStyleAdapter(__name__)


_NS_MIN = -(2**63)  # open lower bound sentinel (int64 ns)
_NS_MAX = 2**63 - 1  # open upper bound sentinel


def _ts_ns(value: Any) -> int | None:
    """Parse a timestamp cell to UTC nanoseconds; ``None`` when empty/unparseable.

    Naive input is treated as UTC so edited display strings and YAML edge
    timestamps (both naive) compare without a tz mismatch.
    """
    import pandas as pd

    s = str(value).strip() if value is not None else ""
    if not s or s.startswith("<"):
        return None
    try:
        ts = pd.Timestamp(s)
        if pd.isna(ts):
            return None
        return ts.tz_localize("UTC").value if ts.tzinfo is None else ts.tz_convert("UTC").value
    except (ValueError, TypeError, OverflowError):
        return None


def _interval(values: list[Any]) -> tuple[int, int] | None:
    """Return ``(start, end)`` in UTC ns, with ±sentinel for open/absent bounds.

    ``None`` when every value is empty so a cleared range means "no constraint".
    """
    ns = [_ts_ns(v) for v in (values or [])]
    if not any(x is not None for x in ns):
        return None
    return (
        _NS_MIN if ns[0] is None else ns[0],
        _NS_MAX if len(ns) < 2 or ns[-1] is None else ns[-1],
    )


def _time_ranges_overlap(edited: list[Any], edge: list[Any]) -> bool:
    """True if the edited time_ranges interval overlaps the edge-derived interval."""
    a, b = _interval(edited), _interval(edge)
    if a is None or b is None:
        return True
    (a0, a1), (b0, b1) = a, b
    return not (a1 < b0 or b1 < a0)


def _first_disjoint_time_ranges(pages: dict[str, Any], stems: list[str]) -> tuple[str, list[Any]] | None:
    """First ``(stem, edge_range)`` whose edited time_ranges miss the edge range, else ``None``.

    Edge source: ``_edge_time_range`` (scan-generated, immediate) else
    ``_data_time_ranges`` (lazy file-edge read on first select).  Sheets with
    neither (tab never opened) are skipped — the runtime refusal still applies.
    """
    for stem in stems:
        cs = pages.get(stem)
        if cs is None:
            continue
        if not (edge := getattr(cs, "_edge_time_range", None) or getattr(cs, "_data_time_ranges", None)):
            continue
        if not _time_ranges_overlap(cs.get_time_ranges_cells(), edge):
            return stem, edge
    return None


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


def _edited_time_bounds(
    read_cfg: dict[str, Any], edited_patch: dict[str, Any] | None = None
) -> tuple[Any, Any]:
    """Return time-window endpoints, preferring unsaved sheet edits."""
    edited_read = to_omegaconf.select_path(edited_patch or {}, "raw") or {}
    time_ranges = list(edited_read.get("time_ranges") or read_cfg.get("time_ranges") or [])
    return (time_ranges[0], time_ranges[-1]) if len(time_ranges) >= 2 else (None, None)


def _retarget_generated_yaml(app: Any, stem: str, yp: Path, time_ranges: Any, patch: dict) -> str:
    """Persist a newly generated YAML under ``time_ranges[0]``'s date prefix.

    The write goes directly to the retargeted path, so no second rename of the
    freshly written file is needed — the lock-prone step that used to fail on
    Windows.  The pre-write backup still captures the old stem.  A target
    collision or a failed write keeps the original name.  All tab-keyed maps
    move with the stem via :func:`tcm_gui.app.reload._rebind_tabs`.
    """
    if not time_ranges:
        config_yaml.update_run_yaml(yp, patch, newly_generated=True)
        return stem
    config_yaml.apply_user_window(patch, time_ranges)  # the edited window is the user's crop
    new_stem = tcm_instrument.dated_stem(yp.stem, time_ranges)
    new_path = yp.with_name(new_stem + yp.suffix)
    if new_stem == yp.stem or new_path.exists():
        if new_stem != yp.stem:
            _lf.warning("Cannot retarget {} to {} — target exists", yp.name, new_path.name)
        config_yaml.update_run_yaml(yp, patch, newly_generated=True)
        return stem
    if config_yaml.update_run_yaml(yp, patch, newly_generated=True, target_path=new_path) is False:
        _lf.warning("Could not retarget {} to {} — keeping original name", yp.name, new_path.name)
        # Retarget failed (race/locked target): still persist the edit under the
        # original stem, otherwise the caller would mark the sheet clean with
        # nothing written and the next Run would silently use the old values.
        config_yaml.update_run_yaml(yp, patch, newly_generated=True)
        return stem
    app._yaml_paths.pop(stem, None)
    app._yaml_paths[new_stem] = new_path
    if hasattr(app, "_tab_of"):
        from . import reload as _reload

        _reload._rebind_tabs(app, {stem: str(new_path)})
    return new_stem


class AppRunMixin:
    """Run/Pause/Resume driver + pre-Run writes (coefs YAML, instant-apply triggers)."""

    _RUN_BTN_EDGE_X = -24  # right edge offset from the log's right border

    def _update_run_btn_state(self) -> None:
        """Enable Run iff runnable pages exist (muted tabs excluded like on Run)."""
        runnable = [cs for s, cs in self._pages.items() if s not in self._disabled_tabs]
        ok = (
            bool(runnable)
            and all(cs.is_path_valid() and cs.is_dates_valid() for cs in runnable)
            and not any(cs.calib_blocking() for cs in runnable)
        )
        self._run_btn.config(state="normal" if ok else "disabled")

    def _run_overlay_top(self) -> int:
        """Run's top in log coordinates: 1 px below the plot area's bottom.

        The plot canvas spans the tksheet free area, so its bottom is the
        xscroll top when that scrollbar is mapped, else the main table bottom.
        """
        log = getattr(self, "_log", None)
        if log is None:
            return 0
        cs = getattr(self, "_pages", {}).get(getattr(self, "_current", None))
        sh = getattr(cs, "sh", None)
        with suppress(Exception):
            mt = sh.MT
            bottom = sh.xscroll.winfo_y() if sh.xscroll.winfo_ismapped() else mt.winfo_y() + mt.winfo_height()
            return sh.winfo_rooty() + bottom - log.winfo_rooty() + 1
        return 0

    def _run_overlay_drop(self) -> int:
        """Downward shift from the old 20 %-above placement to ``_run_overlay_top``."""
        btn = getattr(self, "_run_btn", None)
        height = (btn.winfo_reqheight() if btn is not None else 0) or 28
        old_top = -int(0.2 * height) - height // 2
        return self._run_overlay_top() - old_top

    def _run_button_left(self) -> int:
        """Left edge of Run in log coordinates (the checkbox frame ends there)."""
        btn, log = getattr(self, "_run_btn", None), getattr(self, "_log", None)
        if btn is None or log is None:
            return 0
        left = 0
        with suppress(Exception):
            width = (
                btn.winfo_width() if btn.winfo_ismapped() and btn.winfo_width() > 1 else btn.winfo_reqwidth()
            )
            left = max(0, log.winfo_width() + self._RUN_BTN_EDGE_X - width)
        return left

    def _place_run_button(self) -> None:
        """Put Run's top 1 px below the tksheet free area bottom.

        The button is parented on root for z-order, so it is placed relative to
        the log; ``_run_overlay_top`` maps the table/scrollbar bottom into that
        space without waiting for the plot canvas.
        """
        btn, log = getattr(self, "_run_btn", None), getattr(self, "_log", None)
        if btn is None or log is None or not btn.winfo_exists() or not log.winfo_exists():
            return
        with suppress(Exception):
            btn.place(
                in_=log,
                relx=1.0,
                y=self._run_overlay_top(),
                x=self._RUN_BTN_EDGE_X,
                anchor="ne",
            )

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
        # The run owns the journal again: close the user-edit span.
        self._user_act_span(False)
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
            if getattr(self, "_scan_cancel_requested", False):
                return  # already stopping: the cancelled-scan handler decides what runs next
            if gate.paused:
                if getattr(self, "_run_active", False):
                    gate.resume()
                else:
                    self._choose_after_paused_scan()  # Scan paused: continue / stop / Run
                    return
            else:
                gate.pause()
                # A paused Run must not keep a plot pager reading the same file
                # and logging through the paused handler.  Workers exit at their
                # next cancel check; the token still discards racing results.
                for cs in getattr(self, "_pages", {}).values():
                    with suppress(Exception):
                        cs._cancel_plot_worker()
                    with suppress(Exception):
                        cs._cancel_output_worker()
            self._run_btn.config(text=_S["run_btn.resume"] if gate.paused else _S["run_btn.pause"])
            return
        # Run owns the screen from here: drop any stale hint so it cannot
        # hang over the journal while the pipeline saturates the machine.
        self._clear_status_now()
        # Run is the user's "stop probing, use what we already know" action.
        with suppress(Exception):
            self._cancel_probe_tasks()
        # Removed/muted tabs never run: removed left _pages, muted stay visible but skip save+stems.
        stems = [s for s in self._pages if s not in self._disabled_tabs]
        if (
            not stems
            or not all((cs := self._pages[s]).is_path_valid() and cs.is_dates_valid() for s in stems)
            or any(self._pages[s].calib_blocking() for s in stems)
        ):
            return
        # Early pre-check for newly generated configs: edited time_ranges must overlap
        # the edge-derived range captured at generation (no file re-read). Runs before
        # ``_write_coefs`` clears ``_newly_generated_config``.
        if disjoint := _first_disjoint_time_ranges(self._pages, stems):
            stem, edge = disjoint
            self._surface_error(
                errors.UserInputError(
                    fmt_status(_S["time_ranges.error.outside"], stem=stem, s=edge[0], e=edge[-1])
                ),
                _S.get("error.run", "Run: {p}"),
            )
            self._fail_stage_tree()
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
        self._last_section = "run"  # default log-save file name suffix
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
        self._set_path_lbl_progress(0, _S["path_state.proc"])
        self.rt.run_summary = ""
        # Search stays visible but cannot start a second (ignored) pipeline:
        # the drop-down list remains expandable, picks are muted.  No cursor
        # change — Run keeps the UI inspectable and metadata editable.
        self._set_search_locked(True)
        self._plot_run_begin()
        try:
            self.wk.run(
                self._path_field.get(),
                stems,
                overwrite_db="splice" if ctrl else None,
            )
        except BaseException:
            self._run_active = False
            self._set_search_locked(False)
            self._plot_run_end()
            with suppress(Exception):
                motion = getattr(self, "_on_stage_tree_motion", None)
                if callable(motion):
                    motion()
            raise

    def _choose_after_paused_scan(self) -> None:
        """Paused Scan: continue it, stop it, or Run on the configs already found."""
        choice = self._ask_scan_action()
        gate = self.rt.pause_gate
        if choice == "continue":
            gate.resume()
            with suppress(Exception):
                self._run_btn.config(text=_S["run_btn.pause"])
            return
        if choice not in ("stop", "run"):  # dialog dismissed: stay paused
            return
        self._scan_cancel_requested = True
        self._pending_run = choice == "run"
        self.rt.scan_cancel.set()
        gate.resume()  # the worker reaches its next cancel checkpoint
        for cs in getattr(self, "_pages", {}).values():
            with suppress(Exception):
                cs._cancel_plot_worker()
            with suppress(Exception):
                cs._cancel_output_worker()
        with suppress(Exception):
            self._cancel_probe_tasks()
        with suppress(Exception):
            self._run_btn.config(text=_S["run_btn.stopping"])

    def _start_pending_run(self) -> None:
        """Start the Run queued after a cancelled Scan once the worker thread is gone."""
        if self.wk.busy:  # the thread can outlive its queued result by a moment
            self.root.after(100, self._start_pending_run)
            return
        self._pending_run = False
        self._on_run()

    def _ask_scan_action(self) -> str:
        """Modal three-way choice for a paused Scan ⇒ ``continue``/``stop``/``run``/``cancel``."""
        top = tk.Toplevel(self.root)
        top.title(_S["dialog.scan_action.title"])
        top.transient(self.root)
        top.resizable(False, False)
        choice = {"value": "cancel"}
        ttk.Label(top, text=_S["dialog.scan_action.text"], wraplength=420, padding=12).pack()

        def pick(value: str) -> None:
            choice["value"] = value
            top.destroy()

        row = ttk.Frame(top, padding=(12, 0, 12, 12))
        row.pack(fill="x")
        for text, value in (
            (_S["dialog.scan_action.continue"], "continue"),
            (_S["dialog.scan_action.stop"], "stop"),
            (_S["dialog.scan_action.run"], "run"),
        ):
            ttk.Button(row, text=text, command=lambda v=value: pick(v)).pack(side="left", padx=(0, 6))
        top.bind("<Escape>", lambda _e: pick("cancel"))
        top.grab_set()
        top.wait_window()
        return choice["value"]

    def _write_coefs(self, stem: str, cs: sheet.ConfigSheet) -> str:
        """Write sheet edits back to the run YAML — only if user changed something.

        ``raw.path`` + ``coefficients`` keep their dedicated write path (flat
        coefs contract of :func:`config_yaml.update_coefs_in_run_yaml`). Every
        other non-default leaf — ``coefficients.corrections``/``raw.time_ranges``
        (visible in simple mode too) plus the remaining stage sections — comes
        from the generic :meth:`ConfigSheet.get_edited_full` (``sections=None``),
        merged by :func:`config_yaml.update_run_yaml`.

        :returns: the tab stem, possibly renamed when a newly generated config
            follows its persisted ``raw.time_ranges[0]`` date prefix.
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
        # coefficients.path rides the dedicated write path too: a typed path
        # edit (incl. the reload that merged its coefs into the cells) must
        # reach the YAML, or the persisted coefs lose their source document.
        if callable(get_coefs_path := getattr(cs, "get_edited_coefs_path", None)):
            cell_path = get_coefs_path()
            base_path = str(
                to_omegaconf.select_path(getattr(cs, "_cfg", {}) or {}, "coefficients.path") or ""
            )
            if cell_path != base_path:
                coefs_node["path"] = cell_path or config_yaml.RESET
        if dates:
            coefs_node["dates"] = dates
        if coefs_date:
            coefs_node["date"] = coefs_date
        patch: dict = {}
        if path:
            set_path(patch, "raw.path", path)
        if coefs_node:
            set_path(patch, "coefficients", config.nest_prepare(coefs_node))
        if callable(get_full := getattr(cs, "get_edited_full", None)):
            for sec, sub in (get_full(None) or {}).items():
                if sub:
                    patch.setdefault(sec, {}).update(sub)
        if overlay_pending and not cs.is_dirty:
            # Automatic endpoint overlay is the only change — never spill
            # unrelated default-valued leaves into the YAML.
            tr = to_omegaconf.select_path(patch, "raw.time_ranges")
            patch = {"raw": {"time_ranges": tr}} if tr else {}
        if not patch:
            cs.mark_clean()
            cs._newly_generated_overlay = False
            cs._newly_generated_config = False
            cs._time_ranges_overlay = None
            return stem
        if newly_generated:
            stem = _retarget_generated_yaml(
                self, stem, yp, to_omegaconf.select_path(patch, "raw.time_ranges"), patch
            )
        else:
            config_yaml.update_run_yaml(yp, patch)
        # Keep the sheet's loaded baseline equal to what was just persisted: a
        # later reload from _cfg (lazy fill, coefs-path refresh) must not revive
        # pre-edit values after mark_clean() already cleared the dirty flag.
        if isinstance(getattr(cs, "_cfg", None), dict):
            config_yaml._deep_merge(cs._cfg, patch)
        cs.mark_clean()
        cs._newly_generated_overlay = False
        cs._newly_generated_config = False
        cs._time_ranges_overlay = None
        return stem

    def _on_instant_apply(self, stem: str, kind: str) -> None:
        """Apply data-independent calib in-sheet (no YAML write — Run persists).

        Each trigger applies fully on its own and clears only its own cells:
        ``g0xyz`` computes ``Rz`` from sheet Ag/Cg/g0xyz and also consumes its
        ``zeroing.time_ranges`` window; ``coordinates`` shifts
        ``azimuth_shift_deg`` by magnetic declination; ``azimuth_add`` adds
        its manual offset. Coefs stay dirty for Run pre-write.
        """
        from tcm_gui.sheet import instant_calib as _ic

        cs = self._pages.get(stem)
        if cs is None:
            return
        tip = {
            "g0xyz": "coefficients.corrections.zeroing.g0xyz",
            "coordinates": "coefficients.corrections.azimuth.coordinates",
        }.get(kind, "coefficients.corrections.azimuth.azimuth_add")
        try:
            # Provenance window captured before the write clears the trigger.
            ranges = cs.get_calib_time_ranges(kind)
            span = ", ".join(ranges) if ranges else "unset"
            report: tuple[str, bool] | None = None  # g0xyz before/after check, logged in the Calib section
            # Add to the *live* coefficient, never the changed-only diff: an
            # unedited loaded value is absent from get_edited_coefs().
            base = float(cs.current_coef("azimuth_shift_deg", 0) or 0)
            if kind == "g0xyz":
                cells = cs.get_instant_cells("g0xyz")["g0xyz"]
                g0 = _ic.parse_g0xyz(cells)  # type: ignore[arg-type]
                Ag, Cg = cs.current_coef("Ag"), cs.current_coef("Cg")
                if Ag is None or Cg is None:
                    raise KeyError("Ag/Cg coef rows absent")
                Rz_new = _ic.rz_from_g0xyz(g0, Ag, Cg)
                Rz_old = cs.current_coef("Rz") or [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
                cs.write_instant_rz(Rz_new)  # consumes g0xyz *and* its window; raw data unchanged
                with suppress(Exception):
                    report = cs.zeroing_check(ranges, Rz_old, Rz_new)
                what = f"g0xyz={g0} zeroing time_ranges=[{span}] → Rz updated"
                self._set_status(_S.get("instant.ok.rz", "Rz updated from g0xyz — saved on Run"))
            elif kind == "coordinates":
                cells = cs.get_instant_cells("coordinates")["coordinates"]
                coords = _ic.parse_coords(cells)  # type: ignore[arg-type]
                shift = _ic.shift_with_tuning(base, None, coords)
                cs.write_instant_shift(shift, kind)
                what = f"coordinates={coords} azimuth time_ranges=[{span}] → azimuth_shift_deg={shift:g}"
                self._set_status(_S.get("instant.ok.coords", "azimuth_shift_deg updated — saved on Run"))
            else:
                add = _ic.parse_add(cs.get_instant_cells("azimuth_add")["azimuth_add"])  # type: ignore[arg-type]
                shift = _ic.shift_with_tuning(base, add, None)
                cs.write_instant_shift(shift, kind)
                what = f"azimuth_add={add} azimuth time_ranges=[{span}] → azimuth_shift_deg={shift:g}"
                self._set_status(_S.get("instant.ok.add", "azimuth_shift_deg updated — saved on Run"))
            # Journal the calibration as its own User sub-stage (post-success,
            # so the boundary line never claims an apply that failed).  The
            # User span is already open while the sheet is interactive.
            with stage_ctx.section("Calib", "{}: {}", stem, what):
                if report:  # before > after Θ/|Gx|/|Gy| over the window, else WARNING
                    log_report = _lf.info if report[1] else _lf.warning
                    log_report("{}", report[0])
        except Exception as e:
            _lf.exception("Instant apply failed")
            try:
                cs._sync_apply_boxes()
            except Exception:
                pass
            self._surface_error(e, _S.get("error.instant", "Instant apply: {p}"), tip_path=tip)

    def _export_excel(self, stem: str) -> None:
        """Export the current tab to the TCM Excel calculator.

        The workbook build/save/validate runs off the UI thread while the main
        thread pumps the log queue and Tk events, so the clock cursor and live
        log stay visible; the cursor is restored on every outcome.
        """
        cs = self._pages.get(stem)
        if cs is None:
            return
        read_cfg = to_omegaconf.select_path(getattr(cs, "_cfg", {}) or {}, "raw") or {}
        input_path = cs.get_edited_input_path() or str(read_cfg.get("path") or "")
        base_coefs = config.flatten_prepare(
            to_omegaconf.select_path(getattr(cs, "_cfg", {}) or {}, "coefficients")
        )
        coefs = base_coefs
        if cs.is_dirty:
            answer = messagebox.askyesnocancel(
                _S.get("dialog.export_excel.title", "Excel export"),
                _S.get("dialog.export_excel.dirty", "Use unsaved coefficients?"),
                parent=self.root,
            )
            if answer is None:
                return
            if answer:
                patch = cs.get_edited_coefs()
                coefs = {**base_coefs, **{k: v for k, v in patch.items() if v is not config_yaml.RESET}}

        csv_source = None
        if input_path:
            candidate = Path(input_path).expanduser()
            if candidate.is_file() and candidate.suffix.lower() in {".txt", ".csv", ".dat"}:
                csv_source = candidate
        edited_patch: dict[str, Any] = {}
        if callable(get_full := getattr(cs, "get_edited_full", None)):
            with suppress(Exception):
                edited_patch = get_full(None) or {}
        time_start, time_end = _edited_time_bounds(read_cfg, edited_patch)

        default_name = f"TCM_{Path(input_path).stem or stem}.xlsx" if input_path else f"TCM_{stem}.xlsx"
        output = filedialog.asksaveasfilename(
            parent=self.root,
            title=_S.get("dialog.export_excel.title", "Save Excel calculator"),
            defaultextension=".xlsx",
            filetypes=[(_S.get("dialog.export_excel.filter", "Excel workbook"), "*.xlsx")],
            initialfile=default_name,
        )
        if not output:
            return
        set_busy = getattr(self, "_set_busy_cursor", None)
        try:
            if callable(set_busy):
                set_busy(True)
            with suppress(Exception):
                self.root.update_idletasks()
                self.root.update()
            _lf.info(
                "Exporting Excel calculator: output={}, csv={}, time_start={}, time_end={}, coefs={}",
                output,
                csv_source,
                time_start,
                time_end,
                bool(coefs),
            )

            result: dict[str, Any] = {"status": None, "exc": None}

            def _work() -> None:
                try:
                    from .. import make_xsls_calculator as xls

                    # Variant follows the CSV's own columns (14/15/16); without a
                    # CSV the builder falls back to the coefficients (P_t present).
                    schema = xls.tcm_schema.schema_for_csv(csv_source) if csv_source else None
                    # Fast default: build an empty template, then let Power Query load
                    # rows when the workbook opens. Embedding is a slow fallback only.
                    workbook = (
                        xls.build_workbook(coefficients=coefs, language=resolve_lang(), schema=schema)
                        if coefs
                        else xls.build_workbook(language=resolve_lang(), schema=schema)
                    )
                    workbook.save(output)
                    used_power_query = False
                    if csv_source is not None:
                        try:
                            xls.integrate_tcm_power_query(
                                output, csv_source, time_start=time_start, time_end=time_end
                            )
                            used_power_query = True
                        except Exception:
                            _lf.warning(
                                "Power Query export failed; embedding rows may be slow", exc_info=True
                            )
                            workbook = (
                                xls.build_workbook(
                                    coefficients=coefs,
                                    language=resolve_lang(),
                                    csv_path=csv_source,
                                    schema=schema,
                                    time_start=time_start,
                                    time_end=time_end,
                                )
                                if coefs
                                else xls.build_workbook(
                                    language=resolve_lang(),
                                    csv_path=csv_source,
                                    schema=schema,
                                    time_start=time_start,
                                    time_end=time_end,
                                )
                            )
                            workbook.save(output)
                    xls.validate(Path(output), power_query=used_power_query)
                    result["status"] = _S.get("export.ok", "Excel calculator saved: {path}").format(
                        path=output
                    )
                except Exception as exc:
                    _lf.exception("Excel export failed")
                    result["exc"] = exc

            worker = threading.Thread(target=_work, name="tcm-excel-export", daemon=True)
            worker.start()
            poll_logs = getattr(self, "_poll_logs", None)
            # Keep Tk responsive and surface worker log records while the build runs.
            while worker.is_alive():
                if callable(poll_logs):
                    with suppress(Exception):
                        poll_logs()
                with suppress(Exception):
                    self.root.update_idletasks()
                    self.root.update()
                time.sleep(0.05)
            # Final drain so the last queued records land in the log.
            if callable(poll_logs):
                with suppress(Exception):
                    poll_logs()
            if result["exc"] is not None:
                with suppress(Exception):
                    self._surface_error(result["exc"], _S.get("export.fail", "Excel export: {p}"))
            elif result["status"] is not None:
                with suppress(Exception):
                    self._set_status(result["status"])
                _lf.info("Excel calculator saved: {}", output)
        finally:
            if callable(set_busy):
                with suppress(Exception):
                    set_busy(False)
            with suppress(Exception):
                self.root.update_idletasks()
                self.root.update()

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
            self._plot_run_end()
            self._user_act_span(True)  # the screen is the user's again
            with suppress(Exception):
                motion = getattr(self, "_on_stage_tree_motion", None)
                if callable(motion):
                    motion()
