"""Worker thread: pipeline stages via tcm.cli.call_in_raw_dir in background."""

from __future__ import annotations

import logging
import sys
import threading
from functools import wraps
from pathlib import Path

from data_layout.archive_paths import is_archive_composite, split_archive_path
from meta_finder.utils_sys import is_archive
from utils import errors, log_init
from utils import paths as upaths

from tcm import input_diagnosis, paths

from ._i18n import STRINGS as _S
from .cli_cfg import SIMPLE_OUT_DEFAULTS
from .progress_bridge import GuiTqdm, set_cfg, set_runtime, set_tqdm_class
from .results import RunResult, ScanList, ScanResult, WorkerEventKind
from .runtime import Runtime

_lf = log_init.LoggingStyleAdapter(__name__)


class Worker:
    def __init__(self, rt: Runtime) -> None:
        self.rt = rt
        self._thr: threading.Thread | None = None

    @property
    def busy(self) -> bool:
        return self._thr is not None and self._thr.is_alive()

    def scan(self, original_argv: list[str], data_path: str) -> None:
        self._spawn(self._scan, original_argv, data_path)

    def run(self, data_path: str, stems: list[str], overwrite_db=None, splice=False, **kw) -> None:
        # Ctrl+click on the Run button forces a splice (overwrite) run.
        if splice or kw.get("ctrl") or kw.get("force") or kw.get("overwrite"):
            overwrite_db = "splice" if overwrite_db in (None, False, True) else overwrite_db
        if overwrite_db is True:
            overwrite_db = "splice"
        self._spawn(self._run, data_path, stems, overwrite_db)

    # ── internals ───────────────────────────────────────────────────

    def _out_overrides(self) -> dict:
        """Simplified-mode ``processing.binning`` overrides for generated YAMLs (Scan only).

        Scan stores these in :attr:`Runtime.config_gen_out`; ``save_config_to_yaml``
        applies them **only to newly written run YAMLs**, explicitly overwriting
        the full-mode model defaults with full-resolution averaging
        (``processing.binning.dt_bins=[0]``, ``dt_bins_min_save_text=0``).  The base
        config and existing YAMLs keep the full-mode structured defaults for omitted
        keys, and Run never applies the overrides.  CLI ``sys.argv`` (still holding the
        user's overrides after :meth:`_setup`) wins — the guard skips injection
        then.  Full mode keeps model defaults untouched.
        """
        if self.rt.full_mode or any("dt_bins" in a for a in sys.argv[1:]):
            return {}
        return {"processing": {"binning": SIMPLE_OUT_DEFAULTS}}

    def _spawn(self, target, *args) -> None:
        if self.busy:
            return
        self._thr = threading.Thread(target=target, args=args, daemon=True)
        self._thr.start()

    def _setup(self, original_argv: list[str]) -> None:
        """Clear GlobalHydra and reset sys.argv to the non-path CLI args.

        The data path is fed to ``call_in_raw_dir`` as a ``raw.path``
        override (OmegaConf merge), never via ``sys.argv`` — Hydra's ANTLR
        override parser chokes on ``@``/``:``/``,`` in Windows paths.  Strip
        the positional path from *original_argv* so only ``key=value`` and
        flag overrides remain: those survive rescans after the GUI path
        field changes, the stale positional does not.
        """
        from hydra.core.global_hydra import GlobalHydra

        from tcm.cli import parse_data_path

        GlobalHydra.instance().clear()
        _, remaining = parse_data_path(list(original_argv))
        sys.argv = remaining
        self.rt.config_gen_out = {}  # generation overrides are set per Scan below
        set_runtime(self.rt)
        set_tqdm_class(GuiTqdm)

    def _wrap(self, fun):
        """Ensure the persistent QueueHandler is on the root logger, then run *fun*.

        The QueueHandler is installed once at App startup (see
        :func:`tcm_gui.app.App.__init__`).  Hydra's ``dictConfig`` (applied
        inside ``@hydra.main`` before the wrapped function runs) **replaces**
        all handlers on the root logger with ``[console, file]`` — so when the
        worker thread re-enters the wrapped function, the persistent QH may be
        gone from the root logger.  Re-attach it here so:

        - worker-pipeline logs (this thread) reach the queue, AND
        - after the worker task returns, GUI-callback logs (main thread)
          keep flowing to the queue — Hydra's handlers stay alongside it.

        ``reset_dedup()`` clears the consecutive-duplicate state so the first
        record of a new task is never swallowed as a "duplicate" of the
        previous task's tail.
        """
        rt = self.rt

        @wraps(fun)
        def wrapped(cfg):
            root = logging.getLogger()
            if rt.queue_handler is not None and rt.queue_handler not in root.handlers:
                root.addHandler(rt.queue_handler)
            if rt.queue_handler is not None:
                rt.queue_handler.reset_dedup()
            set_cfg(None)  # reset per-config attribution before a new task
            return fun(cfg)

        return wrapped

    def _scan(self, original_argv: list[str], data_path: str) -> None:
        from tcm import cli, processing

        self.rt.scan_cancel.clear()  # a stale cancel must not kill this scan
        self.rt.search_path = None  # a stale rewrite from a previous scan must not reapply
        self._setup(original_argv)
        # New scan invalidates the last Run's bank — else a re-scan after success
        # repaints every rail fill to 100% from still-done cells before Run.
        self.rt.progress_bank.clear()
        # Ensure pre-Hydra probe INFO reaches the queue even if App startup level was reset
        try:
            if (_lg := logging.getLogger()).getEffectiveLevel() > logging.INFO:
                _lg.setLevel(logging.INFO)
        except Exception:
            pass
        # Trace input path and split the pattern from its filesystem root before
        # any Path() call (pattern backslashes from re.escape are not separators).
        raw_input = str(data_path)
        try:
            p = Path(raw_input).expanduser()
            archive = is_archive_composite(p) or (p.is_file() and is_archive(p))
            if archive:
                # Member path or whole archive file: discovery gets the concrete path
                # and scopes itself to the archive content (any suffix, by content).
                root, rel_pattern = p.parent, p.name
                concrete = p
            else:
                root, rel_pattern = upaths.split_user_path_pattern(raw_input)
                root = Path(root)
                concrete = p if (p.is_file() or p.is_dir()) else None
            p_resolved_probe = (concrete or root).expanduser().absolute()
            _is_abs = (concrete or root).is_absolute()
            _lf.info(
                "Worker scan input={}{} root={}",
                data_path,
                "" if _is_abs else f" abspath={p_resolved_probe}",
                root,
            )
        except Exception:
            archive = False
            root, rel_pattern, concrete = Path.cwd(), raw_input, None
            p_resolved_probe = Path(raw_input)
            _lf.info("Worker scan input={} (root resolve failed)", data_path)

        # NC/HDF5 input outside this build's I/O policy: fail fast with the
        # specific reason instead of a generic discovery miss.
        if not archive and concrete is not None and (reason := input_diagnosis.check_unsupported(concrete)):
            _lf.error("Worker scan: {}", reason)
            self.rt.result_queue.put((WorkerEventKind.SCAN_ERROR, errors.UserInputError(reason)))
            return

        # Data-driven parent detection: shallow hit → single-anchor,
        # shallow miss → filtered recursive via meta_finder → scan_list if >1 valid anchor.
        # No unfiltered rglob; anchor discovery lives in csv_load/search via find_device_dirs.
        try:
            input_is_dir = bool(concrete is not None and p_resolved_probe.is_dir())
            # Probe shallow without full processing: csv_load.search_csv_files will do
            # shallow first, then filtered recursive only on miss.
            from tcm import csv_load as _cl

            # A YAML trigger is a run-config selection, not a data path: processing.run
            # resolves it via its yaml_path branch.  Probing it as data would search for
            # a file named like the config (e.g. ``*.yaml``) and fail before that branch.
            if is_yaml_trigger := (raw_input.lower().endswith(".yaml")):
                _lf.debug("Worker scan: YAML trigger {} — CSV discovery skipped", data_path)

            search_target = concrete if archive else (root, rel_pattern)
            # Use input path for logging traceability
            try:
                discovered = {} if is_yaml_trigger else _cl.search_csv_files(search_target, trigger=data_path)
            except FileNotFoundError as exc:
                # Name the real cause when provable, else keep discovery's own
                # message (it states root, pattern and allowed extensions).
                reason = input_diagnosis.explain(
                    concrete or root, pattern="" if archive else rel_pattern
                ) or str(exc)
                _lf.info("Worker scan: no files for input={} → {}", data_path, reason)
                self.rt.result_queue.put((WorkerEventKind.SCAN_ERROR, errors.UserInputError(reason)))
                return
            # discovered is {(model,num):[paths,...]} grouped over all valid anchors
            # Derive distinct anchors from composite paths
            anchors_set: set[Path] = set()
            for flist in discovered.values():
                for f in flist:
                    try:
                        if is_archive_composite(f):
                            sp = split_archive_path(f)
                            if sp is not None:
                                dir_archive, _rel = sp
                                base = dir_archive.parent if not dir_archive.is_dir() else dir_archive
                                anchors_set.add(paths.anchor_for_fs_path(base))
                            else:
                                anchors_set.add(paths.anchor_for_fs_path(Path(f).parent))
                        else:
                            # Loose file — anchor is _raw
                            anchors_set.add(paths.anchor_for_fs_path(Path(f).parent))
                    except Exception:
                        continue
            anchors = sorted(anchors_set)
            # Parent list when input is a directory (not _raw) and discovered anchors differ from it.
            # DRY: use anchors vs input comparison, not duplicated shallow iterdir heuristic.
            # Shallow hit on single _raw → anchors == [input] → not a list.
            # Cruise root shallow miss → anchors are child _raw(s) != input → list (even single).
            is_parent_list = False
            try:
                if input_is_dir and p_resolved_probe.name.lower() != "_raw":
                    # Parent-list mode only when the selected dir is a genuine
                    # parent of the discovered anchor(s) (cruise / device root).
                    # A subfolder inside a single _raw must stay scoped to
                    # itself — collapsing it to the _raw would rescan every
                    # sibling subfolder (regression reported by user).
                    if len(anchors) > 1:
                        is_parent_list = True
                    elif len(anchors) == 1:
                        try:
                            anc = anchors[0].resolve()
                            inp = p_resolved_probe.resolve()
                            if anc != inp and anc.is_relative_to(inp):
                                is_parent_list = True
                        except (ValueError, OSError):
                            is_parent_list = True
            except Exception:
                pass
            if is_parent_list:
                _lf.info(
                    "Worker scan input={} → scan_list with {} anchors: {}",
                    data_path,
                    len(anchors),
                    ", ".join(str(a) for a in anchors),
                )
                # Pass parent explicitly so App can log it before field replacement
                self.rt.result_queue.put((WorkerEventKind.SCAN_LIST, ScanList(data_path, anchors)))
                return
            # Single-anchor or file input with shallow hit — fall through to full processing on that anchor
            # (processing.run will reuse shallow result and not re-scan parent)
        except SystemExit:
            raise
        except Exception as exc:
            # Discovery probe failed for unexpected reason — log and fall through to full processing
            # (processing.run will surface the real error with proper handling)
            _lf.debug("Worker scan probe failed for input={}: {}", data_path, exc, exc_info=True)

        # Single-anchor or file scan — full tab-fill via processing
        self.rt.progress_overall.set(0, 0, "")
        # Generation-only overrides: simplified Scan writes these into new
        # YAMLs while the base config keeps the full-mode structured defaults
        # for existing YAMLs whose keys are omitted.
        self.rt.config_gen_out = self._out_overrides()
        try:
            res = cli.call_in_raw_dir(
                self._wrap(processing.run),
                config_name="config",
                raw={"path": data_path},
                control={"execution": {"return_": "<cfg_from_args>"}},
                exit_on_error=False,
                enable_file_logging=False,
            )
        except SystemExit as exc:
            if self.rt.scan_cancel.is_set():
                self._scan_cancelled()
            else:
                _lf.error("scan exited: code {}", exc.code)
                self.rt.result_queue.put((WorkerEventKind.SCAN_ERROR, exc))
        except Exception as exc:
            # Cancellation unwinds as an arbitrary exception through Hydra; the
            # flag, not the exception type, decides how it is reported.
            if self.rt.scan_cancel.is_set():
                self._scan_cancelled()
            else:
                _lf.exception("scan failed")  # journal is English-only (GUI/i18n.md)
                self.rt.result_queue.put((WorkerEventKind.SCAN_ERROR, exc))
        else:
            if self.rt.scan_cancel.is_set():
                self._scan_cancelled()
            else:
                try:
                    payload = ScanResult.from_raw(res)
                except (TypeError, ValueError) as exc:
                    # ``processing.run`` may return ``None`` (binary full-run
                    # path, Hydra flag bypass): report scan_error instead of
                    # dying here — an uncaught raise queues no event and the
                    # GUI stays in the scan phase forever.
                    _lf.exception("scan failed: malformed pipeline result for {}", data_path)
                    self.rt.result_queue.put((WorkerEventKind.SCAN_ERROR, exc))
                else:
                    self.rt.result_queue.put((WorkerEventKind.SCAN_OK, payload))

    def _scan_cancelled(self) -> None:
        """Report a user-stopped scan: no error dialog, GUI decides what runs next."""
        _lf.info("Scan cancelled by user")
        self.rt.result_queue.put((WorkerEventKind.SCAN_CANCELLED, None))

    def _run(self, data_path: str, stems: list[str], overwrite_db=None) -> None:
        from tcm import _constants, cli, paths, processing

        self.rt.scan_cancel.clear()  # a cancel aimed at the Scan must not stop Run

        # Minimal argv: no original CLI overrides.  YAML files (edited by user)
        # are the sole config source — averaging parameters follow the YAML (or
        # the full-mode model defaults when absent), never a mode override.
        # Data path passed via overrides.
        self._setup(["__main__"])
        # Show a sliver on overall bar immediately (non-zero total → bar visible)
        self.rt.progress_overall.set(0, 1, _S["status.starting"])
        self.rt.progress_stage.set(0, 0, "")
        self.rt.progress_chunk.set(0, 0, "")
        # Filter by config stems: construct ``cfg_proc/run/(stems).yaml`` path
        # so processing.run auto-detects the .yaml suffix and filters by stem.
        # Stems are joined verbatim (no re.escape — backslashes are path
        # separators on Windows); the matching side in processing.run compares
        # the composite alternatives literally, so file-name specials
        # ("(tube)") are safe.
        root, _ = upaths.split_user_path_pattern(data_path)
        dir_raw = paths.find_dir_raw_absolute(Path(root).expanduser().absolute())
        stem_path = str(dir_raw / _constants.CFG_PROC_DIR_NAME / "run" / f"({'|'.join(stems)}).yaml")
        call_kw: dict = {
            "config_name": "config",
            "raw": {"path": stem_path},
            "exit_on_error": False,
        }
        if overwrite_db:
            call_kw["write"] = {"nc": {"overwrite_db": overwrite_db}}
        try:
            res = cli.call_in_raw_dir(
                self._wrap(processing.run),
                **call_kw,
            )
            self.rt.result_queue.put((WorkerEventKind.RUN_OK, RunResult.from_raw(res)))
        except SystemExit as exc:
            _lf.error("run exited: code {}", exc.code)
            self.rt.result_queue.put((WorkerEventKind.RUN_ERROR, exc))
        except errors.UserInputError as exc:
            # Known user-fixable problem: one message line, no traceback.
            _lf.error("{}", exc)
            self.rt.result_queue.put((WorkerEventKind.RUN_ERROR, exc))
        except Exception as exc:
            _lf.exception("run failed")  # journal is English-only (GUI/i18n.md)
            self.rt.result_queue.put((WorkerEventKind.RUN_ERROR, exc))
