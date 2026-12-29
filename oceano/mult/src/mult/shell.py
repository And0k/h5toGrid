"""Scan to metadata to run shell over the pipeline's own entry points.

Every step is a call into the same machinery the Tk GUI drives, so the workbench
cannot acquire a second notion of "run":

* **Scan** — :func:`tcm.cli.call_in_raw_dir` with
  ``control.execution.return_ = CFG_FROM_ARGS``, which composes configs and returns
  **before any data is read**.  Read-only, and no ``cfg_proc/log`` side effect
  (``enable_file_logging=False``).
* **Run** — the same call without the phase stop, pointed at a composite
  ``cfg_proc/run/(stem|stem).yaml`` so the pipeline filters by the selected rows.
* **Writes** are the pipeline's: ``info_devices.yaml``, ``.nc`` and ``.txt`` go wherever
  ``tcm.processing.run`` puts them.  The lab never opens an output file itself.

Threading and progress reuse the Tk GUI's :class:`tcm_gui.runtime.Runtime` (result and
log queues, progress snapshots, the :class:`~tcm_gui.runtime.PauseGate` event) and the
``tcm_gui.progress_bridge`` hooks the pipeline already calls — so a pause actually stops
the pipeline at its own checkpoints, with no pipeline edits.  Both are import-safe
without Tk, which is what makes the workbench headless.
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf
from tcm import cli, paths, processing
from tcm.config import Return
from tcm_gui.progress_bridge import GuiTqdm, set_runtime, set_tqdm_class
from tcm_gui.runtime import Runtime
from utils import log_init

from mult.errors import ExpectedUnavailable
from mult.scan_probe import ScanList

#: Runtimes whose log bridge must survive a `dictConfig`, and whether the wrap is in place yet.
#: Module-level because the wrap is process-wide and permanent while the workbench lives.
_BRIDGES: list[Runtime] = []
_dictconfig_patched = False

lf = log_init.LoggingStyleAdapter(__name__)

#: Scan phases out before touching data; see ``tcm.config.Return``.
#: ``return_`` is the enum's *value* string, exactly what ``tcm_gui.worker`` passes: the
#: pipeline compares against the string, so the enum form never matches, the early exit never
#: fires, and the sweep runs for real with every probe landing in ``failed``.
SCAN_KWARGS: dict[str, Any] = {
    "config_name": "config",
    "control": {"execution": {"return_": Return.CFG_FROM_ARGS.value}},
    "exit_on_error": False,
    "enable_file_logging": False,  # a scan must not litter cfg_proc/log/
}

#: The tag a **Run** carries. Every job on the shared worker is tagged (`scan_ok`, `run_ok`,
#: `lab.PREVIEW_TAG`, `calib_pane.FIT_TAG`), and this is the one the pause gate governs — so it
#: is named once, here, instead of compared as a string literal at each control that asks.
RUN_TAG = "run_ok"


@dataclass(frozen=True, slots=True)
class Candidate:
    """One scanned probe: the run-YAML stem, where it came from, and its config."""

    stem: str
    yaml_path: str
    cfg: dict[str, Any]

    def get(self, dotted: str, default: Any = None) -> Any:
        """Dotted lookup with a default — for Tabulator column callbacks."""
        from mult.config_tree import as_config

        try:
            return OmegaConf.select(as_config(self.cfg), dotted, default=default)
        except Exception:  # noqa: BLE001 — a malformed row is a display problem, not a crash
            lf.debug("candidate {} has no value at {}", self.stem, dotted, exc_info=True)
            return default

    @property
    def pcid(self) -> str:
        """Probe id — the override-only ``ids`` entry, falling back to the stem."""
        return self.get("ids.0", self.stem)


class ScanShapeError(RuntimeError):
    """The pipeline returned something the shell cannot read as ``(stem, yaml_path, cfg)`` rows."""


def collected(out: Any) -> list[tuple[str, str, Any]]:
    """``call_in_raw_dir``'s collected list, whatever shape it came back in.

    ``processing.run`` returns **4, 5 or 6** elements (``processing.py:617-622``: ``+sr``,
    ``+burst_map``, or both) and the collected rows are always index 3.  Keying on a 4-tuple
    alone let a 5-tuple fall through to ``list(out)``, so the caller unpacked the *tuple's
    first element* — the live ``not enough values to unpack (expected 3, got 0)``.
    """
    if out is None:
        return []
    if isinstance(out, tuple):
        out = out[3] if len(out) >= 4 else out
    rows = list(out or ())
    if rows and not all(isinstance(r, tuple) and len(r) == 3 for r in rows):
        raise ScanShapeError(f"expected 3-item (stem, yaml_path, cfg) rows, got {rows[0]!r}")
    return rows


def scan(data_path: str | Path) -> list[Candidate] | ScanList:
    """Discover probes under *data_path* without reading data.

    Multi-anchor triggers return a :class:`ScanList` (anchor picker, no configs);
    single anchors compose stubs (``time_ranges`` empty until :func:`fill_row`).

    Errors propagate: the pane renders them, a silent empty list would read as
    "nothing found" and hide a broken data path.
    """
    from mult import scan_probe
    from mult.config_tree import plain

    if (anchors := scan_probe.discover_anchors(str(data_path))) and scan_probe.is_parent_dir(
        str(data_path), anchors
    ):
        lf.info("scan probe: parent {} holds {} anchor(s) — picker, no compose", data_path, len(anchors))
        return ScanList(path=str(data_path), anchors=tuple(str(a) for a in anchors))
    out = cli.call_in_raw_dir(processing.run, raw={"path": str(data_path)}, **SCAN_KWARGS)
    return [
        Candidate(
            stem=stem,
            yaml_path=yaml_path,
            # `plain`, not a bare `to_container`: the pipeline composes
            # `coefficients.path`, `write.tsv.text_path` and `_yaml_path` as Path
            # objects, and everything downstream of a row — the sheet's YAML snapshots, the Run
            # pre-write — reads the row as the plain data the run YAML itself is.
            # See `config_tree.plain`.
            cfg=scan_probe.lightweight_row(stem, plain(cfg))["cfg"],
        )
        for stem, yaml_path, cfg in collected(out)
    ]


def fill_row(row: Candidate) -> Candidate:
    """Recompose one stub row's full config (lazy fill on first table-select)."""
    from mult.config_tree import plain

    out = cli.call_in_raw_dir(processing.run, raw={"path": row.yaml_path}, **SCAN_KWARGS)
    for stem, yaml_path, cfg in collected(out):
        if stem == row.stem:
            return Candidate(stem=stem, yaml_path=yaml_path, cfg=plain(cfg))
    return row


def run_yaml_path(data_path: str | Path, stems: Sequence[str]) -> str:
    """Composite run-YAML name selecting *stems*, the way the pipeline filters.

    Stems are joined verbatim: on Windows a backslash is a path separator, so escaping
    would not match the pipeline's literal comparison.  Filename specials such as
    ``(tube)`` are likewise safe.

    The directory comes from the **pipeline's own** resolution, not from a second guess.
    Measured on a real cruise: ``paths.find_dir_raw_absolute`` answers the *cruise*
    directory for a cruise trigger, so building the path from it produced
    ``…/260711_Pionerskiy@i/cfg_proc/run/(…).yaml`` while every real config lives in
    ``…/260711_Pionerskiy@i/_raw/cfg_proc/run/``.  ``processing.run`` reaches the right
    one through ``anchors.collect_anchors`` + ``anchors.merge_existed_cfgs``, so this
    calls the same pair rather than re-deriving the rule.
    """
    from tcm import anchors as tcm_anchors

    path_in = Path(data_path).absolute()
    dir_raw = paths.find_dir_raw_absolute(path_in)
    found = tcm_anchors.collect_anchors(path_in, dir_raw)
    if len(found) != 1:
        raise FileNotFoundError(
            f"{path_in} resolves to {len(found)} _raw anchors"
            f" — pass a single _raw path: {', '.join(map(str, found))}"
        )
    _merged, run_dir = tcm_anchors.merge_existed_cfgs(found)
    return str(run_dir / f"({'|'.join(stems)}).yaml")


RUN_KWARGS: dict[str, Any] = {
    "config_name": "config",
    "exit_on_error": False,
}


def run(data_path: str | Path, stems: Sequence[str], stem_path: str | None = None) -> Any:
    """Process the selected probes — the pipeline's own writes, unchanged.

    Without :attr:`SCAN_KWARGS`' phase stop, ``processing.run`` walks to
    ``control.execution.return_ = END``: coefficients, raw NC, no-avg and binned outputs.
    Stems become a composite run-YAML name so selection happens inside the
    pipeline, not in a second filtering pass here.

    *stem_path* is what :func:`run_yaml_path` resolved. The caller needs it to *report*
    the target, and resolving it again here walked the probe tree a second time from a
    second thread — so one button press logged the anchor lookup twice. It is optional so
    a direct caller still works.
    """
    stem_path = stem_path or run_yaml_path(data_path, stems)
    lf.info("Run {} probe(s) via {}", len(stems), stem_path)
    return cli.call_in_raw_dir(processing.run, raw={"path": stem_path}, **RUN_KWARGS)


class Shell:
    """One background job at a time, with the shared runtime as its state.

    The Panel side polls :attr:`result_queue`, :attr:`log_queue` and the progress
    snapshots; it never touches the worker thread.
    """

    def __init__(self) -> None:
        self.rt = Runtime()
        self._thr: threading.Thread | None = None
        self._lock = threading.Lock()
        self._tag: str | None = None  # the job in flight, by tag — see :attr:`job`

    @property
    def busy(self) -> bool:
        return self._thr is not None and self._thr.is_alive()

    @property
    def job(self) -> str | None:
        """The tag of the job in flight, or ``None`` — *which* job, not merely whether.

        ``busy`` cannot answer that, and one control has to know: entering a data path starts a
        **scan** and every edit starts a **preview**, both on this same worker. A merged
        Run/Pause button that reads :attr:`busy` therefore says *Pause* — orange, live — the
        moment a path is typed, which is a Run the user never asked for and never started.
        """
        return self._tag if self.busy else None

    @property
    def running(self) -> bool:
        """A **Run** is in flight: the one job the pause gate governs."""
        return self.job == RUN_TAG

    @property
    def result_queue(self):
        """Queue of ``(tag, payload)`` — ``job_ok``/``job_error`` for worker failures."""
        return self.rt.result_queue

    @property
    def log_queue(self):
        return self.rt.log_queue

    def submit(self, fun: Callable[..., Any], *args: Any, tag: str = "job_ok") -> bool:
        """Run *fun* in a worker thread; ``False`` when one is already running."""
        with self._lock:
            if self.busy:
                lf.debug("job already running — {} not submitted", fun.__name__)
                return False
            setup_job(self.rt)
            self._tag = tag  # read by :attr:`job` from the tick thread, hence before the start
            self._thr = threading.Thread(target=self._run_job, args=(fun, args, tag), daemon=True)
            self._thr.start()
            return True

    def await_idle(self, timeout: float | None = None) -> None:
        """Block until the worker finishes (tests and shutdown paths)."""
        if self._thr is not None:
            self._thr.join(timeout)

    # ── internals ────────────────────────────────────────────────────────────

    def _run_job(self, fun: Callable[..., Any], args: tuple, tag: str) -> None:
        try:
            # Covers the window between submit and the job's own `dictConfig`; what happens *during*
            # the job is covered by `keep_log_bridge`, which wraps `dictConfig` itself — hydra applies
            # its logging config inside `fun`, so a re-assert from out here is always undone by it.
            _reattach_log_bridge(self.rt)
            self.rt.result_queue.put((tag, fun(*args)))
        except (ExpectedUnavailable, FileNotFoundError) as exc:
            # Neither is a bug: a documented capability gap, or a path the pipeline rejected
            # (`tcm.cli` raises FileNotFoundError to say "that is not a data directory").
            # The message is the feedback; a traceback tells the user nothing actionable.
            lf.warning("{}: {}", fun.__name__, exc)
            self.rt.result_queue.put(("job_error", exc))
        except Exception as exc:  # noqa: BLE001 — any job failure is data for the pane, not a dead thread
            lf.exception("job {} failed", fun.__name__)
            self.rt.result_queue.put(("job_error", exc))
        finally:
            # The job is over whatever happened, so `busy`/`job` must not keep naming it: a stale
            # tag would leave the button reading "Pause" after the Run it belonged to had ended.
            self._tag = None


def _reattach_log_bridge(rt: Runtime) -> None:
    """Put the log bridge back after hydra has reconfigured logging. See :meth:`Shell._run_job`.

    Both the handler *and* root's level: ``Logger.isEnabledFor`` runs against root's effective
    level before any handler is consulted, so a re-attached DEBUG handler under a WARNING root
    receives nothing.  Absent when the Panel host never installed one (Tk owns its own), hence the
    walrus: this must never be the thing that raises on the way into a job.
    """
    if not (handler := rt.queue_handler):
        return
    import logging

    root = logging.getLogger()
    if root.level > logging.DEBUG:
        root.setLevel(logging.DEBUG)
    if handler not in root.handlers:
        root.addHandler(handler)
        lf.debug(
            "log bridge re-attached; root={} root_level={}",
            [type(h).__name__ for h in root.handlers],
            logging.getLevelName(root.level),
        )


def keep_log_bridge(rt: Runtime) -> None:
    """Re-attach the bridge after *any* logging reconfiguration, for as long as the process lives.

    Wrapping :func:`logging.config.dictConfig` is the only point that works, and the reason is
    ordering rather than taste: hydra applies its ``job_logging`` config *inside* the job
    (``cli.call_in_raw_dir`` → ``hydra_main``), so every attempt to re-assert from the outside —
    at submit (:func:`setup_job`) or around the call (:meth:`Shell._run_job`) — happens **before**
    the wipe and is undone by it. Measured with the real config: the handlers read
    ``['StreamHandler']`` again and the run's records went to the console.

    The runtimes are held in a list rather than captured in the closure so that a second workbench
    (the tests build one per case) is re-attached too, and the wrap is applied once.
    """
    global _dictconfig_patched
    _reattach_log_bridge(rt)
    if rt not in _BRIDGES:
        _BRIDGES.append(rt)
    if _dictconfig_patched:
        return
    import logging.config

    original = logging.config.dictConfig

    def dictConfig(config):  # noqa: N802 - the name is the stdlib's public API
        original(config)
        for known in _BRIDGES:
            _reattach_log_bridge(known)

    logging.config.dictConfig = dictConfig  # every caller, hydra included, goes through this
    _dictconfig_patched = True
    lf.debug("logging.config.dictConfig wrapped; the log bridge survives reconfiguration")


def setup_job(rt: Runtime) -> None:
    """Tk ``Worker._setup`` parity: argv hygiene + bridge install + dedup reset.

    The data path is fed as a ``raw.path`` override, never via ``sys.argv`` —
    Hydra's ANTLR override parser chokes on ``@``/``:``/``,`` in Windows paths.
    *All* of argv is dropped, not just the positional path: ``hydra_main`` parses
    ``sys.argv[1:]`` with its own argparse, so a flag the workbench itself
    understands (``python -m mult --port 5006``) aborts the first scan with a Hydra
    usage error.  Called on submit (main thread); the worker then only runs the job.
    """
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    sys.argv = sys.argv[:1]
    set_runtime(rt)
    set_tqdm_class(GuiTqdm)
    if handler := rt.queue_handler:
        handler.reset_dedup()
    _reattach_log_bridge(rt)

