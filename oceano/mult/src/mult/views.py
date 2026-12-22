"""Panel views over the shell — the parts of F that a browser would drive.

Each pane is a thin widget over a pure function, so the state→view mapping is testable
without a browser: :func:`candidate_frame` builds the metadata table,
:func:`progress_panes` reads the runtime snapshots.  The log surface lives in
:mod:`mult.log_view`; only the widget construction here needs ``panel``.

Reused rather than rebuilt: :class:`tcm_gui.log_bridge.QueueHandler` (pause checkpoint,
message freezing, consecutive-duplicate suppression) and :class:`tcm_gui.runtime.Runtime`.
Both are import-safe without a display, which is what keeps the workbench headless.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from queue import Empty
from typing import Any

from utils import log_init

from mult import shell, status_bar

lf = log_init.LoggingStyleAdapter(__name__)


def candidate_frame(candidates: Sequence[shell.Candidate], states: Sequence[Any] = ()) -> Any:
    """Scanned probes → the metadata table, one row per probe.

    ``select`` starts ``False``: a Run must be an explicit choice, never "everything
    the scan happened to find".  The ``tab`` column carries the rail cell text
    (dirty dots + muted marker) from *states* — plain stem before any state exists.
    The frame keeps its columns when empty so the Tabulator renders headers.
    """
    import pandas as pd

    labels = {t.stem: t.label for t in states}
    return pd.DataFrame(
        [
            {
                "select": False,
                "tab": labels.get(c.stem, c.stem),
                "stem": c.stem,
                "pcid": c.pcid,
                "path": c.get("input.path", ""),
            }
            for c in candidates
        ],
        columns=["select", "tab", "stem", "pcid", "path"],
    )


def relabel(frame: Any, states: Sequence[Any]) -> Any:
    """Recompute the ``tab`` column in place-preserving order (mute/dirty/progress).

    Rewriting the whole frame would drop the explicit ``select`` choices the user
    already made; only the label column changes with the tab state.
    """
    labels = {t.stem: t.label for t in states}
    return frame.assign(tab=[labels.get(s, s) for s in frame["stem"]])


def run_choice(frame: Any, states: Sequence[Any]) -> list[str]:
    """Explicit checkbox choice minus muted — Run stems, frame order preserved.

    Composes [muted stems](tabs.py): mute excludes once (a row absent from *states*
    is unmuted), then the checkbox column decides.  No all-by-default Run.
    """
    from mult.tabs import muted_stems

    drop = muted_stems(states)
    return [
        stem for sel, stem in zip(frame["select"], frame["stem"], strict=False) if sel and stem not in drop
    ]


def run_ready(frame: Any, states: Sequence[Any], bad: Sequence[str]) -> bool:
    """Run gate: an explicit choice exists AND no validation violations.

    The Tk ``is_path_valid + is_dates_valid`` line composed with
    :func:`run_choice` — a selected but invalid probe must not run.
    """
    return bool(run_choice(frame, states)) and not bad


def fill_once(
    rows: list[shell.Candidate],
    stems: Sequence[str],
    filled: set[str],
    fill: Callable[[shell.Candidate], shell.Candidate],
) -> int:
    """Lazy fill on select: one recompose per stem, ever. Returns rows filled.

    Tk ``_lazy_fill_for_stem`` on rail select — the ``filled`` set is the guard
    that keeps a re-select cheap.
    """
    n = 0
    for i, row in enumerate(rows):  # rows mutate in place — the table's source stays one list
        if row.stem in stems and row.stem not in filled:
            filled.add(row.stem)
            rows[i] = fill(row)
            n += 1
    return n


def install_log_bridge(shell_: shell.Shell) -> Any:
    """Attach the shared QueueHandler to the root logger; return it for cleanup.

    **Idempotent**: a handler already draining this shell's queue is returned as-is.  The bridge
    cannot be installed once and trusted — hydra's ``dictConfig`` (``hydra.job_logging``, applied
    by every ``cli.call_in_raw_dir``) is *non-incremental*: ``logging.config`` clears
    ``root.handlers`` before adding its own console handler, so the in-page log pane goes silent
    after the first scan.  The host re-asserts it on its tick (:func:`poll_session`), which
    is the same treatment every other piece of session state gets.

    Two things this must do besides attaching, both of which a Run depends on and a scan did
    not, because the scan's records are emitted before the first swap and the run's after:

    * **Record the handler on ``rt.queue_handler``** — :func:`mult.shell.setup_job` reads it to
      re-attach the bridge *inside the worker*, before the pipeline reconfigures logging.  Without
      the assignment that re-attach is a silent no-op on an attribute that stayed ``None``, and
      every record of the run went to the console.
    * **Set its level** — ``log_bridge.install`` lowers it to DEBUG; a bare ``addHandler`` leaves
      it at the root's effective WARNING, so the pane would show only warnings and errors.
    * **Lower the *root* level too** — a handler level only filters what reaches it; ``Logger.isEnabledFor``
      on the emitting logger runs first, against the root's effective level.  ``utils.logging_config.setup_logging``
      leaves root at WARNING whenever it finds handlers already attached (it returns rather than reconfigure),
      so the pipeline's ``tcm.*`` INFO records were discarded *before* any handler saw them — the pane
      rendered the scan's warnings and nothing else, and a run (all INFO) came up blank.  Recorded at
      debug on the root and on the ``tcm`` logger, the two the pipeline emits through.
    """
    import logging

    from tcm_gui.log_bridge import QueueHandler

    root = logging.getLogger()
    for existing in root.handlers:
        if isinstance(existing, QueueHandler) and existing.q is shell_.log_queue:
            return existing  # already bridging this shell: a second one duplicates every line
    handler = QueueHandler(shell_.log_queue, shell_.rt.pause_gate)
    handler.setLevel(logging.DEBUG)  # tcm_gui parity: the pane is the full log, not warnings only
    for target in (root, logging.getLogger("tcm")):  # the gate every tcm.* record passes
        if target.level > logging.DEBUG:
            lf.debug(
                "lowering {} from {} to DEBUG for the log pane",
                target.name,
                logging.getLevelName(target.level),
            )
            target.setLevel(logging.DEBUG)
    root.addHandler(handler)
    shell_.rt.queue_handler = handler  # what setup_job re-attaches after hydra swaps the handlers
    shell.keep_log_bridge(shell_.rt)  # ...and what survives the dictConfig that happens inside a job
    lf.debug(
        "log bridge installed on rt, level={} root={} root_level={}",
        handler.level,
        [type(h).__name__ for h in root.handlers],
        logging.getLevelName(root.level),
    )
    return handler


def dispatch_results(shell_: shell.Shell, on_result: Callable[[str, Any], None]) -> int:
    """Drain ``result_queue`` → *on_result(kind, payload)* per record; returns count.

    Pure against the queue — the periodic wrapper (:func:`poll_results`) and the
    tests share this one dispatch, mirroring Tk's static ``_RESULT_HANDLERS`` map.
    """
    n = 0
    while True:
        try:
            kind, payload = shell_.result_queue.get_nowait()
        except Empty:
            break
        on_result(kind, payload)
        n += 1
    return n


#: The one registered session tick — Panel 1.9's API has no name-replace, so a
#: rebuild stops the previous callback instead of stacking (one active session,
#: matching the process-global Hydra/one-worker constraint of the shell).
_POLL: Any = None

#: The thread that drives the tick on a host with no event loop — ``{"thread": …,
#: "stop": threading.Event | None}``. See :func:`poll_session` for why one is needed.
_THREAD: dict[str, Any] = {"thread": None, "stop": None}


def _panel_started(cb: Any) -> bool:
    """Did Panel actually schedule *cb*? ``True`` when the document owns the tick.

    ``PeriodicCallback.start`` has three branches: a document session hands the callback
    to Bokeh, a server thread schedules it, and otherwise it asks
    ``asyncio.get_running_loop()``. Under marimo none of the three applies — a cell runs
    on a kernel thread with no loop — so Panel sets ``running = True`` and leaves
    ``_cb = None``. The callback then never fires *and never says so*, which is why this
    reads the private field rather than ``running``: ``running`` is ``True`` in the
    broken case too. Measured in a marimo kernel: ``_cb is None``, ``running True``,
    zero ticks.
    """
    return getattr(cb, "_cb", None) is not None


def _start_thread_tick(body: Callable[[], Any], period: int) -> None:
    """Drive *body* on a daemon thread — the marimo host's only working clock.

    A thread is sound here because marimo's Panel bridge pushes through
    ``broadcast_notification`` → ``Stream.write``, a plain ``threading.Lock``-guarded
    call with no loop involved; ``Stream.copy_for_thread`` exists for exactly this case.
    Under the FastAPI host the document owns the tick instead, so only one of the two
    ever runs.
    """
    import threading

    stop = threading.Event()

    def _loop() -> None:
        while not stop.wait(period / 1000):
            try:
                body()
            except Exception:  # noqa: BLE001 — one bad tick must not kill the session clock
                lf.exception("session tick failed")

    _THREAD["stop"] = stop
    _THREAD["thread"] = threading.Thread(target=_loop, name="mult-tick", daemon=True)
    _THREAD["thread"].start()
    lf.info("session tick on a thread: no event loop on this host (period {}ms)", period)


def stop_poll() -> None:
    """Stop the tick, whichever clock is carrying it — one place, as promised above."""
    global _POLL

    if _POLL is not None:
        _POLL.stop()
        _POLL = None
    if _THREAD["stop"] is not None:
        _THREAD["stop"].set()
        _THREAD["thread"] = _THREAD["stop"] = None


#: Border for a group of controls that belong together (scan+run, browse, log …).
#: One visual rule for every group, so "which controls work together" is readable at a
#: glance instead of inferred from spacing.
GROUP_BORDER: dict[str, str] = {
    "border": "1px solid var(--panel-border-color, #ccc)",
    "border-radius": "4px",
    "padding": "6px 8px",
    "margin": "2px 0",
}


def bordered(*objects: Any) -> Any:
    """Lay *objects* out as one bordered group — the shared visual rule, applied once."""
    import panel as pn

    return pn.Column(*objects, styles=GROUP_BORDER, sizing_mode="stretch_width")


def build_scan_table(
    candidates: Sequence[shell.Candidate], selection: Callable[[list[str]], Any] | None = None
) -> Any:
    """Metadata Tabulator; *selection* receives the picked stems.

    Panel reports 1-based row positions, so the index is translated back to 0-based
    before the stems are read off — an off-by-one here would run the wrong probe.
    """
    import panel as pn

    frame = candidate_frame(candidates)
    table = pn.widgets.Tabulator(
        frame,
        # editors={col: None} locks a column; Tabulator.disabled is a single bool
        editors={"select": {"type": "boolean"}, "tab": None, "stem": None, "pcid": None, "path": None},
        header_filters=True,
    )

    def _on_select(_event: Any) -> None:
        if selection is not None and (picked := table.selection):
            selection([frame.iloc[i - 1].stem for i in picked])

    table.param.watch(_on_select, "selection")
    return table


def progress_panes(shell_: shell.Shell) -> tuple[Any, Any]:
    """(overall, stage) progress bars mirroring the runtime snapshots."""
    import panel as pn

    return tuple(
        _progress_bar(pn, name, *getattr(shell_.rt, f"progress_{key}").snapshot())
        for name, key in (("Overall", "overall"), ("Stage", "stage"))
    )


def _progress_bar(pn: Any, name: str, current: int, total: int, desc: str) -> Any:
    """One bar.

    ``max`` is assigned before ``value``: Panel validates the pair on every write, so
    raising the ceiling afterwards would reject the value that no longer fits it.
    """
    bar = pn.indicators.Progress(label=name, sizing_mode="stretch_width")
    _set_bar(bar, current, total, desc)
    return bar


def _set_bar(bar: Any, current: int, total: int, desc: str) -> None:
    """Raise the ceiling first, then the value; clamp so a shrinking total cannot raise."""
    bar.max = max(total, 1)
    bar.value = min(current, bar.max)
    bar.description = desc


def refresh_progress(shell_: shell.Shell, bars: tuple[Any, Any]) -> None:
    """Copy the runtime snapshots into the bars (the UI polls; it never writes)."""
    for bar, key in zip(bars, ("overall", "stage"), strict=True):
        current, total, desc = getattr(shell_.rt, f"progress_{key}").snapshot()
        _set_bar(bar, current, total, desc)


def session_tick(
    shell_: shell.Shell,
    bars: tuple[Any, Any],
    on_result: Callable[[str, Any], None],
    on_progress: Callable[[], None] | None = None,
    on_log: Callable[[], int] | None = None,
    on_tick: Callable[[], None] | None = None,
) -> int:
    """One 300 ms tick: drain results, repaint progress, drain the log, host hook. Returns count.

    The Tk has a single ``_poll_progress``; keeping results, progress and the log in one
    tick means one place decides what the session looks like, and one place to stop it.
    ``on_tick`` is the host's hook for work that also belongs on that clock but is not
    a repaint — today the pending-preview submit, which must not become a second timer.
    """
    n = dispatch_results(shell_, on_result)
    refresh_progress(shell_, bars)
    if on_progress is not None:
        on_progress()
    if on_log is not None:
        on_log()
    if on_tick is not None:
        on_tick()
    return n


def poll_session(
    shell_: shell.Shell,
    bars: tuple[Any, Any],
    on_result: Callable[[str, Any], None],
    on_progress: Callable[[], None] | None = None,
    on_log: Callable[[], int] | None = None,
    on_tick: Callable[[], None] | None = None,
    period: int = 300,
) -> Any:
    """:func:`session_tick` on whichever clock the host provides; a rebuild replaces it.

    Panel's own ``PeriodicCallback`` is preferred and is what runs under the FastAPI
    host. Under marimo it *appears* to start and never fires (:func:`_panel_started`), so
    the tick falls back to a daemon thread — without which no result is ever drained and
    the workbench looks live while doing nothing. The two are mutually exclusive, so a
    scan cannot be dispatched twice.
    """
    global _POLL

    import panel as pn

    stop_poll()

    def body() -> Any:
        return session_tick(shell_, bars, on_result, on_progress, on_log, on_tick)

    _POLL = pn.state.add_periodic_callback(body, period=period)
    if not _panel_started(_POLL):
        _POLL.stop()  # never scheduled; `stop` only clears the running flag it wrongly set
        _start_thread_tick(body, period)
    return _POLL


def build_pause_button(shell_: shell.Shell) -> Any:
    """Toggle the shared pause gate; the label follows the gate, not a local flag.

    Built **disabled** and left to :func:`sync_pause`: Pause gates a *running* pipeline, so
    offering it with nothing running is a control that lies about what is happening. The
    tick calls :func:`sync_pause`, so the button is honest without a second timer.
    """
    import panel as pn

    gate = shell_.rt.pause_gate
    button = pn.widgets.Button(label="Pause", color="primary", width=100, disabled=True)

    def _toggle(_event: Any) -> None:
        gate.resume() if gate.paused else gate.pause()
        sync_pause(button, shell_)
        lf.debug("pause gate → paused={}", gate.paused)

    button.on_click(_toggle)
    return button


def sync_pause(button: Any, shell_: shell.Shell) -> None:
    """Match *button* to the shell: enabled only while a **Run** runs, labelled by the gate.

    Same rule as :func:`sync_run_button` — the gate stops the pipeline at its checkpoints, and a
    scan or a preview has none, so a Pause offered for those is a control that cannot do what it
    says.
    """
    paused = shell_.rt.pause_gate.paused
    button.disabled = not shell_.running
    want = "Resume" if paused else "Pause"
    if button.label != want:  # a bare compare: assigning every 300ms would spam a sync
        button.label = want


def build_run_button(shell_: shell.Shell, loc: Any, on_run: Any, enabled: Any) -> Any:
    """One button: **Run while idle, Pause while running** — the ``tcm_gui`` contract.

    Two buttons for one lifecycle is worse than one button that says what it will do next.
    A Pause that is clickable before anything runs is a control that lies; a Run that
    stays enabled mid-run invites a second job the worker will refuse. The label, the
    colour and the enabled state all come from one predicate, so they cannot disagree —
    ``sync_run_button`` is called from the tick and after every gate change.

    *enabled* is the host's own Run gate (a selection and no blocking trigger). It is
    passed in rather than imported so this module keeps no knowledge of the rail or the
    session.
    """
    from functools import partial

    import panel as pn

    gate = shell_.rt.pause_gate
    button = loc.widget(partial(pn.widgets.Button, width=140), "workbench.run")
    # `run` is in `app._HINT_KEYS` and `status.hint.run` is translated, but nothing attached the
    # class the hover script keys on — the one control whose key and caption already existed.
    # Logged because the class is invisible from here: the hint map is filled at build time and
    # read in the browser, so a missing class looks exactly like a hover script that never ran.
    # **This is the only place the Run hint is attached.** The caller used to repeat it, which
    # appended a second `mult-hint-run` to the same button — harmless to the selector but a lie
    # about where the contract lives, so the ownership is stated here instead.
    button.css_classes = [*getattr(button, "css_classes", []), status_bar.hint_class("run")]
    lf.debug("run button hint class={} css_classes={}", status_bar.hint_class("run"), button.css_classes)

    def _click(event: Any) -> None:
        if shell_.running:  # a Run is in flight: this press is a pause, never a second Run
            gate.resume() if gate.paused else gate.pause()
            lf.debug("run button → pause toggle, paused={}", gate.paused)
        elif shell_.busy:
            # A scan or a preview holds the worker. The button is disabled so this is only
            # reachable from a stale press, and toggling the gate would pause a job that has no
            # checkpoints to stop at — so it is refused, loudly enough to read in the log.
            lf.info("run button pressed while {} runs — ignored", shell_.job)
        else:
            on_run(event)
        sync_run_button(button, shell_, loc, enabled())

    button.on_click(_click)
    sync_run_button(button, shell_, loc, enabled())
    return button


def sync_run_button(button: Any, shell_: shell.Shell, loc: Any, run_ready: bool) -> None:
    """The button states what it will do next, and whether it is live at all.

    **Pause is spoken for a Run only** (``Shell.running``), never for any busy worker. Typing a
    data path starts a scan and every config edit starts a preview, all on the same thread, so a
    ``busy``-driven button turned orange and read *Пауза* the moment a path was entered — a Run
    the user never pressed and never started. While some *other* job holds the worker the button
    keeps saying Run and is **disabled**: the worker would refuse the job, and saying so is
    cheaper than a Pause that pauses nothing.
    """
    from mult import i18n

    running = shell_.running
    key = (
        ("workbench.resume" if shell_.rt.pause_gate.paused else "workbench.pause") if running else "workbench.run"
    )
    label = i18n.label(loc.current, key)
    if button.label != label:
        button.label = label
    button.color = "warning" if running else "success"
    # Live in exactly two states: a Run is in flight (it pauses), or the worker is free and the
    # host's gate is open. The middle case — gate open, worker busy — is a Run the worker would
    # refuse, so it is disabled rather than offered.
    button.disabled = not (running or (run_ready and not shell_.busy))


def start_run(
    shell_: shell.Shell, data_path: str, stems: Sequence[str], on_submit: Callable[[str], Any] | None = None
) -> bool:
    """Submit a Run for *stems* on the worker; report the composite YAML it targets.

    Returns ``False`` when nothing is selected or a job is already running — the
    caller shows that, rather than queueing a second Run against the same files.
    """
    if not stems:
        lf.info("Run requested with no selection — nothing to do")
        return False
    stem_path = shell.run_yaml_path(data_path, stems)
    if on_submit is not None:
        on_submit(stem_path)
    return shell_.submit(shell.run, data_path, list(stems), stem_path, tag=shell.RUN_TAG)
