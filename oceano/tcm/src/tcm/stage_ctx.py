"""Context-var driven state tracking: log context, boundary marks, progress.

Three hierarchical scopes — probe / stage / sublevel — rendered as one
formatted line::

    1/4. Load›1/3. Read›Chunk 2/3    (path caption: 42% Probe i90)

The setters are the single state entry point: each updates contextvars,
arms a boundary mark, and — when given details — emits the boundary record
itself, so a state transition is logged and GUI-visible from the call alone::

    set_stage(1, "load", "Loading %s", path.name)
    # INFO:  [## Probe i90›Load] Loading @i90.TXT

    set_sublevel("read", "chunk %d/%d", k, n)
    # DEBUG: [### Probe i90›Load›Read] chunk 2/3

    tick()   # advance stage counter + progress bar (no log — pure state)

    finish(summary)
    # INFO:  [# Done] 2 probes: i90, i67 ok | 0 failed ()

The terminal boundary is level 1, not a stage: it starts a fresh probe scope
that is never processed and closes the last stage in the journal.

Progress bar positioning is centralised here: ``set_probe(stem_idx=…,
n_cfgs_total=…)`` computes the per-probe base offset; ``set_stage_plan()``
records the unique logical stages and the per-canonical-stage tick counts;
``tick()`` auto-increments the tick counter and updates both progress sinks.

The full hierarchy is published immediately on every boundary (not only via
the next log record): the GUI line owns ``progress_overall.desc`` and the
bottom bar owns ``progress_stage``.  ``NC``/``TSV``/``combine`` collapse into
the logical ``write`` stage; their bin counters travel as ``Chunk n/N``.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import sys

from tcm.states import (
    DONE_MARK,
    HIER,
    display_name,
    fmt_item,
    logical_plan,
    logical_stage,
    sub_index,
    sub_plan,
)

# Shared caller-frame resolver — absent in minimal installs without utils.
try:
    from utils.logging_config import apply_caller_frame, find_caller_frame
except ImportError:  # pragma: no cover - tcm normally depends on utils
    apply_caller_frame = find_caller_frame = None  # type: ignore[assignment]

# Optional GUI bridge — no-op when GUI is not installed.
try:
    from tcm_gui import progress_bridge as _pb
    from tcm_gui.progress_bank import _ORDER as _ORDER
    from tcm_gui.progress_bank import WEIGHTS as _WEIGHTS
    from tcm_gui.progress_bank import canon_stage as _canon_stage
except ImportError:
    _pb = None  # type: ignore[assignment]
    _WEIGHTS = _ORDER = _canon_stage = None  # type: ignore[assignment]

# ── Context variables (task-local, thread-safe) ─────────────────────────

_cv_probe_id = contextvars.ContextVar("probe_id", default="")
_cv_probe_idx = contextvars.ContextVar("probe_idx", default=0)  # 1-based
_cv_cfg_idx = contextvars.ContextVar("cfg_idx", default=0)  # 1-based within probe
_cv_n_probes = contextvars.ContextVar("n_probes", default=0)
_cv_n_cfgs = contextvars.ContextVar("n_cfgs", default=0)
_cv_stage_num = contextvars.ContextVar("stage_num", default=0)  # logical 1-based
_cv_stage_name = contextvars.ContextVar("stage_name", default="")
_cv_sub = contextvars.ContextVar("sublevel", default="")
_cv_sub_idx = contextvars.ContextVar("sub_idx", default=0)
_cv_sub_total = contextvars.ContextVar("sub_total", default=0)
# Non-probe section stack (Plot, Zoom, …): rendered before/without a probe and ignored
# by the journal's probe tree because its prefix does not start with ``Probe ``.
_cv_section: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar("section", default=())
# Boundary mark armed by the setters: 1 probe / 2 stage / 3 sublevel;
# consumed by StageContextFilter on the first record that passes it.
_cv_fresh = contextvars.ContextVar("fresh", default=0)
# Run terminal marker: ``_build_prefix`` renders it as plain ``Done`` (no probe).
_cv_terminal = contextvars.ContextVar("terminal", default=False)
# One-shot prefix override for stage/substage ``done`` markers.
_cv_mark_override = contextvars.ContextVar("mark_override", default="")
# Progress positioning — set once per config by set_probe / set_stage_plan.
_cv_probe_base = contextvars.ContextVar("probe_base", default=0)
_cv_probe_total = contextvars.ContextVar("probe_total", default=0)
_cv_n_active = contextvars.ContextVar("n_active", default=0)
_cv_tick_idx = contextvars.ContextVar("tick_idx", default=0)
# Intra-canonical-stage tick tracking — keeps ProgressBank.inner in sync
# when multiple pipeline stages map to the same bank stage (NC+TSV→Save).
_cv_canon_total = contextvars.ContextVar("canon_total", default=0)
_cv_canon_tick = contextvars.ContextVar("canon_tick", default=0)
_cv_canon_last = contextvars.ContextVar("canon_last", default="")
# Intra-stage sub-step progress — set by set_work, advanced by advance().
_cv_work_total = contextvars.ContextVar("work_total", default=0)
_cv_work_done = contextvars.ContextVar("work_done", default=0)
# Chunk counter shown after the hierarchy (read/NC/TSV/binning).
_cv_chunk_done = contextvars.ContextVar("chunk_done", default=0)
_cv_chunk_total = contextvars.ContextVar("chunk_total", default=0)
# Sublevel that owns the chunk counter; it keeps the bar/tree row current while
# nested sublevels (velocity/pressure) run inside the owning loop.
_cv_chunk_leaf = contextvars.ContextVar("chunk_leaf", default="")

_ALL_CVS = (
    (_cv_probe_id, ""),
    (_cv_probe_idx, 0),
    (_cv_cfg_idx, 0),
    (_cv_n_probes, 0),
    (_cv_n_cfgs, 0),
    (_cv_stage_num, 0),
    (_cv_stage_name, ""),
    (_cv_sub, ""),
    (_cv_sub_idx, 0),
    (_cv_sub_total, 0),
    (_cv_section, ()),
    (_cv_fresh, 0),
    (_cv_terminal, False),
    (_cv_mark_override, ""),
    (_cv_probe_base, 0),
    (_cv_probe_total, 0),
    (_cv_n_active, 0),
    (_cv_tick_idx, 0),
    (_cv_canon_total, 0),
    (_cv_canon_tick, 0),
    (_cv_canon_last, ""),
    (_cv_work_total, 0),
    (_cv_work_done, 0),
    (_cv_chunk_done, 0),
    (_cv_chunk_total, 0),
    (_cv_chunk_leaf, ""),
)

# Boundaries carry name=tcm.stage_ctx (framework event) and funcName of the
# caller (stacklevel=2) — distinct from module logs in the file format.
_lf = logging.getLogger(__name__)

# Per-canonical-stage tick counts — set by set_stage_plan, read by tick().
# Module-level (not contextvar) because it's set once per probe and read
# in the same worker thread.
_canon_counts: dict[str, int] = {}

# Unique logical stage names in execution order — read by the GUI stage tree
# to pre-create the hierarchy.  Kept after clear(): the last plan still
# describes the tab.
_stage_plan: list[str] = []


# ── Publish helpers ───────────────────────────────────────────────────────


def _runtime():
    return _pb.get_runtime() if _pb else None


def _publish_overall() -> None:
    """Publish the current hierarchy line without changing progress fraction."""
    if not (rt := _runtime()):
        return
    snap = getattr(rt.progress_overall, "snapshot", None)
    cur, tot = snap()[:2] if callable(snap) else (0, 0)
    rt.progress_overall.set(cur, tot, _build_display())


def _publish_stage(leaf: str, done: int, total: int) -> None:
    """Publish the bottom bar / stage-tree leaf (``0/0`` clears the row).

    ``progress_stage`` also receives task-level tqdm updates, so the stage tree
    reads the dedicated ``progress_chunk`` channel to keep the owning sublevel
    (Binning/NC/TSV) count stable during those bars.
    """
    if rt := _runtime():
        rt.progress_stage.set(done, total, leaf)
        if (chunk := getattr(rt, "progress_chunk", None)) is not None:
            chunk.set(done, total, leaf)


def _chunk(done: int | None = None, total: int | None = None) -> str:
    """Render ``Chunk done/total``; empty when no count is known."""
    d = _cv_chunk_done.get() if done is None else done
    t = _cv_chunk_total.get() if total is None else total
    return f"Chunk {d}/{t}" if t > 0 else ""


def _chunk_now() -> tuple[int, int]:
    """Current chunk counter pair (fallback to the stage work counter)."""
    return _cv_chunk_done.get(), _cv_chunk_total.get()


# ── Setters ─────────────────────────────────────────────────────────────


def set_probe(
    probe_id: str,
    probe_idx: int = 0,
    cfg_idx: int = 0,
    n_probes: int = 0,
    n_cfgs: int = 0,
    stem_idx: int = 0,
    n_cfgs_total: int = 0,
) -> None:
    """Set probe-level context — call once per config in the processing loop.

    Clears stage/sublevel/tick scopes.  When *stem_idx* and *n_cfgs_total*
    are given, computes progress bar positioning (100 units per config).
    """
    _cv_probe_id.set(probe_id)
    if probe_idx:
        _cv_probe_idx.set(probe_idx)
    if cfg_idx:
        _cv_cfg_idx.set(cfg_idx)
    if n_probes:
        _cv_n_probes.set(n_probes)
    if n_cfgs:
        _cv_n_cfgs.set(n_cfgs)
    _cv_stage_num.set(0)
    _cv_stage_name.set("")
    _cv_sub.set("")
    _cv_sub_idx.set(0)
    _cv_sub_total.set(0)
    _cv_fresh.set(1)
    _cv_tick_idx.set(0)
    _cv_chunk_done.set(0)
    _cv_chunk_total.set(0)
    _cv_chunk_leaf.set("")
    _cv_probe_base.set((stem_idx - 1) * 100 if stem_idx else 0)
    _cv_probe_total.set(n_cfgs_total * 100 if n_cfgs_total else 0)
    if rt := _runtime():
        rt.probe_id = probe_id
        rt.progress_overall.set(_cv_probe_base.get(), _cv_probe_total.get(), _build_display())
    _publish_stage("", 0, 0)


def finish(summary: str) -> None:
    """Emit ``[# Done] {summary}`` as the run's terminal boundary.

    Behaves like the start of a fresh probe scope that is never processed:
    resets stage/sub/tick/chunk context and progress, but opens no stage.  Call
    after run-level combine and after publishing ``Runtime.run_summary``.
    """
    set_probe("")
    _cv_terminal.set(True)
    _cv_fresh.set(1)
    try:
        _lf.info("%s", summary, stacklevel=2)
    finally:
        # The boundary mark is consumed synchronously by the filter; never
        # leave a stale fresh/terminal state for the next record.
        _cv_terminal.set(False)
        _cv_fresh.set(0)


def done(
    details: str = "",
    *args,
    done_n: int | None = None,
    total: int | None = None,
    sub: bool = True,
    probe: bool = True,
) -> None:
    """Emit an optional stage/substage completion marker.

    ``[# …›Stage done]`` or ``[# …›Stage done done/total]`` closes the matching
    tree row without changing progress or opening a new stage.  *details* is
    the recommended place for final stage statistics.  *total* requires a
    counter and lets the tree close only when ``done_n == total``.
    """
    stage = _cv_stage_name.get()
    if not stage:
        return
    parts = [f"Probe {pid}"] if probe and (pid := _cv_probe_id.get()) else []
    parts.append(display_name(stage))
    if sub and (sub_name := _cv_sub.get()):
        parts.append(display_name(sub_name))
    suffix = " done"
    if total is not None:
        suffix += f" {done_n or 0}/{total}"
    _cv_mark_override.set(HIER.join(parts) + suffix)
    _cv_fresh.set(1)
    try:
        _lf.info(details, *args, stacklevel=2)
    finally:
        _cv_mark_override.set("")
        _cv_fresh.set(0)


def note(details: str, *args) -> None:
    """Emit an INFO boundary note for the current scope without changing state.

    The record carries the same ``[# …]`` mark a stage boundary would: probe
    level when no stage is open, stage/sublevel depth otherwise.  Used for
    human-readable section starts/ends that are not progress ticks.
    """
    level = 3 if _cv_sub.get() else 2 if _cv_stage_name.get() else 1 if _cv_probe_id.get() else 0
    _cv_fresh.set(max(level, len(_cv_section.get())))
    try:
        _lf.info(details.format(*args) if args else details, stacklevel=2)
    finally:
        _cv_fresh.set(0)


@contextlib.contextmanager
def section(name: str, details: str = "", *args):
    """Open a non-probe section (``Plot``, ``Zoom``, …) for the span of a ``with`` block.

    Nested sections stack with the hierarchy separator: ``Plot`` → ``Plot›Load`` →
    ``Plot›Load›Chunk``.  The prefix never starts with ``Probe `` when no probe is
    active, so the journal's probe tree ignores these records while the console
    and log file still show and colour them.
    """
    token = begin_section(name, details, *args)
    try:
        yield
    finally:
        end_section(token)


def begin_section(name: str, details: str = "", *args) -> contextvars.Token:
    """Open a section for an event span (no ``with`` block); close with :func:`end_section`.

    For spans that outlive one call, like user activity between Scan and Run:
    the GUI thread opens it once and every later record on that thread nests
    under it.  Contexts are per-thread, so the span never leaks into a Run
    worker started afterwards.
    """
    prev = _cv_section.get()
    token = _cv_section.set((*prev, name))
    _cv_fresh.set(len(prev) + 1)
    _lf.info(details.format(*args) if args else details or name, stacklevel=2)
    return token


def end_section(token: contextvars.Token) -> None:
    """Close a span opened by :func:`begin_section` (silent no-op in another context)."""
    try:
        _cv_section.reset(token)
    except ValueError:  # token created in another context (thread): nothing to close here
        _lf.debug("section end ignored: the span was opened in another context")


def set_stage_plan(n_active: int, stages: list | None = None) -> None:
    """Record the active tick count and the unique logical stage plan.

    *stages* is the full tick list (``load, coefs, proc, NC×bins, TSV×bins``);
    ``_stage_plan`` keeps one entry per logical stage for display.  The
    per-canonical tick counts keep ``bank.inner()`` smooth when several
    pipeline stages map to one bank stage (NC+TSV→Save).
    """
    _cv_n_active.set(n_active)
    global _canon_counts, _stage_plan
    _canon_counts = {}
    _stage_plan = logical_plan(stages) if stages else []
    if stages and _canon_stage is not None:
        for s in stages:
            c = _canon_stage(str(s))
            if c:
                _canon_counts[c] = _canon_counts.get(c, 0) + 1


def stage_plan() -> list[str]:
    """Unique logical stage names in execution order for the current/last probe."""
    return list(_stage_plan)


def probe_id() -> str:
    """Current probe id (empty outside a probe scope)."""
    return _cv_probe_id.get()


def _logical_num(stage_num: int, stage_name: str) -> int:
    """Map a stage name to its 1-based position in the logical plan."""
    logical = logical_stage(stage_name)
    return _stage_plan.index(logical) + 1 if _stage_plan and logical in _stage_plan else stage_num


def set_stage(stage_num: int, stage_name: str, details: str = "", *args) -> None:
    """Set stage-level context — call at each processing phase boundary.

    With *details* (printf fmt + args) the boundary record is emitted here
    at INFO: ``[## …›N. Name/T] <rendered>``.  Without — the mark rides on
    the stage's next natural log record.  Clears the sublevel and chunk
    scopes.  :func:`progress_bridge.stage_desc` only updates the bank; the
    full state line is published here from the context.
    """
    logical = logical_stage(stage_name)
    _cv_stage_num.set(_logical_num(stage_num, logical))
    _cv_stage_name.set(logical)
    _cv_sub.set("")
    _cv_sub_idx.set(0)
    _cv_sub_total.set(0)
    _cv_chunk_done.set(0)
    _cv_chunk_total.set(0)
    _cv_chunk_leaf.set("")
    _cv_fresh.set(2)
    if details:
        _lf.info(details, *args, stacklevel=2)
    if _pb:
        _pb.stage_desc(logical)
    _publish_stage("", 0, 0)
    _publish_overall()


def set_sublevel(
    name: str,
    details: str = "",
    *args,
    chunk: int | None = None,
    chunk_total: int | None = None,
) -> None:
    """Set sublevel context — a sub-stage within a stage (chunk pass, kernel).

    Publishes the new leaf immediately to both progress sinks so the GUI line
    and bottom bar advance with the log record, not on the next record.
    *chunk* / *chunk_total* claim the counter for *name* when the caller owns
    an explicit loop; otherwise the counter stays on its owner (stage work or
    an outer pass), so nested ``velocity``/``pressure`` runs keep
    reporting the binning index on the ``Binning`` row.

    A new sublevel always emits its own DEBUG boundary when the caller gives no
    details: without it a tiny step (``filter_nan_out``/``velocity``) can be
    entirely absent from the journal when the next setter overwrites the mark.
    """
    prev = _cv_sub.get()
    _cv_sub.set(name)
    stage = _cv_stage_name.get()
    _cv_sub_idx.set(sub_index(stage, name))
    _cv_sub_total.set(len(sub_plan(stage)))
    if chunk_total is not None:
        _cv_chunk_done.set(chunk or 0)
        _cv_chunk_total.set(chunk_total)
        _cv_chunk_leaf.set(name)
    _cv_fresh.set(3)
    if _cv_stage_name.get():  # a bare section (Plot) owns no stage-bar slot
        done, total = _chunk_now()
        _publish_stage(_cv_chunk_leaf.get() or name, done, total)
        _publish_overall()
    # The GUI may poll progress_chunk after a fast kernel has already advanced;
    # attach the pass counter to the boundary record so no index is lost.
    extra = {"stage_chunk": (chunk or 0, chunk_total)} if chunk_total is not None else {}
    if details:
        _lf.debug(details, *args, stacklevel=2, extra=extra)
    elif name != prev:
        _lf.debug("%s", display_name(name), stacklevel=2, extra=extra)  # boundary record


def set_work(n: int) -> None:
    """Declare sub-step count for the current stage.

    Call after ``set_stage()`` once the step count is known (e.g. chunk
    estimate for Load, bin count for Proc).  Resets the done counter.
    Zero or negative → no chunk counter.
    """
    total = max(n, 0)
    _cv_work_total.set(total)
    _cv_work_done.set(0)
    _cv_chunk_done.set(0)
    _cv_chunk_total.set(total)
    _cv_chunk_leaf.set("")
    _publish_stage(_cv_sub.get() or _cv_stage_name.get(), 0, total)
    _publish_overall()


def advance() -> None:
    """Advance one sub-step within the current stage.

    No-op when the work total is 0 or the GUI bridge is unavailable.
    Updates ``progress_overall`` (fractional within the stage's allocation),
    ``progress_stage`` (bottom bar), and ``progress_bank.inner``.

    Formula::

        overall = probe_base + tick_idx × stage_frac + done × stage_frac / work_total
    """
    work_total = _cv_work_total.get()
    if not work_total or not _pb:
        return
    done = _cv_work_done.get() + 1
    _cv_work_done.set(done)
    if done > work_total:
        # Chunk count is an estimate; never let the index outrun the denominator.
        work_total = done
        _cv_work_total.set(work_total)
    _cv_chunk_done.set(done)
    _cv_chunk_total.set(work_total)
    n_active = _cv_n_active.get()
    if not n_active:
        return
    stage_frac = 100 / n_active
    tick_base = _cv_tick_idx.get() * stage_frac
    sub_frac = round(done * stage_frac / work_total)
    base = _cv_probe_base.get()
    total = _cv_probe_total.get()
    if rt := _runtime():
        rt.progress_overall.set(base + tick_base + sub_frac, total, _build_display())
        leaf = _cv_sub.get() or _cv_stage_name.get() or "Loading"
        _cv_chunk_leaf.set(leaf)
        _publish_stage(leaf, done, work_total)
        if cfg_name := _pb.get_cfg():
            rt.progress_bank.inner(cfg_name, done, work_total)


def finalize_work() -> tuple[int, int]:
    """Clamp the work denominator to the completed count and return it.

    Load chunk counts are estimated from a file sample; the actual count can
    be lower (a short file, a skipped source) or higher (``advance`` grows the
    denominator).  Finalising keeps a finished ``Read`` row complete without a
    false "index < denominator" error and always publishes the terminal count
    so a 300 ms poll cannot miss the last chunk.
    """
    done = _cv_work_done.get()
    if not done:
        return 0, 0
    _cv_work_total.set(done)
    _cv_chunk_total.set(done)
    leaf = _cv_chunk_leaf.get() or _cv_sub.get() or _cv_stage_name.get()
    _publish_stage(leaf, done, done)
    return done, done


def set_substep(done: int, total: int) -> None:
    """Publish a numbered substep without advancing overall progress.

    For loops whose parent stage already owns its overall slice (binning,
    persistence passes): the GUI shows ``Chunk done/total`` on the state line
    and the live substage.
    """
    if not total or not _pb:
        return
    _cv_chunk_done.set(done)
    _cv_chunk_total.set(total)
    leaf = _cv_sub.get() or _cv_stage_name.get() or "Loading"
    _cv_chunk_leaf.set(leaf)
    _publish_stage(leaf, done, total)
    _publish_overall()


def tick(stage_name: str = "", chunk: int | None = None, chunk_total: int | None = None) -> None:
    """Advance the tick counter and publish the overall progress fraction.

    *stage_name* may be a logical stage or a persistence pass (``NC``/``TSV``);
    the latter is rendered as ``Write›N. NC/3`` and the sublevel scope is set
    automatically.  *chunk*/*chunk_total* carry the per-bin counter without a
    separate ``set_sublevel`` call.  No log record is emitted — pure state.
    """
    idx = _cv_tick_idx.get() + 1
    _cv_tick_idx.set(idx)
    if stage_name:
        logical = logical_stage(stage_name)
        _cv_stage_num.set(_logical_num(0, logical))
        _cv_stage_name.set(logical)
        _cv_sub.set(stage_name if logical != stage_name else "")
        _cv_sub_idx.set(sub_index(logical, stage_name))
        _cv_sub_total.set(len(sub_plan(logical)))
        _cv_chunk_done.set(chunk or 0)
        _cv_chunk_total.set(chunk_total or 0)
        leaf = _cv_sub.get() or stage_name
        _cv_chunk_leaf.set(leaf)
        _cv_fresh.set(3 if logical != stage_name else 2)
        if _pb:
            _pb.stage_desc(stage_name)
            if _canon_stage is not None:
                cs = _canon_stage(str(stage_name))
                if cs != _cv_canon_last.get():
                    _cv_canon_last.set(cs)
                    _cv_canon_tick.set(0)
        _publish_stage(leaf, chunk or 0, chunk_total or 0)
    if _pb and (n_active := _cv_n_active.get()):
        frac = round(idx * 100 / n_active)
        base = _cv_probe_base.get()
        total = _cv_probe_total.get()
        if rt := _runtime():
            rt.progress_overall.set(base + frac, total, _build_display())
            # Feed intra-canonical-stage fraction to bank so repeated stages
            # (NC+TSV→Save) advance the per-config fill instead of stalling.
            if _canon_stage is not None:
                cs = _cv_canon_last.get()
                if cs and (cs_total := _canon_counts.get(cs, 0)):
                    ct = _cv_canon_tick.get() + 1
                    _cv_canon_tick.set(ct)
                    if cfg_name := _pb.get_cfg():
                        rt.progress_bank.inner(cfg_name, ct, cs_total)
        if idx == n_active:
            _lf.debug(
                "tick 100%%: idx=%d/%d, base=%d, total=%d → overall=%d",
                idx,
                n_active,
                base,
                total,
                base + frac,
            )
    elif stage_name:
        _publish_overall()


def reset_progress() -> None:
    """Reset tick and sub-step counters after an operation retry.

    Keeps probe/stage identity and the stage plan intact; call before
    re-running a stage that already advanced the progress counters.
    """
    _cv_tick_idx.set(0)
    _cv_canon_tick.set(0)
    _cv_canon_last.set("")
    _cv_canon_total.set(0)
    _cv_chunk_done.set(0)
    _cv_chunk_total.set(0)
    _cv_chunk_leaf.set("")
    _cv_work_done.set(0)
    _cv_work_total.set(0)


def clear() -> None:
    """Reset all context vars to defaults (call after processing completes)."""
    for cv, default in _ALL_CVS:
        cv.set(default)
    if rt := _runtime():
        rt.probe_id = ""


def snapshot() -> tuple[str, int, int, int, int, int, str, str]:
    """Current context as a plain tuple (for GUI / external readers)."""
    return (
        _cv_probe_id.get(),
        _cv_probe_idx.get(),
        _cv_cfg_idx.get(),
        _cv_n_probes.get(),
        _cv_n_cfgs.get(),
        _cv_stage_num.get(),
        _cv_stage_name.get(),
        _cv_sub.get(),
    )


# ── Logging filter ──────────────────────────────────────────────────────


def _stage_items(*, indexed: bool = True) -> list[str]:
    """Rendered stage + sublevel items (empty when no stage context).

    ``indexed=False`` is the log form: names only, no predefined numbers or
    totals.  The GUI line opts into ``N/T. Name`` through *indexed*.
    """
    sn, sname = _cv_stage_num.get(), _cv_stage_name.get()
    if indexed:
        parts = [fmt_item(sn, sname, len(_stage_plan)) if sn else display_name(sname)] if sname else []
        if sub := _cv_sub.get():
            si, stotal = _cv_sub_idx.get(), _cv_sub_total.get()
            parts.append(fmt_item(si, sub, stotal) if si else display_name(sub))
        return parts
    parts = [display_name(sname)] if sname else []
    if sub := _cv_sub.get():
        parts.append(display_name(sub))
    return parts


def _build_prefix() -> str:
    """Index-free hierarchy prefix for log records.

    Format: ``Probe {id}›Stage›Sub``; the run terminal is plain ``Done``.
    Logs carry identity only; indexes and totals are exclusive to the GUI
    ``_overall_lbl`` line.
    """
    if _cv_terminal.get():
        return DONE_MARK
    if override := _cv_mark_override.get():
        return override
    pid = _cv_probe_id.get()
    items = [f"Probe {pid}", *_stage_items(indexed=False)] if pid else []
    items += list(_cv_section.get())
    return HIER.join(items) if items else ""


def _build_display() -> str:
    """GUI line: stage hierarchy plus the optional chunk counter.

    The probe identity lives in the search-path caption, so the overall line
    starts at the stage level (run-level combine still renders its stage).
    """
    chunk = _chunk()
    return HIER.join(filter(None, (*_stage_items(), *_cv_section.get(), chunk)))


class StageContextFilter(logging.Filter):
    """Inject record.stage_prefix; consume the armed boundary mark.

    First record after a setter (any level):   [## / ### prefix] msg
    Subsequent WARNING+ within the scope:      [prefix] msg
    INFO/DEBUG within the scope:               untouched

    Record attributes for readers: stage_prefix (always), stage_fresh
    (mark level 0-3), boundary_msg (pristine message of a marked record),
    stage_level (hierarchy depth 1-3, 0 outside any scope), stage_shown
    (whether the prefix was prepended), stage_body (message without the
    prefix), stage_prefix_display (``"[mark prefix] "`` when shown).
    The decision runs once per record: a record passes several handlers,
    the mark must be consumed exactly once.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        # Framework boundary records are emitted by this module; attribute them
        # to the caller's module so the displayed name.funcName pair is
        # consistent. Stage identity stays in stage_prefix.
        if (
            record.name.rsplit(".", 1)[-1] == "stage_ctx"
            and find_caller_frame is not None
            and apply_caller_frame is not None
            and (frame := find_caller_frame(sys._getframe(1))) is not None
            and (module := frame.f_globals.get("__name__"))
        ):
            record.stage_logger_name = record.name  # type: ignore[attr-defined]
            record.name = module
            apply_caller_frame(record, frame)
            record.caller_function = ""  # module.function wins over caller>callee
        prefix = _build_prefix()
        # Capture the pristine message before any prefix prepend so console/GUI
        # formatters can colour the prefix independently of the body.
        try:
            original = record.getMessage()
        except Exception:  # noqa: BLE001 — never crash logging on a bad record
            original = str(record.msg)
        record.stage_prefix = prefix  # type: ignore[attr-defined]
        # Hierarchy depth: 1 = probe/Done, 2 = stage, 3 = sublevel; a section stack adds its depth.
        sec = len(_cv_section.get())
        if _cv_terminal.get():
            stage_level = 1
        elif _cv_sub.get():
            stage_level = max(3, sec)
        elif _cv_stage_name.get():
            stage_level = max(2, sec)
        elif _cv_probe_id.get():
            stage_level = max(1, sec)
        else:
            stage_level = sec
        record.stage_level = stage_level  # type: ignore[attr-defined]
        if getattr(record, "_stage_ctx_done", False):
            # Already processed by another handler — keep attributes consistent.
            record.stage_body = getattr(record, "stage_body", original)  # type: ignore[attr-defined]
            record.stage_shown = getattr(record, "stage_shown", False)  # type: ignore[attr-defined]
            record.stage_prefix_display = getattr(record, "stage_prefix_display", "")  # type: ignore[attr-defined]
            return True
        level = _cv_fresh.get() if prefix else 0
        if level:
            _cv_fresh.set(0)
            record.boundary_msg = record.getMessage()  # type: ignore[attr-defined]
        record.stage_fresh = level  # type: ignore[attr-defined]
        record._stage_ctx_done = True  # type: ignore[attr-defined]
        shown = bool(prefix and (level or record.levelno >= logging.WARNING))
        record.stage_shown = shown  # type: ignore[attr-defined]
        mark = f"{'#' * level} " if level else ""
        if shown:
            record.stage_prefix_display = f"[{mark}{prefix}] "  # type: ignore[attr-defined]
            record.stage_body = original  # type: ignore[attr-defined]
        else:
            record.stage_prefix_display = ""  # type: ignore[attr-defined]
            record.stage_body = original  # type: ignore[attr-defined]
        if not prefix or not (level or record.levelno >= logging.WARNING):
            return True
        text = f"[{mark}{prefix}]"
        # Prepend — create a new Message copy when needed to avoid mutating
        # the shared singleton in LoggingStyleAdapter.
        if _is_message(record.msg):
            record.msg = type(record.msg)(f"{text} {record.msg.fmt}", record.msg.args)
        else:
            record.msg = f"{text} {record.msg}"
        return True


def _is_message(msg: object) -> bool:
    """True if *msg* is a :class:`utils.init.Message` instance."""
    return hasattr(msg, "fmt") and hasattr(msg, "args") and not isinstance(msg, str)


try:  # shared utils may be absent in minimal installs
    import colorlog.escape_codes as _escape_codes
    from utils.logging_config import ColoredSafeFormatter as _ColoredSafeFormatter
except Exception:  # noqa: BLE001
    _escape_codes = None  # type: ignore[assignment]
    _ColoredSafeFormatter = None  # type: ignore[assignment]

_MISSING = object()
_FORMATTER_FIELDS = ("stage_prefix_display", "stage_body", "stage_color", "message_color", "time_color")


if _ColoredSafeFormatter is not None:

    class StageColoredFormatter(_ColoredSafeFormatter):
        """Colorlog formatter: stage starts are bold green; severity wins elsewhere.

        A *stage start* is the first record after a setter (``stage_fresh > 0``)
        below WARNING.  Only that record's message body (prefix + body) may take
        the stage colour; its timestamp always follows the record's log level.
        A WARNING+ message inside a stage keeps the level colour on the whole
        body, including its context prefix.
        """

        def __init__(
            self,
            fmt: str = (
                "%(time_color)s%(asctime)s%(reset)s|%(blue)s%(name)s.%(funcName)s:%(lineno)d%(reset)s|"
                "%(stage_color)s%(stage_prefix_display)s%(reset)s%(message_color)s%(stage_body)s%(reset)s"
            ),
            datefmt: str | None = "%H:%M:%S",
            log_colors: dict | None = None,
            stage_colors: dict | None = None,
            **safe_opts,
        ) -> None:
            super().__init__(fmt, datefmt, log_colors=log_colors, **safe_opts)
            self.stage_colors = stage_colors or {
                1: "green",
                2: "light_green",
                3: "fg_34",
            }

        def format(self, record: logging.LogRecord) -> str:
            assert _escape_codes is not None, "colorlog must be importable here"
            saved = {name: record.__dict__.get(name, _MISSING) for name in _FORMATTER_FIELDS}
            try:
                try:
                    full_msg = record.getMessage()
                except Exception:  # noqa: BLE001
                    full_msg = str(record.msg)
                # Only a genuine stage-start record (boundary mark, below
                # WARNING) receives the stage colour; a WARNING inside a stage
                # keeps severity on the whole body, prefix included.
                stage_start = getattr(record, "stage_fresh", 0) > 0 and record.levelno < logging.WARNING
                if stage_start:
                    prefix_display = getattr(record, "stage_prefix_display", "") or ""
                    body = getattr(record, "stage_body", full_msg)
                    level = getattr(record, "stage_level", 0) or 1
                    stage_name = self.stage_colors.get(level, self.stage_colors.get(1, ""))
                    msg_name = stage_name
                    # Timestamp always follows the record's log level; only the
                    # message body (prefix + body) may take the stage colour.
                    time_name = self.log_colors.get(record.levelname, "")
                else:
                    # Non-stage records keep their current level colours
                    # (DEBUG purple, INFO green, WARNING yellow, …).
                    prefix_display, body = "", full_msg
                    stage_name = ""
                    msg_name = self.log_colors.get(record.levelname, "")
                    time_name = msg_name

                record.stage_prefix_display = prefix_display  # type: ignore[attr-defined]
                record.stage_body = body  # type: ignore[attr-defined]
                if self._colorize():
                    record.stage_color = _escape_codes.parse_colors(stage_name)  # type: ignore[attr-defined]
                    record.message_color = _escape_codes.parse_colors(msg_name)  # type: ignore[attr-defined]
                    record.time_color = _escape_codes.parse_colors(time_name)  # type: ignore[attr-defined]
                else:
                    record.stage_color = record.message_color = record.time_color = ""  # type: ignore[attr-defined]
                return super().format(record)
            finally:
                # Never leak formatter-only fields into other handlers that share
                # the record (console, file, QueueHandler filters).
                for name, value in saved.items():
                    if value is _MISSING:
                        record.__dict__.pop(name, None)
                    else:
                        record.__dict__[name] = value

else:
    StageColoredFormatter = None  # type: ignore[assignment,misc]
