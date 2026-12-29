"""The lab session — the one place the loaded window lives.

Phases B/C/D/E built the four lab *kernels* (``preview``, ``selector``,
``filter_panel``, ``calib_fit``) and tested them headless, but nothing owned the
window they all read.  This module is that owner: a plain dataclass holding the
loaded dataset, the coefficients, the active filter and the per-channel regions,
plus the staleness bookkeeping the off-thread preview needs.

It imports Panel nowhere, so it stays headless-testable — the pane builders bind
to it, it never knows about widgets.

Two rules it exists to enforce:

* **One window, one load.** :func:`request` turns a candidate's resolved config
  into a :class:`~mult.preview.PreviewRequest`; the panes read ``ds_raw`` and never
  re-read the raw file.  That is what keeps the point budget honest over a long
  session.
* **A stale result never paints.**  Compute runs off-thread (I0b), so a slow wide
  window can land after the user has already narrowed it.  Every state change
  bumps :attr:`LabSession.generation`; :meth:`LabSession.adopt` refuses a result
  whose generation is no longer current.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from utils import log_init

from mult.preview import PreviewRequest
from mult.selector import Regions

lf = log_init.LoggingStyleAdapter(__name__)

#: Result tag the worker uses for a preview; the session tick routes it back here.
PREVIEW_TAG = "preview_ok"


def request(
    cand: Any,
    cfg: dict[str, Any],
    window: tuple[str | None, str | None],
) -> PreviewRequest:
    """The candidate's resolved config + a window → a :class:`PreviewRequest`.

    ``cfg`` is the row's composed config (the ``load``/``coefficients``/
    ``processing``/``write`` stages), the same dict Run reads.  Coefficients go
    through :func:`tcm.incl_calc.coefs.get_coefs_from_cfg` on the
    ``coefficients`` section — the lab does not resolve gains a second
    way, so a previewed velocity is the velocity Run computes.

    ``raw.save.raw_db_path`` becomes the request's ``raw_nc``: a probe
    already processed once is served from its own NetCDF, the pipeline's fast
    path.  Absent → ``None``, i.e. read the raw file.
    """
    from tcm.incl_calc.coefs import get_coefs_from_cfg

    prepare = dict(cfg.get("coefficients") or {})
    read = cfg.get("raw") or {}
    path = Path(read.get("path", ""))
    pcid = cand.pcid
    raw_nc = _raw_nc(path, cfg)
    lf.debug("preview request for {} over window, raw_nc={}", pcid, raw_nc)
    return PreviewRequest(
        path=path,
        pcid=pcid,
        cfg_raw=dict(cfg.get("raw") or {}),
        window=window,
        coefs=get_coefs_from_cfg(prepare, pcid),
        cfg_processing=cfg.get("processing") or None,
        corrections=dict(prepare.get("corrections") or {}) or None,
        text_type=read.get("text_type") or "i",
        raw_nc=raw_nc,
    )


def _raw_nc(path: Path, cfg: dict[str, Any]) -> Path | None:
    """The raw NetCDF to serve a *text* source from, else ``None``.

    Mirrors ``tcm.processing``'s own condition for the fast path
    (``src_path.suffix not in _EXT_BINARY and raw.save.raw_db_path``)
    instead of restating it, because the two must not drift: if the lab served a
    window the pipeline would not, the preview would quietly disagree with the Run.

    A **binary** ``raw.path`` is the other half of the answer.  Pointing the
    input at a ``.nc``/``.h5`` says "this file *is* the raw data" —
    :func:`tcm._xr.io.load_raw` dispatches on the extension and opens it — so the
    output-side fast path is skipped and the source is read directly.
    """
    from tcm.processing import _EXT_BINARY

    if path.suffix.lower() in _EXT_BINARY:
        return None
    raw_db = ((cfg.get("raw") or {}).get("save") or {}).get("raw_db_path")
    return Path(raw_db) if raw_db else None


@dataclass
class LabSession:
    """The loaded window and the state the panes share.

    Mutating any field that changes the *data* means calling :meth:`bump` first —
    that is what invalidates an in-flight preview.  :meth:`adopt` is the only
    writer of :attr:`result`, so a late result cannot overwrite a newer one.
    """

    ds_raw: Any = None  # xr.Dataset — the loaded window, None until first load
    coefs: dict[str, Any] = field(default_factory=dict)
    cfg_processing: dict[str, Any] | None = None
    regions: Regions = field(default_factory=Regions)
    result: Any = None  # last adopted PreviewResult
    generation: int = 0
    stem: str = ""  # the probe this window belongs to
    pending: Any = None  # single-slot coalesced request (see :meth:`want`)

    def bump(self) -> int:
        """Invalidate every in-flight preview; returns the new generation."""
        self.generation += 1
        return self.generation

    def is_current(self, gen: int) -> bool:
        """Is *gen* still the newest generation? — the staleness gate."""
        return gen == self.generation

    def adopt(self, gen: int, result: Any) -> bool:
        """Store *result* only if *gen* is current; ``True`` when it was stored.

        A stale result is dropped, not logged-and-kept: the window it describes
        is not the one on screen, so keeping it would let a later pane read data
        the user has already changed.
        """
        if not self.is_current(gen):
            lf.debug("dropping stale preview (gen {} != {})", gen, self.generation)
            return False
        self.result = result
        self.coefs = dict(getattr(result, "coefs", None) or self.coefs)
        return True

    def want(self, req: PreviewRequest) -> None:
        """Remember *req* as the one preview still worth running.

        The worker is single-slot, so a slider drag cannot enqueue.  Preview wants
        the *newest* request, never a backlog: while one runs, each new request
        simply replaces the pending one.
        """
        self.pending = req

    def take(self) -> PreviewRequest | None:
        """Claim the pending request, leaving the slot empty; ``None`` when idle."""
        req, self.pending = self.pending, None
        return req

    def clear(self) -> None:
        """A new probe or scan: drop the window and invalidate anything in flight."""
        self.ds_raw = None
        self.result = None
        self.pending = None
        self.stem = ""
        self.regions = Regions()
        self.bump()


def compute(session: LabSession, req: PreviewRequest) -> tuple[int, Any]:
    """Worker body: run the preview and tag the result with its generation.

    The generation is read **before** the compute, so a state change made while
    this runs leaves the result stale — exactly the race :meth:`LabSession.adopt`
    exists to reject.
    """
    gen = session.generation
    from mult.preview import preview

    return gen, preview(req)


def pump(shell_: Any, session: LabSession) -> bool:
    """Submit the pending preview if the worker is free; ``True`` when one started.

    Called from the session tick, so a request made while the worker was busy is
    picked up the moment it frees, without a second timer.

    A refused submit puts the request **back**.  :meth:`LabSession.take` empties the
    slot, and dropping it here is the silent failure mode: the pane simply stops
    updating and nothing says why.
    """
    req = session.take()
    if req is None:
        return False
    if shell_.submit(compute, session, req, tag=PREVIEW_TAG):
        return True
    session.want(req)
    lf.debug("worker busy — preview request stays pending")
    return False


def want_preview(
    shell_: Any,
    session: LabSession,
    cand: Any,
    cfg: dict[str, Any],
    window: tuple[str | None, str | None],
) -> bool:
    """The edit path: invalidate, build the request, and try to run it now.

    The bump happens **before** the request is queued, so a preview already in
    flight for the old state is stale the moment the user changes something.
    """
    session.bump()
    session.want(request(cand, cfg, window))
    return pump(shell_, session)

