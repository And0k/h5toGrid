"""Keep the log off marimo's cell stream.

marimo replaces ``sys.stderr`` with a stream that is *bound to the cell that is running*
(``marimo/_messaging/types.py`` — ``assert self._stream.cell_id is not None``).  A
``logging.StreamHandler`` captures its stream **at construction**, so every log record the
pipeline emits — from a worker thread, from a Bokeh comm callback, from a periodic tick —
is written to a stream that has no cell, raises ``AssertionError``, and is lost.  Worse,
``Handler.handleError`` then prints a stack trace *to the same broken stream*, so the console
fills with a two-stage traceback that looks like a crash in our code and is not one.

Re-pointing the handlers at the interpreter's own streams is half the fix.  The other half is
``logging.raiseExceptions = False``: when a write *does* fail, ``Handler.handleError`` prints the
traceback to the same broken stream, and that second failure is what escapes ``emit`` — and with it
the Panel callback that logged.  With ``raiseExceptions`` off the record is simply dropped: a lost
log line is a far better outcome than a dead Run button.

Two streams, not one.  marimo swaps ``sys.stdout`` *as well as* ``sys.stderr``, and a pipeline call
applies hydra's ``job_logging/colorlog.yaml``, which binds ``stream: ext://sys.stdout`` — resolved by
``dictConfig`` to the *live* attribute, i.e. marimo's ``ThreadSafeStdout``.  That handler does not
exist when this module is imported (hydra creates it on the first ``cli.call_in_raw_dir``), which is
why a fix performed once at import time is not enough: the swap is undone permissively, and the host
re-asserts it on its tick.

The workbench's in-page log tail is unaffected either way: it reads ``Shell.log_queue``.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

from utils import log_init

lf = log_init.LoggingStyleAdapter(__name__)


def detach(stderr: Any = None) -> int:
    """Restore the interpreter's own streams and re-point the handlers that already exist.

    Three parts, and each covers a failure the others do not:

    * ``logging.raiseExceptions = False`` — the invariant that makes a *lost* log line possible
      instead of a raised one.  With it on, ``Handler.handleError`` re-enters the broken stream
      from its own error path, and *that* exception is what escapes into a Panel callback.
    * ``sys.stderr`` is *replaced*, so every ``logging.StreamHandler`` constructed **later** — and
      ``log_init`` builds them lazily, on the first record — cannot capture the cell stream again.
      ``sys.stdout`` is deliberately **not** replaced: marimo needs it for cell output, so handlers
      bound to it are re-pointed instead (below).
    * every handler whose stream *is* a swapped ``sys.stdout``/``sys.stderr`` is re-pointed.  That
      includes hydra's console handler, which the first pipeline call creates *after* this ran.

    Returns how many handlers moved, so the notebook can say so once instead of leaving the
    user to infer it from a silent console.
    """
    logging.raiseExceptions = False  # one failing write must not become a dead UI callback
    target = sys.__stderr__ if stderr is None else stderr
    bad = sys.stderr  # the stream that is being replaced — the only one we may undo
    if bad is not target:
        sys.stderr = target  # a module attribute, not a closure: new handlers read it
    # (swapped attribute, the interpreter's own counterpart). `sys.__stdout__` is `None` under a
    # windowed runtime, and swapping *to* `None` is worse than the cell stream: such pairs are skipped.
    swaps = [(sys.stdout, sys.__stdout__), (sys.stderr, target)]
    moved = 0
    for handler in [
        h
        for logger in [logging.getLogger(), *logging.Logger.manager.loggerDict.values()]
        if isinstance(logger, logging.Logger)
        for h in logger.handlers
    ]:
        # Only what is *attached to a swapped stream*: a host's own capture handlers
        # (pytest's, marimo's) point elsewhere and re-pointing them would break the harness.
        # FileHandler is a StreamHandler subclass and a deliberate destination: keep it.
        if not isinstance(handler, logging.StreamHandler) or isinstance(handler, logging.FileHandler):
            continue
        stream = getattr(handler, "stream", None)
        good = next((g for s, g in swaps if stream is s and g is not None and s is not g), None)
        if good is not None:
            handler.setStream(good)
            moved += 1
    if moved:
        lf.info("log handlers detached from the cell stream: {}", moved)
    return moved
