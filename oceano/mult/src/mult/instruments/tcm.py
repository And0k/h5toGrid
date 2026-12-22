"""TCM instrument — the workbench's first entry, wrapping the pipeline's own scan.

Discovery is :func:`mult.shell.scan`, i.e. ``tcm``'s ``CFG_FROM_ARGS`` composition: the
instrument does not learn a second way to find inclinometer files.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from utils import log_init

if TYPE_CHECKING:  # annotations only — importing shell/scan_probe at runtime would pull in tcm
    from mult.scan_probe import ScanList
    from mult.shell import Candidate

lf = log_init.LoggingStyleAdapter(__name__)

NAME = "tcm"


class TcmInstrument:
    """Inclinometer probes: scan through the pipeline, no bespoke file walking.

    ``name`` is a constructor field so the config group can set it (``name: tcm``) without
    Hydra passing an unexpected keyword to a no-argument class.
    """

    def __init__(self, name: str = NAME) -> None:
        self.name = name

    def scan(self, path: Path) -> list[Candidate] | ScanList:
        """Pass :func:`mult.shell.scan` through **unchanged**, rows and picker alike.

        The shell already answers in the shape the app's ``scan_ok`` branch understands:
        :class:`~mult.shell.Candidate` rows, or a :class:`~mult.scan_probe.ScanList` when
        *path* is a parent directory holding ``_raw`` anchors.  Re-wrapping rows as dicts
        breaks every pane (they read ``r.pcid``/``r.get``/``replace(r, …)``), and iterating a
        ``ScanList`` is a ``TypeError`` — both were live bugs here.
        """
        from mult import shell

        return shell.scan(path)

    def load(self, meta: dict) -> Any:
        """Raw window for one candidate — the selector/calibration panes build on this.

        Deferred with the app wiring: the *compute* is already
        :func:`mult.preview.preview`, so this returns what that needs rather than a second
        data path.
        """
        from mult.instruments.registry import NotYetImplemented

        raise NotYetImplemented("tcm: use mult.preview.preview(PreviewRequest) for the windowed dataset")

    def views(self, ds: Any) -> dict[str, Any]:
        """The selector/filter/calibration panes are bound by the app, not the instrument."""
        return {}
