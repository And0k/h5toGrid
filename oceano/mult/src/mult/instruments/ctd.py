"""CTD instrument — a gradual integration of the LPO ``ctd2odv`` implementation.

The processing already exists in the sibling LPO project; this wraps it rather than
writing a second CTD path (see the CTD decisions in ``docs/reference/decisions.md``).
The import is **lazy** on purpose: ``ctd2odv`` is not in the ``mult`` environment, and the
TCM lab must stay fully usable without it.  Discovery degrades to a clear, actionable error
rather than an import
traceback.

Integration status — deliberately honest: :meth:`scan` is implemented against the real
``ctd2odv`` API; :meth:`load` and :meth:`views` are not reached yet and say so.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any

from utils import log_init

from mult.instruments.registry import LPO_SRC_ENV, CtdBackendMissing, NotYetImplemented

lf = log_init.LoggingStyleAdapter(__name__)

NAME = "ctd"


def _import(name: str) -> Any:
    """The one import seam — named so tests can substitute it without touching sys.modules."""
    return importlib.import_module(name)


def backend() -> Any:
    """Return ``ctd2odv.utils.file_utils``, optionally from the LPO checkout.

    That module is the *discovery* surface (``files_in_dir``, ``search_meta``); returning
    it keeps one seam for the whole integration.  Resolution order: a normal import first
    (so an installed package wins), then the opt-in source path.  No machine path is
    hardcoded — the user points at their checkout.
    """
    for attempt in (0, 1):
        try:
            return _import("ctd2odv.utils.file_utils")
        except ImportError:
            src = os.environ.get(LPO_SRC_ENV, "") if attempt else ""
            if not (src and (Path(src) / "ctd2odv").is_dir() and src not in sys.path):
                raise CtdBackendMissing(
                    "ctd2odv is not installed, so CTD support is unavailable. "
                    f"Install it (pip install -e C:/Work/Python/AB_SIO_RAS/LPO) or point {LPO_SRC_ENV} "
                    "at the LPO src/ directory. TCM support is unaffected."
                ) from None
            sys.path.insert(0, src)  # opt-in and logged — a silent sys.path edit is a trap
            lf.info("added {} to sys.path from {}", src, LPO_SRC_ENV)
    raise CtdBackendMissing("ctd2odv is not importable")  # unreachable; keeps the type checker honest


class CtdInstrument:
    """CTD casts: discovery through ``ctd2odv.utils.file_utils``.

    ``name`` is a constructor field so the config group can set it (``name: ctd``) without
    Hydra passing an unexpected keyword to a no-argument class.
    """

    def __init__(self, name: str = NAME) -> None:
        self.name = name

    def scan(self, path: Path) -> list[dict]:
        """Candidate casts plus the metadata files found beside them."""
        file_utils = backend()
        files = file_utils.files_in_dir(path)
        meta = file_utils.search_meta(Path(path))
        lf.info("ctd scan: {} file(s) under {}", len(files), path)
        return [
            {
                "stem": Path(f).stem,
                "path": str(f),
                "instrument": self.name,
                "meta": {k: [str(m) for m in v] for k, v in (meta or {}).items()},
            }
            for f in files
        ]

    def load(self, meta: dict) -> Any:
        """Process one cast via ``ctd2odv.ctd_fun.load_and_calc`` — the next integration step.

        The LPO function returns a DataFrame plus metadata, which still needs the
        standard-column mapping (``to_standard_format``) before it can become the
        time-indexed Dataset the shell plots; that is deliberately not guessed here.
        """
        raise NotYetImplemented("ctd: map ctd2odv.ctd_fun.load_and_calc output onto a Dataset")

    def views(self, ds: Any) -> dict[str, Any]:
        """T-S / section panes are an ODV-slice feature, not part of the first CTD tab."""
        return {}
