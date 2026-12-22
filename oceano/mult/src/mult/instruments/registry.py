"""The instrument extension point — Hydra's own mechanism, not a second plugin system.

An instrument is **one YAML** in ``mult/conf/instrument/`` (a Hydra ``_target_`` entry)
plus **one class**. The shell never learns its name: it asks :func:`available` and loads
by key. Adding ADCP support later means adding two files and editing nothing here.

The Protocol mirrors the composer's needs — scan for discovery, load for one dataset,
views for the tab bar — and is structural: nothing calls ``isinstance`` against it, so a
plugin need not import this module.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from hydra.utils import instantiate as _hydra_instantiate
from omegaconf import DictConfig, OmegaConf
from utils import log_init

if TYPE_CHECKING:  # annotation only — importing scan_probe at runtime would pull in tcm
    from mult.scan_probe import ScanList

from mult.errors import ExpectedUnavailable

lf = log_init.LoggingStyleAdapter(__name__)

#: Instrument config group, shipped with the package: oceano/mult/conf/instrument/.
# This file is …/mult/src/mult/instruments/registry.py, so the project root is parents[3].
CONF_DIR = Path(__file__).resolve().parents[3] / "conf" / "instrument"
#: Opt-in path to the LPO checkout holding ``ctd2odv`` (see the CTD decision in docs/reference/decisions.md).
LPO_SRC_ENV = "MULT_LPO_SRC"


class CtdBackendMissing(ExpectedUnavailable, ImportError):
    """``ctd2odv`` is not importable — the TCM lab stays usable without it."""


class NotYetImplemented(ExpectedUnavailable, NotImplementedError):
    """A declared capability the gradual integration has not reached yet."""


#: The instrument the workbench starts on: the one whose own kernel is in this repo, so a
#: fresh session opens on something that works.  ``available()`` is sorted, which put
#: ``ctd`` first — an instrument whose optional backend may not be installed at all, so
#: every clean start began by erroring before the user had done anything.
PREFERRED = "tcm"


@runtime_checkable
class Instrument(Protocol):
    """What the shell needs from an instrument.

    :attr:`name` must equal the config-group filename (``tcm``, ``ctd``, ``adcp``), so a
    selected row and its instrument agree without a second lookup table.
    """

    name: str

    def scan(self, path: Path) -> list[Any] | ScanList:
        """Discovery: *path* -> candidate rows, or a :class:`~mult.scan_probe.ScanList`.

        Two return shapes, both of which the app's ``scan_ok`` branch already handles:

        - **rows** — candidates the shell can render and edit.  For TCM these are
          :class:`mult.shell.Candidate` objects; the panes read ``r.pcid`` / ``r.get(...)`` /
          ``replace(r, …)``, so an instrument must return its own row type unchanged rather
          than re-wrapping it as dicts.
        - :class:`~mult.scan_probe.ScanList` — *path* is a **parent** directory holding
          ``_raw`` anchors, so there is nothing to compose yet and the user must choose a
          probe.  The instrument must pass it through; iterating it raises ``TypeError``.

        A CRUISE DIRECTORY IS A PARENT EVEN WITH ONE ANCHOR — a cruise folder holds ``_raw``
        and no probes of its own, so composing against it finds nothing.  Only the anchor is
        a readable input.  A **file** is never a parent.
        """
        ...

    def load(self, meta: dict) -> Any:
        """One metadata row -> a dataset the shell can plot generically."""
        ...

    def views(self, ds: Any) -> dict[str, Any]:
        """Named panes -> tab-bar entries; an empty dict means "no specialized views"."""
        ...


def available() -> list[str]:
    """Instrument names present in the config group, sorted."""
    return sorted(p.stem for p in CONF_DIR.glob("*.yaml"))


def default_name() -> str:
    """The instrument a fresh session opens on: :data:`PREFERRED` when it is registered.

    Sorting ``available()`` put ``ctd`` first, so a clean start scanned with the one
    instrument whose optional backend may not be installed.  Every other instrument
    stays one click away in the picker.
    """
    names = available()
    if PREFERRED in names:
        return PREFERRED
    if not names:
        raise FileNotFoundError(f"no instrument configs in {CONF_DIR}")
    return names[0]


def config(name: str) -> DictConfig:
    """The raw config for *name* — the thing a maintainer edits to add an instrument."""
    if (path := CONF_DIR / f"{name}.yaml").is_file():
        return OmegaConf.load(path)
    raise KeyError(f"No instrument {name!r}; available: {', '.join(available()) or 'none'}")


def instantiate(cfg: DictConfig) -> Any:
    """Hydra round-trip: a ``_target_`` config to a real object, overrides preserved.

    Imported as ``_hydra_instantiate``: a same-name wrapper would call itself.
    """
    return _hydra_instantiate(cfg)


def load(name: str) -> Any:
    """Build the instrument registered as *name*."""
    lf.debug("loading instrument {}", name)
    return instantiate(config(name))
