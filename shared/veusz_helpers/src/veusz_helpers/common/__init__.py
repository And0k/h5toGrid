"""Veusz helpers common modules — flat-name aliasing (single module instance per name).

Veusz loads these modules *flat* (stub ``.vsz`` puts the data dir + this dir on ``sys.path``; see
``docs/vsz_contract.md``), while tests and frozen ``tcm`` builds import them as
``veusz_helpers.common.<name>``.  Without aliasing, both import styles create **two** module
objects — duplicated ``vsz_ctx`` bridge state and distinct ``NaT`` objects (breaking
``time_range[-1] is not NaT`` checks).

Split by dependency weight (the tcm noh5 chain is ``common.metadata`` → nothing heavier):
- :data:`LIGHT_MODULES` — no optional heavy deps (no h5py): imported + aliased eagerly,
  also pre-registering what submodules flat-import (``metadata`` → ``vsz_func``).
- :data:`HEAVY_MODULES` — pull ``h5py`` (``vsz_load`` → loaders): aliased **on first access**
  via :func:`__getattr__` only, so ``from veusz_helpers.common.metadata import …`` never
  forces h5py in noh5 environments.

Veusz-document modules (``vsz_drawer*``) stay excluded entirely: their bodies execute
Veusz commands and must only run when exec'd into the document globals.
"""

import importlib
import sys

#: No optional heavy deps — import + flat-alias eagerly. Order = dependency order.
LIGHT_MODULES = (
    "vsz_ctx",
    "layout_env",  # shared/data_layout access before name/metadata consumers
    "vsz_names",
    "vsz_func",  # before metadata: metadata flat-imports `vsz_func as vf`
    "metadata",
)
#: Pull h5py via ``vsz_load`` — flat-alias only when actually requested (Veusz/tests), not for tcm.
HEAVY_MODULES = (
    "vsz_load",
    "vsz_loader",  # flat-imports vsz_load
    "vsz_draw_init_tcm",  # ditto
)


def _alias_heavy(name: str):
    """Import requested heavy module (and the heavy deps it flat-imports), registering flat names."""
    for dep in HEAVY_MODULES[: HEAVY_MODULES.index(name) + 1]:
        sys.modules.setdefault(dep, importlib.import_module(f".{dep}", __name__))
    return sys.modules[name]


for _name in LIGHT_MODULES:
    sys.modules.setdefault(_name, importlib.import_module(f".{_name}", __name__))

del _name


def __getattr__(name):
    if name in HEAVY_MODULES:
        return _alias_heavy(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
