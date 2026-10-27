"""Veusz execution context — the single bridge between Veusz builtins and py code.

Replaces the two half-mechanisms it supersedes (see ``docs/vsz_contract.md``):
- ``exec_module_into_globals()`` for py modules (now: normal imports; exec remains
  only for GUI-saved ``~drawer@*.vsz`` documents);
- runtime attribute injection ``module.AddCustom = AddCustom`` (9 assignments in
  ``vsz_loader``) and bare-global ``# noqa: F821`` calls.

Contract:
- :func:`veusz_bridge` is called ONCE at loader start (``vsz_ctx.veusz_bridge(globals())``)
  BEFORE importing modules that need builtins at import time (drawer module-top rebinding).
- Modules used before the bridge (``vsz_load`` loaders) access builtins lazily as
  ``ctx.SetDataExpression(...)`` — module ``__getattr__`` resolves after the bridge.
- Draw state (``cus``, ``DISPtime``, …) is assigned as plain module attributes by the
  loader; drawers read them from :mod:`vsz_ctx` instead of exec-globals.
"""

import numpy as np

NaT = np.datetime64("NaT", "ns")

#: Veusz builtins that py code calls. Captured from the execution environment globals.
BUILTINS = (
    "AddCustom",
    "ImportFile",
    "ImportFileCSV",
    "ImportFileHDF5",
    "ImportString",
    "ImportString2D",
    "SetData",
    "SetData2DExpression",
    "SetDataExpression",
    "TagDatasets",
)

_B = {}  # captured builtins, keyed by name
_VEUSZ_ENV = {}  # captured Veusz command namespace for normally imported document-layer modules


def veusz_bridge(env: dict, warn_missing=True) -> None:
    """Capture Veusz builtins from the execution environment globals (call once at loader start).

    :param env: globals of the executed .vsz script (Veusz injects the builtins there).
    :param warn_missing: warn (instead of raise) for builtins absent from *env* —
        lets older Veusz versions load as far as they can.
    """
    global _B, _VEUSZ_ENV
    _B = {k: env[k] for k in BUILTINS if k in env}
    # Capture the Veusz command namespace (capitalized callables) so that normally
    # imported document-layer modules can rebind them at module top without exec.
    _VEUSZ_ENV = {k: v for k, v in env.items() if isinstance(k, str) and k[:1].isupper() and callable(v)}
    if (missing := [k for k in BUILTINS if k not in _B]) and warn_missing:
        import logging

        logging.getLogger(__name__).warning(f"Veusz builtins not found (older Veusz?): {missing}")


def __getattr__(name):
    """Lazy passthrough to bridged builtins (``ctx.SetDataExpression``) — resolves after :func:`veusz_bridge`."""
    if name == "VEUSZ_ENV":
        return _VEUSZ_ENV
    try:
        return _B[name]
    except KeyError:
        raise AttributeError(
            f"Veusz builtin {name!r} not bridged yet — call vsz_ctx.veusz_bridge(env) first"
        ) from None


class Custom:
    """Set Veusz ``Custom Definition`` through str representation and assign original value to instance attribute.

    ``add_later(key=value, ...)`` accumulates attributes without adding them to Veusz (available
    through ``postponed``); then use ``add_postponed()`` to add them to Veusz at once.
    (Moved from vsz_loader; uses :func:`veusz_bridge`-captured ``AddCustom``.)
    """

    def __init__(self):
        super().__setattr__("postponed", {})

    def __setattr__(self, key, value, comment=""):
        super().__setattr__(key, value)
        if key != "postponed":
            _B["AddCustom"]("definition", key, str(value) if comment is None else f"{value}  # {comment}")
        else:
            raise NameError("`postponed` used internally, do not edit it directly. Use `add_later()` instead")

    def add(self, comments=None, **kwargs):
        """
        Set Veusz ``Custom Definition`` through ``str(value)`` and assign ``value`` to
        instance attribute for each item of ``kwargs``.
        :param kwargs: {key: value} dict
        """
        n_kwargs = len(kwargs)

        if comments:
            comments = [comments] if isinstance(comments, str) else comments
            n_comments = len(comments) if comments else 0
            if n_kwargs != n_comments:
                raise ValueError(
                    f"Number of comments ({n_comments}) must be equal to number of kwargs ({n_kwargs})"
                )
            for (k, v), comment in zip(kwargs.items(), comments):
                self.__setattr__(k, v, comment)
        else:
            for k, v in kwargs.items():
                setattr(self, k, v)

    def add_later(self, **kwargs):
        """Accumulate kwargs into ``postponed`` without touching Veusz."""
        self.postponed.update(kwargs)

    def add_postponed(self, **kwargs):
        self.add(**self.postponed)
        super().__setattr__("postponed", {})  # clear postponed attribute
