"""Instant-feedback instrument workbench (Panel/Bokeh) over the tcm kernels.

The lab never re-implements processing: every preview value comes from a
``tcm`` kernel called with the arguments Run would use (see
:mod:`mult.preview`).  Modules are layered so each can be tested headless:

* :mod:`mult.preview` — full-resolution window compute (load → recompute).
* :mod:`mult.selector` — multi-channel time-window editor (Panel/Bokeh).
* :mod:`mult.filter_panel` — filter widgets + promote-to-YAML.
* :mod:`mult.calib_state` / :mod:`mult.calib_fit` — instant calibration + ellipsoid fit.
* :mod:`mult.shell` — scan/run/progress orchestration.
* :mod:`mult.config_tree` / :mod:`mult.i18n` — config editing and locale.
* :mod:`mult.instruments` — Hydra-registered ``Instrument`` implementations.
* :mod:`mult.app` — FastAPI root mounting the workbench.

Docs: ``../docs/_index.md`` (per-module pages) and ``../docs/reference/decisions.md``
(the cross-cutting choices).
"""
