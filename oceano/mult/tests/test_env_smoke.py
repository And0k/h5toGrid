"""Environment smoke — the exact third-party API surface the lab is built on.

Locks the A3 decisions: conda-forge ``panel``/``bokeh``/``marimo`` resolve on
win-64, and the two composition calls the workbench relies on are importable
and callable.  A pin bump that removes one of these fails here first, with the
name of the missing symbol, instead of at run time in a browser session.
"""

from __future__ import annotations

import pytest

# The whole module *is* the Panel/Bokeh API surface: without the UI environment there is
# nothing here to check, and the module-level skip still leaves every other suite collected.
pytest.importorskip("panel", reason="the Panel/Bokeh API surface needs the UI environment")

import panel as pn
from bokeh.models import BoxEditTool, ColumnDataSource
from bokeh.models import VStrip as _VStrip  # noqa: F401  (import-location pin)
from panel.pane import Plotly
from panel.widgets import JSONEditor, Tabulator


def test_bokeh_selector_primitives_present():
    """Multi-channel selector needs VStrip + width-only BoxEditTool + CDS."""
    assert issubclass(BoxEditTool, object)
    assert ColumnDataSource is not None


def test_panel_widgets_present():
    """Config tree (JSONEditor), metadata table (Tabulator) and 3D pane."""
    assert JSONEditor is not None
    assert Tabulator is not None
    assert Plotly is not None


def test_marimo_is_available():
    """The host: marimo runs the notebook, and its Panel formatter carries the panes.

    ``create_asgi_app`` was how ``/explore`` was mounted and is no longer used — the launcher
    spawns ``marimo edit``/``marimo run`` as a subprocess instead. The bridge itself is
    covered where it is actually exercised, in ``test_marimo_host.py``; here we only check
    the host package is importable in this environment.
    """
    pytest.importorskip("marimo", reason="marimo is not in this environment")
    import marimo

    assert callable(marimo.App)


@pytest.mark.parametrize("attr", ["bind", "pane"])
def test_panel_bind_surface(attr):
    """Reactive wiring (C/D/G) is built on ``pn.bind`` and ``pn.pane``."""
    assert hasattr(pn, attr)
