"""The workbench notebook — the host every pane is served from.

marimo is the host: it owns the page, the Python session, and both modes the
workbench is used in (``marimo edit`` for development, ``marimo run`` for the
read-only app view).  The panes are ordinary Panel objects returned from cells,
carried by marimo's two-way Panel bridge.

**One pane per cell, and the graph says which configuration it belongs to.**
Cell 2 is the workbench itself — the window's chrome and the configuration rail.
Every pane after it is its own cell, so marimo draws an edge from the selected
configuration to each pane and re-runs them when the selection moves; there is no
``pn.Tabs`` composing them any more (``mult/tab_bar.py`` and its
``TAB_FONT_PX``/``TAB_HEIGHT_PX`` pair are gone with it).  Each pane cell takes
``config`` as an argument and calls :func:`mult.app.pane`, which returns the
**live** object the workbench mutates — so a re-run re-renders that pane rather
than rebuilding it.

**Contracted by default.** Only cell 2 is open; every pane cell is an
``mo.accordion`` in its collapsed state, so the app view is a list of section
headers over the window rather than seven panes one after another — which is what
"the configurations appear one under another and are very long" was about.

**``width="full"``**, because the workbench *is* the page: under marimo's default
``compact`` the cell output is capped at ~711 px and centred, so a 1500 px viewport
spent its first 396 px on margin — measured, and it is where the rail's ``x=396``
in the layout notes came from. One config field, no CSS: marimo swaps one tailwind
class on the cell-output wrapper (``marimo/_ast/app_config.py``: ``WidthType``).

Two rules the notebook obeys, both measured rather than assumed (see
``docs/project_developer_guide/marimo_host.md``):

**No cell may block.** The session tick is a ``PeriodicCallback``; marimo's
kernel runs it on its asyncio loop, so a cell holding the thread starves it.
Everything slow goes to the worker thread ``Shell.submit`` already owns.

**Build once, mutate forever.** A cell output is rendered into a fresh Bokeh
document and keeps one comm. Rebuilding the object on a re-run throws that away
and the element re-mounts, so panes are constructed once (see
``mult.app.workbench()``) and afterwards only mutated.
"""

import marimo

__generated_with = "0.25.1"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def load_panel_extension():
    # Panel must be loaded before any object is rendered; the extension carries the BokehJS
    # bundle the <marimo-panel> element mounts against.
    #
    # The log is detached from the cell stream *here*, first, because every later cell
    # would otherwise log into a stream bound to whichever cell happened to be running.
    #
    # `mo` is returned from here so the pane cells can build their accordions without each of
    # them importing marimo — one import, and the notebook's own namespace in one place.
    import marimo as mo
    import panel as pn

    from mult.log_stream import detach

    detach()
    # Local resources, not CDN. marimo reads `panel.config.config.inline`
    # (from_panel.py:134) and defaults it to False, which emits
    # <script src="https://cdn.holoviz.org/…"> plus the theme CSS from the same
    # host. The browser test `test_browser_ui.py` fails on any off-origin fetch, so
    # local is the tested default; a missing local package is a *build* problem and is
    # reported through `mult.resources.require_local`, never silently traded for the
    # public CDN.
    from mult.resources import require_local

    # The widgets the workbench is made of — without these, their JS/CSS never enter the
    # inlined bundle and the page fetches them from the CDN. ("spectral" loads nothing and
    # warns; it used to sit here and cost the whole CSS guarantee.)
    require_local(pn, "tabulator", "jsoneditor")
    pn.extension(sizing_mode="stretch_width")

    # HoloViews' **Bokeh** backend, for one reason: the preview plot's raster is a DynamicMap,
    # and a DynamicMap only re-aggregates on pan/zoom under the bokeh backend (HoloViews'
    # Large Data guide, "Restore Bokeh Backend"). Datashader then aggregates the whole selected
    # window to the pixels the canvas has, so nothing decides a point count on the Python side.
    # Idempotent, and it carries no JS of its own — the bundle is Panel's.
    import holoviews as hv

    hv.extension("bokeh")
    return (mo,)


@app.cell(hide_code=True, expand_output=True)
def show_workbench():
    # The workbench itself: path bar, the configuration rail, progress, log and the
    # status line.  Cached process-wide, so re-running this cell returns the same live
    # object and its comm rather than rebuilding it.
    #
    # The cell's output is its last *expression*, not its return value: `return workbench()`
    # hands the pane to other cells and renders nothing.
    from mult.app import workbench

    workbench()
    return


@app.cell(hide_code=True)
def selected_configuration():
    # **The dependency every pane hangs off.** It returns the selected configuration's stem,
    # which is what the rail's click mutates — so marimo's graph draws an edge from here to
    # each pane below and re-runs them when the selection moves. It reads the module
    # *after* the mutation, so a re-run sees the new configuration's state.
    #
    # A separate cell rather than a value off cell 2 because cell 2's output is the workbench
    # object, which does not change when the selection does: an edge from it would be drawn
    # once and never fire.
    from mult.app import pane, selected_stem

    config = selected_stem()
    return (pane,)


@app.cell(hide_code=True)
def preview_pane(caption, mo, pane):
    # `config` is an argument and nothing more: it is the graph edge, not a value this pane
    # reads. The pane itself is the live object `mult.app.pane` hands back — one cell owns that
    # import, because marimo forbids a name defined in two cells.
    mo.accordion({caption("workbench.preview"): pane("preview")}, expanded=False)
    return


@app.cell(hide_code=True)
def regions_pane(caption, mo, pane):
    mo.accordion({caption("workbench.regions"): pane("regions")}, expanded=False)
    return


@app.cell(hide_code=True)
def filters_pane(caption, mo, pane):
    mo.accordion({caption("workbench.filters"): pane("filters")}, expanded=False)
    return


@app.cell(hide_code=True)
def calibration_pane(caption, mo, pane):
    mo.accordion({caption("workbench.calibration"): pane("calibration")}, expanded=False)
    return


@app.cell(hide_code=True)
def config_pane(caption, mo, pane):
    mo.accordion({caption("workbench.config"): pane("config")}, expanded=False)
    return


@app.cell(hide_code=True)
def metadata_pane(caption, mo, pane):
    mo.accordion({caption("workbench.metadata"): pane("metadata")}, expanded=False)
    return


@app.cell(hide_code=True)
def stages_pane(caption, mo, pane):
    mo.accordion({caption("workbench.stages"): pane("stages")}, expanded=False)
    return


@app.cell(hide_code=True)
def pane_captions():
    # The pane headings, resolved once and shared by the pane cells: each caption is a
    # `workbench.<name>` key, so the accordion titles localise with the rest of the chrome and
    # no pane cell spells one out.
    #
    # **No leading underscore.** marimo reads `_name` as *cell-local* and refuses to pass it on
    # (measured: "Names prefixed with an underscore are local to the cell that defines them"), so
    # the underscore this helper's style would want costs it every pane cell.
    from mult import i18n

    def caption(key: str) -> str:
        """A pane's heading in the detected language — one lookup, no second spelling."""
        return i18n.label(i18n.detect(), key)

    return (caption,)


if __name__ == "__main__":
    app.run()
