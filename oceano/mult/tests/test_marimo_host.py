"""The marimo host: a cell's Panel output must reach the browser, and the tick must run.

Everything here is about the *host*, not the panes.  The panes already return
``panel.viewable.Viewable``; what has to be proven is that marimo can carry such an
object as a cell output, and that Panel's periodic callback — the workbench's
300 ms session tick — survives inside a marimo kernel.

The drag test drives the exact inbound path marimo uses: a Bokeh ``PATCH-DOC``
payload, the bytes the browser sends for a ``BoxEditTool`` release, handed to
``from_panel._handle_msg``.  No browser is involved, and none is needed: the
handler is the whole browser-to-server hop.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "workbench.py"

#: Where ``mult`` is launched from, so marimo anchors its config lookup on the same
#: pyproject.toml in the test as in the real server.
REPO = Path(__file__).resolve().parents[3]


def _walk(pane: Any) -> list[Any]:
    """Every viewable in a layout tree — the panes live in holders, so peeking is not enough.

    Panel is imported here, not at module level: the headless env has no ``panel``, and a
    module-level import would error the whole file instead of skipping these tests.
    """
    import panel as pn

    found, stack = [], [pane]
    while stack:
        obj = stack.pop()
        if isinstance(obj, pn.viewable.Viewable):
            found.append(obj)
        stack.extend(getattr(obj, "objects", []) or [])
        for attr in ("object", "root"):
            if (child := getattr(obj, attr, None)) is not None and not isinstance(child, str):
                stack.append(child)
    return found


#: The headless env has no panel and no marimo, so this whole module is about the UI
#: environment. Skipping here rather than per test keeps the module collectable, so the
#: headless run still reports the rest of the suite instead of erroring on import.
needs_ui = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("panel", "marimo")),
    reason="the marimo host needs both panel and marimo",
)


def _panel_bridge() -> Any:
    """``from_panel``, with marimo's Panel formatter registered.

    Registration is marimo's job at runtime (it fires when ``panel`` is
    imported); the test has to do it explicitly, exactly as the import hook does.
    """
    from marimo._output.formatters.panel_formatters import PanelFormatter

    PanelFormatter().register()
    from marimo._plugins.ui._impl.from_panel import panel as from_panel

    return from_panel


@needs_ui
class TestCellOutputIsCarried:
    """A cell returning a Panel object must render through marimo's bridge."""

    def test_a_panel_widget_gets_the_panel_formatter(self) -> None:
        import panel as pn
        from marimo._output import formatting

        _panel_bridge()
        assert formatting.get_formatter(pn.widgets.IntInput(value=1)) is not None


def test_the_workbench_notebook_exists() -> None:
    assert NOTEBOOK.is_file(), f"{NOTEBOOK} is the host the panes are served from"


@needs_ui
def test_every_pane_has_its_own_cell_and_depends_on_the_configuration() -> None:
    """One cell per pane, each hanging off the selected configuration, each contracted.

    Three things the split could lose, all invisible until the page is looked at:

    - **a cell per pane**, so marimo's graph shows them as separate nodes rather than one
      ``pn.Tabs`` the graph cannot see into;
    - **the edge to the configuration** — a pane cell that does not take ``config`` renders once
      and never re-runs when the rail moves, which is the whole point of the split;
    - **collapsed by default**, because seven panes one under another is the report this replaced.

    Asserted on the notebook's parsed AST rather than by importing it: the cells never run here,
    and an ``import marimo as mo`` inside a cell body is not what is being checked.
    """
    import ast
    import re

    text = NOTEBOOK.read_text(encoding="utf-8")
    tree = ast.parse(text)
    cells = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    by_name = {n.name: n for n in cells}
    panes = {n.name: n for n in cells if n.name.endswith("_pane")}
    assert len(panes) >= 7, f"one cell per pane, got {sorted(panes)}"
    assert "selected_configuration" in by_name, "the configuration every pane depends on"

    asked: set[str] = set()
    for name, node in panes.items():
        args = {a.arg for a in node.args.args}
        assert "config" in args, f"{name} does not depend on the selected configuration"
        assert "mo" in args, f"{name} builds no accordion"
        source = ast.get_source_segment(text, node) or ""
        assert "expanded=False" in source, f"{name} is not contracted by default"
        found = re.findall(r'pane\("([^"]+)"\)', source)
        assert len(found) == 1, f"{name} asks for {found}, not exactly one pane"
        asked.update(found)

    from mult import app as app_mod

    published = set(app_mod.panes())
    assert asked <= published, f"a pane cell asks for {sorted(asked - published)}, unpublished"


@needs_ui  # the notebook imports marimo at module level, so the headless env must skip, not error
def test_the_notebook_asks_for_the_full_page_width() -> None:
    """The workbench *is* the page, so marimo's ``compact`` default is the wrong box for it.

    Measured on a 1500 px viewport: ``compact`` caps the cell-output wrapper at ~711 px and
    centres it, so the workbench started at ``x=396`` and 396 px of margin sat on the right —
    which is exactly where the ``rail x=396`` in the layout notes came from, and why the page
    felt cramped. ``full`` is one field, not CSS: marimo swaps a single tailwind class on the
    wrapper (``_ast/app_config.py``: ``WidthType``).

    Read from the notebook module rather than asserted in prose, so a dropped ``width`` fails
    here instead of being rediscovered by looking at the screen.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location("mult_workbench_nb", NOTEBOOK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # cells are registered, never run
    # `_config` and not `app.config`: the public property belongs to `AppFile`, and a notebook's
    # `app = marimo.App(...)` is the inner `App` — the same pair the launcher already reads for
    # its mode handshake, so a private attribute is not a new dependency here.
    assert module.app._config.width == "full", (
        f"the cell output is {module.app._config.width!r} wide — the workbench needs the whole viewport"
    )


def test_the_notebook_autoruns_on_startup() -> None:
    """The notebook must draw itself when the page opens — and the page must not die.

    marimo's own docstring for ``auto_instantiate`` says the default is True; the code
    says False (``DEFAULT_CONFIG["runtime"]`` in ``marimo/_config/config.py``). Left to
    the default, the first thing a user sees is a notebook of unrun cells — the
    "Autorun on startup" toggle in Settings is per-profile session state, not committed
    anywhere, so a fresh profile and ``marimo run`` both start blank.

    The override has to be a *typed* value. An earlier ``"1"`` put the string ``"1"``
    into the config; the editor echoed it back as ``autoRun``, and the server rejected
    every instantiate with ``msgspec.ValidationError: Expected bool, got str`` — the
    "Something went wrong / Failed to instantiate" page. ``env_to_value`` types a value
    as bool only when it lowercases to ``"true"``/``"false"``, so this walks marimo's own
    parser, its own config manager and its own request type: the exact chain that broke.
    """
    import msgspec
    from marimo._config.manager import get_default_config_manager
    from marimo._session.requests import InstantiateNotebookRequest
    from marimo._utils.env import env_to_value
    from marimo._utils.parse_dataclass import parse_raw

    from mult.__main__ import _AUTO_INSTANTIATE_ENV, set_autorun_env

    set_autorun_env()
    value = env_to_value(_AUTO_INSTANTIATE_ENV)
    assert value is not None, f"{_AUTO_INSTANTIATE_ENV} must be set by serve_marimo"
    assert isinstance(value[0], bool), f"{value[0]!r} is a {type(value[0]).__name__}, not a bool"

    # Anchored on the root pyproject.toml (where `mult` is launched from), not this
    # package's — so the override has to be the env var, which is where the test reads it.
    auto_run = get_default_config_manager(current_path=str(REPO)).get_config()["runtime"]["auto_instantiate"]
    assert auto_run is True

    # What the editor then sends on instantiate, and what the server validates against
    # (`marimo/_server/api/utils.py::parse_request`). Only the required keys are needed —
    # the point is the *type* of `autoRun`, which is what msgspec rejected.
    body = {"objectIds": [], "values": [], "autoRun": auto_run}
    request = parse_raw(msgspec.json.encode(body), cls=InstantiateNotebookRequest)
    assert request.auto_run is True

    # The regression, asserted in the direction it actually bit: the same body with a
    # *string* is the exact ValidationError from the "Failed to instantiate" page.
    with pytest.raises(msgspec.ValidationError, match="autoRun"):
        parse_raw(
            msgspec.json.encode({**body, "autoRun": value[0] if isinstance(value[0], str) else "1"}),
            cls=InstantiateNotebookRequest,
        )


def test_the_hydra_console_handler_binds_the_interpreters_own_stdout() -> None:
    """``ext://sys.stdout`` resolves to the *live* attribute — the trap that killed Run.

    A pipeline call applies ``hydra.job_logging`` through ``dictConfig``, which binds that handler to
    whatever ``sys.stdout`` *is* at that moment.  On a marimo host that is a cell-bound stream whose
    first write asserts ``cell_id is not None``, so the write fails — and ``Handler.handleError``
    then prints into the same broken stderr, and *that* exception escapes into the Panel callback
    that logged.  The config must name the interpreter's own stdout, which no host can swap.
    """
    import tcm
    import yaml

    cfg = Path(tcm.__file__).parent / "cfg" / "cfg_proc" / "hydra"
    for group in ("job_logging", "hydra_logging"):
        handlers = yaml.safe_load((cfg / group / "colorlog.yaml").read_text(encoding="utf-8"))["handlers"]
        assert handlers["console"]["stream"] == "ext://sys.__stdout__", (
            f"{group}: 'ext://sys.stdout' is the live attribute, and a host swaps it out from under us"
        )


def test_cells_are_named() -> None:
    """A collapsed cell is labelled by its *name*; a leading comment is one dim line.

    So the cell function names carry the intent, and the notebook must not fall back
    to marimo's anonymous ``def _()``.
    """
    import ast

    tree = ast.parse(NOTEBOOK.read_text(encoding="utf-8"))
    names = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    assert names, "the notebook has no cells"
    assert all(n != "_" for n in names), f"anonymous cell(s) left: {names}"


@pytest.mark.skipif(importlib.util.find_spec("panel") is None, reason="the rail is a Panel widget")
class TestRailModel:
    """One entry per scanned config, in scan order — a tab, not a table column.

    Tk source: ``tcm_gui/_tab_rail.py`` (a cell per tab, left rail) and
    ``tcm_gui/app/pages.py`` (one page per tab, the tree follows the selection).
    """

    def test_entries_follow_scan_order(self) -> None:
        from mult.rail import rail_model
        from mult.shell import Candidate

        rows = [Candidate(stem="b", yaml_path="", cfg={}), Candidate(stem="a", yaml_path="", cfg={})]
        assert [e.stem for e in rail_model(rows, [], None)] == ["b", "a"]

    def test_the_label_is_the_rail_cell(self) -> None:
        """One source of truth for the cell text: ``TabState.label``, not a second spelling."""
        from mult.rail import rail_model
        from mult.shell import Candidate
        from mult.tabs import TabState

        state = TabState(stem="i_p01", selected=True, dirty_cfg=True, state="running", frac=0.5)
        entry = rail_model([Candidate(stem="i_p01", yaml_path="", cfg={})], [state], "i_p01")[0]
        assert entry.label == state.label
        assert "●" in entry.label, "the dirty dot is part of the cell"

    def test_a_row_without_state_still_renders(self) -> None:
        """A freshly scanned probe has no TabState yet; the entry must not vanish."""
        from mult.rail import rail_model
        from mult.shell import Candidate

        entry = rail_model([Candidate(stem="x", yaml_path="", cfg={})], [], None)[0]
        assert entry.stem == "x" and entry.label == "x"
        assert entry.fill is None, "no bank run means no bar, not a 0 % bar"

    def test_fill_comes_from_the_same_frac_as_the_label(self) -> None:
        from mult.rail import rail_model
        from mult.shell import Candidate
        from mult.tabs import FILL_CELLS, TabState

        state = TabState(stem="x", state="running", frac=0.5)
        entry = rail_model([Candidate(stem="x", yaml_path="", cfg={})], [state], "x")[0]
        assert entry.fill == round(state.frac * 100)
        assert "▰" * round(state.frac * FILL_CELLS) in entry.label

    def test_muted_entries_are_kept_and_marked(self) -> None:
        """Mute keeps the tab visible — the Tk dimmed-✕ rail cell, not a removed row."""
        from mult.rail import rail_model
        from mult.shell import Candidate
        from mult.tabs import TabState

        rows = [Candidate(stem="a", yaml_path="", cfg={}), Candidate(stem="b", yaml_path="", cfg={})]
        states = [TabState(stem="a", muted=True), TabState(stem="b")]
        entries = rail_model(rows, states, None)
        assert [e.stem for e in entries] == ["a", "b"]
        assert entries[0].muted and "⏸" in entries[0].label

    def test_the_selection_is_carried_per_entry(self) -> None:
        from mult.rail import rail_model
        from mult.shell import Candidate

        rows = [Candidate(stem="a", yaml_path="", cfg={}), Candidate(stem="b", yaml_path="", cfg={})]
        assert [e.selected for e in rail_model(rows, [], "b")] == [False, True]

    def test_progress_is_never_drawn_while_pending(self) -> None:
        """A 0 % bar on every freshly scanned probe is noise, not information."""
        from mult.rail import rail_model
        from mult.shell import Candidate
        from mult.tabs import TabState

        state = TabState(stem="a", state="pending", frac=0.0)
        assert rail_model([Candidate(stem="a", yaml_path="", cfg={})], [state], None)[0].fill is None


@needs_ui
class TestRailWidget:
    """Construction, the native affordances, and the in-place relabel the 3 Hz tick needs."""

    def test_builds_one_tab_per_configuration(self) -> None:
        import panel as pn

        from mult.rail import build_rail

        tabs, bodies = build_rail(rail_entries())
        assert isinstance(tabs, pn.Tabs), "the rail is a real Tabs, not a column of rows"
        assert len(tabs) == 2
        assert sorted(bodies) == ["a", "b"], "one body per configuration, keyed by stem"
        assert all(isinstance(o, pn.viewable.Viewable) for o in tabs)

    def test_the_captions_are_the_vertical_ones(self) -> None:
        """Bottom→up needs *both* halves; either alone renders happily and reads wrong."""
        from mult.rail import build_rail

        tabs, _bodies = build_rail(rail_entries())
        css = "\n".join(s.data if hasattr(s, "data") else str(s) for s in tabs.stylesheets)
        assert "writing-mode: vertical-rl" in css
        assert "transform: rotate(180deg)" in css

    def test_the_tab_bar_is_vertical_and_bounded(self) -> None:
        """Left, and given a height — the strip follows the cell, not the labels.

        Bokeh's left header is a column flexbox with `overflow: hidden`, so bounding the
        widget bounds the rail; without a height the captions decide how tall the window is.
        """
        from mult.rail import RAIL_HEIGHT, build_rail

        tabs, _bodies = build_rail(rail_entries())
        assert tabs.tabs_location == "left"
        assert tabs.height == RAIL_HEIGHT

    def test_close_and_dynamic_are_left_to_the_widget(self) -> None:
        """The **✕** is native, and only the selected configuration is rendered.

        Both were hand-built before. `dynamic` is what makes "click a stem, see only that
        configuration" the widget's own behaviour instead of a rule re-implemented here.
        """
        from mult.rail import build_rail

        tabs, _bodies = build_rail(rail_entries())
        assert tabs.closable and tabs.dynamic

    def test_the_selection_callback_carries_the_stem(self) -> None:
        from mult.rail import build_rail

        picked: list[str] = []
        tabs, _bodies = build_rail(rail_entries(), on_select=picked.append)
        tabs.active = 1  # the widget reports an index; the caller must get a stem
        assert picked == ["b"], "the entry's own stem, not its index"

    def test_a_closed_tab_reports_its_stem(self) -> None:
        from mult.rail import build_rail

        removed: list[str] = []
        tabs, _bodies = build_rail(rail_entries(), on_remove=removed.append)
        tabs.objects = [tabs.objects[0]]  # what Panel's close path produces
        assert removed == ["b"]

    def test_retitle_keeps_the_same_tabs(self) -> None:
        """A repaint must not rebuild: that would steal the selection three times a second."""
        from bokeh.document import Document

        from mult.rail import build_rail, rail_titles, retitle

        tabs, _bodies = build_rail(rail_entries())
        tabs._get_model(Document())  # materialise the Bokeh panels `retitle` writes to
        assert rail_titles(rail_entries(frac=0.5))["a"] != rail_titles(rail_entries())["a"]
        retitle(tabs, rail_entries(frac=0.5))
        assert len(tabs) == 2, "the caption changed; the tab count did not"

    def test_retitle_moves_the_fills_without_rebuilding(self) -> None:
        """The fill rides the stylesheet, because a header has no addressable class of its own.

        A stylesheet swap is CSS, not DOM: the tabs and the selection survive, which is the
        whole reason the 300 ms tick may repaint here at all.
        """
        from bokeh.document import Document

        from mult.rail import build_rail, retitle

        tabs, _bodies = build_rail(rail_entries())  # pending: no fills
        tabs._get_model(Document())
        retitle(tabs, rail_entries(frac=0.5))  # running: 50 %

        css = _attached_css(tabs)
        assert "--fill: 50%" in css, css
        assert len(tabs) == 2, "the fills changed; the tabs did not"

        # An idle tick must write nothing at all: swapping CSS that is already in place
        # re-paints every header three times a second for no reason.
        before = list(tabs.stylesheets)
        retitle(tabs, rail_entries(frac=0.5))
        assert list(tabs.stylesheets) == before, "an unchanged tick still rewrote the stylesheet"

    def test_a_pending_entry_gets_no_fill_rule(self) -> None:
        """``fill is None`` means "nothing to show" — the bar follows the same rule as the caption."""
        from mult.rail import RailEntry, _fill_css

        rows = [RailEntry(stem="a", label="a", fill=None), RailEntry(stem="b", label="b", fill=40)]
        rules = _fill_css(rows)
        assert ":nth-child(1)" not in rules, rules
        assert ".bk-tab:nth-child(2) { --fill: 40%; }" in rules, rules


def _attached_css(tabs) -> str:
    """The stylesheet text Panel actually holds — the param resolves to a CSS *model*."""
    return "\n".join(s.data if hasattr(s, "data") else str(s) for s in tabs.stylesheets)


class TestRailTitles:
    """The sizing policy as the rail applies it — pure, so no browser is needed."""

    def test_the_selected_stem_keeps_its_whole_name(self) -> None:
        """The user reads that one to know what they are editing; it is spent budget first.

        The whole *label*, fill glyphs included — ``TabState.label`` is one value and the
        rail does not get a second spelling of it.
        """
        from mult.rail import rail_titles

        entries = rail_entries()
        assert rail_titles(entries, budget=60)["a"] == entries[0].label, "the selected was squeezed"

    def test_a_squeezed_stem_keeps_its_head_and_its_tail(self) -> None:
        """Date head + device tail: head-only hides the device, tail-only hides the date."""
        from mult.rail import rail_model, rail_titles
        from mult.shell import Candidate
        from mult.tabs import TabState

        rows = [
            Candidate(stem="260711_1220@i_90", yaml_path="", cfg={}),
            Candidate(stem="260711_1224@i_67", yaml_path="", cfg={}),
        ]
        states = [TabState(stem=r.stem, selected=(r.stem == rows[0].stem)) for r in rows]
        squeezed = rail_titles(rail_model(rows, states, rows[0].stem), budget=130)[rows[1].stem]
        assert squeezed != rows[1].stem, "the budget was too generous to test anything"
        assert squeezed.startswith(rows[1].stem[:4]), f"the date head was lost: {squeezed!r}"
        assert squeezed.endswith("_67"), f"the device tail was lost: {squeezed!r}"

    def test_a_starved_entry_is_never_left_blank(self) -> None:
        """The shared policy returns ``""`` at extreme shortage; a blank tab is not a rail.

        Without the fallback the header renders empty and the native **✕** has nothing to
        sit beside, so the configuration becomes unreachable rather than merely cramped.
        """
        from mult.rail import rail_model, rail_titles
        from mult.shell import Candidate
        from mult.tabs import TabState

        rows = [Candidate(stem=f"260711_1220@i_{i}", yaml_path="", cfg={}) for i in (90, 67)]
        states = [TabState(stem=rows[0].stem, selected=True), TabState(stem=rows[1].stem)]
        titles = rail_titles(rail_model(rows, states, rows[0].stem), budget=40)
        assert all(titles.values()), f"a tab was left blank: {titles}"
        assert titles[rows[1].stem].endswith("i_67"), f"the device id was lost: {titles}"


def rail_entries(frac: float = 0.0):
    """Two candidate configs with a running state — the shape after a Run starts."""
    from mult.shell import Candidate
    from mult.tabs import TabState

    rows = [Candidate(stem="a", yaml_path="", cfg={}), Candidate(stem="b", yaml_path="", cfg={})]
    states = [TabState(stem=t, state="running", frac=frac) for t in ("a", "b")]
    from mult.rail import rail_model

    return rail_model(rows, states, "a")


@needs_ui
class TestWindowSkeleton:
    """The window as ``tcm_gui`` states it: path, status row, rail │ page, log, status.

    Quoted from ``tcm_gui_walkthrough_Ru.md`` lines 11-19 and ``gui.md``: a tab *is* a
    config, the first is selected after every scan, and Run covers the enabled tabs.
    """

    def test_there_is_no_probe_table(self) -> None:
        """The table was standing in for the rail: its ``tab`` column repeated ``stem``."""
        import inspect

        from mult import app as app_mod

        src = inspect.getsource(app_mod.build_workbench)
        assert "build_scan_table" not in src, "the rail replaced the table"
        assert "rail_mod.build_rail" in src, "and the rail is what the window composes"

    def test_the_rail_is_its_own_fixed_width_holder(self) -> None:
        """The holder is fixed-width; the rail column scrolls *inside* that width.

        Found by the *width*, not by "the first two-child Row": the window has an outer Row (flow
        plus the pinned status overlay), so position is not an identity. And it is a **single**
        child now — the page beside it moved to its own marimo cell, so there is no right-hand
        side left to assert on; what must not come back is a ``Row`` pairing the rail with anything.
        """
        import panel as pn

        from mult import app as app_mod
        from mult import rail as rail_mod

        pane = app_mod.workbench()
        holder = next(
            w
            for w in _walk(pane)
            if isinstance(w, pn.Column) and getattr(w, "width", None) == rail_mod.RAIL_WIDTH
        )
        assert len(holder) == 1, "the rail holder carries the rail and nothing else"
        assert not any(
            isinstance(w, pn.Row) and getattr(w[0], "width", None) == rail_mod.RAIL_WIDTH for w in _walk(pane)
        ), "a rail │ page Row is back — the pages have their own cells"

    def test_the_status_row_is_labelled(self) -> None:
        """ "Which rectangle is which" must not be a question: both bars carry captions."""
        import panel as pn

        from mult import app as app_mod

        labels = {w.label for w in _walk(app_mod.workbench()) if isinstance(w, pn.indicators.Progress)}
        assert any(label for label in labels), f"unlabelled progress bar(s): {labels}"

    def test_one_scan_trigger(self) -> None:
        """Enter and the dialog's ✔ Pick are the path bar's own commit path; a second
        Scan button beside them was the reported duplicate control."""
        import panel as pn

        from mult import app as app_mod
        from mult import i18n as i18n_

        loc = i18n_.Loc()
        everything = _walk(app_mod.workbench())
        scans = [
            w
            for w in everything
            if isinstance(w, pn.widgets.Button) and w.label == i18n_.label(loc, "workbench.scan")
        ]
        assert not scans, "the Scan button duplicates Enter / ✔ Pick"

    def test_the_log_and_the_status_line_are_the_last_two_rows(self) -> None:
        """The bottom is the log; the status line is **outside the flow**, pinned.

        It used to be the last row of the column, so it scrolled away with the panes — a
        status you have to scroll to is not a status line. It is now a sibling of the
        flow, ``position: fixed`` at the viewport bottom, so the log is the last thing in
        the flow and the status line rides above it.
        """
        import panel as pn

        from mult import app as app_mod
        from mult import i18n

        pane = app_mod.workbench()
        assert isinstance(pane, pn.Row), "the flow and the status overlay are siblings"
        assert pane.styles.get("position") == "relative", "a fixed child needs a positioned parent"

        flow, status_pane = pane[0], pane[1]
        assert any(isinstance(o, pn.pane.HTML) for o in _walk(flow)), "the log is inside the flow"
        assert status_pane.styles.get("position") == "fixed", "the status line must not scroll"
        assert "bottom" in status_pane.styles, f"expected {i18n.STATUS_FLOAT_STYLE}"


class TestFieldHelp:
    """N4: the help a hovered field has, on demand and next to the hand.

    The Tk chrome shows a short hint in the status bar and a long one on dwell, both read
    from ``config_reference.md`` by ``tcm_gui._help``. The workbench reuses that reader
    rather than writing a second one — a second copy would drift from the same tables the
    Tk help is generated from.
    """

    def test_the_sheet_paths_resolve(self) -> None:
        """Every dotted path the config sheet shows must have help, or a missing key.

        ``processing.nan_out.custom`` legitimately has none (it is not in the reference), so
        the contract is *an answer, possibly empty* — a lookup that raises is the failure.
        """
        from mult.help_view import entry_for

        for path in (
            "raw.path",
            "coefficients.Ag[0]",
            "raw.time_ranges[0]",
            "processing.binning.dt_bins[0]",
        ):
            assert entry_for(path) is not None, f"{path} has no help entry at all"

    def test_an_unknown_path_answers_empty_rather_than_raising(self) -> None:
        from mult.help_view import entry_for

        assert entry_for("no.such.field") == ("", "")

    def test_the_help_carries_a_short_line_and_a_body(self) -> None:
        from mult.help_view import entry_for

        short, body = entry_for("raw.path")
        assert short, "a real field has a one-line summary"
        assert len(body) > len(short), "and a longer body for the pane"

    def test_it_follows_the_language(self) -> None:
        """Help must not be English-only: the same reader resolves per language."""
        from mult.help_view import entry_in

        ru = entry_in("raw.path", "ru")
        assert ru[0], "no Russian help for a field the Russian sheet shows"
        assert ru != entry_in("raw.path", "en"), "the two languages must differ"

    @needs_ui
    def test_the_pane_follows_the_flag(self) -> None:
        import panel as pn

        from mult import i18n as i18n_
        from mult.help_view import build_help

        pane = build_help("raw.path", i18n_.Loc())
        assert isinstance(pane, pn.pane.Markdown)
        assert pane.object, "the pane opens with the selected field's summary"


@needs_ui
def test_the_workbench_is_built_once() -> None:
    """A marimo cell re-run must not rebuild the UI.

    Rebuilding throws away the rendered element and its comm, and with them every
    session — scanned rows, dirty marks, the log. So the host hands out one object.
    """
    from mult import app

    app._WORKBENCH = None
    try:
        first = app.workbench()
        assert app.workbench() is first
        assert app.build_workbench() is not first, "the builder itself must stay uncached"
    finally:
        app._WORKBENCH = None


@needs_ui
class TestLauncher:
    """``python -m mult`` must reach both hosts, and find the notebook in either layout."""

    def test_the_notebook_is_found_in_the_dev_layout(self) -> None:
        from mult.__main__ import workbench_notebook

        assert workbench_notebook() == NOTEBOOK.resolve()

    def test_marimo_is_the_default_host(self) -> None:
        import mult.__main__ as launcher

        calls: list[tuple] = []
        real_marimo = launcher.serve_marimo
        launcher.serve_marimo = lambda nb, host, port, edit: calls.append(("marimo", nb, host, port, edit))
        try:
            launcher.main([])
            launcher.main(["--host", "0.0.0.0", "--port", "9", "--edit"])
        finally:
            launcher.serve_marimo = real_marimo
        # One host, so `main` has one branch and cannot fall through into a second server.
        assert [c[0] for c in calls] == ["marimo", "marimo"]
        assert calls[1] == ("marimo", calls[1][1], "0.0.0.0", 9, True)


def test_the_launcher_tells_the_notebook_which_mode_it_serves(monkeypatch) -> None:
    """The flag's placement depends on the mode, and the child cannot see our argv.

    ``serve_marimo`` spawns ``marimo edit``/``marimo run`` as a subprocess, so the only way
    the notebook knows which page it is on is the environment it inherits.
    """
    import os
    import subprocess

    from mult import __main__ as launcher
    from mult import i18n

    seen: list[tuple[str, str]] = []

    def _fake_call(cmd: list[str]) -> int:
        seen.append((cmd[3], os.environ.get(i18n.EDIT_ENV, "<unset>")))

    monkeypatch.setattr(subprocess, "call", _fake_call)
    monkeypatch.setattr(launcher, "workbench_notebook", lambda: NOTEBOOK)
    with pytest.raises(SystemExit):
        launcher.serve_marimo(NOTEBOOK, edit=True)
    with pytest.raises(SystemExit):
        launcher.serve_marimo(NOTEBOOK, edit=False)
    # (subcommand, what the child will see): the two must agree, or the flag is misplaced
    assert seen == [("edit", "1"), ("run", "")]


@needs_ui
def test_a_raw_bokeh_figure_does_not_use_the_live_bridge() -> None:
    """Why the cell boundary has to be a Panel object.

    A bare ``bokeh.plotting.figure`` *does* get a formatter — marimo's **static
    repr**, a snapshot with no comm and therefore no interaction.  The Panel
    formatter is the one that mounts a live element.  So the assertion is which
    formatter, not whether.

    Inside a Panel layout this is a non-issue: ``pn.Column`` runs every child
    through ``panel()``, which wraps a bare figure. It only matters for what a
    *cell* returns, which is why the workbench's own pane is tested below.
    """
    import bokeh.plotting as bp
    import panel as pn
    from marimo._output import formatting

    _panel_bridge()

    def _bridge_formatter(obj: object) -> bool:
        fmt = formatting.get_formatter(obj)
        return fmt is not None and "panel_formatters" in getattr(fmt, "__module__", "")

    assert not _bridge_formatter(bp.figure()), "a bare figure must not reach the Panel bridge"
    assert all(isinstance(o, pn.viewable.Viewable) for o in pn.Column(bp.figure()))


@needs_ui
def test_the_workbench_reaches_the_live_bridge() -> None:
    """The value a cell returns must resolve to the Panel formatter.

    This is the whole of H4: the composed workbench is a ``pn.Column``, so the
    sub-builders that hand back a bare figure are already wrapped by Panel on the
    way in, and nothing at the cell boundary needs changing.
    """
    from marimo._output import formatting

    from mult import app

    _panel_bridge()
    fmt = formatting.get_formatter(app.workbench())
    assert fmt is not None, "a cell returning the workbench must resolve to a formatter"
    assert "panel_formatters" in getattr(fmt, "__module__", ""), (
        f"the workbench resolved to {fmt.__module__}, not the live Panel bridge"
    )


@needs_ui
def test_a_box_edit_drag_reaches_the_python_side() -> None:
    """The decisive test: a drag survives the trip through marimo's own handler.

    ``selector.py`` draws with ``BoxEditTool`` and reads ``Regions``' ``on_change``.
    If this passes, that code moves to a marimo cell unchanged.
    """
    import bokeh.models as bm
    import bokeh.plotting as bp
    import panel as pn
    from marimo._plugins.ui._impl.from_panel import SendToWidgetArgs

    _panel_bridge()
    from_panel = _panel_bridge()

    cds = bm.ColumnDataSource(data={"x0": [], "x1": []})
    fig = bp.figure(height=200, tools="")
    bands = fig.add_glyph(cds, bm.VStrip(x0="x0", x1="x1", fill_alpha=0.3))
    fig.add_tools(bm.BoxEditTool(renderers=[bands], dimensions="width"))

    drawn: list[dict] = []
    cds.on_change("data", lambda _attr, _old, new: drawn.append(dict(new)))

    wrap = from_panel(pn.pane.Bokeh(fig))
    wrap._handle_msg(
        SendToWidgetArgs(
            message={
                "header": {"msgtype": "PATCH-DOC", "msgid": "1", "version": "3.1.0", "num_buffers": 0},
                "metadata": {},
                "content": {
                    "events": [
                        {
                            "kind": "ColumnDataChanged",
                            "model": cds.ref,
                            "attr": "data",
                            "cols": None,
                            "data": {"x0": [1.0, 2.0], "x1": [3.0, 4.0]},
                        }
                    ],
                    "references": [],
                },
            },
            buffers=[],
        )
    )
    assert drawn == [{"x0": [1.0, 2.0], "x1": [3.0, 4.0]}]


@pytest.mark.parametrize("blocking", [False, True])
@needs_ui
def test_the_session_tick_runs_between_cells(blocking: bool, tmp_path: Path) -> None:
    """The 300 ms tick must run inside a marimo kernel, or the shell is dead.

    The count is read **inside** the waiting cell, immediately after the wait —
    reading the marker afterwards would also count ticks that fired once the cell
    was done, which is exactly the case a blocking cell must not get credit for.

    *blocking=False* — an ``async`` cell that awaits; the loop is idle, so the
    tick fires.  This is the assertion that gates the migration.
    *blocking=True* — a sync cell holding the thread; the tick is starved, which
    is the measurement behind the notebook's one rule: **no cell may block**.
    """
    pytest.importorskip("marimo")
    import subprocess
    import sys

    marker, verdict = tmp_path / "ticks.txt", tmp_path / "verdict.txt"
    wait = "import time\n    time.sleep(0.4)" if blocking else "import asyncio\n    await asyncio.sleep(0.4)"
    deco = "def _" if blocking else "async def _"
    read = f'''    marker, verdict = Path(r"{marker}"), Path(r"{verdict}")
    verdict.write_text(marker.read_text(encoding="utf-8"), encoding="utf-8")'''
    src = f"""
import marimo
app = marimo.App()

@app.cell
def _():
    from pathlib import Path
    import panel as pn
    pn.extension()
    log = Path(r"{marker}")
    log.write_text("", encoding="utf-8")
    pn.state.add_periodic_callback(
        lambda: log.write_text(log.read_text(encoding="utf-8") + "x", encoding="utf-8"), period=100
    )
    return Path

@app.cell
{deco}_(Path):
    {wait}
{read}
    return
"""
    nb = tmp_path / "nb.py"
    nb.write_text(src, encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "marimo",
            "export",
            "html",
            "--no-include-code",
            "-o",
            str(tmp_path / "out.html"),
            str(nb),
        ],
        capture_output=True,
        text=True,
        timeout=300,
        # The exit code is not the assertion: a failing export still carries the stderr
        # that explains why, and the marker file says what actually happened.
        check=False,
        # marimo's CLI reads stdin for its interactive prompt; under pytest that is an
        # inherited pipe that never closes, and the export would wait on it forever.
        stdin=subprocess.DEVNULL,
    )
    ticked = verdict.read_text(encoding="utf-8") if verdict.is_file() else ""
    if blocking:
        assert ticked == "", f"a blocking cell must starve the tick, got {len(ticked)}"
    else:
        assert ticked, f"the tick never ran in the kernel; marimo stderr:\n{proc.stderr[-800:]}"
