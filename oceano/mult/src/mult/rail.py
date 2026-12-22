"""The configuration rail — one vertical tab per configuration, with its own progress bar.

A rail entry is a **configuration**: the run-YAML stem discovered under ``_raw/cfg_proc/run``,
exactly what ``tcm_gui``'s ``_tab_rail.py`` drew. Not the panes of one configuration — those
are the *actions*, and they have their own tab bar.

Built as a literal ``pn.Tabs`` with ``tabs_location="left"`` and the captions turned on their
side, so a stem reads bottom→up (the direction ``tcm_gui`` uses, ``TabRail.ANGLE = 90``).
Two affordances come free from that widget and were hand-built before: ``closable=True`` gives
the **✕**, and ``dynamic=True`` renders only the selected tab, so "click a stem, see only that
configuration" is the widget's own behaviour rather than a rule we re-implement.

**Height is the interesting part.** Turned on its side, a caption's *length* runs down the
strip and its font height becomes the strip's width, so the rail's total length follows the
labels and can outgrow the cell. Bokeh already bounds it — the left header is ``1fr`` of the
widget height, a column flexbox with ``overflow: hidden`` — so bounding the ``pn.Tabs`` bounds
the rail, and flex shrinks the entries. What flex cannot do is decide *which* entry keeps its
full name. That is :mod:`tcm_gui.rail_sizing`, shared with the Tk rail rather than re-derived:
Python allocates heights, writes each stem truncated to its share, and the browser performs
the final shrink.

The cell text and the "nothing to show" rule are **not** spelled here: both come from
:attr:`mult.tabs.TabState.label`, so the rail and the run gate read one value and one decision.

Tk sources: ``tcm_gui/_tab_rail.py`` (cell, fills, mute marker, sizing policy),
``tcm_gui/app/pages.py`` (one page per tab; the tree follows the selection).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final

from tcm_gui import rail_sizing
from utils import log_init

from mult.shell import Candidate
from mult.tabs import TabState

lf = log_init.LoggingStyleAdapter(__name__)

#: Rail geometry. The strip is *tall* now and narrow, so the width is set by the font's
#: line box rather than by the stem length — see :data:`VERTICAL_TAB_CSS`. It has to hold the
#: header **and** the body beside it: a body that overflows the host does not get clipped, it
#: spills into the neighbouring column — which is how the progress bar first appeared to sit
#: *between* the two rails.
RAIL_WIDTH = 84
#: The per-entry progress bar: the fill the Tk rail draws *inside* the cell, made a
#: widget so it reads as progress rather than as text.
BAR_WIDTH = 120
BAR_HEIGHT = 10
#: Caption font. `px`, never `rem`: at a 16 px root `0.75rem` is exactly the 12 px it was
#: meant to replace, and `0.8rem` *grew* the caption. Measured, not guessed.
TAB_FONT_PX: Final[int] = 9
#: Approximate width of one character at :data:`TAB_FONT_PX`, measured in Chrome against
#: real configuration stems (~5.0 px for ASCII digits at 9 px). Only the *ordering* of
#: ideals has to be right; the allocator corrects any absolute error.
PX_PER_CHAR: Final[float] = 5.0
#: Padding Bokeh puts on a tab header, subtracted before measuring the text room.
TAB_PAD_PX: Final[int] = 4
#: Floor for a caption the budget could not fit at all: the device tail, which is what
#: distinguishes two configurations scanned the same day.
MIN_CAPTION_CHARS: Final[int] = 4
#: The rail's height budget: the cell's share, not the labels' demand. The strip scrolls
#: past this rather than pushing the rest of the window down.
RAIL_HEIGHT: Final[int] = 900

#: The progress fill, painted on the **header** — the Tk rail's progress column, which lives
#: beside the labels inside the rail (``PROG_W``) rather than anywhere near the page.
PROGRESS_COLOR: Final[str] = "#4C8BF5"
#: Width of that column, CSS px. Narrow on purpose: a full-tab wash hides the active state,
#: which is the one thing that tells the user which configuration they are editing.
PROGRESS_W: Final[int] = 6

#: ``.bk-tab`` — Bokeh's own header class (``bokeh/styles/tabs.css``), not an invented one.
#: ``vertical-rl`` alone reads top→down with the letter-top facing right; ``rotate(180deg)``
#: flips **both** axes into bottom→up with the letter-top facing left. ``white-space: nowrap``
#: keeps one stem on one line — wrapping would stack it into a column of single characters.
#: Deliberately **no** per-tab height: `TabPanel` carries no `css_classes`, so every header
#: gets one size and the browser's flex-shrink does the fitting.
#:
#: Two sides are only right because the transform flips them with the text, and both were
#: confirmed by rendering rather than reasoned out:
#:
#: - ``background-position: right`` puts the bar on the **visual left** — tcm_gui's side.
#: - ``linear-gradient(to top, …)`` fills **top→down**, matching ``_geom_fill``'s
#:   ``y0 + int(h * shown)``, which is how the Tk rail grows.
VERTICAL_TAB_CSS: Final[str] = f"""
.bk-tab {{
    writing-mode: vertical-rl;  /* top→down, letter-top right ... */
    transform: rotate(180deg);  /* ... becomes bottom→up, letter-top left */
    white-space: nowrap;
    font-size: {TAB_FONT_PX}px;
    --fill: 0%;                 /* per-tab value: see _fill_css */
    background-image: linear-gradient(to top,
        {PROGRESS_COLOR} var(--fill), transparent var(--fill));
    background-size: {PROGRESS_W}px 100%;
    background-position: right center;   /* local right == visual left after the rotation */
    background-repeat: no-repeat;
}}
"""


def _fill_css(entries: Sequence[RailEntry]) -> str:
    """One rule per entry, carrying its fill percentage to its header.

    ``.bk-tab`` elements are siblings inside ``.bk-headers-wrapper``, so ``:nth-child`` can
    address each one — the only way to style a single header, since ``TabPanel`` exposes no
    ``css_classes``. Entries with no fill are left out: the base rule's ``--fill: 0%`` already
    says "nothing to show", which is the same rule the bar follows and the caption follows.
    """
    return "\n".join(
        f".bk-tab:nth-child({i}) {{ --fill: {e.fill}%; }}"
        for i, e in enumerate(entries, start=1)
        if e.fill is not None
    )


def _measure(text: str) -> float:
    """Text length in CSS px along the rail — the browser's stand-in for ``font.measure``."""
    return len(text) * PX_PER_CHAR


def _ideal(label: str) -> int:
    """Height the label wants: its text plus the header's own padding."""
    return int(_measure(label)) + 2 * TAB_PAD_PX


@dataclass(frozen=True, slots=True)
class RailEntry:
    """One configuration's rail cell. ``fill`` is ``None`` when there is nothing to show."""

    stem: str
    label: str
    selected: bool = False
    muted: bool = False
    fill: int | None = None


def _entry(candidate: Candidate, state: TabState | None, sel: str | None) -> RailEntry:
    """One cell: the state's own label when there is a state, the bare stem otherwise."""
    return RailEntry(
        stem=candidate.stem,
        label=state.label if state else candidate.stem,
        selected=sel is not None and candidate.stem == sel,
        muted=bool(state and state.muted),
        # pending means the bank has never run for this row: a 0 % bar on every freshly
        # scanned probe is noise, not information, so the bar is absent rather than empty.
        fill=round(state.frac * 100) if state and state.state != "pending" else None,
    )


def rail_model(
    candidates: Sequence[Candidate], states: Sequence[TabState], sel: str | None
) -> list[RailEntry]:
    """The entries, in scan order.

    States are joined by stem, so a candidate scanned but not yet run still gets a
    cell — the plain stem, no fill.
    """
    by_stem = {t.stem: t for t in states}
    return [_entry(c, by_stem.get(c.stem), sel) for c in candidates]


def rail_titles(entries: Sequence[RailEntry], budget: int = RAIL_HEIGHT) -> dict[str, str]:
    """Stem text per configuration, sized to what each entry can actually show.

    Allocation is :func:`tcm_gui.rail_sizing.allocate` — the Tk rail's policy, not a second
    copy — and the truncation is its middle-ellipsis, so a squeezed stem keeps both the
    date head and the device tail instead of losing the device.

    The **selected** entry keeps its whole name: the user reads that one to know which
    configuration they are editing, so it is the label the budget is spent on first.
    """
    sel = next((e for e in entries if e.selected), None)
    heights = rail_sizing.allocate(
        {e.stem: _ideal(e.label) for e in entries},
        budget,
        selected=sel.stem if sel else None,
        need_selected=_ideal(sel.label) if sel else 0,
    )
    return {e.stem: _caption(e, heights[e.stem]) for e in entries}


def _caption(entry: RailEntry, height: int) -> str:
    """What this entry's header shows, given the height it was allocated.

    The selected entry keeps its whole name. An unselected one is middle-ellipsised to
    what it can show — and **never to nothing**: at extreme shortage the shared policy
    returns ``""``, which in a browser is a tab with a blank header and no ✕ beside it.
    A tab that says nothing is worse than a tab that says too little, so the fallback keeps
    the tail, which is the device id — the part that tells two same-day configurations
    apart at a glance.
    """
    if entry.selected:
        return entry.label
    squeezed = rail_sizing.fit_middle(entry.label, _measure, height)
    # `[-MIN_CAPTION_CHARS:]` rather than one character: the device id is what tells two
    # same-day configurations apart, and `…67` is not a device id.
    return squeezed or entry.label[-MIN_CAPTION_CHARS:]


def build_rail(
    entries: Sequence[RailEntry],
    on_select: Callable[[str], None] | None = None,
    on_mute: Callable[[str], None] | None = None,
    on_remove: Callable[[str], None] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """``(tabs, bodies)`` — the vertical ``pn.Tabs``, and the per-configuration columns.

    Each tab's body holds only the **⏸** the Tk rail reaches through a right-click menu — a
    browser tab has no context menu, so it sits inline, beside the header and inside the rail.
    The *progress bar* deliberately is **not** here: a body widget renders to the right of the
    headers, which for a 84 px rail is the gap between the two rails, not part of this one. The
    fill is painted on the header instead (see :data:`VERTICAL_TAB_CSS` / :func:`_fill_css`),
    which is also where ``tcm_gui`` puts it — inside the rail, beside the label.

    Selection is the widget's own ``active``, so "click a stem, see only that configuration"
    needs no rule here.

    ``closable=True`` supplies the **✕** natively. Panel gives no close *callback*, so the
    removal is observed instead: Bokeh drops the ``TabPanel`` from ``model.tabs``, Panel's
    ``_comm_change`` reconciles ``objects`` from it, and the watcher below reports the stem
    that disappeared. Every other path to the same event goes through that one watcher,
    which is why the ✕ needs no handler of its own.
    """
    import panel as pn

    def _body(entry: RailEntry) -> Any:
        mute = pn.widgets.Button(label="⏸", width=24, height=BAR_HEIGHT + 8, margin=(2, 0))
        if on_mute is not None:
            mute.on_click(lambda _e, stem=entry.stem: on_mute(stem))
        return pn.Column(mute, align="center", margin=(0, 0), css_classes=["mult-rail-body"])

    bodies = {e.stem: _body(e) for e in entries}
    tabs = pn.Tabs(
        *((rail_titles(entries)[e.stem], bodies[e.stem]) for e in entries),
        dynamic=True,
        closable=True,
        tabs_location="left",
        width=RAIL_WIDTH,
        height=RAIL_HEIGHT,
        stylesheets=[VERTICAL_TAB_CSS + _fill_css(entries)],
        margin=(0, 0),
    )
    _watch_closure(tabs, bodies, on_remove)
    if on_select is not None:
        tabs.param.watch(lambda e: on_select(bodies_by_name(tabs, bodies)[e.new]), "active")
    return tabs, bodies


def bodies_by_name(tabs: Any, bodies: dict[str, Any]) -> dict[int, str]:
    """``{active index: stem}`` — the widget reports an index, every caller wants a stem.

    An index would silently select the wrong configuration after a removal, which is why
    :func:`build_rail` never hands one to a caller.
    """
    return {i: name for i, name in enumerate(bodies)}


def _watch_closure(tabs: Any, bodies: dict[str, Any], on_remove: Callable[[str], None] | None) -> None:
    """Report the stem behind a closed **✕**, by watching the object list shrink."""
    if on_remove is None:
        return
    gone: set[str] = set(bodies)

    def _diff(event: Any) -> None:
        gone.difference_update(_live_stems(tabs, bodies))
        while gone and (removed := gone.pop()):
            on_remove(removed)

    tabs.param.watch(_diff, "objects")


def _live_stems(tabs: Any, bodies: dict[str, Any]) -> set[str]:
    """Which bodies the tab list still holds — identity, because names are rewritten."""
    return {name for name, body in bodies.items() if any(obj is body for obj in tabs.objects)}


def retitle(tabs: Any, entries: Sequence[RailEntry], budget: int = RAIL_HEIGHT) -> None:
    """Repaint the headers **in place** — never rebuild.

    The 300 ms progress tick lands here. Rebuilding the ``Tabs`` would drop the user's
    selection and re-register every click handler three times a second, so this writes the
    ``TabPanel.title`` property, swaps the stylesheet carrying the fills, and touches nothing
    structural.

    Two private-API facts, both measured, and the reason this is not simply an assignment:

    - a caption cannot be set through the public API — ``tabs[i] = (name, obj)`` updates
      Panel's ``_names`` but never pushes to Bokeh. ``title`` is a live property, so writing it
      reaches the model and keeps the tab's identity;
    - the fills travel as a stylesheet rather than as widget state, because ``TabPanel`` has no
      ``css_classes`` and a header is therefore only addressable by position.
    """
    titles = rail_titles(entries, budget)
    panels = _tab_panels(tabs)
    for entry in entries:
        if (panel := panels.get(entry.stem)) is None:
            lf.debug("rail has no panel for {} — rebuild it", entry.stem)
            continue
        if (want := titles[entry.stem]) != panel.title:
            panel.title = want
    if (want := VERTICAL_TAB_CSS + _fill_css(entries)) != _live_css(tabs):
        # A stylesheet is a CSS swap, not a DOM rebuild: the headers and the selection stay.
        tabs.stylesheets = [want]


def _live_css(tabs: Any) -> str:
    """The CSS currently attached, so a tick that changed nothing writes nothing.

    Compared as the *whole* stylesheet, not just the fill rules: pulling the ``:nth-child``
    lines back out would compare a fragment against a full sheet, which differs every time —
    i.e. a write on every tick, exactly what this exists to avoid.
    """
    return "\n".join(getattr(sheet, "data", str(sheet)) for sheet in tabs.stylesheets)


def _tab_panels(tabs: Any) -> dict[str, Any]:
    """``{stem: TabPanel}`` — the Bokeh panels behind the captions.

    Panel keeps them in ``_panels[doc_ref][id(pane)]``, keyed by *object* identity rather
    than by caption, so the mapping is rebuilt from the current objects. Private API: it is
    the only supported way to address a single header, and :func:`retitle` degrades to a
    debug line rather than raising if a future Panel stops exposing it.
    """
    out: dict[str, Any] = {}
    for ref, panels in getattr(tabs, "_panels", {}).items():
        if (model := tabs._models.get(ref, (None,))[0]) is None:
            continue
        for pane, panel in zip(tabs.objects, model.tabs, strict=False):
            if panel in panels.values():
                out[pane.name] = panel
    return out
