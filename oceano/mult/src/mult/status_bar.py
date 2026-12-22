"""Level-priority status line — one channel, and an error outranks everything after it.

The Tk chrome spreads the same information over a status label (debounced hover text,
poll messages) and a separate error *floater* that ``_error_active`` protects from being
clobbered.  In the browser those collapse into one line: the line shows the highest level
set since the last :meth:`Status.reset`, so a ``Running…`` message cannot wipe a failure
the user still has to read.  Colors come from the log palette
(:data:`tcm_gui.theme.TAG_COLORS`), so severity reads the same on both surfaces.

Hover is the line's actual driver, and Panel has no hover API, so the line is a
:class:`~panel.reactive.ReactiveHTML` component carrying one delegated ``document.body``
listener that resolves its target through ``event.composedPath()`` — Bokeh 3.x renders each
widget in its own shadow root, where ``event.target`` is retargeted to the host.  Delegation
(rather than a binding per widget) is what lets a stage-tree node that appears *after* the
listener was installed still be answered; see :class:`StatusLine`.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from enum import IntEnum
from functools import partial
from pathlib import Path
from typing import Any

import param
import panel as pn
from tcm_gui import theme
from utils import log_init

from mult import i18n

lf = log_init.LoggingStyleAdapter(__name__)

#: How the hover script finds the line. One class, not an id: the pane is rebuilt by the
#: language watch, and an id would have to be kept in step with it.
STATUS_CLASS = "mult-status"
#: A hint source is *marked* with ``mult-hint-<key>``; the key is what the script looks up.
HINT_PREFIX = "mult-hint-"


def hint_class(key: str) -> str:
    """The CSS class that publishes *key*'s hint to :class:`StatusLine`."""
    return f"{HINT_PREFIX}{key}"


class Lvl(IntEnum):
    """Message priority — a lower level never replaces a higher one; ``reset`` does."""

    IDLE = 0
    INFO = 1
    WARNING = 2
    ERROR = 3


STATUS_STYLE: dict[str, str] = {"padding": "2px 4px", "font-size": "13px"}


def color(level: Lvl | int) -> str:
    """Severity color sharing the log palette; IDLE/INFO keep the page's default text."""
    return {Lvl.WARNING: theme.TAG_COLORS["warning"], Lvl.ERROR: theme.TAG_COLORS["error"]}.get(
        Lvl(level), ""
    )


class Status:
    """The line's state: the message plus the level that owns it (see module docstring)."""

    def __init__(self, default: str = "") -> None:
        self.default = default
        self.level = Lvl.IDLE
        self.message = ""
        self.md = False  # is *message* Markdown? a path is not, a help body is

    @property
    def text(self) -> str:
        """The message, or the default while idle — never empty when a default exists."""
        return self.message or self.default

    def set(self, message: str, level: Lvl = Lvl.INFO) -> bool:
        """Show *message* if *level* outranks the current owner; ``''`` resets.

        The message is **Markdown source**: the browser renders it through marked.js, the same
        renderer the Tk chrome's documentation browser uses (``tcm_gui/browser/web/viewer.js``),
        so ``config_reference.md``'s own summaries read the same on both surfaces.  Nothing
        renders it here — a third Python renderer would be a third grammar to keep in step.

        Returns whether the line changed, so the caller can skip a repaint.
        """
        if not message:
            self.reset()
            return True
        if level < self.level:
            return False
        self.level, self.message = Lvl(level), message
        return True

    def reset(self) -> None:
        """Back to the default — the next scan/Run starts a fresh session."""
        self.level, self.message = Lvl.IDLE, ""

    def html_in(self, lang: str | None = None) -> str:
        """The line as HTML in *lang*: colored by level, bold for errors.

        The idle text resolves its own key, so it follows the language flag instead of
        freezing whatever ``detect()`` returned when the pane was built.
        """
        style = ";".join(
            s
            for s in (
                f"color:{color(self.level)}" if color(self.level) else "",
                "font-weight:600" if self.level is Lvl.ERROR else "",
            )
            if s
        )
        # an explicit default is the caller's own text and wins; the shared Tk key is
        # the fallback, which is what lets the flag move the idle line
        body = html.escape(self.message or self.default or i18n._lookup(lang, "status.default", ""))
        return f'<span style="{style}">{body}</span>' if style else f"<span>{body}</span>"

    @property
    def html(self) -> str:
        """The line as HTML in the detected language - the headless form of :meth:`html_in`."""
        return self.html_in()


def _in_language(status: Status, lang: str | None) -> str:
    """*status* rendered in *lang* - the form the locale watch writes."""
    return status.html_in(lang)


#: Installed once per browser document, by Panel, on the component's own ``render``.
#:
#: One **delegated** listener on ``document.body`` answers for every hinted node — including the
#: stage-tree nodes that appear later — because delegation re-checks the DOM on each event rather
#: than binding to a node at mount.  ``composedPath()`` is what makes that work under Bokeh 3.x:
#: each widget renders into its own shadow root, and shadow retargeting rewrites ``event.target``
#: to the host, so ``target``/``closest()`` cannot see the control the pointer is on.
#:
#: Panel compiles each script as ``new Function("model","data","state","view","script","self", …)``
#: and resolves a template ``id`` to a bare identifier of the same name (``line``) via
#: ``view.shadow_el.getElementById('line-<id>')``.  ``state`` is per-view and survives re-renders,
#: which is where the one-shot install flag and the lazily built renderer live.
_INSTALL_JS = r"""
if (state.installed) { return; }   // one install per document, however often Panel re-renders
state.installed = true;

// marked.js is the renderer the Tk chrome's documentation browser already uses
// (`tcm_gui/browser/web/viewer.js` + the vendored runtime), inlined rather than fetched: the
// status line must work offline and must not depend on a CDN.  Resolved on the *first paint*,
// inside a try, and never at install time: 44 kB of `eval` up front meant that one blocked
// `new Function` (a strict CSP, say) aborted the whole install and left a line that silently
// never worked.
state.marked = null;
const render = (src) => {
    if (state.marked === null) {
        try {
            state.marked = new Function(data.marked_src + "; return marked;")();
        } catch (err) {
            console.warn("marked.js unavailable, status text stays plain", err);
            state.marked = { parse: (t) => String(t) };
        }
    }
    return state.marked.parse(src);
};

state.hints = {};
state.server = data.text;   // Markdown source; the pointer borrows the line, this owns it
state.hint = null;
state.paint = () => { line.innerHTML = render(state.hint !== null ? state.hint : state.server); };

// The map is a parameter, so reading it costs nothing and needs no DOM carrier.
try { state.hints = JSON.parse(data.help_json || "{}") || {}; } catch (e) { state.hints = {}; }

// The key is the hint class on the node itself — `mult-hint-<key>`, the one contract between
// :func:`hint_class` and this script.
const key_from = (el) => {
    if (!(el instanceof Element)) { return null; }
    for (const cls of (el.getAttribute("class") || "").split(/\s+/)) {
        if (cls.indexOf(data.hint_prefix) === 0) { return cls.slice(data.hint_prefix.length); }
    }
    return null;
};
// Panel wraps every control in a `div.bk-btn-group` that *takes the pointer* instead of the
// control inside it, so the hinted control is a direct *child* of the node under the cursor.
// `:scope >` keeps a row of controls from answering for a sibling that happens to carry a hint.
const key_at = (el) => {
    const own = key_from(el);
    if (own !== null) { return own; }
    if (!(el instanceof Element)) { return null; }
    const wrapped = el.querySelector(`:scope > [class*="${data.hint_prefix}"]`);
    return wrapped ? key_from(wrapped) : null;
};
// `composedPath()` is retargeting-immune and crosses shadow boundaries as they really are, which
// is exactly what a delegated listener needs: `ev.target` here is the shadow *host*.
const key_of = (ev) => {
    const path = ev.composedPath ? ev.composedPath() : [ev.target];
    for (const el of path) {
        const key = key_at(el);
        if (key !== null) { return key; }
    }
    return null;
};
const lookup = (key) => (key === null ? null : (state.hints[key] ?? null));

document.body.addEventListener("mouseover", (ev) => {
    // The *sender's* own signal, written before anything is painted: it says the pointer resolved
    // to a hint key, whether or not the line goes on to show it.  One blended observable — the
    // line's text — cannot tell "the control was never detected" from "the line did not update";
    // `window.__multHoverKey` is what lets a test separate the two.
    const key = key_of(ev);
    window.__multHoverKey = key;
    const next = lookup(key);
    if (next !== null) { state.hint = next; state.paint(); }
});
// `mouseover`/`mouseout` bubble, so the *leaving* element is the target — checking the target on
// `mouseout` would find the hint still under the pointer and never give the line back.
// `relatedTarget` is where the pointer went, and it is what decides whether a hint still applies.
document.body.addEventListener("mouseout", (ev) => {
    if (lookup(key_at(ev.relatedTarget)) !== null) { return; }  // moved onto another hint
    if (state.hint !== null) { state.hint = null; state.paint(); }
});

window.__multHoverInstalled = true;  // readiness signal for the browser suite (and any host that waits)
state.paint();  // render what the server already wrote
"""

#: A server write.  A live hint still outranks it while the pointer rests on something documented —
#: the browser's version of Tk's `_any_hovering`.
_TEXT_JS = r"""
state.server = data.text;
state.paint();
"""

#: The map moved on: a probe was selected, or the language flag turned.
_HELP_JS = r"""
state.hints = {};
try { state.hints = JSON.parse(data.help_json || "{}") || {}; } catch (e) { state.hints = {}; }
if (state.hint !== null && !(state.hint in state.hints)) { state.hint = null; }
state.paint();
"""


class StatusLine(pn.reactive.ReactiveHTML):
    """The line, and the one delegated listener that feeds it.

    Panel runs a :class:`~panel.reactive.ReactiveHTML` component's ``render`` script in **every
    browser document that attaches the model** (``panel/models/reactive_html.ts``: ``render()``
    calls ``run_script("render")``, and Bokeh builds a fresh view per document).  That is the
    whole reason this is a component and not a ``CustomJS`` poked from the session tick: a poke
    needs a property *assignment*, and a second window receives a model that already holds the
    poked value, so no ``change:`` event is ever raised there.  Measured against one session with
    three pages: the old path installed on the first and on neither of the others, whatever the
    cadence — a model does not patch into a document that was already built.

    Repaints are driven by **parameters** (``text``, ``help_json``), not by watching the DOM: a
    server write and a pointer move are then the same kind of event, and there is no observer
    left to feed itself.  The hint map is a parameter for the same reason it used to be a hidden
    node: nothing has to be scraped back out of the DOM to answer an event.
    """

    text = param.String(default="", doc="Markdown source the server last wrote.")
    help_json = param.String(default="{}", doc="The hint map, as JSON.")
    marked_src = param.String(default="", doc="Vendored marked.js; rendered once, lazily.")
    hint_prefix = param.String(default=HINT_PREFIX, doc="Class prefix that marks a hinted node.")

    _template = '<div id="line"></div>'
    _scripts = {"render": _INSTALL_JS, "text": _TEXT_JS, "help_json": _HELP_JS}

    def __init__(self, help_map: dict[str, str] | None = None, **params: Any) -> None:
        super().__init__(**params)
        self.hints = Hints(self)
        if help_map:
            self.hints.set("", help_map)


def build_status(status: Status, loc: Any = None) -> StatusLine:
    """The **hover** line: what the pointer rests on.

    It carries nothing else.  ``tcm_gui`` keeps three channels apart and conflating them is
    what made the line show "running…" where the field's help belonged: hover is written by
    the pointer, the overall caption by the session state, the stage row by the pipeline.
    See :func:`build_progress_row` for the other two.
    """
    loc = loc or i18n.Loc()
    line = StatusLine(
        text=status.html,
        marked_src=marked_src(),
        hint_prefix=HINT_PREFIX,
        css_classes=[STATUS_CLASS],
        styles=STATUS_STYLE,
        sizing_mode="stretch_width",
    )
    loc.apply(line, "text", fmt=partial(_in_language, status))
    return line


class Hints:
    """The hint map, published to the browser as :attr:`StatusLine.help_json`.

    Namespaced, because the sheet republishes on every probe change while the chrome map only
    changes with the language: merging the two into one dict would either keep a removed
    probe's field or require the sheet to know the chrome's keys.

    The map rides a **parameter**, not a hidden DOM node.  The node version had to be rendered
    for its DOM to exist and then be scraped back out of ``textContent`` on every event; a
    parameter change is already a Panel→browser message, so the script reads the current map
    and there is no carrier to place in the layout.
    """

    def __init__(self, line: StatusLine) -> None:
        self._line, self._namespaces = line, {}

    def set(self, namespace: str, mapping: dict[str, str]) -> None:
        """Replace *namespace*'s entries and republish. Values are Markdown source."""
        self._namespaces[namespace] = dict(mapping)
        self._line.help_json = json.dumps(self.as_dict(), ensure_ascii=False)
        lf.debug("hints[{}] = {} key(s)", namespace, len(mapping))

    def as_dict(self) -> dict[str, str]:
        return {key: value for ns in self._namespaces.values() for key, value in ns.items()}


# ── the two processing channels: ``tcm_gui``'s ``_overall_lbl`` and stage row ──────────────
#
# Ported from ``tcm_gui/app/engine.py::_poll_progress``, including its three-way split: the
# aggregate caption, the per-stage bar, and the per-configuration fills for the rail.  The data
# is the *same* — ``Runtime.progress_overall`` / ``progress_stage`` / ``progress_bank``, already
# written by the pipeline — so this is a view, not a second source of progress.


@dataclass
class Channels:
    """The overall caption and the stage row, kept apart from the hover line.

    ``tcm_gui`` has three status channels with three different writers and three different
    lifetimes; collapsing them into one sink put scan state, run state *and* errors on a single
    string, so the 300 ms tick and the pointer fought over it.  The rationale is in
    ``docs/reference/decisions.md``.
    """

    row: Any  # the composed row: caption + stage bar
    overall: Any  # the caption pane
    stage_bar: Any  # the per-stage bar
    stage_text: Any  # its caption
    overall_text: str = ""  # last session caption written by the caller (``_say``)

    def paint(self, rt: Any, busy: Any, loc: Any, fills: Any = None) -> None:
        """One poll of both channels — the browser's ``_poll_progress``.

        *fills* is the rail's own callback: a full ``Tabulator`` rebuild three times a second
        would fight the user's editing, so the per-configuration bars are applied on change
        only, by the caller, and this method only owns the two captions.
        """
        cur, tot, desc = rt.progress_stage.snapshot()
        if tot > 0:
            self.stage_bar.max = tot
            self.stage_bar.value = cur
            # Only while the stage *runs*: an error is surfaced onto this same text, and the
            # next tick must not clobber it.
            if cur < tot:
                self.stage_text.object = desc
            self.stage_bar.visible = True
        else:
            # Stale text is wiped exactly once, at the probe boundary, via the one-shot flag
            # (``clear_and_reset``); otherwise the explicit setters own this line.
            if rt.progress_stage.consume_clear():
                self.stage_text.object = ""
            self.stage_bar.visible = False

        cur_o, tot_o, desc_o = rt.progress_overall.snapshot()
        if tot_o > 0:
            self.overall.object = desc_o
        else:
            # Idle: the session caption if there is one, else the shared "Ready".
            self.overall.object = self.overall_text or i18n.label(loc.current, "status.ready")

        if fills is not None:
            snaps = rt.progress_bank.snapshot_all()
            fills(snaps)
            # The aggregate percentage rides the caption while the run is live — the same
            # `desc — pct%` suffix tcm composes.
            if snaps and busy:
                pct = round(100 * sum(frac for _s, frac, _d, _l in snaps.values()) / len(snaps))
                self.overall.object = f"{desc_o} — {pct}%" if desc_o else f"{pct}%"

    def paint_now(self) -> None:
        """Republish the overall caption after ``overall_text`` changed, without a poll.

        ``_say`` writes session state (scan/run lifecycle) that is not in any
        ``ProgressState``, so there is nothing to snapshot — it just re-renders what it set.
        """
        self.overall.object = self.overall_text


def build_progress_row(loc: Any = None) -> tuple[Any, Channels]:
    """``(row, Channels)`` — the overall caption above the stage bar, as in ``tcm_gui`` §2."""
    import panel as pn

    loc = loc or i18n.Loc()
    overall = pn.pane.HTML("", sizing_mode="stretch_width")
    # Both captions are *tooltips* in tcm (`overall_lbl.status`, `prog_stage.status`), so the
    # stage bar carries its caption as a name that follows the flag.
    stage_bar = loc.widget(pn.widgets.Progress, "prog_stage.status", attr="name")
    stage_bar.sizing_mode = "stretch_width"
    stage_bar.visible = False
    stage_text = pn.pane.HTML("", sizing_mode="stretch_width")
    row = pn.Column(
        overall,
        pn.Row(stage_bar, stage_text, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    return row, Channels(row, overall, stage_bar, stage_text)


_MARKED: str | None = None


def marked_src() -> str:
    """The vendored marked.js source — the *same file* the Tk doc browser serves.

    Read from :mod:`tcm_gui.browser.server`'s own asset root rather than a second lookup, so a
    regeneration (``browser/vendor.mjs``) moves both consumers at once, and cached: 44 kB that
    cannot change while the process lives.  A build without the runtime still has to show a
    line, so the fallback escapes and renders nothing.
    """
    global _MARKED
    if _MARKED is None:
        from tcm_gui.browser import server

        path = Path(server._VEND_DIR) / "marked" / "marked.min.js"
        try:
            _MARKED = path.read_text(encoding="utf-8")
        except OSError:
            lf.warning("vendored marked.js missing at {} — status text stays plain", path)
            _MARKED = "var marked = { parse: (t) => String(t).replace(/&/g, '&amp;') };"
    return _MARKED


def paint(line: StatusLine, status: Status, loc: Any = None) -> None:
    """Write the current line onto *line*.

    The locale watch stays registered — it overwrites this on the next language change —
    so a message written here must be in the language in force *now*, not the detected one.
    """
    line.text = status.html_in((loc or i18n.Loc()).current)
