"""Status line: level priority, the reset boundary, and the pane paint."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pytest

from mult import log_stream, status_bar
from mult.status_bar import Lvl


@pytest.fixture
def _panel():
    """Skip UI construction when panel is absent — per test, not per module."""
    pytest.importorskip("panel", reason="panel is not in this environment")


def test_default_shows_until_a_message_arrives() -> None:
    status = status_bar.Status(default="Ready")
    assert status.text == "Ready"
    assert status.set("Running…") and status.text == "Running…"


def test_error_survives_later_lower_levels_until_reset() -> None:
    """Tk's ``_error_active``: a failure must not be wiped by the next poll message."""
    status = status_bar.Status(default="Ready")
    assert status.set("boom", Lvl.ERROR)
    assert not status.set("Running…")  # INFO cannot replace ERROR
    assert not status.set("careful", Lvl.WARNING)
    assert status.text == "boom"
    assert status.set("second failure", Lvl.ERROR)  # a newer error does replace it
    assert status.text == "second failure"
    status.reset()
    assert status.text == "Ready" and status.set("Running…")


def test_an_empty_message_is_a_reset() -> None:
    """``_set_status("")`` is the Tk idiom for "back to idle" — keep it working."""
    status = status_bar.Status(default="Ready")
    status.set("boom", Lvl.ERROR)
    assert status.set("")
    assert status.text == "Ready" and status.level is Lvl.IDLE


def test_error_html_is_colored_and_bold_while_idle_is_neither() -> None:
    status = status_bar.Status(default="Ready")
    assert "font-weight" not in status.html and "color:" not in status.html
    status.set("boom", Lvl.ERROR)
    assert status_bar.theme.TAG_COLORS["error"] in status.html and "font-weight" in status.html


def test_paint_writes_the_line_onto_the_pane(_panel) -> None:
    status = status_bar.Status(default="Ready")
    line = status_bar.build_status(status)
    assert "Ready" in line.text
    status.set("boom", Lvl.ERROR)
    status_bar.paint(line, status)
    assert "boom" in line.text


def test_the_line_is_addressable_from_javascript(_panel) -> None:
    """The line keeps its class — it is what the CSS and the tests select on."""
    assert status_bar.STATUS_CLASS in status_bar.build_status(status_bar.Status("Ready")).css_classes


def test_hints_start_empty_and_publish_as_json(_panel) -> None:
    """``{}`` first: a hover before any hint exists must find nothing, not crash."""
    hints = status_bar.StatusLine().hints
    assert hints.as_dict() == {}
    hints.set("chrome", {"run": "Process the selected probes"})
    assert hints.as_dict() == {"run": "Process the selected probes"}


def test_a_namespace_is_replaced_not_merged(_panel) -> None:
    """The sheet republishes on every probe change; stale paths must not survive it."""
    hints = status_bar.StatusLine().hints
    hints.set("sheet", {"input.path": "Where the data lives"})
    hints.set("sheet", {"input.step": "Sample interval"})
    assert hints.as_dict() == {"input.step": "Sample interval"}


def test_namespaces_do_not_overwrite_each_other(_panel) -> None:
    hints = status_bar.StatusLine().hints
    hints.set("chrome", {"run": "…"})
    hints.set("sheet", {"input.path": "…"})
    assert hints.as_dict() == {"run": "…", "input.path": "…"}


def test_the_map_rides_a_parameter_not_a_hidden_node(_panel) -> None:
    """The map is a Panel→browser message, so nothing has to be scraped out of the DOM.

    This replaced a hidden ``<span>`` that had to be *rendered* for its DOM to exist and was
    then read back from ``textContent`` on every hover event.
    """
    line = status_bar.StatusLine()
    line.hints.set("chrome", {"run": "…"})
    assert json.loads(line.help_json) == {"run": "…"}
    assert not hasattr(status_bar, "HINTS_CLASS")


def test_the_listener_is_delegated_and_uses_composed_path(_panel) -> None:
    """One listener on ``document.body``, resolving targets through ``composedPath()``.

    Both halves are load-bearing: delegation is what answers for stage-tree nodes that appear
    after the listener was installed, and ``composedPath()`` is the only retargeting-immune way
    to see through Bokeh 3.x's per-widget shadow roots.
    """
    js = status_bar._INSTALL_JS
    assert js.count("document.body.addEventListener") == 2
    assert "mouseover" in js and "mouseout" in js
    assert "composedPath()" in js
    assert "closest(" not in js  # the retargeting-broken alternative
    assert "MutationObserver" not in js  # repaints are parameter-driven now


def test_a_cell_bound_stream_is_restored_so_later_handlers_capture_it() -> None:
    """marimo *replaces* ``sys.stderr``, and ``log_init`` builds handlers lazily.

    Re-pointing the handlers that exist is not enough on its own: the next ``StreamHandler``
    constructed would capture the cell stream again. Restoring the attribute is what stops it.
    """
    import io

    class CellStream(io.TextIOBase):
        def write(self, s: str) -> int:
            raise AssertionError("no cell is running")

    saved = sys.stderr
    try:
        sys.stderr = CellStream()  # type: ignore[assignment]
        logging.getLogger("mult.test.lazy")
        moved = log_stream.detach()
        assert moved >= 0
        assert sys.stderr is sys.__stderr__, "later handlers must capture a stream that works"
        late = logging.StreamHandler()  # constructed *after* detach
        assert late.stream is sys.__stderr__
        late.close()
    finally:
        sys.stderr = saved


def test_a_worker_thread_log_survives_a_cell_bound_stream() -> None:
    """The symptom: a record emitted off the kernel thread has no cell, and was lost."""
    import io
    import threading

    class CellStream(io.TextIOBase):
        def write(self, s: str) -> int:
            raise AssertionError("no cell is running")

    logger = logging.getLogger("mult.test.worker")
    saved_stderr, saved = sys.stderr, logging.StreamHandler(CellStream())
    try:
        sys.stderr = saved_stderr  # so detach() installs a working stream
        logger.addHandler(saved)
        log_stream.detach()
        errors: list[BaseException] = []

        def emit() -> None:
            try:
                logger.info("from the worker")
            except BaseException as exc:  # noqa: BLE001 - the point is that nothing escapes
                errors.append(exc)

        thread = threading.Thread(target=emit)
        thread.start()
        thread.join()
        assert errors == []
    finally:
        logger.removeHandler(saved)
        sys.stderr = saved_stderr


def test_a_handler_bound_to_a_swapped_stdout_is_re_pointed() -> None:
    """hydra's console handler binds ``sys.stdout`` — resolved to the *live* attribute.

    ``dictConfig`` applies ``ext://sys.stdout`` on the first pipeline call, i.e. *after* the notebook
    detached, so this is the handler that carried the cell stream in production.  It has to move to
    the interpreter's own stdout — while ``sys.stdout`` itself is left alone, because the host renders
    cell output into it.
    """
    import io

    class CellStream(io.TextIOBase):
        def write(self, s: str) -> int:
            raise AssertionError("no cell is running")

    logger = logging.getLogger("mult.test.stdout_bound")
    saved_out, saved_err, saved_raise = sys.stdout, sys.stderr, logging.raiseExceptions
    try:
        sys.stdout = CellStream()  # the host's swap
        handler = logging.StreamHandler(sys.stdout)  # what `ext://sys.stdout` resolves to
        logger.addHandler(handler)
        log_stream.detach()
        assert handler.stream is sys.__stdout__, "a stdout-bound handler must leave the cell stream"
        assert sys.stdout is not sys.__stdout__, "detach() must not replace stdout: cells render into it"
    finally:
        logger.removeHandler(handler)
        handler.close()
        sys.stdout, sys.stderr, logging.raiseExceptions = saved_out, saved_err, saved_raise


def test_a_broken_stream_cannot_raise_out_of_the_logging_call() -> None:
    """The mechanism that killed the Run button: a *second* failure, inside the error path itself.

    marimo re-swaps ``sys.stdout``/``sys.stderr`` for every cell, so after the notebook detached, a
    record written through hydra's handler fails — and ``Handler.handleError`` then prints the
    traceback into the same broken stderr.  That second exception is what escaped ``emit``, and with
    it the Panel callback that logged.  ``logging.raiseExceptions = False`` is the invariant that ends
    it: the record is dropped, the callback survives.
    """
    import io

    class CellStream(io.TextIOBase):
        def write(self, s: str) -> int:
            raise AssertionError("no cell is running")

    logger = logging.getLogger("mult.test.broken_twice")
    saved_out, saved_err, saved_raise = sys.stdout, sys.stderr, logging.raiseExceptions
    try:
        log_stream.detach()  # the notebook cell: the invariant is installed here
        sys.stdout = sys.stderr = CellStream()  # …and the host re-swaps both for the next cell
        handler = logging.StreamHandler(sys.stdout)  # a handler born on the re-swapped stdout
        logger.addHandler(handler)
        try:
            logger.info("the write fails, and so would the error path")  # must not raise
        finally:
            logger.removeHandler(handler)
            handler.close()
    finally:
        sys.stdout, sys.stderr, logging.raiseExceptions = saved_out, saved_err, saved_raise


def test_the_renderer_is_the_vendored_marked_the_tk_doc_browser_serves(_panel) -> None:
    """Not a CDN and not a reimplementation: the same file ``tcm_gui/browser/server.py`` serves.

    The status line is Markdown, and marked.js is already a shipped dependency of this repo —
    a hand-written Python renderer would be a third grammar for the same job.
    """
    from tcm_gui.browser import server

    assert status_bar.marked_src().startswith(("/*", "/*!", "//", "var marked", "!function"))
    assert status_bar.marked_src() == (Path(server._VEND_DIR) / "marked" / "marked.min.js").read_text(
        encoding="utf-8"
    )


def test_the_line_carries_markdown_source_not_rendered_html() -> None:
    """Python escapes; the browser renders.  A ``<code>`` in the text must survive untouched."""
    status = status_bar.Status("Ready")
    status.set("see `input.path` for the **`_raw`** folder")
    assert "input.path" in status.html and "<code>" not in status.html


NODE_STUB = r"""
// The smallest DOM that can run the install script: class-matched nodes, a listener registry on
// `document.body`, and the template element Panel resolves `id="line"` to.
const listeners = {};
class El {
  constructor(cls, text) { this.classes = new Set(cls.split(" ").filter(Boolean));
    this._text = text || ""; this.innerHTML = text || ""; }
  get textContent() { return this._text; }
  set textContent(v) { this._text = v; this.innerHTML = v; }
  getAttribute(n) { return n === "class" ? [...this.classes].join(" ") : null; }
  // `key_at` falls back to `querySelector` for the `div.bk-btn-group` wrapper that takes the
  // pointer in a real browser.  The stub has no wrapper (the hint rides the node itself, so
  // `key_from` answers first), so "no wrapped control" is the truthful stub — without this
  // method the `mouseout` path raised `el.querySelector is not a function` in node.
  querySelector() { return null; }
}
const line = new El("mult-status", "IDLE");
const body = { addEventListener: (kind, fn) => { (listeners[kind] = listeners[kind] || []).push(fn); } };
globalThis.document = { body };
globalThis.window = globalThis;
globalThis.Element = El;
globalThis.console = console;

// Panel compiles a script as new Function("model","data","state","view","script","self", …)
// and pre-declares each template `id` as a bare identifier.  Reproduce exactly that, so a stub
// more generous than the runtime cannot green-light a bug the browser would hit.
const data = { text: "IDLE", help_json: JSON.stringify(hints), marked_src, hint_prefix };
const state = {};
// Panel resolves the template `id` *inside* the compiled wrapper and binds it as a local, so
// the element arrives as an extra positional argument — a global would not be in scope there.
const run = () => new Function("line", "model", "data", "state", "view", "script", "self",
    "'use strict';" + String.fromCharCode(10) + code)(line, {}, data, state, {}, () => {}, {});
run();

const target = new El(target_cls);
const fireOn = (el, kind, related) => (listeners[kind] || []).forEach((fn) =>
  fn({ target: el, composedPath: () => [el], relatedTarget: related === undefined ? null : related }));

fireOn(target, "mouseover");
const key_on_hover = window.__multHoverKey;   // the sender's signal, written before any paint
const on_hover = line.innerHTML;              // the receiver's: what the line actually shows
fireOn(target, "mouseout", null);             // the pointer left the hinted element entirely
const after_leave = line.innerHTML;
fireOn(target, "mouseover");                  // (the pointer came back and moved off again)
const other = new El(other_cls);
fireOn(target, "mouseout", other);            // crossing to another hinted control …
const across = line.innerHTML;                // … must not blank the line
fireOn(other, "mouseover");                   // and the arriving event replaces the text
const on_other = line.innerHTML;
console.log(JSON.stringify({ key_on_hover, on_hover, after_leave, across, on_other }));
"""


def _decls(hints: dict, target_cls: str, other_cls: str, marked: str) -> str:
    """The install script and its ``data`` fields, as the globals Panel's wrapper would supply."""
    payload = {
        "code": status_bar._INSTALL_JS,
        "hints": hints,
        "target_cls": target_cls,
        "other_cls": other_cls,
        "hint_prefix": status_bar.HINT_PREFIX,
        "marked_src": marked,
    }
    return "\n".join(f"const {k} = {json.dumps(v)};" for k, v in payload.items()) + "\n"


def _run_node(tmp_path, name: str, decls: str, tail: str = "") -> str:
    """Run *decls* + :data:`NODE_STUB` (and *tail*) in node; return its last stdout line."""
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:  # pragma: no cover - node is the developer's, not a runtime dependency
        pytest.skip("node is not on PATH")
    script = tmp_path / name
    script.write_text(decls + NODE_STUB + tail, encoding="utf-8")
    # check=False: node's stderr is the assertion message, not a traceback
    out = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=60, check=False)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip().splitlines()[-1]


def _hover(tmp_path, hints: dict, target_cls: str | None = None, other_cls: str = "bk-other") -> dict:
    """What the line showed for one hover sequence — see :data:`NODE_STUB` for the stub."""
    decls = _decls(
        hints,
        target_cls or f"{status_bar.HINT_PREFIX}run",
        other_cls,
        "var marked = { parse: (t) => 'RENDERED:' + t };",
    )
    return json.loads(_run_node(tmp_path, "hover.js", decls))


def test_the_hover_event_is_detected_on_the_control(tmp_path) -> None:
    """The pointer resolves to a hint key, whatever the line goes on to show.

    The sender's signal is written *before* any paint, so this passes even if the line never
    updates — which is what separates "never detected" from "did not repaint".
    """
    assert _hover(tmp_path, {"run": "Process the selected probes."})["key_on_hover"] == "run"


def test_the_line_receives_the_detected_hint(tmp_path) -> None:
    """The receiver half, alone: given the key, the line must show its hint."""
    seen = _hover(tmp_path, {"run": "Process the selected probes."})
    assert seen["on_hover"] == "RENDERED:Process the selected probes."


def test_leaving_the_control_restores_the_line(tmp_path) -> None:
    """`mouseout`'s target is the *leaving* element; the line goes back to the server's text."""
    assert _hover(tmp_path, {"run": "Process the selected probes."})["after_leave"] == "RENDERED:IDLE"


def test_an_unhinted_control_leaves_the_line_alone(tmp_path) -> None:
    assert _hover(tmp_path, {"run": "…"}, target_cls="bk-button")["on_hover"] == "RENDERED:IDLE"


def test_moving_between_two_hinted_controls_keeps_the_line(tmp_path) -> None:
    """Regression on hover→hover: the leaving event must not blank a hint that still applies."""
    seen = _hover(
        tmp_path,
        {"run": "Process the selected probes.", "other": "Something else."},
        other_cls=f"{status_bar.HINT_PREFIX}other",
    )
    assert seen["across"] == "RENDERED:Process the selected probes."  # not cleared in between
    assert seen["on_other"] == "RENDERED:Something else."  # and then replaced


def test_a_broken_marked_fallback_still_installs_the_listeners(tmp_path) -> None:
    """A renderer that cannot be built must not take the hover line down with it."""
    decls = _decls(
        {"run": "Hint."}, f"{status_bar.HINT_PREFIX}run", "bk-other", "throw new Error('blocked');"
    )  # a strict CSP refusing eval
    assert json.loads(_run_node(tmp_path, "broken.js", decls))["on_hover"] == "Hint."


# --- the regression this file exists to prevent -------------------------------------------
class TestTheScriptReachesTheBrowser:
    """marimo serialises the document once, in ``render_component``; only what is inside that
    snapshot can ever run in the browser.  Asserting the JS *text* proved nothing — a callback
    the browser never receives has perfectly correct source."""

    def test_the_listener_is_inside_marimos_own_snapshot(self, _panel) -> None:
        from marimo._plugins.ui._impl.from_panel import render_component

        _, docs, render = render_component(status_bar.StatusLine())
        blob = json.dumps(docs) + json.dumps(render)
        assert "document.body.addEventListener" in blob
        assert status_bar.HINT_PREFIX in blob

    def test_a_plain_pane_would_ship_nothing(self, _panel) -> None:
        """The contrast that makes the first test mean something."""
        import panel as pn
        from marimo._plugins.ui._impl.from_panel import render_component

        _, docs, render = render_component(pn.pane.HTML("x"))
        assert "document.body.addEventListener" not in json.dumps(docs) + json.dumps(render)

    def test_the_install_is_guarded_against_re_entry(self, _panel) -> None:
        """Panel re-renders the component; a second ``render`` must add no second listener."""
        assert status_bar._INSTALL_JS.count("state.installed") >= 2

    def test_a_second_invocation_installs_nothing(self, tmp_path) -> None:
        """The guard is load-bearing, not tidiness — this is what it prevents."""
        decls = _decls(
            {"run": "…"},
            f"{status_bar.HINT_PREFIX}run",
            "bk-other",
            "var marked = { parse: (t) => String(t) };",
        )
        counts = _run_node(
            tmp_path,
            "twice.js",
            decls,
            "run(); run();\n"
            "console.log(JSON.stringify(Object.keys(listeners)"
            ".map((k) => k + ':' + listeners[k].length)));\n",
        )
        assert json.loads(counts) == ["mouseover:1", "mouseout:1"]
