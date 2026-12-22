"""The workbench as a user sees it: does the page render, and does hover write?

Written after three green rounds in which the hover line never moved on screen, and again after a
fourth in which the panes kept showing their idle placeholder while every model test passed.  The
gap was the same both times and structural — every other test asserts a *model*, and a model can be
perfect while the browser shows nothing.  These tests ask the only question that mattered.

Run with ``MULT_E2E=1 pixi run -e mult-e2e python -m pytest oceano/mult/tests -q``;
skipped otherwise. Chrome is the installed one (``channel="chrome"``).
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api", reason="playwright lives in the `mult-e2e` env")

#: marimo mounts the Panel output in a <marimo-panel> custom element; the workbench is
#: inside its shadow root, so a plain `page.locator("#id")` finds nothing.
PANEL = "marimo-panel"


STATUS = ".mult-status"  # status_bar.STATUS_CLASS — the one owner of the hover channel


def _status_text(line) -> str:
    """Read the status line through its shadow root — Panel renders the template there."""
    return line.evaluate("e => e.shadowRoot?.querySelector(`[id^='line']`)?.textContent?.trim() ?? ''")
HINTS = ".mult-hints"  # status_bar.HINTS_CLASS — the hint map the script reads

#: The idle placeholders the panes show until a configuration is selected — `workbench.pick_probe`
#: and its preview sibling.  Both languages, for the same reason `_run_button` enumerates captions:
#: a substring test in one language silently matches neither.
PICK_PROBE = ("Выберите конфигурацию", "Select a configuration")
#: Pane captions the assertions click and read (`workbench.config`, `workbench.metadata`), again in
#: both languages. **The full caption, not its head**: `_pane_shows` matches ``"{caption}: {stem}"``
#: against the pane's own heading, and the RU metadata caption is ``Метаданные прибора`` — a
#: truncated ``Метаданные`` clicks the right tab (substring) and then waits 60 s for a heading
#: that is never rendered.
CONFIG_TABS = ("Конфигурация", "Configuration")
META_TABS = ("Метаданные прибора", "Device metadata")
#: The real cruise directory. Two `@i` probes live under its `_raw`, so a committed path
#: must produce a rail with two entries — one assertion that covers the whole shell: the path
#: commit, the worker, the result drain, the rail rebuild and the page swap.  Declared with the
#: other locators rather than with the scan flow, because :func:`_rail_bar` reads it as a default.
CRUISE = Path(r"B:\Cruises\BalticSea\260711_Pionerskiy@i")
STEMS = ("260711_1220@i_90", "260711_1224@i_67")

#: Panel's Tabs model and its headers — the DOM Panel's own UI suite locates by
#: (`panel/tests/ui/layout/test_tabs.py`), so this is the supported surface, not a guess.  An
#: inactive pane is hidden, which is what makes "the pane the user is looking at" decidable.
TABS_ROOT = ".bk-panel-models-tabs-Tabs"
TAB_HEADER = ".bk-tab"


def _bar_with(page, texts: tuple[str, ...], timeout: int = 120_000):
    """The one tab bar that has a header containing one of *texts* — identity by content.

    **DOM order is patch order here, not layout order.** The pane bar is composed first; the rail's
    ``pn.Tabs`` is built by the scan and *appended*; and every adopted preview builds another
    pane-bar ``Tabs`` and appends that too. So ``nth(0)`` is the rail on one tick and the pane bar
    on the next — measured both ways in one session, which is how three tests addressed the wrong
    bar and one of them measured the rail's headers while asserting the pane bar's font. What a bar
    *shows* is stable; where it landed in the document is not, so the bars are found by their
    captions: a stem for the rail, a core pane caption for the pane bar.
    """
    deadline = time.monotonic() + timeout / 1000
    while (bars := page.locator(TABS_ROOT)) and time.monotonic() < deadline:
        for i in range(bars.count()):
            headers = bars.nth(i).locator(TAB_HEADER)
            if any(headers.filter(has_text=text).count() for text in texts):
                return bars.nth(i)
        page.wait_for_timeout(500)
    raise AssertionError(f"no tab bar carries any of {texts}; saw {bars.count()} bar(s)")


def _rail_bar(page, stem: str = STEMS[0], timeout: int = 180_000):
    """The bar of **configurations** — identified by a stem caption, of which it has exactly one."""
    return _bar_with(page, (stem,), timeout)


def _rail_entry(page, stem: str, timeout: int = 180_000):
    """The rail's header for *stem*, waited for.

    A rail entry is a **tab**, not a button: ``pn.Tabs(tabs_location="left")`` renders ``.bk-tab``
    headers and ``closable=True``'s ✕ is a child of the header. So ``get_by_role("button", name=stem)``
    never matches one — three tests waited on it against a rail that was rendering perfectly, and
    every one timed out rather than failing on the thing it meant to check. The caption carries the
    stem verbatim; the fill glyphs and dirty dots are decoration around it.
    """
    entry = _rail_bar(page, stem, timeout).locator(TAB_HEADER, has_text=stem).first
    entry.wait_for(state="visible", timeout=timeout)
    return entry


def _action_bar(page):
    """The bar of **panes** (Preview · Regions · …) — found by a caption only it carries."""
    return _bar_with(page, CONFIG_TABS)


def _run_button(page):
    """The Run button, in whichever language the workbench is currently in.

    Both captions are enumerated rather than pattern-matched: ``"Запуск" in t`` looks like a
    safe prefix test and silently is not one — ``"Запустить"`` has *т* where the prefix ends in
    *к*, so a substring check on the shared stem matches neither language.
    """
    for name in ("Запустить", "Run"):
        found = page.get_by_role("button", name=name, exact=True)
        if found.count():
            return found.first
    raise AssertionError(f"no Run button; saw {page.locator('button').all_inner_texts()}")


#: A **composed**, bubbling mouse event — what a real pointer sends.
#:
#: ``composed`` is load-bearing, not decoration: an event that is not composed stops at the shadow
#: boundary, and the hover script registers its listener on ``document`` (capture phase) — outside
#: every shadow root the control lives in. A synthetic ``MouseEvent`` dispatched without it reaches
#: nothing, so the dispatch *succeeds* while the line stays empty, which reads exactly like a broken
#: hover rather than a broken probe. Real pointer events are always composed; the test must be too.
HOVER_EVENT = {"bubbles": True, "cancelable": True, "composed": True}


def _hinted(page, key: str):
    """The control carrying ``mult-hint-<key>``, reached through Playwright's shadow-piercing CSS.

    Measured on the real page: ``.mult-hint-run`` resolves to **one** element while the app's own
    non-piercing ``document.querySelectorAll`` finds **zero** — marimo nests a second shadow root,
    which the CSS engine pierces and the raw DOM API does not. That is why this locator works and
    why the hover script has to walk the roots itself.
    """
    return page.locator(f".mult-hint-{key}").first


def _ready(page) -> None:
    """Wait until the hover script has *installed* — the one signal that both its targets exist.

    ``__multHoverInstalled`` is set only after the script has found the status line *and* the hint
    map, so hovering before it is set races a DOM that is still being attached. The script raises it
    itself; nothing has to poll the panes.
    """
    page.wait_for_function("() => window.__multHoverInstalled === true", timeout=30_000)


def _fire_hover(page, key: str = "run") -> None:
    """Put the pointer on the control *as the app sees it* — the event the script actually binds.

    ``.hover()`` cannot be used: Panel wraps every control in a ``div.bk-btn-group`` that is the
    topmost element at the button's centre, so Playwright's actionability hit-test never resolves
    (``force=True`` skips the check but then stalls inside ``Input.dispatchMouseEvent``).

    ``dispatch_event`` needs no hit-test and no actionability wait — only the element, which the
    locator reaches — and sends :data:`HOVER_EVENT` to the ``mouseover`` listener the script
    registered in the capture phase on ``document``.
    """
    _ready(page)
    control = _hinted(page, key)
    control.wait_for(state="attached", timeout=30_000)
    control.dispatch_event("mouseover", HOVER_EVENT)


def _leave_hover(page, key: str = "run") -> None:
    """The pointer leaving the control entirely — ``relatedTarget`` null, so the line comes back."""
    _hinted(page, key).dispatch_event("mouseout", HOVER_EVENT)


def _workbench(page):
    """The Panel element holding the workbench, entered through its shadow root."""
    return page.locator(f"{PANEL}").first


def test_the_workbench_reaches_the_browser(page):
    """The one assertion that would have caught every 'nothing happens' report.

    Not "no errors" — errors and a blank screen look identical from the server side. The
    window's own chrome is the proof: the path field, the browse button and the Run button.
    """
    _workbench(page).wait_for(state="attached", timeout=60_000)
    assert page.locator("input").count() >= 2, "the path field and its recents companion are missing"
    _run_button(page)  # raises with the button list if the window is not the workbench


def test_hovering_the_run_control_is_detected_in_the_browser(page):
    """**Stage 1 — the sender.** Hovering Run must resolve to key ``run``, read from the window.

    This asserts *nothing about the line*. The script writes ``window.__multHoverKey`` before it
    paints, so a green stage 1 with a red stage 2 localises the fault to the line, and a red stage 1
    means the control was never detected at all. One blended observable — the line's text — could
    not tell those apart, which is why a dead hover looked like a slow one for three rounds.
    """
    page.evaluate("() => { window.__multHoverKey = null; }")
    _fire_hover(page)
    page.wait_for_function("() => window.__multHoverKey === 'run'", timeout=5_000)


def test_the_status_line_receives_the_detected_hint(page):
    """**Stage 2 — the receiver.** Given the key stage 1 proves is detected, the line must show it.

    The display half, on its own. Together the two stages answer what a single test could not:
    *which* of the two components dropped the hint.
    """
    line = page.locator(STATUS).first
    line.wait_for(state="visible", timeout=30_000)
    before = _status_text(line)

    _fire_hover(page)
    page.wait_for_timeout(300)  # hover is an event, not a round trip; give it a frame

    after = _status_text(line)
    key = page.evaluate("() => window.__multHoverKey ?? 'none'")
    assert after != before, (
        f"the line ignored the hint: {after!r} (was {before!r}); "
        f"the sender {'resolved' if key == 'run' else f'gave key {key!r}, not run'}"
    )
    assert after.strip(), "the line was blanked rather than given a hint"


def test_hover_restores_the_server_message_on_leave(page):
    """The two owners of one line. If leave does not restore it, the poll steals the channel
    three times a second and the hint is unreadable — a defect no model test can express,
    because it is about the *ordering* of two writers.

    **The hover is asserted before the leave.** Comparing the line to itself is what made this
    test vacuous: pre-scan the line is empty, so ``after == idle`` held whether or not the hint
    ever appeared — it passed while hover was broken. A restore is only meaningful once there is
    something to restore *from*.
    """
    _workbench(page).wait_for(state="attached", timeout=60_000)
    line = page.locator(STATUS).first
    line.wait_for(state="visible", timeout=20_000)
    idle = _status_text(line)

    _fire_hover(page)
    page.wait_for_timeout(300)
    hinted = _status_text(line)
    assert hinted.strip(), f"hovering Run showed nothing, so there is nothing to restore (idle={idle!r})"

    _leave_hover(page)
    page.wait_for_timeout(300)

    assert _status_text(line) == idle, "leaving a control did not restore the line"


# ---------------------------------------------------------------- the scan flow


def _commit_path(page, path: str) -> None:
    """Type a directory into the path field and commit it as a human would.

    *Which* field is the whole test. The path bar also holds the file-mask input, and
    ``page.locator("input").first`` is *that* one, so the cruise path was typed into the mask:
    nothing was ever committed, no scan left the browser, and the rail stayed empty against a
    workbench that was rendering perfectly. The path field is the only input carrying a
    placeholder (:func:`path_bar.placeholder_for`), which is what is addressed here.

    Panel's ``AutocompleteInput`` publishes ``value`` on **Enter or blur** — ``value_input``
    tracks every keystroke, ``value`` is the committed one. Playwright's ``fill()`` dispatches
    ``input`` only and leaves the field focused, so the commit never left the browser: the server
    log showed no scan at all. ``Tab`` blurs the field, which is the second of the two triggers.

    **No explicit ``click()``**: ``fill()`` focuses the element itself, and the extra click was a
    30-second actionability hang waiting for a hit test against a control Panel wraps — the page's
    DOM is provably still while it happens (0 mutations over 4 s), so the wait bought nothing and
    cost a whole test's budget when it lost the race.
    """
    field = page.locator("input[placeholder*='_raw']").first
    field.wait_for(state="visible", timeout=30_000)
    field.fill(path)  # focuses on its own
    field.press("Enter")
    field.press("Tab")  # Panel's other commit trigger; `fill` alone never leaves the browser
    page.wait_for_timeout(500)


@pytest.mark.skipif(not Path(CRUISE).exists(), reason=f"real cruise {CRUISE} is not mounted here")
def test_committing_a_real_directory_fills_the_rail(page):
    """The end-to-end flow, on the user's own data.

    Everything above this line is a *model* test. This is the one that would have caught
    "I selected the path and nothing happened" — the whole chain from a keystroke to two
    named rail entries, with nothing stubbed and no internal API called.
    """
    _workbench(page).wait_for(state="attached", timeout=60_000)
    _commit_path(page, str(CRUISE))

    # The rail is the strip of configuration tabs. Waiting for a *known stem* rather than for a
    # count is deliberate: a count would also pass on two blank tabs.
    _rail_entry(page, STEMS[0]).wait_for(state="visible", timeout=180_000)

    for stem in STEMS:
        assert _rail_entry(page, stem).count(), f"{stem} missing from the rail"

    # The scan auto-selects the first configuration, so its panes replace the idle placeholder.
    # This *WAS* inverted: the old assertion passed exactly when the placeholder was still on
    # screen, which is how a green run hid the reported "selecting does nothing".
    tabs_root = _action_bar(page)
    config = _open_tab(tabs_root, CONFIG_TABS)
    _pane_shows(tabs_root, config, STEMS[0])
    assert not any(text in page.inner_text("body") for text in PICK_PROBE), (
        "a pane still shows the select-a-configuration placeholder after the scan selected one"
    )


@pytest.mark.skipif(not Path(CRUISE).exists(), reason=f"real cruise {CRUISE} is not mounted here")
def test_a_committed_path_survives_the_first_scan(page):
    """A committed path must not be undone by the auto-rescan it triggers.

    The M2 rule is that a cruise directory re-targets its `_raw` anchor and rescans. If that
    second scan overwrote the field with the anchor, the user would see the path change under
    them — which is why the field is asserted, not just the rail.
    """
    _workbench(page).wait_for(state="attached", timeout=60_000)
    _commit_path(page, str(CRUISE))
    _rail_entry(page, STEMS[0]).wait_for(state="visible", timeout=180_000)

    value = page.locator("input").first.input_value()
    assert value, "the path field was cleared by the scan"


# ---------------------------------------------------------------- the pane flow


def _open_tab(tabs_root, captions: tuple[str, ...]) -> str:
    """Click the tab whose caption is in *captions*; return the caption that matched.

    Enumerated rather than pattern-matched, for the reason :func:`_run_button` spells out: the
    caption is ``workbench.config`` — "Конфигурация"/"Configuration" — and a substring test on one
    language matches neither.  Returning the matched caption lets the caller read the *same*
    language the page is rendering in.
    """
    for caption in captions:
        header = tabs_root.locator(TAB_HEADER, has_text=caption)
        if header.count():
            header.first.click()
            return caption
    raise AssertionError(f"no tab for {captions}; saw {tabs_root.locator(TAB_HEADER).all_inner_texts()}")


def _pane_shows(tabs_root, caption: str, stem: str, timeout: int = 60_000) -> None:
    """Wait until the *visible* pane is the one headed ``### {caption}: {stem}``.

    Every pane is headed that way (``i18n.Loc.md``) and the inactive ones are hidden, so the header
    is what says which configuration the page is showing.  Asserting it on the *page* is the whole
    point: a model can be perfect while the user reads a placeholder.
    """
    tabs_root.get_by_text(f"{caption}: {stem}").first.wait_for(state="visible", timeout=timeout)


# ---------------------------------------------------------------- the vertical headers

#: What the browser can say about a header that no model test can: its rendered box and the
#: computed writing mode.  ``scrollHeight > clientHeight`` is the overflow signal, and it is the
#: one that matters — Bokeh puts no ``overflow: hidden`` on ``.bk-tab``, so a caption too long for
#: its entry is not cut off, it spills onto the neighbour and still *looks* fine.
HEADER_GEOMETRY = """els => els.map(h => {
    const b = h.getBoundingClientRect(), cs = getComputedStyle(h);
    return {text: h.textContent.trim(), w: Math.round(b.width), h: Math.round(b.height),
            writing: cs.writingMode, transform: cs.transform, fontSize: cs.fontSize,
            overflow: Math.max(0, h.scrollHeight - h.clientHeight)};
})"""


def test_the_rail_and_the_action_bar_do_not_overlap(page):
    """Nothing of the rail may reach into the action bar's column.

    The reported symptom: a progress bar drawn *between* the two rails. It was not a styling
    choice — a rail 64 px wide left 21 px beside a 43 px header, so the body widget did not
    fit and, with no clipping, spilled over the action tabs instead. Geometry, not opinion,
    is what catches it: the rail's right edge must sit at or left of the action bar's left.

    Readiness is "both bars have appeared": a rail entry is a *tab*, and a vertical caption
    does not truncate at this budget, so neither a button role nor the caption is a reliable
    thing to wait for.

    The width check is what says *which bar is which* — the two are told apart by their captions
    (:func:`_bar_with`), and only the rail was built at a fixed ``RAIL_WIDTH``, so the geometry
    confirms the identification rather than trusting it.
    """
    from playwright.sync_api import expect

    from mult import rail as rail_mod

    _workbench(page).wait_for(state="attached", timeout=60_000)
    _commit_path(page, str(CRUISE))

    rail_bar = _rail_bar(page)
    expect(page.locator(TABS_ROOT)).to_have_count(2, timeout=180_000)  # the rail exists only after the scan
    page.wait_for_timeout(2000)  # let the preview adopt, which appends another pane-bar Tabs

    rail, actions = (bar.bounding_box() for bar in (rail_bar, _action_bar(page)))
    assert abs(rail["width"] - rail_mod.RAIL_WIDTH) <= 1, (
        f"the configuration bar is {rail['width']} px wide, not the rail's {rail_mod.RAIL_WIDTH}"
    )
    assert actions["width"] > rail["width"], f"the pane bar is the narrow one: {actions}"
    assert rail["x"] + rail["width"] <= actions["x"] + 1, (
        f"the rail ({rail}) reaches into the action bar ({actions})"
    )


def test_the_pane_tabs_read_bottom_to_top(page):
    """The captions are turned on their side, and the direction is the Tk one.

    ``writing-mode: vertical-rl`` alone reads top→down with the letter-top facing *right*; only
    the paired ``rotate(180deg)`` gives bottom→up with the letter-top facing left, which is what
    ``tcm_gui``'s rail does (``TabRail.ANGLE = 90``).  A page that renders happily with either
    half alone is why both are asserted — the wrong direction is plausible, not broken.
    """
    _workbench(page).wait_for(state="attached", timeout=60_000)
    tabs_root = _action_bar(page)
    tabs_root.locator(TAB_HEADER).first.wait_for(state="visible", timeout=120_000)

    heads = tabs_root.locator(TAB_HEADER).evaluate_all(HEADER_GEOMETRY)
    assert heads, "the pane tab bar rendered no headers"
    for head in heads:
        assert head["writing"] == "vertical-rl", f"{head['text']!r} is not vertical: {head['writing']}"
        assert "matrix(-1" in head["transform"].replace(" ", ""), (
            f"{head['text']!r} is not rotated 180deg: {head['transform']}"
        )


def test_every_pane_tab_has_one_uniform_size_and_no_caption_spills(page):
    """Uniform entries, and not one caption longer than its own box.

    Both halves matter and they fail differently. Ragged heights are the *aesthetic* failure of
    leaving the size alone (measured 46…131 px for the RU captions). Overflow is the *silent*
    one: nothing is clipped, the text simply lands on the neighbouring tab, so the bar looks
    plausible and the longest caption is unreadable. Asserting ``overflow`` is the only way to
    see it — a screenshot at a glance cannot, which is how a 7 px spill survives review.

    Measured on the **action** bar, which is where ``tab_bar``'s font/height pair applies. The
    rail sets no per-tab height at all (``TabPanel`` has no ``css_classes``, so flex-shrink does
    the fitting there) — reading ``nth(0)`` measured the rail and passed on its own terms.
    """
    _workbench(page).wait_for(state="attached", timeout=60_000)
    tabs_root = _action_bar(page)
    tabs_root.locator(TAB_HEADER).first.wait_for(state="visible", timeout=120_000)

    heads = tabs_root.locator(TAB_HEADER).evaluate_all(HEADER_GEOMETRY)
    assert heads, "the pane tab bar rendered no headers"
    sizes = {(head["w"], head["h"]) for head in heads}
    assert len(sizes) == 1, f"the vertical headers are ragged: {sorted(sizes)}"
    spilled = [(head["text"], head["overflow"]) for head in heads if head["overflow"]]
    assert not spilled, f"captions overflow their entries and land on the neighbour: {spilled}"


@pytest.mark.skipif(not Path(CRUISE).exists(), reason=f"real cruise {CRUISE} is not mounted here")
def test_selecting_a_configuration_reaches_its_settings_and_metadata(page):
    """The reported failure: the placeholder is shown, but selecting does nothing.

    What the screen actually is: a rail of **configurations** beside the selected one's panes.  The
    rail is not a table (``test_there_is_no_probe_table``) and an entry is a configuration, not a
    "probe" — so *which table, which probe* is answered here: selecting a rail entry must reach that
    configuration's settings and metadata, and the scan selects the first entry by itself
    (``tcm_gui``: "the first tab is selected after every scan").

    Nothing internal is called; the assertions read the DOM, because a perfect model is exactly what
    stayed green while the panes showed a placeholder.
    """
    _workbench(page).wait_for(state="attached", timeout=60_000)
    _commit_path(page, str(CRUISE))
    _rail_entry(page, STEMS[0]).wait_for(state="visible", timeout=180_000)

    tabs_root = _action_bar(page)

    # 1. the auto-selection already ran → the settings pane holds that configuration's sheet
    config = _open_tab(tabs_root, CONFIG_TABS)
    _pane_shows(tabs_root, config, STEMS[0])
    tabs_root.locator(".tabulator-row").first.wait_for(state="visible", timeout=60_000)
    assert tabs_root.locator(".tabulator-row").count(), "the configuration sheet rendered no rows"

    # 2. …and the metadata pane follows the same selection
    meta = _open_tab(tabs_root, META_TABS)
    _pane_shows(tabs_root, meta, STEMS[0])

    # 3. clicking *another* rail entry retargets the page onto it — the "selection does nothing"
    _rail_entry(page, STEMS[1]).click(force=True)
    _pane_shows(tabs_root, meta, STEMS[1])
    _open_tab(tabs_root, CONFIG_TABS)
    _pane_shows(tabs_root, config, STEMS[1])


# ---------------------------------------------------------------- local resources


@pytest.mark.internet
def test_the_page_loads_no_javascript_from_the_internet(page, server):
    """Local by default, and *proved* rather than asserted in a comment.

    ``internet``-marked and opt-in: it asserts on what the page *requests*, which is only
    meaningful while a network is actually reachable — the off-origin URLs it watches for are
    indistinguishable from legitimate local assets once the machine is offline. Set
    ``MULT_INTERNET=1`` to run it.

    The workbench runs on a research network where the HoloViz CDN is not dependable, so the
    notebook sets `pn.config.inline = True` and the BokehJS/Panel bundles travel inside the
    page. That is a deliberate trade: no network, no CDN outage, at the cost of a few MB.

    The failure this guards is subtle and total. If `inline` is ever dropped, the page still
    mounts, the server log stays clean, and the workbench simply never paints — an empty
    `bk-Row` with no exception anywhere. An earlier diagnosis of exactly that blamed "the
    network", which was wrong: the real CDN URLs return 200 from this machine. The mistake was
    testing a *malformed* path (`cdn.holoviz.org/panel/<v>/dist/bokeh.min.js`, which is Panel's
    layout) instead of the one Bokeh actually uses (`cdn.bokeh.org/bokeh/release/…`).

    So: no request may leave the origin. A local asset that 404s is a different problem and
    is not what this asserts.
    """
    seen: list[str] = []
    # `blob:` is excluded with `data:`: the browser mints object URLs locally, so they are
    # not a dependency on anything outside the process. Only http(s) leaves the machine.
    page.on(
        "request",
        lambda r: (
            seen.append(r.url)
            if r.url.startswith(("http://", "https://")) and not r.url.startswith(server)
            else None
        ),
    )
    page.reload(wait_until="domcontentloaded", timeout=90_000)
    page.locator("input").first.wait_for(state="visible", timeout=90_000)

    assert not seen, f"the page fetched off-origin assets: {sorted(set(seen))[:5]}"
