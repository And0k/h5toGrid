"""App composition: one Panel object, served by marimo.

The composition is verified by inspecting the composed tree and the module's own source — the
things a browser would otherwise be needed for. No server is started.
"""

from __future__ import annotations

import pathlib

import pytest

pytest.importorskip("panel", reason="panel is not in this environment")

from mult import app as app_mod


def test_there_is_exactly_one_host() -> None:
    """marimo replaced the FastAPI + ``add_application`` host; it must not creep back.

    A second host is not a fallback, it is a second code path: every change to a pane would
    have to be verified against two runtimes, and only one of them gets a browser. The
    dependency it needed is gone from ``pyproject.toml`` too, so this is asserted on both.
    """
    for gone in ("create_app", "SessionExpiryMiddleware", "LazyExplore", "explore_notebook", "app"):
        assert not hasattr(app_mod, gone), f"mult.app.{gone} is back — there is one host now"
    assert "bokeh-fastapi" not in _mult_pyproject(), "the removed host's dependency is still declared"


def _mult_pyproject() -> str:
    """This project's declared dependencies, as text."""
    return pathlib.Path(__file__).resolve().parents[1].joinpath("pyproject.toml").read_text(encoding="utf-8")


def test_workbench_builds_without_data() -> None:
    """The shell must compose before any data path is chosen — no scanning at import."""
    assert app_mod.build_workbench() is not None


def test_workbench_uses_the_registry_not_a_hardcoded_instrument() -> None:
    """Adding an instrument must not require touching the app."""
    import inspect

    source = inspect.getsource(app_mod)
    assert "registry.available()" in source or "registry.load(" in source


def test_run_goes_through_the_pre_write_before_submit() -> None:
    """A direct ``start_run`` would silently drop every pane edit — the worker reads YAML."""
    import inspect

    source = inspect.getsource(app_mod)
    assert "run_lifecycle.pre_run(" in source
    assert source.index("run_lifecycle.pre_run(") < source.index("views.start_run(")


def test_post_run_result_is_reloaded_from_disk() -> None:
    """Without the reload, a consumed one-shot trigger stays on screen forever."""
    import inspect

    assert 'kind == "run_ok"' in inspect.getsource(app_mod)


def test_the_sheet_feeds_the_run_gate_with_its_triggers() -> None:
    """An incomplete trigger must reach ``pre_run`` — the gate's producer is the sheet."""
    import inspect

    source = inspect.getsource(app_mod)
    assert "calib_state.states(calib_state.read_triggers(" in source
    assert "trigger_states" in source


def test_the_progress_bank_is_started_before_the_run_and_cleared_by_a_scan() -> None:
    """Without ``run_start`` no row ever leaves ``pending``; without ``clear`` a stale
    done-bank paints every row 100 % before the next Run (Tk's ``ProgressBank.clear``)."""
    import inspect

    source = inspect.getsource(app_mod)
    assert source.index("progress_bank.run_start(") < source.index("views.start_run(")
    assert "progress_bank.clear()" in source


def test_the_session_tick_is_what_paints_progress() -> None:
    """``refresh_progress`` existing but never being called is the frozen-bars bug."""
    import inspect

    source = inspect.getsource(app_mod)
    assert "views.poll_session(" in source
    assert "tabs.progress_moved(" in source


def _walk(obj) -> list:
    """Every object under *obj*, depth first — the pane is a tree, not a list."""
    out = [obj]
    for child in getattr(obj, "objects", []) or []:
        out.extend(_walk(child))
    return out


def test_clicking_scan_reads_the_directory_field_by_name(monkeypatch) -> None:
    """The one test that clicks Scan on the composed pane.

    ``build_path_bar`` gained a second row, so ``bar[0]`` became the *Row* and both Scan
    and Run raised ``AttributeError: 'Row' object has no attribute 'value'`` — invisible
    to every construction test, because nothing clicked a button. The host must read the
    named field.
    """
    import panel as pn

    from mult import i18n
    from mult.shell import Shell

    loc = i18n.detect()
    seen: dict = {}
    monkeypatch.setattr(Shell, "submit", lambda self, fun, *a, **kw: seen.update(path=a[0]))

    everything = _walk(app_mod.build_workbench())
    directory = next(
        w
        for w in everything
        # the directory field *is* the history dropdown: an AutocompleteInput, not a TextInput
        if isinstance(w, pn.widgets.AutocompleteInput) and w.label == i18n.label(loc, "workbench.directory")
    )
    # Enter in the field is the single commit path — the Scan button beside it was the
    # reported duplicate control, and the dialog's ✔ Pick and a recents pick share it.
    directory.value = "D:/data/_raw"
    assert seen["path"] == "D:/data/_raw"


def test_empty_panes_render_a_hint_not_an_empty_rectangle() -> None:
    """An empty ``Column`` is a Bokeh W-1002 warning *and* a blank box on screen.

    Read from the published mapping rather than by walking a layout tree for a ``pn.Tabs`` that no
    longer exists. Every container must hold *something*; the idle ones hold the hint, and
    ``calibration`` holds its pane — it is the one core pane with no placeholder, because
    ``calib_pane`` draws its own "no window yet" state.
    """
    import panel as pn

    app_mod.build_workbench()
    panes = app_mod.panes()
    assert panes, "no pane published — the notebook's pane cells would all fail"
    for name, container in panes.items():
        assert container.objects, f"{name} has no children — it renders empty and logs W-1002"
    hinted = {
        name for name, c in panes.items() if isinstance(getattr(c, "objects", [None])[0], pn.pane.Markdown)
    }
    assert "calibration" not in hinted, "calibration draws its own idle state, not the hint"
    assert set(CORE_PANES) - {"calibration"} <= hinted, f"no idle hint on {sorted(hinted)}"


def test_launcher_passes_host_port_and_mode_to_the_notebook(monkeypatch) -> None:
    """``--host/--port/--edit`` must reach ``serve_marimo`` — the only host there is."""
    from mult import __main__ as launcher

    notebook = launcher.workbench_notebook()
    seen = {}
    monkeypatch.setattr(launcher, "workbench_notebook", lambda: notebook)
    monkeypatch.setattr(
        launcher,
        "serve_marimo",
        lambda nb, host, port, edit: seen.update(nb=nb, host=host, port=port, edit=edit),
    )
    assert launcher.main(["--host", "0.0.0.0", "--port", "8080", "--edit"]) == 0
    assert seen == {"nb": notebook, "host": "0.0.0.0", "port": 8080, "edit": True}


def test_the_session_tick_drains_the_log_pane_and_clear_empties_it(monkeypatch) -> None:
    """The pane the app composes must actually receive records — it did not before M10."""
    import logging

    import panel as pn

    from mult import i18n
    from mult import views as views_mod

    captured: dict = {}
    monkeypatch.setattr(views_mod, "poll_session", lambda *a, **kw: captured.update(kw))
    everything = _walk(app_mod.build_workbench())
    log_pane = next(w for w in everything if isinstance(w, pn.pane.HTML) and "monospace" in str(w.styles))
    clear = next(
        w
        for w in everything
        if isinstance(w, pn.widgets.Button) and w.label == i18n.label(i18n.detect(), "workbench.clear_log")
    )
    logging.getLogger("mult.test.app").warning("tick me")  # the bridge is installed at build time
    captured["on_log"]()
    assert "tick me" in log_pane.object
    clear.clicks += 1
    assert log_pane.object == ""


def test_status_line_starts_at_the_default() -> None:
    """Tk's ``status.default`` reused, so the line localizes with the rest of the chrome."""
    import panel as pn

    from mult import i18n, status_bar

    default = i18n.label(i18n.detect(), "status.default")
    assert any(
        isinstance(w, status_bar.StatusLine) and default in w.text for w in _walk(app_mod.build_workbench())
    )


def test_the_off_thread_preview_is_wired_end_to_end() -> None:
    """One session, one tick hook, one adoption — pinned, not left to review.

    Every part here is a silent failure if it goes missing: a pane that forgets to
    bump the generation leaves a stale plot with no error, and a tick that stops
    pumping leaves a pending preview that simply never runs.  So this asserts the
    real call sites; the pump/adopt *behaviour* is covered in ``test_lab.py``
    against a real raw file, which a source assertion cannot do.
    """
    import inspect

    from mult import views as views_mod

    src = inspect.getsource(app_mod.build_workbench)
    assert "lab.LabSession()" in src, "one session per workbench"
    assert "on_tick=_on_tick" in src, "the existing tick must pump the pending request"
    assert "lab.pump(shell, session)" in src
    assert "session.adopt(gen, res)" in src, "results must be generation-checked"
    assert "session.ds_raw = res.ds_raw" in src, "the adopted result carries the window"
    assert src.count("session.clear()") >= 2, "a rescan and a probe change both drop it"
    # the hook lives on the existing tick, so a second timer was not introduced
    assert "on_tick" in inspect.signature(views_mod.session_tick).parameters


def test_the_regions_pane_is_built_once_and_feeds_the_preview() -> None:
    """One builder per probe, one route from a drawn region to a new preview.

    Rebuilding the selector per preview would re-register three CDS watchers on the
    same ``Regions``, so a single drag would fire N callbacks and N previews — a
    failure that would read as "the lab feels laggy" and be blamed on the plot.
    """
    import inspect

    src = inspect.getsource(app_mod.build_workbench)
    assert "selector.build_selector(" in src, "the tested builder is used as-is"
    assert "on_change=lambda _rows: _preview_now()" in src, "a drawn region is an edit"
    assert "if stem in selectors:" in src, "built once, then only swapped back in"
    assert "selector.set_extent(" in src, "the axis follows the newly loaded window"
    assert "selectors.clear()" in src, "a rescan invalidates the cached panes"


def test_the_filter_pane_writes_the_config_the_sheet_already_renders() -> None:
    """One home for a threshold: the config, not a second store beside it.

    The pane persisting itself would be a second write path over the same keys as
    the Run pre-write, and the sheet would keep showing the value the user just
    changed somewhere else.
    """
    import inspect

    src = inspect.getsource(app_mod.build_workbench)
    assert "filter_panel.build_filter_pane(" in src
    assert 'cfg["filter"] = fragment' in src, "the widget value lands in the config"
    body = src.split("def _on_filter")[1].split("\n    def ")[0]  # the closure, not a magic slice
    assert "_sheet_edited(" in body, "same path as any other edit"
    assert "update_run_yaml" not in body, "the pre-write already persists the config"
    # the preview is reached *through* _sheet_edited, not duplicated here — which is
    # the point: one edit path, so a filter cannot behave differently from a field.
    sheet_edit = src.split("def _sheet_edited")[1].split("\n    def ")[0]
    assert "_preview_now()" in sheet_edit


def test_changing_the_instrument_keeps_the_core_panes() -> None:
    """Both shipped instruments return no views, so the core set must not shrink."""
    import panel as pn

    from mult import i18n

    pane = app_mod.build_workbench()
    picker = next(
        w
        for w in _walk(pane)
        if isinstance(w, pn.widgets.Select) and w.label == i18n.label(i18n.detect(), "workbench.instrument")
    )
    before = set(app_mod.panes())
    for name in picker.options:  # every registered instrument, whatever it returns
        picker.value = name
        assert set(app_mod.panes()) == before, f"the core panes changed under {name}"


def _nested_src(source: str, name: str) -> str:
    """The source of one nested ``def name`` inside *source*, found by parsing.

    Splitting the text on ``def name`` and stopping at the next ``    def `` looks
    equivalent and is not: a comment or a bare statement between the two defs silently
    widens the slice to the rest of the enclosing function, and the test then fails on
    prose that has nothing to do with what it meant to check.
    """
    import ast
    import textwrap

    tree = ast.parse(textwrap.dedent(source))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(textwrap.dedent(source), node) or ""
    raise AssertionError(f"no nested def {name}")


#: The core panes, by the name the workbench publishes them under. Was ``tab_bar.SHARED``, which
#: went with the tab bar: the set is now the *extension point's* contract rather than a bar's.
CORE_PANES = ("preview", "regions", "filters", "calibration", "config", "metadata", "stages")


def test_the_panes_come_from_the_registry_and_never_name_an_instrument() -> None:
    """The extension point, asserted: a plugin adds panes without an app edit.

    A hardcoded instrument name here would be exactly the shell edit the registry
    exists to make unnecessary, and it would stay invisible until someone wrote a
    second instrument.
    """
    import inspect

    src = inspect.getsource(app_mod.build_workbench)
    # The body of exactly one nested def, found by parsing rather than by splitting on
    # text: a comment between the defs would otherwise widen this to the whole tail.
    rebuild = _nested_src(src, "_rebuild_panes")
    assert "registry.load(picker.value)" in rebuild, "the picker decides the instrument"
    assert ".views(ds)" in rebuild, "the instrument answers with its own panes"
    assert "_PANES.update(lab_panes)" in rebuild, "published, not laid out"
    assert "tcm" not in rebuild and "ctd" not in rebuild, "no instrument name in the shell"
    assert "pn.Tabs(" not in rebuild, "no tab bar is composed here — each pane has its own cell"
    # every core pane the notebook's pane cells ask for is composed here, by that exact name
    assert all('"' + name + '":' in src for name in CORE_PANES)


def test_every_core_pane_is_published_for_its_own_cell() -> None:
    """Each pane cell calls ``pane(name)``, so a name a cell asks for must exist.

    The split moved the failure: a missing pane used to be a tab bar that silently rendered one
    pane fewer, and it is now a cell that raises on a name the shell never published. Asserted
    against the *built* workbench, which is also what proves publication happens at compose.
    """
    published = set(app_mod.panes())
    assert set(CORE_PANES) <= published, f"not published: {sorted(set(CORE_PANES) - published)}"
    for name in CORE_PANES:
        assert app_mod.pane(name) is app_mod.panes()[name], f"{name} is rebuilt per lookup"


def test_a_cruise_directory_with_one_anchor_is_rescanned_without_asking() -> None:
    """A single ``_raw`` under a cruise folder is not a choice — Tk's ``_on_scan_list``
    auto-picks it and rescans.  Without this the workbench showed a picker with one option
    over an empty table, which is the reported *0 rows* for the Pionerskiy cruise."""
    import inspect

    src = inspect.getsource(app_mod.build_workbench)
    branch = src.split("isinstance(payload, ScanList)")[1].split("elif kind ==")[0]
    assert "len(payload.anchors) == 1" in branch, "a single anchor must be auto-picked"
    assert "_scan(only)" in branch, "and the rescan must actually happen"
    assert ", True" in branch, "more than one anchor keeps the picker"


def test_the_calibration_pane_is_a_core_tab_and_its_fit_is_off_thread() -> None:
    """I1's load-bearing claims, at the call site rather than inside the module.

    20 s at the point budget: a fit on Panel's event loop would freeze the whole
    workbench, so the shell must submit it to the shared worker under its own tag
    and pump it from the one 300 ms tick.
    """
    import inspect

    from mult import calib_pane, lab

    src = inspect.getsource(app_mod.build_workbench)
    on_result = src.split("def _on_result")[1].split("\n    def ")[0]
    on_tick = src.split("def _on_tick")[1].split("\n    def ")[0]

    assert "calib_pane.adopt_fit(" in on_result, "a fit result must pass the staleness gate"
    assert "calib_pane.FIT_TAG" in on_result, "the fit has its own tag, not the preview's"
    assert "calib_pane.pump_fit(" in on_tick, "the pending fit is picked up by the one tick"
    assert calib_pane.FIT_TAG != lab.PREVIEW_TAG, "the tags must not collide"
    assert calib_pane.SCATTER_MAX < 10**5, "the drawn cloud is capped; the fit is not"


def test_the_bridge_is_re_asserted_before_the_log_is_drained() -> None:
    """A pipeline call replaces ``root.handlers`` — hydra's ``dictConfig`` is non-incremental.

    Asserted at the call site, and *before the drain* rather than merely "somewhere on the tick":
    ``session_tick`` runs ``on_log`` before ``on_tick``, so a re-assert in the latter restores the
    handler one tick too late to catch the records that were already lost.  The scan appeared to
    work (its records predate the swap) while a Run came up blank — the pane that stops updating
    looks exactly like a pipeline that stopped logging.
    """
    import inspect

    src = inspect.getsource(app_mod.build_workbench)
    on_log = src.split("def _on_log")[1].split("\n    def ")[0]
    assert on_log.index("views.install_log_bridge(shell)") < on_log.index("drain_records"), (
        "the bridge must be re-asserted before the drain, or the run's records are already gone"
    )


def test_a_run_record_reaches_the_pane_after_the_handler_swap(monkeypatch) -> None:
    """The lost-run regression, executed against the real job lifecycle.

    A pipeline call replaces ``root.handlers`` wholesale (hydra's non-incremental ``dictConfig``),
    and the *next* job is where the loss became visible: its records went to the console and the
    in-page log pane came up blank, while the scan before it — whose records predate the swap —
    looked fine.  So the sequence here is the one the shell really runs: compose → swap (a pipeline
    call) → ``setup_job`` (the job begins) → record → the workbench's own ``on_log`` drain.

    Two defects make this fail, and neither is visible to a model-level test: the bridge was never
    recorded on ``rt.queue_handler`` (so ``setup_job``'s re-attach read ``None`` and did nothing),
    and it was left at the root's WARNING level (so INFO records were dropped anyway).
    """
    import logging

    import panel as pn

    from mult import shell as shell_mod
    from mult import views as views_mod

    captured: dict = {}
    monkeypatch.setattr(views_mod, "poll_session", lambda *a, **kw: captured.update(kw))
    # The workbench's own shell, not a fresh one: the bridge is bound to *its* queue, and a second
    # Shell would hand the test a queue the composed pane never drains.
    shell_ = {}
    real_bridge = views_mod.install_log_bridge

    def _spy(s, *a, **kw):
        shell_.setdefault("s", s)
        return real_bridge(s, *a, **kw)

    monkeypatch.setattr(views_mod, "install_log_bridge", _spy)
    everything = _walk(app_mod.build_workbench())
    log_pane = next(w for w in everything if isinstance(w, pn.pane.HTML) and "monospace" in str(w.styles))
    monkeypatch.setattr(views_mod, "install_log_bridge", real_bridge)

    root = logging.getLogger()
    saved = root.handlers[:]
    try:
        root.handlers = [logging.StreamHandler()]  # a pipeline call: the bridge is gone
        shell_mod.setup_job(shell_["s"].rt)  # the job begins — this is where the bridge must come back
        logging.getLogger("tcm.test").info("mid-run record")  # INFO: dropped unless the level is DEBUG
        captured["on_log"]()
        assert "mid-run record" in log_pane.object, (
            "a run's records never reached the log pane: the bridge was not re-attached, "
            "not recorded on rt.queue_handler, or left above DEBUG"
        )
    finally:
        root.handlers = saved


def test_the_bridge_is_recorded_on_the_runtime_and_logged_at_debug() -> None:
    """The two properties :func:`setup_job` and the pane depend on, asserted where they are set."""
    import logging

    from mult import views as views_mod
    from mult.shell import Shell

    shell_ = Shell()
    handler = views_mod.install_log_bridge(shell_)
    assert shell_.rt.queue_handler is handler, (
        "setup_job re-attaches rt.queue_handler; an unset attribute makes that a silent no-op"
    )
    assert handler.level == logging.DEBUG, (
        f"the pane shows the whole log, but the bridge was installed at {logging.getLevelName(handler.level)}"
    )


# ── M11.1: an aged session token was a panel-host defect, and the host is gone ──

# The `SessionExpiryMiddleware`, the `/session-expired` notice page and the injected
# `SESSION_EXPIRED_JS` WebSocket wrapper all existed for `bokeh_fastapi`, which mints a 300 s
# token and raises a bare `RuntimeError` on an aged one. marimo has no session token, so the
# whole class of problem went with the host. `test_there_is_exactly_one_host` is what now
# guards it — a test per symptom would have described code that no longer exists.


# ── one failure, one place ──


def test_a_failed_job_is_reported_once_in_the_status_line_and_nowhere_else() -> None:
    import inspect

    """The reported session logged the same message three times.

    `_run_job` logs it, `_on_result` logged it again, and the preview pane *and* the
    calibration pane both rendered it.  A scan failure is also not a preview failure, so
    putting it in the preview plot was misleading as well as noisy.  The log is history and
    the status line is the current state: one of each, from one decision point.
    """
    src = inspect.getsource(app_mod.build_workbench)
    branch = src.split('kind == "job_error"')[1].split("else:")[0]
    assert "lf.error(" not in branch, "_on_result must not re-log what _run_job logged"
    assert "show_error" not in branch, "a scan failure is not a preview or a fit failure"
    assert branch.count("_set_status(") == 1, "the status line is the one place it is shown"


# ── the path field, with a realistic value ──


def test_scan_sends_exactly_what_was_typed_in_the_directory_field() -> None:
    """The reported failure: a real cruise path was typed, and the pipeline was handed the
    **code project** instead.

    `pn.widgets.TextInput` commits `value` only on Enter/blur, so clicking Scan right
    after typing read an empty value, `processing.run` fell back to `./`, and
    `tcm.cli` rejected the working directory. Every host action now reads
    `bar.effective()`; this is the field test that pins it, with a realistic value.
    """
    import panel as pn

    from mult import i18n
    from mult import shell as shell_mod

    DATA = r"B:\Cruises\BalticSea\260711_Pionerskiy@i"
    # Labels come from i18n, never from literals: this machine runs a Russian locale, and a
    # test that hardcodes "Directory" passes in English and fails in the user's hands.
    loc = i18n.detect()
    pane = app_mod.build_workbench()
    text = next(
        w
        for w in _walk(pane)
        # the directory field *is* the history dropdown: an AutocompleteInput, not a TextInput
        if isinstance(w, pn.widgets.AutocompleteInput) and w.label == i18n.label(loc, "workbench.directory")
    )

    text.value_input = DATA  # typed, not yet committed
    assert text.value == "", "precondition: Panel has not committed the field yet"

    seen: list[str] = []
    original = shell_mod.Shell.submit
    shell_mod.Shell.submit = lambda self, fun, *a, **k: (seen.append(a[-1]), True)[1]  # type: ignore[method-assign]
    try:
        text.value = DATA  # Enter: the field's own commit, and the only scan trigger
    finally:
        shell_mod.Shell.submit = original  # type: ignore[method-assign]
    assert seen == [DATA], "the scan must send the typed path verbatim, not the working directory"


def test_the_startup_banner_says_which_build_is_running() -> None:
    """A stale server is indistinguishable from a new bug unless the build says so.

    The reported error was re-tested against a process started before the fix landed.  The
    banner is printed once at startup with the source mtimes of the files that decide what a
    scan does, so "is my server current?" is answerable from the log instead of guessed.
    """
    from mult import __main__ as entry

    stamp = entry.build_stamp()
    assert "app.py" in stamp and "path_bar.py" in stamp, stamp
    assert any(ch.isdigit() for ch in stamp), "a timestamp, so two builds are distinguishable"
    assert entry.banner(), "the banner is a single line, ready to log at startup"


def test_every_caption_follows_the_flag() -> None:
    """The flag repainted while nothing else did - the regression this pins.

    Every caption used to be built as ``i18n.label(i18n.detect(), key)``: ``detect()`` ran
    once, at build time, so a *frozen* string went into every label while the MenuButton's
    watcher repainted the flag beside it.  Finding Scan by its resolved caption, then
    re-resolving it after each choice, is the whole assertion.
    """
    import panel as pn

    from mult import i18n

    pane = app_mod.build_workbench()
    lp = next(w for w in _walk(pane) if isinstance(w, pn.widgets.MenuButton))
    scan = next(
        w
        for w in _walk(pane)
        if isinstance(w, pn.widgets.Button) and w.label == i18n.label(None, "workbench.run")
    )
    for lang in i18n.LANGS:
        lp.clicked = lang
        assert scan.label == i18n.STRINGS[lang]["workbench.run"], f"caption stuck in {lang}"


def test_the_idle_status_default_follows_the_flag() -> None:
    """The status line is the one pane that opens with a caption and no message behind it."""
    import panel as pn

    from mult import i18n, status_bar

    pane = app_mod.build_workbench()
    lp = next(w for w in _walk(pane) if isinstance(w, pn.widgets.MenuButton))
    # Identified by its own component type, not by a style dict: the line is a `StatusLine`, so
    # the host's styling of it is free to change. The old check compared the whole style dict
    # and broke the moment a position was added — and the line no longer *is* an HTML pane.
    status_pane = next(w for w in _walk(pane) if isinstance(w, status_bar.StatusLine))
    for lang in i18n.LANGS:
        lp.clicked = lang
        assert i18n.STRINGS[lang]["status.default"] in status_pane.text, f"default stuck in {lang}"
    for lang in i18n.LANGS:
        lp.clicked = lang
        assert i18n.STRINGS[lang]["status.default"] in status_pane.text, f"default stuck in {lang}"


def test_no_caption_in_the_layout_is_frozen_in_the_language_it_was_built_in() -> None:
    """The reported symptom, asserted as a property: *no* workbench caption may be frozen.

    Sweep, not a list.  A per-pane list of "captions that must follow the flag" is a thing to
    maintain by hand, and it rots exactly the way this bug did: the flag and the tab bar moved,
    two panes kept the strings built at start-up, and nothing failed.  So every widget in the
    composed pane that carries a ``workbench.*`` caption is flipped through every offered
    language and required to match its key each time — a pane that forgets to receive the
    locale handle cannot pass, and a caption added later is covered without being listed.
    """
    import panel as pn

    from mult import i18n

    pane = app_mod.build_workbench()
    lp = next(w for w in _walk(pane) if isinstance(w, pn.widgets.MenuButton))
    built_in = i18n.detect()
    captions = i18n.STRINGS[built_in]

    frozen: list[str] = []
    for widget in _walk(pane):
        label = getattr(widget, "label", None)
        if not isinstance(label, str):
            continue
        for key, text in captions.items():
            if label != text or not key.startswith("workbench."):
                continue
            for lang in i18n.LANGS:
                lp.clicked = lang
                if getattr(widget, "label", None) != i18n.STRINGS[lang][key]:
                    frozen.append(f"{key} stuck in {lang}")
            lp.clicked = built_in
            break
    assert not frozen, f"captions frozen: {sorted(set(frozen))}"


def test_the_selector_panes_captions_follow_the_flag_too() -> None:
    """The panes built only once a probe is loaded, so the sweep above never sees them.

    ``build_selector`` runs on session adopt, so a probe must be present for its captions to
    exist at all — and two of them were plain English literals ("Draw channel", "Time
    windows"), which no amount of threading the locale handle would have fixed.
    """
    import panel as pn  # noqa: F401  — importing Panel is the environment guard for this test

    from mult import i18n, selector

    lp = i18n.locale_picker()
    loc = i18n.Loc(picker=lp)
    lp = lp.button  # `clicked` lives on the MenuButton; LocalePicker is just a NamedTuple handle
    fig, _table, _tool, _cds, channel = selector.build_selector(
        "2000-01-01", "2000-01-02", selector.Regions(), loc=loc
    )
    for lang in i18n.LANGS:
        lp.clicked = lang
        assert channel.label == i18n.STRINGS[lang]["workbench.draw_channel"], f"stuck in {lang}"
        assert fig.title.text == i18n.STRINGS[lang]["workbench.time_windows"], f"title stuck in {lang}"


def test_importing_the_app_does_not_drag_in_marimo() -> None:
    """marimo is the *host*, and the host runs in its own process.

    Decided in a subprocess, because in this one marimo is already in ``sys.modules`` and the
    assertion could not fail.  It still holds as a property worth pinning: the workbench
    module is importable, and composable, without a notebook server anywhere in sight.
    """
    import subprocess
    import sys

    code = "import sys, mult.app; assert 'marimo' not in sys.modules"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr.strip()[-500:]


def test_the_calibration_pane_s_captions_follow_the_flag_too() -> None:
    """The same blind spot, second instance: ``calib_container`` holds a placeholder until a
    probe is loaded, so the sweep never reaches the ellipsoid pane's captions either."""
    import panel as pn

    from mult import calib_pane, i18n

    lp = i18n.locale_picker()
    loc = i18n.Loc(picker=lp)
    lp = lp.button  # `clicked` lives on the MenuButton; LocalePicker is just a NamedTuple handle
    pane = calib_pane.build_calib_pane(_StubShell(), _StubSession(), calib_pane.FitState(), loc=loc)
    channel = next(w for w in _walk(pane.root) if isinstance(w, pn.widgets.Select))

    for lang in i18n.LANGS:
        lp.clicked = lang
        assert channel.label == i18n.STRINGS[lang]["workbench.calib_channel"], f"stuck in {lang}"
        calib_pane.show_placeholder(pane, _StubSession(), calib_pane.FitState(), loc)
        assert calib_pane.i18n_note(loc) == i18n.STRINGS[lang]["workbench.calib_placeholder"], (
            f"note stuck in {lang}"
        )


class _StubShell:
    """Just enough shell for the pane to construct: the fit path is not exercised here."""

    result_queue: object = None

    def submit(self, *_a: object, **_kw: object) -> bool:
        return False


class _StubSession:
    ds_raw: object = None
    result: object = None


def test_the_status_line_carries_hover_hints() -> None:
    """The line is the Tk status bar's hover channel, so both halves must reach the browser.

    Driven through the real workbench and a *rendered* document: the map is a parameter the
    script reads, and the script only exists once Panel has rendered the component — neither is
    visible from a construction-only assertion.
    """
    import json

    from bokeh.document import Document

    from mult import app, status_bar

    pane = app.build_workbench()
    (line,) = [o for o in pane.objects if isinstance(o, status_bar.StatusLine)]
    keys = json.loads(line.help_json)
    assert {"run", "instrument", "path"} <= set(keys)  # the chrome half is published at compose

    pane.get_root(Document())
    # shipped with the component, so Panel runs it on every document that attaches the model.
    # Panel HTML-escapes the script into the snapshot, so compare the decoded bodies.
    import html as _html

    model = next(m for m, _ in line._models.values() if m)
    assert _html.unescape(model.scripts["render"][0]).strip() == status_bar._INSTALL_JS.strip()


def test_chrome_controls_publish_their_hint_by_class() -> None:
    """A class, not the caption: captions change with the language, a class does not."""
    import panel as pn

    from mult import app, status_bar

    pane = app.build_workbench()
    assert any(
        any(c.startswith(status_bar.HINT_PREFIX) for c in b.css_classes)
        for b in pane.select(pn.widgets.Button)
    ), "no button carries a hint class"
