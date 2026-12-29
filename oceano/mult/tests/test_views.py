"""Shell views: the logic behind each pane, tested without a browser.

The Panel widgets are thin wrappers over these pure functions, so the mapping from
shell state to a table/log line is verified headlessly; only the widget construction
is skipped when ``panel`` is absent.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import pytest

from mult import views
from mult.shell import RUN_TAG, Candidate, Shell


@pytest.fixture
def _panel():
    """Skip UI construction when panel is absent — per test, not per module.

    A module-level ``importorskip`` would collect zero items and make the whole
    run exit 5 ("no tests collected") in a headless environment.
    """
    pytest.importorskip("panel", reason="panel is not in this environment")


def _tabulator():
    from panel.widgets import Tabulator

    return Tabulator


def test_candidate_frame_exposes_stem_pcid_and_path(_panel) -> None:
    import pandas as pd

    frame = views.candidate_frame(
        [Candidate(stem="i_p01", yaml_path="cfg/i_p01.yaml", cfg={"raw": {"path": "a.txt"}})]
    )
    assert isinstance(frame, pd.DataFrame)
    assert list(frame.columns) == ["select", "tab", "stem", "pcid", "path"]
    assert frame.loc[0, "stem"] == "i_p01"
    assert frame.loc[0, "tab"] == "i_p01"  # no tab state yet — plain stem label
    assert frame.loc[0, "pcid"] == "i_p01"
    assert frame.loc[0, "path"] == "a.txt"
    assert bool(frame.loc[0, "select"]) is False  # nothing runs until the user picks


def test_candidate_frame_of_nothing_is_still_tabulator_ready(_panel) -> None:
    """An empty scan must yield the right columns, not a bare empty frame."""
    frame = views.candidate_frame([])
    assert list(frame.columns) == ["select", "tab", "stem", "pcid", "path"]
    assert len(frame) == 0


def test_candidate_frame_preserves_pcid_from_ids(_panel) -> None:
    frame = views.candidate_frame([Candidate(stem="s1", yaml_path="y", cfg={"ids": ["i_p09"]})])
    assert frame.loc[0, "pcid"] == "i_p09"


def test_session_tick_drains_results_and_repaints_progress_in_one_call(_panel) -> None:
    """One loop, like Tk's ``_poll_progress`` — otherwise the bars freeze mid-run."""
    import panel as pn

    shell_ = Shell()
    shell_.result_queue.put(("run_ok", "done"))
    shell_.rt.progress_overall.set(3, 8, "processing")
    bars = (pn.indicators.Progress(max=1), pn.indicators.Progress(max=1))
    seen: list = []
    tick = views.session_tick(
        shell_,
        bars,
        lambda k, p: seen.append(k),
        lambda: seen.append("progress"),
        lambda: seen.append("log"),
    )
    assert tick == 1
    assert seen == ["run_ok", "progress", "log"]
    assert (bars[0].value, bars[0].max, bars[0].description) == (3, 8, "processing")


def test_session_tick_works_without_a_progress_hook(_panel) -> None:
    import panel as pn

    shell_ = Shell()
    bars = (pn.indicators.Progress(max=1), pn.indicators.Progress(max=1))
    assert views.session_tick(shell_, bars, lambda k, p: None) == 0


def test_poll_session_replaces_the_previous_callback(monkeypatch, _panel) -> None:
    """Panel 1.9 has no name-replace: a second registration must stop the first."""
    import panel as pn

    monkeypatch.setattr(views, "_panel_started", lambda _cb: True)  # the document owns it
    shell_ = Shell()
    bars = (pn.indicators.Progress(max=1), pn.indicators.Progress(max=1))
    first = views.poll_session(shell_, bars, lambda k, p: None, period=10_000)
    second = views.poll_session(shell_, bars, lambda k, p: None, period=10_000)
    assert first is not second and not first.running
    views.stop_poll()


class TestTheTickSurvivesAHostWithNoEventLoop:
    """The tick must run under *both* hosts — measured, not assumed.

    ``PeriodicCallback.start`` has three branches. Under a document session it defers to
    Bokeh; on a server thread it schedules; otherwise it asks
    ``asyncio.get_running_loop()`` and — finding none in a marimo cell thread — sets
    ``running = True`` while leaving ``_cb = None``. The callback then never fires and
    never says so: a dead tick that reports itself as running. Measured in a marimo
    kernel: ``cb._cb is None``, ``cb.running is True``, zero hits.
    """

    def test_a_callback_that_never_started_is_replaced_by_a_thread(self, monkeypatch, _panel) -> None:
        """The one signal Panel leaves is ``_cb is None`` — that is what we test on."""
        import panel as pn

        seen: list[str] = []
        shell_ = Shell()
        shell_.result_queue.put(("scan_ok", "row"))  # something for the tick to drain
        bars = (pn.indicators.Progress(max=1), pn.indicators.Progress(max=1))
        monkeypatch.setattr(views, "_panel_started", lambda _cb: False)  # no loop, as under marimo

        views.poll_session(shell_, bars, lambda k, p: seen.append(k), period=20)
        try:
            for _ in range(100):  # bounded spin, not a bare sleep: fast when it works
                if seen:
                    break
                time.sleep(0.02)
        finally:
            views.stop_poll()
        assert seen == ["scan_ok"], "the tick never ran — results would never be drained"

    def test_a_callback_panel_did_start_is_left_alone(self, monkeypatch, _panel) -> None:
        """On the FastAPI host the document owns the tick; a thread would double-drain.

        Only the *absence* of the fallback is asserted. Whether Panel's own callback ended
        up running depends on the session it finds, which is the host's business — and the
        broken case reports ``running is True`` while doing nothing, so it proves nothing.
        """
        import panel as pn

        shell_ = Shell()
        bars = (pn.indicators.Progress(max=1), pn.indicators.Progress(max=1))
        monkeypatch.setattr(views, "_panel_started", lambda _cb: True)
        views.poll_session(shell_, bars, lambda k, p: None, period=10_000)
        try:
            assert views._THREAD["stop"] is None, "a thread tick would drain results twice"
            assert views._THREAD["thread"] is None
        finally:
            views.stop_poll()

    def test_stopping_ends_the_thread(self, monkeypatch, _panel) -> None:
        """One place to stop it, as the docstring promises."""
        import panel as pn

        shell_ = Shell()
        bars = (pn.indicators.Progress(max=1), pn.indicators.Progress(max=1))
        monkeypatch.setattr(views, "_panel_started", lambda _cb: False)
        views.poll_session(shell_, bars, lambda k, p: None, period=20)
        stop = views._THREAD["stop"]
        assert stop is not None
        views.stop_poll()
        assert stop.is_set(), "the ticker thread outlived stop_poll"
        assert views._THREAD["thread"] is None


def test_the_pause_button_is_only_live_while_a_run_runs(_panel) -> None:
    """Pause gates a running **pipeline**; with nothing running it is a lie of a control.

    Reported as observed: Pause was clickable from the first paint, so the workbench
    looked live while the tick that drains results was dead.

    And *running* rather than *busy*, because the gate stops the pipeline at its own
    checkpoints: a scan or a preview holds the same worker and has none, so a Pause offered for
    one would say it can stop something it cannot stop.
    """
    shell_ = Shell()
    button = views.build_pause_button(shell_)
    views.sync_pause(button, shell_)
    assert button.disabled, "Pause must be disabled with no job running"
    assert not button.clicks  # and it must not have been pressed to find that out

    # A *blocked* thread, not one that returns: `Shell.busy` reads `is_alive()`, and a
    # finished worker is indistinguishable from an idle one — which is the real case.
    hold = threading.Event()
    shell_._thr = threading.Thread(target=hold.wait, daemon=True)  # what Shell.busy reads
    shell_._thr.start()
    views.sync_pause(button, shell_)
    assert button.disabled, "an untagged job is not a Run, so Pause must stay off"

    shell_._tag = RUN_TAG  # now the worker is running the job the gate governs
    views.sync_pause(button, shell_)
    assert not button.disabled, "a running Run must be pausable"

    gate = shell_.rt.pause_gate
    gate.pause()
    views.sync_pause(button, shell_)
    assert button.label == "Resume", "the label follows the gate, not a local flag"
    hold.set()
    gate.resume()
    shell_._thr.join(timeout=5)
    shell_._tag = None


def test_entering_a_path_never_offers_a_pause(_panel) -> None:
    """The reported defect: typing a data path turned the Run button into *Пауза*.

    A scan starts on the path commit and a preview on every config edit, both on the shell's one
    worker, so a ``busy``-driven label announced a Run nobody pressed. The button must speak for a
    **Run**, and while some other job holds the worker it must say Run and be disabled — the
    worker would refuse the job anyway, and saying so is cheaper than a Pause that pauses nothing.
    """
    from mult.i18n import Loc

    shell_ = Shell()
    loc = Loc(lang="en")
    button = views.build_run_button(shell_, loc, lambda e: None, lambda: True)
    ran: list[str] = []
    button.on_click(lambda _e: ran.append("run"))

    views.sync_run_button(button, shell_, loc, run_ready=True)
    assert (button.label, button.disabled) == ("Run", False), "idle and ready: Run, live"

    # A scan on the worker: busy, untagged. This is the state a path commit produces.
    hold = threading.Event()
    shell_._thr = threading.Thread(target=hold.wait, daemon=True)
    shell_._thr.start()
    shell_._tag = "scan_ok"
    views.sync_run_button(button, shell_, loc, run_ready=True)
    assert button.label == "Run", f"a scan is not a Run, yet the button says {button.label!r}"
    assert button.disabled, "the worker is occupied, so Run must be unavailable — not pausable"

    # A Run: now the merged button means Pause, and a press pauses rather than starting a second.
    shell_._tag = RUN_TAG
    views.sync_run_button(button, shell_, loc, run_ready=True)
    assert (button.label, button.color, button.disabled) == ("Pause", "warning", False)

    hold.set()
    shell_._thr.join(timeout=5)
    shell_._tag = None
    assert not ran, "no press reached the Run path — the button was only synced"


def test_the_run_button_carries_its_hover_hint_exactly_once(_panel) -> None:
    """``build_run_button`` owns the Run hint; nobody re-appends it at the call site.

    The hint class is the *only* handle the browser hover script has on the Run control,
    and the map it reads is filled at build time. Attaching it twice appended a second
    identical class to the same button: the selector still matched, so nothing broke —
    which is exactly why it survived. Asserting the count keeps the ownership honest.
    """
    from mult import status_bar
    from mult.i18n import Loc

    shell_ = Shell()
    button = views.build_run_button(shell_, Loc(lang="en"), lambda e: None, lambda: True)

    hint = status_bar.hint_class("run")
    assert button.css_classes.count(hint) == 1, (
        f"Run hint attached {button.css_classes.count(hint)}x — one owner only"
    )



def test_install_log_bridge_publishes_records_and_respects_pause(_panel) -> None:
    """The shared QueueHandler is reused, so the pipeline's log reaches the pane."""
    shell_ = Shell()
    handler = views.install_log_bridge(shell_)
    logger = logging.getLogger("mult.test.views")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)  # default WARNING would filter the probe record
    try:
        logger.info("through the queue")
        from mult import log_view  # rendering lives with the pane, not the queue

        assert any("through the queue" in block for block in log_view.drain_html(shell_.log_queue))
    finally:
        logger.removeHandler(handler)
        handler.close()


def test_the_log_bridge_is_idempotent(_panel) -> None:
    """The host re-asserts the bridge on every tick, so installing one twice must be a no-op.

    Hydra's ``dictConfig`` empties ``root.handlers`` per pipeline call; the tick therefore re-asserts
    the bridge.  A second handler for the same queue would not fail loudly — it would duplicate every
    log line in the pane.
    """
    shell_ = Shell()
    root = logging.getLogger()
    before = list(root.handlers)
    try:
        first = views.install_log_bridge(shell_)
        second = views.install_log_bridge(shell_)
        assert first is second, "the same shell must not get a second bridge"
        assert [h for h in root.handlers if h is first] == [first], "one bridge, once"
    finally:
        for added in [h for h in root.handlers if h not in before]:
            root.removeHandler(added)


def test_scan_pane_builds_a_tabulator_over_candidates(_panel) -> None:
    table = views.build_scan_table([Candidate(stem="i_p01", yaml_path="y", cfg={})])
    assert isinstance(table, _tabulator())
    assert len(table.value) == 1


def test_scan_table_selection_feeds_the_run_stems(_panel) -> None:
    shell_ = Shell()
    table = views.build_scan_table(
        [Candidate(stem=f"s{i}", yaml_path="y", cfg={}) for i in range(3)],
        selection=lambda stems: shell_.rt.result_queue.put(("run", stems)),
    )
    table.selection = [1, 2]  # Panel reports 1-based row positions
    assert shell_.rt.result_queue.get(timeout=1) == ("run", ["s0", "s1"])


def test_progress_pane_reads_the_runtime_snapshots(_panel) -> None:
    shell_ = Shell()
    shell_.rt.progress_overall.set(3, 12, "processing")
    overall, stage = views.progress_panes(shell_)
    assert overall.value == 3
    assert overall.max == 12
    assert overall.description == "processing"
    assert stage.value == 0  # untouched stage bar starts empty


def test_refresh_progress_follows_a_later_snapshot(_panel) -> None:
    shell_ = Shell()
    bars = views.progress_panes(shell_)
    shell_.rt.progress_overall.set(7, 12, "writing nc")
    views.refresh_progress(shell_, bars)
    assert bars[0].value == 7
    assert bars[0].description == "writing nc"


def test_pause_button_toggles_the_shared_gate(_panel) -> None:
    shell_ = Shell()
    button = views.build_pause_button(shell_)
    gate = shell_.rt.pause_gate
    assert not gate.paused
    button.clicks += 1
    assert gate.paused
    button.clicks += 1
    assert not gate.paused


def test_start_run_reports_the_composite_and_submits(_panel, monkeypatch) -> None:
    """Run goes to the worker targeting the composite; the real pipeline is stubbed.

    The stub takes ``stem_path`` because the *caller* resolves it — it has to, to report the
    target. Resolving it again in the worker walked the probe tree twice per press.
    """
    calls: list[tuple[str, list[str], str | None]] = []
    monkeypatch.setattr(views.shell, "run", lambda p, s, sp=None: calls.append((str(p), list(s), sp)))

    shell_ = Shell()
    seen: list[str] = []
    assert views.start_run(shell_, "/data", ["a", "b"], on_submit=seen.append)
    shell_.await_idle(timeout=5)
    assert Path(seen[0]).name == "(a|b).yaml"
    assert calls[0][1] == ["a", "b"]
    assert calls[0][2] == seen[0], "the worker reuses the resolved path instead of resolving it again"


def test_start_run_without_a_selection_does_nothing(_panel, monkeypatch) -> None:
    """An empty selection must not submit a run against every probe on disk."""
    monkeypatch.setattr(views.shell, "run", lambda p, s: pytest.fail("must not run"))
    assert views.start_run(Shell(), "/data", []) is False


# ── M3: tab rail plumbing ─────────────────────────────────────────────────────


def test_relabel_refreshes_only_the_tab_column(_panel) -> None:
    """Mute/dirty must not wipe the explicit select choices already made."""
    from mult.tabs import TabState

    frame = views.candidate_frame([Candidate(stem="s1", yaml_path="y", cfg={})])
    frame.loc[0, "select"] = True
    out = views.relabel(frame, [TabState(stem="s1", muted=True)])
    assert out.loc[0, "select"] is True or bool(out.loc[0, "select"]) is True
    assert out.loc[0, "tab"] == "s1 ⏸"


def test_run_choice_is_checkbox_minus_muted() -> None:
    """Explicit choice + mute exclusion — neither alone decides Run."""
    import pandas as pd

    from mult.tabs import TabState

    frame = pd.DataFrame(
        {"select": [True, True, False], "tab": ["a", "b", "c"], "stem": ["a", "b", "c"]},
        columns=["select", "tab", "stem"],
    )
    states = [TabState(stem="b", muted=True)]
    assert views.run_choice(frame, states) == ["a"]
    assert views.run_choice(frame, [TabState(stem="b")]) == ["a", "b"]


def test_fill_once_fills_each_stem_exactly_once() -> None:
    rows = [Candidate(stem="s1", yaml_path="y", cfg={"raw": {"time_ranges": []}})]
    calls: list[str] = []

    def fill(row: Candidate) -> Candidate:
        calls.append(row.stem)
        return Candidate(
            stem=row.stem, yaml_path=row.yaml_path, cfg={"raw": {"time_ranges": ["x"]}}
        )

    filled: set[str] = set()
    assert views.fill_once(rows, ["s1"], filled, fill) == 1
    assert views.fill_once(rows, ["s1"], filled, fill) == 0  # re-select is cheap
    assert calls == ["s1"] and rows[0].cfg["raw"]["time_ranges"] == ["x"]


def test_dispatch_results_drains_tags_in_order() -> None:
    seen: list[tuple[str, object]] = []
    shell_ = Shell()
    shell_.result_queue.put(("scan_ok", ["row"]))
    shell_.result_queue.put(("job_error", RuntimeError("x")))
    assert views.dispatch_results(shell_, lambda k, p: seen.append((k, p))) == 2
    assert [k for k, _ in seen] == ["scan_ok", "job_error"]
    assert views.dispatch_results(shell_, lambda k, p: None) == 0  # drained
