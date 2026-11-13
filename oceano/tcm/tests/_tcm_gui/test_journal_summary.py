"""Journal terminal-boundary recovery used by the GUI after a console run."""

from __future__ import annotations

import logging

from tcm_gui import journal


def _log(tmp_path, body: str, name: str = "2026-01-01_00-00-00"):
    """Write one run log under the standard ``cfg_proc/log`` layout."""
    log_dir = tmp_path / "cfg_proc" / "log" / name

    log_dir.mkdir(parents=True)
    path = log_dir / "tcm_proc.log"
    path.write_text(body, encoding="utf-8")
    return path


def test_reader_captures_terminal_summary(tmp_path):
    """``[# Done]`` yields ended state and the restored path-caption tail."""
    summary = "2 probes: i90, i67 ok | 1 failed (i66)"
    _log(
        tmp_path,
        f"12:00:00|tcm.stage_ctx|INFO|[# Done] {summary}\n",
    )

    rd = journal.Reader.open(tmp_path)

    assert rd is not None, "an existing log directory must produce a reader"
    assert rd.ended is True, "the terminal Done boundary must mark the run finished"
    assert rd.summary == summary, "the terminal summary must be recoverable for the path caption"


def test_reader_without_done_warns_unfinished(tmp_path, caplog):
    """No ``[# Done]`` leaves the run unfinished and warns about the last stage."""
    _log(tmp_path, "12:00:00|tcm.stage_ctx|INFO|[## Probe i90›Load] Loading @i90.TXT\n")

    with caplog.at_level(logging.WARNING, logger="tcm_gui.journal"):
        rd = journal.Reader.open(tmp_path)

    assert rd is not None
    assert rd.ended is False, "a run without the terminal boundary is unfinished"
    assert "last stage unfinished" in caplog.text, "the restored journal must warn about the open stage"


def test_latest_processing_run_without_done_is_unfinished(tmp_path):
    """An older completed run must not hide an interrupted newer processing run."""
    old_summary = "2 probes: i90, i67 ok | 0 failed ()"
    _log(tmp_path, f"12:00:00|tcm.stage_ctx|INFO|[# Done] {old_summary}\n", "2026-01-01_00-00-00")
    _log(tmp_path, "12:05:00|tcm.stage_ctx|INFO|[## Probe i90›Load] Loading\n", "2026-01-02_00-00-00")

    rd = journal.Reader.open(tmp_path)

    assert rd is not None
    assert rd.ended is False, "the newest processing run has no terminal boundary"
    assert rd.summary == "", "the older run's summary must not be restored"


def test_parse_prefix_recognises_done_and_counter():
    """``done`` is optional, with an optional done/total counter."""
    from tcm_gui.journal import parse_prefix

    assert parse_prefix("Write›Combine done") == {
        "name": "write",
        "sub": "combine",
        "done": "done",
    }, "run-level combine done must parse without a probe"
    assert parse_prefix("Probe i90›Write›NC done 3/5") == {
        "pcid": "i90",
        "name": "write",
        "sub": "NC",
        "done": "3",
        "done_total": "5",
    }, "a counted substage done must keep both numbers"


def test_reader_closes_stage_and_sublevel_on_done(tmp_path):
    """Done markers set span completion flags; counters close only at total."""
    _log(
        tmp_path,
        "12:00:00|tcm.stage_ctx|INFO|[## Probe i90›Write] Writing\n"
        "12:00:01|tcm.stage_ctx|DEBUG|[### Probe i90›Write›NC] bin 1/2\n"
        "12:00:02|tcm.stage_ctx|INFO|[# Probe i90›Write›NC done 1/2] first bin\n"
        "12:00:03|tcm.stage_ctx|INFO|[# Probe i90›Write›NC done 2/2] last bin\n"
        "12:00:04|tcm.stage_ctx|INFO|[# Probe i90›Write done] write complete\n"
        "12:00:05|tcm.stage_ctx|INFO|[# Done] 1 probes: i90 ok\n",
    )

    rd = journal.Reader.open(tmp_path)

    assert rd is not None and rd.probes["i90"].stages[4].done is True, (
        "stage-level done must mark the stage span complete"
    )
    assert rd.probes["i90"].subs[4][-1].done is True, "the final counter must close the substage"
    assert rd.ended is True


def test_reader_applies_run_level_done_to_last_probe(tmp_path):
    """``[# Write›Combine done]`` closes the active probe's combine sublevel."""
    _log(
        tmp_path,
        "12:00:00|tcm.stage_ctx|INFO|[## Probe i90›Write] Writing\n"
        "12:00:01|tcm.stage_ctx|DEBUG|[### Probe i90›Write›Combine] merging\n"
        "12:00:02|tcm.stage_ctx|INFO|[# Write›Combine done] 4 groups merged\n"
        "12:00:03|tcm.stage_ctx|INFO|[# Probe i90›Write done] write complete\n"
        "12:00:04|tcm.stage_ctx|INFO|[# Done] 1 probes: i90 ok\n",
    )

    rd = journal.Reader.open(tmp_path)

    assert rd is not None
    assert rd.probes["i90"].stages[4].done is True, "run-level stage done must close the last probe"
    assert rd.probes["i90"].subs[4][-1].done is True, "run-level combine done must close its sublevel"
