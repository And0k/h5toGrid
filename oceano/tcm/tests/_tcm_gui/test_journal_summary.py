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
