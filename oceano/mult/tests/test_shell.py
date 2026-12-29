"""Scan → metadata → run shell: the phase stop, the worker, and the pause gate.

The pipeline entry points are stubbed here: these tests pin *how* the shell calls
them (phase stop, overrides, thread, queue), not the pipeline's own behavior, which
`tcm`'s suite already covers.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest
from omegaconf import OmegaConf
from tcm.config import Return

from mult import scan_probe, shell
from mult.scan_probe import ScanList


def test_scan_stops_at_config_composition(monkeypatch) -> None:
    """CFG_FROM_ARGS returns before any data is read — the read-only scan contract."""
    seen: dict = {}

    def fake(fun, **kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr(shell.cli, "call_in_raw_dir", fake)
    shell.scan("/data/raw")
    # The *string*, not the enum: `tcm_gui.worker` passes `"<cfg_from_args>"`, and the
    # pipeline compares against that.  The enum never matches, so the early exit never
    # fires, the sweep runs for real and every probe lands in `failed` — measured on
    # `B:\Cruises\BalticSea\260711_Pionerskiy@i`: collected 0 / failed 2 as an enum,
    # collected 2 / failed 0 as a string.
    assert seen["control"]["execution"] == {"return_": Return.CFG_FROM_ARGS.value}
    assert isinstance(seen["control"]["execution"]["return_"], str), "the enum form silently scans nothing"
    assert seen["raw"] == {"path": "/data/raw"}
    assert seen["config_name"] == "config"
    assert seen["exit_on_error"] is False
    assert seen["enable_file_logging"] is False  # no cfg_proc/log noise from a scan


def test_a_real_scan_survives_the_launch_argv(tcm_csv, tmp_path, monkeypatch) -> None:
    """The pipeline, not a stub: ``hydra_main`` parses ``sys.argv``, and the workbench
    is normally launched with flags (``python -m mult --port 5006``).

    Every other scan test stubs ``call_in_raw_dir``, so nothing exercised Hydra's own
    argparse until now — a launch flag aborted the first Scan with a usage error.  The
    synthetic CSV is discoverable, so what this pins is that a real scan composes probe
    rows and answers with a plain list instead of dying on the launch flags.
    """
    from tcm_gui.runtime import Runtime

    raw = tmp_path / "_raw"
    raw.mkdir()
    tcm_csv(raw / "i_p01 - probe1.txt", n=200)
    tcm_csv(raw / "i_p02 - probe2.txt", start_s=200, n=200)

    monkeypatch.setattr(sys, "argv", ["mult-workbench.exe", "--port", "5006", str(raw)])
    shell.setup_job(Runtime())
    assert sys.argv == ["mult-workbench.exe"]  # Hydra's argparse must see no flags

    rows = shell.scan(str(raw))
    assert isinstance(rows, list) and all(isinstance(r, shell.Candidate) for r in rows)


@pytest.mark.parametrize("extra", [(), ("summary",), ("summary", {"b": 1}), ("summary", {"b": 1}, "bursts")])
def test_collected_unwraps_every_return_arity(extra: tuple) -> None:
    """``processing.run`` returns **4, 5 or 6** elements (``processing.py:617-622``:
    ``+sr``, ``+burst_map``, or both) — the collected list is always index 3.

    Unwrapping only the 4-tuple made a 5-tuple fall through to ``list(out)``, and the
    caller then unpacked the *tuple's first element* — the live
    ``not enough values to unpack (expected 3, got 0)``.
    """
    row = ("i_p01", "cfg/i_p01.yaml", {"raw": {}})
    assert shell.collected(([], [], None, [row], *extra)) == [row]


def test_collected_rejects_a_row_that_is_not_a_triple() -> None:
    """Loud, not a mystery unpack error two frames away."""
    with pytest.raises(shell.ScanShapeError, match="3-item"):
        shell.collected(([], [], None, [("i_p01", "cfg.yaml")]))


def test_scan_treats_a_cruise_directory_as_a_parent_even_with_one_anchor(monkeypatch, tmp_path) -> None:
    """A cruise dir holds ``_raw``, not probes — Tk's rule is ``anchors != [input]``.

    ``tcm_gui.worker`` (``worker.py:174-198``) returns ``scan_list`` whenever the input is a
    directory that is *not* itself named ``_raw`` and resolves to anchors, **even for a single
    anchor**, then rescans the first anchor.  Keying on "> 1" instead meant
    ``B:/Cruises/BalticSea/260711_Pionerskiy@i`` composed against the cruise dir, where there
    are no probes, and returned 0 rows.
    """
    raw = tmp_path / "260711_Pionerskiy@i" / "_raw"
    raw.mkdir(parents=True)
    monkeypatch.setattr(scan_probe, "discover_anchors", lambda _p: [raw])

    out = shell.scan(str(raw.parent))
    assert isinstance(out, ScanList)
    assert list(out.anchors) == [str(raw)]


def test_scan_of_a_raw_directory_composes_instead_of_offering_a_picker(monkeypatch, tmp_path) -> None:
    """The anchor *is* the input there — the only case that composes straight away."""
    raw = tmp_path / "_raw"
    raw.mkdir()
    monkeypatch.setattr(scan_probe, "discover_anchors", lambda _p: [raw])
    monkeypatch.setattr(shell.cli, "call_in_raw_dir", lambda fun, **kw: [])

    assert shell.scan(str(raw)) == []


def test_scan_of_a_file_path_never_offers_a_picker(monkeypatch, tmp_path) -> None:
    """A single data file is not a parent: a picker would hide a perfectly good scan."""
    raw = tmp_path / "_raw"
    raw.mkdir()
    monkeypatch.setattr(scan_probe, "discover_anchors", lambda _p: [raw])
    monkeypatch.setattr(shell.cli, "call_in_raw_dir", lambda fun, **kw: [])

    assert shell.scan(str(raw / "i_p01.txt")) == []


def test_scan_rows_expose_stem_path_and_resolved_config(monkeypatch) -> None:
    """Rows are plain dicts so a Tabulator can bind them without OmegaConf."""
    cfg = OmegaConf.create({"raw": {"path": "a.txt"}})
    monkeypatch.setattr(shell.cli, "call_in_raw_dir", lambda fun, **kw: [("i_p01", "cfg/i_p01.yaml", cfg)])

    (row,) = shell.scan("/data/raw")
    assert (row.stem, row.yaml_path) == ("i_p01", "cfg/i_p01.yaml")
    assert type(row.cfg) is dict
    assert row.cfg["raw"]["path"] == "a.txt"
    assert row.pcid == "i_p01"
    assert row.get("raw.path") == "a.txt"
    assert row.get("nope.missing", "fallback") == "fallback"


def test_scan_with_no_candidates_is_empty(monkeypatch) -> None:
    monkeypatch.setattr(shell.cli, "call_in_raw_dir", lambda fun, **kw: [])
    assert shell.scan("/data/raw") == []


def test_scan_failure_propagates_for_the_pane_to_render(monkeypatch) -> None:
    """EAFP: no catch-all here — the caller shows the real error."""
    monkeypatch.setattr(shell.cli, "call_in_raw_dir", _raise(RuntimeError("scan exploded")))
    with pytest.raises(RuntimeError, match="scan exploded"):
        shell.scan("/data/raw")


def _raise(exc: Exception):
    def _inner(*_a, **_kw):
        raise exc

    return _inner


def test_setup_parity_strips_positional_installs_bridge_and_resets_dedup(monkeypatch) -> None:
    """Tk Worker._setup: argv emptied, bridge installed, dedup reset.

    All of argv goes, not just the positional path: Hydra parses ``sys.argv[1:]`` with its
    own argparse, so a surviving ``--port`` aborts the first scan with a usage error.
    """
    import sys

    shell_ = shell.Shell()
    seen: dict = {}

    def fake_set_runtime(rt) -> None:
        seen["rt"] = rt

    def fake_set_cls(cls) -> None:
        seen["cls"] = cls

    monkeypatch.setattr(shell, "set_runtime", fake_set_runtime)
    monkeypatch.setattr(shell, "set_tqdm_class", fake_set_cls)
    monkeypatch.setattr(sys, "argv", ["prog", "D:/data/@i,t-chain", "--port", "5006"])
    shell.setup_job(shell_.rt)
    from tcm_gui.progress_bridge import GuiTqdm

    assert seen["rt"] is shell_.rt and seen["cls"] is GuiTqdm
    assert sys.argv == ["prog"]  # nothing for Hydra's parser to choke on


def test_multi_anchor_scan_returns_list_without_composing(monkeypatch, tmp_path) -> None:
    """Probe-before-compose: a parent dir learns it is multi-anchor for free."""
    from pathlib import Path

    from mult import scan_probe

    cruise = tmp_path / "cruise"
    cruise.mkdir()
    monkeypatch.setattr(scan_probe, "discover_anchors", lambda p: [Path("a"), Path("b")])

    def fail(*_a, **_kw):
        pytest.fail("must not compose when the probe finds more than one anchor")

    monkeypatch.setattr(shell.cli, "call_in_raw_dir", fail)
    result = shell.scan(str(cruise))
    assert isinstance(result, scan_probe.ScanList) and result.anchors == ("a", "b")


def test_fill_row_populates_one_row_only(monkeypatch, tmp_path) -> None:
    """Lazy fill: one file read for the selected row, siblings stay stubs."""
    monkeypatch.setattr(scan_probe, "discover_anchors", lambda p: [tmp_path])
    monkeypatch.setattr(
        shell.cli,
        "call_in_raw_dir",
        lambda fun, **kw: [
            ("s1", "y1", {"raw": {"time_ranges": ["x"]}}),
            ("s2", "y2", {"raw": {}}),
        ],
    )
    rows = shell.scan(str(tmp_path))
    assert rows[0].cfg["raw"]["time_ranges"] == []  # stub until selected
    filled = shell.fill_row(rows[0])
    assert filled.cfg["raw"]["time_ranges"] == ["x"]
    assert rows[1].cfg["raw"].get("time_ranges", []) == []


def test_run_yaml_uses_stem_alternatives() -> None:
    """The pipeline filters run YAMLs by stem through this composite name."""
    path = Path(shell.run_yaml_path("/data", ["i_p01", "i_p02"]))
    assert path.name == "(i_p01|i_p02).yaml"
    assert path.parent.name == "run"
    assert path.parent.parent.name == "cfg_proc"


def test_run_yaml_escapes_nothing() -> None:
    """Backslashes are path separators on Windows — escaping them breaks the match."""
    assert shell.run_yaml_path("/data", ["a (tube)"]).endswith("(a (tube)).yaml")


def test_shell_runs_the_job_off_the_calling_thread(monkeypatch) -> None:
    started = threading.Event()
    release = threading.Event()

    def slow(*_a, **_kw):
        started.set()
        release.wait(timeout=5)

    shell_ = shell.Shell()
    shell_.submit(slow, "x")
    assert started.wait(timeout=5), "worker never started"
    assert shell_.busy
    release.set()
    shell_.await_idle(timeout=5)
    assert not shell_.busy


def test_shell_submits_a_second_job_while_busy(monkeypatch) -> None:
    """One job at a time — a second Run would race the first for the same YAMLs."""
    release = threading.Event()
    calls: list[str] = []

    def slow(tag, *_a, **_kw):
        calls.append(tag)
        release.wait(timeout=5)

    shell_ = shell.Shell()
    shell_.submit(slow, "first")
    shell_.submit(slow, "second")
    release.set()
    shell_.await_idle(timeout=5)
    assert calls == ["first"]


def test_shell_reports_the_job_result(monkeypatch) -> None:
    shell_ = shell.Shell()
    shell_.submit(lambda: shell_.rt.result_queue.put(("scan_ok", ["x"])))
    shell_.await_idle(timeout=5)
    assert shell_.result_queue.get(timeout=1) == ("scan_ok", ["x"])


def test_shell_job_failure_lands_on_the_queue() -> None:
    """A worker that raises must not die silently — the result queue is the report."""

    def boom() -> None:
        raise RuntimeError("job exploded")

    shell_ = shell.Shell()
    shell_.submit(boom)
    shell_.await_idle(timeout=5)
    tag, error = shell_.result_queue.get(timeout=1)
    assert tag == "job_error"
    assert isinstance(error, RuntimeError)
    assert str(error) == "job exploded"


def test_run_drops_the_phase_stop_and_targets_the_stem_composite(monkeypatch) -> None:
    """Run must NOT carry CFG_FROM_ARGS — that stop is what makes a scan read-only."""
    seen: dict = {}
    monkeypatch.setattr(shell.cli, "call_in_raw_dir", lambda fun, **kw: seen.update(kw) or "done")

    assert shell.run("/data", ["i_p01"]) == "done"
    assert "control" not in seen, "a phase stop in Run would silently produce no output"
    assert seen["raw"]["path"].endswith("(i_p01).yaml")
    assert seen["config_name"] == "config"
    assert seen["exit_on_error"] is False


def test_run_passes_selected_stems_through(monkeypatch) -> None:
    seen: dict = {}
    monkeypatch.setattr(shell.cli, "call_in_raw_dir", lambda fun, **kw: seen.update(kw))
    shell.run("/data", ["a", "b", "c"])
    assert Path(seen["raw"]["path"]).name == "(a|b|c).yaml"


def test_pause_gate_holds_and_releases() -> None:
    """The shared PauseGate is the pause mechanism — pipeline code stays untouched."""
    gate = shell.Shell().rt.pause_gate
    assert not gate.paused
    gate.pause()
    assert gate.paused
    gate.resume()
    assert not gate.paused


def test_pause_waits_then_releases() -> None:
    """The shared gate blocks the worker thread until resumed (no timeout kwarg)."""
    gate = shell.Shell().rt.pause_gate
    gate.pause()
    threading.Timer(0.05, gate.resume).start()
    t0 = time.monotonic()
    gate.wait()
    assert time.monotonic() - t0 >= 0.04  # it really blocked
    assert not gate.paused
