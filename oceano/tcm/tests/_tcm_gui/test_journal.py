"""Journal reader probe spans and concrete stage/sublevel segments."""

from __future__ import annotations

from pathlib import Path

from tcm.states import HIER
from tcm_gui import journal


def _log(tmp_path: Path, body: str, name: str = "2026-01-01_00-00-00") -> Path:
    """Write one run log under the standard ``cfg_proc/log`` layout."""
    log_dir = tmp_path / "cfg_proc" / "log" / name
    log_dir.mkdir(parents=True)
    path = log_dir / "tcm_proc.log"
    path.write_text(body, encoding="utf-8")
    return path


def _mk(pcid: str, rest: str = "", level: str = "INFO", msg: str = "x") -> str:
    mark = f"[## Probe {pcid}{HIER}{rest}]" if rest else f"[# Probe {pcid}]"
    return f"12:00:00|tcm.stage_ctx|{level}|{mark} {msg}\n"


def _sub(pcid: str, stage: str, sub: str, msg: str = "x") -> str:
    return f"12:00:01|tcm.stage_ctx|DEBUG|[### Probe {pcid}{HIER}{stage}{HIER}{sub}] {msg}\n"


def test_probe_span_closes_at_next_probe_and_terminal(tmp_path):
    """Each level-1 probe boundary owns its own full span until the next one."""
    _log(
        tmp_path,
        "".join(
            [
                _mk("i90"),
                _mk("i90", "Load"),
                "12:00:02|tcm.processing|INFO|plain i90\n",
                _mk("i67"),
                _mk("i67", "Load"),
                "12:00:04|tcm.processing|INFO|plain i67\n",
                "12:00:05|tcm.stage_ctx|INFO|[# Done] 2 probes: i90, i67 ok | 0 failed ()\n",
            ]
        ),
    )

    rd = journal.Reader.open(tmp_path)

    assert rd is not None
    i90 = rd.probe_segment("i90")
    i67 = rd.probe_segment("i67")
    assert i90 is not None and i67 is not None, "both sequential probes must keep a full span"
    assert i90[1] == 0 and i67[1] == 3, f"probe starts mismatch - i90={i90}, i67={i67}"
    assert i90[2] == 3 and i67[2] == 6, f"probe ends must stop at the next probe/terminal - {i90=} {i67=}"
    assert len(list(rd.probe_lines("i90"))) == 3, "i90's loaded section must stay inside its own probe"
    assert len(list(rd.probe_lines("i67"))) == 3, "i67's loaded section must stop at the terminal"


def test_segments_exposes_file_and_range(tmp_path):
    """``segments`` returns concrete spans so the header can name the source file."""
    path = _log(tmp_path, "".join([_mk("i90"), _mk("i90", "Load"), _sub("i90", "Load", "Read")]))

    rd = journal.Reader.open(tmp_path)

    assert rd is not None
    stage = rd.segments("i90", 1)
    sub = rd.segments("i90", 1, "read")
    assert len(stage) == 1 and stage[0].file == path and stage[0].a == 1, f"stage span mismatch - {stage!r}"
    assert len(sub) == 1 and sub[0].file == path and sub[0].a == 2, f"sub span mismatch - {sub!r}"


def test_probe_span_missing_without_level_one(tmp_path):
    """A log that starts mid-probe cannot fabricate a level-1 span."""
    _log(tmp_path, _mk("i90", "Load"))

    rd = journal.Reader.open(tmp_path)

    assert rd is not None
    assert rd.probe_segment("i90") is None, "no level-1 boundary must not invent a probe span"


def test_write_sublevel_without_stage_mark_opens_write(tmp_path):
    """A NC/TSV tick arms a `### Write›NC` mark without a preceding `## Write`.

    The parent stage must open at that mark; otherwise the persistence passes
    attach to the still-open Proc stage and the restored tree shows disabled
    ``Proc.NC``/``Proc.TSV`` nodes.
    """
    _log(
        tmp_path,
        "".join(
            [
                _mk("i90"),
                _mk("i90", "Load"),
                _mk("i90", "Proc"),
                _sub("i90", "Write", "NC"),
                _sub("i90", "Write", "TSV"),
            ]
        ),
    )

    rd = journal.Reader.open(tmp_path)

    assert rd is not None
    ps = rd.probes["i90"]
    assert [s.name for s in ps.subs[4]] == ["NC", "TSV"], "NC/TSV must attach to Write"
    assert 3 not in ps.subs, "Proc must not collect persistence passes"
    assert ps.stages[4].name == "write", "Write must be registered as a top-level stage"
    assert ps.stages[3].b == 3, "Proc must close at the Write boundary"
    assert ps.last == 4, "the last opened stage is Write"


def test_probe_level_mark_without_stage_name_keeps_open_stage(tmp_path):
    """A probe-level warning (`[Probe i90]`) has no stage name to compare."""
    _log(
        tmp_path,
        "".join(
            [
                _mk("i90"),
                _mk("i90", "Load"),
                "12:00:02|tcm.processing|WARNING|[Probe i90] slow\n",
                _sub("i90", "Load", "Read"),
            ]
        ),
    )

    rd = journal.Reader.open(tmp_path)

    assert rd is not None
    assert [s.name for s in rd.probes["i90"].subs[1]] == ["read"], "Read must stay under Load"


def test_display_label_maps_back_to_transport_key(tmp_path):
    """A humanized log prefix must restore the stable sublevel key."""
    _log(
        tmp_path,
        "".join(
            [
                _mk("i90"),
                _mk("i90", "Load"),
                _sub("i90", "Load", "Time correction"),
            ]
        ),
    )

    rd = journal.Reader.open(tmp_path)

    assert rd is not None
    assert [s.name for s in rd.probes["i90"].subs[1]] == ["time_correction"], (
        "display labels must canonicalize to the plan key, not create a duplicate row"
    )
