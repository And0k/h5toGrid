"""Read-time CSV correction: ``csv_io.clean`` inside the TCM loader.

The corrected ``@`` file is the processing input; a raw source is corrected by its
first read and removed, and a partial (guarded) read only repairs on damage.
"""

import threading
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from csv_io import clean
from meta_finder.instruments import tcm as tcm_instrument
from utils import errors

import tcm.scan_probe
from tcm import config_yaml, csv_load, repair

HEADER = "yyyy,mm,dd,HH,MM,SS,Ax,Ay,Az,Mx,My,Mz,Battery,Temp"


def _row(i: int) -> str:
    return f"2024,01,01,00,00,{i:02d},1,2,3,4,5,6,12.5,25.0"


def _raw(tmp_path: Path, *preamble: str, rows: int = 3, name: str = "I_001.TXT") -> Path:
    """TCM-shaped raw file ⇒ preamble lines, header, numeric rows."""
    text = "\n".join([*preamble, HEADER, *map(_row, range(rows))]) + "\n"
    (path := tmp_path / name).write_text(text, encoding="utf-8")
    return path


def _corrected(path: Path) -> Path:
    """Canonical corrected sibling: ``{first-row yymmdd_HHMM}@{pcid}.{ext}`` (rows start 2024-01-01)."""
    return clean.lower_ext(tcm_instrument.corrected_name(path, date_prefix="240101_0000"))


def _diff(path: Path) -> Path:
    """Undo patch named for the raw *path* → its corrected ``@`` sibling."""
    return clean.diff_path(path, _corrected(path))


def _load(path: Path, *, blocksize: int = 2, **cfg) -> list:
    return list(csv_load.load_from_csv_gen({("i", 1): [path]}, {"path": path, "blocksize": blocksize, **cfg}))


def _rows(chunks) -> int:
    return sum(len(df) for df, _meta in chunks)


def test_gui_cancel_unwinds_the_loader(tmp_path):
    """A set ``Runtime.scan_cancel`` stops the read with ProcessingCancelled."""
    from tcm_gui import progress_bridge as pb

    src = _raw(tmp_path, rows=5)
    _load(src)  # first read creates the corrected @ file
    rt = SimpleNamespace(scan_cancel=threading.Event(), pause_gate=None)
    rt.scan_cancel.set()
    old_rt = pb.get_runtime()
    pb.set_runtime(rt)
    try:
        with pytest.raises(errors.ProcessingCancelled):
            _load(_corrected(src))
    finally:
        pb.set_runtime(old_rt)


def test_clean_raw_is_renamed_without_diff(tmp_path):
    src = _raw(tmp_path, "Inkl P05 firmware", "units")
    before = src.read_bytes()
    chunks = _load(src)
    out = _corrected(src)
    assert not src.exists() and out.is_file(), "raw corrected in place, no backup copy"
    assert out.read_bytes() == before, "healthy file: rename only, content untouched"
    assert not _diff(src).exists(), "no undo patch for a clean file"
    assert _rows(chunks) == 3


def test_damaged_raw_leaves_restorable_diff(tmp_path):
    src = _raw(tmp_path, "preamble", "units", rows=2)
    original = src.read_bytes()
    src.write_bytes(original + b"\xff\xfe junk\n" + b"2024,01,01,00,00,99\n")
    chunks = _load(src)
    out = _corrected(src)
    assert not src.exists() and _diff(src).is_file(), "@ file + diff, raw gone"
    assert _rows(chunks) == 2
    assert clean.restore_csv(out) == original + b"?? junk\n" + b"2024,01,01,00,00,99\n", "sanitised original"


def test_existing_at_with_lingering_raw_is_parsed_as_is(tmp_path):
    src = _raw(tmp_path, "preamble", "units")
    out = _corrected(src)
    corrected = "\n".join(["preamble", "units", HEADER, _row(7), _row(8)]) + "\n"
    out.write_text(corrected, encoding="utf-8")
    raw_before, at_before = src.read_bytes(), out.read_bytes()

    chunks = _load(src)

    assert src.read_bytes() == raw_before, "lingering raw is untouched"
    assert out.read_bytes() == at_before, "existing @ is never rewritten"
    assert len(chunks) == 1 and chunks[0][0].index[0].second == 7, "the @ rows are served, not the raw"


def test_guarded_clean_read_writes_nothing(tmp_path):
    src = _raw(tmp_path, "preamble", "units")
    chunks = _load(src, b_correct_raw=False)
    assert not _corrected(src).exists(), "a clean slice never writes"
    assert _rows(chunks) == 3


def test_guarded_damaged_read_cleans_once(tmp_path):
    src = _raw(tmp_path, "preamble", "units")
    text = src.read_text(encoding="utf-8").replace(_row(1), _row(1).replace(",12.5,", ",bad,"))
    src.write_text(text, encoding="utf-8")

    chunks = _load(src, b_correct_raw=False)

    assert _corrected(src).is_file(), "damage triggers the one full clean"
    assert not src.exists(), "raw is consumed by the full clean"
    assert _rows(chunks) == 2, "the damaged row is gone, the rest is served"


def test_config_pointing_at_missing_at_loads_raw_sibling(tmp_path):
    src = _raw(tmp_path, "preamble", "units")
    at = _corrected(src)
    assert not at.exists() and src.exists()

    chunks = _load(at)

    assert _rows(chunks) == 3
    assert at.is_file() and not src.exists(), "the read corrected the raw into @"


def test_config_at_is_not_stale_while_only_raw_exists(tmp_path):
    src = _raw(tmp_path, "preamble", "units")
    at = _corrected(src)
    assert config_yaml.input_path_exists(str(at)) is True, "@ is valid while its raw sibling exists"
    assert config_yaml.input_path_exists(str(src)) is True


def test_corrected_source_path_does_not_create(tmp_path):
    src = _raw(tmp_path, "preamble", "units")
    out = tcm.scan_probe.corrected_source_path(src, "i_p01", date_prefix="240101_0000")
    assert out == _corrected(src), f"unexpected corrected path: {out}"
    assert not out.exists() and src.exists(), "name is returned without touching the filesystem"


def test_apply_corrected_input_path_uses_probe_date_prefix(tmp_path, monkeypatch):
    """Generation writes the dated corrected name from the probe's first row, not bare ``@``."""
    from types import SimpleNamespace

    src = _raw(tmp_path, "preamble", "units")
    probe = SimpleNamespace(time_info=("2026-12-16 09:27:26", "2026-12-17 15:10:21", "-", "-"))
    monkeypatch.setitem(tcm.scan_probe._SCAN_PROBES, src, probe)
    cfg1 = {"raw": {"path": str(src)}}
    tcm.scan_probe._apply_corrected_input_path(cfg1)
    got = Path(cfg1["raw"]["path"])
    assert got.name == "261216_0927@i_1.txt", (
        f"generated config must name the expected corrected file: {got=}"
    )
    assert not got.exists() and src.exists(), "the corrected file is still created only on first read"


def test_first_full_read_repoints_config_to_created_dated_file(tmp_path):
    """Undated ``@`` in the YAML: the first full read creates the dated file and repoints the config."""
    import yaml

    src = _raw(tmp_path, rows=3)
    at_undated = tmp_path / "@i_1.txt"
    yp = _run_yaml(tmp_path, at_undated, ["2024-01-01T00:00:00", "2024-01-01T00:00:02"])
    chunks = list(
        csv_load.load_from_csv_gen(
            {("i", 1): [at_undated]},
            {"path": at_undated, "_yaml_path": yp, "blocksize": 2},
        )
    )
    assert _rows(chunks) == 3, "the full read serves the raw rows through the created corrected file"
    stored = yaml.safe_load(yp.read_text(encoding="utf-8")) or {}
    final = Path(stored["raw"]["path"])
    assert final.name == "240101_0000@i_1.txt", f"config must carry the exact final path: {stored=}"
    assert final.is_file(), "the dated corrected file the config names must exist"


def test_source_fs_path_resolves_to_created_dated_file(tmp_path):
    """After the first full read, stat metadata follows the created dated file, not the absent spelling."""
    from tcm._proc_common import _source_fs_path

    src = _raw(tmp_path, rows=3)
    _load(src)  # first full read creates the dated corrected file
    dated = _corrected(src)
    assert dated.is_file(), "premise: the full read created the dated corrected file"
    assert _source_fs_path(tmp_path / "@i_1.txt") == dated, "undated @ must resolve to the created dated file"
    assert _source_fs_path(src) == dated, "raw spelling must resolve to the created corrected file"


def test_gui_path_validity_accepts_at_with_raw(tmp_path):
    """The sheet's ``exists`` check accepts a missing ``@`` when its raw counterpart exists."""
    from tcm_gui.sheet.style import _path_exists

    src = _raw(tmp_path, "preamble", "units")
    assert _path_exists(str(_corrected(src))), "missing @ resolves through the raw sibling"
    assert not _path_exists(str(tmp_path / "@i_99.txt")), "no source at all stays invalid"


def test_gui_path_validity_non_data_path_skips_probe_resolution(tmp_path, monkeypatch):
    """Metadata/coefs paths are answered by a plain existence check, never parsed as probes."""
    from tcm_gui.sheet.style import _path_exists

    calls: list[str] = []
    monkeypatch.setattr(config_yaml, "input_path_exists", lambda p: calls.append(p) or False)

    info = tmp_path / "info_devices.yaml"
    info.write_text("{}", encoding="utf-8")
    assert _path_exists(str(info)), "an existing metadata file needs no probe resolution"
    assert not _path_exists(str(tmp_path / "absent.yaml")), "an absent metadata file is just absent"
    assert calls == [], "non-data extensions never reach the probe-aware resolver"
    assert not _path_exists(str(tmp_path / "@i_99.txt"))
    assert calls == [str(tmp_path / "@i_99.txt")], "data sources still use the probe-aware resolver"


def _rows_from(t0: datetime, n: int) -> list[str]:
    """TCM rows, one per second from *t0*."""
    return [
        f"2024,01,01,{t:%H,%M,%S},1,2,3,4,5,6,12.5,25.0"
        for t in (t0 + timedelta(seconds=i) for i in range(n))
    ]


def _write_rows(tmp_path: Path, rows: list[str], name: str = "I_001.TXT") -> Path:
    (path := tmp_path / name).write_text("\n".join([HEADER, *rows]) + "\n", encoding="utf-8")
    return path


def test_big_back_shifted_section_is_split_into_restorable_parts(tmp_path):
    """A later big block with a clock moved back is committed as separate parts."""
    rows = _rows_from(datetime(2024, 1, 1, 10, 0, 0), 2000)
    rows[7] = "2024,01,01,10,00,07,1,2,3"  # damage in part 1
    rows += _rows_from(datetime(2024, 1, 1, 8, 0, 0), 2000)  # clock moved 2 h back
    rows[-3] = "2024,01,01,08,33,17,1,2,3"  # damage in part 2
    src = _write_rows(tmp_path, rows)
    original = src.read_bytes()  # damaged rows are ASCII ⇒ the sanitised original is identical

    chunks = _load(src, blocksize=500)

    parts = sorted(tmp_path.glob("*@i_1*.txt"), key=lambda p: tcm_instrument.split_corrected_stem(p.stem)[2])
    assert len(parts) == 2, f"expected 2 parts, got {[p.name for p in parts]}"
    assert all(clean.diff_path(src, p).is_file() for p in parts), "each part has its own undo patch"
    restored = b"".join(clean.restore_csv(p) for p in parts)
    assert restored == original, "restored parts concatenate to the original"
    assert _rows(chunks) > 0


def test_small_back_shifted_tail_is_not_split(tmp_path):
    """The INKL_B28 shape: a handful of rows with an older clock stay in one corrected file."""
    rows = _rows_from(datetime(2024, 1, 1, 10, 0, 0), 3000)
    rows += _rows_from(datetime(2024, 1, 1, 8, 0, 0), 5)
    src = _write_rows(tmp_path, rows)

    chunks = _load(src, blocksize=500)

    assert not list(tmp_path.glob("*@i_1.part*")), "a small shifted tail is an outlier, not a part"
    assert _rows(chunks) > 0


def test_rerun_is_idempotent(tmp_path):
    src = _raw(tmp_path, "preamble", "units")
    first = _load(src)
    at = _corrected(src)
    snapshot = at.read_bytes()
    second = _load(at)
    assert _rows(first) == _rows(second) == 3
    assert at.read_bytes() == snapshot, "a second read of @ changes nothing"


def _run_yaml(tmp_path: Path, data_path: Path, time_ranges: list[str], stem: str = "190507_1400@i_1") -> Path:
    run_dir = tmp_path / "cfg_proc" / "run"
    run_dir.mkdir(parents=True)
    yp = run_dir / f"{stem}.yaml"
    tr = "".join(f"      - '{v}'\n" for v in time_ranges)
    yp.write_text(
        f"# @package _global_\nraw:\n    path: {data_path.as_posix()}\n    time_ranges:\n{tr}",
        encoding="utf-8",
    )
    return yp


def test_self_corrects_generated_time_ranges(tmp_path):
    """A scan-generated window excluding every row is rewritten from the data and the load retried."""
    src = _raw(tmp_path, "preamble", "units", rows=10)
    at = _corrected(src)
    bad = ["1905-07-14T00:00:00", "1905-07-15T00:00:00"]
    yp = _run_yaml(tmp_path, at, bad)

    chunks = _load(at, blocksize=10, time_ranges=bad)

    assert _rows(chunks) == 10, "the retried load serves the data"
    text = yp.read_text(encoding="utf-8")
    assert "1905" not in text and "2024-01-01" in text, f"YAML not corrected: {text}"
    assert not list((tmp_path / "cfg_proc" / "run").glob("* - *")), "no backup for the self-correction"


def test_self_correction_leaves_edited_config_alone(tmp_path):
    """A ``- backup`` sibling marks the config as edited ⇒ the refusal is kept, YAML untouched."""
    from csv_io import read as csv_read

    src = _raw(tmp_path, "preamble", "units", rows=10)
    at = _corrected(src)
    bad = ["1905-07-14T00:00:00", "1905-07-15T00:00:00"]
    yp = _run_yaml(tmp_path, at, bad)
    (yp.parent / f"{yp.stem} - backup260101_0000.yaml").write_text("raw: {}\n", encoding="utf-8")
    before = yp.read_bytes()

    with pytest.raises(csv_read.NoTimeSelectedError):
        _load(at, blocksize=10, time_ranges=bad)
    assert yp.read_bytes() == before, "an edited config is never rewritten by the self-correction"


def test_repair_source_replaces_auto_yaml_time_ranges(tmp_path):
    """An auto window (prefixed like the old data name) follows the repair; a user crop is kept."""
    src = _raw(tmp_path, rows=10)
    _load(src)
    at = _corrected(src)
    at = at.rename(at.with_name(f"230101_0000{at.name[at.name.index('@') :]}"))  # old default prefix
    yp = _run_yaml(tmp_path, at, ["2023-01-01T00:00:00", "2023-01-01T00:00:09"], stem="230101_0000@i_1")
    head, *rows = at.read_bytes().splitlines(keepends=True)
    at.write_bytes(b"".join([head, b"1,2,3,4,5,6,7,8,9,10,11,12,13,14,15\n", *rows]))

    new_at, span = tcm.repair.repair_source(yp, at)

    assert span and span[0].startswith("2024-01-01"), f"repaired span from the data: {span}"
    new_yp = config_yaml.find_run_yaml(new_at)
    assert new_yp is not None and new_yp != yp and not yp.exists(), "auto YAML retargeted with the data"
    text = new_yp.read_text(encoding="utf-8")
    assert "1905" not in text and "2023" not in text and span[0] in text and span[1] in text, (
        f"auto window not replaced: {text}"
    )


def test_repair_source_keeps_user_crop(tmp_path):
    """A user crop (not matching the old default) keeps its YAML name and value."""
    src = _raw(tmp_path, rows=10)
    _load(src)
    at = _corrected(src)
    bad = ["1905-07-14T00:00:00", "1905-07-15T00:00:00"]
    yp = _run_yaml(tmp_path, at, bad)
    before = yp.read_bytes()
    head, *rows = at.read_bytes().splitlines(keepends=True)
    at.write_bytes(b"".join([head, b"1,2,3,4,5,6,7,8,9,10,11,12,13,14,15\n", *rows]))

    _new_at, span = tcm.repair.repair_source(yp, at)

    assert span and span[0].startswith("2024-01-01"), f"repaired span from the data: {span}"
    assert yp.read_bytes() == before, "a user crop is never rewritten by the repair"


def test_repair_source_drops_inverted_edges_and_merges_diff(tmp_path):
    """The in-memory span repair becomes a real file drop, merged into the same undo diff."""
    src = _raw(tmp_path, rows=5)
    _load(src)
    at = _corrected(src)
    lines = at.read_bytes().splitlines(keepends=True)
    lines[-1] = b"1905,07,14,00,00,00,1,2,3,4,5,6,12.5,25.0\n"
    damaged = b"".join(lines)
    at.write_bytes(damaged)
    fmt = csv_load._clean_fmt(at, csv_load.config_text_params(None, at), sep=",")

    new_at, span = tcm.repair.repair_source(None, at, fmt=fmt)

    assert span and span[0].startswith("2024-01-01"), f"span of the kept rows: {span}"
    assert new_at == at, "the first kept row keeps the existing prefix"
    assert at.read_bytes() != damaged, "the corrected file itself is repaired"
    assert (lineage := repair.has_undo_diff(at)) is not None and lineage.is_file(), "undo diff updated"
    assert clean.restore_csv(at) == damaged, "the undo diff restores the dropped edge row"
    repaired = at.read_bytes()
    assert tcm.repair.repair_source(None, at, fmt=fmt)[1] == span
    assert at.read_bytes() == repaired, "a second repair is a no-op"


def test_probe_repair_is_written_back(tmp_path, monkeypatch):
    """A probe that reported an inverted-edge repair triggers the durable repair of its source."""
    from meta_finder import data_proc_funcs as dpf

    calls = []

    def fake_probe(*args, on_stage=None, **kwargs):
        on_stage("stage.file_repair", 0, 1)
        return "probe"

    monkeypatch.setattr(dpf, "probe_text_file", fake_probe)
    monkeypatch.setattr(csv_load, "_repair_after_probe", lambda p, probe=None, on_stage=None: calls.append(p))
    at = tmp_path / "@x.txt"
    at.write_text("x", encoding="utf-8")
    assert csv_load.probe_text_file(at) == "probe"
    assert calls == [at], "repair must be made durable after the probe"


def test_probe_without_repair_does_not_touch_the_file(tmp_path, monkeypatch):
    """A normal metadata probe never rewrites its source."""
    from meta_finder import data_proc_funcs as dpf

    calls = []

    def fake_probe(*args, on_stage=None, **kwargs):
        on_stage("stage.probe_metadata", 0, 0)
        return "probe"

    monkeypatch.setattr(dpf, "probe_text_file", fake_probe)
    monkeypatch.setattr(csv_load, "_repair_after_probe", lambda p, probe=None, on_stage=None: calls.append(p))
    at = tmp_path / "@x.txt"
    at.write_text("x", encoding="utf-8")
    assert csv_load.probe_text_file(at) == "probe"
    assert calls == []


def test_repair_source_keeps_a_long_edge_run(tmp_path, caplog):
    """A longer out-of-span edge run is a regime change: the file is left intact and reported."""
    src = _raw(tmp_path, rows=5)
    _load(src)
    at = _corrected(src)
    lines = at.read_bytes().splitlines(keepends=True)
    bad = b"1905,07,14,00,00,00,1,2,3,4,5,6,12.5,25.0\n"
    at.write_bytes(b"".join([lines[0], lines[1] * 2000, *lines[1:], bad * 1001]))
    damaged = at.read_bytes()
    fmt = csv_load._clean_fmt(at, csv_load.config_text_params(None, at), sep=",")

    _new_at, span = tcm.repair.repair_source(None, at, fmt=fmt)

    assert span and span[0].startswith("2024"), f"span of the consensus rows: {span}"
    assert at.read_bytes() == damaged, "a long edge run is never silently dropped"
    assert repair.has_undo_diff(at) is None, "no diff for a no-op repair"
    assert "long edge run" in caplog.text


def test_repair_after_probe_without_header(tmp_path):
    """A corrected file with no header row is still repaired: date columns are named for the hook."""
    at = tmp_path / "@i_b28.txt"
    rows = [
        b"preamble\n",
        b"units\n",
        b"more\n",
        *(b"2024,01,01,00,00,0%d,1,2,3,4,5,6,12.5,25.0\n" % i for i in range(5)),
        b"1905,07,14,00,00,00,1,2,3,4,5,6,12.5,25.0\n",
    ]
    at.write_bytes(b"".join(rows))
    probe = SimpleNamespace(
        sep=",", skiprows=3, header_line=None, first_data_line="2024,01,01,00,00,00,1,2,3,4,5,6,12.5,25.0"
    )

    result = csv_load._repair_after_probe(at, probe)

    assert result is not None and result[0] != at, "the repaired data gets its first-row prefix"
    new_at = result[0]
    assert new_at.name.startswith("240101_0000@i_b28"), f"unexpected name: {new_at.name}"
    assert not at.exists(), "the old @ name is gone, not copied"
    assert b"1905" not in new_at.read_bytes(), "the inverted tail is dropped from the corrected file"
    assert (lineage := repair.has_undo_diff(new_at)) is not None and lineage.is_file(), "undo diff written"
    assert b"1905" in clean.restore_csv(new_at), "the undo diff restores the dropped row"


def test_repair_after_probe_creates_corrected_from_raw(tmp_path):
    """A blocked raw probe produces the corrected file once (edges dropped) instead of a span scan."""
    raw = tmp_path / "i_b28.txt"
    rows = [
        b"preamble\n",
        b"units\n",
        b"more\n",
        *(b"2024,01,01,00,00,0%d,1,2,3,4,5,6,12.5,25.0\n" % i for i in range(5)),
        b"1905,07,14,00,00,00,1,2,3,4,5,6,12.5,25.0\n",
    ]
    raw.write_bytes(b"".join(rows))
    probe = SimpleNamespace(
        sep=",", skiprows=3, header_line=None, first_data_line="2024,01,01,00,00,00,1,2,3,4,5,6,12.5,25.0"
    )

    stages = []
    result = csv_load._repair_after_probe(raw, probe, on_stage=lambda d, a=0, b=0: stages.append((d, a, b)))

    # The long clean phase must publish live stage.file_repair progress, so the
    # GUI captions name the repair instead of the stale generating stage.
    assert stages and stages[0] == ("stage.file_repair", 0, stages[0][2]) and stages[0][2] > 0
    assert all(d == "stage.file_repair" for d, _, _ in stages)
    assert [a for _, a, _ in stages] == sorted(a for _, a, _ in stages), "progress is monotonic"
    assert stages[-1][1] == stages[-1][2], "progress reaches 100%"
    assert result is not None, "the corrected file is created for the probe to reread"
    new_at = result[0]
    assert tcm_instrument.is_corrected_name(new_at.name), f"not a corrected name: {new_at.name}"
    assert new_at.is_file() and not raw.exists(), "the raw became the corrected file, no copy"
    assert b"1905" not in new_at.read_bytes(), "the inverted edge is dropped at creation"
    assert result[1] is None, "no span is computed without the full scan"


def test_resolve_trusts_until_a_defect_and_resets_on_change(tmp_path):
    """A healthy ``@`` is trusted by name; only a seen defect demotes that exact version."""
    src = _raw(tmp_path)
    _load(src)
    at = _corrected(src)
    assert csv_load.resolve_csv_source(at)[2] is True
    csv_load.set_verdict(at, csv_load.Verdict.NEEDS_REPAIR)
    assert csv_load.resolve_csv_source(at)[2] is False, "a defect demotes this exact file version"
    at.write_bytes(at.read_bytes() + b"\n")  # new size ⇒ new cache key
    assert csv_load.resolve_csv_source(at)[2] is True, "a changed file is trusted again"


def test_needs_repair_corrected_file_is_refiltered_into_same_diff(tmp_path):
    """A demoted ``@`` is refiltered into the same lineage and never copied to a ``-1`` name."""
    src = _raw(tmp_path)
    _load(src)
    at = _corrected(src)
    head, *rows = at.read_bytes().splitlines(keepends=True)
    at.write_bytes(b"".join([head, b"1,2,3,4,5,6,7,8,9,10,11,12,13,14,15\n", *rows]))  # too many fields
    assert repair.has_undo_diff(at) is None
    csv_load.set_verdict(at, csv_load.Verdict.NEEDS_REPAIR)

    chunks = _load(at)
    assert _rows(chunks) == 3, "the refiltered file serves all good rows"
    assert not list(tmp_path.glob("*@*-1*")), "no numbered @ copy"
    assert (lineage := repair.has_undo_diff(at)) is not None and lineage.is_file(), "one merged lineage"
    assert csv_load.verdict_for(at) is csv_load.Verdict.OK
