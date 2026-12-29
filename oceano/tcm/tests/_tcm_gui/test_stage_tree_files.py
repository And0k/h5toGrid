"""Stage-tree file icons: glyph choice, existence warnings, journal extraction."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from tcm import _constants
from tcm.states import HIER
from tcm_gui._i18n import STRINGS
from tcm_gui.journal import Reader
from tcm_gui.stage_tree import FileRoots, StageTree

_TBL = "incl90"  # StageTree fixtures use pcid i90


def _write_nc(path: Path, *groups: str) -> Path:
    """Write a minimal NC/HDF5 stand-in with root table *groups*."""
    if _constants.H5_AVAILABLE:
        import h5py

        with h5py.File(path, "w") as f:
            for group in groups or (_TBL,):
                f.create_group(group)
    else:
        path.write_text("x", encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def root(_session_tk_root):
    """Reuse the session Tk interpreter — a second root is unreliable in tests."""
    if _session_tk_root is None:
        pytest.skip("Tk not available")
    return _session_tk_root


@pytest.fixture()
def tree(root):
    widget = StageTree(root, "i90", lambda *_args: None)
    try:
        yield widget
    finally:
        widget.destroy()


def _plan(tree: StageTree) -> None:
    tree.reset(["raw", "coefs", "proc", "write"], ["NC", "TSV"])


@pytest.mark.parametrize(
    ("name", "icon", "comment"),
    [
        ("230101_0000@i90.tsv", "\U0001f4c4", "text output uses the page glyph"),
        ("proc.nc", "\U0001f9ca", "netCDF output uses the ice-cube glyph"),
    ],
    ids=["text", "netcdf"],
)
def test_file_icons_use_text_and_netcdf_glyphs(tree, tmp_path, name, icon, comment):
    """Existing planned files get their type glyph after the row text."""
    path = tmp_path / name
    if path.suffix.lower() in _constants.EXT_BINARY:
        _write_nc(path)
    else:
        path.write_text("x", encoding="utf-8")
    _plan(tree)
    tree.set_files("s4:NC", [path])

    assert tree.item("s4:NC", "text") == f"NC {icon}", f"{comment}: {tree.item('s4:NC', 'text')!r}"


@pytest.mark.skipif(not _constants.H5_AVAILABLE, reason="needs HDF5 group access")
@pytest.mark.parametrize(
    ("groups", "icon"),
    [
        (("incl_p05",), "\u25c7"),
        ((_TBL,), "\U0001f9ca"),
        (("i90",), "\U0001f9ca"),
        (("i90bin600s",), "\U0001f9ca"),
        (("i",), "\U0001f9ca"),
        (("i_bin600s",), "\U0001f9ca"),
    ],
    ids=["other-probe-only", "raw-table", "proc-noavg", "proc-binned", "combined-noavg", "combined-binned"],
)
def test_nc_icon_requires_the_probe_group(tree, tmp_path, groups, icon):
    """Every NC role's group name counts: raw table, pcid, binned pcid, combined type."""
    nc = _write_nc(tmp_path / "shared.raw.nc", *groups)
    _plan(tree)

    tree.set_files("s4:NC", [nc])

    assert tree.item("s4:NC", "text") == f"NC {icon}", (
        "the existing-file glyph needs a group holding this probe's data, not just the file"
    )


@pytest.mark.skipif(not _constants.H5_AVAILABLE, reason="needs HDF5 group access")
def test_journal_proc_noavg_group_is_existing(tree, tmp_path):
    """A shared *.proc_noAvg.nc holding the probe's pcid group renders 🧊, not 💠."""
    data = tmp_path / "data"
    data.mkdir()
    proc = _write_nc(data / "260502.proc_noAvg.nc", "i90")
    log_dir = data / "cfg_proc" / "log" / "run1"
    log_dir.mkdir(parents=True)
    (log_dir / "proc.log").write_text(
        "\n".join(
            (
                "[# Probe i90]",
                f"[## Probe i90{HIER}Write]",
                f"[### Probe i90{HIER}Write{HIER}NC] Stored processed in {proc.name}//i90 (group=i90)",
            )
        ),
        encoding="utf-8",
    )
    reader = Reader.open(data)
    _plan(tree)
    tree.set_planned_files([proc])

    tree.set_files_from_log(reader, "i90", FileRoots(raw=(str(data / "_raw"),), db=(str(data),)))

    assert tree.item("s4:NC", "text") == "NC \U0001f9ca", (
        "an existing pcid group in proc_noAvg must not read as a missing file"
    )


def test_missing_at_with_raw_sibling_is_not_missing(tree, tmp_path, caplog):
    """A planned ``@`` file absent while its raw sibling exists is generatable, not missing."""
    (tmp_path / "INKL_090.TXT").write_text("x", encoding="utf-8")
    at = tmp_path / "@i_90.txt"
    _plan(tree)
    with caplog.at_level(logging.WARNING, logger="tcm_gui.stage_tree"):
        tree.set_expected_files("s1", [str(at)])
    assert tree.item("s1", "tags") != ("warning",), (
        f"missing @ with a raw sibling must not warn: {tree.item('s1', 'tags')=}"
    )
    assert not any("expected file(s) missing" in r.getMessage() for r in caplog.records), (
        f"no missing-file warning may fire: {[r.getMessage() for r in caplog.records]!r}"
    )


def test_missing_expected_file_warns_row_and_logs(tree, caplog):
    """A missing planned file without journal provenance paints warning and uses ◇."""
    _plan(tree)
    with caplog.at_level(logging.WARNING, logger="tcm_gui.stage_tree"):
        tree.set_expected_files("s4:NC", ["missing.nc"])

    assert tree.item("s4:NC", "tags") == ("warning",), "missing file must mark the row warning"
    assert tree.item("s4:NC", "text") == "NC \u25c7", "planned missing file uses the journal diamond"
    assert any("missing.nc" in record.getMessage() for record in caplog.records), (
        f"the missing path must be logged - {[r.getMessage() for r in caplog.records]!r}"
    )


def test_icon_hit_test_ignores_the_label_and_targets_each_icon(tree, tmp_path, monkeypatch):
    """The label is plain text; every visible icon owns its own path."""
    from tkinter import font as tkfont
    from tkinter import ttk

    tsv, nc = tmp_path / "a.tsv", _write_nc(tmp_path / "b.nc")
    tsv.write_text("x", encoding="utf-8")
    _plan(tree)
    tree.set_files("s1", [tsv, nc])
    monkeypatch.setattr(tree, "bbox", lambda _iid: (0, 0, 300, 20))
    monkeypatch.setattr(tree, "identify_element", lambda x, _y: "text" if x >= 20 else "")
    font = tkfont.Font(font=ttk.Style(tree).lookup("Stage.Treeview", "font") or "TkDefaultFont")
    left, prefix = 20, font.measure("Load ")

    assert tree.file_at("s1", left + 2) is None, "the label text must not be a file link"
    assert tree.file_at("s1", left + prefix) == str(tsv), "the first glyph must own its file"
    assert tree.file_at("s1", left + prefix + font.measure("\U0001f4c4")) == str(nc), (
        "the second glyph must own the next file"
    )


def test_live_done_record_attaches_saved_file_icon(tree, tmp_path):
    """A live Write-done record carries the saved path, so icons appear after a run."""
    nc = _write_nc(tmp_path / "proc.nc")
    _plan(tree)
    record = logging.LogRecord(
        "tcm.run_processing",
        logging.INFO,
        __file__,
        1,
        f"Persisted i90 (1 NC bins); saved: {nc}",
        None,
        None,
    )
    record.stage_prefix = f"Probe i90{HIER}Write done"
    record.stage_fresh = 1
    record.boundary_msg = ""

    tree.observe(record)

    assert tree.item("s4:NC", "text") == "NC \U0001f9ca", "live saved file uses the config type glyph"


@pytest.mark.parametrize(
    ("stage", "suffix", "root_name", "comment"),
    [
        ("write", ".tsv", "text", "Write TSV must resolve under text_path"),
        ("write", ".nc", "db", "Write NC must resolve under the proc DB directory"),
        ("load", ".txt", "raw", "Load input must resolve under the _raw anchor"),
    ],
    ids=["write-tsv-text", "write-nc-db", "load-raw"],
)
def test_missing_logged_path_uses_the_documented_root(tmp_path, stage, suffix, root_name, comment):
    """Missing files keep the documented root for their row, not a sibling guess."""
    data = tmp_path / "data"
    roots = {
        "raw": data / "_raw",
        "text": data / "text_output",
        "db": data,
    }
    for root in roots.values():
        root.mkdir(parents=True, exist_ok=True)
    token = f"230811_1622@i_p05{suffix}"
    file_roots = FileRoots(raw=(str(roots["raw"]),), text=(str(roots["text"]),), db=(str(roots["db"]),))

    actual = StageTree._resolve_log_path(token, file_roots, stage)

    expected = (roots[root_name] / token).absolute()
    assert actual == str(expected), f"{comment}: {actual!r} != {expected!r}"


def test_logged_files_attach_to_the_matching_rows(tree, tmp_path):
    """After a journal restore, saved/read names populate Raw/Write rows."""
    source = tmp_path / "i90.TXT"
    source.write_text("x", encoding="utf-8")
    nc = tmp_path / "proc.nc"
    nc.write_text("x", encoding="utf-8")
    tsv = tmp_path / "230101_0000@i90.tsv"
    tsv.write_text("x", encoding="utf-8")
    log_dir = tmp_path / "cfg_proc" / "log" / "run1"
    log_dir.mkdir(parents=True)
    (log_dir / "proc.log").write_text(
        "\n".join(
            (
                "[# Probe i90]",
                f"[## Probe i90{HIER}Raw] Loading {source.name}",
                f"[### Probe i90{HIER}Raw{HIER}Time correction] reading",
                f"[## Probe i90{HIER}Write]",
                f"[### Probe i90{HIER}Write{HIER}NC] Stored processed in {nc} (group=x)",
                f"[### Probe i90{HIER}Write{HIER}TSV] Saved TSV i90 to {tsv.name}",
            )
        ),
        encoding="utf-8",
    )
    reader = Reader.open(tmp_path)
    _plan(tree)
    tree.set_planned_files([nc, tsv])

    tree.set_files_from_log(reader, "i90", [str(tmp_path)])

    assert tree.item("s1", "text") == "Raw \u25aa", "existing non-planned input uses ▪"
    assert tree.item("s4:NC", "text") == "NC \U0001f9ca", "existing planned NetCDF uses 🧊"
    assert tree.item("s4:TSV", "text") == "TSV \U0001f4c4", "existing planned TSV uses 📄"


def test_planned_raw_nc_attaches_to_raw_save(tree, tmp_path):
    """The raw archive is owned by Raw›Save, not Write›NC."""
    raw = _write_nc(tmp_path / "240730.raw.nc")
    _plan(tree)

    tree.set_planned_files([raw], raw_nc=[raw])

    assert tree.item("s1:save", "text") == "Save \U0001f9ca", (
        "existing planned raw archive uses the NetCDF glyph on its writer row"
    )
    assert tree.files_at("s4:NC") == [], "the raw archive must not be grouped with Write NC outputs"


def test_planned_groups_attach_without_a_journal(tree, tmp_path):
    """Config-planned input/NC/TSV/VSZ exist on their rows even with no journal."""
    source = tmp_path / "probe.txt"
    source.write_text("x", encoding="utf-8")
    nc = _write_nc(tmp_path / "shared.proc_noAvg.nc")
    tsv = tmp_path / "230101_0000@i90.tsv"
    tsv.write_text("x", encoding="utf-8")
    vsz = tmp_path / "@i90.vsz"
    vsz.write_text("x", encoding="utf-8")
    _plan(tree)

    tree.set_planned_files(
        [source, nc, tsv, vsz],
        groups={"input": [source], "nc": [nc], "tsv": [tsv], "vsz": [vsz]},
    )

    assert tree.item("s1", "text") == "Raw \U0001f4c4", "planned input must show on Raw›Read"
    assert tree.item("s4:NC", "text") == "NC \U0001f9ca", "planned NC must show without journal"
    assert tree.item("s4:TSV", "text") == "TSV \U0001f4c4", "planned TSV must show without journal"
    assert tree.files_at("s4") == [str(vsz)], "planned VSZ belongs to the Write row"


def test_new_planned_set_replaces_config_only_files(tree, tmp_path):
    """A refreshed config drops the old planned NC but keeps journal provenance."""
    old = _write_nc(tmp_path / "old.proc_noAvg.nc")
    new = _write_nc(tmp_path / "new.proc_noAvg.nc")
    _plan(tree)
    tree.set_planned_files([old], groups={"nc": [old]})

    tree.set_planned_files([new], groups={"nc": [new]})

    assert tree.files_at("s4:NC") == [str(new)], "the stale config-only path must disappear"


def test_planned_and_journal_files_merge_without_dropping_or_duplicating(tree, tmp_path):
    """A journal replay unions by path: two planned NC files stay two, not one."""
    nc1 = _write_nc(tmp_path / "a.proc_noAvg.nc")
    nc2 = _write_nc(tmp_path / "b.proc_noAvg.nc")
    log_dir = tmp_path / "cfg_proc" / "log" / "run1"
    log_dir.mkdir(parents=True)
    (log_dir / "proc.log").write_text(
        "\n".join(
            (
                "[# Probe i90]",
                f"[## Probe i90{HIER}Write]",
                f"[### Probe i90{HIER}Write{HIER}NC] Stored processed in {nc1.name} (group=incl90)",
            )
        ),
        encoding="utf-8",
    )
    reader = Reader.open(tmp_path)
    _plan(tree)
    tree.set_planned_files([nc1, nc2], groups={"nc": [nc1, nc2]})

    tree.set_files_from_log(reader, "i90", FileRoots(db=(str(tmp_path),)))

    assert tree.files_at("s4:NC") == [str(nc1), str(nc2)], (
        "journal merge must keep the second planned file and not repeat the first"
    )


def test_reset_can_keep_planned_groups(tree, tmp_path):
    """A restore reset keeps planned groups when the caller asks for it."""
    nc = _write_nc(tmp_path / "shared.proc_noAvg.nc")
    _plan(tree)
    tree.set_planned_files([nc], groups={"nc": [nc]})

    tree.reset(["raw", "coefs", "proc", "write"], ["NC"], preserve_planned=True)

    assert tree.files_at("s4:NC") == [str(nc)], "preserve_planned must reattach the NC group"


def test_journal_raw_nc_attaches_to_raw_save_under_raw_root(tree, tmp_path):
    """A Raw›Save line names the raw archive; it resolves under the raw anchor."""
    data = tmp_path / "data"
    raw_dir, text_dir = data / "_raw", data / "text_output"
    raw_dir.mkdir(parents=True)
    log_dir = data / "cfg_proc" / "log" / "run1"
    log_dir.mkdir(parents=True)
    name = "240730.raw.nc"
    (log_dir / "proc.log").write_text(
        "\n".join(
            (
                "[# Probe i90]",
                f"[## Probe i90{HIER}Coefficients]",
                f"[### Probe i90{HIER}Raw{HIER}Save] Coefs saved to {name}//incl_p5: 3 datasets",
            )
        ),
        encoding="utf-8",
    )
    reader = Reader.open(data)
    expected = (raw_dir / name).absolute()
    _plan(tree)
    tree.set_planned_files([expected])

    tree.set_files_from_log(
        reader,
        "i90",
        FileRoots(raw=(str(raw_dir),), text=(str(text_dir),), db=(str(data),)),
    )

    assert tree.files_at("s1:save") == [str(expected)], "raw archive must resolve under the raw anchor"
    assert tree.item("s1:save", "text") == "Save \U0001f4a0", (
        "planned missing journal raw NC uses the journal diamond"
    )


def test_coefficients_save_ignores_the_coef_source_h5(tree, tmp_path):
    """Stage-level coef-source names must not land on Raw›Save."""
    data = tmp_path / "data"
    raw_dir = data / "_raw"
    raw_dir.mkdir(parents=True)
    source_h5 = tmp_path / "calibration.h5"
    source_h5.write_text("x", encoding="utf-8")
    log_dir = data / "cfg_proc" / "log" / "run1"
    log_dir.mkdir(parents=True)
    name = "240730.raw.nc"
    (log_dir / "proc.log").write_text(
        "\n".join(
            (
                "[# Probe i90]",
                f"[## Probe i90{HIER}Coefficients] Coef sources for incl76: from file={source_h5} (0)",
                f"[### Probe i90{HIER}Coefficients{HIER}Prepare] preparing",
                f"[### Probe i90{HIER}Raw{HIER}Save] Coefs saved to {name}//incl_p5: 3 datasets",
            )
        ),
        encoding="utf-8",
    )
    reader = Reader.open(data)
    expected = (raw_dir / name).absolute()
    _plan(tree)
    tree.set_planned_files([expected])

    tree.set_files_from_log(reader, "i90", FileRoots(raw=(str(raw_dir),), db=(str(data),)))

    assert tree.files_at("s1:save") == [str(expected)], "only files written by Raw›Save belong on its row"


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("230101_0000@i90.tsv", "kind_text"),
        ("proc.nc", "kind_binary"),
        ("@i90.vsz", "kind_vsz"),
    ],
    ids=["text", "netcdf", "vsz"],
)
def test_file_status_kind_variants(tree, name, key):
    """The first status part is the file-kind i18n variant."""
    assert StageTree._file_kind_key(name) == f"stage_tree.file_status.{key}", (
        f"{name} must map to its own kind suffix"
    )


def test_status_text_appends_i18n_suffix_for_icons(tree, tmp_path):
    """Hover text is the full path plus the localized icon-state description."""
    planned = tmp_path / "planned.tsv"
    planned.write_text("x", encoding="utf-8")
    historical = tmp_path / "historical.tsv"
    historical.write_text("x", encoding="utf-8")
    _plan(tree)
    tree.set_files("s4:TSV", [planned])
    tree.set_files("s1", [historical], source="journal")

    assert tree.file_status_text(planned) == (
        f"{planned} — {STRINGS['stage_tree.file_status.kind_text']}, "
        f"{STRINGS['stage_tree.file_status.exists']}, {STRINGS['stage_tree.file_status.planned']}"
    ), "planned existing file must append kind, existence, and plan suffixes"
    assert tree.file_status_text(historical) == (
        f"{historical} — {STRINGS['stage_tree.file_status.kind_text']}, "
        f"{STRINGS['stage_tree.file_status.exists']}, {STRINGS['stage_tree.file_status.unplanned']}"
    ), "historical existing file must append kind, existence, and plan suffixes"


def test_journal_missing_planned_file_is_both(tree, tmp_path):
    """A planned name that is missing but present in the journal uses 💠."""
    tsv = tmp_path / "230101_0000@i90.tsv"
    log_dir = tmp_path / "cfg_proc" / "log" / "run1"
    log_dir.mkdir(parents=True)
    (log_dir / "proc.log").write_text(
        "\n".join(
            (
                "[# Probe i90]",
                f"[## Probe i90{HIER}Write]",
                f"[### Probe i90{HIER}Write{HIER}TSV] Saved TSV i90 to {tsv.name}",
            )
        ),
        encoding="utf-8",
    )
    reader = Reader.open(tmp_path)
    _plan(tree)
    tree.set_planned_files([tsv])

    tree.set_files_from_log(reader, "i90", [str(tmp_path)])

    assert tree.item("s4:TSV", "text") == "TSV \U0001f4a0", "planned missing journal TSV uses 💠"
    assert tree.file_status_text(tsv) == (
        f"{tsv} — {STRINGS['stage_tree.file_status.kind_text']}, "
        f"{STRINGS['stage_tree.file_status.missing']}, "
        f"{STRINGS['stage_tree.file_status.planned']}, "
        f"{STRINGS['stage_tree.file_status.journal']}"
    ), "missing planned journal file must name its journal provenance"
