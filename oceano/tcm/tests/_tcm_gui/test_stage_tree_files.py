"""Stage-tree file icons: glyph choice, existence warnings, journal extraction."""

from __future__ import annotations

import logging

import pytest

from tcm.states import HIER
from tcm_gui._i18n import STRINGS
from tcm_gui.journal import Reader
from tcm_gui.stage_tree import FileRoots, StageTree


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
    tree.reset(["load", "coefs", "proc", "write"], ["NC", "TSV"])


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
    path.write_text("x", encoding="utf-8")
    _plan(tree)
    tree.set_files("s4:NC", [path])

    assert tree.item("s4:NC", "text") == f"NC {icon}", f"{comment}: {tree.item('s4:NC', 'text')!r}"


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

    tsv, nc = tmp_path / "a.tsv", tmp_path / "b.nc"
    tsv.write_text("x", encoding="utf-8")
    nc.write_text("x", encoding="utf-8")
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
    nc = tmp_path / "proc.nc"
    nc.write_text("x", encoding="utf-8")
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
    """After a journal restore, saved/read names populate Load.Read/Write rows."""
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
                f"[## Probe i90{HIER}Load] Loading {source.name}",
                f"[### Probe i90{HIER}Load{HIER}Read] reading",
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

    assert tree.item("s1:read", "text") == "Read \u25aa", "existing non-planned input uses ▪"
    assert tree.item("s4:NC", "text") == "NC \U0001f9ca", "existing planned NetCDF uses 🧊"
    assert tree.item("s4:TSV", "text") == "TSV \U0001f4c4", "existing planned TSV uses 📄"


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
