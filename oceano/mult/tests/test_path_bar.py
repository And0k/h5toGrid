"""Path bar: pure helpers behind the browse + recents + commit→scan row.

Tk source: ``tcm_gui/_path_field.py`` (dual placeholders, commit→rescan),
``tcm_gui/_browse_button.py`` (one button; Shift-at-click picks files vs directory
dialog), ``tcm_gui/_numbered_dropdown.py`` (recents with ``n/N`` caption).

Web adaptation (no Shift key, no OS-native dialog): a single Browse button opens a
``panel.widgets.FileSelector`` with ``only_files=False`` — directories are
selectable values, ``file_pattern`` narrows the listing, ``value: list[str]``
carries multi-select. Intent is expressed by *what was picked*, not by a modifier:
see `path bar without a mode toggle`_.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mult import path_bar


@pytest.mark.parametrize(
    ("has_files", "expected"),
    [
        pytest.param(False, "D:/data/_raw/*i*.txt", id="directory"),
        pytest.param(True, "D:/data/_raw/(i*file1[.]txt|i*file2[.]txt)", id="multi-file"),
    ],
)
def test_placeholder_pair_mirrors_tk_modes(has_files: bool, expected: str) -> None:
    """The two hints the Tk field swaps between: a mask, and the alternation syntax."""
    assert path_bar.placeholder_for(has_files) == expected


@pytest.mark.parametrize(
    ("has_files", "admits_yaml"),
    [
        pytest.param(True, True, id="files-listing-admits-yaml"),
        pytest.param(False, False, id="dir-listing-does-not"),
    ],
)
def test_files_listing_admits_yaml_while_dirs_listing_does_not(has_files: bool, admits_yaml: bool) -> None:
    """The Tk ``SEARCH_FILETYPES`` / ``DATA_FILETYPES`` split."""
    assert (".yaml" in path_bar.file_filter_for(has_files)) is admits_yaml


@pytest.mark.parametrize(
    ("picked", "expected"),
    [
        pytest.param(["D:/data/_raw"], "D:/data/_raw", id="single-dir"),
        pytest.param(
            ["D:/data/_raw/i_p01 - (tube).txt"], "D:/data/_raw/i_p01 - (tube).txt", id="single-file"
        ),
        pytest.param(["a.txt", "b.txt"], "(a.txt|b.txt)", id="two-files"),
        pytest.param(["a.txt", "b.txt", "c.txt"], "(a.txt|b.txt|c.txt)", id="three-files"),
        pytest.param([], "", id="nothing-picked"),
    ],
)
def test_a_pick_becomes_the_path_text(picked: list, expected: str) -> None:
    """One pick is the path itself; several are the alternation the pipeline parses."""
    assert path_bar.join_pick(picked) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param("", None, id="empty"),
        pytest.param("(a.txt|b.txt)", None, id="multi-file-has-no-single-parent"),
        pytest.param("D:/nowhere/at/all", None, id="missing-path-keeps-the-listing"),
    ],
)
def test_browsed_dir_declines_when_there_is_nothing_to_open(value: str, expected: str | None) -> None:
    assert path_bar.browsed_dir(value) == expected


def test_push_recent_dedups_moves_first_and_caps() -> None:
    recents = ["b", "a"]
    assert path_bar.push_recent(recents, "a") == ["a", "b"]
    full = [f"p{i}" for i in range(10)]
    assert path_bar.push_recent(full, "new") == ["new", *full[:9]]


def test_absent_path_is_not_present(tmp_path) -> None:
    assert not path_bar.is_path_present("")
    assert not path_bar.is_path_present(str(tmp_path / "missing"))
    assert path_bar.is_path_present(str(tmp_path))


def _parts(bar) -> tuple:
    """``build_path_bar``'s ``(text, browse)`` row and the hidden dialog row.

    Unwraps through the bordered group too, so a layout change here is a deliberate edit
    of the test rather than a silent failure.  The history lives in ``text.options`` — the
    directory field *is* the dropdown — so there is no separate recents widget to return.
    """
    dialog = bar.root[1]
    text, browse = bar.root[0][0].objects
    return text, browse, dialog


def test_widget_pick_and_enter_reach_on_commit() -> None:
    pytest.importorskip("panel", reason="panel is not in this environment")
    seen: list[str] = []
    bar = path_bar.build_path_bar(seen.append)
    text, _browse, dialog = _parts(bar)
    files = dialog[1]
    files.value = ["a.txt", "b.txt"]
    dialog[2][1].clicks += 1  # ✔ Pick
    assert seen[-1] == "(a.txt|b.txt)" and text.value == "(a.txt|b.txt)"
    text.value = "D:/typed"  # Enter-equivalent: param watch fires
    assert seen[-1] == "D:/typed"


def test_the_history_is_the_directory_field_own_dropdown() -> None:
    """One control, not two: the field filters the history, so nothing is shown unactivated.

    A separate ``Select`` kept its own value, displayed a path the user never chose, and needed
    a re-entrancy flag plus an echo guard — all of it removed with the second widget.
    """
    pytest.importorskip("panel", reason="panel is not in this environment")
    seen: list[str] = []
    bar = path_bar.build_path_bar(seen.append, recents=["D:/old", "D:/older"])
    text, _browse, _dialog = _parts(bar)
    assert list(text.options) == ["D:/old", "D:/older"]  # loaded at compose
    text.value = "D:/typed"  # committing adds to the list without touching `value`
    assert seen[-1] == "D:/typed" and next(iter(text.options)) == "D:/typed"


def test_mask_box_drives_the_listing_pattern() -> None:
    pytest.importorskip("panel", reason="panel is not in this environment")
    bar = path_bar.build_path_bar(lambda _v: None)
    _text, _browse, dialog = _parts(bar)
    files, mask_row = dialog[1], dialog[2]
    mask_row[0].value = "*.yaml"
    assert files.file_pattern == "*.yaml"


def test_the_file_browser_is_hidden_until_browse_is_pressed() -> None:
    """It took a full pane inline for a control used once per session."""
    pytest.importorskip("panel", reason="panel is not in this environment")
    bar = path_bar.build_path_bar(lambda _v: None)
    _text, browse, dialog = _parts(bar)
    assert not dialog.visible
    browse.clicks += 1
    assert dialog.visible  # the button reveals it
    browse.clicks += 1
    assert not dialog.visible  # and hides it again


def test_a_pick_closes_the_browser() -> None:
    pytest.importorskip("panel", reason="panel is not in this environment")
    bar = path_bar.build_path_bar(lambda _v: None)
    _text, browse, dialog = _parts(bar)
    browse.clicks += 1
    dialog[1].value = ["dir"]
    dialog[2][1].clicks += 1
    assert not dialog.visible


def test_the_file_tree_follows_the_typed_directory(tmp_path) -> None:
    """Typing a path must move the browser — otherwise the tree answers a stale question."""
    pytest.importorskip("panel", reason="panel is not in this environment")
    raw = tmp_path / "_raw"
    raw.mkdir()
    bar = path_bar.build_path_bar(lambda _v: None)
    _text, browse, dialog = _parts(bar)
    browse.clicks += 1
    bar.text.value = str(raw)
    assert dialog[1].directory == str(raw)


def test_the_browser_is_never_locked_to_the_workbench_folder(tmp_path) -> None:
    """``root_directory`` defaults to the *initial* directory — the repo locked the browser.

    With that root, a path on another drive is reverted server-side and comes back from
    the address field concatenated with the workbench path.
    """
    pytest.importorskip("panel", reason="panel is not in this environment")
    raw = tmp_path / "_raw"
    raw.mkdir()
    bar = path_bar.build_path_bar(lambda _v: None)
    _text, _browse, dialog = _parts(bar)
    selector = dialog[1]
    bar.text.value = str(raw)
    assert selector.root_directory == Path(str(raw)).anchor  # re-anchored, not the cwd
    assert selector.directory.startswith(selector.root_directory)


def test_a_path_typed_in_the_browsers_own_address_field_is_accepted(tmp_path) -> None:
    """The same guard governs the browser's address field; ours re-roots before it."""
    pytest.importorskip("panel", reason="panel is not in this environment")
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    second.mkdir()
    bar = path_bar.build_path_bar(lambda _v: None)
    _text, _browse, dialog = _parts(bar)
    selector = dialog[1]
    bar.text.value = str(first)
    selector.directory = str(second)  # what the address field does on Enter
    assert selector.directory == str(second)


@pytest.mark.skipif(not Path("B:/").exists(), reason="no second drive on this machine")
def test_a_second_drive_is_reachable() -> None:
    """The reported failure: a cruise on ``B:`` was refused by the repo-locked root."""
    pytest.importorskip("panel", reason="panel is not in this environment")
    cruise = Path("B:/Cruises/BalticSea/260711_Pionerskiy@i")
    if not cruise.is_dir():
        pytest.skip("cruise directory absent")
    bar = path_bar.build_path_bar(lambda _v: None)
    _text, _browse, dialog = _parts(bar)
    selector = dialog[1]
    bar.text.value = str(cruise)
    assert selector.directory == str(cruise)
    assert selector.root_directory == "B:\\"


def test_the_host_reads_the_field_by_name_not_by_position() -> None:
    """``bar[0]`` became the Row when the layout grew one — Scan/Run read ``.text``."""
    pytest.importorskip("panel", reason="panel is not in this environment")
    bar = path_bar.build_path_bar(lambda _v: None)
    assert bar.text.value == "" and hasattr(bar.text, "value")


@pytest.fixture
def _panel_free():
    pytest.importorskip("panel", reason="panel is not in this environment")


class TestEffectiveValue:
    """What the buttons must read: the field's *live* content, not its last commit.

    Panel's `TextInput` only commits `value` on Enter/blur.  Typing a data path and
    clicking Scan therefore handed the callback an empty `value`, the pipeline fell back to
    `./`, and the reported error named the *code project* instead of the path the user
    typed.  `value_input` is updated per keystroke and is the truth.
    """

    def test_while_typing_the_live_value_wins(self, _panel_free) -> None:
        import panel as pn

        text = pn.widgets.TextInput(value="")
        text.value_input = r"B:\Cruises\BalticSea\260711_Pionerskiy@i"
        assert path_bar.effective(text) == r"B:\Cruises\BalticSea\260711_Pionerskiy@i"

    def test_an_empty_field_falls_back_to_the_committed_value(self, _panel_free) -> None:
        import panel as pn

        text = pn.widgets.TextInput(value=r"D:\data\_raw")
        text.value_input = ""
        assert path_bar.effective(text) == r"D:\data\_raw"

    def test_the_value_is_stripped(self, _panel_free) -> None:
        import panel as pn

        text = pn.widgets.TextInput()
        text.value_input = "  D:/data/_raw  "
        assert path_bar.effective(text) == "D:/data/_raw"

    def test_the_bar_exposes_it_so_no_caller_reads_value_directly(self) -> None:
        assert hasattr(path_bar.PathBar, "effective")


class TestTheBrowsersAnswer:
    """✔ Pick must answer with the path the user is looking at — the reported failure.

    Typing a directory into the browser's *own* address field selects nothing
    (``FileSelector.value`` stays ``[]``), so the pick handler committed ``"``.  An empty
    path is not a path: ``Path("")`` resolves to the process working directory, which is
    the code project, and the pipeline refused it with *"Not a data directory: … is inside
    the code project"* while the log blamed ``find_dir_raw_absolute`` for a path the user
    never typed.
    """

    @pytest.mark.parametrize(
        ("picked", "browsed", "expected"),
        [
            pytest.param(["a.txt"], r"B:\data\_raw", "a.txt", id="a-selected-file-wins"),
            pytest.param(
                [r"B:\data\_raw\i_p01.txt"],
                r"B:\data\_raw",
                r"B:\data\_raw\i_p01.txt",
                id="a-selected-directory-wins",
            ),
            pytest.param(["a.txt", "b.txt"], r"B:\data", "(a.txt|b.txt)", id="a-multi-selection-wins"),
            pytest.param(
                [],
                r"B:\Cruises\BalticSea\260711_Pionerskiy@i",
                r"B:\Cruises\BalticSea\260711_Pionerskiy@i",
                id="navigating-only-commits-the-browsed-directory",
            ),
            pytest.param([], "", "", id="nothing-anywhere-is-empty"),
        ],
    )
    def test_the_selection_wins_and_the_browsed_directory_is_the_fallback(
        self, picked: list, browsed: str, expected: str
    ) -> None:
        assert path_bar.picked_path(picked, browsed) == expected

    def test_typing_a_directory_then_picking_commits_that_directory(self, tmp_path) -> None:
        """The exact reported sequence: address field → Enter → ✔ Pick."""
        pytest.importorskip("panel", reason="panel is not in this environment")
        cruise = tmp_path / "260711_Pionerskiy@i"
        cruise.mkdir()
        committed: list[str] = []
        bar = path_bar.build_path_bar(committed.append)
        _text, _browse, dialog = _parts(bar)
        selector, pick = dialog[1], dialog[2][1]
        bar.text.value = str(cruise)
        selector.directory = str(cruise)  # what the browser's address field does on Enter
        pick.clicks += 1
        # Typing already committed once, and ✔ Pick commits again — idempotent, and the
        # path is the one the user is looking at either way.  What must never appear is "".
        assert committed and set(committed) == {str(cruise)}

    def test_no_interaction_commits_an_empty_path(self, tmp_path) -> None:
        """The invariant behind the bug: ``on_commit`` is never handed ``""``.

        Every route into a commit is exercised — picking with nothing browsed, picking
        after typing then clearing, and pressing Enter on an empty field — because an
        empty path is silently reinterpreted as the process working directory.
        """
        pytest.importorskip("panel", reason="panel is not in this environment")
        cruise = tmp_path / "cruise"
        cruise.mkdir()
        committed: list[str] = []
        bar = path_bar.build_path_bar(committed.append)
        _text, _browse, dialog = _parts(bar)
        selector, pick = dialog[1], dialog[2][1]
        pick.clicks += 1  # Pick with an untouched browser
        bar.text.value = str(cruise)
        selector.directory = str(cruise)
        bar.text.value = ""  # typed, then cleared
        pick.clicks += 1
        bar.text.param.update(value="")  # Enter on an empty field
        assert "" not in committed
