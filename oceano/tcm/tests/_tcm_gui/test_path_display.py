"""POSIX display of full paths: separators are converted, regex text is not."""

from __future__ import annotations

import pytest

from tcm_gui._path_display import display_path


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, ""), ("", "")],
    ids=["none", "empty"],
)
def test_display_path(value, expected):
    assert display_path(value) == expected, f"display_path({value!r})"


def test_display_path_windows_separators(tmp_path):
    # tmp/ does not exist on disk: separators after the existing root still become /
    raw = str(tmp_path) + r"\tmp\I_058.TXT"
    assert display_path(raw) == f"{tmp_path.as_posix()}/tmp/I_058.TXT", f"display_path({raw!r})"


def test_display_path_escaped_dot_keeps_escape(tmp_path):
    # tmp/ does not exist on disk: separator becomes /, the \. escape stays
    raw = str(tmp_path) + r"\tmp\I_058\.TXT"
    assert display_path(raw) == rf"{tmp_path.as_posix()}/tmp/I_058\.TXT", f"display_path({raw!r})"


def test_display_path_posix_unchanged(tmp_path):
    raw = f"{tmp_path.as_posix()}/tmp/@i_58.txt"
    assert display_path(raw) == raw, f"display_path({raw!r})"


def test_display_path_existing_dir(tmp_path):
    assert display_path(tmp_path) == tmp_path.as_posix(), "existing paths render verbatim"


def test_display_path_composite_under_existing_dir(tmp_path):
    actual = display_path(str(tmp_path / r"(I_058|I_060).TXT"))
    assert actual == f"{tmp_path.as_posix()}/(I_058|I_060).TXT", f"composite pattern kept: {actual!r}"


def test_display_path_relative_pattern_keeps_root_relative(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no sub/ on disk here: the split must not depend on cwd content
    actual = display_path(r"sub\I_058\.TXT")
    assert actual == r"sub/I_058\.TXT", f"relative root stays relative: {actual!r}"
