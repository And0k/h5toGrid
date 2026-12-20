"""Tests for `utils.paths` path-pattern splitting and Windows-input normalisation."""

from pathlib import PurePosixPath

import pytest

from utils import paths


class TestSplitPathPattern:
    """The core splitter accepts POSIX separators only; ``\\`` is regex text."""

    def test_existing_file(self, tmp_path):
        f = tmp_path / "I_058.TXT"
        f.write_text("")
        assert paths.split_path_pattern(f) == (PurePosixPath(tmp_path.as_posix()), r"I_058\.TXT")

    def test_existing_dir(self, tmp_path):
        assert paths.split_path_pattern(tmp_path) == (PurePosixPath(tmp_path.as_posix()), "")

    def test_escaped_dot_is_not_a_separator(self, tmp_path):
        actual = paths.split_path_pattern(f"{tmp_path.as_posix()}/I_058\\.TXT")
        assert actual == (PurePosixPath(tmp_path.as_posix()), r"I_058\.TXT"), (
            f"escaped dot must stay in the pattern: {actual!r}"
        )

    def test_names_starting_with_special_chars(self, tmp_path):
        d = tmp_path / "([@ data)"
        d.mkdir()
        f = d / "(probe).TXT"
        f.write_text("")
        assert paths.split_path_pattern(f) == (PurePosixPath(d.as_posix()), r"\(probe\)\.TXT")
        actual = paths.split_path_pattern(f"{d.as_posix()}/(x|y).TXT")
        assert actual == (PurePosixPath(d.as_posix()), "(x|y).TXT"), (
            f"a special-named directory is an ordinary root: {actual!r}"
        )

    def test_composite_after_existing_dir(self, tmp_path):
        sub = tmp_path / "sub"
        sub.mkdir()
        pattern = f"({sub.name}/a.TXT|b.TXT)"
        assert paths.split_path_pattern(f"{tmp_path.as_posix()}/{pattern}") == (
            PurePosixPath(tmp_path.as_posix()),
            pattern,
        )

    def test_no_existing_prefix_splits_at_last_separator(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        actual = paths.split_path_pattern("no/such/dir/f.TXT")
        assert actual == (PurePosixPath("no/such/dir"), "f.TXT"), f"deterministic fallback: {actual!r}"

    def test_bare_pattern_uses_cwd(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert paths.split_path_pattern("*.TXT") == (PurePosixPath(tmp_path.as_posix()), "*.TXT")

    def test_path_root_never_parses_pattern_text(self, tmp_path):
        raw = str(tmp_path / r"(I_058\.TXT|I_060\.TXT)")
        assert paths.path_root(raw) == PurePosixPath(tmp_path.as_posix()), "group is not a directory"


class TestPathStr:
    """A selection renders as one readable string: no tuple/class repr in logs."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (PurePosixPath("B:/data"), "B:/data"),
            ((PurePosixPath("B:/data"), ""), "B:/data"),
            ((PurePosixPath("B:/data"), r"@i_p6\.txt"), r"B:/data/@i_p6\.txt"),
        ],
        ids=["path", "dir-selection", "pattern"],
    )
    def test_path_str(self, value, expected):
        assert paths.path_str(value) == expected


class TestNormalizeUserPath:
    """Original user input: Windows separators become ``/`` unless they escape regex text."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (r"B:\data\I_058\.TXT", r"B:/data/I_058\.TXT"),
            (r"B:\data\sub", "B:/data/sub"),
            (r"B:\data\*i*.txt", "B:/data/*i*.txt"),
            (r"\\server\share\f.txt", "//server/share/f.txt"),
            (r"C:\\data", "C:/data"),
            (r"B:/data/I_058\.TXT", r"B:/data/I_058\.TXT"),
        ],
        ids=["escaped-dot", "windows", "glob-wildcard", "unc", "double-sep", "posix"],
    )
    def test_normalize(self, raw, expected):
        assert paths.normalize_user_path(raw) == expected

    def test_split_user_path_pattern_windows_input(self, tmp_path):
        raw = str(tmp_path / r"I_058\.TXT")  # Path renders Windows separators
        actual = paths.split_user_path_pattern(raw)
        assert actual == (PurePosixPath(tmp_path.as_posix()), r"I_058\.TXT"), (
            f"Windows input must split like POSIX: {actual!r}"
        )

    def test_split_user_path_pattern_keeps_group_after_separator(self, tmp_path):
        """``...\\run\\(a|b).yaml``: the ``\\(`` is a separator + group, not an escape."""
        raw = str(tmp_path / "(a|b).yaml")
        actual = paths.split_user_path_pattern(raw)
        assert actual == (PurePosixPath(tmp_path.as_posix()), "(a|b).yaml"), f"group preserved: {actual!r}"
