"""Correction helper tests for ``csv_io.correct``."""

from __future__ import annotations

from pathlib import Path

import pytest

from csv_io.correct import correct_txt, f_repl_by_dict, recover_line


@pytest.mark.parametrize(
    "line,pattern,expected,test_description",
    [
        (b"12,34 junk", rb"(?P<keep>\d+,\d+)", b"12,34", "last named group kept"),
        (b"12,34 junk", rb"\d+,\d+", b"12,34", "whole match without a named group"),
        (b"junk", rb"\d+", b"", "no match ⇒ empty"),
    ],
    ids=["named-group", "whole-match", "no-match"],
)
def test_recover_line(line, pattern, expected, test_description):
    assert recover_line(line, pattern) == expected, f"{test_description}: {expected=!r}"


@pytest.mark.parametrize(
    "line,expected,test_description",
    [
        (b"good noise", b"good ", "named group survives, unnamed match drops"),
        (b"noise only", b" only", "unnamed-only match becomes empty"),
    ],
    ids=["named-kept", "unnamed-dropped"],
)
def test_f_repl_by_dict_keeps_named_groups(line, expected, test_description):
    fsub = f_repl_by_dict([rb"(?P<keep>good)", rb"noise"], binary_str=True)
    assert fsub(line) == expected, f"{test_description}: {expected=!r}, {fsub(line)!r}"


def test_correct_txt_writes_filtered_output(tmp_path: Path):
    source = tmp_path / "raw.csv"
    source.write_bytes(b"h1\nh2\ngood\nnoise\n")
    out = correct_txt(source, dir_out=tmp_path / "clean", sub_str_list=[rb"(?P<keep>good)"])
    assert out.is_file(), f"corrected file missing: {out}"
    assert b"good" in out.read_bytes(), f"named match was not preserved: {out.read_bytes()!r}"
