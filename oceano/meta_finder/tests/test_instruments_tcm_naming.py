"""Naming parity for the consolidated TCM instrument spec."""

from __future__ import annotations

from datetime import datetime
from pathlib import PurePath

import pytest

from meta_finder.instruments import tcm


@pytest.mark.parametrize(
    "name,expected_identity,test_description",
    [
        ("@i_p5-press", ("p", 5), "corrected pressure probe with comment"),
        ("INKL_P05_0_v_trube", ("p", 5), "legacy uppercase inclinometer name"),
        ("i_056", ("i", 56), "plain inclinometer with leading zeros"),
        ("voln_v12", ("w", 12), "wave gauge alias"),
        ("130510_i_01", ("i", 1), "date-prefixed source name"),
        ("i*.txt", ("i", 0), "glob pattern keeps probe type without number"),
    ],
    ids=["corrected", "legacy", "zeros", "wave", "prefixed", "glob"],
)
def test_parse_and_probe_identity(name, expected_identity, test_description):
    parts = tcm.parse_name(name)
    probe = tcm.probe_from_name(name)
    assert parts is not None, f"{test_description}: parser returned None for {name!r}"
    assert probe == expected_identity, (
        f"{test_description}: {expected_identity=!r}, got {probe!r} for {name!r}"
    )


@pytest.mark.parametrize(
    "name,expected_model,expected_stem,test_description",
    [
        ("@i_p5-press.TXT", "p", "@i_p5-press", "already canonical keeps shape"),
        ("INKL_P05_0_v_trube.TXT", "p", "@i_p5-0_v_trube", "comment is preserved"),
        ("i_056.txt", "i", "@i_56", "legacy zeros are stripped"),
        ("voln_v12.txt", "w", "@w_12", "wave alias normalizes"),
        ("i*.txt", "i", "@i*", "glob keeps wildcard"),
    ],
    ids=["canonical", "comment", "zeros", "wave", "glob"],
)
def test_mod_name_parity(name, expected_model, expected_stem, test_description):
    model, path = tcm.mod_name(PurePath(name), add_prefix="@")
    assert model == expected_model, f"{test_description}: {expected_model=!r}, got {model!r}"
    assert path.stem == expected_stem, f"{test_description}: {expected_stem=!r}, got {path.stem!r}"


@pytest.mark.parametrize(
    "name,expected",
    [
        ("@i_p5.TXT", (None, "i_p5", 1)),
        ("221103_0752@i_b28.txt", ("221103_0752", "i_b28", 1)),
        ("221003_0752@i_b28.part2.txt", ("221003_0752", "i_b28", 2)),
        ("INKL_P05_0_v_trube.TXT", (None, "INKL_P05_0_v_trube", 1)),
    ],
    ids=["legacy", "dated", "part", "raw"],
)
def test_split_corrected_stem(name, expected):
    assert tcm.split_corrected_stem(PurePath(name).stem) == expected


def test_corrected_name_keeps_part_suffix():
    p = tcm.corrected_name(PurePath("I_001.TXT"), date_prefix="221003_0752", part=2)
    assert p.name == "221003_0752@i_1.part2.txt"


def test_is_corrected_name_accepts_date_prefix():
    assert tcm.is_corrected_name("221103_0752@i_b28.txt")
    assert not tcm.is_corrected_name("INKL_B28.txt")


def test_corrected_candidates_matches_any_prefix(tmp_path):
    for name in ("221103_0752@i_b28.txt", "221003_0752@i_b28.part2.txt", "INKL_B28.txt"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    got = [p.name for p in tcm.corrected_candidates(tmp_path / "INKL_B28.txt")]
    assert got == ["221103_0752@i_b28.txt", "221003_0752@i_b28.part2.txt"], "parts in order, raw excluded"


def test_corrected_for_is_specific_not_probe_wide(tmp_path):
    raw = tmp_path / "INKL_B28.txt"
    raw.write_text("x", encoding="utf-8")
    a = tmp_path / "221103_0752@i_b28.txt"
    b = tmp_path / "221105_1200@i_b28.txt"
    for p in (a, b):
        p.write_text("x", encoding="utf-8")
    assert tcm.corrected_for(raw) is None, "two prefixes without a hint are ambiguous"
    assert tcm.corrected_for(raw, date_prefix="221105_1200") == b, "the prefix picks the config's file"
    assert tcm.corrected_for(a) == a, "the exact spelling wins"
    b.unlink()
    assert tcm.corrected_for(raw) == a, "the only file of the core resolves"


def test_non_probe_name_is_left_alone(tmp_path):
    """A name without a probe number (info_devices.yaml) is never normalized or listed."""
    info = tmp_path / "info_devices.yaml"
    info.write_text("x", encoding="utf-8")
    assert not tcm.has_probe_number("info_devices")
    assert tcm.corrected_name(info) == info
    assert tcm.corrected_candidates(info) == []


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, ""),
        ([], ""),
        ("2022-11-03T07:52:32", "221103_0752"),
        (["2024-01-01 00:00:00", "2024-01-02 00:00:00"], "240101_0000"),
        (datetime(2022, 11, 3, 7, 52), "221103_0752"),
    ],
    ids=["none", "empty", "string-is-one-value", "window-first-edge", "datetime"],
)
def test_date_prefix(value, expected):
    assert tcm.date_prefix(value) == expected


@pytest.mark.parametrize(
    "stem,window,expected",
    [
        ("@i_b28", ["2022-11-03T07:52:32"], "221103_0752@i_b28"),
        ("221003_0752@i_b28", ["2022-11-03T07:52:32"], "221103_0752@i_b28"),
        ("221003_0752@i_b28", [], "@i_b28"),
        ("221003_0752@i_b28.part2", ["2022-11-03T07:52:32"], "221103_0752@i_b28.part2"),
    ],
    ids=["add", "replace", "drop", "keeps-rest"],
)
def test_dated_stem(stem, window, expected):
    assert tcm.dated_stem(stem, window) == expected
