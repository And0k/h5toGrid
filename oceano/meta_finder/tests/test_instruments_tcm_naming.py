"""Naming parity for the consolidated TCM instrument spec."""

from __future__ import annotations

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
