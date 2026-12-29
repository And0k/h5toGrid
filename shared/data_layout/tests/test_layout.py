"""Smoke tests for shared/data_layout primitives."""

from pathlib import PurePosixPath

import pytest

from data_layout import archive_paths as dap
from data_layout import constants as dlc
from data_layout import dates as dld
from data_layout import device_ids as dli


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("261006_ANS62", ("26", "10", "06", "_ANS62")),
        ("261015@i76,77", ("26", "10", "15", "@i76,77")),
        ("2025-06-20_ABP61", ("25", "06", "20", "_ABP61")),
        ("2024-01_D6", ("24", "01", "", "_D6")),
        ("2024-03-25..26_Nord", ("24", "03", "25", "..26_Nord")),
    ],
    ids=["tcm-cruise", "dated-device", "ctd-iso", "ctd-month", "ctd-range"],
)
def test_parse_dated_dir_name(name, expected):
    parsed = dld.parse_dated_dir_name(name)
    assert parsed is not None
    assert (parsed.yy, parsed.mm, parsed.dd, parsed.rest) == expected


@pytest.mark.parametrize(
    ("name", "require_day", "expected"),
    [
        ("261006_ANS62", False, True),
        ("2401_D6", False, True),
        ("2401_D6", True, False),
        ("not-dated", False, False),
    ],
)
def test_is_dated_dir_name(name, require_day, expected):
    assert dld.is_dated_dir_name(name, require_day=require_day) is expected


def test_resolve_cruise_dir_nested_and_top_level(tmp_path):
    cruise = tmp_path / "261006_ANS62"
    device = cruise / "261015@i76,77"
    device.mkdir(parents=True)
    assert dld.resolve_cruise_dir(device) == cruise

    top = tmp_path / "221103@ib26,28-30"
    top.mkdir()
    assert dld.resolve_cruise_dir(top) == top


def test_resolve_cruise_dir_container(tmp_path):
    cruise = tmp_path / "261006_ANS62"
    device = cruise / "inclinometer" / "261015@i76,77"
    device.mkdir(parents=True)
    assert dld.resolve_cruise_dir(device) == cruise


@pytest.mark.parametrize(
    ("device_id", "group", "expected"),
    [
        pytest.param("i_b27", "model", "b", id="incl-model"),
        pytest.param("i_b27", "number", "27", id="incl-number"),
        pytest.param("i_03", "zeros", "0", id="leading-zero"),
        pytest.param("i_03", "number", "3", id="number-after-zeros"),
        pytest.param("w01", "type", "w", id="wave-gauge"),
    ],
)
def test_parse_device_id(device_id, group, expected):
    parts = dli.parse_device_id(device_id, fullmatch=True)
    assert parts is not None, f"{device_id=!r}: fullmatch must parse"
    assert parts[group] == expected, (
        f"{device_id=!r}: group {group!r} mismatch - {expected=!r}, {parts[group]!r}"
    )


def test_parse_device_id_prefix_vs_fullmatch():
    """Default ``re.match`` accepts a valid prefix; ``fullmatch`` rejects trailing junk."""
    assert dli.parse_device_id("i_01junk") is not None, "prefix match must succeed"
    assert dli.parse_device_id("i_01junk", fullmatch=True) is None, "fullmatch must reject trailing junk"


@pytest.mark.parametrize(
    ("device_id", "expected"),
    [("i_03", "i3"), ("i_b27", "ib27"), ("w01", "w1"), ("07", "i7")],
)
def test_normalize_device_id(device_id, expected):
    assert dli.normalize_device_id(device_id) == expected, (
        f"{device_id=!r}: normalized id mismatch - expected {expected!r}"
    )


def test_normalize_bare_number_defaults_to_inclinometer_unless_validated():
    """Bare numbers (e.g. after ``#`` in file names) default to ``i``; ``validate`` rejects them."""
    assert dli.normalize_device_id("1") == "i1"
    assert dli.normalize_device_id("07", validate=True) is None


def test_constants_roles():
    assert dlc.raw_dir == "_raw"
    assert dlc.ctd_exported_dir == "Exported"
    assert "exported" in dlc.exported_dir_names


def test_split_archive_path_by_existing_file(tmp_path):
    """Unknown archive suffix: the first existing file prefix is the archive boundary."""
    archive = tmp_path / "pack.weird"
    archive.write_bytes(b"x")
    member = archive / "inner" / "i_01.txt"
    assert dap.split_archive_path(member) == (archive, PurePosixPath("inner/i_01.txt"))


def test_split_archive_path_ignores_text_file_prefix(tmp_path):
    """A text/NC/HDF5 file prefix is never taken for an archive."""
    text = tmp_path / "data.txt"
    text.write_text("x", encoding="utf-8")
    assert dap.split_archive_path(text / "inner.txt") is None


def test_get_path_in_parents(tmp_path):
    from data_layout import ancestors as dla

    target = tmp_path / "target.txt"
    target.write_text("x", encoding="utf-8")
    child = tmp_path / "child"
    child.mkdir()
    assert dla.get_path_in_parents(child, "target.txt") == target
    with pytest.raises(FileNotFoundError):
        dla.get_path_in_parents(child, "missing.txt")
