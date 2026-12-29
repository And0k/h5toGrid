"""Scan probe: cheap anchor discovery before full config composition."""

from __future__ import annotations

from mult import scan_probe


def test_archive_composite_splits_at_the_suffix() -> None:
    archive, rel = scan_probe.split_input("C:/data/pack.zip/inner/i_01.txt")
    assert archive.endswith(".zip") and rel == "inner/i_01.txt"


def test_plain_path_is_not_a_composite() -> None:
    assert scan_probe.split_input("D:/data/_raw") == ("D:/data/_raw", None)


def test_a_parent_dir_is_a_parent_even_with_one_anchor(tmp_path) -> None:
    """Tk's rule is *identity*, not a count — a cruise folder holds no probes of its own."""

    raw = tmp_path / "cruise" / "_raw"
    raw.mkdir(parents=True)
    assert scan_probe.is_parent_dir(str(raw.parent), [raw]) is True
    assert scan_probe.is_parent_dir(str(raw), [raw]) is False  # it *is* the anchor
    assert scan_probe.is_parent_dir(str(tmp_path / "nowhere"), [raw]) is False  # not a dir
    assert scan_probe.is_parent_dir(str(raw / "i_p01.txt"), [raw]) is False  # a file, not a parent
    assert scan_probe.is_parent_dir(str(raw.parent), []) is False  # nothing discovered


def test_a_measured_cruise_directory_is_recognised_as_a_parent() -> None:
    """The reported path, by shape: ``…/260711_Pionerskiy@i`` + its single ``_raw`` anchor."""
    from pathlib import Path

    cruise = Path("B:/Cruises/BalticSea/260711_Pionerskiy@i")
    assert scan_probe.is_parent_dir(str(cruise), [cruise / "_raw"]) is True


def test_lightweight_row_empties_time_ranges_but_keeps_the_rest() -> None:
    row = scan_probe.lightweight_row(
        "s", {"raw": {"path": "a", "time_ranges": ["x"]}, "write": {}}
    )
    assert row["cfg"]["raw"]["time_ranges"] == []
    assert row["cfg"]["raw"]["path"] == "a"


def test_discover_anchors_returns_the_single_raw_dir(tmp_path) -> None:
    raw = tmp_path / "_raw"
    raw.mkdir()
    assert scan_probe.discover_anchors(str(raw)) == [raw]
