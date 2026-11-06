"""Type-aware ``info_devices`` round-trip between storage arrays and GUI rows."""

from __future__ import annotations

import math

from tcm import _meta_pairs

_T0, _T1 = "2026-07-11T12:24:52", "2026-07-20T13:27:27"


def _base() -> list:
    return ["P1", 7.5, 0, "↟", 54.9634, 20.31636, _T0, _T1, 60, 600, "deployment note"]


def test_unchanged_cells_keep_storage_types():
    """Int point stays int; quoted numeric-looking text is never coerced."""
    base = ["44", 15.8, 0, "1", 54.96487, 20.31636, _T0, _T1, 60, 600, "007"]
    assert _meta_pairs.to_storage(_meta_pairs.to_display(base), base) == base
    assert isinstance(base[0], str) and isinstance(base[3], str) and isinstance(base[10], str)

    int_base = _base()
    int_base[0] = 44
    assert _meta_pairs.to_storage(_meta_pairs.to_display(int_base), int_base)[0] == 44


def test_edited_text_stays_text():
    base = _base()
    paired = _meta_pairs.to_display(base)
    paired["point, symbol"] = ["123", "1"]
    stored = _meta_pairs.to_storage(paired, base)
    assert stored[0] == "123" and isinstance(stored[0], str)
    assert stored[3] == "1" and isinstance(stored[3], str)


def test_edited_numeric_fields_parse_nan_and_inf():
    base = _base()
    paired = _meta_pairs.to_display(base)
    paired["sea depth, h_above"] = ["12.5", "0"]
    paired["lat, lon"] = ["nan", "-inf"]
    stored = _meta_pairs.to_storage(paired, base)
    assert stored[1] == 12.5 and stored[2] == 0
    assert math.isnan(stored[4]) and math.isinf(stored[5]) and stored[5] < 0
    assert not _meta_pairs.is_placeholder(stored[4])


def test_placeholders_become_none_and_tail_is_trimmed():
    paired = {label: [""] * len(idxs) for label, idxs in _meta_pairs.PAIRS}
    stored = _meta_pairs.to_storage(paired, _base())
    assert stored == [None] * 8  # required slice through time_en; tail trimmed


def test_extended_tail_is_preserved():
    base = _base() + ["2024-01-01", "2024-01-01T00:00:00", "2024-01-01T01:00:00"]
    assert _meta_pairs.to_storage(_meta_pairs.to_display(base), base)[11:] == base[11:]


def test_meta_finder_roundtrip_preserves_types_and_skips_uncollected(tmp_path):
    """The GUI write path must not turn int point/comment text into other scalars."""
    import yaml
    from meta_finder import io_info_files

    base = [44, 15.8, 20, "1", 54.96487, 20.31636, _T0, _T1, 60, 600, "007"]
    info = tmp_path / "info_devices.yaml"
    io_info_files.write_metadata_file(tmp_path, info, {"i01": {"0": base}, " i02": {"0": base}})
    loaded = io_info_files.read_metadata_file(info)
    assert set(loaded) == {"i01"}
    row = loaded["i01"]["0"]
    io_info_files.write_metadata_file(
        tmp_path, info, {"i01": {"0": _meta_pairs.to_storage(_meta_pairs.to_display(row), row)}}
    )
    saved = yaml.safe_load(info.read_text(encoding="utf8"))["i01"]
    assert saved[0] == 44 and isinstance(saved[0], int)
    assert saved[3] == "1" and isinstance(saved[3], str)
    assert saved[10] == "007" and isinstance(saved[10], str)
