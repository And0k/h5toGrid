"""Regression tests for binary discovery, time edges, and legacy fallback."""

from __future__ import annotations

from datetime import timedelta
from pathlib import PurePosixPath

import pytest

from meta_finder.binary_processor import (
    extract_averaging_seconds_from_group,
    extract_metadata_from_binary,
    extract_time_range_from_binary_table,
    extract_time_ranges_from_binary_combined,
    find_binary_files,
    pytables_fallback,
    reader,
    time_ranges,
)
from meta_finder.parse_data_file_name import extract_device_ids_from_prefixed_name


@pytest.mark.parametrize(
    "group_name, expected, comment",
    [
        pytest.param("i1", ["i1"], "simple device ID", id="simple-i1"),
        pytest.param("w2", ["w2"], "wave gauge ID", id="simple-w2"),
        pytest.param("p5", ["p5"], "pressure sensor ID", id="simple-p5"),
        pytest.param("i03", ["i3"], "zero-padded device ID", id="i03-with-zero"),
        pytest.param("w04", ["w4"], "zero-padded wave gauge ID", id="w04-with-zero"),
        pytest.param("invalid_group", [], "invalid group name", id="invalid"),
        pytest.param("i", [], "incomplete device ID", id="incomplete"),
        pytest.param("123", [], "numeric-only group name", id="numeric-only"),
    ],
)
def test_extract_device_ids_from_group_names(group_name, expected, comment):
    """Group names normalize to a list of valid device IDs."""
    assert extract_device_ids_from_prefixed_name(group_name) == expected, (
        f"{group_name} should produce {expected} as per: {comment}"
    )


@pytest.mark.parametrize(
    "group_name, expected, comment",
    [
        pytest.param("data.bin10", 10, "bin10", id="bin10"),
        pytest.param("data.bin300", 300, "bin300", id="bin300"),
        pytest.param("data.bin0", 0, "bin0", id="bin0"),
        pytest.param("data.bin1", 1, "bin1", id="bin1"),
        pytest.param("data", None, "no bin pattern", id="no-bin"),
        pytest.param("data.bin", None, "bin without number", id="bin-no-number"),
    ],
)
def test_extract_averaging_seconds_from_group(group_name, expected, comment):
    """Group names expose their ``bin{N}s`` averaging interval."""
    assert extract_averaging_seconds_from_group(group_name) == expected, (
        f"{group_name} should produce averaging seconds {expected} as per: {comment}"
    )


def test_find_binary_files_groups_categories(tmp_path):
    """Discovery keeps processed and raw binary files in priority categories."""
    (tmp_path / "test.proc_noAvg.h5").touch()
    (tmp_path / "test.proc.h5").touch()
    raw_dir = tmp_path / "_raw"
    raw_dir.mkdir()
    (raw_dir / "raw_test.h5").touch()
    (tmp_path / "other.txt").touch()

    found = find_binary_files(tmp_path)

    assert [path.name for path in found["proc_noAvg"]] == ["test.proc_noAvg.h5"], (
        "proc_noAvg category must contain the processed file"
    )
    assert [path.name for path in found["proc"]] == ["test.proc.h5"], (
        "proc category must contain the combined processed file"
    )
    assert [path.name for path in found["raw"]] == ["raw_test.h5"], "raw category must contain the _raw file"


def test_h5py_time_range_reads_compound_index(tmp_path, binary_files):
    """The primary reader extracts first/last compound index values."""
    path = tmp_path / "test.proc_noAvg.h5"
    binary_files.write_h5_table(
        path,
        "/i04/table",
        {
            "index": [
                binary_files.ns_since_epoch(binary_files.DEFAULT_START),
                binary_files.ns_since_epoch(binary_files.DEFAULT_END),
            ],
            "Vabs": [1.0, 2.0],
        },
        attrs={"index_kind": "datetime64[ns]"},
    )

    assert extract_time_range_from_binary_table(path, "/i04") == (
        "2024-06-13 12:00:00",
        "2024-06-13 12:30:00",
        "-",
        "-",
    ), "h5py must return the compound index edges"


def test_legacy_fallback_used_when_h5py_fails(tmp_path, binary_files, monkeypatch):
    """PyTables supplies edges when the primary H5 reader cannot."""
    path = tmp_path / "test.proc_noAvg.h5"
    binary_files.write_legacy_table(
        path,
        "/i04/table",
        {
            "index": [
                binary_files.seconds_since_epoch(binary_files.DEFAULT_START),
                binary_files.seconds_since_epoch(binary_files.DEFAULT_END),
            ],
            "Vabs": [1.0, 2.0],
        },
    )
    monkeypatch.setattr(reader, "extract_time_range_from_h5py_table", lambda *_: None)

    assert extract_time_range_from_binary_table(path, "/i04/table") == (
        "2024-06-13 12:00:00",
        "2024-06-13 12:30:00",
        "-",
        "-",
    ), "legacy fallback must preserve H5 time edges"


def test_combined_fallback_skips_all_nan_device_columns(tmp_path, binary_files, monkeypatch):
    """Combined tables share time edges but omit devices with only NaN values."""
    path = tmp_path / "test.proc.h5"
    binary_files.write_legacy_table(
        path,
        "/data",
        {
            "index": [
                binary_files.seconds_since_epoch(binary_files.DEFAULT_START),
                binary_files.seconds_since_epoch(binary_files.DEFAULT_END),
            ],
            "Vabs_i1": [1.0, 4.0],
            "Vabs_w2": [float("nan"), float("nan")],
        },
    )
    monkeypatch.setattr(time_ranges, "_h5py_combined_edges", lambda *_: {})

    result = extract_time_ranges_from_binary_combined(path, "/data", ["i1", "w2"])

    assert result["i1"] == ("2024-06-13 12:00:00", "2024-06-13 12:30:00", "-", "-"), (
        "i1 has values in the combined table and must get its shared edges"
    )
    assert result["w2"] is None, "w2 has only NaN values and must remain empty"


def test_tables_availability_matches_import():
    """The fallback availability flag reflects the optional PyTables import."""
    try:
        import tables  # noqa: F401
    except ImportError:
        expected = False
    else:
        expected = True

    assert pytables_fallback.tables_available() is expected, (
        "tables_available must match whether PyTables imports"
    )


def test_extract_metadata_from_binary_without_device_filter(tmp_path, binary_files):
    """Passing no device filter discovers every standard H5 group."""
    path = tmp_path / "test.h5"
    binary_files.write_h5_table(
        path,
        "/i04/table",
        {
            "index": [
                binary_files.ns_since_epoch(binary_files.DEFAULT_START),
                binary_files.ns_since_epoch(binary_files.DEFAULT_END),
            ],
            "Vabs": [1.0, 2.0],
        },
        attrs={"index_kind": "datetime64[ns]"},
    )

    result = extract_metadata_from_binary(tmp_path, None)

    assert result["i4"]["time_info"] == (
        "2024-06-13 12:00:00",
        "2024-06-13 12:30:00",
        "-",
        "-",
    ), "unfiltered binary metadata must include i4 time edges"
    assert (path, PurePosixPath("/i04")) in result["i4"]["data_paths"], (
        "unfiltered metadata must keep the discovered group path"
    )


def test_extract_metadata_from_binary_follows_category_priority(tmp_path, binary_files):
    """Processed files take priority over raw when a device appears in both."""
    files = {
        tmp_path / "test.proc_noAvg.h5": binary_files.DEFAULT_START,
        tmp_path / "test.proc.h5": binary_files.DEFAULT_END,
    }
    raw_dir = tmp_path / "_raw"
    raw_dir.mkdir()
    files[raw_dir / "test.raw.h5"] = binary_files.DEFAULT_END

    for path, start in files.items():
        end = start + timedelta(minutes=30)
        binary_files.write_h5_table(
            path,
            "/i04/table",
            {
                "index": [binary_files.ns_since_epoch(start), binary_files.ns_since_epoch(end)],
                "Vabs": [1.0, 2.0],
            },
            attrs={"index_kind": "datetime64[ns]"},
        )

    result = extract_metadata_from_binary(tmp_path, ["i4"])

    assert result["i4"]["time_info"][:2] == ("2024-06-13 12:00:00", "2024-06-13 12:30:00"), (
        "proc_noAvg edges must win over proc and raw sources"
    )
