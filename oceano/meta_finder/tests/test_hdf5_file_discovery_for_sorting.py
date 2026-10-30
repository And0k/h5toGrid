"""Tests that binary files stay discoverable alongside text output for sorting."""

from __future__ import annotations

from pathlib import Path

from meta_finder.collect import get_absent_meta


def _write_h5(binary_files, path: Path) -> None:
    """Write one i1 group with a datetime index and Vabs column."""
    binary_files.write_h5_table(
        path,
        "/i1/table",
        {
            "index": [
                binary_files.ns_since_epoch(binary_files.DEFAULT_START),
                binary_files.ns_since_epoch(binary_files.DEFAULT_END),
            ],
            "Vabs": [1.0, 2.0],
        },
        attrs={"index_kind": "datetime64[ns]"},
    )


def test_binary_paths_are_kept_when_text_time_exists(tmp_path, binary_files):
    """A text source with time must not hide the matching binary data path."""
    text_dir = tmp_path / "text_output"
    text_dir.mkdir()
    (text_dir / "230508_1551bin2s@i1.tsv").write_text(
        "Time\tVabs\n2019-11-08 12:00:00\t0.1\n2019-11-08 12:00:01\t0.15"
    )
    h5_path = tmp_path / "test.proc_noAvg.h5"
    _write_h5(binary_files, h5_path)
    meta_in = {
        "i1": {
            "time_st": "2019-11-08 12:00:00",
            "time_en": "2019-11-08 12:00:01",
            "data_paths": {},
        }
    }

    result = get_absent_meta(meta_in, tmp_path)

    paths = result["i1"]["data_paths"]
    assert any("230508_1551bin2s@i1.tsv" in str(rel) for _, rel in paths), (
        "the text source must remain in data paths"
    )
    assert any(parent == h5_path for parent, _ in paths), (
        "the binary source must remain discoverable for sorting"
    )
    assert result["i1"]["time_st"] == "2019-11-08 12:00:00", "existing text time metadata must be preserved"


def test_binary_time_fills_missing_text_metadata(tmp_path, binary_files):
    """Binary time is used when the input metadata has no valid edges."""
    h5_path = tmp_path / "test.proc_noAvg.h5"
    _write_h5(binary_files, h5_path)
    meta_in = {"i1": {"time_st": "?", "time_en": "?", "data_paths": {}}}

    result = get_absent_meta(meta_in, tmp_path)

    assert result["i1"]["time_st"] == "2024-06-13 12:00:00", "binary start time must fill a missing text edge"
    assert result["i1"]["time_en"] == "2024-06-13 12:30:00", "binary end time must fill a missing text edge"
    assert any(parent == h5_path for parent, _ in result["i1"]["data_paths"]), (
        "the binary source must be part of the sorted data paths"
    )
