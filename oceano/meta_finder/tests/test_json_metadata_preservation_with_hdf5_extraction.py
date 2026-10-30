"""JSON/info metadata must survive binary coefficient-date extraction."""

from __future__ import annotations

import numpy as np

from meta_finder.collect import get_absent_meta

_METADATA = {
    "point": "Point1",
    "sea_depth": "100",
    "height_above_bottom": "5",
    "modification_symbol": "A",
    "lat": "55.1",
    "lon": "37.2",
    "time_st": "2023-01-01 10:00:00",
    "time_en": "2023-01-02 10:00:00",
    "burst_dt": "3600",
    "bursts_t": "1800",
    "comment": "Original comment",
}


def _assert_metadata_preserved(result):
    """Assert every original info field survives the collection pass."""
    metadata = result["i7"]
    for field, expected in _METADATA.items():
        assert metadata[field] == expected, f"{field} must be preserved, expected {expected!r}"


def test_json_metadata_preserved_with_binary_coef_dates(tmp_path, binary_files):
    """Coefficient dates enrich metadata without replacing existing fields."""
    raw_dir = tmp_path / "_raw"
    raw_dir.mkdir()
    path = raw_dir / "test.raw.h5"
    binary_files.write_h5_table(
        path,
        "/incl07/table",
        {
            "index": [
                binary_files.ns_since_epoch(binary_files.DEFAULT_START),
                binary_files.ns_since_epoch(binary_files.DEFAULT_END),
            ],
            "Vabs": [1.0, 2.0],
        },
        attrs={"index_kind": "datetime64[ns]"},
    )
    binary_files.write_coef_date(path, "incl07", dataset=[np.nan, 1575235040000000])

    result = get_absent_meta({"i7": dict(_METADATA)}, tmp_path, extract_hdf5_coef_dates=True)

    _assert_metadata_preserved(result)
    assert result["i7"]["coef_date"] == "2019-12-01 21:17:20", (
        "the raw binary coef date must be added to existing metadata"
    )


def test_json_metadata_preserved_without_binary_data(tmp_path):
    """Existing info fields survive when no binary source is found."""
    result = get_absent_meta(
        {"i7": dict(_METADATA)}, tmp_path, extract_hdf5_times=False, extract_hdf5_coef_dates=False
    )

    _assert_metadata_preserved(result)
    assert "coef_date" not in result["i7"], "no coef date must be invented without binary data"
