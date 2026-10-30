"""Consumer-level binary fallback tests when text_output files are absent."""

from __future__ import annotations

import pytest

from meta_finder.collect import get_absent_meta


def _write_device_groups(binary_files, path, device_ids):
    """Write one standard H5 group per device into a single processed file."""
    for index, device_id in enumerate(device_ids):
        binary_files.write_h5_table(
            path,
            f"/{device_id}/table",
            {
                "index": [
                    binary_files.ns_since_epoch(binary_files.DEFAULT_START),
                    binary_files.ns_since_epoch(binary_files.DEFAULT_END),
                ],
                "Vabs": [1.0, 2.0],
            },
            attrs={"index_kind": "datetime64[ns]"},
            mode="w" if index == 0 else "a",
        )


@pytest.mark.parametrize(
    "device_ids",
    [
        pytest.param(["i1"], id="single-device"),
        pytest.param(["i1", "w2", "p3"], id="multiple-devices"),
    ],
)
def test_binary_fallback_supplies_time_without_text_output(tmp_path, binary_files, device_ids):
    """Binary metadata fills time fields when no text_output directory exists."""
    _write_device_groups(binary_files, tmp_path / "test.proc_noAvg.h5", device_ids)

    result = get_absent_meta({}, tmp_path, extract_hdf5_times=True)

    assert set(result) == set(device_ids), (
        f"every binary device must be discovered, expected {device_ids}, got {list(result)}"
    )
    for device_id in device_ids:
        assert result[device_id]["time_st"] == "2024-06-13 12:00:00", (
            f"{device_id} must receive the binary start edge"
        )
        assert result[device_id]["time_en"] == "2024-06-13 12:30:00", (
            f"{device_id} must receive the binary end edge"
        )


def test_binary_fallback_without_any_binary_files(tmp_path):
    """No text_output and no binary files produce no discovered devices."""
    assert get_absent_meta({}, tmp_path, extract_hdf5_times=True) == {}, (
        "empty device directories must not invent devices"
    )
