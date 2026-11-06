#!/usr/bin/env python
"""
Unit tests for create_info_files.py functionality.
"""

import pytest

# Import the functions to test
from meta_finder.io_info_files import all_vals_empty
import meta_finder.config as config
from meta_finder.file_finder import discover_datafiles_for_all_dev_in_dev_dir

x6questions = ["?"] * 6


class TestIsAllQuestionMarks:
    """Test the all_vals_empty function."""

    @pytest.mark.parametrize(
        "content,expected_result,comment",
        [
            ({"device1": ["?", "?", "?"], "device2": ["?", "?", "?"]}, True, "all values are question marks"),
            (
                {"device1": ["?", "value", "?"], "device2": ["?", "?", "?"]},
                False,
                "mixed values with one non-question mark",
            ),
            (
                {"device1": ["valid", "value", "here"], "device2": ["another", "valid", "value"]},
                False,
                "all values are valid",
            ),
            (
                {"?": x6questions},
                True,
                "single placeholder device with all question marks",
            ),
            (
                {"i01": x6questions + ["2023-01-01", "2023-01-02", "?", "?"]},
                False,
                "device with valid time values",
            ),
        ],
        ids=[
            "all_question_marks",
            "mixed_values",
            "all_valid_values",
            "placeholder_device",
            "valid_time_values",
        ],
    )
    def test_is_all_question_marks_various_inputs(self, content, expected_result, comment):
        """Test all_vals_empty with various input scenarios."""
        result = all_vals_empty(content)
        assert result == expected_result, f"Expected {expected_result} for {comment} but got {result}"


def test_discover_all_devices_integration(create_test_device_structure):
    """Integration test for discovering all devices in a directory."""
    # Build the device tree under tmp_path so the test never depends on repo-root test_data/.
    test_device_dir = create_test_device_structure()
    result = discover_datafiles_for_all_dev_in_dev_dir(test_device_dir)

    # Result should be a dictionary mapping device IDs to lists of file tuples
    assert isinstance(result, dict), "Expected discover_all_devices to return a dictionary"

    # If there are devices, the keys should be strings (device IDs) and values should be lists of file tuples
    for device_id, file_list in result.items():
        assert isinstance(device_id, str), "Expected each device ID to be a string"
        assert isinstance(file_list, list), f"Expected file list for device {device_id} to be a list"
        # Each item in the file list should be a tuple of (Path, PurePosixPath) or similar
        for file_tuple in file_list:
            assert isinstance(file_tuple, tuple), (
                f"Expected each file entry to be a tuple, got {type(file_tuple)}"
            )
            assert len(file_tuple) == 2, f"Expected each file tuple to have 2 elements, got {len(file_tuple)}"
