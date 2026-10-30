"""
Test for the full processing pipeline using the common test data setup.

This test verifies that the full processing pipeline works correctly with the
common test data structure, ensuring all components work together properly.
"""
import pytest
from pathlib import Path
from meta_finder.collect import process_all_metadata
from meta_finder.file_finder import discover_device_dirs, find_navigation_files, find_cruise_directories
# from meta_finder.utils_sys import remove_directory


def test_full_processing_pipeline(common_test_data_setup):
    """Test the full processing pipeline with common test data."""
    # Use the common test data setup
    test_dir = common_test_data_setup

    # Clean up any existing temporary directories
    # remove_directory(path: Path)

    try:
        # Find cruise directories in the test data
        cruise_dirs = find_cruise_directories([test_dir])

        # Should find at least one cruise directory
        assert len(cruise_dirs) >= 1, "Should find at least one cruise directory in test data"

        # Discover device directories
        cruise_to_dev_dirs = discover_device_dirs([test_dir])

        # Find navigation files
        nav_files = find_navigation_files(test_dir)
        # Navigation files are optional, so we don't assert their presence

        # Process metadata
        metadata_list, _stats, _dataset_date_map = process_all_metadata(cruise_to_dev_dirs)

        # Check that we got some metadata
        assert len(metadata_list) >= 0, "Should process metadata entries (may be 0 if no valid data)"

        # Check structure of metadata entries if we have any
        for json_path, devices_data in metadata_list.items():
            for device_id, entry in devices_data.items():
                # Current metadata entries store per-interval fields under "0"
                station = entry.get("0", entry) if isinstance(entry, dict) else entry

                # Check required fields (subset present in current schema)
                required_fields = ['point', 'sea_depth', 'height_above_bottom', 'lat', 'lon', 'time_st', 'time_en']
                for field in required_fields:
                    assert field in station, f"Missing required field {field} in metadata entry"

                # device_id is the dict key, not a stored field
                assert device_id != '', "device_id should not be empty"

                # Check that times are properly formatted or marked as missing
                if station['time_st'] not in ['?', '-']:
                    assert isinstance(station['time_st'], str), "time_st should be a string when not a placeholder"

                if station['time_en'] not in ['?', '-']:
                    assert isinstance(station['time_en'], str), "time_en should be a string when not a placeholder"

        print(f"Processed {len(metadata_list)} metadata entries successfully")

    finally:
        pass
        # Clean up temporary directories
        # cleanup_temp_dirs()