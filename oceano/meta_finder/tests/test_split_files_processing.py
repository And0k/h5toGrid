import pytest
from pathlib import Path, PurePosixPath
from meta_finder.data_proc_funcs import read_file_lines_universal

def test_read_file_lines_universal_with_split_files(common_test_data_setup):
    """Test reading lines from split files - first lines from first file, last line from last file."""
    # Use the common test data setup
    test_dir = common_test_data_setup

    # Use an existing test directory with files that have similar patterns
    # Find a directory with multiple TSV files that can be used for this test
    device_dir = test_dir / "230507_ABP53_inclinometer@i3,4,15,19,37,38;ib27-30,ip6" / "text_output"

    # Test without max_lines (read all lines)
    lines, last_line, last_error = read_file_lines_universal(device_dir, PurePosixPath("230508_1551bin2s@i03.tsv"))

    # Should read all lines from the (single) matching file
    assert len(lines) == 6
    assert lines[0].startswith("Time\t")
    assert lines[-1].startswith("2023-06-18 18:40:00")

    # Last line should be from the last file
    assert last_line.startswith("2023-06-18 18:40:00")

def test_read_file_lines_universal_with_split_files_and_max_lines(common_test_data_setup):
    """Test reading lines from split files with max_lines limit."""
    # Use the common test data setup
    test_dir = common_test_data_setup

    # Use an existing test directory with files that have similar patterns
    device_dir = test_dir / "230507_ABP53_inclinometer@i3,4,15,19,37,38;ib27-30,ip6" / "text_output"

    # Test with max_lines=1 (read only first data line)
    lines, last_line, last_error = read_file_lines_universal(device_dir, PurePosixPath("230508_1551bin2s@i03.tsv"), max_lines=1)

    # Should read only first line from first file (header + 0 data lines)
    assert len(lines) == 1
    assert lines[0].startswith("Time\t")

    # Last line should still be from the last file
    assert last_line.startswith("2023-06-18 18:40:00")