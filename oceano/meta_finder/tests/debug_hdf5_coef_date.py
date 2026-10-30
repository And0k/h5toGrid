#!/usr/bin/env python
"""
Debug script to test HDF5 coef date extraction functionality with detailed logging.
"""

import logging
import sys
import tempfile
from pathlib import Path

import tables

# Add the project source directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Set up logging to see debug messages
from utils.logging_config import setup_logging

logger = setup_logging(
    __name__, log_file_sfx="debug_hdf5_coef_date", console_level=logging.DEBUG, file_level=logging.DEBUG
)


def test_date_extraction():
    """Test date extraction with detailed logging."""
    from meta_finder.binary_processor import extract_coef_date_from_binary

    print("Creating test HDF5 file with date-only format...")

    # Create a simple test
    with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp_file:
        tmp_path = Path(tmp_file.name)

        h5file = tables.open_file(str(tmp_path), mode="w")
        try:
            print("Creating HDF5 structure...")
            incl03_group = h5file.create_group("/", "incl03", "Inclinometer 03 group")
            coef_group = h5file.create_group(incl03_group, "coef", "Coefficients group")
            print("Adding date array...")
            h5file.create_array(coef_group, "date", [b"2023-09-06"], "Date string")
        finally:
            h5file.close()

        print("Calling extract_coef_date_from_binary...")
        try:
            result = extract_coef_date_from_binary(tmp_path, "incl03")
            print(f"Result: {result}")
        except Exception as e:  # noqa: BLE001 - debug helper reports any extraction failure
            print(f"Exception occurred: {e}")
            import traceback

            traceback.print_exc()

        tmp_path.unlink()


if __name__ == "__main__":
    test_date_extraction()
