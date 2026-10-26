
import sys
from pathlib import Path

# Importing my modules
module_path = Path("./src/ctd2odv").resolve()  # Adjust this path as necessary
sys.path.insert(0, str(module_path))  # Insert at the beginning of sys.path
from utils import styled_logger, add_file_handler
import ctd_fun as c  # below logger initializing for

lf = styled_logger("")
lf.info("Started")

c.move_files_to_cruises_dir(
    cruises_input_dir=r"D:\WorkData\CTD_data_for_ODV\_incoming",
    cruises_dir=r"D:\WorkData\CTD_data_for_ODV"
)
