
import sys
from pathlib import Path

module_path = Path("./src/ctd2odv").resolve()  # Adjust this path as necessary
# module_path = Path("..").resolve()
sys.path.insert(0, str(module_path))  # Insert at the beginning of sys.path
import ctd_fun as c  # below logger initializing for
from utils import styled_logger

lf = styled_logger("")
lf.info("Started")

c.rename_ctd_raw(
    r"D:\WorkData\CTD_data_for_ODV\KA002839RUS_03.04.2025\CTD\Castaway\Exported\*.mat"
    # r"D:/WorkData/CTD_data_for_ODV/NORD1_20.02.2024/CTD/SST48/RAW", rename_also=".SRD"
)
