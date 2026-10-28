import sys
from pathlib import Path
import re
import numpy as np
import pandas as pd

drive_d = 'D:' if sys.platform == 'win32' else '/mnt/D'  # to run on my Linux/Windows systems both
scripts_path = Path(drive_d + '/Work/_Python3/And0K/h5toGrid/scripts')
sys.path.append(str(Path(scripts_path).parent.resolve()))
# my funcs
from hdf5_alt.h5tocsv import main_call as h5tocsv
from utils.init import st
from veusz_helpers import veuszPropagate
from hdf5_pandas.csv2h5 import main as csv2h5
from hdf5_pandas.gpx2h5 import main as gpx2h5
from hdf5_pandas.ctd_calc import main as ctd_calc
from hdf5_pandas.csv_specific_proc import loaded_corr
from utils.h5_to_gpx import main as h5_to_gpx
from utils.grid2d_vsz import main as grid2d_vsz

devices = ['tr2', 'sp4', 'sp5']

for device in devices:
    path_db = Path(fr'D:\workData\BalticSea\210515_tracker\210726@sp4,5,tr2\210726_1200{device}.h5')

    h5tocsv([
        f'input.db_path="{path_db}"',
        f'input.tables=["{device}"]',
        f'input.tables_log=[""]',
        fr"out.text_path='{path_db.parent / 'text_output'}'",
        f'out.text_date_format="%Y-%m-%dT%H:%M:%S"',
        f'out.text_float_format="%.7g"',
        # f'out.file_name_fun="f\'{text_file_name_add}{{i+1:0>2}}.csv\'"',
        # f'out.file_name_fun_log="\'{text_file_name_add}POS.csv\'"',
        # rec_num;identific;station;Pres;Temp;cond;Sal;O2%;O2ppm;sigmaT;soundV
        # f'+out.cols_log={{rec_num: "i + 1", identific: "i + 1", station: "{i_cruise * 1000 + 1} + i" , LONG: Lon_st, LAT: Lat_st, DATE: index}}',
        # ''.join([
        #     f'+out.cols={{rec_num: "i + 1", identific: "i_log_row + 1", station: "{i_cruise * 1000 + 1} + i_log_row", ',
        #     ', '.join([p if ':' in p else f'{p}: {p}' for p in
        #                'Pres;Temp:Temp90;Cond;Sal;O2;O2ppm'.split(';')]),  # ;SigmaT;SoundVel
        #     '}'
        #     ]),
        f'+out.cols={{Time: index, *:*}}',
        'out.sep="\t"'
        ])
