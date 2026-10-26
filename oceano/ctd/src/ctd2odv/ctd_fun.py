import re
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, time
from functools import lru_cache, partial
from pathlib import Path
from typing import Any

import gsw
import numpy as np
import pandas as pd
import yaml
from dateutil.tz import tzstr

from ctd2odv.utils import file_utils, log_ask, log_class

lf = log_class.styled_logger(__name__)

try:
    from scipy.io import loadmat
    from scipy.optimize import linear_sum_assignment
except ImportError:
    lf.warning("`scipy` library is not installed. Some functions will not work.")
    # Loading from matlab files option will not be available.
    xr = None

# Global variable to cache polynomial coefficients
_POLYNOM_COEFFS_CACHE = None


# Соответствие названий приборов названию папок
probe_long_name_to_folder = {
    "YSI Castaway CTD, серийный номер CC1945007": "Castaway",
    "Sea&Sun Technology CTD 48M, серийный номер 1253": "SST48",
    "Sea&Sun Technology CTD 90M, серийный номер 81": "SST90",
    "SAIV SD208, серийный номер 1735": "SAIV",
    "Idronaut Ocean Seven 316, серийный номер 494": "Idronaut316_494",
    "Idronaut Ocean Seven 316, серийный номер 493": "Idronaut316_493",
    "Idronaut Ocean Seven 310, серийный номер": "Idronaut310",
    "зонд гидрологического комплекса Hydro-bios MWS 12 Slimline, серийный номер 3613": "MWS12",
}

# Соответствие названий папок названию прибора в метаданных, которые будут указаны в выходных файлах
folder_to_probe = {
    "SAIV": "SAIV SD208"
}  # если не указано, то надо использовать название папки
probe_to_folder = {p: f for f, p in folder_to_probe.items()}

# Стандартный порядок и наименование возможных колонок для сохранения и соотв. округление
order_precision = {
    "Datetime": None,
    "Depth (m)": 2,
    "Pressure (Decibar)": 3,  # 2,
    "Temperature (Celsius)": 4,  # 3,
    "Conductivity (mS/cm)": 4,  # 3,
    "Salinity (PSU)": 4,  # 3,
    "Oxygen (%)": 2,
    "Oxygen (mg/l)": 4,
    "Fluorescence (mkg/l)": 6,
    "Turbidity (FTU)": 6,
    "Sigma (kg/m3)": 4,
    "Sound velocity (m/s)": 4,
    "Latitude": 9,
    "Longitude": 9,
    "Station": None,
    "Cruise": None,
    "Probe": None,
    "Check date": None,
    "Laboratory": None,
    "Chief": None,
}


# def load_polynom_coeffs_from_toon(toon_file_path: Path = None) -> pd.DataFrame:
#     """
#     Load polynomial coefficients from YAML file into a DataFrame.

#     :param toon_file_path: Path to the YAML file containing polynomial coefficients
#     :return: DataFrame with columns ['Device', 'Check Date', 'Parameter', 'Coefficients']
#     """
#     global _POLYNOM_COEFFS_CACHE

#     if _POLYNOM_COEFFS_CACHE is not None:
#         return _POLYNOM_COEFFS_CACHE

#     if toon_file_path is None:
#         toon_file_path = Path(__file__).parent / "polynom_coeffs.YAML"

#     if not toon_file_path.exists():
#         lf.warning(f"YAML file not found: {toon_file_path}. Using empty coefficients.")
#         _POLYNOM_COEFFS_CACHE = pd.DataFrame(columns=['Device', 'Check Date', 'Parameter', 'Coefficients'])
#         return _POLYNOM_COEFFS_CACHE

#     coeffs_list = []
#     with open(toon_file_path, 'r', encoding='utf-8') as f:
#         for line_num, line in enumerate(f, 1):
#             line = line.strip()
#             if not line or line.startswith('#'):
#                 continue  # Skip empty lines and comments

#             parts = line.split(',', 3)  # Split into 4 parts: Device, Check Date, Parameter, Coefficients
#             if len(parts) != 4:
#                 lf.warning(f"Invalid format in YAML file at line {line_num}: {line}")
#                 continue

#             device, check_date, parameter, coeffs_str = parts
#             try:
#                 # Parse coefficients from comma-separated string
#                 coeffs = [float(c.strip()) for c in coeffs_str.split(',')]
#                 coeffs_list.append({
#                     'Device': device.strip(),
#                     'Check Date': check_date.strip(),
#                     'Parameter': parameter.strip(),
#                     'Coefficients': coeffs
#                 })
#             except ValueError as e:
#                 lf.warning(f"Error parsing coefficients at line {line_num}: {line}. Error: {e}")
#                 continue

#     _POLYNOM_COEFFS_CACHE = pd.DataFrame(coeffs_list)
#     return _POLYNOM_COEFFS_CACHE

@lru_cache
def get_device_coef(
    db: Mapping | Path | str = None, device: str = None, ref_date: date | None = None
) -> dict[str, dict[datetime, list[float]]]:
    """
    Return coefficients for one device dict {param: {datetime: coef}}.

    :param ref_date:
        if None: returns all dates for all parameters else for each parameter returns coefficients
        with calibration date closest *not after* ref_date;
        if all dates are after ref_date, uses the earliest available.
    """
    if db is None:
        db = Path(__file__).parent / "polynom_coeffs.YAML"
    if not isinstance(db, Mapping):
        with open(db, "r", encoding="utf-8") as f:
            db = yaml.safe_load(f)
    if device not in db:
        raise KeyError(f"device '{device}' not found")
    dev = db[device]

    # convert date to datetime for consistency
    dev = {
        param: {
            (datetime.combine(d, time.min) if isinstance(d, date) else d): coeffs
            for d, coeffs in dated.items()
        }
        for param, dated in dev.items()
    }
    if ref_date is None:
        return dev

    coef_at_date = {}
    for param, dated in dev.items():
        before = [d for d in dated if d <= ref_date]
        chosen = max(before) if before else min(dated)
        coef_at_date[param] = dated[chosen]

    return coef_at_date


def get_param_date_coef(
    device_coef: Mapping | Path | str,
    ref_date: datetime,
) -> dict[str, tuple[datetime, list[float]]]:
    """Get check date and coefficients before ref_date for each loaded parameter"""
    coef_at_date = {}
    for param, dated in device_coef.items():
        before = [d for d in dated if d <= ref_date]
        chosen = max(before) if before else min(dated)
        coef_at_date[param] = (chosen, dated[chosen])  # (date, polynom)
    return coef_at_date



# def get_polynom_coeffs(device: str, check_date: str, parameter: str) -> list:
#     """
#     Get polynomial coefficients for a specific device, check date, and parameter.
#     Returns the coefficients with the nearest previous check date if exact match not found.

#     :param device: Device name
#     :param check_date: Requested check date in DD.MM.YYYY format
#     :param parameter: Parameter name
#     :return: List of polynomial coefficients
#     """
#     coeffs_df = load_polynom_coeffs_from_toon()

#     # Filter by device and parameter
#     filtered_df = coeffs_df[
#         (coeffs_df['Device'] == device) &
#         (coeffs_df['Parameter'] == parameter)
#     ].copy()

#     if filtered_df.empty:
#         lf.warning(f"No coefficients found for device '{device}', parameter '{parameter}'")
#         return []

#     # Convert check dates to datetime for comparison
#     requested_date = datetime.strptime(check_date, "%d.%m.%Y")
#     filtered_df['Check_Date_DT'] = pd.to_datetime(filtered_df['Check Date'], format="%d.%m.%Y")

#     # Find the nearest previous check date
#     filtered_df = filtered_df[filtered_df['Check_Date_DT'] <= requested_date]
#     if filtered_df.empty:
#         lf.warning(f"No coefficients found for device '{device}', parameter '{parameter}' with check date <= {check_date}")
#         return []

#     # Get the row with the latest (nearest previous) check date
#     latest_row = filtered_df.loc[filtered_df['Check_Date_DT'].idxmax()]
#     return latest_row['Coefficients'].tolist()



def update_meta_check_date(metadata: Mapping[str, str], check_date: datetime) -> dict:
    """
    Обновление даты проверки/калибровки `Check date` в метаданных, если она там меньше

    :param metadata: должны содержать поле "Check date" в формате dd.mm.yyyy
    :param check_date: в формате dd.mm.yyyy
    """
    try:
        if check_date > metadata["Check date"]:
            metadata["Check date"] = check_date
            lf.debug(f"correction date updated to {check_date:%d.%m.%Y}")
    except KeyError:
        if check_date > datetime.min:
            metadata["Check date"] = check_date
            lf.debug(f"correction date is set to {check_date:%d.%m.%Y}")


def set_meta_date(df, metadata):
    "Сохранение времени в метаданные"
    date_time = None
    for tried in (False, True):
        try:
            if not date_time or pd.isna(date_time):
                date_time = metadata["Datetime"]
                date_time = pd.to_datetime(date_time)
            if not date_time or pd.isna(date_time):
                raise KeyError
            metadata_with_datetime = {**metadata, "Datetime": date_time}
            break
        except KeyError:
            try:
                date_time = df["Datetime"].iat[0]
            except KeyError:
                description = f"время станции {metadata['Station']}"
                metadata["Datetime"] = str(log_ask.find_col_or_ask(df, "Datetime", description, 5))
            # go next cycle to convert and assign Datetime to metadata_local
    return metadata_with_datetime


def indexes_to_match_closest(ser_to_reorder, ref):
    """
    Find reorder indexes of the series based on the optimal assignment to the reference series
    :param arr_to_reorder: series to reorder
    :param ref: reference series
    :return: indexes of the series to reorder
    >>> col_ind = indexes_to_match_closest(ser_to_reorder, ref)
    matched_series = pd.Series(ser_to_reorder[col_ind], index=ref.index, name='matched_series')
    """
    # Ensure both series are datetime64 and convert to numpy arrays
    a_ref = ref.to_numpy().astype('datetime64[ns]')
    a_reorder = ser_to_reorder.to_numpy().astype('datetime64[ns]')

    # Compute the cost matrix (absolute differences in nanoseconds)
    cost_matrix = np.abs(a_ref[:, np.newaxis] - a_reorder[np.newaxis, :]).astype('int64')

    # Find the optimal one-to-one assignment
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    return col_ind


def calc_ctd(df, lat, lon):
    """
    Пересчет / Расчет параметров CTD по точным формулам
    :return: dataframe
    """
    # глубина и соленость по TEOS-10
    df["Depth (m)"] = gsw.conversions.z_from_p(
        -df["Pressure (Decibar)"],
        lat,
        geo_strf_dyn_height=0,
        sea_surface_geopotential=0,
    )
    df["Salinity (PSU)"] = gsw.conversions.SP_from_C(
        df["Conductivity (mS/cm)"],
        df["Temperature (Celsius)"],
        df["Pressure (Decibar)"],
    )

    sa = gsw.SA_from_SP(df["Salinity (PSU)"].values, df["Pressure (Decibar)"].values, lat=lat, lon=lon)
    ct = gsw.CT_from_t(sa, df["Temperature (Celsius)"], df["Pressure (Decibar)"])
    # sigma0
    df["Sigma (kg/m3)"] = gsw.sigma0(sa, ct)
    return df, sa, ct


def mmol2mg(x):
    """'mmol m-3' to 'mg l-1'"""
    return x * 0.0319988


def DO_from_SA(O2ppm, Sal, SA, ct):
    """
    :param O2ppm: mg/l
    :param Sal: psu
    :param SA: Absolute Salinity, g/kg
    :param ct: conservative_temperature = gsw.conversions.CT_from_t(SA, Temp, Pres)
    :return: DO
    """
    pt = gsw.pt_from_CT(SA, ct)
    Solubility = mmol2mg(gsw.O2sol_SP_pt(Sal, pt))
    DO = O2ppm * 100 / Solubility
    return DO


def DO(O2ppm, Sal, Temp, Pres, Lat=55.3, Lon=19.7):
    # default coords Lat=55.3, Lon=19.7 are mean for calibration data
    SA = gsw.SA_from_SP(Sal, Pres, lat=Lat, lon=Lon)  # Absolute Salinity  [g/kg]
    conservative_temperature = gsw.conversions.CT_from_t(SA, Temp, Pres)
    return DO_from_SA(O2ppm, Sal, SA, conservative_temperature)


def load_meta(file, dtype=None, time_add: str=None):
    """
    Загрузка метаданных из файла Excel. Поправка времени: отнимается сдвиг, указанный в названии колонки Time
    или, если не указан, то добавляется `time_add`.
    :param file:
    :param dtype:
    :param time_add: timedelta или конвертируемая в него строка
    :return:
    """
    if not dtype:
        dtype = {"Station": str, "Date": str, "Time": str}
    df_meta = pd.read_excel(file, dtype=dtype)  #, engine='openpyxl', mode='rb'
    b_time_col = df_meta.columns.str.contains("Time")
    if b_time_col.any():
        time_cols = df_meta.columns[b_time_col]
        assert time_cols.size == 1
        time_col = time_cols[0]
        df_meta["Date"] = pd.to_datetime(df_meta["Date"])  # , format="%Y-%m-%d"
        try:
            df_meta[time_col] = pd.to_timedelta(df_meta[time_col])  # , format="%H:%M:%S"
        except TypeError:
            assert isinstance(df_meta[time_col].iat[0], time)
            df_meta["Datetime"] = df_meta.apply(lambda r: datetime.combine(r["Date"], r[time_col]), axis=1)
            # df_meta[time_col] = df_meta[time_col].apply(lambda t: datetime.combine(date.min, t) - datetime.min)
        else:
            df_meta["Datetime"] = df_meta[["Date", time_col]].sum(axis=1)
        if "UTC" in time_col:
            # Convert ISO UTC offset (e.g., 'UTC+02:30', 'UTC-2') to inverted timedelta
            utc_offset = re.search("(UTC[+-][^)]+)", time_col).group(1)
            time_add = tzstr(utc_offset.replace(":", ""), posix_offset=True).utcoffset(None)
        if time_add:
            time_add_delta = pd.to_timedelta(time_add)
            df_meta["Datetime"] += time_add_delta
        return df_meta.drop(columns=["Date", time_col])
    return df_meta


def load_csv_castaway(file: Path, metadata={}, **read_kwargs) -> tuple[pd.DataFrame, dict]:
    """
    Чтение данных YSI Castaway CTD в dataframe
    :param file: input data path (csv / xlsx)
    :param metadata: dict, defaults to {}. If not contains 'Latitude' then we assume that file contains it in header.
    :return df, metadata:
    - df: данные
    - metadata: dict, обновленные исходные метаданные
    Notes:
    Input Data columns (in order):
    'Pressure (Decibar)',
    'Depth (Meter)',
    'Temperature (Celsius)',
    'Conductivity (MicroSiemens per Centimeter)',
    'Specific conductance (MicroSiemens per Centimeter)',
    'Salinity (Practical Salinity Scale)',
    'Sound velocity (Meters per Second)',
    'Density (Kilograms per Cubic Meter)
    """
    metadata_out = metadata.copy()
    if not metadata.get("Latitude"):
        with file.open() as f:
            n_header = 28  # строк, длина заголовка
            lines = [
                line for i, line in enumerate(f) if i < n_header
            ]  # считывание файла в список
            # Загрузка табличных данных в датафрейм
            df = pd.read_csv(f, sep=",", **read_kwargs)

            # Считывание заголовка
            # выдираем дату и время из 3 строки (открытие и разбитие строки, затем выбор посимвольно)
            a = lines[2]
            a = a.split(",")
            year = a[1][0:4:1]
            month = a[1][5:7:1]
            day = a[1][8:10:1]
            hour = a[1][11:13:1]
            minute = a[1][14:16:1]
            second = a[1][17:19:1]

            # Время в формате yyyy-mm-ddThh:mm:ss
            df["Datetime"] = pd.to_datetime(
                f"{year}-{month}-{day}T{hour}:{minute}:{second}"
            )
            # Координаты: выдираем широту из 9 строки (открытие и разбитие строки)
            b = lines[9]
            b = b.split(",")
            metadata_out.setdefault("Latitude", float(b[1]))
            # выдираем широту из 10 строки (открытие и разбитие строки)
            c = lines[10]
            c = c.split(",")
            metadata_out.setdefault("Longitude", float(c[1]))
    else:
        df = load_excel_castaway(fun_load=partial(pd.read_csv, sep=","))

    # # Удаление лишних столбцов
    # df = df.drop(
    #     columns=["Time (Seconds)", "Depth (Meter)"], errors="ignore"
    # )

    return df, metadata_out


def load_excel_castaway(
    file: Path, metadata={}, fun_load=pd.read_excel, **read_kwargs
) -> tuple[pd.DataFrame, dict]:
    """
    :param file: input data path xls(x)
    :param metadata: dict, defaults to {}. If not contains 'Latitude' then we assume that file contains it in header.
    :return df, metadata:
    - df: данные
    - metadata: dict
    Notes:
    Input Data columns (in order):
    'Pressure (Decibar)',
    'Depth (Meter)',
    'Temperature (Celsius)',
    'Conductivity (MicroSiemens per Centimeter)',
    'Specific conductance (MicroSiemens per Centimeter)',
    'Salinity (Practical Salinity Scale)',
    'Sound velocity (Meters per Second)',
    'Density (Kilograms per Cubic Meter)
    """
    df = fun_load(
        file,
        dtype={
            "Pressure (Decibar)": float,
            "Depth (Meter)": float,
            "Temperature (Celsius)": float,
            "Conductivity (MicroSiemens per Centimeter)": float,
            "Specific conductance (MicroSiemens per Centimeter)": float,
            "Salinity (Practical Salinity Scale)": float,
            "Sound velocity (Meters per Second)": float,
            "Density (Kilograms per Cubic Meter)": float,
        },
        # Игнорирование лишних столбцов
        usecols=lambda col: col not in {
            "Time (Seconds)",
            "Depth (Meter)",
            "Density (Kilograms per Cubic Meter)",
            "Specific conductance (MicroSiemens per Centimeter)",
        },
        **read_kwargs
    )

    # Переименовываем колонки выходных данных на стандартные названия
    try:
        bad2good = {
            'Salinity (Practical Salinity Scale)': "Salinity (PSU)",
            'Sound velocity (Meters per Second)': "Sound velocity (m/s)",
        }
        df.rename(columns=bad2good, inplace=True, errors="raise")
    except KeyError:
        df.rename(columns=bad2good, inplace=True)
        not_renamed = set(bad2good.values()).difference(df.columns)
        if any(not_renamed):
            raise KeyError(
                f"Not defined col in raw data: {list(not_renamed)}"
            ) from None



    return df, metadata


def load_mat_castaway(
    file: Path, metadata={}, fun_load=pd.read_excel, **read_kwargs
) -> tuple[pd.DataFrame, dict]:
    """
    :param file: input data path xls(x)
    :param metadata: dict, defaults to {}. If not contains 'Latitude' then we assume that file contains it in header.
    :return df, metadata:
    - df: данные
    - metadata: dict
    Notes:
    Input Data:
    ['__header__', '__version__', '__globals__', 'Time', 'Pressure', 'Temperature', 'Conductivity',
     'CastTimeUtc', 'CastTimeLocal', 'IsCast', 'IsPointMeasurement', 'IsInvalid', 'IsUserSpecifiedLocation',
     'DefaultLatitude', 'DefaultAltitude', 'LatitudeStart', 'LongitudeStart', 'AltitudeStart', 'LatitudeEnd',
     'LongitudeEnd', 'AltitudeEnd', 'CastDurationSeconds', 'SamplesPerSecond', 'ElectronicsCalibrationDate',
     'ConductivityCalibrationDate', 'TemperatureCalibrationDate', 'PressureCalibrationDate'
    ]
    """
    data_names_map = {
        "Datetime": 'Time',
        "Pressure (Decibar)": 'Pressure',
        "Temperature (Celsius)": 'Temperature',
        "Conductivity (MicroSiemens per Centimeter)": 'Conductivity'
    }

    data = loadmat(file, simplify_cells=True)

    # metadata for time (UTC) of data
    meta_loaded = {"Datetime": datetime(*data['CastTimeUtc'].astype(np.int32).tolist())}

    # Dataframe

    # Check data status and if bad then check fully bad data columns to warn
    if data["IsInvalid"]:
        start = 1  # exclude meta column: time
        bad_cols = ", ".join(k for k in list(data_names_map.values())[start:] if not data[k].any())
        lf.warning(
            "Data in file was marked as invalid{} - deleting".format(
                f"(all data are bad in column{'s' if len(bad_cols) > 1 else ''}: {bad_cols})"
                if bad_cols
                else ""
        ))
        df = pd.DataFrame()  # return empty data
    else:
        try:
            nrows = read_kwargs["nrows"]
            for k in data_names_map.values():  # cut data to nrows for each column
                data[k] = data[k][:nrows]
        except KeyError:
            pass
        df = pd.DataFrame.from_dict({k: data[v].tolist() for k, v in data_names_map.items()})
        df["Datetime"] = meta_loaded["Datetime"] + pd.to_timedelta(df["Datetime"], unit="s")

    # Other metadata
    # - mean coordinate
    max_diff_warn = 0.1
    for k in ["Latitude", "Longitude"]:
        arr = []
        for sfx in ["Start", "End"]:
            # abbreviate as used in my HDF5 logs
            meta_loaded[f"{k[:3]}_{sfx[:2]}".capitalize()] = _ = data[f"{k}{sfx}"]
            arr.append(_)
        meta_loaded[k] = np.nanmean(arr).item()
        if np.diff(arr) > max_diff_warn:
            lf.warning(f"Difference between {k} at start and end of cast is more than 0.1°")

        meta_loaded[k] = np.mean(arr).item()
    if not data["IsCast"]:
        lf.warning("Data in file was marked as not a cast")

    check_date = datetime(*max([
        data[k].astype(np.int32).tolist()
        for k in [
            'ElectronicsCalibrationDate',
            'ConductivityCalibrationDate',
            'TemperatureCalibrationDate',
            'PressureCalibrationDate',
    ]]))
    meta_out = {**meta_loaded, **{k: v for k, v in metadata.items() if v is not None}}
    update_meta_check_date(meta_out, check_date)
    return df, meta_out


def load_txt_saiv(file: Path, metadata={}, **read_kwargs) -> tuple[pd.DataFrame, dict]:
    """
    Чтение данных CTD SAIV в dataframe
    :param file: input data path (csv / txt)
    :param metadata: dict, defaults to {}.
    :return df, metadata:
    - df: данные
    - metadata: dict, обновленные исходные метаданные
    Notes:
    Check that input Data columns is in this order:
    - "Ser": float,
    - "Meas": float,
    - "Sal.": float,
    - "Cond.": float,
    - "Temp": float,
    - "Ox %": float,
    - "mg/l": float,
    - "F (µg/l)": float,
    - "T (FTU)": float,
    - "Density": float,
    - "S. vel.": float,
    - "Press": float,
    - "Date": str,
    - "Time": str,
    """
    dtype = {
        "Ser": float,
        "Meas": float,
        "Salinity (PSU)": float,
        "Conductivity (mS/cm)": float,
        "Temperature (Celsius)": float,
        "Oxygen (%)": float,
        "Oxygen (mg/l)": float,
        "Fluorescence (mkg/l)": float,
        "Turbidity (FTU)": float,
        "Density": float,
        "Sound velocity (m/s)": float,
        "Pressure (Decibar)": float,
        "Date": str,
        "Time": str,
    }
    df = pd.read_csv(
        file,
        sep="\t",
        skiprows=4,
        names=dtype.keys(),
        dtype=dtype,
        # Игнорирование лишних столбцов
        usecols=lambda col: col not in {
            "Ser",
            "Meas",
            "Salinity (PSU)",  # will be calculated after C and T correction
            "Density",
        },
        encoding="cp1251",
        # encoding_errors="ignore",  # or "replace",
        **read_kwargs,
    )

    date_val = (
        pd.to_datetime(df["Date"], format="%d.%m.%Y") + pd.to_timedelta(df["Time"])  # , unit='ms'
    )
    df["Datetime"] = date_val
    del df["Time"]
    del df["Date"]
    return df, metadata


def load_excel_saiv(file: Path, metadata={}, **read_kwargs) -> tuple[pd.DataFrame, dict]:
    """
    :param file: input data path xls(x)
    :param metadata: dict, defaults to {}. If not contains 'Latitude' then we assume that file contains it in header.
    :return df, metadata:
    - df: данные
    - metadata
    """
    df = pd.read_excel(
        file,
        dtype={
            "Date": str,
            "Time": str,
            "Pressure (Decibar)": float,
            "Temperature (Celsius)": float,
            "Conductivity (mS/cm)": float,
            "Salinity (PSU)": float,
            "Oxygen (%)": float,
            "Oxygen (mg/l)": float,
            "Fluorescence (mkg/l)": float,
            "Turbidity (FTU)": float,
            "Sigma (kg/m3)": float,
            "Sound velocity (m/s)": float,
            "Station": str,
            "Cruise": str,
            "Latitude": float,
            "Longitude": float,
        },
        **read_kwargs
    )
    return df, metadata


def load_csv_sst48(file: Path, metadata={}, sep=",", **read_kwargs) -> pd.DataFrame:
    """
    Чтение данных SST48 CTD в dataframe
    :param file: input data path (csv / TOB / xlsx)
    :param metadata: dict, defaults to {}. If not contains 'Latitude' then we assume that file contains it in
    header.
    :return df, metadata:
    - df: данные
    - metadata
    """
    # Input Data columns (in order)
    #Datasets IntD IntD Press Temp Cond Salin Sigma sat DO_mg Sound Vbatt
    #; [DaTim] [DaTim] [ dBar] [ °C] [mS/cm] [ PSU] [kg/m3] [ %] [ mg/l] [ m/s] [ V]
    # 1 20.01.2025 15:01:29.988 0.09 11.2653 0.0102 0.010 -0.41 102.550 11.22 1452.24 11.03

    dtype={
        "Date": str,
        "Time": str,
        "Pressure (Decibar)": float,
        "Temperature (Celsius)": float,
        "Conductivity (mS/cm)": float,
        "Salinity (PSU)": float,
        "Sigma (kg/m3)": float,
        "Oxygen (%)": float,
        "Oxygen (mg/l)": float,
        "Sound velocity (m/s)": float,
        "Vbatt": float,
    }
    b_tob_format = sep == r"\s+" or file.suffix == ".TOB"  # TOB file format
    if b_tob_format:
        dtype = {"#": int, **dtype}
    else:
        read_kwargs["skipinitialspace"] = True  # SST CSV has weird spaces
    df = pd.read_csv(
        file,
        sep=sep,  # ","
        skiprows=34,
        names=dtype.keys(),
        dtype=dtype,
        # Игнорирование лишних столбцов
        usecols=lambda col: col
        not in {
            "#",
            "Vbatt",
            "Salinity (PSU)",  # will be calculated after C and T correction
        },
        encoding="cp1251",
        # encoding_errors="ignore",  # or "replace",
        **read_kwargs,
    )

    date_val = (
        pd.to_datetime(df["Date"], format="%d.%m.%Y")
        + pd.to_timedelta(df["Time"])  # , unit='ms'
    )
    df["Datetime"] = date_val
    del df["Time"]
    del df["Date"]
    return df, metadata

load_tob_sst48 = partial(load_csv_sst48, sep=r"\s+")


def load_excel(file, metadata, **read_kwargs):
    lf.debug("Simple excel loading...")
    df = pd.read_excel(file, **read_kwargs)
    return df, metadata


def apply_poly(df, metadata):
    """
    Apply polynomial corrections to data based on coefficients stored in the YAML file.
    This function looks up the appropriate coefficients based on device, check date and parameters.
    The function searches for coefficients in the YAML file for each column in the dataframe
    that has corresponding polynomial coefficients defined for the specific device and check date.
    It applies polynomial corrections using the nearest previous check date if exact match not found.
    """
    device_name = probe_to_folder.get(metadata["Probe"], metadata["Probe"])
    meta_datetime = pd.to_datetime(metadata["Datetime"])

    # # Convert metadata datetime to check date format for coefficient lookup
    # try:
    #     # Use metadata["Datetime"] to find appropriate coefficients
    #     check_date = meta_datetime.strftime("%d.%m.%Y")
    # except (KeyError, ValueError):
    #     # Fallback if Datetime is not available
    #     check_date = "11.04.2024"  # Default fallback date

    # Apply corrections for columns that exist in the dataframe and have coefficients in YAML file
    coefs_dict = get_device_coef(device=device_name)
    check_date_max = datetime.min
    poly_applied = {}
    for param, (check_date, polynom) in get_param_date_coef(coefs_dict, meta_datetime).items():
        if param in df.columns:
            if polynom:
                df[param] = np.polyval(polynom, df[param].values)
                lf.debug(f"{param} correction using {polynom=} {check_date} applied")
                check_date_max = max(check_date_max, check_date)
                poly_applied[param] = polynom
            else:
                lf.debug(f"No polynomial coefficients found for {device_name}, {check_date}, {param} - leaving uncorrected")
    # Update check date with max coefficient date
    meta_out = metadata.copy()
    update_meta_check_date(meta_out, check_date_max)
    meta_out["poly_applied"] = poly_applied
    return df, meta_out


def corr_castaway(df, metadata) -> tuple[pd.DataFrame, dict]:
    # Перевод электропроводности из мкСм/см в мСм/см, коррекция температуры.
    old = "Conductivity (MicroSiemens per Centimeter)"
    if old not in df.columns:
        lf.warning(f"no {old} in loaded data!")
    else:
        cur = "Conductivity (mS/cm)"
        df.rename(columns={old: cur}, inplace=True)  # Изменение названий колонок
        df[cur] = df[cur] / 1000

    return df, metadata


def corr_saiv(df, metadata) -> tuple[pd.DataFrame, dict]:
    # # Переименовываем колонки на стандартные полные названия
    # try:
    #     bad2good={
    #         "Press": "Pressure (Decibar)",
    #         "Temp": "Temperature (Celsius)",
    #         "Cond.": "Conductivity (mS/cm)",
    #         "Sal.": "Salinity (PSU)",
    #         "Ox %": "Oxygen (%)",
    #         "mg/l": "Oxygen (mg/l)",
    #         "F (g/l)": "Fluorescence (mkg/l)",
    #         "T (FTU)": "Turbidity (FTU)",
    #         "Density": "Sigma (kg/m3)",
    #         "S. vel.": "Sound velocity (m/s)",
    #     }
    #     df.rename(columns=bad2good, inplace=True, errors="raise")
    # except KeyError:
    #     df.rename(columns=bad2good, inplace=True)
    #     not_renamed = set(bad2good.values()).difference(df.columns)
    #     if any(not_renamed):
    #         raise KeyError(f"Not defined col in raw data: {list(not_renamed)}") from None
    #     # else all already renamed, so go on

    """
    Функция оставлена как пример возможности доп. коррекции конкретного зонда до вызова apply_poly()
    """
    meta_out = metadata.copy()
    return df, meta_out


def corr_sst48(df, metadata) -> tuple[pd.DataFrame, dict]:

    """
    Функция оставлена как пример возможности доп. коррекции конкретного зонда до вызова apply_poly()
    """
    meta_out = metadata.copy()
    return df, meta_out


def corr_sst90(df, metadata) -> tuple[pd.DataFrame, dict]:

    """
    Функция оставлена как пример возможности доп. коррекции конкретного зонда до вызова apply_poly()
    """
    meta_out = metadata.copy()
    return df, meta_out


# Next 3 functions are copied from And0k's h5toGrid.csv_specific_proc.py to convert csv_specific_param to dict of functions ready to apply to data dataframe
# ----------------------------------------------------------------------

def log_corr(
    key: str,
    functions_str: Sequence[str],
    logged_set: set = set(),
    msg_prefix="Correction ",
    msg_suffix=" applied",
) -> None:
    """
    - Show info message that `functions_str` is applied to `key` (about operations in `loaded_corr()`)
    - Add 'log_corr' + key to logged_set to show error message on repeating call with same key
    :param key: key of csv_specific_param triggering specific calculations when func will be called and this
    message about
    :param functions_str: string representing operations applied
    :param logged_set: set to add 1 time logged message field
    :return:
    """
    key_full = f"log_corr-{key}" if key else "log_corr"
    if key_full in logged_set:  # log 1 time i.e. in only one 1 dask partition
        lf.error("".join([msg_prefix, str(list(functions_str)), msg_suffix, " again!"]))
    else:
        logged_set.add(key_full)
        lf.info("".join([msg_prefix, str(list(functions_str)), msg_suffix]))


def param_funs_closure(
    csv_specific_param: Mapping[str, Callable[[str], Any] | float],
    logged_set: set,
    proc_key=""
) -> Mapping[str, Callable[[str], Any]]:
    """
    Used by corr_and_log(). Converts dict `csv_specific_param` to new dict by removing key suffixes and
    replace each value with function of one Mapping like variable
    :param csv_specific_param:
    :param logged_set: used to keep temporary variables between multiple calls in log_corr
    :return: dict of functions, having arguments of one Mapping like variable
    """
    params_funs = {}
    # def fun(param, fun_id, v):
    #     param_closure = param
    #     if fun_id == 'fun':
    #         def fun_closure(x):
    #             return v(x[param_closure])
    #     elif fun_id == 'add':
    #         def fun_closure(x):
    #             return x[param_closure] + v
    #         # or a.eval(f"{param} = {param} + {v}", inplace=True)
    #     else:
    #         raise KeyError(f'Error in csv_specific_param: {k}: {v}')
    #     return fun_closure

    for k, fun_or_const in csv_specific_param.items():
        param, fun_id = k.rsplit("_", 1)
        if fun_id == "fun":

            def fun_factory(prm, fun):
                param_closure = prm
                v_closure = fun

                params_closure = fun.__code__.co_varnames
                if len(params_closure) <= 1:

                    def fun_closure(x):
                        return v_closure(x[param_closure])
                else:
                    params_closure = list(params_closure)

                    def fun_closure(x):
                        return v_closure(*x[params_closure].T.values)

                fun_closure.log_name = f"{fun.__code__}"

                return fun_closure

        elif fun_id == "add":

            def fun_factory(prm, const):
                param_closure = prm
                v_closure = const

                def fun_closure(x):
                    return x[param_closure] + v_closure

                # or a.eval(f"{prm} = {prm} + {const}", inplace=True)
                fun_closure.log_name = f"{fun_id} {fun_or_const}"

                return fun_closure

        else:
            # raise KeyError(f'Error in csv_specific_param: {k}: {fun_or_const}')
            continue
        params_funs[param] = fun_factory(param, fun_or_const)
        # f"{param} = {fun_or_const}({param})
    if params_funs:
        log_corr(
            proc_key,
            [fun.log_name for fun in params_funs.values()],  # [", ".join()]
            logged_set,
            msg_prefix=f"Correction to {', '.join(params_funs.keys())}: ",
        )
    return params_funs


def corr_and_log(
    df: pd.DataFrame | np.ndarray,
    csv_specific_param: Mapping[str, Any] | None = None,
    logged_set: set = set(),
    proc_key=""
) -> pd.DataFrame:
    """
    Specified prep&proc of data:

    :param a: numpy record array. Will be modified inplace.
    :param logged_set: remember processed parameters to log warn/error if processed more than once
    :param csv_specific_param: {param_suffix: fun_expr} where ``suffix`` in ``param_suffix`` key can be 'fun' or 'add':
    - 'fun': fun_expr specifies function assign to ``param``
    - 'add': fun_expr specifies value to add to ``param`` to modify it
    Note: fun code must have args and outputs that are column names of loaded DataFrame
    :param: part of key which will be combined with `csv_specific_param` to add result to `logged_set`
    :return: pandas.DataFrame
    """
    if csv_specific_param is not None:
        params_funs = param_funs_closure(csv_specific_param, logged_set, proc_key)
        if params_funs:
            return df.assign(**params_funs)
    return df  # .copy() need?


def load_and_calc(
        file: Path, metadata: Mapping = {}, data_time_add=None
    ) -> tuple[pd.DataFrame, dict]:
    """
    Main function to process CTD
    1. Load and corrects any CTD data if corresponding functions are defined in this module.
    2. Fills absent metadata from data or asks user for input
    3. Calculates derived parameters

    Functions for `load` and `correction` actions  are determined based on the probe type and file format from metadata and its names must be defined in this module using the following naming convention:
    (action: "load" + format or "corr") + (probe type suffix)

    :param file: Path object pointing to the CTD data file to be processed
    :param metadata: Dictionary containing metadata for the CTD cast. Defaults to {}.
    :return: Tuple[pd.DataFrame, dict]: A tuple containing:
    - pd.DataFrame: Processed CTD data
    - dict: Updated metadata dictionary

    Notes:
        The function determines the appropriate loading and correction functions based on the probe
        type and file format. It handles Excel files (calls `load_excel*` function) if file suffix starts with .xls else calls `load_{ext}*`. If required metadata (latitude,
        longitude) is missing, it will attempt to find it in the data or metadata, or prompt the
        user for input.

        fun["load"] не должен присваивать время из метаданных т.к. их корр. раньше

    Examples:
        >>> file_path = Path("ctd_data.csv")
        >>> metadata = {"Probe": "SBE19", "Latitude": 45.5, "Longitude": -123.4}
        >>> df, meta = load_and_calc(file_path, metadata)
    """

    # Get function for actions (loading: "load", correct: "corr") specific to probe and file format
    suffix = probe_to_folder.get(metadata["Probe"], metadata["Probe"]).lower()
    fun = {}
    for action, format in [("load", file.suffix.lower()[1:]), ("corr", "")]:  # not need format if "corr"
        fun[action] = file_utils.func_from_module(action, format, suffix, module = sys.modules[__name__])

    # Execute actions
    df, metadata_out = fun["load"](file, metadata)  # calling something like `load_csv_castaway()`
    if data_time_add:  # Коррекция времени данных
        time_add = pd.to_timedelta(data_time_add)
        if time_add:
            df = corr_and_log(
                df,
                {"Datetime_add": time_add},
                proc_key="*".join([metadata["Station"], metadata.get("meta_base", "")]),
                # or proc_key=file.name
            )

    # Сохранение  времени в метаданные (с запросом если "Datetime" не в df и не в metadata_out)
    metadata_out = set_meta_date(df, metadata_out)
    try:  # Проверка остальных необходимых метаданных
        coords = [metadata_out[coord_name] for coord_name in ["Latitude", "Longitude"]]
    except KeyError:
        # Запрос ввода остальных необходимых метаданных
        fields = {
            "Latitude": "широту",
            "Longitude": "долготу",
        }
        for field, description in fields.items():
            if field in df.columns:
                continue
            # Если в таблице требуемого параметра не найдено, то берем колонку, начинающуюся
            # с его первых 3х букв любым регистром и переименовываем ее в требуемое название

            # Поиск в метаданных (преобразуем в формат dataframe чтоб применить эту логику)
            df_metadata = pd.DataFrame.from_dict([metadata])
            _ = log_ask.find_col_or_ask(df_metadata, field, description, 3, b_ask=False)
            if _:
                bad_col = set(metadata.keys()).difference(df_metadata.columns).pop()
                del metadata_out[bad_col]
                metadata_out[field] = float(_)
            else:
                # Поиск в данных или просим пользователя ввести данные
                _ = log_ask.find_col_or_ask(df, field, description, 3)
                b_renamed = field in df.columns
                if not b_renamed:
                    metadata_out[field] = float(_)

        #lf.info("Obtained metadata inputted manually: {}".format({k: metadata_out[k] for k in fields}))
        coords = []
        for coord_name in ["Latitude", "Longitude"]:
            coord = metadata_out.get(coord_name)
            if coord is None:
                coord = float(df.loc[df.index[0], coord_name])
            coords.append(coord)

    df, metadata_out = fun["corr"](df, metadata_out)  # calling something like `corr_castaway()`

    # Apply polynomial corrections from YAML file based on device, check date and parameters
    df, metadata_out = apply_poly(df, metadata_out)

    # Расчет параметров
    df, sa, ct = calc_ctd(df, *coords)
    # Пересчет нас. кислородом %, если был применен коэф. для концентрации mg/l, а для нас. - нет.
    poly_applied = metadata_out.get("poly_applied", [])
    if "Oxygen (mg/l)" in poly_applied and "Oxygen (%)" not in poly_applied:
        df["Oxygen (%)"] = DO_from_SA(df["Oxygen (mg/l)"], df["Salinity (PSU)"], sa, ct)

    return df, metadata_out


def to_standard_format(df, metadata):
    """
    Модификация данных df, чтобы они:
    - имели одинаковое время "Datetime" в формате datetime64 без без указания зоны
    - содержали все и только нужные колонки в нужной последовательности (в т.ч. метаданные)
    - имели требуемое округление
    Note: Приоритет времени за метаданными
    :param df:
    :param metadata:
    :return:
    """
    # нужные метаданные (те что в возможных колонках)
    metadata_use = {k: v for k, v in metadata.items() if k in order_precision}
    # результирующие колонки
    cols_out_set = set(metadata_use).union(df.columns)
    # в нужном порядке:
    cols_out = {k: v for k, v in order_precision.items() if k in cols_out_set}
    try:
        metadata_use["Check date"] = "{:%d.%m.%Y}".format(metadata_use["Check date"])
    except KeyError:
        pass  # cols_out["Check date"] = None
    except TypeError:
        del cols_out["Check date"]
    # Добавление колонок метаданных, упорядочивание колонок и округление
    # Замена времени на время из метаданных (будет одинаковое во всех строках)
    df = df.assign(**metadata_use)[cols_out.keys()].round(
        {k: v for k, v in cols_out.items() if v is not None}
    )
    return df
