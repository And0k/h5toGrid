"""
file utils
"""
import importlib
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from data_layout import constants as dlc

from . import file_alt_standard, log_ask, log_class

lf = log_class.styled_logger(__name__)

try:
    import xarray as xr
except ImportError:
    lf.warning("`xarray` library is not installed. Saving to netCDF step will be skipped.")
    xr = None

possible_data_ext = ("*.csv", "*.txt", "*.tob", "*.xls", "*.xlsx", "*.mat", "*.cnv")


def search_meta(
    search_dir: Path, word_check_first=None, word_in_file={"coord": "coord", "meta": ""}
) -> tuple[list[Path], dict[str, list[Path]]]:
    """
    Поиск файлов метаданных.
    Используется перебор порядка частей имени файла (т.к. не специфицирован), но скорее всего, включает:
    - короткое название прибора `probe_dir` если для разных приборов есть свой файл метаданных
    - "meta", если в дир. содержатся еще файлы кроме ф-ла навигации (кот. должен содержать "coord")
    :param path_probe: путь к каталогу прибора, рядом с которым (а не внутри которого) должны располагаться файлы метаданных
    :param probe_dir: сокращенное название прибора, если не задано (по умолчанию), то используется имя директории из `path_probe`. Используется для приоритизации поиска метаданных соответствующих прибору.
    :return: dict, содержащий 2 поля со списками:
    - "coord": список файлов с координатами
    - "meta": список файлов основных/других метаданных
    """

    if word_check_first is None:
        word_check_first = search_dir.name
    files_out = {k: [] for k in word_in_file}
    for meta_glob in [  # patterns in priority order to maximize probability to find right file first
        f"*meta*{word_check_first}*",
        f"*{word_check_first}*meta*",
        f"*{word_check_first}*",
        "*",
    ]:
        # Search (excluding temporary files which are started with "~")
        files = search_dir.glob(f"[!~]{meta_glob}.xls*")
        for file in files:
            for type, word in word_in_file.items():
                # append only if `word` in file name or no `word` required
                if word not in file.stem:
                    continue
                files_out[type].append(file)
                break
    return files_out


def func_from_module(action: str, format: str, suffix: str, module):
    """
    Get function based on action, file format and probe type suffix.
    :param action: action to perform: "load" / "corr"
    :param format: file format: "excel", "csv", etc (without dot, lower case)
    :param suffix: probe type suffix: "sbe19", "sbe37", etc (lower case). If function with specified suffix
    does not exists, standard function without suffix will be returned.
    """

    # Redirect to generalized functions for some extensions
    if format.startswith("xls"):
        format = "excel"
    # elif format.startswith("tob"):
    #     format = "csv"

    words = [w for w in (action, format, suffix) if w]
    try:
        fun = getattr(module, "_".join(words).lower())
    except AttributeError:  # try standard action
        fun = getattr(module, "_".join(words[:-1]).lower())
    return fun


def files_in_dir(dir, search_globs=possible_data_ext):
    raw_files = []  # Список всех входных файлов
    n_raw_files = 0
    for glob in search_globs:
        _ = list(dir.glob(glob))
        n = len(_)
        if n:
            raw_files += _
            lf.info(f'Found {n} {glob} data files: "{_[0]}" .. "{_[-1].name}"')
            n_raw_files += n
    if not n_raw_files:
        raise IndexError(f'Не найдено файлов {"|".join(search_globs)} в "{dir}"')
    return raw_files


def rename_files(
    dates,
    masks: str | Sequence[str],
    pattern: Path|str,
):
    """
    :param dates: {path: date} mapping of files to dates
    :param masks: mask for files to be renamed, with optional "{path}", "{stem}" variables
    - to get file from `dates` value parent `path` or
    - to fill with `dates` value `stem`
    :param pattern: Output file name including (optional) "{date}" and "{stem}" variables. If it is `Path`,
    then pattern.name will be formatted with `date` and `stem` and result moved to directory `pattern.parent`.

    """
    if isinstance(masks, str):
        masks = masks.split("|")
    if not masks:
        print('Nothing to do: "masks" argument is empty!')
        return

    for i1, (file_in, date) in enumerate(dates.items(), start=1):
        done_for_suffixes = []
        i_add = 1
        if isinstance(pattern, Path):
            out_name_pattern = pattern.name
            out_name_dir = pattern.parent
        else:
            out_name_pattern = pattern
            out_name_dir = file_in.parent
        out_stem = out_stem0 = out_name_pattern.format(date=date, stem=file_in.stem)
        # (`out_stem0` saves original `out_stem` to easy update it in cycle if it will be required)
        for mask in masks:
            file = (
                file_in
                if mask == "{path}"
                else file_in.with_suffix(mask.lstrip("*"))
                if mask.startswith((".", "*."))
                else file_in.with_name(mask.format(stem=file_in.stem))
            )
            suffix = file.suffix
            try:
                while True:
                    try:
                        file.rename(
                            (out_name_dir / f"{out_stem}").with_suffix(suffix)
                        )
                        break
                    except FileExistsError:
                        out_stem = f"{out_stem0}~{i_add}"
                        i_add += 1
                        continue
            except FileNotFoundError:
                continue
            done_for_suffixes.append(suffix)
        print(
            i1,
            file.stem,
            "=>",
            (f"{out_stem}{suffix}" if len(done_for_suffixes) == 1 else f"{out_stem} ({done_for_suffixes!r})"),
        )




def files_data_start_date(
        raw_dir, load_fun_probe_sfx=None, search_globs=possible_data_ext, folder_to_probe={}
    ):
    raw_dir = Path(raw_dir)
    if not load_fun_probe_sfx:
        if raw_dir.name.lower() in dlc.exported_dir_names | dlc.binary_raw_dir_names | dlc.raw_dir_names:
            probe_dir = raw_dir.parent.name
            load_fun_probe_sfx=folder_to_probe.get(probe_dir, probe_dir)
        else:
            load_fun_probe_sfx = ""
    raw_files = files_in_dir(raw_dir, search_globs=search_globs)
    raw_sfxes = set(file.suffix for file in raw_files)
    fun_load = {}
    for raw_sfx in raw_sfxes:
        fun_load[raw_sfx] = func_from_module(
            "load",
            format=raw_sfx.lower()[1:],
            suffix=load_fun_probe_sfx,
            module = sys.modules[__name__]
        )
    start_times = {}
    for file in raw_files:
        df_row1, metadata = fun_load[file.suffix](file, nrows=1)
        try:
            start_times[file] = df_row1["Datetime"].iat[0]
        except KeyError:
            try:
                start_times[file] = metadata["Datetime"]
            except KeyError:
                lf.warning(f'No "Datetime" in "{file}" data or metadata! Using file creation time instead')
                start_times[file] = datetime.fromtimestamp(file.stat().st_ctime)  # file creation time
    return start_times


# # Preprocess the probe names to check for case-insensitive matches in filenames
# # Create a list of tuples sorted by descending length of the long name to handle overlapping names
# probe_names = sorted(
#         probe_long_name_to_folder.items(),
#         key=lambda x: len(x[0]),
#         reverse=True
#     )

def get_probe_folder(file, b_rename_files=False, folder_to_probe={}, probe_long_name_to_folder={}):

    try:
        i_exp = file.parts.index(dlc.ctd_exported_dir)
    except (ValueError, IndexError):
        # also can try:
        # if raw_dir.name.lower() in ("raw", "_raw"):

        # file_name_lower = file.name.lower()
        # action = "load"
        sfx = file.suffix.lower()
        if sfx in (".xls", ".xlsx"):
            sfx = "excel"
        raw_dir = file.parent
        for probe_folder in probe_long_name_to_folder.values():
            try:
                # fun = func_from_module(action, sfx, probe_folder)
                dates = files_data_start_date(
                    raw_dir, load_fun_probe_sfx=probe_folder,
                    search_globs=[file.name], folder_to_probe=folder_to_probe
                )
                if b_rename_files:
                    rename_files(
                        dates, masks=[] + list([file.name]), pattern="{date:%y%m%d_%H%M}"
                    )
            except AttributeError:
                # no function to load such probe?
                continue
            except Exception:
                # can not load because loading function mismatched to probe
                continue
                lf.exception("")
            # todo: get_min_time by loading
            break
        else:
            return None

        # # Search for probe long name in the file name
        # for long_name, folder in probe_names:
        #     if long_name.lower() in file_name_lower:
        #         probe_folder = folder
        #         break

        return probe_folder
    else:
        return file.parts[i_exp - 1]
        # raw_dir = file.parent# Path("/".join(file.parts[:i_exp - 1]))


def rename_ctd_raw(
    raw_dir, search_globs=None, rename_also=".SRD", stations_from_meta=True, folder_to_probe={}
    ):
    """

    :param raw_dir:
    :param rename_also: file name glob pattern (can also include {name} and see `rename_files()` 1st arg. keys)
    >>> c.rename_ctd_raw(r"D:/WorkData/CTD_data_for_ODV/NORD1_20.02.2024/CTD/SST48/RAW", rename_also="{name}.SRD")
    """
    raw_dir = Path(raw_dir)
    if "*" in raw_dir.name:
        search_globs=[raw_dir.name]
        raw_dir = raw_dir.parent
    elif search_globs is None:
        search_globs = possible_data_ext  # ("*.csv", "*.xls", "*.tob", ...)
    dates = files_data_start_date(raw_dir, search_globs=search_globs, folder_to_probe=folder_to_probe)
    if stations_from_meta:
        # todo: get stations from meta
        lf.warning("get stations from meta is not implemented yet!")
    rename_files(dates, masks=[rename_also] + list(search_globs), pattern="{date:%y%m%d_%H%M}")


def move_to_cruises_dir(
        cruise_input_dir: Path = None, cruises_input_dir: Path = None,
        probe_folder = None,
        cruises_dir: Path|str = None,
        probe_long_name_to_folder: Mapping[str, str] = {},
        folder_to_probe: Mapping[str, str] = {},
        time_add = None,
        load_meta = None
    ) -> Path:
    """
    Organize files in the cruises directory into the required structure.

    The function **moves each file** in the cruises directory and its subdirectories,
    into subdirectories based on their file type and name if parent directory matches `{Vessel}_DD.MM.YYYY`
    format. In older standard cruises directories: '^(?P<YYMMDD>\\d{6})_(?P<CruiseName>.+)$' move only `_raw`
    directory content.

    Parameters
    ----------
    cruises_dir : required, The output root directory containing organized cruise data.
    cruise_input_dir: current input single cruise dir
    cruises_input_dir: alternative input cruises dir (to search `cruise_input_dir` inside) from where raw data will be moved to organized `cruises_dir`
    probe_long_name_to_folder : Dict[str, str]
        A dictionary mapping probe long names to their corresponding folder names.
        None of the values in this dictionary should match the "{Vessel}_DD.MM.YYYY" format.
    :param time_add: timedelta или конвертируемая в него строка, для определения времени начала круиза
    им метаданных, что в свою очередь нужно для создания папки круиза в формате "{Vessel}_DD.MM.YYYY"
    :return: Path to the directory of the cruise where data was moved or None if no cruise was found. If there
    are multiple cruises, the function returns the directory of the last cruise found.

    Notes
    -----
    - Cruise directories are expected to be in the format "{Vessel}_DD.MM.YYYY".
    - Files containing "coord" or "meta" in their name and with extensions .xlsx, .xls, or .csv
    are moved to "CTD/{Probe}".
    - Other files with extensions .mat, .xls, .csv, .tob, .txt are moved to "CTD/{Probe}/Exported".
    - Remaining files are placed directly in the cruise directory.
    - Existing directory structures are considered, and files are moved or directories created as needed.
    - Probe Name Matching: The function checks each file's name against a list of known probe names (sorted by descending length to handle overlaps) to determine the appropriate probe directory.

    Approach
    1. Identify Cruise Directories: Cruise directories are identified by their names, which follow the format {Vessel}_DD.MM.YYYY.

    2. Classify Files: Files are classified into three categories:
    - Files with extensions .xlsx, .xls, or .csv containing "coord" or "meta" in their names.
    - Other files with extensions .mat, .xls, .csv, .tob, or .txt.
    - All remaining files.

    3. Determine Probe Directory: For files that need to be placed in a probe-specific directory, the probe name is determined by checking the file name against a dictionary of known probe names.

    4. Move Files: Files are moved to their respective directories based on their classification and probe name. Directories are created if they do not exist.
    """
    # Regular expression pattern to match valid cruise directory names
    cruise_re = re.compile(r'^[A-Za-z0-9_]+_\d{2}\.\d{2}\.\d{4}$')
    cruises_out_dir = Path(cruises_dir)
    cruise_in_dir = cruise_input_dir
    if cruise_input_dir:
        cruise_out_folder = cruise_input_dir.name
        cruise_out_dir = cruises_out_dir / cruise_out_folder
    else:
        cruise_out_folder = None
    df_meta = None
    dest_paths = {}
    file_parent_prev = None  # save previous path to avoid re-searching for probe folder

    # Iterate through all files in cruises_input_dir and its subdirectories
    for file in Path(cruises_input_dir if cruises_input_dir else cruise_input_dir).glob('**/*'):
        if file.is_dir():
            # Check if dir is in alternative format dir structure. If so them move raw files and return
            if file.name == "_raw":
                meta_probes = file_alt_standard.find_and_copy_cruise_files(
                    cruise_input_dir=file.parent.parent, copy_to_standard_subdir=cruises_out_dir
                )
                if meta_probes:
                    return cruises_out_dir / meta_probes[0]["Cruise"]
                lf.warning('found "_raw" folder, but it is not in old standard directory structure: skipping')
            continue  # Go next iteration to see what inside `file` or sibling dir

        # Determine input and output cruise directories
        if cruise_input_dir is None:  # If cruise_input_dir is not provided, find it from the file path
            cruise_out_dir = None
            for parent in file.parents:
                if parent == cruises_input_dir:
                    break  # Stop if we reach the cruises_input_dir itself
                if cruise_re.match(parent.name):
                    cruise_out_dir = cruises_out_dir / parent.name
                    cruise_in_dir = parent
                    if cruise_out_folder:
                        if cruise_in_dir.name != cruise_out_folder:
                            lf.warning(
                                f"Multiple input cruise directories found. New: {cruise_in_dir.name}, "
                                f"previous: {cruise_out_folder}"
                            )
                    else:
                        cruise_out_folder = cruise_in_dir.name
                    break
        if not cruise_out_dir:
            # cruise directory need to be determined
            cruise_out_dir = Path("{Cruise}")

        # Normalize file name for case-insensitive checks
        file_name_lower = file.name.lower()
        suffix_lower = file.suffix.lower()

        dest_path = None

        # Check if the file is a coord/meta file
        if suffix_lower in ('.xlsx', '.xls', '.csv') and (
            'coord' in file_name_lower or
            'meta' in file_name_lower
        ):
            if not cruise_out_folder and "meta" in file_name_lower:
                # Read the file to get data to construct the cruise name
                df_meta = load_meta(file, time_add=time_add)

            cruise_out_folder = f"{df_meta['Vessel'].iloc[0]}_{df_meta['Datetime'].iloc[0]:%d.%m.%Y}"
            dest_path = cruise_out_dir / 'CTD' / file.name
        elif suffix_lower in ('.mat', '.xls', '.csv', '.tob', '.txt'):
            if file_parent_prev != file.parent:
                _ = get_probe_folder(file, probe_long_name_to_folder=probe_long_name_to_folder)
                if _:
                    probe_folder = _
            dest_path = cruise_out_dir / 'CTD' / (probe_folder or "{Probe}") / 'Exported' / file.name

        dest_paths[file] = dest_path
        file_parent_prev = file.parent

        # if not probe_folder:
        #     lf.warning("No probe found, move with parents relative to input cruise directory")
        #     relative_to_cruise_path = file.relative_to(cruise_in_dir)
        #     dest_paths[file] = cruise_out_dir / relative_to_cruise_path


    if df_meta is None:
        if not dest_paths:
            lf.warning("No files found, nothing to move")
            return  # No files found, nothing to move
        df_meta = pd.DataFrame({"del_me": None}, index=[0])
    if not cruise_out_folder:
        # Запрос пользователя в случае отсутствия наличия необходимых метаданных
        df_meta = log_ask.find_cols_or_ask(df_meta, fields_description = {
            "Vessel": "название судна",
            "Datetime": "дата и время начала круиза",
            **({} if probe_folder else {"Probe": "название измерительного прибора"}),
        })
        vessel = ",".join(df_meta["Vessel"].unique())
        try:
            cruise_out_folder = "{}_{:%d.%m.%Y}".format(vessel, df_meta["Datetime"].min())
        except Exception as e:
            lf.warning(
                f'Failed to get "Vessel" or "Datetime" from meta {file}: {e}. Ask other fields'
            )
            df_meta = log_ask.find_cols_or_ask(
                df_meta, fields_description = {
                "Cruise": "название рейса",
                **({} if probe_folder else {"Probe": "название измерительного прибора"}),
            })
            cruise_out_folder = df_meta["Cruise"].iat[0]
            if not probe_folder:
                probe_folder = df_meta["Probe"].iat[0]
        if "del_me" in df_meta.columns:
            df_meta.drop(columns=["del_me"], inplace=True)

    # Check destination was found
    if not cruise_out_folder:
        raise FileNotFoundError("Cannot determine cruise folder name, skip moving files")

    # Move files
    for i1, (file, dest_path) in enumerate(dest_paths.items(), start=1):
        if file.is_dir():
            continue  # Skip directories
        parts = list(dest_path.parts)
        if parts[0] == "{Cruise}":
            parts[0] = cruises_out_dir / cruise_out_folder
        if parts[2] == "{Probe}":
            parts[2] = probe_folder
        dest_path = Path(*parts)
        if dest_path != file:  # Ensure destination is different from current path
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            # move file
            file.replace(dest_path)
            lf.debug(f"{i1}. Moved {file} to {dest_path}")
        else:  # If the file is already in the correct location, log it as skipped
            lf.debug(f"{i1}. Skipped {file} (already in the correct location)")
    lf.info("{i1} files moved successfully")
    return cruises_out_dir / cruise_out_folder


# Conversion functions

col_names_odv_to_hdf5 = {
    # "Datetime": "index",
    "Depth (m)": "Depth",
    "Pressure (Decibar)": "Pres",
    "Temperature (Celsius)": "Temp",
    "Conductivity (mS/cm)": "Cond",
    "Salinity (PSU)": "Sal",
    "Oxygen (%)": "O2",  # sat
    "Oxygen (mg/l)": "O2ppm",
    "Fluorescence (mkg/l)": "ChlA",
    "Turbidity (FTU)": "Turb",
    "Sigma (kg/m3)": "SigmaTh",
    "Sound velocity (m/s)": "soundV",
    "Latitude": "Lat",
    "Longitude": "Lon",
    # "Station": None,
    # "Cruise": None,
    # "Probe": None,
    # "Check date": None,
    # "Laboratory": None,
    # "Chief": None,
}

# Create inverse mapping: {encoded_hdf5_col: original_col}
col_names_hdf5_to_odv = {v: k for k, v in col_names_odv_to_hdf5.items()}

inverse_mapping = {v.replace('/', '|'): k for k, v in col_names_odv_to_hdf5.items()}

def col_name_for_hdf5(col):
    """
    Uses global `col_names_odv2hdf5`
    Example usage:
    df.rename(columns=col_name_for_hdf5)
    """
    try:
        return col_names_odv_to_hdf5[col]
    except KeyError:  # If column not in mapping, construct new name from original name
        return col.replace('/', '|')


def col_decode_from_hdf5(col):
    """
    Uses global `col_names_hdf5_to_odv`
    Example usage:
    df.rename(columns=col_decode_from_hdf5)
    """
    try:
        return col_names_hdf5_to_odv[col]
    except KeyError:  # If column not in mapping, construct new name from original name
        return col.replace('|', '/')


def ymd_date(words_to_try):
    for word in words_to_try:
        try:
            date_part = re.search(r"([\d.]{10}|[\d-]{10})", word).group(0)
            stem = "{:%y%m%d}_{}".format(
                        pd.to_datetime(date_part),
                        word.replace(date_part, "").strip("_")
                    )
            break
        except AttributeError:
            pass
    return stem


def h5_append_renaming_cols(db, table, data, **kwargs):
    """
    Append data to HDF5 file with column renaming for compatibility with my abbreviations and pytables
    limitations
    """
    data.rename(columns=col_name_for_hdf5).to_hdf(
        db,
        key=table,
        append=True,
        data_columns=True,
        format="table",
        index=False,
        dropna=True,
    )



# todo ##########################
def to_netcdf(df, meta, nc_out, max_depth_levels=10000, **to_netcdf_kwargs):
    """
    todo
    :param df: _description_
    :param meta:
        "Latitude": 9,
        "Longitude": 9,
        "Station": None,
        "Cruise": None,
        "Probe": None,
        "Check date": None,
        "Laboratory": None,
        "Chief": None,
    :param nc_out: _description_
    """
    if xr is None:
        lf.error("xarray library is required for this function")
        return
    print("Saving netcdf for cruise {Cruise}".format_map(meta))
    depth_col = "Depth (m)"

    # Список станций в текущем рейсе
    stations = [{"cruise": cruise, "probe": probe} for probe in probe_dirs]

    # Определение максимального количества уровней глубины для текущего рейса
    max_depth_levels = 0
    for station in stations:
        csv_path = data_root / station["cruise"] / station["probe"] / dlc.ctd_exported_dir / "data.csv"
        df = pd.read_csv(csv_path)
        config = load_probe_config(station["probe"])
        max_depth_levels = max(max_depth_levels, len(df[depth_col]))

    # Создание массивов для данных
    num_stations = len(stations)
    data_vars = {}
    coord_vars = {"lat": [], "lon": [], "time": []}

    for station_idx, station in enumerate(stations):
        cruise = station["cruise"]
        probe = station["probe"]
        config = load_probe_config(probe)
        metadata = load_station_metadata(cruise, probe)

        # Чтение данных станции
        csv_path = os.path.join(data_root, cruise, probe, "data.csv")
        df = pd.read_csv(csv_path)

        param_cols = list(config["parameters"].keys())

        depth = df[depth_col].values
        num_levels = len(depth)

        # Заполнение данных для каждого параметра
        for param in param_cols:
            if param not in data_vars:
                data_vars[param] = np.full((num_stations, max_depth_levels), np.nan)
            data_vars[param][station_idx, :num_levels] = df[param].values

        # Заполнение глубины
        if "depth" not in data_vars:
            data_vars["depth"] = np.full((num_stations, max_depth_levels), np.nan)
        data_vars["depth"][station_idx, :num_levels] = depth

        # Заполнение координат и времени
        coord_vars["lat"].append(metadata["latitude"])
        coord_vars["lon"].append(metadata["longitude"])
        coord_vars["time"].append(pd.to_datetime(metadata["time"]))

    # Создание xarray Dataset
    ds = xr.Dataset(
        data_vars={k: (["station", "depth_index"], v) for k, v in data_vars.items()},
        coords={
            "station": np.arange(num_stations),
            "depth_index": np.arange(max_depth_levels),
            "lat": ("station", coord_vars["lat"]),
            "lon": ("station", coord_vars["lon"]),
            "time": ("station", coord_vars["time"]),
        },
    )

    # Добавление атрибутов согласно CF Metadata Conventions
    for param in config["parameters"]:
        ds[param].attrs = {
            "long_name": config["parameters"][param]["long_name"],
            "units": config["parameters"][param]["units"],
            "standard_name": config["parameters"][param].get("standard_name", ""),
        }

    ds["depth"].attrs = {
        "long_name": "Depth below sea surface",
        "units": "meters",
        "positive": "down",
        "standard_name": "depth",
    }
    ds["lat"].attrs = {"long_name": "Latitude", "units": "degrees_north", "standard_name": "latitude"}
    ds["lon"].attrs = {"long_name": "Longitude", "units": "degrees_east", "standard_name": "longitude"}
    ds["time"].attrs = {"long_name": "Time of measurement", "standard_name": "time"}
    ds.attrs = {
        "title": f"CTD data for cruise {cruise}",
        "institution": "AB SIO RAS",
        "source": "CTD measurements",
        "history": f"Processed {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "Conventions": "CF-1.8",
    }

    # Сохранение в netCDF

    # Имя файла netCDF
    if nc_out.is_dir():
        # Если для сохранения передан путь к каталогу, то сохраняем в него файл
        # с именем "{дата начала рейса %y%m%d}_{название рейса}.proc.nc"
        stem = ymd_date(words_to_try=[meta["Cruise"], nc_out.name])
        nc_out = nc_out.with_name(f"{stem}.proc.nc")

    ds.to_netcdf(nc_out, format="netcdf4")

    lf.info(f"{nc_out.name} saved")


# For debug

def reload_library(module_name: str) -> None:
    """
    Reloads the specified Python module to apply recent changes.

    :param module_name: Name of the module to be reloaded.
    """
    try:
        # Import the module dynamically
        module = __import__(module_name)
        # Reload the module
        importlib.reload(module)
        lf.warning(f"Module '{module_name}' reloaded successfully.")
    except ModuleNotFoundError:
        lf.warning(f"Module '{module_name}' not found.")
    except Exception as e:
        lf.warning(f"Error while reloading module '{module_name}': {e}")


# to delete ##############################################################################################

# (
#     lambda x_not_srt, i_srt: (lambda x_last, y_last, dx: (
#     where(
#         (ediff1d(x_last, to_begin=0)**2 + ediff1d(y_last, to_begin=0)**2)  < dx**2,
#         x_last + dx,
#         x_last + 10*dx
#     )
# ))(
#     x_not_srt[i_srt],
#     array([DATA(f'bin2_v_cum_{i}')[-1] for i in DISPdevices_info]),
#     abs(diff(Progress_x_lims).item())*0.01/ SETTING('/_Vprogress/grid_diagram/map0/y_km/datascale')
# )
# [argsort(i_srt)])()





if False:

    def align_dataframes(
        df1: pd.DataFrame, df2: pd.DataFrame, merge_cols: list
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Align two DataFrames based on merge columns without actually merging them
        :param df1: _description_
        :param df2: _description_
        :param merge_cols: _description_
        :return: _description_
        """
        # Ensure merge columns have consistent dtypes
        for df in [df1, df2]:
            for col in merge_cols:
                df[col] = df[col].astype(df1[col].dtype)

        # Extract keys and create combined index
        keys_df1 = df1[merge_cols]
        keys_df2 = df2[merge_cols]
        combined_keys = (
            pd.concat([keys_df1, keys_df2]).drop_duplicates().sort_values(merge_cols).reset_index(drop=True)
        )
        combined_index = (
            pd.MultiIndex.from_frame(combined_keys) if len(merge_cols) > 1 else combined_keys[merge_cols[0]]
        )

        # Reindex both DataFrames in a loop
        aligned_dfs = []
        for df in [df1, df2]:
            aligned_df = df.set_index(merge_cols).reindex(combined_index).reset_index()
            aligned_dfs.append(aligned_df)

        return tuple(aligned_dfs)

    # Usage:
    files_meta_df, loaded_meta_df = align_dataframes(files_meta_df, loaded_meta_df, merge_cols)




    combined_keys_df = (
        pd.concat([df[merge_cols] for df in metas.values()])
        .drop_duplicates()
        .sort_values(merge_cols)
        .reset_index(drop=True)
    )
    combined_index = (
        pd.MultiIndex.from_frame(combined_keys_df) if len(merge_cols) > 1 else combined_keys_df[merge_cols[0]]
    )

    metas = {"files": files_meta_df, "loaded": loaded_meta_df}
    metas = files_meta_df.merge(loaded_meta_df, on=merge_cols, how="outer", suffixes=("", "loaded"))

    # Step 1: Align indexes
    combined_keys_df = (
        pd.concat([df[merge_cols] for df in metas.values()]).drop_duplicates().sort_values(merge_cols)
    )
    combined_index = pd.MultiIndex.from_frame(combined_keys_df)
    # Reindex both DataFrames
    metas = {k: df.set_index(merge_cols).reindex(combined_index).reset_index() for k, df in metas.items()}


    if True:
        metas = {"files": files_meta_df, "loaded": loaded_meta_df}

        # Step 1: Align indexes
        combined_keys_df = (
            pd.concat([df[merge_cols] for df in metas.values()]).drop_duplicates().sort_values(merge_cols)
        )
        # combined_keys_df.set_index(merge_cols).index
        combined_index = pd.MultiIndex.from_frame(combined_keys_df)
        # Reindex both DataFrames
        # from_frame again to align with the combined_index, even if there's only one merge column
        metas = {
            k: df.set_index(pd.MultiIndex.from_frame(df[merge_cols])).reindex(combined_index)
            # .reset_index(drop=False)
            for k, df in metas.items()
        }
    # df.set_index(merge_cols)
    # combined_keys_df.set_index(merge_cols).index

    display(combined_keys_df[merge_cols[0]])
    display(files_meta_df.merge(loaded_meta_df, on=merge_cols, how="outer", suffixes=("", "_loaded")))
    display(combined_index)
    # display(files_meta_df[merge_cols])


    combined_keys_df_index = combined_keys_df.set_index(merge_cols).index
    display(combined_keys_df_index)
    cur_comb_index = pd.MultiIndex.from_frame(files_meta_df[merge_cols].sort_values(merge_cols))
    display(cur_comb_index)
    display(files_meta_df.set_index(merge_cols).reindex(cur_comb_index))
    display(files_meta_df.set_index(merge_cols).reindex(combined_keys_df_index))
    display(pd.MultiIndex.from_frame(loaded_meta_df[merge_cols]))
    display(metas)
