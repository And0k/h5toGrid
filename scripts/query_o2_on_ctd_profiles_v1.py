# query_o2_on_ctd_profiles(time,depth,up_or_down).py
# %% imports
from contextlib import nullcontext

# import matplotlib.pyplot as plt
# from matplotlib import cm
from pathlib import Path

import gsw
import numpy as np
import pandas as pd
from veusz_helpers.common.vsz_load.ctd import veusz_load_hdf5_ctd_profile
from utils.logging_config import setup_logging

l = setup_logging(__name__, console_format_args={"name": False, "funcName": False, "datefmt": "%H:%M:%S"})

# %% Define constants for column names
col_O = "O2ppm"
col_T = "Temp"
col_P = "Pres"
col_S = "Sal"

col_show = {
    col_O: {
        "letter": "O",
        "units": "mg/l",
        "long name": "estimated mass concentration of oxygen in sea water",
    },
    col_T: {"letter": "t", "units": "°C", "long name": "sea water temperature"},
}

fmt_time_print = "%y-%m-%d %H:%M"
fmt_time_filename = "%y%m%d_%H%M"

# %% Paths
path_cruise = Path(
    r"B:\Cruises\BalticSea\261006_ANS62"
    # r"D:\Cruises\BalticSea\251201_ABP64"
)

# Path to device data DB and device table inside
path_db = (
    (path_cruise / path_cruise.name).with_suffix(".h5")
    # (path_cruise / path_cruise.name.split("@", 1)[0]).with_suffix(".not_cor_O2.h5")
)
device = "CTD_SST_48Mc#1253"

path_save = Path(r"D:\WorkData\experiment") / (
    r"O2\261006_ANS62@SST48Mc"
    # SST48Mc_calibr(O2)-in_ABP64"
)

def get_table(h, i_ranges, grp_d, time_range_raw):
    tbl_path = grp_d["table"]
    i_range = i_ranges["table"]
    data = h[tbl_path][:][slice(*i_range)]
    return pd.DataFrame.from_records(
        data, exclude=["index"], index=pd.DatetimeIndex(data["index"], dtype="M8[ns]")
    )


# %% Load query parameters (time and depth) from Excel xlsx file
dtype_out = {
    "Date_Time": str,
    # "Date": str,
    # "Time": str,
    "St": str,

    "Lat": float,
    "Lon": float,
    "Depth_ref": float,
    # only for validation:
    "T": float,
    "S": float,
    # Some O2 reference cells are stored by Excel as dates (e.g. 10.01 -> 10 Jan)
    # because of the decimal separator/locale, so they are normalized after read.
    f"{col_O}_ref": object,
}

path_ref = path_save / (
    "Гидрохимия 2026.xlsx"
    # "Кислород_АБП64_ЮВБ.xlsx"
)

def filter_rows(df):
    return df["St"].str.startswith("62")


with pd.ExcelFile(path_ref) as f_xls:
    xls = pd.read_excel(
        f_xls,
        sheet_name= 'Лист2',  # |'Лист1',
        usecols= "A,B, E, G,H,J, K,L, S",  # |"A,B, H,I, J,K,L",
        header=None,
        names=["Date", "Time"] + list(dtype_out.keys())[1:],
        skiprows=5, # | 3,
        parse_dates=[[0, 1]],  # only combines columns, not converts to dates!
        date_format="%Y-%m-%d %H:%M:%S",
        # index_col="Date_Time",  # forward filling not works!
        # Not works(!):
        # date_format={"Date": "%d/%m/%Y", "Time": "%H:%M:%S"},  # 02/12/2025	02:54:32
        dtype=dtype_out,
        na_values=[" ", "nan nan"],  # allows to load required types
    )

# Normalize reference O2 values: Excel may store decimal values typed with a dot
# (e.g. 10.01) as dates because of the Russian date format dd.mm.
def _o2_ref_to_float(value):
    if pd.isna(value):
        return np.nan
    if hasattr(value, "day") and hasattr(value, "month") and not isinstance(value, str):
        out = value.day + value.month / 100.0
        l.warning(f'Converted datetime "{value}" to float {out}!')
        return out

    if isinstance(value, str):
        value = value.strip().replace(",", ".")
        if value.lower() in {"", "nan", "nan nan"}:
            return np.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan

xls = xls[filter_rows(xls)].reset_index(drop=True)

xls[f"{col_O}_ref"] = xls[f"{col_O}_ref"].map(_o2_ref_to_float)
xls.loc[xls["Date_Time"].astype(str).str.startswith("nan").fillna(False), "Date_Time"] = np.nan
xls.dropna(how="all", inplace=True)

date_time = pd.Series(pd.NaT, index=xls.index, dtype="datetime64[ns]")
for date_fmt in ("%d/%m/%Y", "%Y-%m-%d"):
    date_re = date_fmt.replace("%d", r"\d{2}").replace("%m", r"\d{2}").replace("%Y", r"\d{4}")
    mask = xls["Date_Time"].astype(str).str.match(date_re).to_numpy(dtype=bool)
    converted = pd.to_datetime(
        xls.loc[mask, "Date_Time"].astype(str).str.replace("00:00:00 ", "", regex=False),
        format=f"{date_fmt} %H:%M:%S",
        errors="coerce",
    )
    date_time.loc[mask] = converted.to_numpy(dtype="datetime64[ns]")
xls["Date_Time"] = date_time.ffill()
# nav_df = xls['Lat/Lng'].str.extract(r'(?P<Lat>[^,]*), (?P<Lon>[^,]*)')
xls.dtypes
# %% Load CTD profiles
profiles_starts = xls.Date_Time[xls.Date_Time.diff() != pd.Timedelta(0, unit="s")]
l.info(
    f"Loading profiles for {profiles_starts.size} reference data dates"
)
data_prof_dict = {}
max_time_diff = pd.Timedelta(6000, unit="s")  # | 600
i_del = {}
for i, time_st in enumerate(profiles_starts.values):
    data_prof_dict[time_st] = veusz_load_hdf5_ctd_profile(
        path_db,
        [time_st, np.nan],
        device=device,
        fun_custom=get_table,
        time_shift_s=1800,  # shifts query time back because function searches profile after
    ).dropna(how="all")
    time_diff = time_st - data_prof_dict[time_st].index[0]
    l.info(f"{i}. {data_prof_dict[time_st].index[0]} for {time_st}: diff = {time_diff.total_seconds():.3f} s")

    if abs(time_diff) > max_time_diff:
        i_del[i] = f"{time_st.astype('M8[s]').item():{fmt_time_print}}"
# %%
if len(i_del):
    l.info(
        f"Deleting {len(i_del)} profiles and corresponding reference data where time diff to found data > {max_time_diff} ({i_del})"
    )
    for time_st in profiles_starts.iloc[list(i_del.keys())]:
        del data_prof_dict[time_st]
        xls = xls[xls.Date_Time != time_st].reset_index(drop=True)

# %% Select required data for each profile
dfs_up = []
dfs_down = []
for time_st, df_run in data_prof_dict.items():
    query = xls[xls.Date_Time == time_st]

    # Search in down and up profiles separately
    idx_P_max = df_run[col_P].argmax()
    l.info(f"Profile {time_st} depths")
    for b_up, sign, df in [(False, 1, df_run.iloc[:idx_P_max]), (True, -1, df_run.iloc[idx_P_max:])]:
        depth_q = query["Depth_ref"]

        # to find next value along movement (a little better accounts for probe delay)
        df = df.sort_values(by=col_P, ascending=not b_up)

        # xls.Depth has NaNs where it corresponds to the maximum depth. Find this Depth value
        b_depth_q = depth_q.notna().values
        idx = -np.ones(b_depth_q.size, dtype=int)
        idx[b_depth_q] = (sign * df[col_P]).searchsorted(sign * depth_q[b_depth_q])
        if any(~b_depth_q):
            assert sum(~b_depth_q) == 1, "Several NaN Depth values - strange data"
            idx[~b_depth_q] = df[col_P].argmax()

            # Update ref data with found Depth value
            p_max = df.iat[idx[~b_depth_q].item(), df.columns.get_indexer([col_P]).item()]
            xls.loc[depth_q.index[~b_depth_q], "Depth_ref"] = p_max
            l.info(f"NaN depth value updated with found maximum: {p_max}")

        df_sel = df.iloc[np.clip(idx, 0, df.shape[0]-1), :]
        l.info(
            f"{df_sel[col_P].tolist()} for {query['Depth_ref'].tolist()} depths on run {'up' if b_up else 'down'}"
        )
        (dfs_up if b_up else dfs_down).append(df_sel)

df_up = pd.concat(dfs_up)
df_down = pd.concat(dfs_down)

# %%  Save combined CTD and reference data (if no output DB file exist)
db_path = path_save / f"{device}_o2_data_found.h5"
b_save = not db_path.is_file()
with pd.HDFStore(db_path) if b_save else nullcontext() as db:
    for sfx, df in [("up", df_up), ("down", df_down)]:
        df = pd.concat(
            (
                df[[col_P, col_O, col_S, col_T]].reset_index().rename(columns={"index": "Time"}),
                xls[["Date_Time", "Depth_ref", f"{col_O}_ref", "St"]],
            ),
            axis=1,
        )  # not works without rename()!
        tbl = f"runs_{sfx}"
        if b_save:
            l.info(f"writing to {db_path}/{tbl}")
            df.to_hdf(
                db,
                key=f"runs_{sfx}",
                append=True,
                data_columns=True,
                min_itemsize=32,  # for text St column
                format="table",
                index=False,
                # dropna=True,
            )
        else:
            l.info("Skipping saving: output DB exist")

# %% Optional/incomplete post-processing (not executed by the script)
raise SystemExit(0)

# %% Not tested (instead data was fitted in Veisz)
profiles_starts = xls.Date_Time[xls.Date_Time.diff() != pd.Timedelta(0, unit="s")]
l.info(f"processing {profiles_starts.size} profiles")
for i, time_st in enumerate(profiles_starts):
    coef_order = [1, 2]

coefs = {i: [] for i in coef_order}
fits = {i: [] for i in coef_order}
for i, param in enumerate(params):
    u = data[:, i_col_params_st + i]  # probe data
    ref = p if i == 0 else t
    for order in coef_order:  # each order fit
        coef = np.polyfit(u, ref, order)
        coefs[order].append(coef)
        fits[order].append(np.polyval(coef, u))
        resid = ref - fits[order][i]
        print(f"{i}.order={order}. {param}:", resid, f"={ref}-{fits[order][i]}")

# %% Calc Saturation
# from seawater import satO2
# Solubility = satO2(df.S.values, df["T"].values)  # salinity [psu (PSS-78)], temperature [℃ (ITS-68)],

def mmol2mg(x):
    """
    'mmol m-3' to 'mg l-1'
    """
    return x*0.0319988

def DO(O2ppm, Sal, Temp, Pres, Lat=55.3, Lon=19.7):
    # default coords Lat=55.3, Lon=19.7 are mean for calibration data
    SA = gsw.SA_from_SP(Sal, Pres, lat=Lat, lon=Lon)  # Absolute Salinity  [g/kg]
    conservative_temperature = gsw.conversions.CT_from_t(SA, Temp, Pres)
    pt = gsw.pt_from_CT(SA, conservative_temperature)
    Solubility = mmol2mg(gsw.O2sol_SP_pt(Sal, pt))
    DO = O2ppm * 100 / Solubility
    return DO


col_S = "Sal"
col_DO = "O2"  # raw
col_DO_cor = "O2%"  # from raw O2ppm (should be same)
for sfx, df in [("up", df_up), ("down", df_down)]:
    df = pd.concat(
        (
            df[[col_O, col_P, col_T, col_S, col_DO]].reset_index().rename(columns={"index": "Time"}),
            xls,
        ),
        axis=1,
    )  # not works without rename()!
    # df[col_DO_cor] = DO(*(df[[col_O, col_S, col_T, col_P, "Lat", "Lon"]].values.T))


    SA = gsw.SA_from_SP(df[col_S], df[col_P], lat=df["Lat"], lon=df["Lon"])  # Absolute Salinity  [g/kg]
    conservative_temperature = gsw.conversions.CT_from_t(SA, df[col_T], df[col_P])
    df["pt"] = gsw.pt_from_CT(SA, conservative_temperature)
    Solubility = mmol2mg(gsw.O2sol_SP_pt(df[col_S], df["pt"]))

    # bad:
    # Solubility2 = mmol2mg(1e-3*vf.oxygen_solubility_scor(df[col_T], df[col_S], df[col_P]))
    # Solubility3 = vf.oxygen_solubility(df[col_T], df[col_S])

    df[col_DO_cor] = df["O2ppm"] * 100 / Solubility
    df["dDO"] = df[col_DO_cor] - df[col_DO]
# %%
