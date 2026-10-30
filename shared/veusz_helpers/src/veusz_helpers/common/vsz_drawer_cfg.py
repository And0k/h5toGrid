# Veusz document (version 3.4+)
import builtins
from dataclasses import dataclass
from enum import IntEnum
from itertools import compress, takewhile

import metadata
import numpy as np
import vsz_ctx as ctx
import vsz_func as vf
from vsz_draw_init_tcm import pick_vector_bins

globals().update(getattr(ctx, "VEUSZ_ENV", {}))
try:
    from vsz_ctx import cfg, cus, device_wind, ids, probes, stats, time_range
except Exception:  # attributes are injected by vsz_loader before import
    cfg = ids = cus = stats = device_wind = probes = time_range = None

# Common functions
# ################
AddCustom("definition", "f", "lambda fun, *args, **kwargs: fun(*args, **kwargs)")
AddCustom("definition", "sl_(x)", "slice(*([None] if isnan(x).all() else int32(ravel(x))))")
AddCustom(
    "definition",
    "argv1",
    "argv[1] if argv[1]!='--embed-remote' else ENVIRON.get('VSZ_PATH', FILENAME())",
)
AddCustom(
    "definition",
    "fDisp_date_u(ax, t_span_var, **kwargs)",
    "vf.str_date_unit_with_suffix([f(lambda l: l if l!='Auto' else t, SETTING(f'{ax}/{lim:s}')) for lim, t in zip(('min', 'max'), DATA(t_span_var))] if ax else DATA(t_span_var), str_zone=DISPdevice_info['zone'], lang=LANG({'default': 'en', 'ru': 'ru'}), next_fmt=kwargs.pop('next_fmt', 0), **kwargs)",
)

# Custom Definitions
# ##################

# Display time range and data range intervals

# Graph auto range (should be commented to use dir vsz(range=x) or all data settings):
if False:
    max_time_span_s_strings = ["2024-06-27T00:00", "2024-08-18T23:02:28"]
    print(f"Manual range set: [{max_time_span_s_strings}]")


# Old used ranges (insert [] expression in double quotes):
# ['2023-04-23T08:00', '2023-05-25T14:00']

AddCustom(
    "definition",
    "DISPtime",
    f"[{np.datetime_as_string(cfg.disp_time_range).tolist()}]  # graph auto range",
)
for t, ids_t, t_ranges in zip(
    "iw",
    (ids.i, ids.w),
    (
        {  # inclinometers
            # '14': ['2021-07-26T10:00:00', '2021-08-27T19:00:00'],
        },
        {  # wave gauges
            # '02': ['2021-09-22T13:00:00', '2021-09-28T18:00:00'],
        },
    ),
):
    for number, t_range in {**{pid[2:]: [] for pid in ids_t}, **t_ranges}.items():
        AddCustom(
            "definition",
            f"USEtime_{t}{number}",
            f"[{t_range}]"  # "['{}']".format("', '".join(t_range))
            if t_range
            else "DISPtime",
        )

disp_dtime_range_s = np.ediff1d(cfg.disp_time_range).astype(int)
disp_dtime_range_s = nan if not disp_dtime_range_s.size else disp_dtime_range_s.item()
print("Graph time interval, s:", disp_dtime_range_s)

imax_time_unit_char = len(
    list(
        takewhile(
            lambda x: x <= 0,
            [b - a for a, b in zip(*[t.timetuple() for t in cfg.disp_time_range.tolist()])],
        )
    )
)  # (0: y, 1: m, 2: d, 3: H, 4: M, 5: S)

# Widgets parts sizes [cm]


@dataclass
class CfgPlot:
    grid_horMargins_sum: float = 2.4  # cm |3, sum of horizontal margins
    grid_bottomMargin: float = 1.7  # cm, bottom margin
    graph_width_standard: float = 0.0  # computed in __post_init__
    graph_width_scale: float = 1  # Width of each graph: constant or ``max_time_span_s_strings`` proportional
    graph_width: float = 0.0  # computed in __post_init__

    def __post_init__(self):
        # Graph width: constant or proportional to ``max_time_span_s_strings``
        self.graph_width_standard = 28 - self.grid_horMargins_sum  # 25.6 cm
        self.graph_width = np.fmin(
            self.graph_width_standard, self.graph_width_scale * 4e-06 * disp_dtime_range_s
        ).item()  # | self.graph_width = self.graph_width_standard
        self.graph_width_scale = self.graph_width / disp_dtime_range_s
        if self.graph_width == self.graph_width_standard:
            print(f"Graph width set to: {self.graph_width}, scale = {self.graph_width_scale} cm/s")


cfg_plot = CfgPlot()
if cfg_plot.graph_width != cfg_plot.graph_width_standard:
    print(f"Graph width = {cfg_plot.graph_width}, scale = {cfg_plot.graph_width_scale} cm/s")


class WidthGrades(IntEnum):  # , boundary=CONFORM - handled by _missing_()
    # Upper bounds, cm
    VeryNarrow = 10
    Narrow = 23
    Wide = 40
    VeryWide = 100  # any value > Wide will have this value

    @classmethod
    def _missing_(cls, value):
        for member in cls:
            if member.value > value:
                return member
        return cls.Wide

    def eq(self, val):
        return self.__class__[val] == self.value


WidthGrade = WidthGrades(cfg_plot.graph_width)
if WidthGrade == WidthGrades["VeryNarrow"]:
    print(f"Too narrow for full titles (< {WidthGrade.value}cm)")
elif WidthGrade == WidthGrades["Narrow"]:
    print(f"Slightly narrow for full titles (< {WidthGrade.value}cm)")

# disp_dtime_range_s < np.int32(np.timedelta64(int(cfg_plot.graph_width_scale*24), 'D').astype('m8[s]'))
# disp_dtime_range_s < np.int32(np.timedelta64(60, 'D').astype('m8[s]'))

# Scaling graphs height / vector size parameters
################################################

# Velocity magnitude scaling `v_to_graph_h` m/s / {inch}. Default: 0.5

# To set axis limits use axis_max["Vabs"] instead: all vsz velocity graphs still will be in same scale. I.e.
# keep parameter the same for that vsz which velocity graphs are needed to compare.
v_to_graph_h = 0.5  # bigger value corresponds to smaller heights for same Vmax. | 0.5 0.2
# - Scale_height others relative to Velocity (0.5 to make wind graph = max height / 2)
graph_h_default = 5 * v_to_graph_h
# - will be multiplied by f(graphs_scale_height[graph_name]) / v_to_graph_h

# Graphs |V|-limits for specified `ids.i`&`ids.w` (only inclinometers will be used, relative to `axis_max[Vabs]`)
graphs_scale_height = {
    k: v  # / v_to_graph_h
    for k, v in {
        # "_i75": 0.156185118,
        # "_i72": 0.198510271,
    }.items()
}

#! Y limits (todo: get good limits from loader)  (set according to the max measurement signal)

axis_min = {"t": 5}  # |"t": -1.7, 'u': -0.15, 'v': -0.15,
# Do not set axis_min["dP"] as it drawn relative to the mean so antisymmetric: it will be negative of axis_max["dP"]

# Here prefer values which'll not be on major tick to have space for blank between it and next graph / to edge
axis_max = {  # from nice scale or | 15 20
    "VabsWind": vf.ceil_log(v).item() if (v := (v := stats.get("wind")) and (v := v.get("max_abs"))) else 20,
    "t": 7,  # |11 18
    "dP": 1.5,
    # "Vabs": round(max(graphs_scale_height.values())*1.02, 2)  # |0.2, 0.25, 0.35, 0.42
    # max(abs(min(Vproj)), abs(max(Vproj)) can be between in range [sqrt(Vabs), Vabs]
}  # |Vabs': 0.25, 'u': 0.25, 'v': 0.25, 'VabsWind': 15 # |25
# Do not set axis_min/max["Vdir"] as for better ticks axis it is scaled on 40/360 (axis_max["Vdir"] = 40)
# If "Vabs" here not set, then `"Vabs"=v_to_graph_h` is used:
axis_max.setdefault("Vabs", v_to_graph_h)

AddCustom("definition", "Dir0proj", "0  # degrees, axes rotation")

# Main-vector readability targets for pg_vectors bin choice (tune to taste)
VECTOR_COUNT_MIN = 24  # want at least this many main vectors on the page
VECTOR_DENSITY_MAX = 4  # ... but no more than this many main vectors per cm of graph width

# Main/background averaged bins for pg_vectors, following cfg_plot.graph_width_scale
bin_main_vec, bin_lite = pick_vector_bins(
    cfg.bins, cfg_plot.graph_width_scale, disp_dtime_range_s, VECTOR_COUNT_MIN, VECTOR_DENSITY_MAX
)

# not translate device to can put words in needed case later
AddCustom(
    "definition",
    "info_incl",
    "{'id': 'i', 'device': 'tilt current meter', 'dev': I['TCM'], 'measure': I['velocity'], "
    "'units': '{m}/{s}'.format_map(I), 'nature': 'current', 'letter': 'V', 'sampling': I['averaging bin']}",
)
AddCustom(
    "definition",
    "info_pres",
    "{'id': 'w', 'device': 'wave gauge', 'measure': I['pressure'], "
    "'units': I['dBar'], 'nature': I['pressure'], 'letter': 'P', 'sampling': I['averaging bin']}",
)
try:
    if (wind_stat_mean_uv := stats["wind"]["mean_uv"]) and np.isfinite(wind_stat_mean_uv):
        device_wind_mean_abs = np.absolute(wind_stat_mean_uv)
        device_wind_mean_dir = np.angle(wind_stat_mean_uv, deg=True)
        may_mean = (lambda s: f"❬{s}❭") if device_wind_mean_abs < stats["wind"]["max_abs"] else identity
        info_wind_show = r"'|{}| = {:1.1f}{{m}}/{{s}},\\\\{} = {:1.1f}°'.format_map(I)".format(
            may_mean("W"), device_wind_mean_abs, may_mean("Wdir"), (180 - device_wind_mean_dir) % 360
        )
    else:
        info_wind_show = "''"
except (KeyError, TypeError):
    info_wind_show = "''"


AddCustom(
    "definition",
    "info_wind",
    f"{{'id': 'wind', 'device': {device_wind}, 'measure': I['velocity'], "
    "'units': '{m}/{s}'.format_map(I), 'nature': 'wind', 'letter': 'W', 'sampling': I['Sampling interval'], "
    f"'at': 'at 10m', 'show': {info_wind_show}}}",
)
if device_wind and disp_dtime_range_s <= 7200:
    device_wind = None

# Title for each device (DISPdevice)

# Determine similarities to not repeat in labels
zip_k_p_b_bd_s = list(
    zip(
        *[
            (
                k,
                v["p"],
                *[np.nan if x is None else x for x in (v["b"], metadata.device_height_above_bottom(v))],
                v["s"],
            )
            for k, v in cus.DISPdevices_info.items()
            if f"_{k}" in ids.i + ids.w
        ]
    )
)
depth_decimals = 0  # show digits after dot
b_one_depth_dev = not (
    zip_k_p_b_bd_s and np.ediff1d(np.around(np.subtract(*zip_k_p_b_bd_s[2:4]), depth_decimals)).any()
)
# b_one_depth_sea = (not zip_k_p_b_bd_s) or zip_k_p_b_bd_s[2][1:] == zip_k_p_b_bd_s[2][:-1]
b_one_point = (not zip_k_p_b_bd_s) or zip_k_p_b_bd_s[1][1:] == zip_k_p_b_bd_s[1][:-1]
# see also common_point_for_all()
str_pids = (  # """f'{si}{ki[int(ki.startswith("i")):]}'""" if b_one_point else (
    "[fr'{}' for ki, si in zip(k.replace('i_p', 'p').split('_'), ([''] if k.startswith('p') else s.split(',')))]".format(
        r'{ki[int(ki.startswith("i")):]}^{{\color{{blue}}{{{si}}}}}'
        if b_one_point and b_one_depth_dev
        else '{si}{ki[int(ki.startswith("i")):]}'  # numbers are not important, so we format they smaller with sign below
    )
)  # .replace('i_p', 'ip')
# nl = chr(92)

st = (
    ""
    if b_one_point
    else "vf.c1((f'{{st}}.{p}' if len(p) < 10 else f'{{{p}}}').format_map(I)).replace(' ', r'\\\\'), "
)
_ = "".join(
    [
        "{**{f'_{k}': ''.join([",
        f"{st}: " if st else "",
        # # show depth for all devices if any is not on bottom else show depth only for wave gauges:
        # ", f':\u2009{d:.0f}m'" if any(cus.DISPdevices_info[i[1:]]['d'] for i in (ids.i + ids.w) if i[1]
        # =='i') else
        "" if b_one_depth_dev else (
            f"""f"{{d:.{depth_decimals}f}}{{I['m']}}" if (d is not None and b and isfinite(d)) else '', """
        ),
        "" if b_one_point and b_one_depth_dev else r"'^{\color{blue}{' + ",
        "','.join(",
        str_pids,
        ")" if b_one_point and b_one_depth_dev else ") + '}}'",  # if bd else ''
        "]) for k_, v in DISPdevices_info.items() for p, b, d, s in [(v['p'], v['b'], v['d'], v['s'])] ",
        " for k in ([k_, k_.replace('i_p', 'p')] if k_.startswith('i_p') else [k_])}, ",  # need?
        "'_Wind': vf.c1(I['wind'])}",  # adds same params for pressure data of ``ip``-probes
    ]
)
if WidthGrade == WidthGrades["VeryNarrow"]:  # replace ":{small whitespace}" with ",newline"
    _ = _.replace(":\u2009", ",{chr(92)}{chr(92)}")
AddCustom("definition", "DISPdevice", _)

colors = (
    vf.colors_of_hue_range(len(ids.order), exclude_range=[210, 270], darken=1)
    if len(ids.order) > 1
    else ["black"]
)
clr_wind = "#00aaff"  # #5000df


def disp_devices_info_key(k, info):
    """
    Device names to save `DataText` evaluated here
    because text expressions for multiple coordinates are not supported
    :param k: pid
    :param info: extracted device-info dict (``p`` station, ``b`` bottom, ``d`` device
    depth, ``s`` device sign)
    :return: string for display graph
    """
    p, s, d = info["p"], info["s"], info.get("d")
    p_out = (
        ""
        if b_one_point
        else vf.c1((rf"{{st}}.\bold{{{{{p}}}}}" if len(p) < 10 else f"{{{p}}}").format_map(vf.I))
    )
    # .removeprefix("{st}.".format_map(vf.I))
    d_out = "" if d is None or b_one_depth_dev else rf"\\^{d:.0f}{vf.I['m']}"

    if p_out or d_out:  # not use pid
        str_pid = ""
    else:  # use pid
        #  # join signs with corresponding pids, removing "i"/"p" prefix from pids (even if they are grouped)
        #  str_pid = [
        #      rf'{si}{ki[int(ki.startswith("i")):]}'
        #      for ki, si in zip(
        #          k.split("_"), ([""] if k.startswith("p") else s.split(","))
        #      )
        #  ]
        # str_pid = "^{{\color{{blue}}{{{}}}}}".format(",".join(str_pid))

        # pids, removing "i"/"p" prefix (even if they are grouped)
        str_pid = ",".join([ki.removeprefix("i") for ki in k.split("_")])

    return "".join(
        (
            p_out,
            d_out,
            # ('' if b is None or b_one_depth_sea else f"{b:.0f}{vf.I['m']}"),
            str_pid,
        )
    )


# \color{#0087cc}{\bold{st.34}}
str_pids = [
    rf"\color{{{clr}}}{{{disp_devices_info_key(k, v)}}}"
    for (k, v), clr in zip(cus.DISPdevices_info.items(), colors)
]  # or use DISPdevice.values()
SetDataText("disp_devices_info_keys", str_pids)


# todo: calc default value based on axis_max["Vabs"]
cus.DISP_vecY0_distribute = 0.47  # |0.5 0.2  1  # k_height_vectors below also affects distance between graphs

# pg_vectors plot height coefficient: to set scale_i_graphs=k_height_vectors * axis_max["Vabs"] / v_to_graph_h
k_height_vectors = 0.63  # | 0.3 0.5 0.63 1

# graphs shifts from bot relative to normed axis of one graph (y[0,1])",
cus.DISP_vecY0 = -1  # | 0.6
cus.add(DISP_legY0dev=cus.DISP_vecY0 + 1.14, comments="device legends Y")  #| + 0.35
# vector legend  | 0.75 0.82
cus.add(DISP_legY=0.5, comments="legends shifts from bot relative to normed axis of one graph (y[0,1])")

AddCustom("definition", "Disp_leg_v", "0.2")
AddCustom(
    "definition",
    "DISP_LegVorig_mul",
    "2.5  # decrease size and increase legend value multiplier for original sampled vectors",
)
# prepare page "_vectors" scaling
# Vectors scale (should depend on max measurement signal and min displayed vector averaging)
DISPscale_vec_val = round(5 * (axis_max["Vabs"] + 4.2) / max(np.log(cfg.bins.get(bin_lite, 2)), 1), 1)
print("suggesting DISPscale_vec value:", DISPscale_vec_val)
cus.DISPscale_vec = 4  # | DISPscale_vec_val 8

AddCustom(
    "definition",
    "DISPscale_page_vectors",
    f"DISPscale_vec/{cfg_plot.graph_width:g}  # can not calculate by Veusz gui this: float(SETTING('/_vectors/width')[:-2]) - float(SETTING('/_vectors/grid1/leftMargin')[:-2]) - Veusz not updates this value on loading",
)
AddCustom("definition", "WINDscale_page_vectors", "DISPscale_page_vectors * 0.1/DISPscale_vec")

wind_bin_average_s = 3600
AddCustom("definition", "WIND_bin_average_s", str(wind_bin_average_s))
AddCustom(
    "definition",
    "Wind_timeShift_s",
    "0 if DISPdevice_info['zone']=='UTC' else 7200  # [s] add to source (UTC) time",
)  # addition to draw in our time zone
AddCustom("definition", "Wind_leg_v", "10")
AddCustom("definition", "WIND_legY", "0.1")
AddCustom("definition", "USEtime_Wind", "DISPtime  # data range")

# todo: use AddCustom('definition', 'DISP_max_u', '10')

# by default do not draw when minimum bin excluded (i.e. when no averaging that is typically when timerange too small?)
b_draw_progressive_vector = cfg.bins[cfg.bin0name]

b_draw_progressive_zabor = False  # True

cus.Wind_to_current_coef = 0.01  # Wind scaler for progressive vector and for default axis_max["VabsWind"]
if b_draw_progressive_vector:
    progress_aspect = 2  # len(x) / len(y)  | 1
    cus.Progress_x_lims = [-100, 600] if ids.order != [] else [-1290, 1290]  # | [-43, 43]
    cus.Progress_y_min = -120 if ids.order != [] else -300  # | -10
    cus.Progress_scale = "DISPscale_vec * 1  # used to `scalePoints`"
    cus.Progress_scale0 = 0.01
    cus.Progress_lbl_dt = (
        "'{}'  # Y,M,D,h,m,s for year, month, day... if str else divider of used data time range"
    ).format(
        "5D"
        if disp_dtime_range_s > np.int32(np.timedelta64(10, "D").astype("m8[s]"))
        else f"{(lambda x: x if x > 0 else 1)(4 * (disp_dtime_range_s // (4 * 36000)))}h"
    )  # excludes 0 because else Veusz will crash when calc "disp_{bin}i{pid}"
    # Display labels as dates/day times if dt is big else as a number of time units from beginning:
    b_dt_big = disp_dtime_range_s > np.int32(np.timedelta64(5, "D").astype("m8[s]"))  # |False

    b_draw_progressive_vector_3d = False
    if b_draw_progressive_vector_3d:
        cus.Disp_pgs3d_lines_vert_dt_str = "'60s'"

    if b_draw_progressive_zabor:
        cus.Zabor_st_dt = "'6h'"
        cus.Zabor_range_dt = "'10s'"
        cus.Zabor_label_dt = "'2s'"
        cus.Zabor_shift = 2
        # To form surface we need connect progress lines in layers by many lines, so increase its frequency:
        cus.Zabor_vert_lines_freq = 5 * (
            np.timedelta64(1, cus.Zabor_range_dt.strip("'"))
            * (np.timedelta64(disp_dtime_range_s, "s") / np.timedelta64(1, cus.Zabor_st_dt.strip("'")))
        ).astype("m8[s]").astype(int)
        # 100 if disp_dtime_range_s < np.int32(np.timedelta64(10, 'D').astype('m8[s]')) else 20


AddCustom(
    "colormap",
    "colormapAbs",
    (
        (255, 196, 255),
        (0, 0, 255),
        (0, 255, 255),
        (0, 255, 0),
        (255, 255, 0),
        (255, 0, 0),
        (64, 0, 0),
    ),
)
AddCustom(
    "colormap",
    "colormapDir",
    (
        (255, 0, 255),
        (0, 0, 255),
        (0, 255, 255),
        (0, 255, 0),
        (255, 255, 0),
        (255, 0, 0),
        (255, 0, 255),
    ),
)


if ids.i or ids.w:
    ## Depths for each device (negative), extent of 2D data, 2D data

    num_names_prev = 0  # starting index of device:
    # in groups of same type
    for t in compress(("i", "w"), [builtins.any(ids.i), builtins.any(ids.w) and ids.w != ids.p]):
        # Vertical dimension of 2d images
        names = [pid[1:] for pid in (ids.i + ids.w) if pid[1:].startswith(t)]
        SetDataExpression(
            f"grD_ext_{t}",
            f'[(0 if (v_temporary:=DISPdevices_info[k]["d"]) is None else -v_temporary) for k in {names}]',
            linked=True,
        )  # [::-1]
        SetData2DExpressionXYZ(
            f"Dim_DataP_{t}",
            f"vf.dim_bug_cor(time_span_{t})",
            f"vf.dim_bug_cor(-grD_ext_{t} if all(diff(grD_ext_{t})) else int32([{num_names_prev}, "
            f"len(grD_ext_{t}) + {num_names_prev}]))  # if can not use depth then use devices list index",
            "0",
            linked=True,
        )
        num_names_prev = len(names)

    ## 2d data

    # 'bin_' or max_bin
    if (bin_use_2d := "bin_" if "bin_" in cfg.bins else list(cfg.bins)[-1]) == "":
        # need 2d with max freq (from noAvg DB where data is not combined to one table)
        SetData2DExpression(
            "iu_i_min",
            "vf.min_range_2d(array([DATA(f'iu_{i}')[0, :] for i in DISPdevices_info]))",
            linked=True,
        )
    # needed to draw 2d and progressive vector zabor. Todo: create only if needed
    if cfg.fpix_is_identity:  # `{bin_use_2d}{u}` already 2D
        for u in "uv":
            SetData2DExpression(
                f"{bin_use_2d}{u}{'_2d' if cfg.fpix_is_identity else ''}",
                f"zeros_like(Dim_DataP_i[0,0]) + array([DATA(f'{bin_use_2d}{u}_{{i}}')"
                f"{'[sl_(iu_i_min)]' if bin_use_2d == '' else ''} for i in DISPdevices_info])",
                linked=True,
            )


## Prepare progressive diagrams

# SetDataExpression('disp_scale_page_vectors', "DISPscale_vec/(float(SETTING('/vectors/width')[:-2]) - float(SETTING('/vectors/grid/leftMargin')[:-2]))", linked=True)

lim_str = None

if b_draw_progressive_vector:
    # AddCustom('definition', 'shift_or_extend_lims',
    #     'lambda lim, x, e=append(-5, 5), scale=1: f((lambda dl: vf.max_range(lim + dl[0], x*scale) if dl[0]
    # else vf.max_range(lim + dl[1], x*scale) if dl[1] else lim), vf.max_range(lim, (x + e)*scale) - lim)'
    # )

    SetDataExpression(
        "disp_months",
        "vf.dt64s2vsz(array(arange(*array(DISPtime[0], 'M8[M]') + [0, 1], timedelta64(1, 'M'), dtype='M8[M]'), 'M8[s]'))",
        linked=True,
    )
    DatasetPlugin(
        "NumbersToText",
        {"ds_in": "disp_months", "ds_out": "disp_months_txt", "format": "%VDb "},
    )
    SetDataExpression(
        "leg_v_progress",
        "around(Disp_leg_v*float64([0, 0.5, 1, 1.5, 2]), 2)",
        linked=True,
    )
    if device_wind:
        SetDataExpression(
            "leg_v_progress_Wind",
            "around(Wind_leg_v*float64([0, 0.5, 1, 1.5, 2]), 2)",
            linked=True,
        )

    have_data_for_pg_progress = (
        set()
    )  # individual probes data/settings that will be set in pg_progress(graphs, ...)

    # Progressive vector in 3d variables

    # depths for each device (positive)
    SetDataExpression(
        "z_i",
        '[nan if (v_temporary := k["d"]) is None else v_temporary for k in DISPdevices_info.values()]',
        linked=True,
    )

    bin_use_2d = "bin_" if "bin_" in cfg.bins else list(cfg.bins)[-1]
    # 'bin_' or max_bin. 'bin2_' if pid == '_Wind'

    pid0 = (ids.w + ids.i)[0]
    if cfg.b_one_table:
        for pid in ids.i:
            SetDataExpression(
                f"bin_t0i{pid}",
                f"hstack([0, searchsorted(t_s[sl_(iu{pid})], bin_t_s[sl_(bin_iu{pid})])])",
                linked=True,
            )
        for u in "uv":
            for op_name, op in [("max", "maximum"), ("min", "minimum")]:
                for pid in ids.i:
                    SetDataExpression(
                        f"bin_{u}_{op_name}{pid}",
                        f"{op}.reduceat({u}[iprobe.{pid}, sl_(iu{pid})], int32(bin_t0i{pid})[:-1])",
                        linked=True,
                    )

            SetData2DExpression(
                f"{bin_use_2d}{u}_cum2d",
                f"column_stack((zeros(len(DISPdevices_info)), cumsum("
                f"{bin_use_2d}{u}{'_2d' if cfg.fpix_is_identity else ''}, axis=1)*{bin_use_2d[:-1]}))",
                linked=True,
            )

        SetDataExpression(
            "bin_t0st_i",
            f"vf.dt64s2vsz(bin_{cfg.t_name}[sl_({bin_use_2d}iu_cmn{pid0})]{cfg.t_mul}) + "
            "USE_timeShift_s  # Veusz 3.6.2 bug: can not use lambda as it blind to arguments",  # lambda:
            # ("(lambda d: array([min(d), max(d)]))(hstack("
            # "[DATA(f'bin_t_ns_{i}')[DATA(f'bin_iu_{i}')[[0, -1]]] for i in DISPdevices_info]))")
            linked=True,
        )

        for key, op in [("", ""), ("_nx", "/2")]:
            unit = (
                f"str(max(1, int(float(Progress_lbl_dt[:-1]){op}))) + Progress_lbl_dt[-1]"
                if op
                else "Progress_lbl_dt"
            )
            SetDataExpression(
                f"disp_bin_i{key}",
                f"vf.i_whole_time_intervals(bin_t0st_i, ediff1d(bin_t0st_i[[0,-1]]).item()/"
                f"Progress_lbl_dt{op})[1:-1] if isinstance(Progress_lbl_dt, (int, float)) else "
                f"flatnonzero(ediff1d(int8(array(vf.vsz2dt64s(bin_t0st_i[:-1]), f'M8[{{{unit}}}]'))))+1",
                linked=True,
            )
            # i_whole_time(time, dt, dt_shift: int = 0)
            # array(int64(time + dt_shift), "M8[s]").astype(f"M8[{dt}]")
    else:
        pass  # todo for each pid

    t0sfx = "" if cfg.bins[cfg.bin0name] else (ids.w + ids.i)[0]
    if b_draw_progressive_vector_3d:  # todo support when cfg.b_one_table=False
        SetDataExpression(
            "disp_pgs3d_lines_i",
            (
                "vf.i_whole_time_intervals("
                f"1E-9*t_ns + USE_timeShift_s, 1E-9*asscalar(diff(t_ns{t0sfx}[[0,-1]])/Progress_lbl_dt))"
                "[1:-1] if isinstance(Progress_lbl_dt, (int, float)) else flatnonzero(diff( "
                f"int8(array(1E-9*t_ns{t0sfx}[:-1] + USE_timeShift_s, 'M8[s]').astype("
                f"f'M8[{{Disp_pgs3d_lines_vert_dt_str}}]')) )) + 1"
            ),
            linked=True,
        )

    if b_draw_progressive_zabor:
        for u in "uv":
            if cfg.fpix_is_identity and bin_use_2d:  # else already created
                SetData2DExpression(
                    f"{u}_2d",
                    f"zeros_like(Dim_DataP_i[0,0]) + array([DATA(f'{u}_{{i}}')["
                    "sl_({bin_use_2d}iu_cmn{pid0})] for i in DISPdevices_info])",
                    linked=True,
                )
            SetData2DExpression(
                f"{u}_cum2d",
                (
                    "column_stack((zeros(len(DISPdevices_info)), cumsum(apply_along_axis(lambda x: "
                    f"vf.rep2mean(x, isfinite(x)), 1, {u}{'_2d' if cfg.fpix_is_identity else ''}), axis=1)*dt))"
                ),
                linked=True,
            )

        SetDataExpression(
            "zb_i_en",
            f"searchsorted({cfg.t_name}{t0sfx}[int(zb_i_st[0]):], (float64(timedelta64(timedelta64(1, "
            f"Zabor_range_dt), 's')) - USE_timeShift_s){f'/(1{cfg.t_mul})' if cfg.t_mul else ''})",
            linked=True,
        )
        SetDataExpression(
            "zb_i_st",
            f"flatnonzero(diff(int8(array(append(1E-9*t_ns{t0sfx}[0] - dt, 1E-9*t_ns{t0sfx}) + "
            "USE_timeShift_s, 'M8[s]').astype(f'M8[{Zabor_st_dt}]'))))",
            linked=True,
        )
        SetData2DExpression(
            "zb_shift_2d",
            f"column_stack([i+zeros((u{'_2d' if cfg.fpix_is_identity else ''}.shape[0], r+2)) for i, r in "
            "enumerate(int32(zb_i_en - zb_i_st).T)])*Zabor_shift",
            linked=True,
        )
        for u in "uv":
            SetData2DExpression(
                f"zb2d_{u}_cum",
                (
                    f"hstack([column_stack([zeros({u}{'_2d' if cfg.fpix_is_identity else ''}.shape[0]), cumsum("
                    f"{u}_2d[:, slice(*se)], axis=1), nan+z_i])*dt for se in int32([zb_i_st, zb_i_en]).T])"
                ),
                linked=True,
            )
        SetData2DExpression(
            "zb_label_i",
            (
                f"column_stack([flatnonzero(diff(int8(array(1E-9*t_ns{t0sfx}[slice(*se)] + "
                "USE_timeShift_s, 'M8[s]').astype("
                "f'M8[{Zabor_label_dt}]')))) for se in int32([zb_i_st, zb_i_en]).T])"
            ),
            linked=True,
        )
        if device_wind:
            SetDataExpression(
                "zb_i_wind_en",
                "searchsorted(time_Wind, time_Wind[int32(zb_i_wind_st)] + float64(timedelta64(timedelta64(1, Zabor_range_dt), 's')))",
                linked=True,
            )
            SetDataExpression(
                "zb_i_wind_st",
                "flatnonzero(diff(int8(array(append(time_Wind[0] - dt_Wind, time_Wind), 'M8[s]').astype(f'M8[{Zabor_st_dt}]'))))",
                linked=True,
            )


Set("width", "28cm")
Set("height", "21cm")
Set("StyleSheet/Font/font", "Arial")
Set("StyleSheet/axis/autoRange", "exact")
Set("StyleSheet/axis/autoMirror", False)
Set("StyleSheet/axis/direction", "vertical")
Set("StyleSheet/axis/Line/color", "black")
Set("StyleSheet/axis/Line/width", "1pt")
Set("StyleSheet/axis/Label/font", "Arial")
Set("StyleSheet/axis/Label/size", "14pt")
Set("StyleSheet/axis/Label/color", "black")
Set("StyleSheet/axis/Label/position", "at-maximum")
Set("StyleSheet/axis/TickLabels/font", "Arial")
Set("StyleSheet/axis/TickLabels/size", "14pt")
Set("StyleSheet/axis/TickLabels/color", "black")
Set("StyleSheet/axis/MajorTicks/width", "1pt")
Set("StyleSheet/axis/MinorTicks/width", "1pt")
Set("StyleSheet/axis/GridLines/hide", False)
Set("StyleSheet/axis-function/linked", True)
Set("StyleSheet/axis-function/Line/width", "1pt")
Set("StyleSheet/axis-function/Label/font", "Arial")
Set("StyleSheet/axis-function/TickLabels/font", "Arial")
Set("StyleSheet/axis-function/TickLabels/size", "14pt")
Set("StyleSheet/axis-function/MajorTicks/width", "1pt")
Set("StyleSheet/axis-function/MinorTicks/width", "1pt")
Set("StyleSheet/bar/ErrorBarLine/hide", True)
Set("StyleSheet/colorbar/autoRange", "exact")
Set("StyleSheet/colorbar/direction", "vertical")
Set("StyleSheet/colorbar/Line/width", "1pt")
Set("StyleSheet/colorbar/Label/font", "Arial")
Set("StyleSheet/colorbar/TickLabels/font", "Arial")
Set("StyleSheet/colorbar/MajorTicks/width", "1pt")
Set("StyleSheet/colorbar/MinorTicks/width", "1pt")
Set("StyleSheet/colorbar/Border/hide", True)
Set("StyleSheet/graph/leftMargin", "0cm")
Set("StyleSheet/graph/rightMargin", "0cm")
Set("StyleSheet/graph/topMargin", "0cm")
Set("StyleSheet/graph/bottomMargin", "0cm")
Set("StyleSheet/graph/Background/hide", True)
Set("StyleSheet/graph/Border/hide", True)
Set("StyleSheet/grid/columns", 1)
Set("StyleSheet/grid/leftMargin", "1.2cm")
Set("StyleSheet/grid/rightMargin", "0.5pt")
Set("StyleSheet/grid/internalMargin", "0pt")
Set("StyleSheet/key/Text/font", "Arial")
Set("StyleSheet/key/Text/size", "12pt")
Set("StyleSheet/key/Background/transparency", 20)
Set("StyleSheet/key/Border/hide", True)
Set("StyleSheet/key/horzPosn", "left")
Set("StyleSheet/key/vertPosn", "manual")
Set("StyleSheet/key/keyLength", "0.5cm")
Set("StyleSheet/label/yPos", [0.0])
Set("StyleSheet/label/margin", "1pt")
Set("StyleSheet/label/Text/font", "Arial")
Set("StyleSheet/label/Text/size", "14pt")
Set("StyleSheet/label/Background/hide", False)
Set("StyleSheet/line/arrowright", "arrownarrow")
Set("StyleSheet/line/arrowSize", "1pt")
Set("StyleSheet/line/positioning", "axes")
Set("StyleSheet/page/width", "28cm")
Set("StyleSheet/page/height", "18cm")
Set("StyleSheet/surface3d/Surface/color", "#377eb8")
Set("StyleSheet/xy/marker", "none")
Set("StyleSheet/xy/errorStyle", "none")
Set("StyleSheet/xy/PlotLine/width", "1pt")
Set("StyleSheet/xy/MarkerLine/hide", True)
Set("StyleSheet/xy/MarkerFill/color", "black")
Set("StyleSheet/xy/MarkerFill/hide", True)
Set("StyleSheet/xy/ErrorBarLine/hide", True)
Set("StyleSheet/xy/FillBelow/hideerror", True)
Set("StyleSheet/xy/FillAbove/hideerror", True)
Set("StyleSheet/xy/Label/font", "Arial")
Set("StyleSheet/xy/Label/hide", True)
