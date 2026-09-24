"""Cash and text export, array formatting.

Note: Annotations not used as not supported in Veusz 3.2 (see package docstring).
"""

import numpy as np
import builtins
import contextlib
import sys
from pathlib import Path
from logging import info
from logging import warning
from logging import exception
from typing import Mapping
from .dt import dt64s2vsz, vsz2dt64s


def load_cash(
    vars,
    dtypes=("M8[s]",),
    index="Time_UTC",
    file="~cash.csv",
    usecols=None,
    delimiter="\t",
    fun_out=lambda index, loaded_index, loaded: np.atleast_2d(
        loaded[np.isin(np.int32(loaded_index), np.int32(index))].view("f8")
    ),
):
    """

    :param vars:
    :param dtypes:
    :param index:
    :param file:
    :param usecols:
    :param fun_out:
    :return:
    """
    try:
        index_col, index_val = next(iter(index.items())) if isinstance(index, Mapping) else (index, None)
        n_formats_skipped = len(vars) - len(dtypes)
        if n_formats_skipped:
            dtypes = tuple(dtypes) + ("f8",) * n_formats_skipped
        data_exist = np.loadtxt(
            file,
            skiprows=1,
            usecols=usecols,
            delimiter=delimiter,
            dtype=np.dtype(
                {
                    "names": tuple(vars),
                    "formats": ["f8" if dtyp.startswith("M") else dtyp for dtyp in dtypes],
                }
            ),
            converters={
                i: lambda x: dt64s2vsz(np.datetime64(x, "s"))
                for i, dtyp in enumerate(dtypes)
                if dtyp.startswith("M")
            },
        )
    except:
        exception("Error in load_cash(%s))!", file)
        return
    if index_val is None:
        return data_exist
    return fun_out(index_val, data_exist[index_col], data_exist)


def parse_toon(toon_text):
    """
        Parse TOON format text into structured Python data.

        Args:
            toon_text: String containing TOON format data

        Returns:
            dict: Parsed data with column definitions and record arrays
        Note: the function is for this subformat:
    toon_data = '''@cols = {site,H,z,mod,lat,lon,t0,t1,bdt,bt}
    i10[1]@cols: "",,,?,58.1716,10.76,2017-06-19T15:00,2017-06-21T05:35,240,1800
    i11[1]@cols: "",,,A,59.0032,11.4201,2018-07-02T09:15,2018-07-03T18:40,300,1800
    i20[3]@cols: "",,,?,55.3083,15.6383,2017-06-25T08:00,2017-06-26T15:05,240,1800
    "",,,?,55.2152,17.0235,2017-06-28T11:33,2017-07-01T11:05,240,1800
    "",,,?,54.9910,18.1042,2017-07-03T10:20,2017-07-05T09:50,240'''
    """
    import re

    lines = toon_text.strip().split("\n")

    # Extract column definition
    cols_match = re.match("@cols\\s*=\\s*\\{([^}]+)\\}", lines[0])
    cols = [c.strip() for c in cols_match.group(1).split(",")]

    # Parse data records
    records = {}
    current_id = None
    current_data = []
    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue

        # Check for record ID
        id_match = re.match("(\\w+)\\[\\d+\\]@cols:", line)
        if id_match:
            if current_id:
                records[current_id] = np.array(current_data, dtype=object)
            current_id = id_match.group(1)
            current_data = []
            line = line[id_match.end() :].strip()

        # Parse CSV row
        values = [v.strip().strip('"') or None for v in line.split(",")]
        current_data.append(values[: len(cols)])
    if current_id:
        records[current_id] = np.array(current_data, dtype=object)
    return {"columns": cols, "records": records}


def fmt_3_digits_after_dot(x):
    if isinstance(x, str):
        return x
    # elif isinstance(x, datetime):
    #     return x.strftime("%Y-%m-%d %H:%M:%S.%f")
    return ("%.3f" % x).rstrip("0").rstrip(".") if x > 0.1 else f"{x:.3g}"


def format_2d_array(data, formatters=()):
    """
    Function to format a 2D numpy array with a list of formatter functions
    data: numpy array or list of columns to write
    """
    b_array = isinstance(data, np.ndarray)
    n_elements = (
        ((data.shape[1] if data.ndim > 1 else 1) if data.dtype.names is None else len(data.dtype.names))
        if b_array
        else len(data)
    )
    if len(formatters) < n_elements:
        formatters = list(formatters)
        formatters += [fmt_3_digits_after_dot] * (n_elements - len(formatters))
    elif len(formatters) != n_elements:
        raise ValueError("Number of formatters must be <= number of columns.")
    formatted_data = []
    prev_formatter = None
    # Apply each formatter to its corresponding column
    for i, formatter in enumerate(formatters):
        data_cur = data[:, i] if b_array else data[i]
        # application of the formatter
        if prev_formatter != formatter:
            if isinstance(formatter, str):
                formatter = f"{{:{formatter}}}".format
                if isinstance(data_cur[0], np.datetime64):
                    fmatter = formatter
                    formatter = lambda el: fmatter(el.item())
        try:
            formatted_data.append([formatter(el) for el in data_cur])
        except Exception:
            raise ValueError(
                "Error apply formatting to {} at col{}: {}!".format(
                    data_cur, i, f"{formatter}.format" if isinstance(formatter, str) else formatter
                )
            )

        prev_formatter = formatter
    return np.array(formatted_data).T


def save2text(
    vars,
    dtypes=(),
    formats=(),
    delimiter="\t",
    file=None,
    file_sfx="_out.tsv",
    skip_if_exist=True,
    fun_get=lambda x: x,  # : Callable[[Any], Any]
    fun_before_compare=np.int32,
):
    """
    Save data to a text file.

    :param vars: variables to save. Must be of type for which `list(vars)` returns Sequnce[str] of var names
    - Mapping[str, Any]: column names to data values. Ensure the values are of correct types
    - Sequence[str]: values will be obtained with `fun_get()` of each var - useful if csv headers matches existed names
    :param dtypes: input data types for the `vars`. If their number is less than `vars` then remained are float64.
    Default: empty tuple. Use any numpy array types: "M8[s]", "f8'...
    :param formats: output format specifiers for the `vars` - standard ("f", "s", ...) or custom formatting functions.
    :param delimiter: delimiter for the output file.
    :param file: file path to save the data. Default: `sys.argv[1]` with suffix replaced with `file_sfx`
    :param file_sfx: will be appended to basename to get output file name if `file` is `None`
    :param skip_if_exist: behavior when the output file exists:
    - True: does nothing if output file exists.
    - column_name: **append** file if fun_get(f'~{skip_if_exist}{file_stem}') not contains
      val=fun_get(skip_if_exist), with header if former is falsy. Assume fun_get is a Veusz DATA() GUI
      function else skip_if_exist should be a one item dict: {column_name: val}
    - False: overwrite
    :param fun_get: function used for each `var` to retrieve its data.
    :param fun_before_compare: function to preprocess data before comparison. Skip saving cur data is in
    previously saved file data
    :return: number of data rows saved.

    Example
    save2text(
        ('bin2_P__','bin2_Vabs__','bin2_Vdir__'),
        'bin2_t0st__', '	',
        lambda x: (warning(x), DATA(x))[1]
    )
    """
    if file is None:
        parent, basename = (lambda p: (p.parent, p.name))(Path(sys.argv[1]))
        file = parent / (basename.rsplit(".")[0] + file_sfx)
    else:
        file = Path(file)
    data_exist = False

    n_formats_skipped = len(vars) - len(dtypes)
    if n_formats_skipped:
        dtypes = tuple(dtypes) + ("f8",) * n_formats_skipped

    def from_vsz(v, fmt):
        return vsz2dt64s(fun_get(v)) if fmt.startswith("M") else fun_get(v)

    if skip_if_exist:
        if isinstance(skip_if_exist, builtins.bool):
            if file.is_file():
                info(f"skipping saving to existed file {file}...")
                return -1  # file exist
        elif file.is_file():
            file_stem = file.stem
            if isinstance(skip_if_exist, dict):
                skip_if_exist, data_exist = next(iter(skip_if_exist.items()))
            else:
                data_exist = None
            var_name = skip_if_exist.strip()
            try:
                # Get data corresponding to `skip_if_exist` column header
                # 1. data that we are going to write
                if skip_if_exist in vars:
                    with contextlib.suppress(TypeError):  # may already have `var_name` right
                        var_name = vars[skip_if_exist]
                data_new = fun_get(var_name)
                if data_exist == "loadtxt":
                    var_icol = tuple(vars).index(skip_if_exist)
                    dtyp_col = dtypes[var_icol]
                    data_exist = np.loadtxt(
                        file, skiprows=1, dtype=dtyp_col, usecols=[var_icol], delimiter=delimiter
                    )
                    if dtyp_col.startswith("M"):
                        data_exist = dt64s2vsz(data_exist)
                elif data_exist is None:
                    data_exist = fun_get(f"~{var_name}{file_stem}")
                data_new_cmp = fun_before_compare(data_new)
                data_exist_cmp = fun_before_compare(data_exist)
                b_new = ~np.isin(data_new_cmp, data_exist_cmp, assume_unique=True)
                if not b_new.any():
                    return -2
                else:
                    warning(
                        f"{data_new}->{data_new_cmp}: not in {data_exist}->{data_exist_cmp}! Saving%s...",
                        "" if b_new.all() else f" {np.flatnonzero(b_new)} items",
                    )
            except Exception:
                data_exist = False
                exception("Error in save2text(%s))!", file.name)
                warning(f"~{var_name}{file_stem}: {data_exist}")
                warning(f"column_name: {fun_get(var_name)}")
                return
    warning(f"Saving {vars} to {file}:\ndtypes={dtypes}, type: {type(dtypes)}")
    # 1 get values
    vars_vals = (
        vars.values()
        if isinstance(vars, dict)
        else [from_vsz(v, fmt) for v, fmt in zip(vars, dtypes)]
        if fun_get
        else vars
    )
    el_size = next(iter(vars_vals)).size
    try:
        # 2. broadcast scalars
        val_arr = [np.repeat(v, el_size) if np.isscalar(v) else v for v, fmt in zip(vars_vals, dtypes)]
        n_formats_skipped = len(vars) - len(formats)
        if len(formats) < len(dtypes):
            formats = list(formats) + [
                fmt_3_digits_after_dot if dtyp.startswith("f") else "s"
                for dtyp in dtypes[-n_formats_skipped:]
            ]
        with file.open(mode="a" if skip_if_exist else "w") as f:
            if data_exist is False:
                np.savetxt(f, np.atleast_2d(list(vars)), "%s", delimiter=delimiter)
            str_array = format_2d_array(val_arr, formatters=formats)
            warning(f"formats: {formats},\narray(str): {str_array}\n")
            np.savetxt(f, str_array, fmt="%s", delimiter=delimiter)
        warning("File %s: %s", "saved" if data_exist is False else "appended", str(file))
    except Exception:
        exception("Error in save2text(%s)!", file.name)
        warning(f"Creating record array from: {val_arr} and saving is failed!\nTypes: {dtypes}")
        warning(f"{fun_get}(vars={vars}) gives: {[fun_get(n) for n in vars_vals]}")
        return
    return str_array.shape[1]


def nc_var_scale_offcet(file_nc, var_path: str):
    """
    :param file_nc: _description_
    :param var_path: /path/to/variable
    :return: _description_
    """
    import h5py

    with h5py.File(file_nc, "r") as f:
        var = f[var_path]
        scale = var.attrs.get("scale_factor")
        offset = var.attrs.get("add_offset")
    return (scale, offset)
