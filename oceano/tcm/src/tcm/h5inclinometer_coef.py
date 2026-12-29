# @+leo-ver=5-thin
# @+node:korzh.20180529212530.11: * @file h5inclinometer_coef.py
# !/usr/bin/env python
# coding:utf-8
# @+others
# @+node:korzh.20180525044634.2: ** Declarations
"""
Save/modify coef in hdf5 data in "/coef" table of PyTables (pandas hdf5) store
"""

import re
from collections.abc import Iterable, Mapping
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path, PurePath

import h5py
import numpy as np
from utils import errors

from tcm import h5inclinometer_coef
import utils.log_init

lf = utils.log_init.my_logging(__name__)


def h5savecoef(h5file_dest, path, coef):
    """

    :param coef:
    :return:

    Example:
    h5_savecoef(h5file_dest, path='//incl01//coef//Vabs', coef)
    """
    if np.any(~np.isfinite(coef)):
        lf.error("NaNs in coef detected! Aborting")
    else:
        with h5py.File(h5file_dest, "a") as h5dest:
            # or if you want to replace the dataset with some other dataset of different shape:
            # del f1['meas/frame1/data']
            try:
                h5dest.create_dataset(path, data=coef, dtype=np.float64)
                return
            except (OSError, RuntimeError):
                try:
                    print(f"updating {h5file_dest}/{path}")  # .keys()
                    h5dest[path][...] = coef
                    h5dest.flush()
                    return
                except Exception:
                    pass  # prints error message?
                lf.exception("Can not save/update coef to hdf5 {}. There are error ", h5file_dest)


# @+node:korzh.20180525125303.1: ** h5copy_coef
def h5copy_coef(
    h5file_source=None,
    h5file_dest=None,
    tbl: str | None = None,
    tbl_source: str | None = None,
    tbl_dest: str | None = None,
    dict_matrices: Mapping[str, np.ndarray] | Iterable[str] | None = None,
    dates: bool | Mapping[str, str] = None,
    ok_to_replace_group=False,
):
    """
    Copy tbl from h5file_source to h5file_dest overwriting tbl + '/coef/H/A and '/coef/H/C' with H and C if
    provided. Skip to write `dict_matrices` elements that are None, but check that they are not exist else
    error
    :param h5file_source: name of any hdf5 file with existed coef to copy structure
    :param h5file_dest: name of hdf5 file to paste structure
    :param dict_matrices: dict of numpy arrays - to write or list of paths to coefs (to matrices) under tbl -
    to copy them. See `dict_matrices_for_h5()` to create standard paths from dict with fields Ag, Cg, ...
    :param dates: date attributes for dict_matrices keys that will be written to HDF5, if True then add current dates to all keys
    :param tbl:
    :param tbl_source:
    :param tbl_dest:
    :param ok_to_replace_group:

    # Example save H and C: 3x3 and 1x3, rotation and shift matrices
    >>> h5copy_coef(
            h5file_source, h5file_dest, tbl)
            dict_matrices={'//coef//H//A': H, '//coef//H//C': C}
            )
    """

    if h5file_dest is None:
        h5file_dest = h5file_source
    if h5file_source is None:
        if h5file_dest is None:
            print("skipping: output not specified")
            return
        h5file_source = h5file_dest

    if tbl_source is None:
        tbl_source = tbl
    if tbl_dest is None:
        tbl_dest = tbl

    # class File_context:
    #     """
    #     If input is string filename then acts like usual open context manager
    #     else treat input as opened file object and do nothing
    #     """
    #
    #     def __init__(self, h5file_init):
    #         self.h5file_init = h5file_init
    #
    #     def __enter__(self):
    #         if isinstance(self.h5file_init, str):
    #             self.h5file = h5py.File(self.h5file_init, 'a')
    #             return self.h5file
    #         else:
    #             self.h5file = self.h5file_init
    #
    #     def __exit__(self, exc_type, ex_value, ex_traceback):
    #         if exc_type is None and isinstance(self.h5file_init, str):
    #             self.h5file.close()
    #         return False

    def path_h5(file):
        try:
            return Path(file.filename)  # if isinstance(file, (h5py._hl.files.File, tables.file.File))
        except AttributeError:
            return Path(file)

    def save_operation(h5source=None):
        """
        Update dict_matrices in h5file_dest. h5source may be used to copy from h5source
        :param h5source: opened h5py.File, if not None copy h5file_source//tbl_source//coef to h5file_dest//tbl//coef before update
        uses global:
            h5file_dest
            tbl_dest, tbl_source
            dict_matrices
        """
        nonlocal dict_matrices
        table_written = None
        with (
            h5py.File(h5file_dest, "a")
            if isinstance(h5file_dest, (str, PurePath))
            else nullcontext(h5file_dest)
        ) as h5dest:
            # with FakeContextIfOpen(lambda f: h5py.File(f, "a"), h5file_dest) as h5dest:
            try:  # we may generate FileExistsError error that to catch (not real error if use dict_matrices)
                if h5source is None:
                    if tbl_dest != tbl_source:
                        h5source = h5dest
                    else:
                        raise FileExistsError(f"Can not copy to itself {h5dest.filename}//{tbl_dest}")
                elif path_h5(h5dest) == path_h5(h5source) and tbl_dest == tbl_source:
                    raise FileExistsError(f"Can not copy to itself {h5dest.filename}//{tbl_dest}")

                # Copy using provided paths:
                if h5source:
                    coef_path_src = f"//{tbl_source}//coef"
                    lf.info(
                        f'copying "coef" from {path_h5(h5source)}//{tbl_source} '
                        f"to {h5dest.filename}//{tbl_dest}"
                    )
                    # Reuse previous calibration structure:
                    # import pdb; pdb.set_trace()
                    # h5source.copy('//' + tbl_source + '//coef', h5dest[tbl_dest + '//coef'])
                    try:
                        h5source.copy(coef_path_src, h5dest[tbl_dest])
                        # h5source[tbl_source].copy('', h5dest[tbl_dest], name='coef')
                    except RuntimeError as e:  # Unable to copy object (destination object already exists)
                        replace_coefs_group_on_error(h5source, h5dest, coef_path_src, e)
                    except KeyError:  # Unable to open object (object 'incl_b11' doesn't exist)"
                        lf.debug('Creating "{:s}"', tbl_source)
                        try:
                            h5dest.create_group(tbl_source)
                        except (ValueError, KeyError) as e:  # already exists
                            replace_coefs_group_on_error(h5source, h5dest, tbl_source, e)
                        else:
                            h5source.copy(coef_path_src, h5dest[tbl_dest])
                    table_written = f"{tbl_dest.replace('//', '/')}/coef"
            except FileExistsError:
                if dict_matrices is None:
                    raise

            if dict_matrices:  # not is None:
                have_values = isinstance(dict_matrices, dict)
                lf.info(f"updating {h5file_dest}//{tbl_dest}//{{}}", str(dict_matrices))  # .keys()
                if have_values:
                    # Save provided values
                    date_now_str = datetime.now().replace(microsecond=0).isoformat()
                    for rel_path in dict_matrices.keys():
                        path = f"{tbl_dest}{rel_path}"
                        data = dict_matrices[rel_path]
                        if data is None:
                            continue
                        if isinstance(dict_matrices[rel_path], (int, float)) and not (
                            isinstance(dict_matrices[rel_path], bool) and rel_path.endswith("date")
                        ):
                            data = np.atleast_1d(data)  # to can load in Veusz (can't load 0d single values)
                        try:
                            if isinstance(data, (str, bool)):
                                if rel_path.endswith("date"):
                                    if isinstance(data, bool):
                                        data = date_now_str
                                        dict_matrices[rel_path] = data
                                    dtype = "S19"
                                else:
                                    dtype = "S10"  # 'pid' is only currently possible rel_path str
                                try:
                                    dset = h5dest.create_dataset(path, data=data, dtype=dtype)
                                except ValueError:
                                    try:
                                        h5dest[path][...] = data
                                    except (ValueError, TypeError):
                                        del h5dest[path]
                                        dset = h5dest.create_dataset(path, data=data, dtype=dtype)
                            else:
                                dtype = np.float64
                                b_isnan = np.isnan(data)
                                if np.any(b_isnan):
                                    lf.warning("not writing NaNs: {}{}...", rel_path, np.flatnonzero(b_isnan))
                                    h5dest[path][~b_isnan] = data[~b_isnan]
                                else:
                                    h5dest[path][...] = data
                                dset = h5dest[path]
                        except TypeError as e:
                            lf.error(
                                'Replacing dataset "{}" TypeError: {} -> recreating...',
                                path,
                                "\n==> ".join([a for a in e.args if isinstance(a, str)]),
                            )
                            try:
                                # to replace the dataset with some other dataset of different shape
                                del h5dest[path]
                            except KeyError as e:
                                pass
                            dset = h5dest.create_dataset(path, data=data, dtype=dtype)
                        except KeyError:  # Unable to open object (component not found)
                            lf.debug('Creating "{}"', path)
                            dset = h5dest.create_dataset(path, data=data, dtype=dtype)
                        if dates:
                            date = (
                                isinstance(dates, bool)
                                or dates.get(rel_path)
                                or dates.get(rel_path.rsplit("//", 1)[-1])
                            )
                            if date:
                                if isinstance(date, str):
                                    date = str(date)  # required if date is numpy.str_
                                try:
                                    dset.attrs.modify(
                                        "timestamp", date if isinstance(date, str) else date_now_str
                                    )
                                except Exception:
                                    dset.attrs["timestamp"] = date if isinstance(date, str) else date_now_str
                else:
                    paths = list(dict_matrices)
                    dict_matrices = {}
                    for rel_path in paths:
                        path = tbl_source + rel_path
                        try:
                            dict_matrices[path] = h5source[path][...]
                        except AttributeError as e:  # 'ellipsis' object has no attribute 'encode'
                            lf.error(
                                "Skip update coef: dict_matrices must be None or its items must point to "
                                "matrices {}",
                                "\n==> ".join(a for a in e.args if isinstance(a, str)),
                            )
                            continue
                        h5dest[path][...] = dict_matrices[path]
                h5dest.flush()
                table_written = f"{tbl_dest.replace('//', '/')}/coef"
            else:
                dict_matrices = {}
            return table_written
            # or if you want to replace the dataset with some other dataset of different shape:
            # del f1['meas/frame1/data']
            # h5dest.create_dataset(tbl_dest + '//coef_cal//H//A', data= A  , dtype=np.float64)
            # h5dest.create_dataset(tbl_dest + '//coef_cal//H//C', data= C, dtype=np.float64)
            # h5dest[tbl_dest + '//coef//H//C'][:] = C

    def replace_coefs_group_on_error(h5source, h5dest, path, e=None):
        if ok_to_replace_group:
            lf.warning('Replacing group "{}"', path)
            del h5dest[path]
            h5source.copy(path, h5dest[tbl_dest])
        else:
            lf.error("Skip copy coef{}!", f": {errors.standard_error_info(e)}" if e else "")

    # try:
    with (
        h5py.File(h5file_source, "r") if h5file_source != h5file_dest else nullcontext(h5file_source)
    ) as h5source:
        # with FakeContextIfOpen(
        #     (lambda f: h5py.File(f, "r")) if h5file_source != h5file_dest else None, h5file_source
        # ) as h5source:
        _ = save_operation(h5source)
        tables_written = [_] if _ else []

    # if h5file_source != h5file_dest:
    #     with h5py.File(h5file_source, 'r') as h5source:
    #         save_operation(h5source)
    # else:
    #     save_operation()
    # except Exception as e:
    #     raise e.__class__('Error in save_operation()')

    # Confirm the changes were properly made and saved:
    b_ok = True
    if dict_matrices:
        with (
            h5py.File(h5file_dest, "r")
            if isinstance(h5file_dest, (str, PurePath))
            else nullcontext(h5file_dest)
        ) as h5dest:
            # with FakeContextIfOpen(lambda f: h5py.File(f, "r"), h5file_dest) as h5dest:
            for rel_path, v in dict_matrices.items():
                if isinstance(v, str):
                    if h5dest[tbl_dest + rel_path][...].item().decode() != v[:19]:
                        lf.error('h5copy_coef(): value of {}{} not updated to "{}"!', tbl_dest, rel_path, v)
                        b_ok = False
                elif v is None:
                    assert (tbl_dest + rel_path) not in h5dest
                elif not np.allclose(h5dest[tbl_dest + rel_path][...], v, equal_nan=True):
                    lf.error("h5copy_coef(): coef. {}{} not updated!", tbl_dest, rel_path)
                    b_ok = False
        if b_ok:
            print("h5copy_coef() updated coefficients Ok>")
        else:
            tables_written = []
    return tables_written


def channel_cols(channel: str) -> tuple[str, str]:
    """
    Data columns names (col_str M/A) and coef letters (coef_str H/G) from parameter name (or its abbreviation)
    :param channel: magnetometer (M) or accelerometer (A)
    :return: (col, coef) = ('M', 'H') or ('A', 'G') letters denoting channel
    """
    str_col__coef = ("M", "H") if channel in ("magnetometer", "M") else ("A", "G")
    return str_col__coef


def dict_matrices_for_h5(coefs=None, tbl=None, channels=None, msg="Saving coefficients"):
    """
    Create coefficients dict with fields of fixed size (fill with dummy values if no corresponded coefs):
    - A: for accelerometer:
        - A: A 3x3 scale and rotation matrix
        - C: U_G0 accelerometer 3x1 channels shifts
    - M: for magnetometer:
        - A: M 3x3 scale and rotation matrix
        - C: U_B0 3x1 channels shifts
        - azimuth_shift_deg: Psi0 magnetometer direction shift to the North, radians
    - Vabs0: for calculation of velocity magnitude from inclination - 5 element vector
        (a legacy 6th element, the linear extrapolation start in degrees, is split
        into the separate ``kVabs_switch_to_linear`` dataset)

    :param coefs: fields from: {
    'M': {'A', 'b', 'azimuth_shift_deg'},
    'A': {'A', 'b', 'azimuth_shift_deg'},
    'Vabs0'}
    :param tbl: should include probe number in name. Example: "incl_b01"
    :param channels: some from default ['M', 'A']: magnetometer, accelerometer
    :param msg: logging message. Will be appended by warning for dummy coefs created
    :return: dict_matrices
    """
    if channels is None:
        channels = ["M", "A"]

    # Fill coefs where not specified
    dummies = []
    b_have_coefs = coefs is not None
    if b_have_coefs:
        coefs = coefs.copy()  # todo: deep copy better!
    else:
        coefs = {}  # dict(zip(channels,[None]*len(channels)))

    for channel in channels:
        if not coefs.get(channel):
            coefs[channel] = (
                {"A": np.identity(3) * 0.00173, "b": np.zeros(3)}
                if channel == "M"
                else {"A": np.identity(3) * 6.103e-5, "b": np.zeros(3)}
            )
            if b_have_coefs:
                dummies.append(channel)
        if channel == "M":
            if not coefs["M"].get("azimuth_shift_deg"):
                coefs["M"]["azimuth_shift_deg"] = 180
                if b_have_coefs and not "M" in dummies:
                    dummies.append("azimuth_shift_deg")  # only 'azimuth_shift_deg' for M channel is dummy

    if coefs.get("Vabs0") is None:
        coefs["Vabs0"] = np.float64([10, -10, -10, -3, 3, 70])
        if b_have_coefs:
            dummies.append("Vabs0")

    if dummies or not b_have_coefs:
        lf.warning("{:s} {:s} - dummy!", msg, ",".join(dummies) if b_have_coefs else "all")
    else:
        lf.info(msg)

    # Fill dict_matrices with coefs values
    dict_matrices = {}
    if tbl:
        # Coping probe number to coefficient to can manually check when copy manually

        if i_search := re.search(r"\d*$", tbl):
            try:
                dict_matrices["//coef//i"] = int(i_search.group(0))
            except Exception:
                pass
        # Canonical Vabs0 is 5-elem; a legacy 6th element is the linear-switch
        # threshold and lives in its own dataset (readers split it back).
        vabs0 = np.asarray(coefs["Vabs0"], dtype=np.float64).ravel()
        if vabs0.size == 6:
            dict_matrices["//coef//kVabs_switch_to_linear"] = np.atleast_1d(vabs0[5])
            vabs0 = vabs0[:5]
        dict_matrices["//coef//Vabs0"] = vabs0

    for channel in channels:
        (col_str, coef_str) = channel_cols(channel)
        # Calibration math yields bias columns (3, 1) — datasets store flat (3,).
        gain = np.asarray(coefs[channel]["A"], dtype=np.float64)
        bias = np.asarray(coefs[channel]["b"], dtype=np.float64)
        dict_matrices.update(
            {
                f"//coef//{coef_str}//A": gain.reshape(3, 3) if gain.size == 9 else gain,
                f"//coef//{coef_str}//C": bias.ravel() if bias.size == 3 else bias,
            }
        )
        if channel == "M":
            dict_matrices[f"//coef//{coef_str}//azimuth_shift_deg"] = coefs["M"]["azimuth_shift_deg"]

    return dict_matrices


def h5copy_coef_to_db(db, **kwards):
    """
    :param db: opened pandas HDF5 store or HDF5 file opened by h5py
    """
    # can't create dataset using h5py in the opened pandas store, so close and reopen
    #
    is_db_a_pandas_store = not isinstance(db, h5py.File)  # so it is isinstance(db, pd.HDFStore)
    if is_db_a_pandas_store:  # is_db_a_pandas_store:
        db.close()
    table_written = h5inclinometer_coef.h5copy_coef(
        None, db.filename if is_db_a_pandas_store else db, **kwards
    )
    if is_db_a_pandas_store:
        db.open()
    return table_written
