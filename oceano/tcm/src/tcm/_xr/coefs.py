"""Coefficient preparation and NC coefs I/O.

Provides:
- :func:`prep_cfg_for_probe` — per-probe config builder.
- :func:`save_coefs_to_nc` — write coefs dict into a NetCDF4 raw file's
  ``/{tbl}/coef/`` group, using h5py (NC4 files are HDF5).  Delegates the
  actual HDF5 write to :func:`h5inclinometer_coef.h5copy_coef`.
- :func:`load_coefs_from_nc` — read coefs back from NC4 file.
- :func:`prepare_coefs` — zeroing (vertical ``Rz`` + azimuth ``azimuth_shift_deg``)
  from ``time_ranges_zeroing``, plus magnetic declination correction.
- :func:`coef_zeroing_rotation_from_data` — vertical tilt zeroing from accel data.
- :func:`accel_mean_from_data` — per-channel accel means over a plumb window (GUI ``g0xyz`` fill).
- :func:`coef_azimuth_from_data` — magnetic North azimuth from mag+accel data.

All functions avoid importing ``dask.dataframe``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from utils import log_init

from tcm import config, policy
from tcm._constants import _h5py
from tcm._xr import filters as filters_xr
from tcm.calibration import calibrate, orientation
from tcm.to_omegaconf import select_path

lf = log_init.LoggingStyleAdapter(__name__)

# Keys that _coefs_to_h5_dict renames or skips when building the flat dict.
# "date" and "path" are excluded from datasets — stored as HDF5 attributes
# on the ``/{tbl}/coef`` group (write-only for ``path``).
_RENAMED_OR_SKIP = frozenset(
    {
        "Ag",
        "Cg",
        "Ah",
        "Ch",
        "azimuth_shift_deg",
        "kVabs",
        "date",
        "dates",
        "i",
        "path",
    }
)

# Scalar coefs live as HDF5 group attrs, never datasets: strings cannot be
# numeric datasets (fixed-width ``S10`` would truncate ``calc_version``), and
# 0-d scalars are unreadable to downstream tools — numerics get a dimension
# (1-elem datasets) via :func:`_coefs_to_h5_dict` instead.
_SCALAR_COEF_ATTRS = ("calc_version",)

# Reverse of _coefs_to_h5_dict's rename: short coef name → h5copy_coef rel_path.
# Used to translate prepare_coefs's ``dates`` dict keys so h5copy_coef can
# match them by rel_path suffix.  Non-renamed keys (Rz, P_t, …) use ``//coef//{k}``.
_COEF_SHORT_TO_H5 = {
    **{f"{m}{ch}": f"//coef//{ch_u}//{m}" for ch, ch_u in (("h", "H"), ("g", "G")) for m in ("A", "C")},
    "azimuth_shift_deg": "//coef//H//azimuth_shift_deg",
    "kVabs": "//coef//Vabs0",
    "kVabs_switch_to_linear": "//coef//kVabs_switch_to_linear",
}


def _max_incl_ds(coef: Mapping[str, Any]) -> dict:
    """1-elem ``//coef//kVabs_switch_to_linear`` dataset — scalars get a dimension, never 0-d."""
    try:
        v = float(coef["kVabs_switch_to_linear"])
    except (KeyError, TypeError, ValueError):
        return {}
    return {"//coef//kVabs_switch_to_linear": np.atleast_1d(v)} if v == v else {}


def _decode_scalar(v: Any) -> Any:
    """Decode HDF5 dataset values — 1-elem numeric datasets collapse to Python scalars."""
    if isinstance(v, (bytes, np.bytes_)):
        return bytes(v).decode()
    if isinstance(v, np.ndarray):
        if v.dtype.kind in ("S", "U"):
            if v.size == 1:
                item = v.item() if v.shape == () else v.flat[0]
                return item if isinstance(item, str) else bytes(item).decode()
            return [bytes(x).decode() if not isinstance(x, str) else x for x in v.flat]
        if v.size == 1 and v.dtype.kind in ("i", "u", "f", "c", "b"):
            return v.item()
    return str(v) if isinstance(v, np.str_) else v


def coefs_value_equal(left: Any, right: Any) -> bool:
    """Return whether two coef values are equal without ambiguous array truth.

    Config overrides may arrive as lists (YAML) or NumPy arrays (resolved
    runtime coefs); a bare ``left == right`` raises ``ValueError`` for arrays
    inside an ``if``.  Scalars, lists, tuples and arrays are compared elementwise.
    """
    if left is None or right is None:
        return left is right
    if isinstance(left, (np.ndarray, list, tuple)) or isinstance(right, (np.ndarray, list, tuple)):
        try:
            return bool(np.array_equal(np.asarray(left), np.asarray(right), equal_nan=True))
        except (TypeError, ValueError):
            try:
                return bool(np.array_equal(np.asarray(left), np.asarray(right)))
            except (TypeError, ValueError):
                return False
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return False


def split_kvabs_threshold(coefs: Mapping[str, Any] | None) -> dict[str, Any]:
    """Hoist legacy ``kVabs[5]`` → ``kVabs_switch_to_linear`` (io normalization).

    Canonical runtime form: 5 trig coefs + scalar Θ_last. Legacy files/YAML
    carry 6-elem kVabs (threshold appended). Strip [5] always on io; use it as
    the max_incl fallback only when unset.
    """
    if not coefs:
        return {}
    coefs = dict(coefs)
    kv = coefs.get("kVabs")
    try:
        arr = np.asarray(kv, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return coefs
    if arr.size != 6:
        return coefs
    if coefs.get("kVabs_switch_to_linear") in (None, ""):
        coefs["kVabs_switch_to_linear"] = float(arr[5])
    coefs["kVabs"] = arr[:5].tolist() if isinstance(kv, list) else arr[:5]
    return coefs


def _coefs_to_h5_dict(coef: Mapping[str, Any], pcid: str | None = None, date: str | None = None) -> dict:
    """Convert raw coefs dict to flat ``{h5_path: value}`` using ``//coef//`` separator.

    Mirrors :func:`tcm.incl_calc.coefs.coefs_format_for_h5` but lives here
    to avoid a circular import at the xr layer boundary.  Structure::

        //coef//G//A, //coef//G//C, //coef//H//A, //coef//H//C,
        //coef//H//azimuth_shift_deg, //coef//Vabs0, //coef//Rz, //coef//P_t, …

    String/Path values (e.g. ``path``) are intentionally excluded — they are
    persisted as HDF5 attributes of the parent group, not datasets.
    ``pid``/``date`` are also attributes in the new layout.
    """
    if coef is None:
        coef = {}
    elif "Rz" not in coef and ("Ag" in coef or "Ah" in coef):
        coef = {**coef, "Rz": np.eye(3)}

    return {
        **{
            f"//coef//{ch_u}//{m}": coef[f"{m}{ch}"]
            for ch, ch_u in (("h", "H"), ("g", "G"))
            for m in ("A", "C")
            if f"{m}{ch}" in coef
        },
        **(
            {"//coef//H//azimuth_shift_deg": coef["azimuth_shift_deg"]} if "azimuth_shift_deg" in coef else {}
        ),
        **({"//coef//Vabs0": coef["kVabs"]} if "kVabs" in coef else {}),
        **_max_incl_ds(coef),
        **{
            f"//coef//{k}": p
            for k, p in coef.items()
            if k not in _RENAMED_OR_SKIP and isinstance(p, np.ndarray) and not isinstance(p, (str, Path))
        },
    }


def save_coefs_to_nc(
    nc_path: Path,
    tbl: str,
    coefs: Mapping[str, Any],
    pcid: str | None = None,
    dates: Any = None,
) -> None:
    """Write *coefs* dict into ``/{tbl}/coef/`` group of a NetCDF4 file.

    Builds the flat ``//coef//`` dict via :func:`_coefs_to_h5_dict`, then
    delegates the HDF5 write to :func:`h5inclinometer_coef.h5copy_coef`
    (handles shape mismatch→delete+recreate, NaN masking,
    ``timestamp`` attributes, and ``True``→ISO-date in *dates*).

    String/Path coefs (e.g. ``path``) and ``date``/``pid`` are persisted as
    HDF5 attributes of the ``/{tbl}/coef`` group, not datasets.  ``path``
    is write-only for external inspection and never read back.

    :param nc_path: Path to ``.raw.nc`` file (created if missing).
    :param tbl: Table group name (e.g. ``"incl_01"``).
    :param coefs: Raw coefs dict (output of :func:`get_coefs`).
    :param pcid: Probe Column ID (written as ``//coef//pid`` attribute).
    :param dates: If truthy, numeric datasets get ``timestamp`` attr.

    Legacy 6-elem ``kVabs`` is split to canonical form first
    (:func:`split_kvabs_threshold`); ``kVabs_switch_to_linear`` persists as a
    1-elem dataset, ``calc_version`` as a group attribute.
    """
    policy.io().require_nc("saving coefs to NC/HDF5")
    from tcm import h5inclinometer_coef as _h5coef

    coefs = split_kvabs_threshold(coefs)
    h5_dict = _coefs_to_h5_dict(coefs, pcid=pcid, date=None)
    lf.debug("Saving coefs to {}: tbl={}, keys={}", nc_path, tbl, list(h5_dict))

    # Translate dates dict keys from short names ("Ag") to h5copy_coef's
    # rel_path ("//coef//G//A") so its suffix lookup matches.  Coefs without
    # an explicit date default to True (→ current ISO date via h5copy_coef).
    # Exclude path (string attribute) from change tracking.
    if isinstance(dates, dict):
        dates = {_COEF_SHORT_TO_H5.get(k, f"//coef//{k}"): v for k, v in dates.items() if k != "path"}
        dates |= {p: True for p in h5_dict if p not in dates}

    with _h5py.File(nc_path, "a") as h5f:
        _h5coef.h5copy_coef(None, h5f, tbl, dict_matrices=h5_dict, dates=dates)
        coef_grp = h5f.require_group(f"{tbl}/coef")
        # Clean old string datasets (now attributes)
        for legacy in ("date", "pid", "path"):
            if legacy in coef_grp and isinstance(coef_grp[legacy], _h5py.Dataset):
                del coef_grp[legacy]
        # Persist string coefs as attributes of the coef group (generalized)
        for k, v in (coefs or {}).items():
            if isinstance(v, (str, Path)) and k != "dates":
                coef_grp.attrs[k] = str(v)
        if pcid:
            coef_grp.attrs["pid"] = str(pcid)
        # Date attribute: prefer coefs["date"], else now
        if date_str := coefs.get("date"):
            coef_grp.attrs["date"] = str(date_str)
        elif "date" not in coef_grp.attrs:
            coef_grp.attrs["date"] = datetime.now().replace(microsecond=0).isoformat()

    lf.info("Coefs saved to {}//{}: {} datasets", nc_path, tbl, len(h5_dict))


def _read_coefs_from_coef_group(coef_grp: _h5py.Group) -> dict[str, Any]:
    """Walk ``/{tbl}/coef/`` HDF5 group and return coefs dict (without ``date``).

    Shared traversal for :func:`load_coefs_from_nc` (NC4 files) and
    :func:`tcm.incl_calc.coefs.load_coefs` (``.h5`` files).
    Both use identical h5py group structure written by
    :func:`tcm.h5inclinometer_coef.h5copy_coef`.

    Name mapping:
    - ``G/A`` → ``Ag``, ``G/C`` → ``Cg``, ``H/A`` → ``Ah``, ``H/C`` → ``Ch``
    - ``H/azimuth_shift_deg`` → ``azimuth_shift_deg``
    - ``Vabs0`` → ``kVabs``

    :param coef_grp: h5py Group at ``/{tbl}/coef/``.
    :return: coefs dict with ``dates`` sub-dict but **no** ``date`` key
        (date resolution differs between NC and HDF5 callers). Scalar
        ``calc_version`` is decoded from the group attribute; legacy 6-elem
        ``kVabs`` is split via :func:`split_kvabs_threshold`.
    """
    coefs_dict: dict[str, Any] = {"dates": {}}
    for name_l1, item_l1 in coef_grp.items():
        if isinstance(item_l1, _h5py.Group):
            for name_l2, item_l2 in item_l1.items():
                if not isinstance(item_l2, _h5py.Dataset):
                    continue
                coef_key = f"{name_l2}{name_l1.lower()}" if name_l2[-1:].isupper() else name_l2
                coefs_dict[coef_key] = _decode_scalar(item_l2[()])
                if "timestamp" in item_l2.attrs:
                    coefs_dict["dates"][coef_key] = str(item_l2.attrs["timestamp"])
        elif isinstance(item_l1, _h5py.Dataset):
            if name_l1 == "pid":
                continue
            coef_key = "kVabs" if name_l1 == "Vabs0" else name_l1
            coefs_dict[coef_key] = _decode_scalar(item_l1[()])
            if "timestamp" in item_l1.attrs:
                coefs_dict["dates"][coef_key] = str(item_l1.attrs["timestamp"])
    for k in _SCALAR_COEF_ATTRS:  # strings persist as attrs, never datasets
        if k in coef_grp.attrs:
            coefs_dict[k] = _decode_scalar(coef_grp.attrs[k])
    # IO normalization: foreign/legacy writers store flat bias vectors as
    # column datasets (``Cg`` as ``(3, 1)``) — ravel the declared-flat leaves
    # so downstream consumers never see ``[[x], [y], [z]]``.
    flat_keys = {
        k
        for k, v in config.coef_defaults().items()
        if isinstance(v, list) and v and not isinstance(v[0], (list, dict))
    }
    for key in flat_keys & coefs_dict.keys():
        if (arr := np.asarray(coefs_dict[key])).ndim > 1:
            lf.debug("Coef {} stored as {} — ravelled to flat vector", key, arr.shape)
            coefs_dict[key] = arr.ravel()
    return split_kvabs_threshold(coefs_dict)


def _coef_group_path(h5f: _h5py.File, tbl: str) -> str | None:
    """``/{tbl}/coef`` path, falling back to the pcid-form twin group.

    Raw NC files carry the table form (``incl01``); processed/shared NC files
    group datasets by pcid (``i01``) — the same probe under both spellings.
    Only the requested probe's twin forms are tried (never another probe's
    sole group).
    """
    candidates = [
        tbl,
        f"i{tbl[4:]}" if tbl.startswith("incl") else f"incl{tbl[1:]}" if tbl.startswith("i") else tbl,
    ]
    return next((path for name in candidates if (path := f"{name}/coef") in h5f), None)


def load_coefs_from_nc(nc_path: Path, tbl: str) -> dict[str, Any] | None:
    """Load coefs from ``/{tbl}/coef/`` group of a NetCDF4 file.

    Reverse of :func:`save_coefs_to_nc`.  The group may carry the pcid twin
    spelling instead (``i01`` for ``incl01`` — processed/shared NC files);
    :func:`_coef_group_path` resolves either form for the requested probe.
    Reads the HDF5 group structure written by the writer and returns a dict
    compatible with :func:`tcm.incl_calc.coefs.get_coefs` output format::

        {"Ag": ..., "Cg": ..., "Ah": ..., "Ch": ..., "kVabs": ...,
         "azimuth_shift_deg": ..., "dates": {...}, "date": ...}

    Delegates group traversal to :func:`_read_coefs_from_coef_group`.
    String attributes (e.g. ``path``) are intentionally **not** loaded
    (write-only for external inspection).

    :param nc_path: Path to ``.raw.nc`` file.
    :param tbl: Table group name (e.g. ``"incl_01"``).
    :return: Coefs dict or ``None`` if file/table missing.
    """
    policy.io().require_nc("loading coefs from NC/HDF5")
    nc_path = Path(nc_path)
    if not nc_path.exists():
        lf.debug("NC file not found: {}", nc_path)
        return None

    with _h5py.File(nc_path, "r") as h5f:
        if (coef_path := _coef_group_path(h5f, tbl)) is None:
            lf.debug("Coef group not found for {} in {}", tbl, nc_path)
            return None
        if coef_path != f"{tbl}/coef":
            lf.debug("Coef group for {} resolved as {} in {}", tbl, coef_path, nc_path)

        coefs_dict = _read_coefs_from_coef_group(h5f[coef_path])

        # Date resolution delegated to shared binary_processor
        try:
            from meta_finder.binary_processor import extract_coef_date_from_binary as _ecdb

            _d = _ecdb(nc_path, tbl)
            if _d:
                coefs_dict["date"] = _d
            elif "date" in h5f[coef_path].attrs:
                coefs_dict["date"] = str(h5f[coef_path].attrs["date"])
            elif "date" in h5f[coef_path] and isinstance(h5f[coef_path]["date"], _h5py.Dataset):
                raw = h5f[coef_path]["date"][()]
                coefs_dict["date"] = raw.decode() if isinstance(raw, bytes) else str(raw)
        except Exception:
            if "date" in h5f[coef_path].attrs:
                coefs_dict["date"] = str(h5f[coef_path].attrs["date"])
        # path attribute is write-only, do not load

    lf.debug("Loaded coefs from {}: keys={}", nc_path, list(coefs_dict))
    return coefs_dict


# ---------------------------------------------------------------------------
# Coefs preparation
# ---------------------------------------------------------------------------


def _accel_samples(
    ds_raw: xr.Dataset, time_ranges: Sequence[str | None] | None
) -> tuple[np.ndarray, xr.Dataset] | None:
    """``(Ax,Ay,Az)`` samples inside *time_ranges* + their selection, else ``None``."""
    if not time_ranges:
        return None
    ds_sel = filters_xr.apply_load_time_ranges(ds_raw, time_ranges)
    if ds_sel.sizes.get("time", 0) == 0:
        return None
    return np.stack([ds_sel[v].values for v in ("Ax", "Ay", "Az")]), ds_sel


def accel_mean_from_data(ds_raw: xr.Dataset, time_ranges: Sequence[str | None] | None) -> np.ndarray | None:
    """Per-channel ``[Ax, Ay, Az]`` means (raw units) over *time_ranges*.

    The mean vector the GUI writes into ``corrections.zeroing.g0xyz`` when the
    plumb window is set — same selection as :func:`coef_zeroing_rotation_from_data`.
    ``None`` when the window holds no samples.
    """
    if (samples := _accel_samples(ds_raw, time_ranges)) is None:
        return None
    return np.nanmean(samples[0], axis=1)


def coef_zeroing_rotation_from_data(
    ds_raw: xr.Dataset,
    time_ranges: list | None = None,
    Ag: np.ndarray | None = None,
    Cg: np.ndarray | None = None,
) -> np.ndarray | None:
    """Compute zeroing rotation matrix from raw data within *time_ranges*.

    xr-native replacement.

    :return: 3×3 rotation matrix or ``None`` when time range has no data.
    """
    if not time_ranges:
        return None

    if (samples := _accel_samples(ds_raw, time_ranges)) is None:
        lf.warning(
            "Zeroing data -> no-op: time_ranges_zeroing {} – {} not in current data range",
            *pd.to_datetime(time_ranges, utc=True, format="ISO8601")[[0, -1]],
        )
        return None

    a_raw, ds_sel = samples
    R, incl, spread = orientation.zeroing_rotation(a_raw, orientation.SensorCalibration(Cg, Ag))
    lf.info(
        "Zeroing tilt in interval {} – {} ({:d} points, mean tilt={:.3g}°, angular spread σ={:.3g}°): R={}",
        *ds_sel["time"].values[[0, -1]],
        ds_sel.sizes["time"],
        incl,
        spread,
        calibrate.coef2str(R)[0],
    )
    return R


def coef_azimuth_from_data(
    ds_raw: xr.Dataset,
    time_ranges: list | None = None,
    Ah: np.ndarray | None = None,
    Ch: np.ndarray | None = None,
    Ag: np.ndarray | None = None,
    Cg: np.ndarray | None = None,
) -> float | None:
    """Compute magnetic North azimuth shift (degrees) from raw data within *time_ranges*.

    Uses :func:`orientation.azimuth_shift` — calibrated unit vectors only,
    no velocity/magnitude (``kVabs``) dependency.

    :param Ah, Ch: magnetometer calibration (A matrix, C bias vector).
    :param Ag, Cg: accelerometer calibration (for the horizontal plane reference).
    :return: degrees or ``None`` when time range has no data.
    """
    if not time_ranges:
        return None

    ds_sel = filters_xr.apply_load_time_ranges(ds_raw, time_ranges)
    if ds_sel.sizes.get("time", 0) == 0:
        lf.warning(
            "Zeroing data -> no-op: time_ranges_zeroing {} – {} not in current data range",
            *pd.to_datetime(time_ranges, utc=True, format="ISO8601")[[0, -1]],
        )
        return None

    a_raw = np.stack([ds_sel[v].values for v in ("Ax", "Ay", "Az")])
    m_raw = np.stack([ds_sel[v].values for v in ("Mx", "My", "Mz")])
    shift = orientation.azimuth_shift(
        m_raw,
        orientation.SensorCalibration(Ch, Ah),
        a_raw,
        orientation.SensorCalibration(Cg, Ag),
    )
    lf.info(
        "Zeroing azimuth in interval {} – {} ({:d} points): azimuth shift={:.3g}°",
        *ds_sel["time"].values[[0, -1]],
        ds_sel.sizes["time"],
        shift,
    )
    return shift


def get_coef_zeroing_matrix(Rz=None, g0xyz=None, Ag=None, Cg=None, **kwargs):
    """
    Returns rotation matrix based on g0xyz (not uses input Rz) and corresponding message if g0xyz is not None,
    Else returns Rz (if Rz != np.eye(3) else None) and empty msg

    :param Rz: rotation
    :param g0xyz: (mean) accelerometer raw data vector at zero tilt
    :param Ag: _description_
    :param Cg: _description_
    :return: R, msg: rotation matrix and message
    """
    if g0xyz is not None:
        zenith = orientation.to_unit_vector(
            np.asarray(g0xyz, dtype=np.float64).reshape(3, 1),
            calibration=orientation.SensorCalibration(Cg, Ag),
        )
        Rz = orientation.rotate(zenith, np.array([0.0, 0.0, 1.0]))
        # old: Rz = coef_zeroing_rotation(g0xyz[:, None], np.float64(Ag), Cg)
        msg_rotated = "with new rotation to user defined zero point (g0xyz) "
    elif Rz is not None and (Rz != np.eye(3)).any():
        msg_rotated = ""
    else:
        Rz, msg_rotated = None, ""
    return Rz, msg_rotated


def resolve_prepared_coefs(
    cfg: Mapping[str, Any],
    pcid: str,
    ds_raw: xr.Dataset,
    *,
    coefs_from_file: dict | None = None,
    corrections: Mapping[str, Any] | None = None,
) -> tuple[dict, np.ndarray | None, dict, str]:
    """Resolve and prepare coefficients for one probe (shared by Run and paging).

    With a data-file layer (``coefs_from_file``, e.g. a raw-NC coef group)
    the precedence is schema defaults < file layer < run-config leaves that
    differ from their defaults — a user edit in the run YAML (sheet value,
    instant-calibrate ``Rz``, …) always wins over the embedded copy, while
    untouched leaves keep the calibrated file values.  Without a file layer
    resolution delegates to ``get_coefs_from_cfg`` (explicit
    ``coefficients.path`` document + overrides).  ``corrections`` defaults
    to ``coefficients.corrections``.  Returns
    ``(coefs_merged, coef_zeroing_matrix, dates, msg)``.
    """
    from tcm.incl_calc.coefs import get_coefs_from_cfg

    prepare = dict(select_path(cfg, "coefficients") or {})
    if coefs_from_file:
        defaults = config.coef_defaults()
        flat = config.flatten_prepare(prepare)
        # Only leaves the user actually moved off their schema default count
        # as overrides — a typed config carries every leaf, defaults included.
        ovr = {
            k: v
            for k, v in flat.items()
            if k not in ("path", "date", "dates")
            and v is not None
            and not coefs_value_equal(v, defaults.get(k))
        }
        to_array = lambda v: np.asarray(v, dtype=np.float64) if isinstance(v, list) else v
        coefs = {k: to_array(v) for k, v in defaults.items() if k not in ("path", "dates", "date")}
        coefs.update({k: v for k, v in coefs_from_file.items() if v is not None and k not in ("dates",)})
        coefs.update({k: to_array(v) for k, v in ovr.items()})
        if "Rz" in ovr:
            coefs.pop("g0xyz", None)  # explicit Rz beats a file-sourced g0xyz recompute
        ovr_dates = dict(flat.get("dates") or {})
        merged_dates = {**(coefs_from_file.get("dates") or {}), **{k: v for k, v in ovr_dates.items() if v}}
        if merged_dates:
            coefs["dates"] = merged_dates
        if coefs_from_file.get("date") and not coefs.get("date"):
            coefs["date"] = coefs_from_file["date"]
    else:
        coefs = get_coefs_from_cfg(prepare, pcid)
    if corrections is None:
        corrections = prepare.get("corrections") or {}
    return prepare_coefs(coefs, ds_raw, **config.correction_kwargs(corrections))


def prepare_coefs(
    coefs: dict,
    ds_raw: xr.Dataset,
    *,
    g0xyz: list | None = None,
    time_ranges_zeroing: list | None = None,
    time_ranges_azimuth: list | None = None,
    azimuth_add: float | None = None,
    coordinates: tuple | None = None,
    data_date: datetime | None = None,
) -> tuple[dict, np.ndarray | None, dict, str]:
    """Prepare coefficients: apply zeroing rotation and azimuth correction.

    xr-native replacement.

    :param coefs: Raw coefficients dict from :func:`get_coefs`.
    :param ds_raw: Raw inclinometer Dataset (needs Ax, Ay, Az, Mx, My, Mz columns).
    :param g0xyz: Raw accelerometer vector at zero tilt (``coefficients.corrections.g0xyz``) —
        overrides ``Rz`` with a computed rotation; takes precedence over a
        g0xyz found inside *coefs* (file-sourced).
    :param time_ranges_zeroing: Time ranges for **tilt** zeroing (``Rz`` rotation).
    :param time_ranges_azimuth: Time ranges for **azimuth** zeroing
        (``azimuth_shift_deg`` from mag+accel unit vectors via
        :func:`orientation.azimuth_shift`).  Independent of *time_ranges_zeroing*.
    :param azimuth_add: Additional manual azimuth offset (degrees).
    :param coordinates: ``(lat, lon)`` for magnetic declination correction.
    :param data_date: Data timestamp for declination lookup.
    :return: ``(coefs_merged, coef_zeroing_matrix, dates, msg)``.
    """
    from tcm.incl_calc.coefs import get_coef_azimuth_shift

    coefs_new: dict = {}
    msg_oneshot = ""
    if "azimuth_shift_deg" in coefs:
        coefs_new["azimuth_shift_deg"] = get_coef_azimuth_shift(
            azimuth_add,
            coordinates,
            coefs.get("azimuth_shift_deg", 0),
            data_date,
        )
        if (azimuth_add or coordinates) and not time_ranges_azimuth:
            msg_oneshot = "with manual azimuth adjustment (azimuth_add/coordinates) "

    msg_zeroed = ""
    if time_ranges_zeroing:
        rotation_coef = coef_zeroing_rotation_from_data(
            ds_raw,
            time_ranges=time_ranges_zeroing,
            Ag=coefs["Ag"],
            Cg=coefs["Cg"],
        )
        if rotation_coef is None:
            lf.debug("time_ranges_zeroing not in current data range")
        else:
            coefs_new["Rz"] = rotation_coef
            msg_zeroed += "with new tilt rotation from time_ranges_zeroing "

    if time_ranges_azimuth:
        azimuth = coef_azimuth_from_data(
            ds_raw,
            time_ranges=time_ranges_azimuth,
            Ah=coefs["Ah"],
            Ch=coefs["Ch"],
            Ag=coefs["Ag"],
            Cg=coefs["Cg"],
        )
        if azimuth is not None:
            coefs_new["azimuth_shift_deg"] = get_coef_azimuth_shift(
                azimuth_add,
                coordinates,
                azimuth,
                data_date,
            )
            msg_zeroed += "with new azimuth from time_ranges_azimuth "

    if g0xyz is not None:  # config-sourced g0xyz wins over file-sourced
        coefs = {**coefs, "g0xyz": g0xyz}
    elif coefs.get("Rz") is not None:
        # An explicit Rz (file or override) beats a file-sourced g0xyz
        # recompute — instant calibrate stores the matrix, not its source.
        coefs = {k: v for k, v in coefs.items() if k != "g0xyz"}
    coef_zeroing_matrix, msg_rotated = get_coef_zeroing_matrix(**coefs)
    if coef_zeroing_matrix is not None:
        coefs_new["Rz"] = coef_zeroing_matrix

    dates = coefs.get("dates", {})
    for k, v in coefs_new.items():
        if coefs_value_equal(coefs.get(k), v):
            continue
        dates[k] = True

    return {**coefs, **coefs_new}, coef_zeroing_matrix, dates, msg_zeroed + msg_rotated + msg_oneshot
