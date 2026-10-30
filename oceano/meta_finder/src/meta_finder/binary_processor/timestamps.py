"""Timestamp conversion for binary metadata.

Legacy numeric HDF5/MAT values use the historical magnitude rules with the UTC
wall-clock basis: values without an explicit zone are treated as UTC, matching
NC CF values and device metadata. Historical helper names remain available for
existing callers; new code should use :func:`to_datetime_str`.
"""

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

_CF_SCALES = (
    ("millisec", "milliseconds"),
    ("microsec", "microseconds"),
    ("millisecond", "milliseconds"),
    ("microsecond", "microseconds"),
    ("ms", "milliseconds"),
    ("us", "microseconds"),
    ("µs", "microseconds"),
    ("day", "days"),
    ("hour", "hours"),
    ("minute", "minutes"),
    ("second", "seconds"),
)


def _decode_text(value: Any) -> Any:
    """Decode HDF5 byte scalars while leaving numeric values unchanged."""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray) and value.dtype.kind in {"S", "U"}:
        return [_decode_text(item) for item in value.tolist()]
    return value


def _index_kind(attrs: Any) -> Optional[str]:
    """Extract PyTables/HDF5 ``index_kind`` from attrs-like objects or dicts."""
    if attrs is None:
        return None
    kind = None
    if hasattr(attrs, "get"):
        try:
            kind = attrs.get("index_kind")
        except Exception:
            kind = None
    elif hasattr(attrs, "index_kind"):
        kind = getattr(attrs, "index_kind")
    elif isinstance(attrs, Mapping):
        kind = attrs.get("index_kind")
    decoded = _decode_text(kind)
    return str(decoded) if decoded is not None else None


def _is_cf_units(units: Any) -> bool:
    return isinstance(units, str) and "since" in units.lower()


def _parse_cf_origin(units: Any) -> datetime:
    """Parse the origin of CF ``"<unit> since <date>"`` units as UTC-naive."""
    text = _decode_text(units)
    part = str(text).lower().split("since", 1)[-1].strip()
    for tz_word in ("utc", "gmt", "z"):
        part = part.replace(tz_word, "").strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(part, fmt)
        except ValueError:
            continue
    try:
        import pandas as pd

        return pd.to_datetime(part).to_pydatetime()
    except Exception:
        return datetime(1970, 1, 1)


def _cf_delta(value: float, units: Any) -> timedelta:
    prefix = str(_decode_text(units)).lower().split()[0]
    for token, scale in _CF_SCALES:
        if prefix == token or prefix.startswith(token):
            return timedelta(**{scale: float(value)})
    return timedelta(seconds=float(value))


def _format_wall_clock(moment: datetime, basis: str) -> str:
    """Format naive/aware datetimes as ``YYYY-MM-DD HH:MM:SS`` wall clock."""
    if basis == "utc":
        aware = moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)
        return aware.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    return moment.strftime("%Y-%m-%d %H:%M:%S")


def to_datetime_str(
    value: Any, *, attrs: Any = None, cf_units: Any = None, basis: str = "utc", matlab: bool = False
) -> Optional[str]:
    """Convert one timestamp value to ``YYYY-MM-DD HH:MM:SS`` wall-clock text.

    ``datetime64`` values and ISO strings are formatted directly; MATLAB serial
    dates use *matlab*; CF values use UTC; legacy numeric values use UTC and
    the historical magnitude thresholds. Naive inputs are treated as UTC;
    aware inputs convert to UTC. Returns ``None`` when conversion is
    impossible rather than echoing uninterpretable values.
    """
    attrs = attrs or {}
    if isinstance(value, np.datetime64) or (
        hasattr(value, "dtype") and np.issubdtype(getattr(value, "dtype"), np.datetime64)
    ):
        try:
            if (text := str(np.datetime64(value, "s"))) == "NaT":
                return None
            return text.replace("T", " ")
        except Exception:
            return None
    value = _decode_text(value)
    if isinstance(value, str):
        try:
            return _format_wall_clock(datetime.fromisoformat(value.replace("T", " ")), basis)
        except ValueError:
            return value.strip() or None
    if matlab:
        try:
            moment = _convert_matlab_serial_date(float(value))
        except Exception:
            return None
        return _validate_and_format_date(moment, Path("."), "", "matlab") or moment.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    units = cf_units
    if units is None:
        try:
            units = attrs.get("units") if hasattr(attrs, "get") else attrs["units"]
        except Exception:
            units = None
    units = _decode_text(units)
    if _is_cf_units(units):
        try:
            return _format_wall_clock(_parse_cf_origin(units) + _cf_delta(float(value), units), "utc")
        except Exception:
            pass
    kind = _index_kind(attrs)
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        try:
            if kind and "ns" in kind:
                return _convert_nanosecond_timestamp(value)
            return _convert_numeric_timestamp_fallback(value)
        except Exception:
            return None
    return None


def _convert_timestamps(
    time_values: Sequence[Any], table_attrs: Any, start_idx: int = 0, end_idx: Optional[int] = None
) -> tuple[str, str]:
    """Convert first/last timestamp values using legacy single-value rules."""
    if not len(time_values):
        return ("", "")
    end_idx = len(time_values) - 1 if end_idx is None else end_idx
    if end_idx < 0:
        end_idx += len(time_values)
    start_time = _convert_single_timestamp(time_values[start_idx], table_attrs)
    end_time = _convert_single_timestamp(time_values[end_idx], table_attrs)
    return start_time, end_time


def _convert_single_timestamp(value: Any, table_attrs: Any) -> str:
    """Convert one PyTables/HDF5 timestamp with legacy magnitude fallback."""
    if hasattr(value, "dtype") and np.issubdtype(value.dtype, np.datetime64):
        logger.debug("converting %s dtype %s, with table_attrs: %s", value.dtype, value, table_attrs)
        return _convert_numpy_datetime(value)
    kind = _index_kind(table_attrs)
    if kind and kind in ("datetime64[ns]", "datetime64"):
        logger.debug(
            "converting %s dtype %s, with index_kind: %s", getattr(value, "dtype", type(value)), value, kind
        )
        return _convert_nanosecond_timestamp(value)
    if isinstance(value, (int, float, np.int64)) and value > 0:
        logger.debug("converting %s type %s", type(value), value)
        return _convert_numeric_timestamp_fallback(value)
    return str(value).replace("T", " ")


def _convert_numeric_timestamp_fallback(value: Any) -> str:
    """Convert legacy numeric timestamps by historical magnitude thresholds (UTC basis)."""
    try:
        if hasattr(value, "item"):
            value = value.item()
        timestamp = (
            value / 1e9
            if value >= 1e17
            else value / 1e6
            if value >= 1e14
            else value / 1e3
            if value >= 1e11
            else value
        )
        return datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, OSError, OverflowError) as exc:
        logger.warning("Error converting numeric timestamp %s: %s", value, exc)
        return str(value)


def _convert_nanosecond_timestamp(value: Any) -> str:
    """Convert nanosecond timestamps using the historical magnitude rule (UTC basis)."""
    try:
        return datetime.fromtimestamp(float(value) / 1e9, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, OSError, OverflowError) as exc:
        logger.warning("Error converting nanosecond timestamp %s: %s", value, exc)
        return str(value)


def _convert_numpy_datetime(value: Any, units: str = "s") -> str:
    """Convert numpy ``datetime64`` values to wall-clock text."""
    try:
        return str(np.datetime64(value, units)).replace("T", " ")
    except Exception as exc:
        logger.warning("Error converting numpy datetime %s: %s", value, exc)
        return str(value)


def _convert_matlab_serial_date(matlab_datenum: Any) -> datetime:
    day = datetime.fromordinal(int(matlab_datenum))
    return day + timedelta(days=float(matlab_datenum) % 1) - timedelta(days=366)


def _validate_and_format_date(
    dt: datetime, h5_file_path: Path, dev_group_name: str, source_description: str
) -> Optional[str]:
    """Format *dt* when it is in the supported 2010-present coefficient range."""
    current_year = datetime.now().year
    if dt.year < 2010 or dt.year > current_year:
        logger.warning(
            "Extracted coef date from %s %s in %s/%s is outside the reasonable range (2010 to %s). Date year: %s",
            source_description,
            dt.strftime("%Y-%m-%d %H:%M:%S"),
            h5_file_path,
            dev_group_name,
            current_year,
            dt.year,
        )
        return None
    return dt.strftime("%Y-%m-%d %H:%M:%S")
