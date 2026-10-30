"""Unit tests for the shared binary timestamp converter."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from meta_finder.binary_processor.timestamps import to_datetime_str

_LOCAL = datetime(2024, 6, 13, 12, 0)
_LOCAL_SEC = (_LOCAL - datetime(1970, 1, 1)).total_seconds()
_UTC_TEXT = datetime.fromtimestamp(_LOCAL_SEC, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
_LOCAL_ISO_TEXT = _LOCAL.strftime("%Y-%m-%d %H:%M:%S")


@pytest.mark.parametrize(
    "value, attrs, expected, comment",
    [
        pytest.param(
            int((_LOCAL - datetime(1970, 1, 1)).total_seconds() * 1e9),
            {"index_kind": "datetime64[ns]"},
            _UTC_TEXT,
            "explicit ns index_kind uses the historical ns rule with UTC basis",
            id="ns-index-kind",
        ),
        pytest.param(
            int((_LOCAL - datetime(1970, 1, 1)).total_seconds() * 1e6),
            {},
            _UTC_TEXT,
            "15-16 digit values use the historical microsecond rule with UTC basis",
            id="microsecond-magnitude",
        ),
        pytest.param(
            int((_LOCAL - datetime(1970, 1, 1)).total_seconds() * 1e3),
            {},
            _UTC_TEXT,
            "11-13 digit values use the historical millisecond rule with UTC basis",
            id="millisecond-magnitude",
        ),
        pytest.param(
            int((_LOCAL - datetime(1970, 1, 1)).total_seconds()),
            {},
            _UTC_TEXT,
            "smaller values use the historical seconds rule with UTC basis",
            id="second-magnitude",
        ),
        pytest.param(
            np.datetime64("2024-06-13T12:00:00"),
            {},
            _LOCAL_ISO_TEXT,
            "datetime64 values format directly without magnitude guessing",
            id="datetime64",
        ),
    ],
)
def test_legacy_numeric_rules(value, attrs, expected, comment):
    """Legacy HDF5 timestamps keep their historical conversions with UTC basis."""
    assert to_datetime_str(value, attrs=attrs) == expected, f"{comment}: {value!r}"


def test_cf_seconds_use_utc_wall_clock():
    """CF seconds convert against their origin with the TCM UTC basis."""
    moment = datetime(2024, 6, 13, 12, 0, tzinfo=timezone.utc)
    seconds = (moment - datetime(1970, 1, 1, tzinfo=timezone.utc)).total_seconds()
    comment = "CF seconds since the epoch must use UTC, not local time"

    assert (
        to_datetime_str(seconds, attrs={"units": b"seconds since 1970-01-01 00:00:00"}, basis="utc")
        == "2024-06-13 12:00:00"
    ), f"{comment}: {seconds!r}"


def test_matlab_serial_dates_validate():
    """MATLAB serial dates pass through the legacy validator and formatter."""
    serial = _LOCAL.toordinal() + 366 + 0.5
    comment = "MATLAB serial input must produce the same validated wall-clock date"

    assert to_datetime_str(serial, matlab=True) == _LOCAL_ISO_TEXT, f"{comment}: {serial!r}"


def test_unparseable_values_return_none():
    """Unknown timestamp shapes return None instead of echoing raw input."""
    assert to_datetime_str(object()) is None, "unparseable values must return None"
