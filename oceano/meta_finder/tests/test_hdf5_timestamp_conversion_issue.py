"""Regression tests for legacy nanosecond HDF5 timestamp conversion."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from meta_finder.binary_processor import _convert_single_timestamp, _convert_timestamps

_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _utc_seconds(moment: datetime) -> float:
    aware = moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)
    return (aware - _EPOCH_UTC).total_seconds()


_NS_ATTRS = {"index_kind": "datetime64[ns]"}


@pytest.mark.parametrize(
    "epoch_seconds, comment",
    [
        pytest.param(1575968400.20, "first historical example", id="first-ts"),
        pytest.param(1577375999.80, "second historical example", id="second-ts"),
        pytest.param(1577125614.00, "third historical example", id="third-ts"),
        pytest.param(1578352607.00, "fourth historical example", id="fourth-ts"),
    ],
)
def test_nanosecond_timestamps_convert_to_wall_clock(epoch_seconds, comment):
    """Explicit nanosecond index kinds convert without leaking raw numbers."""
    raw = int(epoch_seconds * 1e9)
    expected = datetime.fromtimestamp(epoch_seconds, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    result = _convert_single_timestamp(raw, _NS_ATTRS)

    assert result == expected, f"nanosecond conversion should produce {expected} as per: {comment}"


def test_numpy_datetime64_nanoseconds_format_directly():
    """NumPy ``datetime64[ns]`` values format as their stored wall clock."""
    moment = datetime(2019, 12, 2, 0, 20, 0)
    timestamp = np.datetime64(moment, "ns")

    assert _convert_single_timestamp(timestamp, {}) == moment.strftime("%Y-%m-%d %H:%M:%S"), (
        "datetime64[ns] must format without magnitude guessing"
    )


def test_convert_timestamps_array_uses_nanosecond_attrs():
    """First/last array conversion honors the table's ``index_kind``."""
    moments = [datetime(2019, 12, 2, 0, 20, 0), datetime(2019, 12, 26, 12, 59, 59)]
    values = [int(_utc_seconds(moment) * 1e9) for moment in moments]

    result = _convert_timestamps(values, _NS_ATTRS, 0, -1)

    assert result == tuple(moment.strftime("%Y-%m-%d %H:%M:%S") for moment in moments), (
        f"array conversion should preserve both nanosecond edges, got {result}"
    )
