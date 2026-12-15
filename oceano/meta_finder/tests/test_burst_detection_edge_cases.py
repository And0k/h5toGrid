"""
Test burst detection edge cases to verify fix for zero burst_dt issue.
"""

import pytest
from datetime import datetime
from pathlib import Path, PurePosixPath
import sys

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from meta_finder.data_proc_funcs import _extract_burst_info_from_lines, burst_active_seconds


@pytest.mark.parametrize(
    "span, expected, description",
    [
        (10, 10, "a span inside one burst is fully active"),
        (100, 10, "one full period of a 10/100 s burst is 10 active s"),
        (250, 30, "two periods plus half: 20 active s + 10 s of the next burst"),
        (0, 0, "zero span"),
    ],
)
def test_burst_active_seconds(span, expected, description):
    """Gaps of bursts_t - burst_dt are subtracted from wall spans."""
    assert burst_active_seconds(span, bursts_t=100, burst_dt=10) == expected, description


def test_burst_active_seconds_without_burst_mode():
    assert burst_active_seconds(123.0) == 123.0
    assert burst_active_seconds(123.0, bursts_t=0, burst_dt=10) == 123.0


@pytest.mark.parametrize(
    "lines, averaging_interval, expected_bursts_t, expected_burst_dt, description",
    [
        # Test case 1: Continuous data (no gaps)
        (
            [
                "Time\tValue\n",
                "2016-02-19 14:02:30\t1\n",
                "2016-02-19 14:02:32\t2\n",
                "2016-02-19 14:02:34\t3\n",
            ],
            2,
            "-",
            "-",
            "continuous data with no gaps should return dash for burst values",
        ),
        # Test case 2: Single gap (not enough for burst detection)
        (
            [
                "Time\tValue\n",
                "2016-02-19 14:02:30\t1\n",
                "2016-02-19 14:02:32\t2\n",
                "2016-02-19 14:10:30\t3\n",
                "2016-02-19 14:10:32\t4\n",
            ],
            2,
            "-",
            "-",
            "single gap should return dash for burst values",
        ),
        # Test case 3: Two gaps with valid burst (normal case)
        (
            [
                "Time\tValue\n",
                "2016-02-19 14:02:30\t1\n",  # Start of first burst
                "2016-02-19 14:02:32\t2\n",  # Within first burst (diff: 2s < 4s threshold)
                "2016-02-19 14:02:34\t3\n",  # Within first burst (diff: 2s < 4s threshold)
                "2016-02-19 14:05:30\t4\n",  # End of first burst (diff: 176s > 4s threshold - GAP!)
                "2016-02-19 14:05:32\t5\n",  # Start of second burst (diff: 2s < 4s threshold)
                "2016-02-19 14:05:34\t6\n",  # Within second burst (diff: 2s < 4s threshold)
                "2016-02-19 14:10:30\t7\n",  # End of second burst (diff: 296s > 4s threshold - GAP!)
                "2016-02-19 14:10:32\t8\n",  # Start of third burst (diff: 2s < 4s threshold)
            ],
            2,
            180,  # bursts_t = 14:05:30 - 14:02:30 = 180s (start of burst 2 - start of burst 1)
            4,  # burst_dt = 14:02:34 - 14:02:30 = 4s (duration of first burst)
            "two valid gaps should calculate burst_t and burst_dt correctly",
        ),
        # Test case 4: Adjacent gaps (burst_dt = 0) - the bug case
        (
            [
                "Time\tValue\n",
                "2016-02-19 14:02:30\t1\n",  # Start of first burst
                "2016-02-19 14:05:30\t2\n",  # End of first burst (gap)
                "2016-02-19 14:05:30\t3\n",  # Start of second burst (SAME timestamp as end of first!)
                "2016-02-19 14:10:30\t4\n",  # End of second burst
            ],
            2,
            "-",  # bursts_t should be "-" because burst_dt is 0 (adjacent gaps)
            "-",  # burst_dt should be "-" because gaps are adjacent (0 duration)
            "adjacent gaps with zero burst duration should return dash for both values",
        ),
        # Test case 5: Overlapping gaps (burst_dt negative)
        (
            [
                "Time\tValue\n",
                "2016-02-19 14:02:30\t1\n",  # Start of first burst
                "2016-02-19 14:05:30\t2\n",  # End of first burst
                "2016-02-19 14:05:20\t3\n",  # Start of second burst (BEFORE end of first burst!)
                "2016-02-19 14:10:30\t4\n",  # End of second burst
            ],
            2,
            "-",  # bursts_t should be "-" because burst_dt is negative (overlapping gaps)
            "-",  # burst_dt should be "-" because gaps overlap (negative duration)
            "overlapping gaps should return dash for both values",
        ),
    ],
    ids=[
        "continuous_no_gaps",
        "single_gap_only",
        "valid_two_gaps",
        "adjacent_gaps_zero_duration",
        "overlapping_gaps_negative_duration",
    ],
)
def test_burst_detection_edge_cases(
    lines, averaging_interval, expected_bursts_t, expected_burst_dt, description
):
    """Test burst detection with various edge cases."""
    bursts_t, burst_dt, _span = _extract_burst_info_from_lines(lines, averaging_interval)

    # Verify burst_t
    if expected_bursts_t == "-":
        assert bursts_t == "-", f"{description}: expected bursts_t='-', got bursts_t={bursts_t}"
    else:
        assert bursts_t == expected_bursts_t, (
            f"{description}: expected bursts_t={expected_bursts_t}, got bursts_t={bursts_t}"
        )

    # Verify burst_dt
    if expected_burst_dt == "-":
        assert burst_dt == "-", f"{description}: expected burst_dt='-', got burst_dt={burst_dt}"
    else:
        assert burst_dt == expected_burst_dt, (
            f"{description}: expected burst_dt={expected_burst_dt}, got burst_dt={burst_dt}"
        )


def test_insufficient_lines():
    """Test that insufficient lines returns default values."""
    lines = ["Time\tValue\n", "2016-02-19 14:02:30\t1\n"]
    bursts_t, burst_dt, _span = _extract_burst_info_from_lines(lines, 2)

    assert bursts_t == "-", "Insufficient lines should return '-' for bursts_t"
    assert burst_dt == "-", "Insufficient lines should return '-' for burst_dt"


def test_only_header():
    """Test that only header returns default values."""
    lines = ["Time\tValue\n"]
    bursts_t, burst_dt, _span = _extract_burst_info_from_lines(lines, 2)

    assert bursts_t == "-", "Only header should return '-' for bursts_t"
    assert burst_dt == "-", "Only header should return '-' for burst_dt"


def test_edge_span_repair_replaces_garbage_edges():
    """Edges contradicting the parsed rows are repaired; a truncated-sample end is kept."""
    from datetime import datetime, timedelta

    from meta_finder.data_proc_funcs import _EDGE_SPAN_MARGIN, _repair_edges_with_span

    span = (datetime(2022, 11, 18, 19, 0), datetime(2022, 11, 20, 5, 0))
    m = _EDGE_SPAN_MARGIN
    # Both edges garbage (the real case: 1905 / 2020 edges against 2022 data)
    assert _repair_edges_with_span(datetime(1905, 7, 14), datetime(2020, 7, 16), span) == (
        span[0] - m,
        span[1] + m,
    )
    # Start garbage, end later than the sample: only the start is repaired
    assert _repair_edges_with_span(datetime(1905, 7, 14), datetime(2022, 12, 1), span) == (
        span[0] - m,
        datetime(2022, 12, 1),
    )
    # Both plausible: nothing to repair
    assert _repair_edges_with_span(datetime(2022, 11, 19), datetime(2022, 11, 20), span) is None
    # Margin is respected on classification: an edge just before the span is kept
    assert _repair_edges_with_span(span[0] - timedelta(days=1), span[1], span) is None


def test_burst_reuses_plot_times():
    """Timestamps already parsed by the plot chunk give the same burst info as parsing lines again."""
    from datetime import UTC

    lines = [
        "Time\tValue\n",
        "2016-02-19 14:02:30\t1\n",
        "2016-02-19 14:02:32\t2\n",
        "2016-02-19 14:02:34\t3\n",
        "2016-02-19 14:05:30\t4\n",
        "2016-02-19 14:05:32\t5\n",
        "2016-02-19 14:05:34\t6\n",
        "2016-02-19 14:10:30\t7\n",
        "2016-02-19 14:10:32\t8\n",
    ]
    expected = _extract_burst_info_from_lines(lines, 2)
    times = tuple(
        int(datetime.fromisoformat(line.split("\t")[0]).replace(tzinfo=UTC).timestamp() * 1e9)
        for line in lines[1:]
    )
    got = _extract_burst_info_from_lines(lines[:1], 2, times_ns=times)
    assert got == expected, f"plot timestamps must reproduce the line parse: {got=} != {expected=}"


def test_published_plot_times_are_version_keyed(tmp_path):
    """A published head is reused only for the exact file version that produced it."""
    from meta_finder import data_proc_funcs as dpf

    p = tmp_path / "i.txt"
    p.write_text("x", encoding="utf-8")
    assert dpf.burst_times(p) is None
    dpf.publish_burst_times(p, [1, 2, 3])
    assert dpf.burst_times(p) == (1, 2, 3)
    p.write_text("xy", encoding="utf-8")  # new size ⇒ new version
    assert dpf.burst_times(p) is None, "a changed file version is never reused"


def test_full_span_repair_is_shared_per_file_version(tmp_path, monkeypatch):
    """Scan and plot probes of one file version share a single full inversion scan."""
    from meta_finder import data_proc_funcs as dpf

    p = tmp_path / "i.txt"
    p.write_text("x", encoding="utf-8")
    span = (datetime(2024, 1, 1), datetime(2024, 1, 2), 1, 2)
    calls = []
    monkeypatch.setattr(dpf, "_full_span_scan", lambda *a, **k: calls.append(1) or span)

    assert dpf._full_span_time_minmax(tmp_path, PurePosixPath("i.txt")) == span
    assert dpf.full_span_cached(tmp_path, PurePosixPath("i.txt")) == span, "second probe sees the result"
    assert dpf._full_span_time_minmax(tmp_path, PurePosixPath("i.txt")) == span
    assert len(calls) == 1, "the second probe reuses the first full scan"
    p.write_text("xy", encoding="utf-8")
    assert dpf.full_span_cached(tmp_path, PurePosixPath("i.txt")) is None, "changed version is not cached"
    dpf._full_span_time_minmax(tmp_path, PurePosixPath("i.txt"))
    assert len(calls) == 2, "a changed file version is rescanned"
