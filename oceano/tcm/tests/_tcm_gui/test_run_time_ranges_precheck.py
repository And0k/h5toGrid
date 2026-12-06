"""Run-gate pre-check: edited ``time_ranges`` vs edge-derived range (``app/run.py``).

Only newly generated configs carry ``_edge_time_range``; the Run gate aborts when
the edited window misses it, without re-reading the source file.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tcm_gui.app.run import _first_disjoint_time_ranges, _time_ranges_overlap

_EDGE = ["2026-01-01 00:30:00", "2026-01-01 02:00:00"]


@pytest.mark.parametrize(
    ("edited", "edge", "expected", "description"),
    [
        (
            ["2026-01-01 00:00:00", "2026-01-01 01:00:00"],
            _EDGE,
            True,
            "partial overlap",
        ),
        (
            ["2025-01-01 00:00:00", "2025-01-01 01:00:00"],
            _EDGE,
            False,
            "entirely before edge range",
        ),
        (
            ["2027-01-01 00:00:00", "2027-01-01 01:00:00"],
            _EDGE,
            False,
            "entirely after edge range",
        ),
        (["", "", ""], _EDGE, True, "cleared range imposes no constraint"),
        (
            ["2026-01-01 00:00:00", ""],
            _EDGE,
            True,
            "open end overlaps",
        ),
        (
            ["", "2026-01-01 01:00:00"],
            _EDGE,
            True,
            "open start overlaps",
        ),
        (["2026-01-01 00:00:00"], _EDGE, True, "single value means open end"),
        (
            ["2200-01-01", "2201-01-01"],
            _EDGE,
            False,
            "out-of-ns-range dates still compare",
        ),
    ],
    ids=[
        "overlap",
        "before",
        "after",
        "empty",
        "open_end",
        "open_start",
        "single_value",
        "far_future",
    ],
)
def test_time_ranges_overlap(edited, edge, expected, description):
    assert _time_ranges_overlap(edited, edge) is expected, (
        f"{description}: expected overlap={expected} for edited={edited} edge={edge}"
    )


def _sheet(*, edge: list[str] | None = None, data_edges: list[str] | None = None, cells=None):
    """Minimal page stub for the pre-check (no Tk required)."""
    return SimpleNamespace(
        _edge_time_range=edge,
        _data_time_ranges=data_edges,
        get_time_ranges_cells=lambda: list(cells or []),
    )


class TestFirstDisjointTimeRanges:
    def test_disjoint_returns_stem_and_edge(self):
        pages = {"a@i_01": _sheet(edge=_EDGE, cells=["2025-01-01", "2025-01-02"])}
        assert _first_disjoint_time_ranges(pages, ["a@i_01"]) == ("a@i_01", _EDGE), (
            "disjoint scan-generated range must be reported"
        )

    def test_overlap_returns_none(self):
        pages = {"a@i_01": _sheet(edge=_EDGE, cells=["2026-01-01 01:00:00", "2026-01-01 01:30:00"])}
        assert _first_disjoint_time_ranges(pages, ["a@i_01"]) is None, "overlapping range must pass"

    def test_existing_config_uses_lazy_data_edges(self):
        """Pre-existing configs use the fresh lazy-read file edges, not a scan flag."""
        pages = {"a@i_01": _sheet(data_edges=_EDGE, cells=["2025-01-01", "2025-01-02"])}
        assert _first_disjoint_time_ranges(pages, ["a@i_01"]) == ("a@i_01", _EDGE), (
            "existing configs must be checked against their actual file edges"
        )

    def test_overlap_with_lazy_data_edges_passes(self):
        pages = {"a@i_01": _sheet(data_edges=_EDGE, cells=["2026-01-01 01:00:00", "2026-01-01 01:30:00"])}
        assert _first_disjoint_time_ranges(pages, ["a@i_01"]) is None

    def test_skips_missing_edge_cache(self):
        pages = {"a@i_01": _sheet(cells=["2025-01-01", "2025-01-02"])}
        assert _first_disjoint_time_ranges(pages, ["a@i_01"]) is None, (
            "no cached edge range means no early verdict"
        )
