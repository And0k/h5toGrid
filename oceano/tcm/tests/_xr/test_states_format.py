"""Formatter and logical-plan contract for the state hierarchy."""

from __future__ import annotations

from datetime import timedelta

import pytest

from tcm.states import (
    HIER,
    THIN,
    Stage,
    canonical_name,
    cap,
    display_name,
    fmt_item,
    logical_plan,
    sub_index,
)


@pytest.mark.parametrize(
    "num, name, total, expected",
    [
        pytest.param(1, "load", 4, f"1/4.{THIN}Load", id="indexed-with-total"),
        pytest.param(2, "time_correction", 3, f"2/3.{THIN}Time correction", id="humanizes-sublevel-name"),
        pytest.param(3, "NC", 3, f"3/3.{THIN}NC", id="keeps-acronym"),
        pytest.param(1, "probe i90", 0, f"1.{THIN}Probe i90", id="omits-unknown-total"),
        pytest.param(1, "load", 1, "Load", id="collapses-single-sibling"),
    ],
)
def test_fmt_item_renders_index_capitalized_name_and_total(num, name, total, expected):
    assert fmt_item(num, name, total) == expected, (
        f"fmt_item({num}, {name!r}, {total}) must use thin space + display label"
    )


@pytest.mark.parametrize(
    ("name", "dt_min", "expected"),
    [
        pytest.param("time_correction", None, "Time correction", id="underscore-to-space"),
        pytest.param("velocity", None, "Velocity", id="no-calc-prefix"),
        pytest.param("pressure", None, "Pressure", id="pressure-label"),
        pytest.param(
            "binning_raw",
            timedelta(seconds=2),
            "Binning raw\u2009\u2264\u20092s",
            id="raw-binning-threshold",
        ),
        pytest.param("binning_raw", None, "Binning raw", id="raw-binning-without-threshold"),
    ],
)
def test_display_name_humanizes_stage_keys(name, dt_min, expected):
    assert display_name(name, dt_min=dt_min) == expected, (
        f"display_name({name!r}, dt_min={dt_min!r}) must render a human label"
    )


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        pytest.param("Time correction", "time_correction", id="space-to-key"),
        pytest.param("Binning raw", "binning_raw", id="binning-raw-to-key"),
        pytest.param("NaN out", "filter_nan_out", id="filter-local-to-key"),
        pytest.param("Velocity", "velocity", id="velocity-key"),
        pytest.param("NC", "NC", id="acronym-preserved-by-caller"),
    ],
)
def test_canonical_name_restores_transport_key(label, expected):
    canonical = label if label.isupper() else canonical_name(label)
    assert canonical == expected, (
        f"{label!r} must map back to its transport key so current and restored rows share one node"
    )


def test_cap_touches_only_the_first_letter():
    assert cap("time_corr") == "Time_corr", "cap must not lowercase the remaining characters"
    assert cap("NC") == "NC", "acronyms must survive capitalization"


@pytest.mark.parametrize(
    "stages, expected",
    [
        pytest.param(
            [Stage.LOAD, Stage.COEFS, Stage.PROC, Stage.NC, Stage.TSV, Stage.NC],
            ["load", "coefs", "proc", "write"],
            id="collapses-persistence-passes",
        ),
        pytest.param(
            [Stage.LOAD, Stage.COEFS, Stage.PROC],
            ["load", "coefs", "proc"],
            id="no-persistence-stage",
        ),
    ],
)
def test_logical_plan_deduplicates_repeated_passes(stages, expected):
    assert logical_plan(stages) == expected, (
        f"NC/TSV must collapse into one write stage: {logical_plan(stages)!r}"
    )


def test_hierarchy_separator_has_no_spaces():
    assert HIER == "\u203a" and " " not in HIER, "single-row hierarchy uses compact ›"


def test_sub_index_follows_write_subplan_order():
    assert [sub_index("write", name) for name in ("NC", "TSV", "combine")] == [1, 2, 3], (
        "write substages must be ordered NC → TSV → combine"
    )
