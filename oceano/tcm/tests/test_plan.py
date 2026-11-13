"""Shared processing plan: logical stages, write subplan, and tick counts."""

from __future__ import annotations

from datetime import timedelta

import pytest

from tcm import plan
from tcm.states import Stage


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, {"steps": 4, "write": (Stage.WRITE,)}),
        (
            {"text_path": "C:/out", "dt_bins_min_save_text": 0},
            {"steps": 5, "write": (Stage.WRITE,)},
        ),
        (
            {"db_path": "C:/out/all.nc", "dt_bins": [0, 60]},
            {"steps": 5, "write": (Stage.WRITE,)},
        ),
    ],
    ids=["nc-only", "nc-plus-tsv", "nc-plus-tsv-plus-combine"],
)
def test_resolve_stages(overrides, expected, monkeypatch):
    """Derived stages follow the output switches for each configuration."""
    monkeypatch.setattr(plan._constants, "H5_AVAILABLE", True)
    cfg = {
        "program": {"use_h5": "auto"},
        "out": {"dt_bins": [0], "dt_bins_min_save_text": 1, **overrides},
    }

    resolved = plan.resolve(cfg)

    assert len(resolved.tick_stages) == expected["steps"], (
        f"{overrides}: tick stage count mismatch - {resolved.tick_stages!r}"
    )
    assert resolved.logical_stages[-1] == expected["write"][0], (
        f"{overrides}: last logical stage mismatch - {resolved.logical_stages!r}"
    )


def test_plan_off_has_no_write_stage(monkeypatch):
    """When binary output is off and no text path is set, no write stage exists."""
    monkeypatch.setattr(plan._constants, "H5_AVAILABLE", True)
    resolved = plan.resolve({"program": {"use_h5": "off"}, "out": {"dt_bins": [0]}})

    assert resolved.logical_stages == (Stage.LOAD, Stage.COEFS, Stage.PROC), (
        f"write must disappear without any persistence pass - {resolved.logical_stages!r}"
    )
    assert resolved.write_subplan == (), "no output switches must yield an empty write subplan"


def test_write_subplan_filters_unavailable_passes(monkeypatch):
    """Write children mirror the exact output switches (NC, TSV, combine)."""
    monkeypatch.setattr(plan._constants, "H5_AVAILABLE", True)
    resolved = plan.resolve(
        {
            "program": {"use_h5": "auto"},
            "out": {
                "dt_bins": [timedelta(0), timedelta(minutes=1)],
                "dt_bins_min_save_text": timedelta(seconds=30),
                "text_path": "C:/out",
                "db_path": "C:/out/all.nc",
            },
        }
    )

    assert resolved.write_subplan == (Stage.NC, Stage.TSV, Stage.COMBINE), (
        f"write subplan mismatch - {resolved.write_subplan!r}"
    )
    assert resolved.n_tsv_bins == 1, f"only bins at/above min-save export TSV - {resolved.n_tsv_bins}"


@pytest.mark.parametrize(
    ("bins", "dt_min", "n_raw", "proc_subplan"),
    [
        pytest.param(
            [0, 2, 600],
            timedelta(seconds=2),
            1,
            ("filter_nan_out", "binning_raw", "velocity", "pressure"),
            id="one-raw-bin",
        ),
        pytest.param(
            [0, 60, 600],
            timedelta(seconds=10),
            0,
            ("filter_nan_out", "velocity", "pressure"),
            id="no-raw-bin",
        ),
        pytest.param(
            [0, 1, 2],
            timedelta(seconds=2),
            2,
            ("filter_nan_out", "binning_raw", "velocity", "pressure"),
            id="two-raw-bins",
        ),
    ],
)
def test_proc_plan_splits_raw_and_calc_bins(bins, dt_min, n_raw, proc_subplan):
    """Only bins at/below the threshold get a raw-binning row."""
    resolved = plan.resolve(
        {
            "input": {"dt_min_binning_proc": dt_min},
            "out": {"dt_bins": bins},
        }
    )

    assert resolved.n_raw_bins == n_raw, (
        f"{bins} with dt_min={dt_min}: raw bin count mismatch - {resolved.n_raw_bins}"
    )
    assert resolved.n_calc_bins == len(bins), (
        f"{bins}: every output dataset needs a velocity/pressure pass - {resolved.n_calc_bins}"
    )
    assert resolved.proc_subplan == proc_subplan, (
        f"{bins} with dt_min={dt_min}: proc subplan mismatch - {resolved.proc_subplan!r}"
    )


def test_combine_requires_positive_bin(monkeypatch):
    """NoAvg-only runs never plan a combine pass."""
    monkeypatch.setattr(plan._constants, "H5_AVAILABLE", True)
    resolved = plan.resolve(
        {"program": {"use_h5": "auto"}, "out": {"dt_bins": [0], "db_path": "C:/out/all.nc"}}
    )

    assert resolved.has_combine is False, "combine needs at least one positive dt_bins entry"
    assert Stage.COMBINE not in resolved.write_subplan, "combine must not be planned for noAvg"
