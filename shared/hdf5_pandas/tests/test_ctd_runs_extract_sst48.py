"""Pytest tests for CTD run extraction on real SST48 data.

Uses data/ctd_sst48_test.h5 (shrunk slice of the cruise HDF5 store: two
logFiles rows, their CTD samples, and navigation around those runs).
"""

from pathlib import Path

import pandas as pd
import pytest

from hdf5_pandas.ctd_calc import CTDrunsExtract

TEST_H5 = Path(__file__).resolve().parent / "data" / "ctd_sst48_test.h5"
TEST_CFG = Path(__file__).resolve().parent / "data" / "CTD_calc-find_runs.ini"


@pytest.fixture(scope="module")
def store():
    st = pd.HDFStore(str(TEST_H5), mode="r")
    yield st
    st.close()


def _extract_for_file(store, file_name, min_samples=500, min_dp=10):
    df_log = store["/CTD_SST_48Mc#1253/logFiles"]
    row = df_log[df_log["fileName"].str.contains(file_name)]
    assert len(row) == 1, f"expected one log row for {file_name}, got {len(row)}"
    qstr = "index>='{}' & index<='{}'".format(row.index[0], row["DateEnd"].iloc[0])
    df_raw = store.select("/CTD_SST_48Mc#1253", where=qstr)
    from hdf5_pandas.ctd_calc import rep2mean

    p = __import__("numpy").abs(rep2mean(df_raw["Pres"].values))
    cfg = {
        "dt_hole_max": pd.Timedelta(minutes=5),
        "dt_between_min": pd.Timedelta(minutes=5),
        "min_samples": min_samples,
        "min_dp": min_dp,
        "b_keep_minmax_of_bad_files": True,
        "b_do": True,
    }
    return CTDrunsExtract(p, df_raw.index.values, cfg)


@pytest.mark.parametrize(
    "file_name",
    ["261016_0609st037", "261016_0817st038"],
    ids=["no_good_extrema_file", "short-ish file"],
)
def test_ctd_runs_extract_non_empty(store, file_name):
    """CTDrunsExtract must return at least one run when b_keep_minmax_of_bad_files=True."""
    imin, imax = _extract_for_file(store, file_name)
    assert len(imin) > 0, f"{file_name}: no runs extracted"
    assert len(imin) == len(imax), f"{file_name}: imin/imax length mismatch"


def test_all_files_have_runs_after_processing(tmp_path):
    """End-to-end: processing the real store yields one run per input file."""
    import shutil

    src = TEST_H5
    dst = tmp_path / "ctd_sst48_proc.h5"
    shutil.copy(src, dst)

    from hdf5_pandas.ctd_calc import main

    main(
        [
            str(TEST_CFG),
            "--db_path",
            str(dst),
            "--tables_list",
            "CTD_SST_48Mc#1253",
            "--min_samples",
            "500",
            "--min_dp",
            "10",
            "--dt_between_min_minutes",
            "5",
            "--b_keep_minmax_of_bad_files",
            "True",
            "--b_interact",
            "0",
            "--log",
            str(tmp_path / "CTD_calc.log"),
        ]
    )

    with pd.HDFStore(str(dst), mode="r") as st:
        log = st["/CTD_SST_48Mc#1253/logFiles"]
        runs = st["/CTD_SST_48Mc#1253/logRuns"]
        log_names = {Path(x).name for x in log["fileName"]}
        run_names = set(runs["fileName"])
        missing = log_names - run_names
        assert not missing, f"files without runs: {missing}"
        assert len(run_names) == len(log_names), f"run count {len(run_names)} != file count {len(log_names)}"
        assert runs.index.duplicated().sum() == 0, "duplicate Date0 in logRuns"
