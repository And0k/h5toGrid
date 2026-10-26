"""csv_process refuses processing when ``input.time_ranges`` select nothing.

Regression: a wrong (or wrongly extracted) time window filtered 100% of rows
silently; processing then aborted downstream with the misleading
"source file missing … Delete stale YAML" instead of pointing at ``time_ranges``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tcm import csv_load

# Data times — fixed fixture timeline, e.g. real device data (see dev log dump).
DATA = pd.date_range("2000-01-01 00:14:12", periods=3, freq="s")


def _df() -> pd.DataFrame:
    return pd.DataFrame({"Time": DATA})


def _cfg(tr: list[str] | None) -> dict:
    return {
        "fun_proc_loaded": lambda df, cfg: df.Time,
        "fs": None,
        "time_ranges": tr,
        "dtype_out": np.dtype({"names": ["Time"], "formats": ["datetime64[ns]"]}),
    }


@pytest.fixture()
def _time_corr_stub(mocker):
    """Fake :func:`utils_time_corr.time_corr` — parse ok, mask fed by the test.

    Hmm — the real ``time_corr`` parses the Time column itself; the fixture
    keeps the semantics (``(t_out, b_ok)``) stubbed at file level: the subject
    under test is *csv_process*'s verdict on the mask, not the mask math
    (covered by ``test_utils_time_corr.py``).
    """

    def _stub(mask: np.ndarray | None = None, nat=False):
        # time_corr returns ndarray tuples (not pd.Series) — match production types
        t = np.full(mask.size, np.datetime64("NaT", "ns")) if nat else DATA.values.astype("datetime64[ns]")
        return mocker.patch(
            "tcm.utils_time_corr.time_corr",
            return_value=(t, mask),
        )

    return _stub


class TestAllOutsideTimeRanges:
    def test_all_outside_refuses(self, _time_corr_stub):
        """100% outside a non-empty mask → ValueError naming time_ranges."""
        _time_corr_stub(mask=np.zeros(3, bool))
        with pytest.raises(ValueError, match="No time selected.*input.time_ranges"):
            csv_load.csv_process(_df(), _cfg(["2999-01-01", None]))

    def test_partial_outside_passes(self, _time_corr_stub):
        """Some rows inside → no error, filtered rows dropped."""
        _time_corr_stub(mask=np.array([True, False, True]))
        df_filt, _ = csv_load.csv_process(_df(), _cfg(["2999-01-01", None]))
        assert len(df_filt) == 2

    def test_all_nat_no_refusal(self, _time_corr_stub):
        """Parse-failure case (all NaT) keeps the downstream 'no data' path — not the time_ranges verdict."""
        _time_corr_stub(mask=np.zeros(3, bool), nat=True)
        df_filt, _ = csv_load.csv_process(_df(), _cfg(["2999-01-01", None]))
        assert len(df_filt) == 0

    def test_empty_ranges_never_refuse(self, mocker):
        """No time_ranges configured → mask all-True via real make_range_mask semantics (open window)."""
        mask = np.ones(3, bool)
        mocker.patch(
            "tcm.utils_time_corr.time_corr",
            return_value=(pd.Series(pd.to_datetime(DATA.values).tz_localize(None)), mask),
        )
        df_filt, _ = csv_load.csv_process(_df(), _cfg(None))
        assert len(df_filt) == 3
