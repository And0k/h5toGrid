"""Tests for mult.preview — window load at full rate, and the recompute pair.

Synthetic raw sources are written to ``tmp_path`` (CSV recipe from
``conftest.py``); NetCDF coverage is exercised by a written ``*.raw.nc``.

There is deliberately **no size guard here**: what is selected is processed in
full, and the display resolution belongs to :mod:`mult.preview_plot` (Datashader).
"""

from __future__ import annotations

import pytest

from mult.preview import (
    DT_BINS,
    PreviewRequest,
    load_window,
    point_count,
    preview,
    recompute,
    sanitize_window,
)

WINDOW = ("2000-01-01T00:00:10", "2000-01-01T00:00:29")  # 20 s of a 100 s source


def _req(path, coefs, **kw) -> PreviewRequest:
    return PreviewRequest(
        path=path,
        pcid="i_p01",
        cfg_raw={"text_type": "p"},
        window=WINDOW,
        coefs=coefs,
        **kw,
    )


class TestSanitizeWindow:
    def test_ordered_pair_kept(self):
        assert sanitize_window(("2000-01-01T00:00:00", "2000-01-01T00:01:00")) == (
            "2000-01-01T00:00:00",
            "2000-01-01T00:01:00",
        )

    def test_inverted_pair_dropped_to_open_window(self):
        """start > end matches no sample — dropped, mirroring the Run guard."""
        assert sanitize_window(("2000-01-01T00:01:00", "2000-01-01T00:00:00")) == (None, None)

    def test_open_bound_preserved(self):
        assert sanitize_window((None, "2000-01-01T00:01:00")) == (None, "2000-01-01T00:01:00")


class TestLoadWindow:
    def test_window_slices_native_rate(self, tmp_path, tcm_csv, identity_coefs):
        """Window narrows the load; no decimation of the samples inside it."""
        src = tcm_csv(tmp_path / "@i_p1.TXT", n=100)
        ds = load_window(_req(src, identity_coefs))
        assert 10 < point_count(ds) < 30, f"expected a ~20 s window, got {point_count(ds)}"

    def test_inverted_window_does_not_fail_fast(self, tmp_path, tcm_csv, identity_coefs):
        """A dropped inverted pair degrades to the full range, not an error."""
        src = tcm_csv(tmp_path / "@i_p1.TXT", n=30)
        req = PreviewRequest(
            path=src,
            pcid="i_p01",
            cfg_raw={},
            window=("2000-01-01T00:00:20", "2000-01-01T00:00:10"),
            coefs=identity_coefs,
            text_type="p",
        )
        assert point_count(load_window(req)) == 30

    def test_missing_file_raises(self, tmp_path, identity_coefs):
        with pytest.raises(FileNotFoundError):
            load_window(_req(tmp_path / "ghost.TXT", identity_coefs))

    def test_the_whole_selected_window_is_processed(self, tmp_path, tcm_csv, identity_coefs):
        """No size ceiling on the compute — the display owns resolution, not the load.

        The point budget used to live here and refused the very window the user had selected:
        a nine-day inclinometer file is 3.8 M samples over 8 variables, so the report was "it
        hangs" and narrowing had to happen by hand first. What is selected is now processed at
        full rate; :mod:`mult.preview_plot` rasterises it to the canvas.
        """
        src = tcm_csv(tmp_path / "@i_p1.TXT", n=5000)
        loaded = load_window(
            PreviewRequest(
                path=src,
                pcid="i_p01",
                cfg_raw={},
                window=(None, None),
                coefs=identity_coefs,
                text_type="p",
            )
        )
        # Well below the 5000 written: tcm's own time correction drops non-monotone samples
        # (measured on this fixture: 28 %), and that is the pipeline's rule, not a size limit.
        assert point_count(loaded) > 3000, "a window this size used to be refused outright"


class TestRecompute:
    def test_returns_after_before_and_tuning_state(self, sensor_ds, identity_coefs):
        after, before, rz, dates, msg = recompute(sensor_ds, identity_coefs, pcid="i_p01")
        assert {"v", "u", "inclination", "Vabs", "Vdir"} <= set(after.data_vars)
        assert set(before.data_vars) == set(after.data_vars)
        assert rz is None, "identity coefs carry no zeroing rotation"
        assert dates == {} and msg == ""

    def test_filter_changes_after_not_before(self, sensor_ds, identity_coefs):
        """The baseline is filter-independent — that is the point of the pair."""
        strict = {"max": {"g_minus_1": 0.0}}  # every |‖G‖−1| > 0 nulls inclination
        after, before, *_ = recompute(
            sensor_ds, identity_coefs, pcid="i_p01", cfg_processing={"nan_out": strict}
        )
        assert after["inclination"].isnull().all()
        assert before["inclination"].notnull().any(), "baseline must stay unfiltered"

    def test_default_bins_noavg_plus_one_avg(self):
        from datetime import timedelta

        assert DT_BINS == (timedelta(0), timedelta(seconds=2))

    def test_empty_window_after_filtering_fails_fast(self, tmp_path, tcm_csv, identity_coefs):
        """Load-stage empty window raises — same contract as Run (never silent)."""
        src = tcm_csv(tmp_path / "@i_p1.TXT", n=30)
        req = PreviewRequest(
            path=src,
            pcid="i_p01",
            cfg_raw={},
            window=("2001-06-01T00:00:00", "2001-06-02T00:00:00"),
            coefs=identity_coefs,
            text_type="p",
        )
        with pytest.raises(FileNotFoundError, match="No data for i_p01"):
            load_window(req)


class TestPreviewPass:
    def test_end_to_end_returns_result_record(self, tmp_path, tcm_csv, identity_coefs):
        src = tcm_csv(tmp_path / "@i_p1.TXT", n=60)
        res = preview(_req(src, identity_coefs))
        assert 0 < res.n_points < 60
        assert res.window == WINDOW
        assert res.seconds >= 0
        assert "Vdir" in res.after.data_vars and "Vdir" in res.before.data_vars
        assert res.msg == "" and res.dates == {}

    def test_result_carries_the_window_it_loaded(self, tmp_path, tcm_csv, identity_coefs):
        """The session holds *one* window; the result is what must hand it over.

        ``preview`` loads the raw window and used to drop it, leaving
        ``LabSession.ds_raw`` permanently ``None`` — so the panes that read the
        raw triple had nothing to read.  The raw columns must survive, at the
        loader's raw scale rather than a processed physical one.
        """
        src = tcm_csv(tmp_path / "@i_p1.TXT", n=60, axes={"Ax": 100, "My": 200})
        res = preview(_req(src, identity_coefs))
        assert {"Ax", "Ay", "Az", "Mx", "My", "Mz"} <= set(res.ds_raw.data_vars)
        assert res.ds_raw.sizes["time"] == res.n_points
        # magnitude, not sign: the loader applies its own raw-column convention
        assert int(abs(res.ds_raw["My"]).max()) == 200, "raw ADC counts, before processing"

    def test_the_carried_window_is_the_unprocessed_source(self, tmp_path, tcm_csv, identity_coefs):
        """``after`` is processed; ``ds_raw`` is not — confusing them would be silent."""
        src = tcm_csv(tmp_path / "@i_p1.TXT", n=60)
        res = preview(_req(src, identity_coefs))
        assert not ({"v", "inclination"} & set(res.ds_raw.data_vars))
        assert {"v", "inclination"} <= set(res.after.data_vars)

