"""The preview plot — which columns exist, the after/before overlay, and the raster.

The two datasets are separate passes, so the plot joins them on time rather than
assuming equal lengths: a row the filter nulled must still show its baseline, or
the rejection is invisible — which is the one thing the overlay is for.

Rendering is **Datashader's**: the full frame goes to ``hd.datashade`` and comes
back as one image the size of the canvas, so nothing on this side of the boundary
decides how many points are drawn.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mult import preview_plot


def _drawn(plot) -> bool:
    """Whether the plot's current view renders a Datashader **raster** into Bokeh.

    The old assertion was ``plot.figure.renderers`` on a hand-built Bokeh figure. Datashader
    rasterises *during* rendering and delivers an ``ImageRGBA``, so asking Panel to mount the
    HoloViews object is what proves the aggregator ran rather than merely being attached — and the
    glyph's presence is the one thing that distinguishes this from the ``line`` renderers it
    replaced.
    """
    import panel as pn
    from bokeh.document import Document
    from bokeh.models import GlyphRenderer
    from bokeh.models.glyphs import ImageRGBA

    if plot.view is None:
        return False
    root = pn.panel(plot.view).get_root(Document())
    return any(
        isinstance(getattr(r, "glyph", None), ImageRGBA) for r in root.references() if isinstance(r, GlyphRenderer)
    )


def _result(after_vars: dict, before_vars: dict | None = None) -> preview_plot.Any:
    """A stand-in PreviewResult: two datasets whose time axes may differ in length."""
    import xarray as xr

    def _ds(vars_: dict) -> xr.Dataset:
        axis = pd.date_range("2024-01-01", periods=len(next(iter(vars_.values()))), freq="s")
        return xr.Dataset(
            {k: ("time", np.asarray(x, dtype=float)) for k, x in vars_.items()},
            coords={"time": axis},
        )

    return type("R", (), {"after": _ds(after_vars), "before": _ds(before_vars or after_vars)})()


class TestColumns:
    def test_lists_only_what_the_result_actually_has(self):
        res = _result({"Vabs": [1, 2], "v": [1, 2]})
        assert preview_plot.columns(res) == ("Vabs", "v")

    def test_reading_order_is_physical_not_alphabetical(self):
        """Vabs then its components then direction — the order an oceanographer reads."""
        res = _result({"v": [0], "Vabs": [0], "inclination": [0], "Vdir": [0], "u": [0]})
        assert preview_plot.columns(res) == ("Vabs", "v", "u", "Vdir", "inclination")

    def test_an_unlisted_variable_is_appended_rather_than_hidden(self):
        """A new kernel output must be plottable without editing the order table."""
        res = _result({"Vabs": [0], "pressure": [0]})
        assert preview_plot.columns(res) == ("Vabs", "pressure")

    def test_uses_after_not_before_so_the_filter_cannot_hide_a_column(self):
        assert preview_plot.columns(_result({"Vabs": [0]}, {})) == ("Vabs",)


class TestOverlay:
    def test_pairs_the_filtered_value_with_its_baseline(self):
        res = _result({"Vabs": [1, 2, 3, 4]})
        df = preview_plot.overlay(res, "Vabs")
        assert list(df.columns) == ["time", "after", "before"]
        assert df["after"].tolist() == df["before"].tolist() == [1, 2, 3, 4]

    def test_a_row_the_filter_nulled_still_shows_its_baseline(self):
        """The gap *is* the rejection — the baseline has to remain visible under it."""
        res = _result({"Vabs": [1.0, np.nan, 3.0, 4.0]}, {"Vabs": [1.0, 2.0, 3.0, 4.0]})
        df = preview_plot.overlay(res, "Vabs")
        assert np.isnan(df["after"].iloc[1]) and df["before"].iloc[1] == 2.0

    def test_the_time_column_is_preserved_for_a_datetime_axis(self):
        res = _result({"Vabs": [1, 2]})
        assert pd.api.types.is_datetime64_any_dtype(preview_plot.overlay(res, "Vabs")["time"])

    def test_a_variable_absent_from_the_baseline_raises_rather_than_blanking(self):
        """The sets cannot differ in practice, so a mismatch is a bug, not a gap.

        Smoothing it into ``NaN`` would turn a loud failure into a silently empty
        line — the harder bug to find.
        """
        res = _result({"Vabs": [1, 2]}, {"Vdir": [7, 8]})
        with pytest.raises(KeyError):
            preview_plot.overlay(res, "Vabs")

    def test_rows_the_filter_dropped_keep_their_baseline_under_them(self):
        """The case the outer join exists for: a filter that *removes* rows.

        Today's ``process`` nulls rather than drops, so both passes share a time
        axis and an inner join would look identical — a mutation of the join kind
        survived until this test existed.  The intent is pinned anyway: a dropping
        filter must not make the rejected interval vanish from the baseline, which
        is the whole point of the overlay.
        """
        res = _result({"Vabs": [1.0, 3.0]}, {"Vabs": [1.0, 2.0, 3.0, 4.0]})
        df = preview_plot.overlay(res, "Vabs")
        assert len(df) == 4, "the baseline is 4 points — none may be dropped"
        assert df["before"].tolist() == [1.0, 2.0, 3.0, 4.0]
        # the join aligns on *time*, so the filtered-away tail keeps its baseline
        after = df["after"].tolist()
        assert after[:2] == [1.0, 3.0] and all(np.isnan(v) for v in after[2:])


class TestPlotPane:
    """Widget construction — Panel only, skipped per test in a headless env."""

    def test_show_result_puts_the_column_on_the_axis(self):
        pytest.importorskip("panel", reason="panel is not in this environment")

        from mult import preview_plot as pp

        pane, plot = pp.build_preview_plot()
        plot.show_result(_result({"Vabs": [1, 2, 3]}))
        assert _drawn(plot), "the plot must actually carry a rasterised glyph"
        assert pane.objects, "the pane must hold the selector and the plot"

    def test_the_whole_series_is_handed_to_datashader_not_a_thinned_copy(self):
        """Display resolution is Datashader's job, so no Python-side thinning may creep in.

        The pane used to push every row into a ``ColumnDataSource`` and cap the *compute* at a
        point budget instead. Now the full frame goes to ``hd.datashade``, which aggregates to the
        canvas; a stride here would hide exactly the spikes the pair exists to show, and it would
        be invisible — the plot would still look like a line.
        """
        pytest.importorskip("panel", reason="panel is not in this environment")

        import holoviews as hv

        from mult import preview_plot as pp

        pp._bokeh_backend()
        n = 5_000
        frame = pp.overlay(_result({"Vabs": list(range(n))}), "Vabs")
        assert len(frame) == n, "every row must reach the aggregator"

        shaded = pp.shade(frame, "after", pp.FILTERED_COLOR, "after")
        # A DynamicMap is the whole contract: it re-runs the aggregation for the new range.
        assert isinstance(shaded, hv.DynamicMap), type(shaded).__name__

    def test_a_gap_stays_a_gap(self):
        """A row the filter rejected must reach the aggregator as ``NaN``, not as a value.

        ``NaN`` is the gap and it survives because ``aggregator=ds.any()`` finds no sample there,
        so the pixel keeps the background and the baseline shows through — which is the entire
        reason this module draws the pair. A ``count``-based aggregate would draw over it; that
        the raster honours it is a browser-suite assertion, since the pixels are made at render
        time.
        """
        pytest.importorskip("panel", reason="panel is not in this environment")

        import numpy as np

        from mult import preview_plot as pp

        frame = pp.overlay(_result({"Vabs": [1.0, 2.0, float("nan"), 4.0]}, {"Vabs": [1.0, 2.0, 3.0, 4.0]}), "Vabs")
        assert np.isnan(frame["after"]).sum() == 1, "the join must keep the rejected row as NaN"
        assert frame["before"].notna().all(), "the baseline has no gap — that is what makes it visible"

    def test_show_error_reports_instead_of_killing_the_pane(self):
        """An empty window or a vanished file is a message, not a dead tab."""
        pytest.importorskip("panel", reason="panel is not in this environment")

        from mult import preview_plot as pp

        _pane, plot = pp.build_preview_plot()
        plot.show_result(_result({"Vabs": [1]}))
        plot.show_error(ValueError("Window holds 900000 points, over the budget"))
        assert "900000" in plot.message
        assert _drawn(plot), "the last good plot stays on screen"

    def test_placeholder_says_there_is_nothing_to_show_yet(self):
        pytest.importorskip("panel", reason="panel is not in this environment")
        from mult import preview_plot as pp

        _pane, plot = pp.build_preview_plot()
        plot.show_placeholder()
        assert plot.message
