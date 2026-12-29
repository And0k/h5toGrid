"""Tests for ``tcm._xr.plot`` (page loader, decimation) and ``physical.plot_bundle``."""

from __future__ import annotations

import logging
import threading
import time
import warnings
from importlib.util import find_spec
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import tcm.processing as _processing
from tcm import config, config_yaml
from tcm._xr import io as xr_io
from tcm._xr import physical, storage
from tcm._xr import plot as xr_plot
from tcm._xr.plot import (
    PlotWindow,
    RowTimeMap,
    _read_chunk_rows,
    clear_cache,
    clear_run_cache,
    decimate,
    decimate_arrays,
    get_row_time_map,
    load_plot_page,
    load_processed_tsv_page,
    prepare_plot_coefs,
)

pytestmark = pytest.mark.xr


_COEFS = {
    "Ag": np.eye(3) * 0.01,
    "Cg": np.zeros(3),
    "Ah": np.eye(3),
    "Ch": np.zeros(3),
    "kVabs": [10, -10, -10, -3, 3],
    "kVabs_switch_to_linear": 70.0,
    "azimuth_shift_deg": 0.0,
    "P_t": np.zeros((3, 3)),
}


def _sensor_ds(n: int = 5000, freq_s: int = 1) -> xr.Dataset:
    rng = np.random.default_rng(0)
    time = np.datetime64("2024-01-01T00:00:00") + np.arange(n).astype(f"timedelta64[{freq_s}s]")
    return xr.Dataset(
        {
            "Ax": ("time", rng.normal(0, 0.01, n)),
            "Ay": ("time", rng.normal(0, 0.01, n)),
            "Az": ("time", 1 + rng.normal(0, 0.01, n)),
            "Mx": ("time", rng.normal(0, 100, n)),
            "My": ("time", rng.normal(0, 100, n)),
            "Mz": ("time", rng.normal(0, 100, n)),
            "P_counts": ("time", rng.normal(1000, 10, n)),
            "Temp": ("time", rng.normal(20, 1, n)),
        },
        coords={"time": time},
    )


def test_decimate_preserves_extrema_and_nan():
    values = np.array([1.0, -5.0, 2.0, 9.0, 0.0, np.nan, 3.0, -2.0])
    time = np.arange(values.size)
    _t, v = decimate(time, values, 2)
    assert np.nanmax(v) == 9.0
    assert np.nanmin(v) == -5.0
    assert v.size <= values.size


def test_decimate_noop_when_within_budget():
    values = np.arange(10.0)
    t, v = decimate(np.arange(10), values, 0)
    assert t.size == v.size == 10


def test_decimate_arrays_shared_bounded_index():
    n = 1000
    time = np.arange(n)
    arrays = {"a": np.sin(np.linspace(0, 10, n)), "b": np.cos(np.linspace(0, 10, n))}
    t, out, decimated = decimate_arrays(time, arrays, 100)
    assert decimated is True
    assert t.size <= 100
    assert set(out) == {"a", "b"}
    assert out["a"].size == out["b"].size == t.size


def test_decimate_arrays_keeps_each_bucket_envelope_across_channels():
    """Every bucket keeps its global min and max over all channels, within the budget."""
    n, budget = 4000, 100
    time = np.arange(n)
    rng = np.random.default_rng(0)
    arrays = {f"c{k}": rng.normal(size=n) for k in range(6)}
    t, out, decimated = decimate_arrays(time, arrays, budget)
    assert decimated and t.size <= budget, f"{t.size=} must fit {budget=}"
    kept, stack = set(np.searchsorted(time, t)), np.stack(list(arrays.values()))
    edges = np.linspace(0, n, budget // 2 + 1).astype(int)
    for b0, b1 in zip(edges[:-1], edges[1:]):
        seg = stack[:, b0:b1]
        assert {b0 + int(i) % seg.shape[1] for i in (np.nanargmin(seg), np.nanargmax(seg))} <= kept, (
            f"bucket {b0}:{b1} lost an envelope point"
        )
    assert out["c0"].size == t.size, "one shared index for every channel"


def test_plot_bundle_channels_and_no_mutation():
    ds = _sensor_ds(200)
    before = {k: ds[k].values.copy() for k in ds.data_vars}
    bundle = physical.plot_bundle(ds, coefs=_COEFS)
    assert bundle["time"].size == 200
    assert {"Ve", "Vn", "Vabs", "Direction", "Inclination", "GsumMinus1", "Pressure"} <= set(
        bundle["computed"]
    )
    assert {"Ax", "Ay", "Az", "Mx", "My", "Mz"} <= set(bundle["raw"])
    assert "T" in bundle["computed"], "the physical temperature channel is computed"
    assert "P_counts" not in bundle["computed"], "computed channels are never copies of raw columns"
    # no mutation of the input dataset
    for k, v in before.items():
        np.testing.assert_array_equal(ds[k].values, v)


def test_plot_bundle_uses_processed_velocity():
    ds = _sensor_ds(100)
    processed = xr.Dataset(
        {
            "v": ("time", np.full(100, 1.5)),
            "u": ("time", np.full(100, -2.0)),
            "inclination": ("time", np.full(100, 7.0)),
        },
        coords={"time": ds["time"]},
    )
    bundle = physical.plot_bundle(ds, coefs=_COEFS, processed=processed)
    np.testing.assert_allclose(bundle["computed"]["Vn"], 1.5)
    np.testing.assert_allclose(bundle["computed"]["Ve"], -2.0)
    np.testing.assert_allclose(bundle["computed"]["Inclination"], 7.0)


@pytest.mark.skipif(find_spec("h5netcdf") is None, reason="h5netcdf not available")
def test_load_plot_page_nc_window_and_decimation(tmp_path):
    clear_cache()
    ds = _sensor_ds(5000)
    path = tmp_path / "probe.nc"
    ds.to_netcdf(path, group="incl_p01")

    win = PlotWindow(max_points=400, page_rows=1000)
    page = load_plot_page(
        path,
        {"coefficients": config.nest_prepare(_COEFS)},
        win,
        pcid="i_p01",
        tbl="incl_p01",
        coefs=_COEFS,
    )
    assert page.time.size <= 400
    assert page.decimated is True
    assert "Ve" in page.computed and "Vn" in page.computed
    assert page.time.size == page.computed["Ve"].size == page.raw["Ax"].size

    # cached page is returned unchanged
    again = load_plot_page(
        path,
        {"coefficients": config.nest_prepare(_COEFS)},
        win,
        pcid="i_p01",
        tbl="incl_p01",
        coefs=_COEFS,
    )
    assert again is page


@pytest.mark.skipif(find_spec("h5netcdf") is None, reason="h5netcdf not available")
def test_plot_page_skips_embedded_coefs_with_prepared(tmp_path, mocker):
    clear_cache()
    path = tmp_path / "probe.nc"
    path.touch()
    open_nc = mocker.patch.object(xr_plot.dataset, "open_nc", return_value=(_sensor_ds(10), None))
    page = load_plot_page(
        path,
        {"coefficients": config.nest_prepare(_COEFS)},
        PlotWindow(max_points=100, page_rows=100),
        pcid="i_p01",
        tbl="incl_p01",
        prepared_coefs=_COEFS,
    )
    assert page.time.size == 10
    assert open_nc.call_args.kwargs["with_coefs"] is False, (
        f"prepared coefs must not reopen /coef/: {open_nc.call_args=}"
    )


def test_output_page_skips_embedded_coefs(tmp_path, mocker):
    clear_cache()
    path = tmp_path / "out.nc"
    path.touch()
    ds = xr.Dataset(coords={"time": np.array(["2024-01-01T00:00:00"], dtype="datetime64[ns]")})
    open_nc = mocker.patch.object(xr_plot.dataset, "open_nc", return_value=(ds, None))
    page = xr_plot.load_processed_plot_page(path, "i01", PlotWindow(max_points=10), use_cache=False)
    assert page.time.size == 1
    assert open_nc.call_args.kwargs["with_coefs"] is False, (
        f"output pages need no embedded coefs: {open_nc.call_args=}"
    )


def test_load_plot_page_nc_time_slice(tmp_path):
    clear_cache()
    ds = _sensor_ds(5000)
    path = tmp_path / "probe.nc"
    ds.to_netcdf(path, group="incl_p01")
    win = PlotWindow(time_start="2024-01-01T00:10:00", time_end="2024-01-01T00:20:00", max_points=0)
    page = load_plot_page(
        path,
        {"coefficients": config.nest_prepare(_COEFS)},
        win,
        pcid="i_p01",
        tbl="incl_p01",
        coefs=_COEFS,
        use_cache=False,
    )
    assert 590 <= page.time.size <= 610
    assert page.time_bounds[0].startswith("2024-01-01T00:10")


@pytest.mark.skipif(find_spec("h5netcdf") is None, reason="h5netcdf not available")
def test_load_plot_page_nc_window_below_budget_not_decimated(tmp_path):
    clear_cache()
    ds = _sensor_ds(5000)
    path = tmp_path / "probe.nc"
    ds.to_netcdf(path, group="incl_p01")
    win = PlotWindow(
        time_start="2024-01-01T00:10:00",
        time_end="2024-01-01T00:10:09",
        max_points=400,
        page_rows=1000,
    )
    page = load_plot_page(
        path,
        {"coefficients": config.nest_prepare(_COEFS)},
        win,
        pcid="i_p01",
        tbl="incl_p01",
        coefs=_COEFS,
        use_cache=False,
    )
    assert page.time.size == 10, f"a small NC window must stay full resolution: {page.time.size=}"
    assert page.decimated is False, "a small NC window must not be decimated"


def test_nc_plot_page_closes_its_dataset(tmp_path, mocker):
    clear_cache()
    path = tmp_path / "probe.nc"
    path.touch()

    class _DS:
        sizes: ClassVar[dict] = {"time": 0}

        def __init__(self):
            self.closes = 0

        def close(self):
            self.closes += 1

    ds = _DS()
    mocker.patch.object(xr_plot.dataset, "open_nc", return_value=(ds, None))
    page = load_plot_page(
        path,
        {"coefficients": config.nest_prepare(_COEFS)},
        PlotWindow(),
        pcid="i01",
        coefs=_COEFS,
        use_cache=False,
    )
    assert page.time.size == 0
    assert ds.closes == 1, "every opened NC dataset must be closed before the worker returns"


def test_nc_loaders_serialize_hdf5_access(tmp_path, mocker):
    """Base and output paging run in threads: their HDF5 open/read/close must not overlap."""
    clear_cache()
    path = tmp_path / "probe.nc"
    path.touch()
    barrier = threading.Barrier(2)
    guard = threading.Lock()
    active = peak = 0

    def _enter():
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        time.sleep(0.15)
        with guard:
            active -= 1

    class _DS:
        sizes: ClassVar[dict] = {"time": 0}

        def close(self):
            pass

    def _base(*_args, **_kwargs):
        _enter()
        return xr_plot._PageData(np.array([], dtype="datetime64[ns]"), {}, {}, False)

    def _output(*_args, **_kwargs):
        _enter()
        return _DS(), None

    mocker.patch.object(xr_plot, "_load_nc_like", side_effect=_base)
    mocker.patch.object(xr_plot.dataset, "open_nc", side_effect=_output)
    errors = []

    def _run(load):
        try:
            barrier.wait()
            load()
        except BaseException as exc:  # noqa: BLE001 - surface any worker failure
            errors.append(exc)

    threads = [
        threading.Thread(
            target=_run,
            args=(
                lambda: load_plot_page(
                    path,
                    {"coefficients": config.nest_prepare(_COEFS)},
                    PlotWindow(),
                    pcid="i01",
                    use_cache=False,
                ),
            ),
        ),
        threading.Thread(
            target=_run,
            args=(lambda: xr_plot.load_processed_plot_page(path, "i01", PlotWindow(), use_cache=False),),
        ),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
    assert not errors, f"workers failed: {errors=}"
    assert peak == 1, f"base/output HDF5 access overlapped: {peak=}"


def test_return_plot_writes_nothing(pipeline_env, mock_pipeline, mocker):
    cfg = pipeline_env.cfg
    cfg.control.execution.return_ = config.Return.PLOT  # before mock_pipeline builds the main_init dict
    mock_pipeline(cfg, pipeline_env, mocker)
    mocker.patch.object(_processing.progress_bridge, "get_runtime", return_value=None)

    update_yaml = mocker.patch.object(config_yaml, "update_coefs_in_run_yaml")
    store_bin = mocker.patch.object(storage, "store_processed_incremental")
    write_tsv = mocker.patch.object(xr_io, "ds_to_csv")
    append_raw = mocker.patch.object(storage, "nc_incremental_update")

    assert _processing.run_processing(cfg) is None
    update_yaml.assert_not_called()
    store_bin.assert_not_called()
    write_tsv.assert_not_called()
    append_raw.assert_not_called()


def test_prepare_plot_coefs_is_cached_per_file(tmp_path, mocker):
    clear_cache()
    path = tmp_path / "sample.txt"
    path.write_text("x", encoding="utf-8")
    prepare = mocker.patch(
        "tcm._xr.coefs.prepare_coefs",
        return_value=(dict(_COEFS), None, {}, "test"),
    )
    first = prepare_plot_coefs(
        path, {"coefficients": config.nest_prepare(_COEFS)}, pcid="i_01", text_type="i"
    )
    second = prepare_plot_coefs(
        path, {"coefficients": config.nest_prepare(_COEFS)}, pcid="i_01", text_type="i"
    )
    assert first == second, f"cached coefs must be reused: {first=} {second=}"
    assert prepare.call_count == 1, f"prepare_coefs must run once per file: {prepare.call_count=}"


def test_prepare_plot_coefs_ignores_viewport(tmp_path, mocker):
    clear_cache()
    path = tmp_path / "sample.txt"
    path.write_text("x", encoding="utf-8")
    zeroing = ["2026-01-01T00:00:00", "2026-01-01T00:00:03"]
    sample = mocker.patch.object(xr_plot, "_sample_raw", return_value=(xr.Dataset(), None))
    prepare = mocker.patch(
        "tcm._xr.coefs.prepare_coefs",
        return_value=(dict(_COEFS), None, {}, "test"),
    )
    cfg = {
        "coefficients": {
            **config.nest_prepare(_COEFS),
            "corrections": {"zeroing": {"time_ranges": zeroing}},
        }
    }
    prepare_plot_coefs(
        path,
        cfg,
        pcid="i_01",
        window=PlotWindow(time_start="2026-02-01T00:00:00", time_end="2026-02-01T01:00:00"),
    )
    prepare_plot_coefs(
        path,
        cfg,
        pcid="i_01",
        window=PlotWindow(time_start="2026-03-01T00:00:00", time_end="2026-03-01T01:00:00"),
    )
    assert sample.call_count == prepare.call_count == 1, (
        f"panning must reuse coefs: {sample.call_count=} {prepare.call_count=}"
    )
    assert sample.call_args.args[2] == (zeroing[0], zeroing[-1]), (
        f"sample range must come from calibration, not the viewport: {sample.call_args=}"
    )


def test_prepare_plot_coefs_samples_zeroing_range(tmp_path, mocker):
    clear_cache()
    path = tmp_path / "sample.txt"
    rows = "\n".join(f"2026,1,1,0,0,{i},1,2,3,4,5,6,1000,20.{i},3.7" for i in range(4))
    path.write_text(
        "# tcm sample\nY,M,D,H,M,S,Ax,Ay,Az,Mx,My,Mz,ADC,Tempr,Bat\n" + rows + "\n",
        encoding="utf-8",
    )
    cfg_coefs = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in _COEFS.items()}
    zeroing = ["2026-01-01T00:00:00", "2026-01-01T00:00:03"]
    captured: dict = {}

    def _fake_prepare(coefs, ds, **kwargs):
        captured["ds"], captured["kwargs"] = ds, kwargs
        return coefs, None, {}, "test"

    mocker.patch("tcm._xr.coefs.prepare_coefs", side_effect=_fake_prepare)
    prepare_plot_coefs(
        path,
        {
            "coefficients": {
                **config.nest_prepare(cfg_coefs),
                "corrections": {"zeroing": {"time_ranges": zeroing}},
            }
        },
        pcid="i_01",
        text_type="i",
    )
    assert captured["ds"].sizes.get("time", 0) >= 4, (
        f"zeroing sample must contain the requested rows: {captured['ds']=}"
    )
    assert captured["kwargs"]["time_ranges_zeroing"] == zeroing, (
        f"zeroing range not forwarded: {captured['kwargs']=}"
    )


def test_csv_row_mode_forwards_slice_and_keeps_true_time(tmp_path, mocker):
    clear_cache()
    path = tmp_path / "sample.txt"
    path.write_text("x", encoding="utf-8")
    ds = _sensor_ds(20)
    seen: dict = {}

    def _chunks(_path, *, text_type, cfg_raw):
        seen.update(cfg_raw)
        seen.update(cfg_raw.get("time_correction") or {})
        off = int(seen.get("row_offset", 0))
        cnt = int(seen.get("blocksize", ds.sizes["time"]))
        chunk = ds.isel(time=slice(off, off + cnt))
        chunk.attrs["csv_n_rows"] = int(chunk.sizes["time"])
        yield chunk, (1, "i_01", path)

    mocker.patch("tcm._xr.plot.dataset.open_csv_chunks", _chunks)
    win = PlotWindow(
        time_start="2024-01-01T00:00:03",
        time_end="2024-01-01T00:00:08",
        row_offset=3,
        row_count=5,
        page_rows=100,
    )
    page = load_plot_page(
        path,
        {"coefficients": config.nest_prepare(_COEFS)},
        win,
        pcid="i_01",
        coefs=_COEFS,
        use_cache=False,
    )
    assert "time_ranges" not in seen, f"row mode must not filter by time: {seen=}"
    assert seen.get("row_offset") == 3 and seen.get("blocksize") == 5, f"row slice not forwarded: {seen=}"
    assert seen.get("mode") == "interpolate_dup", "plot loads must not snap timestamps"
    assert seen.get("b_correct_raw") is False, "plot loads must not write corrected raw files"
    assert page.row_offset == 3 and page.row_count == 5 and page.filled_rows == 5, (
        f"page row metadata mismatch: {page.row_offset=} {page.row_count=} {page.filled_rows=}"
    )
    np.testing.assert_array_equal(page.time, ds.time.values[3:8])
    assert page.has_prev is True and page.has_next is True, "middle slice has both neighbours"


def test_csv_row_mode_preroll_is_displayed(tmp_path, mocker):
    clear_cache()
    path = tmp_path / "sample.txt"
    path.write_text("x", encoding="utf-8")
    ds = _sensor_ds(20)

    def _chunks(_path, *, text_type, cfg_raw):
        off = int(cfg_raw["row_offset"])
        cnt = int(cfg_raw["blocksize"])
        chunk = ds.isel(time=slice(off, off + cnt))
        chunk.attrs["csv_n_rows"] = int(chunk.sizes["time"])
        yield chunk, (1, "i_01", path)

    mocker.patch("tcm._xr.plot.dataset.open_csv_chunks", _chunks)
    win = PlotWindow(row_offset=5, row_count=5, preroll_rows=2, page_rows=100)
    page = load_plot_page(
        path,
        {"coefficients": config.nest_prepare(_COEFS)},
        win,
        pcid="i_01",
        coefs=_COEFS,
        use_cache=False,
    )
    assert page.row_offset == 3 and page.row_count == 7, (
        f"preroll must extend the displayed slice: {page.row_offset=} {page.row_count=}"
    )
    np.testing.assert_array_equal(page.time, ds.time.values[3:10])


def test_csv_row_mode_visible_within_budget_is_not_decimated(tmp_path, mocker):
    clear_cache()
    path = tmp_path / "sample.txt"
    path.write_text("x", encoding="utf-8")
    ds = _sensor_ds(140)

    def _chunks(_path, *, text_type, cfg_raw):
        off = int(cfg_raw["row_offset"])
        cnt = int(cfg_raw["blocksize"])
        chunk = ds.isel(time=slice(off, off + cnt))
        chunk.attrs["csv_n_rows"] = int(chunk.sizes["time"])
        yield chunk, (1, "i_01", path)

    mocker.patch("tcm._xr.plot.dataset.open_csv_chunks", _chunks)
    win = PlotWindow(
        row_offset=20,
        row_count=100,
        preroll_rows=20,
        max_points=4000,
        page_rows=100,
    )
    page = load_plot_page(
        path,
        {"coefficients": config.nest_prepare(_COEFS)},
        win,
        pcid="i_01",
        coefs=_COEFS,
        use_cache=False,
    )
    assert page.time.size == 120, f"visible rows plus preroll must stay full resolution: {page.time.size=}"
    assert page.decimated is False, "a window below the display budget must not be decimated"


def test_csv_row_mode_short_read_marks_eof(tmp_path, mocker):
    clear_cache()
    path = tmp_path / "sample.txt"
    path.write_text("x", encoding="utf-8")
    ds = _sensor_ds(6)

    def _chunks(_path, *, text_type, cfg_raw):
        chunk = ds.isel(time=slice(0, 4))
        chunk.attrs["csv_n_rows"] = 4
        yield chunk, (1, "i_01", path)

    mocker.patch("tcm._xr.plot.dataset.open_csv_chunks", _chunks)
    win = PlotWindow(row_offset=0, row_count=5, page_rows=100)
    page = load_plot_page(
        path,
        {"coefficients": config.nest_prepare(_COEFS)},
        win,
        pcid="i_01",
        coefs=_COEFS,
        use_cache=False,
    )
    assert page.has_prev is False and page.has_next is False, (
        f"short read at row 0 is EOF: {page.has_prev=} {page.has_next=} {page.filled_rows=}"
    )


def test_load_plot_page_csv_row_slice_end_to_end(tmp_path):
    clear_cache()
    path = tmp_path / "sample.txt"
    rows = "\n".join(f"2026,1,1,0,0,{i},1,2,3,4,5,6,1000,20.{i},3.7" for i in range(6))
    path.write_text(
        "# tcm sample\nY,M,D,H,M,S,Ax,Ay,Az,Mx,My,Mz,ADC,Tempr,Bat\n" + rows + "\n",
        encoding="utf-8",
    )

    def _load(offset, count):
        return load_plot_page(
            path,
            {"coefficients": config.nest_prepare(_COEFS)},
            PlotWindow(row_offset=offset, row_count=count, page_rows=100),
            pcid="i_01",
            coefs=_COEFS,
            use_cache=False,
        )

    page = _load(2, 2)
    assert page.row_offset == 2 and page.filled_rows == 2 and page.time.size == 2, (
        f"row slice mismatch: {page.row_offset=} {page.filled_rows=} {page.time.size=}"
    )
    assert page.has_prev is True and page.has_next is True, "middle slice has both neighbours"

    tail = _load(5, 2)
    assert tail.row_offset == 5 and tail.filled_rows == 1 and tail.time.size == 1, (
        f"short tail mismatch: {tail.row_offset=} {tail.filled_rows=} {tail.time.size=}"
    )
    assert tail.has_prev is True and tail.has_next is False, "short tail is EOF but has a predecessor"


def test_load_plot_page_csv_emits_partial_previews(tmp_path):
    """Each loaded CSV chunk previews the accumulated page, growing left to right."""
    clear_cache()
    path = tmp_path / "sample.txt"
    rows = "\n".join(f"2026,1,1,0,0,{i},1,2,3,4,5,6,1000,20.{i},3.7" for i in range(6))
    path.write_text(
        "# tcm sample\nY,M,D,H,M,S,Ax,Ay,Az,Mx,My,Mz,ADC,Tempr,Bat\n" + rows + "\n",
        encoding="utf-8",
    )
    previews = []
    page = load_plot_page(
        path,
        {"coefficients": config.nest_prepare(_COEFS)},
        PlotWindow(page_rows=2),
        pcid="i_01",
        coefs=_COEFS,
        use_cache=False,
        on_partial=previews.append,
    )
    sizes = [p.time.size for p in previews]
    assert len(sizes) >= 2, f"every chunk must preview: {sizes=}"
    assert sizes == sorted(sizes), f"previews are cumulative: {sizes=}"
    assert previews[-1].anchors, f"previews carry row anchors for progress: {previews[-1].anchors=}"
    assert sizes[-1] <= page.time.size, f"a preview never exceeds the final page: {sizes=} {page.time.size=}"


def _write_tcm_csv(path, times, *, ax=None) -> None:
    """Write a TCM text source; *ax* varies one channel per row when given."""
    rows = "\n".join(
        f"{t.year},{t.month},{t.day},{t.hour},{t.minute},{t.second},{1 if ax is None else ax(i)},"
        "2,3,4,5,6,1000,20.0,3.7"
        for i, t in enumerate(times)
    )
    path.write_text(
        "# tcm sample\nY,M,D,H,M,S,Ax,Ay,Az,Mx,My,Mz,ADC,Tempr,Bat\n" + rows + "\n",
        encoding="utf-8",
    )


def test_load_plot_page_csv_streamed_anchors_refine_row_map(tmp_path):
    clear_cache()
    path = tmp_path / "anchors.txt"
    ts = pd.date_range("2026-01-01", periods=10, freq="s")
    _write_tcm_csv(path, ts)
    page = load_plot_page(
        path,
        {"coefficients": config.nest_prepare(_COEFS)},
        PlotWindow(time_start=str(ts[3]), time_end=str(ts[6]), max_points=100, page_rows=100),
        pcid="i_01",
        coefs=_COEFS,
        use_cache=False,
    )
    assert page.row_offset is None and page.time.size == 4, (
        f"only the in-window rows are kept: {page.time.size=}"
    )
    assert page.anchors == (
        (0, np.datetime64(ts[0], "ns")),
        (10, np.datetime64(ts[9], "ns")),
    ), f"streamed anchors must carry exact row positions: {page.anchors=}"


def test_load_plot_page_csv_chunk_budget_not_split_across_file(tmp_path):
    """A narrow window touches few chunks: the display budget must not be divided by the whole file."""
    clear_cache()
    path = tmp_path / "budget.txt"
    ts = pd.date_range("2026-01-01", periods=2000, freq="s")
    _write_tcm_csv(path, ts, ax=lambda i: i % 11)  # a varying channel: every bucket has a distinct min/max
    page = load_plot_page(
        path,
        {"coefficients": config.nest_prepare(_COEFS)},
        PlotWindow(time_start=str(ts[500]), time_end=str(ts[1500]), max_points=100, page_rows=100),
        pcid="i_01",
        coefs=_COEFS,
        use_cache=False,
    )
    # 20 file chunks, 10 of them in range: the old whole-file split gave ~5 pts/chunk.
    # A 100-point budget holds 50 buckets of two envelope points; a bucket whose
    # min and max fall on the same row (constant channels) yields one.
    assert 25 < page.time.size <= 100, f"in-range chunks must keep the full budget: {page.time.size=}"


def test_load_plot_page_window_is_a_view_not_a_time_ranges_filter(tmp_path, caplog):
    """The view window bounds the read; it must not mask data like ``input.time_ranges``."""
    clear_cache()
    path = tmp_path / "window.txt"
    ts = pd.date_range("2026-01-01", periods=1000, freq="s")
    _write_tcm_csv(path, ts)
    with caplog.at_level(logging.INFO):
        page = load_plot_page(
            path,
            {"coefficients": config.nest_prepare(_COEFS)},
            PlotWindow(time_start=str(ts[300]), time_end=str(ts[320]), max_points=100, page_rows=100),
            pcid="i_01",
            coefs=_COEFS,
            use_cache=False,
        )
    assert page.time.min() >= np.datetime64(ts[300], "ns") and page.time.max() <= np.datetime64(
        ts[320], "ns"
    ), f"the view bounds the kept rows: {page.time=}"
    assert "outside time range" not in caplog.text, "the window is not a configured time_ranges"
    assert "Fix time_ranges" not in caplog.text, "a plot window must never hint at a YAML problem"


def test_load_plot_page_narrow_window_spends_its_budget_inside_the_window(tmp_path):
    """The user's case: a 1 min view of a wide chunk must not get a few dozen points."""
    clear_cache()
    path = tmp_path / "narrow.txt"
    ts = pd.date_range("2026-01-01", periods=2000, freq="s")
    _write_tcm_csv(path, ts, ax=lambda i: i % 7)
    page = load_plot_page(
        path,
        {"coefficients": config.nest_prepare(_COEFS)},
        PlotWindow(time_start=str(ts[900]), time_end=str(ts[960]), max_points=100, page_rows=2000),
        pcid="i_01",
        coefs=_COEFS,
        use_cache=False,
    )
    assert page.time.min() >= np.datetime64(ts[900], "ns"), f"nothing before the view: {page.time=}"
    assert page.time.max() <= np.datetime64(ts[960], "ns"), f"nothing after the view: {page.time=}"
    assert page.time.size > 40, f"the display budget must serve the window: {page.time.size=}"


def test_load_plot_page_keeps_rows_sharing_one_recorded_second(tmp_path):
    """Read-only loads skip time correction: its duplicate resolution must not drop rows."""
    clear_cache()
    path = tmp_path / "dup.txt"
    ts = pd.date_range("2026-01-01", periods=200, freq="s").repeat(5)  # 5 rows per recorded second
    _write_tcm_csv(path, ts, ax=lambda i: i % 7)
    page = load_plot_page(
        path,
        {"coefficients": config.nest_prepare(_COEFS)},
        PlotWindow(row_offset=0, row_count=1000, page_rows=2000),
        pcid="i_01",
        coefs=_COEFS,
        use_cache=False,
    )
    assert page.time.size == 1000, f"every row must survive, not one per second: {page.time.size=}"
    ns = page.time.astype("datetime64[ns]").astype(np.int64)
    assert np.all(np.diff(ns) > 0), "equal stamps are spread apart, the axis stays unique"


def test_empty_plot_page_is_not_cached(tmp_path, mocker):
    clear_cache()
    path = tmp_path / "sample.txt"
    path.write_text("x", encoding="utf-8")
    empty = xr_plot._PageData(*xr_plot._empty_bundle())
    calls: list[int] = []

    def _load(*_args, **_kwargs):
        calls.append(1)
        return empty

    mocker.patch.object(xr_plot, "_load_csv", _load)
    win = PlotWindow(max_points=100, page_rows=100)
    first = load_plot_page(
        path, {"coefficients": config.nest_prepare(_COEFS)}, win, pcid="i_01", coefs=_COEFS
    )
    second = load_plot_page(
        path, {"coefficients": config.nest_prepare(_COEFS)}, win, pcid="i_01", coefs=_COEFS
    )
    assert first.time.size == second.time.size == 0
    assert len(calls) == 2, "an empty read must not poison the page cache"


def test_load_plot_page_resolves_directory_source(tmp_path):
    clear_cache()
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = "\n".join(f"2026,1,1,0,0,{i},1,2,3,4,5,6,1000,20.{i},3.7" for i in range(3))
    (raw / "i_01.txt").write_text(
        "# tcm sample\nY,M,D,H,M,S,Ax,Ay,Az,Mx,My,Mz,ADC,Tempr,Bat\n" + rows + "\n",
        encoding="utf-8",
    )
    page = load_plot_page(
        raw,
        {"coefficients": config.nest_prepare(_COEFS)},
        PlotWindow(page_rows=100),
        pcid="i_01",
        coefs=_COEFS,
        use_cache=False,
    )
    assert page.time.size == 3, f"directory source must resolve to its CSV file: {page.time.size=}"


def test_a_narrow_window_reads_a_bounded_chunk():
    """A top-up sliver must not read a whole page: the chunk follows the window estimate."""
    t0 = np.datetime64("2024-01-01T00:00:00", "ns")
    row_map = RowTimeMap()
    row_map.seed(t0, t0 + np.timedelta64(100_000, "s"), 1_000_000)  # 10 rows per second
    narrow = PlotWindow(time_start="2024-01-01T00:10:00", time_end="2024-01-01T00:11:00")
    wide = PlotWindow(time_start="2024-01-01T00:00:00", time_end="2024-01-02T00:00:00")
    assert _read_chunk_rows(row_map, narrow, 500_000) == 4_096, "a 60 s window needs ~600 rows, not a page"
    assert _read_chunk_rows(row_map, wide, 500_000) == 500_000, "a wide window keeps the page size"


def test_row_time_map_refines_burst_anchor():
    t0 = np.datetime64("2024-01-01T00:00:00", "ns")
    row_map = RowTimeMap()
    row_map.seed(t0, t0 + np.timedelta64(100, "s"), 1000)
    linear = row_map.time_to_row(t0 + np.timedelta64(10, "s") + np.timedelta64(500, "ms"))
    row_map.update(400, 200, t0 + np.timedelta64(10, "s"), t0 + np.timedelta64(11, "s"))
    refined = row_map.time_to_row(t0 + np.timedelta64(10, "s") + np.timedelta64(500, "ms"))
    assert linear is not None and refined is not None, "both estimates must be available"
    assert refined == 500, f"anchored burst must map 10.5s to row 500: {refined=} (linear={linear})"
    assert refined != linear, f"burst refinement must change the estimate: linear={linear} refined={refined}"


def test_row_time_map_stays_monotonic_with_an_inverted_anchor():
    t0 = np.datetime64("2022-11-03T07:52:32", "ns")
    t_tail = np.datetime64("2020-07-16T16:45:29", "ns")
    row_map = RowTimeMap()
    row_map.seed(t0, t_tail, 1_000_000)  # stale inverted scan edge
    row_map.update(0, 1, t0, t0)  # the one-row page it caused
    probes = (t_tail, t0 - np.timedelta64(1, "D"), t0, t0 + np.timedelta64(10, "h"))
    rows = [row_map.time_to_row(t) for t in probes]
    assert all(r is not None and r >= 0 for r in rows), f"row estimates must stay valid: {rows=}"
    assert rows == sorted(rows), f"an inverted anchor must not reverse the row estimate: {rows=}"


def test_row_time_map_active_time_compensates_bursts():
    """Burst mode: rows exist only in burst_dt of every bursts_t ⇒ active-time interpolation."""
    from meta_finder import data_proc_funcs as dpf

    t0 = np.datetime64("2024-01-01T00:00:00", "ns")
    row_map = RowTimeMap()
    row_map.seed(t0, t0 + np.timedelta64(1000, "s"), 10_000)
    probe = t0 + np.timedelta64(10, "s")
    plain = row_map.time_to_row(probe)
    row_map.set_active_time(lambda seconds: dpf.burst_active_seconds(seconds, 100, 10))
    burst = row_map.time_to_row(probe)
    assert plain == 100 and burst == 1000, (
        f"a 10 s zoom in a 10/100 s burst is 10x denser than wall time: {plain=} {burst=}"
    )


def test_row_time_map_interpolation_does_not_overflow_int64():
    t0 = np.datetime64("2024-01-01T00:00:00", "ns")
    row_map = RowTimeMap()
    row_map.seed(t0, t0 + np.timedelta64(365, "D"), 10**12)
    target = t0 + np.timedelta64(1, "D")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        row = row_map.time_to_row(target)
    assert row is not None and 0 < row < 10**12, f"overflowed/nonsense row estimate: {row=}"


def _write_processed_tsv(path, start: str, n: int, *, gap: tuple[int, int] | None = None) -> None:
    """Write *n* one-second rows; *gap* = (row, seconds) shifts every later row."""
    time = pd.date_range(start, periods=n, freq="s")
    if gap is not None:
        after, seconds = gap
        time = time[:after].append(time[after:] + pd.Timedelta(seconds=seconds))
    frame = pd.DataFrame(
        {
            "v": np.linspace(1.0, 2.0, n),
            "u": np.linspace(-1.0, 1.0, n),
            "inclination": np.full(n, 5.0),
            "Pressure": np.arange(n, dtype=float),
            "P_counts": np.arange(n, dtype=float) + 1000,
            "Temp": np.full(n, 20.0),
        },
        index=time,
    )
    frame.to_csv(path, sep="\t", index_label="Time")


def test_load_processed_tsv_page_reads_visible_window_and_channels(tmp_path):
    clear_run_cache()
    path = tmp_path / "probe_bin0s@i01.tsv"
    _write_processed_tsv(path, "2024-01-01T00:00:00", 120)
    page = load_processed_tsv_page(
        [path],
        PlotWindow(
            time_start="2024-01-01T00:00:10",
            time_end="2024-01-01T00:01:20",
            max_points=24,
        ),
        use_cache=False,
    )
    assert 0 < page.time.size <= 24, f"TSV page must respect max_points: {page.time.size=}"
    assert page.time_bounds[0].startswith("2024-01-01T00:00:1"), f"{page.time_bounds=}"
    assert {"Vn", "Ve", "Vabs", "Direction", "Inclination", "Pressure"} <= set(page.computed), (
        f"TSV channel mapping incomplete: {sorted(page.computed)=}"
    )
    assert {"P_counts", "Temp"} <= set(page.raw), f"TSV raw channels missing: {sorted(page.raw)=}"
    assert page.decimated is True


def test_load_processed_tsv_page_previews_each_chunk(tmp_path):
    """A long processed read previews cumulatively so the plot fills while it loads."""
    clear_run_cache()
    path = tmp_path / "probe_bin0s@i01.tsv"
    _write_processed_tsv(path, "2024-01-01T00:00:00", 300)
    previews = []
    page = load_processed_tsv_page(
        [path],
        PlotWindow(
            time_start="2024-01-01T00:00:00",
            time_end="2024-01-01T00:04:59",
            max_points=1000,
            page_rows=100,
        ),
        use_cache=False,
        on_partial=previews.append,
    )
    sizes = [p.time.size for p in previews]
    assert len(sizes) == 3, f"one preview per loaded chunk: {sizes=}"
    assert sizes == sorted(sizes) and sizes[-1] <= page.time.size, f"previews are cumulative: {sizes=}"
    assert [p.row_offset for p in previews] == [100, 200, 300], (
        f"previews carry scanned rows for the progress plan: {[p.row_offset for p in previews]=}"
    )
    assert {p.row_count for p in previews} == {100}, "the read chunk size is the progress denominator"


def test_load_processed_tsv_page_seeks_by_the_row_map(tmp_path):
    """A late window must not re-read the whole TSV from its first row."""
    clear_run_cache()
    path = tmp_path / "probe_bin0s@i01.tsv"
    _write_processed_tsv(path, "2024-01-01T00:00:00", 1000)
    get_row_time_map(path).seed("2024-01-01T00:00:00", "2024-01-01T00:16:39", 1000)
    previews = []
    page = load_processed_tsv_page(
        [path],
        PlotWindow(
            time_start="2024-01-01T00:10:00",
            time_end="2024-01-01T00:12:00",
            max_points=100,
            page_rows=100,
        ),
        use_cache=False,
        on_partial=previews.append,
    )
    assert previews and previews[0].row_offset >= 500, (
        f"the read must start near the window, not at row 0: {[p.row_offset for p in previews]=}"
    )
    assert page.time_bounds[0].startswith("2024-01-01T00:10:0"), f"the window is still exact: {page=}"


def test_load_processed_tsv_page_never_skips_the_window_start(tmp_path):
    """A bad row-map estimate is corrected by probe reads before the window read."""
    clear_run_cache()
    path = tmp_path / "probe_bin0s@i01.tsv"
    _write_processed_tsv(path, "2024-01-01T00:00:00", 2000, gap=(1000, 86_400))  # a day without rows
    # A purely linear map over the gapped file puts the first post-gap row ~1000 rows late.
    get_row_time_map(path).seed("2024-01-01T00:00:00", "2024-01-02T00:33:19", 2000)
    page = load_processed_tsv_page(
        [path],
        PlotWindow(
            time_start="2024-01-02T00:16:40",
            time_end="2024-01-02T00:33:19",
            max_points=10_000,
            page_rows=500,
        ),
        use_cache=False,
    )
    assert page.time_bounds[0] == "2024-01-02T00:16:40", (
        f"the window start was skipped by a bad estimate: {page.time_bounds=}"
    )


def test_cancelled_tsv_read_is_not_cached(tmp_path):
    """An aborted read must not leave its partial page in the cache."""
    clear_run_cache()
    path = tmp_path / "probe_bin0s@i01.tsv"
    _write_processed_tsv(path, "2024-01-01T00:00:00", 120)
    window = PlotWindow(time_start="2024-01-01T00:00:00", time_end="2024-01-01T00:01:59", max_points=100)
    cancel = threading.Event()
    cancel.set()
    aborted = load_processed_tsv_page([path], window, cancel=cancel)
    assert not aborted.time.size
    page = load_processed_tsv_page([path], window)  # the same key: must read for real
    assert page.time.size, "the cancelled read poisoned the cache"


def test_load_processed_tsv_page_concatenates_split_files(tmp_path):
    clear_run_cache()
    first = tmp_path / "probe_bin0s@i01_20240101.tsv"
    second = tmp_path / "probe_bin0s@i01_20240102.tsv"
    _write_processed_tsv(first, "2024-01-01T23:59:50", 20)
    _write_processed_tsv(second, "2024-01-02T00:00:00", 20)
    page = load_processed_tsv_page(
        [first, second],
        PlotWindow(
            time_start="2024-01-01T23:59:55",
            time_end="2024-01-02T00:00:10",
            max_points=100,
        ),
        use_cache=False,
    )
    assert 20 <= page.time.size <= 40, f"split TSV window size mismatch: {page.time.size=}"
    assert page.time_bounds[0].startswith("2024-01-01T23:59:5"), f"{page.time_bounds=}"
    assert page.time_bounds[-1].startswith("2024-01-02T00:00:1"), f"{page.time_bounds=}"


@pytest.mark.parametrize(
    "time, expected",
    [
        (np.array([], dtype="datetime64[ns]"), ("", "")),
        (np.array(["NaT", "NaT"], dtype="datetime64[ns]"), ("", "")),
        (
            np.array(["2024-01-01T00:00:30", "NaT", "2024-01-01T00:00:10"], dtype="datetime64[ns]"),
            ("2024-01-01T00:00:10", "2024-01-01T00:00:30"),
        ),
    ],
    ids=["empty", "all-nat", "nat-filtered-unordered"],
)
def test_bounds_iso_seconds_and_empty_sentinel(time, expected):
    actual = xr_plot._bounds(time)
    assert actual == expected, f"{time=}: {expected=!r}, {actual=!r}"
    assert all(type(v) is str for v in actual), f"bounds must be plain str for logging: {actual!r}"
