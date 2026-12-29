"""Run-overlay signature, processed-NC loader and post-Write metadata tests."""

from __future__ import annotations

from datetime import timedelta
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

import tcm.persist as persist_mod
from tcm import config
from tcm._xr import physical, storage
from tcm._xr.plot import (
    PlotWindow,
    clear_cache,
    clear_run_cache,
    load_plot_page,
    load_processed_plot_page,
    processing_signature,
)

_COEFS = {
    "Ag": np.eye(3) * 0.01,
    "Cg": np.zeros(3),
    "Ah": np.eye(3),
    "Ch": np.zeros(3),
    "kVabs": np.array([10.0, -10.0, -10.0, -3.0, 3.0]),
    "kVabs_switch_to_linear": 70.0,
    "azimuth_shift_deg": 0.0,
    "calc_version": "trigonometric(incl)",
}
_CFG = {
    "load": {"read": {"min": {"M": -5}, "max": {"M": 5}}},
    "processing": {
        "nan_out": {"min": {"M": -1}, "max": {"M": 1}},
        "pressure": {"bad_p_at_bursts_starts_period": ""},
        "binning": {"dt_min_binning_proc": "2s"},
    },
}


def _time(n: int, step_s: int = 1) -> np.ndarray:
    return np.datetime64("2024-01-01T00:00:00") + np.arange(n).astype(f"timedelta64[{step_s}s]")


def test_processing_signature_is_stable_and_change_sensitive():
    base = processing_signature(_COEFS, None, _CFG)
    assert base == processing_signature(_COEFS, None, _CFG), (
        "identical processing inputs must produce the same signature"
    )
    changed_coefs = {**_COEFS, "Ag": np.eye(3) * 2}
    changed_filter = {
        **_CFG,
        "processing": {**_CFG["processing"], "nan_out": {"min": {"M": -1}, "max": {"M": 2}}},
    }
    changed_matrix = np.eye(3) * 2
    assert processing_signature(changed_coefs, None, _CFG) != base, "a coefs change must change the signature"
    assert processing_signature(_COEFS, changed_matrix, _CFG) != base, (
        "a zeroing-matrix change must change the signature"
    )
    assert processing_signature(_COEFS, None, changed_filter) != base, (
        "a filter-limit change must change the signature"
    )
    ignored_window = {
        **_CFG,
        "load": {
            "read": {**_CFG["load"]["read"], "time_ranges": ["2024-01-01T00:00:00", "2024-01-01T00:01:00"]}
        },
    }
    assert processing_signature(_COEFS, None, ignored_window) == base, (
        "load.read.time_ranges must not matter for an unchanged noAvg output"
    )
    assert processing_signature(_COEFS, None, ignored_window, include_window=True) != base, (
        "include_window=True must include the configured window"
    )


@pytest.mark.skipif(find_spec("h5netcdf") is None, reason="h5netcdf not available")
def test_load_processed_plot_page_maps_channels_and_bounds(tmp_path, mocker):
    clear_cache()
    clear_run_cache()
    n = 120
    time = _time(n)
    ds = xr.Dataset(
        {
            "v": ("time", np.linspace(0.1, 1.2, n)),
            "u": ("time", np.linspace(-0.5, 0.5, n)),
            "inclination": ("time", np.full(n, 7.0)),
            "Pressure": ("time", np.arange(n, dtype=float)),
            "P_counts": ("time", np.arange(n, dtype=float) + 1000),
            "Temp": ("time", np.full(n, 20.0)),
        },
        coords={"time": time},
    )
    path = tmp_path / "probe.proc_noAvg.nc"
    ds.to_netcdf(path, group="i01")
    prepare = mocker.patch("tcm._xr.plot.prepare_plot_coefs")
    process = mocker.patch("tcm._xr.plot.physical.process")

    window = PlotWindow(
        time_start="2024-01-01T00:00:10",
        time_end="2024-01-01T00:01:20",
        max_points=24,
        page_rows=20,
    )
    page = load_processed_plot_page(path, "i01", window, use_cache=False)
    assert 0 < page.time.size <= 24, f"processed page must respect max_points: {page.time.size=}"
    assert page.decimated is True, "a bounded processed window must report decimation"
    assert page.time_bounds[0].startswith("2024-01-01T00:00:1"), f"{page.time_bounds=}"
    assert {"Vn", "Ve", "Vabs", "Direction", "Inclination", "Pressure"} <= set(page.computed), (
        f"processed mapping incomplete: {sorted(page.computed)}"
    )
    assert {"P_counts", "Temp"} <= set(page.raw), f"processed raw auxiliaries missing: {sorted(page.raw)}"
    selected = np.searchsorted(ds["time"].values, page.time)
    np.testing.assert_allclose(page.computed["Vn"], ds["v"].values[selected])
    np.testing.assert_allclose(page.computed["Ve"], ds["u"].values[selected])
    np.testing.assert_allclose(
        page.computed["Vabs"],
        np.hypot(ds["v"].values[selected], ds["u"].values[selected]),
    )
    prepare.assert_not_called()
    process.assert_not_called()
    clear_run_cache()


@pytest.mark.skipif(find_spec("h5netcdf") is None, reason="h5netcdf not available")
def test_load_processed_plot_page_small_window_not_decimated(tmp_path):
    clear_run_cache()
    n = 50
    path = tmp_path / "probe.proc_noAvg.nc"
    xr.Dataset(
        {"v": ("time", np.ones(n)), "u": ("time", np.zeros(n))},
        coords={"time": _time(n)},
    ).to_netcdf(path, group="i01")
    page = load_processed_plot_page(
        path,
        "i01",
        PlotWindow(max_points=100, page_rows=10),
        use_cache=False,
    )
    assert page.time.size == n, f"a window below the budget must stay full resolution: {page.time.size=}"
    assert page.decimated is False, "small processed windows must not be decimated"


@pytest.mark.skipif(find_spec("h5netcdf") is None, reason="h5netcdf not available")
def test_load_processed_plot_page_keeps_base_cache_separate(tmp_path):
    clear_cache()
    clear_run_cache()
    raw_path = tmp_path / "probe.txt"
    rows = "\n".join(f"2026,1,1,0,0,{i},1,2,3,4,5,6,1000,20.{i},3.7" for i in range(3))
    raw_path.write_text(
        "# tcm sample\nY,M,D,H,M,S,Ax,Ay,Az,Mx,My,Mz,ADC,Tempr,Bat\n" + rows + "\n",
        encoding="utf-8",
    )
    base = load_plot_page(
        raw_path,
        {"coefficients": {"prepare": config.nest_prepare(_COEFS)}},
        PlotWindow(page_rows=100),
        pcid="i_01",
        coefs=_COEFS,
        use_cache=True,
    )
    n = 50
    proc = xr.Dataset(
        {"v": ("time", np.ones(n)), "u": ("time", np.zeros(n))},
        coords={"time": _time(n)},
    )
    proc_path = tmp_path / "probe.proc_noAvg.nc"
    proc.to_netcdf(proc_path, group="i01")
    load_processed_plot_page(
        proc_path,
        "i01",
        PlotWindow(max_points=10, page_rows=10),
        use_cache=True,
    )
    again = load_plot_page(
        raw_path,
        {"coefficients": {"prepare": config.nest_prepare(_COEFS)}},
        PlotWindow(page_rows=100),
        pcid="i_01",
        coefs=_COEFS,
        use_cache=True,
    )
    assert again is base, "overlay cache must not evict the base page cache"
    clear_run_cache()


@pytest.mark.skipif(find_spec("h5netcdf") is None, reason="h5netcdf not available")
def test_load_processed_plot_page_missing_group_is_empty(tmp_path, caplog):
    clear_run_cache()
    path = tmp_path / "probe.proc_noAvg.nc"
    xr.Dataset({"v": ("time", np.ones(3))}, coords={"time": _time(3)}).to_netcdf(path, group="other")
    with caplog.at_level("WARNING"):
        page = load_processed_plot_page(path, "i01", PlotWindow(), use_cache=False)
    assert page.time.size == 0, f"missing group must yield an empty page: {page.time.size=}"
    assert not [r for r in caplog.records if r.levelname == "WARNING"], (
        f"a group absent from a shared output is not an error: {caplog.text}"
    )


def test_persist_publishes_only_meta_after_write(tmp_path, mocker):
    n = 20
    raw = xr.Dataset(
        {"Ax": ("time", np.ones(n)), "Ay": ("time", np.ones(n)), "Az": ("time", np.ones(n))},
        coords={"time": _time(n)},
    )
    processed = xr.Dataset(
        {
            "v": ("time", np.ones(n)),
            "u": ("time", np.zeros(n)),
            "inclination": ("time", np.full(n, 5.0)),
            "Pressure": ("time", np.ones(n)),
        },
        coords={"time": _time(n)},
    )
    path = tmp_path / "probe.proc_noAvg.nc"
    cfg = {
        "load": {"read": {"path": tmp_path / "probe.txt"}},
        "coefficients": {
            "prepare": config.nest_prepare(_COEFS),
            "save": {"raw_db_path": tmp_path / "probe.raw.nc"},
        },
        "processing": {"binning": {"dt_bins": [0], "dt_min_binning_proc": timedelta(seconds=2)}},
        "write": {"nc": {"not_joined_db_path": str(path)}, "tsv": {"text_path": None}},
        "control": {"execution": {"return_": config.Return.END}},
    }
    fake_rt = SimpleNamespace(run_plot_meta=None)
    mocker.patch.object(persist_mod.progress_bridge, "get_runtime", return_value=fake_rt)
    mocker.patch.object(physical, "process", return_value=[processed])
    plot_bundle = mocker.patch.object(physical, "plot_bundle", side_effect=AssertionError("no eager bundle"))
    seen_during_write: list[object] = []

    def _store(*_args, **_kwargs):
        seen_during_write.append(fake_rt.run_plot_meta)
        return path, ""

    mocker.patch.object(storage, "store_processed_incremental", side_effect=_store)
    persist_mod._process_and_persist(
        raw,
        _COEFS,
        cfg,
        "i01",
        has_nc=True,
        run_params_text="test",
    )

    plot_bundle.assert_not_called()
    assert seen_during_write == [None], f"meta must not exist during Write: {seen_during_write=}"
    meta = fake_rt.run_plot_meta
    assert meta is not None and meta.has_noavg and meta.path == path, f"unexpected meta: {meta!r}"
    assert meta.tbl == "i01" and meta.n_rows == n, f"unexpected meta fields: {meta!r}"

    persist_mod._publish_run_plot_meta(
        raw,
        [processed],
        cfg,
        _COEFS,
        None,
        [timedelta(0)],
        "i01",
        has_nc=False,
    )
    blocked = fake_rt.run_plot_meta
    assert blocked.has_noavg is False and blocked.path is None, f"{blocked!r}"
    assert "use_h5" in blocked.reason, f"no_h5 must explain why output is unavailable: {blocked.reason=}"
