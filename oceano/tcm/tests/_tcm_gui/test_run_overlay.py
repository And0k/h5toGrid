"""Source-selector lifecycle: output availability, view preservation and cancel."""

from __future__ import annotations

import threading
import time
from dataclasses import replace

import numpy as np
import pytest

import tcm_gui.sheet.plot as sheet_plot
from tcm._xr.plot import PlotPage, RunPlotMeta, clear_cache, clear_run_cache
from tcm_gui.plot.data import PlotData, PlotSource
from tcm_gui.plot.sources import OutputSource, source_from_path
from tcm_gui.sheet.plot import SheetPlotMixin

_T0 = "2024-01-01T00:00:00"
_T1 = "2024-01-01T00:01:40"


class _FakeSh:
    def __init__(self) -> None:
        self.jobs: dict[str, object] = {}
        self._next = 0

    def winfo_exists(self) -> bool:
        return True

    def _add(self, fn) -> str:
        self._next += 1
        job = f"job{self._next}"
        self.jobs[job] = fn
        return job

    def after(self, _ms, fn):
        return self._add(fn)

    def after_idle(self, fn):
        return self._add(fn)

    def after_cancel(self, job) -> None:
        self.jobs.pop(job, None)

    def run(self, job) -> None:
        self.jobs.pop(job)()


class _FakePlot:
    def __init__(self, xlim=(0.0, 100.0)) -> None:
        self.xlim = xlim
        self.width = 1000
        self.calls: list[tuple[list, bool]] = []
        self.fits = 0
        self.blocked = False
        self.destroyed = False

    def set_series(self, traces, *, reset_view=True):
        self.calls.append((list(traces), reset_view))

    def set_blocked(self, blocked: bool) -> None:
        self.blocked = blocked

    def fit_y(self) -> None:
        self.fits += 1

    def destroy(self) -> None:
        self.destroyed = True


class _FakeSheet(SheetPlotMixin):
    def __init__(self, path, *, plot_cfg=None, use_h5="auto") -> None:
        self._cfg = {
            "raw": {"path": str(path)},
            "control": {"execution": {"use_h5": use_h5}, "plot": dict(plot_cfg or {})},
        }
        self.sh = _FakeSh()
        self._init_plot()
        self._plot_active = True
        self._time_plot = _FakePlot()
        self.ready = 0

    def _notify_plot_ready(self) -> None:
        self.ready += 1


def _page() -> PlotPage:
    return PlotPage(
        time=np.array([_T0], dtype="datetime64[s]"),
        raw={"Ax": np.array([1.0])},
        computed={"Ve": np.array([1.0]), "Vn": np.array([2.0])},
        time_bounds=(_T0, _T1),
        decimated=False,
        has_prev=False,
        has_next=False,
    )


def _base_data(path) -> PlotData:
    return PlotData(
        path=path,
        time=np.array([_T0], dtype="datetime64[s]"),
        raw={"Ax": np.array([1.0])},
        computed={"Ve": np.array([1.0]), "Vn": np.array([2.0])},
        row_count=1,
    )


def _meta(signature: str, path) -> RunPlotMeta:
    return RunPlotMeta(signature=signature, path=path, tbl="i01", has_noavg=True, n_rows=100)


def _output_nc(path, tbl: str = "i01", *, mode: str = "w"):
    """Minimal processed NC with a real probe group holding a time dimension."""
    h5py = pytest.importorskip("h5py")
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, mode) as f:
        f.create_group(tbl).create_dataset("time", data=np.array([0], dtype="int64"))
    return path


@pytest.fixture(autouse=True)
def _clear_plot_caches():
    clear_cache()
    clear_run_cache()
    yield
    clear_cache()
    clear_run_cache()


def test_run_begin_and_end_keep_bitmap_and_view(tmp_path, mocker):
    sheet = _FakeSheet(tmp_path / "probe.txt", plot_cfg={"run_overlay": "on"})
    sheet._plot_data = _base_data(tmp_path / "probe.txt")
    sheet._plot_page_signature = "same"
    request = mocker.patch.object(sheet, "_request_page")
    sheet._begin_run_plot()
    assert sheet._time_plot.destroyed is False, "Run begin must freeze, not destroy, the bitmap"
    assert sheet._time_plot.blocked is True, "Run begin must block gestures"
    sheet._end_run_plot(_meta("same", tmp_path / "probe.proc_noAvg.nc"))
    assert sheet._time_plot.destroyed is False, "Run end must keep the bitmap"
    assert sheet._time_plot.blocked is False, "Run end must restore gestures"
    sheet.sh.run(next(iter(sheet.sh.jobs)))
    assert request.call_args.kwargs["reset_view"] is False, "post-Run reload must preserve xlim/ylim"


def test_output_is_default_source_when_available(tmp_path):
    path = tmp_path / "probe.proc_noAvg.nc"
    _output_nc(path)
    sheet = _FakeSheet(tmp_path / "probe.txt", plot_cfg={"run_overlay": "on"})
    sheet._run_plot_meta = _meta("run", path)
    sheet._recompute_output_state()
    sheet._ensure_plot_source()
    assert sheet._plot_source is PlotSource.OUTPUT, "an available output is the default source"


def test_output_source_is_default_when_signature_equal(tmp_path):
    path = tmp_path / "probe.proc_noAvg.nc"
    _output_nc(path)
    sheet = _FakeSheet(tmp_path / "probe.txt", plot_cfg={"run_overlay": "on"})
    sheet._plot_data = _base_data(tmp_path / "probe.txt")
    sheet._plot_page_signature = "same"
    sheet._plot_active = False
    sheet._end_run_plot(_meta("same", path))
    assert sheet._plot_source is PlotSource.OUTPUT, "an existing output remains the default source"


def test_output_source_selected_after_changed_run_and_view_preserved(tmp_path, mocker):
    path = tmp_path / "probe.proc_noAvg.nc"
    _output_nc(path)
    sheet = _FakeSheet(tmp_path / "probe.txt", plot_cfg={"run_overlay": "on"})
    sheet._plot_data = _base_data(tmp_path / "probe.txt")
    sheet._plot_page_signature = "base"
    request = mocker.patch.object(sheet, "_request_page")
    output = mocker.patch.object(sheet, "_request_output_page")
    sheet._end_run_plot(_meta("run", path))
    assert sheet._plot_source is PlotSource.OUTPUT, "a changed Run must select the output source"
    sheet._refresh_time_plot(preserve=True)
    output.assert_called_once()
    request.assert_not_called()
    assert sheet._time_plot.destroyed is False, "preserve refresh must keep the bitmap"


def test_no_h5_output_is_not_offered(tmp_path, mocker):
    path = tmp_path / "probe.proc_noAvg.nc"
    _output_nc(path)
    sheet = _FakeSheet(tmp_path / "probe.txt", plot_cfg={"run_overlay": "on"}, use_h5="off")
    sheet._run_plot_meta = _meta("run", path)
    sheet._recompute_output_state()
    assert sheet._plot_output_available is False
    assert "use_h5=off" in sheet._plot_output_reason, f"{sheet._plot_output_reason=}"
    assert "use_h5=off" in sheet._plot_legend_reason(), "the legend must explain the missing output"
    assert PlotSource.OUTPUT not in sheet._plot_source_options(), "no_h5 must hide the output entry"
    request = mocker.patch.object(sheet, "_request_output_page")
    sheet._set_plot_source(PlotSource.OUTPUT)
    request.assert_not_called()


def test_output_source_requires_the_probe_group(tmp_path):
    path = _output_nc(tmp_path / "probe.proc_noAvg.nc", tbl="i99")
    sheet = _FakeSheet(tmp_path / "probe.txt", plot_cfg={"run_overlay": "on"})
    sheet._run_plot_meta = _meta("run", path)
    sheet._recompute_output_state()
    assert sheet._plot_output_available is False, "a shared file without this probe group is not data"
    assert "i01" in sheet._plot_output_reason, f"{sheet._plot_output_reason=}"
    assert PlotSource.OUTPUT not in sheet._plot_source_options()


def test_output_guard_auto_skips_and_on_forces(tmp_path, mocker):
    path = tmp_path / "probe.proc_noAvg.nc"
    _output_nc(path)
    sheet = _FakeSheet(
        tmp_path / "probe.txt",
        plot_cfg={"run_overlay": "auto", "run_overlay_min_free_mb": 1_000_000},
    )
    sheet._run_plot_meta = _meta("run", path)
    mocker.patch.object(sheet_plot.gui_memory, "available_ram_bytes", return_value=1_000_000)
    sheet._recompute_output_state()
    assert sheet._plot_output_available is False and "needs" in sheet._plot_output_reason, (
        f"auto guard must expose a reason: {sheet._plot_output_reason=}"
    )
    sheet._cfg["control"]["plot"]["run_overlay"] = "on"
    sheet._recompute_output_state()
    assert sheet._plot_output_available is True, "explicit on must bypass the RAM guard"


def test_output_without_channels_falls_back_to_base(tmp_path):
    sheet = _FakeSheet(tmp_path / "probe.txt", plot_cfg={"run_overlay": "on"})
    sheet._plot_data = _base_data(tmp_path / "probe.txt")
    sheet._plot_source = PlotSource.OUTPUT
    sheet._plot_output_data = PlotData(
        path=tmp_path / "probe.proc_noAvg.nc",
        time=np.array([_T0], dtype="datetime64[s]"),
        raw={},
        computed={},
        row_count=1,
    )
    assert sheet._plot_visible_data() is sheet._plot_data, "an empty output must not blank the plot"
    sheet._plot_selected = {"Ve"}
    sheet._render_traces(reset_view=False)
    assert [trace.label for trace in sheet._time_plot.calls[-1][0]] == ["u"], "base traces must survive"


def test_source_switch_keeps_view_and_uses_output_traces(tmp_path, mocker):
    path = tmp_path / "probe.proc_noAvg.nc"
    sheet = _FakeSheet(tmp_path / "probe.txt", plot_cfg={"run_overlay": "on"})
    sheet._plot_data = _base_data(tmp_path / "probe.txt")
    sheet._plot_output_data = _base_data(path)
    sheet._plot_output_path = path
    sheet._plot_output_available = True
    sheet._plot_source = PlotSource.LIVE_CALC
    sheet._plot_selected = {"Ve"}
    mocker.patch.object(sheet, "_request_output_page")
    sheet._set_plot_source(PlotSource.OUTPUT)
    traces, reset_view = sheet._time_plot.calls[-1]
    assert [trace.label for trace in traces] == ["u", "v"], (
        f"output starts from its first two channels: {traces=}"
    )
    assert reset_view is False, "source switch must not reset xlim/ylim"


def test_source_switch_fits_y_to_the_new_group(tmp_path):
    sheet = _FakeSheet(tmp_path / "probe.txt")
    sheet._plot_data = _base_data(tmp_path / "probe.txt")
    sheet._plot_source = PlotSource.LIVE_CALC
    sheet._plot_selected = {"Ve"}
    sheet._time_plot.xlim = None  # no page request: this pins the fit call only
    sheet._set_plot_source(PlotSource.RAW)
    assert sheet._time_plot.fits == 1, "switching source must fit Y to the selected data"


def test_source_switch_defers_fit_until_the_page_settles(tmp_path, mocker):
    sheet = _FakeSheet(tmp_path / "probe.txt")
    sheet._plot_data = _base_data(tmp_path / "probe.txt")
    sheet._plot_source = PlotSource.LIVE_CALC
    sheet._plot_selected = {"Ve"}
    sheet._time_plot.xlim = (0.0, 100.0)
    mocker.patch.object(
        sheet, "_request_page", side_effect=lambda *_a, **_k: setattr(sheet, "_plot_loading", True)
    )
    sheet._set_plot_source(PlotSource.RAW)
    assert sheet._plot_fit_y_pending, "a page load must keep the source-switch fit pending"
    assert sheet._time_plot.fits == 0, "fitting before the page settles would use the wrong X"
    sheet._consume_pending_fit_y()
    assert sheet._time_plot.fits == 1, "the settled page must fit Y once"
    sheet._plot_fit_y_pending = True
    sheet._on_view_changed((1.0, 2.0))
    assert not sheet._plot_fit_y_pending, "a user gesture must cancel the deferred fit"


def test_parameter_click_fits_y_only_without_shift(tmp_path):
    sheet = _FakeSheet(tmp_path / "probe.txt")
    sheet._plot_data = _base_data(tmp_path / "probe.txt")
    sheet._plot_source = PlotSource.LIVE_CALC
    sheet._set_plot_selection({"Ve", "Vn"}, fit_y=True)
    assert sheet._time_plot.fits == 1, "a plain parameter click must fit Y"
    sheet._set_plot_selection({"Ve"}, fit_y=False)
    assert sheet._time_plot.fits == 1, "Shift-click must keep the current Y scale"


def test_output_worker_cancelled_on_run_begin(tmp_path, mocker):
    started, release, loaded = threading.Event(), threading.Event(), threading.Event()

    def _load(*_args, **_kwargs):
        started.set()
        release.wait(2.0)
        loaded.set()
        return _page()

    sheet = _FakeSheet(tmp_path / "probe.txt", plot_cfg={"run_overlay": "on"})
    sheet._plot_output_path = tmp_path / "probe.proc_noAvg.nc"
    sheet._plot_output_available = True
    sheet._plot_source = PlotSource.OUTPUT
    mocker.patch.object(sheet_plot, "load_processed_plot_page", _load)
    sheet._request_output_page()
    assert started.wait(1.0), "output worker must start"
    assert sheet._plot_output_loading is True, "output request must mark the loader busy"

    sheet._begin_run_plot()
    release.set()
    time.sleep(0.25)
    assert loaded.is_set() is True, "test worker must return after release"
    assert sheet._plot_output_loading is False, "Run begin must clear the output busy flag"
    assert sheet._plot_output_queue.empty(), "cancelled output result must be discarded"


def test_discover_output_sources_lists_existing_tsv_after_scan(tmp_path):
    from tcm_gui.plot.sources import discover_output_sources

    text = tmp_path / "20240101_bin0s@i01_20240101.tsv"
    text.write_text("Time\tv\tu\n2024-01-01T00:00:00\t1\t2\n", encoding="ascii")
    cfg = {
        "raw": {"path": str(tmp_path / "@i01.txt")},
        "write": {"tsv": {"text_path": str(tmp_path)}},
        "processing": {"binning": {"dt_bins": [0], "dt_bins_min_save_text": 0}},
        "control": {"execution": {"use_h5": "off"}},
    }
    sources = discover_output_sources(cfg, "i01")
    assert any(source.kind == "tsv" and source.paths[0] == text for source in sources), (
        f"existing TSV must be discovered without a journal: {sources=}"
    )


def test_tsv_is_automatic_only_without_nc(tmp_path):
    from tcm import plan
    from tcm_gui.plot.sources import discover_output_sources

    nc = _output_nc(tmp_path / "probe.proc_noAvg.nc")
    text = tmp_path / "20240101_bin0s@i01_20240101.tsv"
    text.write_text("Time\tv\tu\n2024-01-01T00:00:00\t1\t2\n", encoding="ascii")
    cfg = {
        "raw": {"path": str(tmp_path / "@i01.txt")},
        "write": {
            "nc": {"not_joined_db_path": str(nc)},
            "tsv": {"text_path": str(tmp_path)},
        },
        "processing": {"binning": {"dt_bins": [0], "dt_bins_min_save_text": 0}},
        "control": {"execution": {"use_h5": "auto"}},
    }
    if not plan.resolve(cfg).has_nc:
        pytest.skip("HDF5 backend unavailable")
    sources = discover_output_sources(cfg, "i01")
    assert sources[0].kind == "nc" and sources[0].bin_s == 0, (
        f"equally resolved noAvg NC must beat TSV, not be replaced by newer TSV: {sources=}"
    )
    cfg["write"]["nc"]["not_joined_db_path"] = str(tmp_path / "missing.proc_noAvg.nc")
    sources = discover_output_sources(cfg, "i01")
    assert [source.kind for source in sources] == ["tsv"], (
        f"TSV must remain the fallback when no NC result exists: {sources=}"
    )
    cfg["control"]["execution"]["use_h5"] = "off"
    sources = discover_output_sources(cfg, "i01")
    assert [source.kind for source in sources] == ["tsv"], f"no_h5 must fall back to TSV: {sources=}"


def test_best_resolution_precedes_nc_kind(tmp_path):
    from tcm_gui.plot.sources import discover_output_sources

    avg = _output_nc(tmp_path / "avg.proc.nc", "i01bin60s")
    text = tmp_path / "20240101_bin0s@i01_20240101.tsv"
    text.write_text("Time\tv\tu\n2024-01-01T00:00:00\t1\t2\n", encoding="ascii")
    cfg = {
        "raw": {"path": str(tmp_path / "@i01.txt")},
        "write": {
            "nc": {"avg_db_path": str(avg)},
            "tsv": {"text_path": str(tmp_path)},
        },
        "processing": {"binning": {"dt_bins": [0, 60], "dt_bins_min_save_text": 0}},
        "control": {"execution": {"use_h5": "on"}},
    }
    sources = discover_output_sources(cfg, "i01")
    assert sources[0].kind == "tsv" and sources[0].bin_s == 0, (
        f"the finest available result must be first; NC only wins a resolution tie: {sources=}"
    )


def test_custom_nc_source_searches_only_the_current_probe(tmp_path):
    shared = _output_nc(tmp_path / "shared.proc.nc", "i01")
    _output_nc(shared, "i99bin1s", mode="a")
    source = source_from_path(shared, "i01")
    assert source is not None and source.tbl == "i01", (
        f"custom NC must pick the current probe group, not another probe: {source=}"
    )
    other = _output_nc(tmp_path / "other.proc.nc", "i99")
    assert source_from_path(other, "i01") is None, "a file without the current probe is not selectable"


def test_stage_tree_files_fill_the_source_list(tmp_path):
    path = _output_nc(tmp_path / "stage.proc_noAvg.nc")
    sheet = _FakeSheet(tmp_path / "probe.txt", plot_cfg={"run_overlay": "on"})
    sheet._page_stem = "probe@i01"
    sheet.plot_extra_files = lambda: (str(path),)
    sheet._recompute_output_state()
    assert any(source.paths[0] == path for source in sheet._plot_output_sources), (
        f"a file already shown in the stage tree must reach the dropdown: {sheet._plot_output_sources=}"
    )


def test_relative_out_path_resolves_like_stage_tree(tmp_path):
    from tcm import paths
    from tcm_gui.plot.sources import discover_output_sources

    input_path = tmp_path / "r" / "@i01.txt"
    input_path.parent.mkdir(parents=True)
    cfg = {
        "raw": {"path": str(input_path)},
        "write": {"nc": {"not_joined_db_path": "relative.proc_noAvg.nc"}},
        "processing": {"binning": {"dt_bins": [0]}},
        "control": {"execution": {"use_h5": "on"}},
    }
    expected = paths.PathLayout.from_cfg(cfg).resolve("not_joined_db")
    _output_nc(expected, "i01")
    sources = discover_output_sources(cfg, "i01")
    assert any(source.paths[0] == expected for source in sources), (
        f"relative out path must resolve against proc_dir like the stage tree: {expected=} {sources=}"
    )


def test_custom_source_item_opens_and_selects_nc(tmp_path, mocker):
    path = _output_nc(tmp_path / "custom.proc_noAvg.nc")
    sheet = _FakeSheet(tmp_path / "probe.txt", plot_cfg={"run_overlay": "on"})
    sheet._run_plot_meta = _meta("run", path)
    mocker.patch.object(sheet_plot.filedialog, "askopenfilename", return_value=str(path))
    request = mocker.patch.object(sheet, "_request_output_page")
    sheet._set_plot_source(PlotSource.CUSTOM)
    assert sheet._plot_source is PlotSource.OUTPUT, "the chosen custom file becomes the active source"
    assert sheet._plot_output_source is not None and sheet._plot_output_source.paths[0] == path, (
        f"custom source path mismatch: {sheet._plot_output_source=}"
    )
    assert PlotSource.CUSTOM in sheet._plot_source_options(), "the picker entry stays available"
    request.assert_called_once()


def test_source_options_include_result_file(tmp_path):
    text = tmp_path / "20240101_bin0s@i01_20240101.tsv"
    text.write_text("Time\tv\tu\n2024-01-01T00:00:00\t1\t2\n", encoding="ascii")
    sheet = _FakeSheet(tmp_path / "@i01.txt", plot_cfg={"run_overlay": "on"}, use_h5="off")
    sheet._cfg["write"] = {"tsv": {"text_path": str(tmp_path)}}
    sheet._cfg["processing"] = {"binning": {"dt_bins": [0], "dt_bins_min_save_text": 0}}
    sheet._recompute_output_state()
    options = sheet._plot_source_options()
    assert PlotSource.RAW in options and PlotSource.LIVE_CALC in options, f"{options=}"
    assert any(
        isinstance(key, OutputSource) and sheet_plot._S["plot.source.result"] in label
        for key, label in options.items()
    ), f"{options=}"


def test_no_h5_still_offers_existing_tsv_result(tmp_path):
    text = tmp_path / "20240101_bin0s@i01_20240101.tsv"
    text.write_text("Time\tv\tu\n2024-01-01T00:00:00\t1\t2\n", encoding="ascii")
    sheet = _FakeSheet(tmp_path / "@i01.txt", plot_cfg={"run_overlay": "on"}, use_h5="off")
    sheet._cfg["write"] = {"tsv": {"text_path": str(tmp_path)}}
    sheet._cfg["processing"] = {"binning": {"dt_bins": [0], "dt_bins_min_save_text": 0}}
    sheet._recompute_output_state()
    assert sheet._plot_output_available is True, "TSV must remain available without HDF5"
    assert any(
        label.startswith(f"{sheet_plot._S['plot.source.result']}: ")
        for label in sheet._plot_source_options().values()
    )


def test_output_worker_dispatches_tsv_source(tmp_path, mocker):
    path = tmp_path / "20240101_bin0s@i01.tsv"
    path.write_text("Time\tv\tu\n2024-01-01T00:00:00\t1\t2\n", encoding="ascii")
    sheet = _FakeSheet(tmp_path / "@i01.txt", plot_cfg={"run_overlay": "on"})
    source = OutputSource(kind="tsv", paths=(path,), tbl="i01", bin_s=0)
    sheet._plot_output_source = source
    sheet._plot_output_path = path
    sheet._plot_output_sources = (source,)
    sheet._plot_output_available = True
    sheet._plot_source = PlotSource.OUTPUT
    sheet._time_plot = _FakePlot((0.0, 100.0))
    loader = mocker.patch.object(sheet_plot, "load_processed_tsv_page", return_value=_page())
    spawn = mocker.patch.object(sheet_plot.gui_threads, "spawn", side_effect=lambda target: target())
    sheet._request_output_page()
    loader.assert_called_once()
    spawn.assert_called_once()
    sheet._poll_output_page()
    assert sheet._plot_output_data is not None, "TSV output page must become the displayed data"


def _output_sheet(tmp_path, text):
    """Sheet whose plot is owned by one TSV output source over the first test page."""
    sheet = _FakeSheet(tmp_path / "@i01.txt", plot_cfg={"run_overlay": "on"})
    source = OutputSource(kind="tsv", paths=(text,), tbl="i01", bin_s=0)
    sheet._plot_output_source = source
    sheet._plot_output_path = text
    sheet._plot_output_sources = (source,)
    sheet._plot_output_available = True
    sheet._plot_source = PlotSource.OUTPUT
    sheet._plot_active = True
    sheet._time_plot = _FakePlot(
        (np.datetime64(_T0, "ns").astype("int64") / 1e9, np.datetime64(_T1, "ns").astype("int64") / 1e9)
    )
    return sheet


def test_settled_output_page_identical_to_its_preview_is_not_rendered(tmp_path, mocker):
    """The preview already drew the settled page: a second full redraw is pure latency."""
    text = tmp_path / "20240101_bin0s@i01.tsv"
    text.write_text("Time\tv\tu\n2024-01-01T00:00:00\t1\t2\n", encoding="ascii")
    sheet = _output_sheet(tmp_path, text)
    render = mocker.patch.object(sheet, "_render_traces")
    requested, page = sheet._output_window(), _page()
    sheet._plot_output_token = 3
    sheet._plot_output_loading = True
    sheet._plot_output_queue.put((3, requested, page, True))
    sheet._poll_output_page()
    assert render.call_count == 1, f"the preview must render: {render.call_count=}"
    sheet._plot_output_loading = True
    sheet._plot_output_queue.put((3, requested, page, False))
    sheet._poll_output_page()
    assert render.call_count == 1, f"an identical settled page must not redraw: {render.call_count=}"


def test_output_preview_reports_chunk_progress(tmp_path, mocker):
    """A TSV preview carries scanned rows, so the stage bar gets a real fraction."""
    text = tmp_path / "20240101_bin0s@i01.tsv"
    rows = "\n".join(f"2024-01-01T00:{i // 60:02d}:{i % 60:02d}\t1\t2" for i in range(100))
    text.write_text(f"Time\tv\tu\n{rows}\n", encoding="ascii")
    sheet = _output_sheet(tmp_path, text)
    seen: list[tuple[int, int]] = []
    sheet.on_plot_progress = lambda done, total: seen.append((done, total))
    mocker.patch.object(sheet, "_apply_partial")
    mocker.patch.object(sheet, "_schedule_output_poll")
    page = replace(_page(), row_offset=50, row_count=1)
    sheet._plot_output_token = 4
    sheet._plot_output_loading = True
    sheet._plot_output_queue.put((4, sheet._output_window(), page, True))
    sheet._poll_output_page()
    assert seen and seen[0][0] == 50 and seen[0][1] >= 2, f"the chunk plan must reach the bar: {seen=}"
