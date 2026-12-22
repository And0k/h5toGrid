"""The calibration ellipsoid pane — geometry, threading and staleness.

The surface is checked against the equation it claims to draw
(``||gain @ (x - bias)|| == 1``) rather than against picture bytes, so the
property is asserted even though rendering is left to Task L.
"""

from __future__ import annotations

import threading
from dataclasses import fields as dc_fields

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from mult import calib_pane
from mult.lab import LabSession
from mult.shell import Shell as _Shell

CHANNELS = ("A", "M")


def _cloud_ds(n: int = 60) -> xr.Dataset:
    """Both sensor triples as unit-ish vectors, the shape a real window has."""
    rng = np.random.default_rng(3)
    v = rng.normal(size=(3, n))
    v /= np.linalg.norm(v, axis=0)
    return xr.Dataset(
        {f"{c}{a}": ("time", v[i] * 0.5 + 0.05 * i) for c in "AM" for i, a in enumerate("xyz")},
        coords={"time": pd.date_range("2024-01-01", periods=n, freq="s")},
    )


def _fake_result():
    """The fields the pane reads, with no pipeline call behind them."""
    import types

    return types.SimpleNamespace(
        gain=np.eye(3),
        bias=np.zeros((3, 1)),
        inlier_mask=np.ones(5, dtype=bool),
        n_inliers=5,
        n_outliers=0,
        residual_median=0.0,
        residual_p95=0.0,
    )


def _drain(shell) -> list:
    out, q = [], shell.result_queue
    while not q.empty():
        out.append(q.get_nowait())
    return out


class TestSurface:
    def test_every_point_satisfies_the_equation_the_pane_draws(self):
        """``||gain @ (x - bias)|| == 1`` — the surface's defining property."""
        gain = np.array([[1.2, 0.1, 0.0], [0.0, 0.9, 0.05], [0.02, 0.0, 1.1]])
        bias = np.array([[0.3], [-0.2], [0.1]])
        pts = calib_pane.sphere_surface(gain, bias, n_theta=9, n_phi=7)
        assert np.allclose(np.linalg.norm(gain @ (pts - bias.ravel()[:, None]), axis=0), 1.0)

    @pytest.mark.parametrize("shape", [(3, 1), (3,)])
    def test_a_column_or_flat_bias_is_accepted(self, shape):
        """``CalibrationResult.bias`` is ``(3, 1)``; the pane must not assume ``(3,)``."""
        pts = calib_pane.sphere_surface(np.eye(3), np.zeros(shape), n_theta=5, n_phi=4)
        assert pts.shape[0] == 3

    def test_identity_gain_is_a_unit_sphere_about_the_origin(self):
        pts = calib_pane.sphere_surface(np.eye(3), np.zeros((3, 1)), n_theta=13, n_phi=11)
        assert np.allclose(np.linalg.norm(pts, axis=0), 1.0)

    def test_the_mesh_size_is_the_one_asked_for(self):
        pts = calib_pane.sphere_surface(np.eye(3), np.zeros((3, 1)), n_theta=5, n_phi=4)
        assert pts.shape == (3, 5 * 4)


class TestStride:
    @staticmethod
    def _cloud(n: int):
        pts = np.arange(3 * n, dtype=float).reshape(3, n)
        mask = np.ones(n, dtype=bool)
        mask[::7] = False
        return pts, mask

    def test_a_small_cloud_keeps_every_sample_of_each_class(self):
        """Nothing is thinned below the limit — and *both* classes come back."""
        pts, mask = self._cloud(10)
        kept, rejected = calib_pane.stride(pts, mask, limit=1000)
        assert kept.shape[1] == int(mask.sum()) and rejected.shape[1] == int((~mask).sum())

    def test_a_large_cloud_is_capped(self):
        pts, mask = self._cloud(10_000)
        kept, rejected = calib_pane.stride(pts, mask, limit=calib_pane.SCATTER_MAX)
        assert kept.shape[1] <= calib_pane.SCATTER_MAX and rejected.shape[1] <= calib_pane.SCATTER_MAX

    def test_a_lone_rejected_point_survives_the_culling(self):
        """Rejected points drawn faintly are how ``mad_threshold`` is tuned — a cloud
        that culled them all would report a perfect fit with nothing on screen."""
        pts = np.arange(3 * 10_000, dtype=float).reshape(3, 10_000)
        mask = np.ones(10_000, dtype=bool)
        mask[4321] = False  # one rejection in a large cloud
        _kept, rejected = calib_pane.stride(pts, mask, limit=500)
        assert rejected.shape == (3, 1)
        assert np.array_equal(rejected[:, 0], pts[:, 4321])

    def test_each_class_is_thinned_by_its_own_size(self):
        """A step sized for the whole cloud would cull the rejected class to nothing."""
        pts, mask = self._cloud(10_000)  # ~1 429 rejected, 8 571 kept
        _, rejected = calib_pane.stride(pts, mask, limit=500)
        assert rejected.shape[1] == 500, "the rejected class gets its own budget"

    def test_the_first_and_last_samples_are_kept(self):
        """The ends of a window are where a drift is visible."""
        pts, _mask = self._cloud(10_000)
        kept, _ = calib_pane.stride(pts, np.ones(10_000, dtype=bool), limit=100)
        assert np.array_equal(kept[:, 0], pts[:, 0]) and np.array_equal(kept[:, -1], pts[:, -1])


class TestPipelineConfig:
    def test_only_the_slider_backed_fields_differ_from_the_schema_defaults(self):
        """Everything else must stay what Run uses, or the pane is a second config."""
        from tcm.calibration.pipeline import PipelineConfig

        cfg = calib_pane.pipeline_config(mad_threshold=2.5, n_iterations=3)
        defaults = PipelineConfig()
        touched = {f.name for f in dc_fields(cfg) if getattr(cfg, f.name) != getattr(defaults, f.name)}
        assert touched == {"mad_threshold", "n_iterations"}

    def test_the_values_the_sliders_hold_reach_the_config(self):
        cfg = calib_pane.pipeline_config(robust=False, mad_threshold=7.5, weighted=False)
        assert (cfg.robust, cfg.weighted, cfg.mad_threshold) == (False, False, 7.5)


class TestOffThreadFit:
    def test_the_fit_does_not_run_on_the_calling_thread(self, monkeypatch):
        """20 s at the point budget — on the event loop this freezes the workbench."""
        threads: list[str] = []
        entered, release = threading.Event(), threading.Event()

        def _slow(*_a, **_k):
            threads.append(threading.current_thread().name)
            entered.set()
            release.wait(5)
            return _fake_result()

        monkeypatch.setattr("mult.calib_fit.fit", _slow)
        shell, session, state = _Shell(), LabSession(), calib_pane.FitState()
        session.ds_raw = _cloud_ds()
        calib_pane.want_fit(shell, session, state, calib_pane.FitRequest("A"))
        try:
            assert entered.wait(5), "the fit never started"
            assert _drain(shell) == []  # still running: submitted, not synchronous
        finally:
            release.set()
            shell.await_idle()
        assert threads[0] != threading.current_thread().name

    def test_the_result_arrives_tagged_for_the_fit(self):
        """``Shell.submit``'s tag routes the result; a preview tag would be adopted as a preview."""
        shell, session, state = _Shell(), LabSession(), calib_pane.FitState()
        session.ds_raw = _cloud_ds()
        calib_pane.want_fit(shell, session, state, calib_pane.FitRequest("A"))
        calib_pane.pump_fit(shell, session, state)
        shell.await_idle()
        ((kind, (gen, result)),) = _drain(shell)
        assert kind == calib_pane.FIT_TAG
        assert gen == session.generation and result.gain.shape == (3, 3)

    def test_the_kernel_receives_the_configuration_the_sliders_hold(self, monkeypatch):
        """Not merely that a widget moved — the kernel must see the new config."""
        seen: list = []
        monkeypatch.setattr(
            "mult.calib_fit.fit", lambda _ds, _ch, cfg, **_k: (seen.append(cfg), _fake_result())[1]
        )
        shell, session, state = _Shell(), LabSession(), calib_pane.FitState()
        session.ds_raw = _cloud_ds()
        calib_pane.want_fit(
            shell, session, state, calib_pane.FitRequest("M", calib_pane.pipeline_config(mad_threshold=3.25))
        )
        calib_pane.pump_fit(shell, session, state)
        shell.await_idle()
        assert seen[0].mad_threshold == 3.25

    def test_a_drag_replaces_the_pending_fit_instead_of_queueing_it(self, monkeypatch):
        """Newest wins: the pane converges on where the slider was left."""
        monkeypatch.setattr("mult.calib_fit.fit", lambda *_a, **_k: _fake_result())
        shell, state = _Shell(), calib_pane.FitState()
        session = LabSession()
        session.ds_raw = _cloud_ds()
        gate = threading.Event()
        shell.submit(gate.wait, 5)  # a fit is already running: the next two must coalesce
        calib_pane.want_fit(shell, session, state, calib_pane.FitRequest("A"))
        calib_pane.want_fit(
            shell, session, state, calib_pane.FitRequest("M", calib_pane.pipeline_config(mad_threshold=9.0))
        )
        assert (state.pending.channel, state.pending.cfg.mad_threshold) == ("M", 9.0)
        gate.set()
        shell.await_idle()

    def test_a_refused_submit_puts_the_request_back(self, monkeypatch):
        """Dropping it is silent: the pane simply stops updating and says nothing."""
        monkeypatch.setattr("mult.calib_fit.fit", lambda *_a, **_k: _fake_result())
        shell, session, state = _Shell(), LabSession(), calib_pane.FitState()
        session.ds_raw = _cloud_ds()
        gate = threading.Event()
        threading.Thread(target=gate.wait, args=(5,), daemon=True).start()  # occupy the worker
        shell.submit(gate.wait, 5)
        calib_pane.want_fit(shell, session, state, calib_pane.FitRequest("A"))
        assert calib_pane.pump_fit(shell, session, state) is False
        assert state.pending is not None, "the request was lost"
        gate.set()
        shell.await_idle()

    def test_no_window_means_no_fit_is_requested(self):
        state = calib_pane.FitState()
        calib_pane.want_fit(_Shell(), LabSession(), state, calib_pane.FitRequest("A"))
        assert calib_pane.pump_fit(_Shell(), LabSession(), state) is False
        assert state.pending is None

    def test_the_fit_reads_the_loaded_window_not_the_file(self):
        """The point-budget decision: one read, shared by every pane."""
        shell, session, state = _Shell(), LabSession(), calib_pane.FitState()
        session.ds_raw = _cloud_ds()
        calib_pane.want_fit(shell, session, state, calib_pane.FitRequest("A"))
        calib_pane.pump_fit(shell, session, state)
        shell.await_idle()
        gen, result = _drain(shell)[0][1]
        assert calib_pane.adopt_fit(session, state, gen, result) is True
        assert state.last_good is result


class TestStaleness:
    def test_a_stale_fit_is_dropped(self):
        """Changing probe mid-fit would otherwise leave the old ellipsoid on screen."""
        session, state = LabSession(), calib_pane.FitState()
        gen = session.bump()
        session.bump()  # the window moved on
        assert calib_pane.adopt_fit(session, state, gen, _fake_result()) is False
        assert state.last_good is None

    def test_a_current_fit_is_kept(self):
        session, state = LabSession(), calib_pane.FitState()
        result = _fake_result()
        assert calib_pane.adopt_fit(session, state, session.generation, result) is True
        assert state.last_good is result


class TestPane:
    def test_the_pane_builds(self):
        pytest.importorskip("panel", reason="panel is not in this environment")
        pane = calib_pane.build_calib_pane(shell=_Shell(), session=LabSession(), state=calib_pane.FitState())
        assert pane is not None

    def test_without_a_window_it_shows_its_placeholder(self):
        pytest.importorskip("panel", reason="panel is not in this environment")
        session, state = LabSession(), calib_pane.FitState()
        pane = calib_pane.build_calib_pane(shell=_Shell(), session=session, state=state)
        calib_pane.show_placeholder(pane, session, state)
        assert calib_pane.message(pane)

    def test_a_raising_fit_keeps_the_last_good_ellipsoid(self, monkeypatch):
        """A slider that raises repeatedly must not empty the pane each time."""
        pytest.importorskip("panel", reason="panel is not in this environment")
        session, state = LabSession(), calib_pane.FitState()
        state.last_good = good = _fake_result()
        session.ds_raw = _cloud_ds()
        pane = calib_pane.build_calib_pane(shell=_Shell(), session=session, state=state)

        def _boom(*_a, **_k):
            raise ValueError("singular design matrix")

        monkeypatch.setattr("mult.calib_fit.fit", _boom)
        calib_pane.want_fit(_Shell(), session, state, calib_pane.FitRequest("A"))
        calib_pane.pump_fit(_Shell(), session, state)
        calib_pane.show_error(pane, "singular design matrix")
        assert state.last_good is good, "the last good fit must survive a failure"
        assert "singular" in calib_pane.message(pane)
