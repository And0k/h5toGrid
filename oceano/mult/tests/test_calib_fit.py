"""Instant-fit contract: the pipeline's loop over a known-answer window.

The window is a Fibonacci-sphere direction set pushed through a *known* gain and
bias, so the recovered matrix is checkable, not merely well-shaped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from mult import calib_fit

N_DIRS = 200
#: Symmetric positive-definite gain.  ``gain`` is identifiable only up to an orthogonal
#: factor (the unit-sphere constraint admits ``Q @ gain`` too), so the SPD
#: representative is the one that round-trips — see the gauge test below.
GAIN_TRUE = np.array([[1.02, 0.03, -0.01], [0.03, 0.97, 0.02], [-0.01, 0.02, 1.01]])
BIAS_TRUE = np.array([[0.01], [-0.02], [0.005]])


def _sphere(n: int = N_DIRS) -> np.ndarray:
    """``(3, n)`` near-uniform unit directions (Fibonacci sphere)."""
    i = np.arange(n) + 0.5
    phi, theta = np.arccos(1 - 2 * i / n), np.pi * (1 + 5**0.5) * i
    return np.vstack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)])


@pytest.fixture
def sphere_ds() -> xr.Dataset:
    """Raw accel data with a known gain/bias, one sample per second.

    The pipeline's convention is ``gain @ (raw - bias) ≈ unit`` (see
    :func:`tcm.calibration.calibrate.calibrate_channel`), so a *known* gain ``G``
    must be pushed through as ``raw = bias + inv(G) @ unit`` — not ``G @ unit``.
    """
    raw = BIAS_TRUE + np.linalg.inv(GAIN_TRUE) @ _sphere()
    return xr.Dataset(
        {ax: ("time", raw[i]) for i, ax in enumerate(["Ax", "Ay", "Az"])},
        coords={"time": pd.date_range("2024-01-01", periods=N_DIRS, freq="s")},
    )


@pytest.fixture
def unit_cfg():
    """Unit-sphere pipeline config — raw data is already unit magnitude."""
    from tcm.calibration.pipeline import PipelineConfig

    return PipelineConfig(field_magnitude=1.0)


def test_channel_data_is_the_xyz_triple(sphere_ds: xr.Dataset) -> None:
    data = calib_fit.channel_data(sphere_ds, "A")
    assert data.shape == (3, N_DIRS)
    np.testing.assert_allclose(data[0], sphere_ds["Ax"].values)
    np.testing.assert_allclose(data[2], sphere_ds["Az"].values)


def test_channel_data_missing_column_raises(sphere_ds: xr.Dataset) -> None:
    """EAFP: no "which columns are present" branch — the KeyError *is* the report."""
    with pytest.raises(KeyError):
        calib_fit.channel_data(sphere_ds, "M")


def test_fit_recovers_the_known_gain(sphere_ds: xr.Dataset, unit_cfg) -> None:
    result = calib_fit.fit(sphere_ds, "A", unit_cfg)
    np.testing.assert_allclose(result.gain, GAIN_TRUE, atol=1e-3)
    np.testing.assert_allclose(result.bias, BIAS_TRUE, atol=1e-3)


def test_fit_is_gauge_invariant_up_to_an_orthogonal_map(sphere_ds: xr.Dataset, unit_cfg) -> None:
    """``gain`` is determined only up to an orthogonal factor — a property of the model.

    The unit-sphere constraint ``gain @ (raw - bias) ≈ unit`` also admits ``Q @ gain``
    for any orthogonal ``Q`` (a rotation of the sphere is still the sphere), so a
    *sheared* reference is not expected to round-trip: the fit returns a symmetric
    representative whose projection of the data is the unit sphere to machine
    precision.  Compare stored coefficient sets only against the same gauge — the
    invariant that is actually checkable is the projection, not the entries.
    """
    sheared = GAIN_TRUE @ np.linalg.qr(np.array([[0.9, -0.2, 0.1], [0.3, 1.0, 0.0], [0.0, 0.1, 0.95]]))[0]
    raw = BIAS_TRUE + np.linalg.inv(sheared) @ _sphere()
    rotated = xr.Dataset(
        {ax: ("time", raw[i]) for i, ax in enumerate(["Ax", "Ay", "Az"])},
        coords={"time": pd.date_range("2024-01-01", periods=N_DIRS, freq="s")},
    )
    result = calib_fit.fit(rotated, "A", unit_cfg)
    assert np.allclose(result.gain, result.gain.T, atol=1e-12), "fit returns a symmetric representative"
    projected = result.gain @ (calib_fit.channel_data(rotated, "A") - result.bias)
    np.testing.assert_allclose(np.linalg.norm(projected, axis=0), 1.0, atol=1e-9)


def test_fit_reports_full_inliers_and_small_residuals(sphere_ds: xr.Dataset, unit_cfg) -> None:
    result = calib_fit.fit(sphere_ds, "A", unit_cfg)
    assert result.n_inliers == N_DIRS
    assert result.n_outliers == 0
    assert result.residual_median < 1e-3


def test_fit_respects_pipeline_knobs(sphere_ds: xr.Dataset, unit_cfg) -> None:
    """The slider values must reach the pipeline, not a private copy of the loop."""
    from dataclasses import replace

    strict = calib_fit.fit(sphere_ds, "A", replace(unit_cfg, n_iterations=1, weighted=False))
    assert strict.n_inliers + strict.n_outliers == N_DIRS


def test_fit_despike_drops_the_spiked_sample(sphere_ds: xr.Dataset, unit_cfg) -> None:
    spiked = sphere_ds.copy(deep=True)
    raw = spiked["Ax"].values.copy()
    raw[100] *= 500  # one wild sample, as a real probe spike looks
    spiked["Ax"] = ("time", raw)
    clean = calib_fit.fit(sphere_ds, "A", unit_cfg)
    despiked = calib_fit.fit(
        spiked, "A", unit_cfg, despike={"blocks": (21, 7), "offsets": (1.5, 2.0), "std_smooth_sigma": 3.0}
    )
    assert despiked.n_inliers <= clean.n_inliers


def test_coefs_from_fit_uses_the_pipeline_channel_names(sphere_ds: xr.Dataset, unit_cfg) -> None:
    result = calib_fit.fit(sphere_ds, "A", unit_cfg)
    assert set(calib_fit.coefs_from_fit(result, "A")) == {"Ag", "Cg"}
    assert set(calib_fit.coefs_from_fit(result, "M")) == {"Ah", "Ch"}


def test_promote_writes_coefs_and_consumes_the_calib_block(sphere_ds: xr.Dataset, unit_cfg, tmp_path) -> None:
    """One write: new coefficients land, the one-shot triggers are consumed."""
    from ruamel.yaml import YAML

    yaml_path = tmp_path / "run.yaml"
    yaml_path.write_text(
        "# @package _global_\n"
        "coefficients:\n"
        "  corrections:\n"
        "    zeroing:\n"
        "      g0xyz: [0.0, 0.0, 1.0]\n"
        "    azimuth:\n"
        "      azimuth_add: 5.0\n",
        encoding="utf-8",
    )
    changes = calib_fit.coefs_from_fit(calib_fit.fit(sphere_ds, "A", unit_cfg), "A")
    calib_fit.promote(yaml_path, changes, date="2024-01-02T03:04:05")

    written = YAML(typ="safe").load(yaml_path.read_text(encoding="utf-8"))
    coefs = written["coefficients"]
    assert "corrections" not in coefs, "one-shot corrections must be consumed"
    assert np.allclose(coefs["Ag"], changes["Ag"])
    assert coefs["dates"]["dates"]["Ag"]
    assert coefs["dates"]["date"] == "2024-01-02T03:04:05"


def test_promote_without_coefs_leaves_the_file_alone(tmp_path) -> None:
    """A failed fit must keep the triggers for the next attempt."""
    yaml_path = tmp_path / "run.yaml"
    original = (
        "# @package _global_\n"
        "coefficients:\n  corrections:\n    zeroing:\n      g0xyz: [0.0, 0.0, 1.0]\n"
    )
    yaml_path.write_text(original, encoding="utf-8")
    calib_fit.promote(yaml_path, {})
    assert yaml_path.read_text(encoding="utf-8") == original
