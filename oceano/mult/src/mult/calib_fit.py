"""Instant ellipsoid fit over the preview window + promote-to-YAML.

The fit is the pipeline's own loop, called directly:
:func:`tcm.calibration.pipeline.calibrate_pipeline` with its
:class:`~tcm.calibration.pipeline.PipelineConfig` (the ``extensions.calibration.fit``
document of the unified model), so a slider move and a Run-time calibration
cannot diverge.  The optional despike is the same
:func:`tcm.calibration.filtering.despike_channels` call the pipeline makes
before fitting, and the promotion is
:func:`tcm.config_yaml.update_coefs_in_run_yaml` — the single write path that also
consumes the one-shot ``coefficients.corrections`` block.

The 3D pane is deliberately **not** here: it binds to
:class:`~tcm.calibration.pipeline.CalibrationResult` once the kernel is trusted.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import xarray as xr
from utils import log_init

lf = log_init.LoggingStyleAdapter(__name__)

#: Coefficient suffix per sensor group, matching the pipeline's naming (``Ag``/``Cg``,
#: ``Ah``/``Ch``) — one source, also used for :func:`coefs_from_fit`.
COEF_SUFFIX = {"A": "g", "M": "h"}


def channel_data(ds: xr.Dataset, channel: str) -> np.ndarray:
    """Raw ``(3, N)`` triple for one sensor group.

    Column names come from the same ``h5inclinometer_coef.channel_cols`` the
    pipeline's extractor uses, not a local spelling.  EAFP: a missing column surfaces
    as :exc:`KeyError` from the Dataset rather than a "which columns exist" branch.
    """
    from tcm.h5inclinometer_coef import channel_cols

    cols = [f"{channel_cols(channel)[0]}{axis}" for axis in "xyz"]
    return np.vstack([ds[col].values for col in cols])


def fit(
    ds: xr.Dataset,
    channel: str,
    cfg: Any,
    *,
    despike: Mapping[str, Any] | None = None,
) -> Any:
    """Fit gain/bias for one sensor group over the window.

    :param cfg: a :class:`tcm.calibration.pipeline.PipelineConfig` (slider-backed
        in the UI, schema defaults elsewhere).
    :param despike: optional kwargs forwarded to ``despike_channels`` — the same
        pre-fit filter the pipeline applies.
    :returns: the pipeline's :class:`~tcm.calibration.pipeline.CalibrationResult`.
    """
    from tcm.calibration.filtering import despike_channels
    from tcm.calibration.pipeline import calibrate_pipeline

    data = channel_data(ds, channel)
    if despike:
        data, kept = despike_channels(data, **despike)
        lf.info("fit({}): {}/{} points kept after despike", channel, int(kept.sum()), data.shape[1])
    result = calibrate_pipeline(data, cfg)
    lf.info("fit({}): gain=\n{}\nbias=\n{}", channel, result.gain, result.bias.ravel())
    return result


def coefs_from_fit(result: Any, channel: str) -> dict[str, np.ndarray]:
    """Fit result → the coefficient leaf names the run YAML stores.

    Accelerometer gains live under ``Ag``/``Cg`` and the inclinometer's under
    ``Ah``/``Ch`` — the pipeline's per-channel naming, which
    :func:`tcm.incl_calc.coefs.get_coefs_from_cfg` reads back from
    ``coefficients``.
    """
    suffix = COEF_SUFFIX[channel]
    return {f"A{suffix}": np.asarray(result.gain), f"C{suffix}": np.asarray(result.bias)}


def promote(yaml_path: Any, coefs_changed: Mapping[str, Any], *, date: str | None = None) -> None:
    """Write fitted coefficients and consume the one-shot corrections block.

    Delegates to the pipeline's writer: it merges under ``coefficients``,
    stamps ``coefficients.dates.dates``/``date``, and drops
    ``coefficients.corrections`` so the triggers cannot re-apply.  Every
    written coefficient is marked changed, which is what
    :func:`tcm.config_yaml.stamp_coef_dates` turns into a full-second timestamp.
    An empty *coefs_changed* is a no-op there — a failed fit keeps the triggers for
    the next attempt.
    """
    from tcm.config_yaml import update_coefs_in_run_yaml

    if not coefs_changed:
        lf.info("fit produced no coefficients — triggers kept for another attempt")
        return
    update_coefs_in_run_yaml(
        yaml_path, dict(coefs_changed), dates=dict.fromkeys(coefs_changed, True), date=date
    )
    lf.info("promoted {} to {}", sorted(coefs_changed), yaml_path)
