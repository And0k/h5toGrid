"""Filter panel — instant threshold/despike tuning with promote-to-YAML.

Two widget groups, both bound through one ``pn.bind`` recompute:

* **process thresholds** — the :class:`tcm.config.NanOutConfig`
  ``min``/``max`` dicts (``processing.nan_out``) handed straight to
  :func:`tcm._xr.physical.process` (via :func:`mult.preview.recompute`);
* **despike apex** — ``blocks``/``offsets``/``std_smooth_sigma`` from
  :class:`tcm.config.ApexConfig` (``extensions.calibration.despike.apex``), applied
  to the previewed window by
  :func:`tcm.calibration.filtering.despike_channels` so a slider move
  re-runs the kernel on the selected window instantly.

**The despike apex is not run-YAML state.**  It belongs to the linked calibration
document (``extensions.calibration.despike.apex``), consumed by the calibration fit,
not by the processing run.  The pane still tunes it, but :func:`fragment` and
:func:`patch` never emit it: no mult caller persists the calibration sidecar, and
writing it into the run YAML would park a calibration-only setting where the
pipeline never reads it (``update_run_yaml`` accepts any mapping, so nothing would
reject it either).

Promotion reuses the pipeline's single YAML write path
:func:`tcm.config_yaml.update_run_yaml` — the lab never opens run YAMLs
itself, so backup/merge/``# @package _global_`` behavior stays identical
to what ``tcm_proc`` does.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import xarray as xr
from utils import log_init

lf = log_init.LoggingStyleAdapter(__name__)

#: ConfigFilter fields the panel edits → widget metadata (label, bounds).
THRESHOLD_KEYS: tuple[str, ...] = ("g_minus_1", "h_minus_1")
DESPIKE_KEYS: tuple[str, ...] = ("blocks", "offsets", "std_smooth_sigma")
RAW_AXES: tuple[str, ...] = ("Ax", "Ay", "Az", "Mx", "My", "Mz")


def thresholds_from_values(values: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Widget values → ``ConfigFilter``-shaped ``{"max": {...}}`` fragment.

    Empty/non-numeric entries are dropped (widget cleared ⇔ threshold off) —
    mirrors how ``ConfigFilter_InclProc`` defaults treat absent keys.
    """
    maxima = {k: float(v) for k, v in values.items() if k in THRESHOLD_KEYS and v not in (None, "")}
    return {"max": maxima} if maxima else {}


def despike_cfg(values: Mapping[str, Any]) -> dict[str, Any]:
    """Widget values → ``despike_channels`` kwargs (schema defaults kept)."""
    out: dict[str, Any] = {}
    if (b := values.get("blocks")) not in (None, ""):
        out["blocks"] = tuple(int(v) for v in _as_seq(b))
    if (o := values.get("offsets")) not in (None, ""):
        out["offsets"] = tuple(float(v) for v in _as_seq(o))
    if (s := values.get("std_smooth_sigma")) not in (None, ""):
        out["std_smooth_sigma"] = float(s)
    return out


def _as_seq(v: Any) -> Sequence[Any]:
    """Scalar → 1-tuple; list/tuple passes through (blocks accept multiples)."""
    return v if isinstance(v, (list, tuple)) else (v,)


def despike_window(ds: xr.Dataset, **kwargs: Any) -> xr.Dataset:
    """Run :func:`tcm.calibration.filtering.despike_channels` per sensor group.

    The kernel consumes one ``(3, N)`` accel/mag triple at a time, so each
    present group (``Ax..Az``, ``Mx..Mz``) is despiked and the masks are
    intersected — a sample dropped from either group disappears from all
    axes, keeping the time coordinate aligned (the overlay shows gaps).
    """
    from tcm.calibration.filtering import despike_channels

    if not kwargs:
        return ds
    mask = np.ones(ds.sizes.get("time", 0), dtype=bool)
    for group in (RAW_AXES[:3], RAW_AXES[3:]):
        if (present := [ax for ax in group if ax in ds]) and len(present) == 3:
            _, group_mask = despike_channels(ds[present].to_dataarray(dim="axis").values, **kwargs)
            mask &= group_mask
    return ds.sel(time=mask)


def patch(nan_out: Mapping[str, Any], *, despike: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Lab filter state → ``update_run_yaml`` patch (``{"processing": {"nan_out": {...}}}``).

    *despike* is accepted so a caller can hand over its whole pane state, but it is
    never written: the apex is a calibration-document setting
    (``extensions.calibration.despike.apex``), not a run-YAML key.
    """
    return {"processing": {"nan_out": dict(nan_out)}} if nan_out else {}


#: Local UI key for the despike apex in a pane's widget-value mapping.  Not a config
#: path: the apex lives in the calibration extension, which the run YAML never carries.
APEX_KEY = "apex"
#: Despike fields that are *lists* - rendered as indexed leaves, not a text field.
LIST_KEYS: tuple[str, ...] = ("blocks", "offsets")


def widget_values(nan_out: Mapping[str, Any]) -> dict[str, Any]:
    """A config's ``processing.nan_out`` block (+ local apex) -> the pane's widget values.

    An absent threshold reads as ``""`` (off), never ``0``: a real zero would
    null every sample.  Lists expand to **indexed leaves** (``blocks[0]``)
    because that is how the config sheet already renders them, so the two
    surfaces cannot disagree about where a value lives.
    """
    maxima = dict(nan_out.get("max") or {})
    apex = dict(nan_out.get(APEX_KEY) or {})
    values: dict[str, Any] = {k: maxima.get(k, "") for k in THRESHOLD_KEYS}
    for key in LIST_KEYS:
        for i, item in enumerate(apex.get(key) or ()):
            values[f"{key}[{i}]"] = item
    if (sigma := apex.get("std_smooth_sigma")) is not None:
        values["std_smooth_sigma"] = sigma
    return values


def fragment(values: Mapping[str, Any]) -> dict[str, Any]:
    """Widget values -> the ``processing.nan_out`` body (thresholds only).

    Reuses :func:`thresholds_from_values` rather than a second spelling of the
    same conversion.  The despike keys are deliberately dropped: the apex is not
    run-YAML state (see the module docstring).  An untouched pane yields ``{}``,
    so it cannot clear a threshold the user never set.
    """
    return thresholds_from_values(values)


def build_filter_pane(
    nan_out: Mapping[str, Any] | None = None,
    *,
    on_change: Callable[[dict[str, Any]], Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """``(pane, widgets)`` - one widget per editable leaf, reporting the whole block.

    *on_change* receives the ``processing.nan_out`` body, not the single field,
    because the app writes one config fragment and one dirty dot whatever was touched.
    """
    import panel as pn

    widgets: dict[str, Any] = {}

    def _emit(*_event: Any) -> None:
        if on_change is not None:
            on_change(fragment({k: w.value for k, w in widgets.items()}))

    for key, initial in widget_values(nan_out or {}).items():
        num = pn.widgets.IntInput if key.startswith("blocks[") else pn.widgets.FloatInput
        w = num(name=key, value=initial if initial != "" else None, width=120)
        w.param.watch(_emit, "value")
        widgets[key] = w
    return pn.Column(*widgets.values(), sizing_mode="stretch_width"), widgets
