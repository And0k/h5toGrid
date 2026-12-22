"""Filter panel — instant threshold/despike tuning with promote-to-YAML.

Two widget groups, both bound through one ``pn.bind`` recompute:

* **process thresholds** — the :class:`tcm.schema.ConfigFilter_InclProc`
  ``min``/``max`` dicts handed straight to
  :func:`tcm._xr.physical.process` (via :func:`mult.preview.recompute`);
* **despike apex** — ``blocks``/``offsets``/``std_smooth_sigma`` from
  :class:`tcm.schema.ConfigFilterCalib`, applied to the previewed window by
  :func:`tcm.calibration.filtering.despike_channels` so a slider move
  re-runs the kernel on the selected window instantly.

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


def patch(cfg_filter: Mapping[str, Any], *, despike: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Lab filter state → ``update_run_yaml`` patch (``{"filter": {...}}``)."""
    body = {**cfg_filter, **(despike or {})}
    return {"filter": body} if body else {}


#: Config path of the despike apex, relative to the config root (``filter`` is the parent).
CALIB_PATH = "filter_calib"
#: Despike fields that are *lists* - rendered as indexed leaves, not a text field.
LIST_KEYS: tuple[str, ...] = ("blocks", "offsets")


def widget_values(cfg_filter: Mapping[str, Any]) -> dict[str, Any]:
    """A config's ``filter`` block -> the pane's widget values.

    An absent threshold reads as ``""`` (off), never ``0``: a real zero would
    null every sample.  Lists expand to **indexed leaves** (``blocks[0]``)
    because that is how the config sheet already renders them, so the two
    surfaces cannot disagree about where a value lives.
    """
    maxima = dict(cfg_filter.get("max") or {})
    calib = dict(cfg_filter.get(CALIB_PATH) or {})
    values: dict[str, Any] = {k: maxima.get(k, "") for k in THRESHOLD_KEYS}
    for key in LIST_KEYS:
        for i, item in enumerate(calib.get(key) or ()):
            values[f"{key}[{i}]"] = item
    if (sigma := calib.get("std_smooth_sigma")) is not None:
        values["std_smooth_sigma"] = sigma
    return values


def _regroup(values: Mapping[str, Any]) -> dict[str, Any]:
    """Indexed leaves -> the flat list shape :func:`despike_cfg` expects."""
    out = dict(values)
    for key in LIST_KEYS:
        indexed = sorted(
            (k for k in out if k.startswith(f"{key}[")),
            key=lambda k: int(k[len(key) + 1 : -1]),
        )
        if indexed:
            out[key] = [out.pop(k) for k in indexed]
    return out


def fragment(values: Mapping[str, Any]) -> dict[str, Any]:
    """Widget values -> the ``filter`` block: thresholds and despike apex together.

    Reuses the two mapping functions this module already had rather than a third
    spelling of the same conversion, and returns the *body* — the caller decides
    where it goes.  An untouched pane yields ``{}``, so it cannot clear a window
    the user never set.
    """
    flat = _regroup(values)
    despike = despike_cfg(flat)
    # despike_cfg yields tuples because that is what despike_channels takes; a config
    # fragment is YAML-shaped, so the lists are restored here rather than there.
    body = {
        **thresholds_from_values(flat),
        **(despike and {CALIB_PATH: {k: list(v) if isinstance(v, tuple) else v for k, v in despike.items()}}),
    }
    return body


def build_filter_pane(
    cfg_filter: Mapping[str, Any] | None = None,
    *,
    on_change: Callable[[dict[str, Any]], Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """``(pane, widgets)`` - one widget per editable leaf, reporting the whole block.

    *on_change* receives the ``filter`` block, not the single field, because the
    app writes one config fragment and one dirty dot whatever was touched.
    """
    import panel as pn

    widgets: dict[str, Any] = {}

    def _emit(*_event: Any) -> None:
        if on_change is not None:
            on_change(fragment({k: w.value for k, w in widgets.items()}))

    for key, initial in widget_values(cfg_filter or {}).items():
        num = pn.widgets.IntInput if key.startswith("blocks[") else pn.widgets.FloatInput
        w = num(name=key, value=initial if initial != "" else None, width=120)
        w.param.watch(_emit, "value")
        widgets[key] = w
    return pn.Column(*widgets.values(), sizing_mode="stretch_width"), widgets
