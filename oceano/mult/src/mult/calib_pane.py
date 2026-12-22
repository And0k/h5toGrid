"""The calibration ellipsoid pane — the fit, its geometry, and the pane.

Presentation only: the kernel is :func:`mult.calib_fit.fit`, which is the
pipeline's own :func:`tcm.calibration.pipeline.calibrate_pipeline`.  This
module decides **when** to call it and **what to draw**, never how to fit.

Why the fit is off-thread — measured, not assumed:

===========  ==========================
points       ``calibrate_pipeline``
===========  ==========================
2 000        0.13 s
20 000       1.2 s
200 000      20.7 s  (``POINT_BUDGET``)
===========  ==========================

A ``pn.bind`` chain would run that on Panel's event loop and freeze the whole
workbench — including the preview just requested — so the fit is submitted to
the shared worker under :data:`FIT_TAG` and **coalesced** into a single slot:
a drag's intermediate values are replaced, not queued, so the pane converges on
where the slider was left instead of replaying every position it passed through.

The result carries the :class:`~mult.lab.LabSession` generation it was computed
for and is dropped when that generation has moved on, because the fit reads the
session's window: without the gate, changing probe mid-fit would leave the
previous probe's ellipsoid on screen under the new probe's name.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Final

import numpy as np
from utils import log_init

lf = log_init.LoggingStyleAdapter(__name__)

#: Result tag for a completed fit.  Distinct from ``lab.PREVIEW_TAG`` on purpose:
#: ``Shell.submit``'s tag is what routes the result, so reusing the preview tag
#: would make the app adopt a fit as though it were a preview.
FIT_TAG: Final = "fit_ok"

#: Marker points per class in the *drawn* cloud.  200 k Plotly markers is a
#: multi-second browser stall.  The **fit** uses every point; only the drawing is
#: strided — decimating the fit would make the drawn geometry disagree with the
#: coefficients a Run writes, which is the one thing this pane must never do.
SCATTER_MAX: Final = 4000

#: Mesh resolution of the surface, and the ``PipelineConfig`` fields the sliders own.
N_THETA: Final = 33
N_PHI: Final = 33
CHANNELS: Final[tuple[str, str]] = ("A", "M")
SLIDER_FIELDS: Final[tuple[str, ...]] = ("robust", "weighted", "mad_threshold", "n_iterations")


def sphere_surface(gain: np.ndarray, bias: np.ndarray, *, n_theta: int, n_phi: int) -> np.ndarray:
    """The fitted ellipsoid as a ``(3, n_theta * n_phi)`` mesh in raw space.

    The surface the fit asserts is ``||gain @ (x - bias)|| == 1``, so solving for
    *x* gives ``x = bias + gain⁻¹ q`` with ``q`` on the unit sphere.  Using the
    fit's own convention is what keeps the surface and the scatter from
    disagreeing: both are drawn from this one ``bias``/``gain`` pair.

    *bias* arrives as ``(3, 1)`` from :class:`~tcm.calibration.pipeline.CalibrationResult`
    and is raveled rather than indexed, so both shapes work.
    """
    theta = np.linspace(0.0, np.pi, n_theta)[:, None]
    phi = np.linspace(0.0, 2 * np.pi, n_phi)[None, :]
    unit = np.concatenate(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta) * np.ones_like(phi)],
        axis=0,
    ).reshape(3, -1)
    return (
        np.linalg.inv(np.asarray(gain, dtype=float)) @ unit + np.asarray(bias, dtype=float).ravel()[:, None]
    )


def stride(
    pts: np.ndarray, inlier_mask: np.ndarray, *, limit: int = SCATTER_MAX
) -> tuple[np.ndarray, np.ndarray]:
    """Split a cloud into ``(kept, rejected)``, each thinned to at most *limit* points.

    Striding rather than random sampling keeps the **first and last** samples of
    each class, which is where a drift across a window is visible.

    Each class is thinned **independently**: a common step sized for the whole
    cloud would cull a handful of rejected points down to nothing, and those are
    drawn faintly precisely so ``mad_threshold`` can be tuned against them.
    """
    pts, inlier_mask = np.asarray(pts), np.asarray(inlier_mask, dtype=bool)
    return (
        _thin(pts[:, inlier_mask], limit),
        _thin(pts[:, ~inlier_mask], limit),
    )


def _thin(cls: np.ndarray, limit: int) -> np.ndarray:
    """At most *limit* points, first and last always present."""
    if cls.shape[1] <= limit:
        return cls
    return cls[:, np.unique(np.linspace(0, cls.shape[1] - 1, limit).astype(int))]


def pipeline_config(**overrides: Any) -> Any:
    """Slider values -> the pipeline's own ``PipelineConfig``.

    Built from the schema defaults by :func:`dataclasses.replace`, so every
    field the sliders do not own stays exactly what a Run would use.  A pane
    that constructed this config field-by-field would be a second source of
    truth the moment the pipeline gained a field.
    """
    from tcm.calibration.pipeline import PipelineConfig

    unknown = set(overrides) - set(SLIDER_FIELDS)
    if unknown:
        raise ValueError(f"not a slider-backed field(s): {sorted(unknown)}")
    return dataclasses.replace(PipelineConfig(), **overrides)


@dataclass(frozen=True)
class FitRequest:
    """What to fit: the sensor group, its pipeline config, and the despike apex.

    *despike* comes from the filter pane, so the ellipsoid is fitted on the data
    the preview is showing — the pipeline applies the same pre-fit filter, and
    this is the anti-drift rule a second time.
    """

    channel: str
    cfg: Any = field(default=None)
    despike: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.channel not in CHANNELS:
            raise ValueError(f"channel must be one of {CHANNELS}, got {self.channel!r}")
        object.__setattr__(self, "cfg", self.cfg if self.cfg is not None else pipeline_config())


@dataclass
class FitState:
    """The pane's fit state: one pending request, the last good result, its channel.

    Separate from :class:`~mult.lab.LabSession` because the fit is derived state
    — a preview arriving does not invalidate it, but a *window* change does, and
    that check belongs to the session's generation.
    """

    pending: FitRequest | None = None
    last_good: Any = None
    channel: str = CHANNELS[0]


def want_fit(shell: Any, session: Any, state: FitState, req: FitRequest) -> None:
    """Remember *req* as the one fit still worth running; submit it if the worker is free.

    No window means no fit: an empty session has nothing to fit, and asking
    anyway would raise ``KeyError`` on a missing column rather than showing the
    pane's placeholder.
    """
    if session.ds_raw is None:
        lf.debug("no window loaded — fit {} not requested", req.channel)
        return
    state.channel, state.pending = req.channel, req
    pump_fit(shell, session, state)


def pump_fit(shell: Any, session: Any, state: FitState) -> bool:
    """Submit the pending fit if the worker is free; ``True`` when one started.

    A refused submit puts the request **back**, exactly as
    :func:`mult.lab.pump` does: taking the request out of the slot and dropping
    it here is the silent failure mode where the pane simply stops updating.
    """
    req, state.pending = state.pending, None
    if req is None:
        return False
    if shell.submit(compute, session, req, tag=FIT_TAG):
        return True
    state.pending = req
    lf.debug("worker busy — fit request stays pending")
    return False


def compute(session: Any, req: FitRequest) -> tuple[int, Any]:
    """Worker body: fit, and tag the result with the generation it belongs to.

    The generation is read **before** the fit, so a probe change made while this
    runs leaves the result stale — the race :func:`adopt_fit` exists to reject.
    """
    from mult import calib_fit

    gen = session.generation
    result = calib_fit.fit(session.ds_raw, req.channel, req.cfg, despike=req.despike)
    lf.info(
        "fit({}): {}/{} inliers, median residual {:.4g}",
        req.channel,
        result.n_inliers,
        result.n_inliers + result.n_outliers,
        result.residual_median,
    )
    return gen, result


def adopt_fit(session: Any, state: FitState, gen: int, result: Any) -> bool:
    """Keep *result* only if *gen* is still current; ``True`` when it was kept.

    A stale fit is dropped, not logged-and-kept: the window it describes is not
    the one on screen, and a pane showing the previous probe's ellipsoid is
    worse than one showing nothing.
    """
    if not session.is_current(gen):
        lf.debug("dropping stale fit (gen {} != {})", gen, session.generation)
        return False
    state.last_good = result
    return True


# ── the pane ──


def build_calib_pane(
    shell: Any, session: Any, state: FitState, *, on_change: Any = None, loc: Any = None
) -> Any:
    """The ellipsoid pane: channel picker, the four fit sliders, a Plotly figure, a message line.

    A slider is the *only* trigger, and it routes through :func:`want_fit` like
    every other edit, so the pane has no private path to a fit and therefore
    cannot drift from what a Run computes.
    """
    import panel as pn

    from mult import i18n

    loc = loc or i18n.Loc()
    channel = loc.widget(
        partial(pn.widgets.Select, options=list(CHANNELS), value=state.channel),
        "workbench.calib_channel",
    )
    defaults = pipeline_config()
    # The four fit controls are captioned with their *config field names*, not translated
    # prose: they name `PipelineConfig` attributes, and a caption that disagreed with the
    # field it sets would be worse than an untranslated one.
    sliders = {
        "mad_threshold": pn.widgets.FloatSlider(
            label="mad_threshold", start=1.0, end=12.0, step=0.25, value=float(defaults.mad_threshold)
        ),
        "n_iterations": pn.widgets.IntSlider(
            label="n_iterations", start=1, end=20, step=1, value=int(defaults.n_iterations)
        ),
    }
    robust = pn.widgets.Checkbox(label="robust", value=bool(defaults.robust))
    weighted = pn.widgets.Checkbox(label="weighted", value=bool(defaults.weighted))
    figure = pn.pane.Plotly(_empty_figure(), sizing_mode="stretch_width", height=520)
    note = pn.pane.Markdown("", sizing_mode="stretch_width")
    despike = {"apex": None}

    def _request() -> None:
        from mult.filter_panel import despike_cfg

        want_fit(
            shell,
            session,
            state,
            FitRequest(
                channel.value,
                pipeline_config(
                    robust=bool(robust.value),
                    weighted=bool(weighted.value),
                    mad_threshold=float(sliders["mad_threshold"].value),
                    n_iterations=int(sliders["n_iterations"].value),
                ),
                despike_cfg(despike["apex"]) if despike["apex"] else None,
            ),
        )
        if on_change is not None:
            on_change()

    for widget in (channel, robust, weighted, *sliders.values()):
        widget.param.watch(lambda _e: _request(), "value")
    channel.param.watch(lambda _e: show_placeholder(None, session, state) or _request(), "value")

    return _Pane(
        root=pn.Column(
            pn.Row(channel, robust, weighted, *sliders.values(), sizing_mode="stretch_width"),
            figure,
            note,
            sizing_mode="stretch_width",
        ),
        figure=figure,
        note=note,
        state=state,
        session=session,
        despike=despike,
    )


class _Pane:
    """Handle carrying the parts the module-level helpers need to repaint."""

    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)


def show_result(pane: Any, result: Any, *, channel: str = CHANNELS[0]) -> None:
    """Draw *result*: the surface wireframe, the kept cloud, the rejected cloud.

    Counts come from the **full** fit even though the cloud is strided — the
    numbers are the fit's, only the drawing is culled.
    """
    from mult.calib_fit import channel_data

    gain, bias = np.asarray(result.gain, dtype=float), np.asarray(result.bias, dtype=float)
    surface = sphere_surface(gain, bias, n_theta=N_THETA, n_phi=N_PHI)
    note = ""
    if (data := pane.session.ds_raw) is not None:
        kept, rejected = stride(channel_data(data, channel), result.inlier_mask)
        note = f"{result.n_inliers} inliers · {result.n_outliers} rejected · residual median {result.residual_median:.3g}"
    else:
        kept, rejected = np.empty((3, 0)), np.empty((3, 0))
    pane.figure.object = _figure(surface, kept, rejected)
    pane.state.last_good = result
    _say(pane, note)


def show_placeholder(pane: Any, session: Any, state: FitState, loc: Any = None) -> None:
    """No window yet: say so instead of drawing an empty box."""
    if pane is None:
        return
    pane.figure.object = _empty_figure()
    _say(pane, i18n_note(loc))


def show_error(pane: Any, text: str) -> None:
    """Report a failed fit **without** clearing the ellipsoid.

    A slider that raises repeatedly would otherwise empty the pane on every
    intermediate value, and the last good fit is still the most useful thing
    on screen.
    """
    _say(pane, f"⚠ {text}")


def _say(pane: Any, text: str) -> None:
    pane.note.object = text


def message(pane: Any) -> str:
    """The pane's own message line — the one place a fit error is reported."""
    return str(pane.note.object)


def i18n_note(loc: Any = None) -> str:
    """The pane's idle line in the language in force — *not* the machine's.

    This read ``detect()``, so the placeholder ignored the flag entirely: a user who picked
    English still met Russian here, and no watcher could have corrected it because the
    function was called afresh each time with the wrong language.
    """
    from mult import i18n

    return (loc or i18n.Loc()).caption("workbench.calib_placeholder")


def _figure(surface: np.ndarray, kept: np.ndarray, rejected: np.ndarray) -> Any:
    import plotly.graph_objects as go

    fig = go.Figure(
        [
            go.Mesh3d(
                x=surface[0], y=surface[1], z=surface[2], opacity=0.25, name="surface", showlegend=False
            ),
            go.Scatter3d(
                x=kept[0],
                y=kept[1],
                z=kept[2],
                mode="markers",
                name="inliers",
                marker={"size": 2, "color": "#3b82f6"},
            ),
            go.Scatter3d(
                x=rejected[0],
                y=rejected[1],
                z=rejected[2],
                mode="markers",
                name="rejected",
                marker={"size": 3, "color": "#ef4444", "opacity": 0.35},
            ),
        ]
    )
    fig.update_layout(
        scene={"aspectmode": "data"},
        margin={"l": 0, "r": 0, "t": 30, "b": 0},
        legend={"orientation": "h", "y": 1.06},
        title="",
    )
    return fig


def _empty_figure() -> Any:
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.update_layout(scene={"aspectmode": "data"}, margin={"l": 0, "r": 0, "t": 30, "b": 0}, title="")
    return fig
