"""Cross-stage run control (``control``) — not a stage of the pipeline.

``execution`` holds the phase-stop mode and binary-I/O policy;
``plot`` holds the persisted-output plot source policy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated

from tcm.config.types import Return, RunOverlay, UseH5


@dataclass
class ExecutionControl:
    """How far to run and which binary backend to use (``control.execution``)."""

    #: Phase-stop value; see ``config_tuning.md#phase-stopping``.
    return_: Annotated[str, Return] = Return.END
    #: Binary I/O policy resolved by :class:`tcm.policy.IOPolicy`.
    use_h5: Annotated[str, UseH5] = UseH5.AUTO


@dataclass
class PlotOutputControl:
    """Persisted-output plot source policy (``control.plot``)."""

    #: off = never offer the output file; auto = offer when the RAM guard passes; on = forced.
    run_overlay: Annotated[str, RunOverlay] = RunOverlay.AUTO
    #: Free-RAM reserve (MB) required by ``auto`` on top of the estimated window.
    run_overlay_min_free_mb: int = 512


@dataclass
class ConfigControl:
    """Cross-stage run control."""

    execution: ExecutionControl = field(default_factory=ExecutionControl)
    plot: PlotOutputControl = field(default_factory=PlotOutputControl)
