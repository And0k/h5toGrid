"""Runtime hook: override ``processing/binning`` defaults in frozen noh5 dist.

Re-registers ``processing/base`` in Hydra ConfigStore with noh5-appropriate
binning/text-save defaults:

- ``dt_bins: [0, 3600]`` — no averaging + 1 hour (instead of dev ``[0,2,600,3600,7200]``)
- ``dt_bins_min_save_text: 0`` — allow TSV export for bin=0 (no-avg)

Executed **before** the application entry point → Hydra compose picks up
the overridden defaults instead of the dataclass originals.

``tcm/config`` registers the stage groups at import time (``from tcm import
processing`` triggers it).  This hook forces that import then re-registers with
noh5 values — ``cs.store(group="processing", name="base", ...)`` overwrites the
prior registration.
"""

# Force tcm.config import → triggers ConfigStore registration with dev defaults
import tcm.config  # noqa: F401 — side-effect only

from hydra.core.config_store import ConfigStore

cs = ConfigStore.instance()

# Re-register processing/base with noh5-appropriate binning defaults.
# Passing an *instance* (not type) so field values serve as Hydra defaults.
cs.store(
    group="processing",
    name="base",
    node=tcm.config.ConfigProcessing(
        binning=tcm.config.BinningConfig(
            dt_bins=[0, 3600],
            dt_bins_min_save_text=0,
        ),
    ),
    provider="noh5-rthook",
)
