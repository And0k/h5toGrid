"""Calibration-config retirement (persist coefs, retire one-shot triggers).

Extracted from :mod:`tcm.processing` to keep the orchestrator module under the
project's 1500-line ceiling.  :mod:`tcm.processing` re-exports
:func:`_retire_calibration`.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from utils import log_init

from tcm import config_yaml, to_omegaconf

lf = log_init.LoggingStyleAdapter(__name__)


def _retire_calibration(
    cfg: Mapping[str, Any],
    calib_yaml: Path,
    src_path: Path,
    coefs: Mapping[str, Any],
    dates: Mapping[str, Any],
    changed: Mapping[str, Any],
    changed_dates: Mapping[str, Any],
    date: str | None,
) -> Path | None:
    """Persist calibrated coefs to the normal YAML, then retire the calib config.

    Returns the normal YAML path on success, ``None`` when the normal write
    failed (the calibration config and its corrections block are kept for retry).
    """
    calib_yaml = Path(calib_yaml)
    dir_cfgs = calib_yaml.parent
    created = not config_yaml.find_normal_cfgs(dir_cfgs, src_path, calib_yaml.stem, exclude=calib_yaml)
    retired = calib_yaml
    try:
        if created:
            # Move the trigger-carrying config aside so generation sees no
            # normal identity, then rebuild the normal config from data edges.
            retired = config_yaml.retire_calib_file(calib_yaml)
            gen_cfg = dict(cfg)
            coefficients = dict(to_omegaconf.select_path(gen_cfg, "coefficients") or {})
            coefficients.pop("corrections", None)  # normal config must stay trigger-free
            gen_cfg["coefficients"] = coefficients
            config_yaml.save_config_to_yaml(gen_cfg, [src_path])
        normal = config_yaml.find_normal_cfgs(dir_cfgs, src_path, calib_yaml.stem, exclude=retired)
        if not normal:
            raise FileNotFoundError(f"No normal config for {src_path}")
        # A freshly generated normal config needs the full coef set; an existing
        # one only the calibration changes.
        payload, date_payload = (coefs, dates) if created else (changed, changed_dates)
        for normal_path in normal:
            config_yaml.update_coefs_in_run_yaml(
                normal_path,
                dict(payload),
                dates=date_payload,
                date=date,
                consume_calib=False,
                newly_generated=created,
            )
        # One-shot triggers are consumed only after the normal config is safely written.
        if not created:
            retired = config_yaml.retire_calib_file(calib_yaml)
        config_yaml.update_coefs_in_run_yaml(retired, {}, consume_calib=True)
        lf.info(
            "Calibration config {} retired as {}; coefs written to {}",
            calib_yaml.name,
            retired.name,
            ", ".join(path.name for path in normal),
        )
        return normal[0]
    except Exception:
        lf.warning(
            "Calibration retirement failed for {} — keeping corrections for retry",
            calib_yaml.name,
            exc_info=True,
        )
        # Restore the original name only when no normal config was created.
        if retired != calib_yaml and not config_yaml.find_normal_cfgs(dir_cfgs, src_path, calib_yaml.stem):
            with contextlib.suppress(OSError):
                if retired.exists() and not calib_yaml.exists():
                    retired.rename(calib_yaml)
        return None


__all__ = ["_retire_calibration"]
