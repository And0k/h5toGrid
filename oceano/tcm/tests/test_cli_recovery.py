"""process_loading_yaml: recoverable IO failures retry the probe instead of skipping."""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, OmegaConf

import tcm.cli as _cli
import tcm.recovery as _recovery


def _write_probe(tmp_path: Path) -> tuple[DictConfig, Path]:
    """Create a minimal probe YAML whose stem matches its input path."""
    source = tmp_path / "@i_01.txt"
    source.write_text("", encoding="utf-8")
    run_dir = tmp_path / "cfg_proc" / "run"
    run_dir.mkdir(parents=True)
    (run_dir / "@i_01.yaml").write_text(
        f"# @package _global_\ninput:\n  path: '{source}'\n",
        encoding="utf-8",
    )
    base_cfg = OmegaConf.create({"input": {"path": str(source)}, "out": {}, "program": {}})
    return base_cfg, run_dir


def test_process_loading_yaml_retries_io_error(tmp_path, mocker) -> None:
    base_cfg, run_dir = _write_probe(tmp_path)
    attempts: list[DictConfig] = []

    def process_fun(cfg: DictConfig) -> None:
        attempts.append(cfg)
        if len(attempts) == 1:
            raise OSError(22, "Invalid argument")

    sleep = mocker.patch.object(_recovery.time, "sleep")
    mocker.patch.object(_recovery, "get_pause_gate", return_value=None)

    processed, failed, last_cfg, collected = _cli.process_loading_yaml(
        process_fun,
        base_cfg,
        run_dir,
        {"i_01": ["@i_01"]},
        1,
    )

    assert processed == ["i_01"], "a probe that recovers from OSError must be marked processed"
    assert failed == [], "a recovered probe must not be marked failed"
    assert last_cfg is not None, "the successful attempt must publish the last config"
    assert collected == [], "normal processing returns no collected config"
    assert len(attempts) == 2, "the first OSError must be followed by one successful retry"
    assert sleep.call_count == 1, "the retry must back off once before the second attempt"


def test_process_loading_yaml_skips_missing_source(tmp_path, mocker) -> None:
    base_cfg, run_dir = _write_probe(tmp_path)
    attempts: list[DictConfig] = []

    def process_fun(cfg: DictConfig) -> None:
        attempts.append(cfg)
        raise FileNotFoundError("gone")

    sleep = mocker.patch.object(_recovery.time, "sleep")

    processed, failed, _, _ = _cli.process_loading_yaml(
        process_fun,
        base_cfg,
        run_dir,
        {"i_01": ["@i_01"]},
        1,
    )

    assert processed == [], "a missing source must not be marked processed"
    assert failed == ["i_01"], "a missing source keeps the existing skip semantics"
    assert len(attempts) == 1, "FileNotFoundError must not be retried"
    assert sleep.call_count == 0, "a missing source must not trigger a backoff"


def test_process_loading_yaml_skips_non_io_error(tmp_path, mocker) -> None:
    base_cfg, run_dir = _write_probe(tmp_path)
    attempts: list[DictConfig] = []

    def process_fun(cfg: DictConfig) -> None:
        attempts.append(cfg)
        raise ValueError("bad config")

    sleep = mocker.patch.object(_recovery.time, "sleep")

    processed, failed, _, _ = _cli.process_loading_yaml(
        process_fun,
        base_cfg,
        run_dir,
        {"i_01": ["@i_01"]},
        1,
    )

    assert processed == [], "a deterministic config error must not be marked processed"
    assert failed == ["i_01"], "a deterministic config error keeps the existing skip semantics"
    assert len(attempts) == 1, "non-IO errors must not be retried"
    assert sleep.call_count == 0, "non-IO errors must not trigger a backoff"
