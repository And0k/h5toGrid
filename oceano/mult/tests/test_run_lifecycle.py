"""Run lifecycle: the gate, the pre-write, and the post-run reload.

The writes go through the real ``tcm.config_yaml.update_run_yaml`` against a
``tmp_path`` YAML, because the point of the pre-write is that the *worker* reads
that file — a stubbed merge would not prove the round trip.
"""

from __future__ import annotations

import pytest
import yaml
from omegaconf import OmegaConf

from mult import run_lifecycle as rl


@pytest.fixture
def run_yaml(tmp_path):
    """A minimal run YAML on disk, as ``cfg_proc/run/<stem>.yaml``."""
    path = tmp_path / "i_p01.yaml"
    path.write_text(
        yaml.safe_dump({"input": {"path": str(tmp_path / "raw.txt"), "coefs": {"path": "coefs.yaml"}}}),
        encoding="utf-8",
    )
    return path


def _cfg(**kw) -> OmegaConf:
    return OmegaConf.create({"input": {"path": "edited.txt", "time_ranges": ["2024-01-01T00:00:00", None]}})


class TestGate:
    def test_an_incomplete_trigger_blocks(self) -> None:
        assert rl.blocking({"g0xyz": "incomplete", "coordinates": "ready"}) == ["g0xyz"]

    def test_empty_and_ready_never_block(self) -> None:
        """An untyped trigger is simply not applied — it must not disable Run."""
        assert rl.blocking({"g0xyz": "empty", "coordinates": "ready", "azimuth_add": "empty"}) == []


class TestConfigPatch:
    def test_the_whole_edited_config_is_the_patch(self) -> None:
        patch = rl.config_patch(_cfg())
        assert patch["input"]["path"] == "edited.txt"
        assert patch["input"]["time_ranges"] == ["2024-01-01T00:00:00", None]

    def test_hydra_internals_are_dropped(self) -> None:
        patch = rl.config_patch(
            OmegaConf.create({"input": {}, "program": {"return_": "end"}, "defaults": {"x": 1}})
        )
        assert set(patch) == {"input"}


class TestWriteConfigs:
    def test_a_clean_row_is_not_written(self, run_yaml) -> None:
        before = run_yaml.read_text(encoding="utf-8")
        assert rl.write_configs([rl.ConfigWrite("i_p01", str(run_yaml), _cfg(), dirty=False)]) == []
        assert run_yaml.read_text(encoding="utf-8") == before

    def test_a_dirty_row_lands_on_disk(self, run_yaml) -> None:
        """The worker reads this file — the write must reach it, not just memory."""
        (written,) = rl.write_configs([rl.ConfigWrite("i_p01", str(run_yaml), _cfg(), dirty=True)])
        assert written == str(run_yaml)
        on_disk = yaml.safe_load(run_yaml.read_text(encoding="utf-8"))
        assert on_disk["input"]["path"] == "edited.txt"
        assert on_disk["input"]["coefs"]["path"] == "coefs.yaml"  # merged, not replaced

    def test_a_missing_yaml_is_skipped(self, tmp_path) -> None:
        entry = rl.ConfigWrite("i_p01", str(tmp_path / "gone.yaml"), _cfg(), dirty=True)
        assert rl.write_configs([entry]) == []


class TestPreRun:
    def test_a_blocked_trigger_stops_before_any_write(self, run_yaml) -> None:
        before = run_yaml.read_text(encoding="utf-8")
        verdict = rl.pre_run(
            {"g0xyz": "incomplete"}, [rl.ConfigWrite("i_p01", str(run_yaml), _cfg(), dirty=True)]
        )
        assert verdict.ok is False and verdict.blocked == ("g0xyz",)
        assert run_yaml.read_text(encoding="utf-8") == before  # nothing half-written

    def test_a_failing_write_aborts_the_run(self, run_yaml, monkeypatch) -> None:
        def boom(path, patch):
            raise OSError("disk full")

        monkeypatch.setattr(rl.config_yaml, "update_run_yaml", boom)
        verdict = rl.pre_run(None, [rl.ConfigWrite("i_p01", str(run_yaml), _cfg(), dirty=True)])
        assert verdict.ok is False and "disk full" in verdict.error

    def test_the_clean_path_reports_what_it_wrote(self, run_yaml) -> None:
        verdict = rl.pre_run(None, [rl.ConfigWrite("i_p01", str(run_yaml), _cfg(), dirty=True)])
        assert verdict.ok is True and verdict.written == (str(run_yaml),)


class TestReload:
    def test_a_consumed_one_shot_trigger_is_dropped(self) -> None:
        """The pipeline consumes ``input.calib``; leaving it on screen invites a re-apply."""
        prev = {
            "input": {"path": "a.txt", "calib": {"g0xyz": [0.0, 0.0, 1.0]}},
            "filter": {"max": {"g": 1.0}},
        }
        merged = rl.compose_reload_cfg(prev, {"input": {"path": "a.txt", "coefs": {"path": "c.yaml"}}})
        assert "calib" not in merged["input"]
        assert merged["input"]["coefs"] == {"path": "c.yaml"}  # the disk values win
        assert merged["filter"]["max"]["g"] == 1.0  # untouched sections survive

    def test_a_trigger_still_on_disk_is_kept(self) -> None:
        prev = {"input": {"calib": {"g0xyz": [0.0, 0.0, 1.0]}}}
        disk = {"input": {"calib": {"g0xyz": [0.0, 0.0, 2.0]}}}
        assert rl.compose_reload_cfg(prev, disk)["input"]["calib"]["g0xyz"] == [0.0, 0.0, 2.0]

    def test_a_clean_processed_row_is_reloaded(self) -> None:
        assert rl.reloadable("i_p01 - (tube)", ["i_p01"]) is True

    def test_a_dirty_row_is_never_reloaded(self) -> None:
        """Reloading would discard the user's unsaved edits."""
        assert rl.reloadable("i_p01 - (tube)", ["i_p01"], dirty_cfg=True) is False
        assert rl.reloadable("i_p01 - (tube)", ["i_p01"], dirty_meta=True) is False

    def test_another_model_is_never_matched_by_number_alone(self) -> None:
        """``i_p01`` and ``i01`` are different probes — identity is the whole pcid."""
        assert rl.reloadable("i_p01", ["i01"]) is False

    def test_an_unprocessed_row_is_not_reloaded(self) -> None:
        assert rl.reloadable("i_p01", ["i02"]) is False

    def test_an_unparseable_stem_matches_itself(self) -> None:
        assert rl.reloadable("weird name!", ["weird name!"]) is True


class TestSplitResult:
    def test_the_worker_result_splits_into_processed_and_failed(self) -> None:
        """The pipeline's return is variable-length — only the two leading lists matter."""
        assert rl.split_result((["i01"], ["i02"], None, [])) == (["i01"], ["i02"])
        assert rl.split_result((["i01"], [], None, [], None, {})) == (["i01"], [])

    def test_an_unexpected_result_is_empty_not_an_error(self) -> None:
        assert rl.split_result(None) == ([], [])
        assert rl.split_result("done") == ([], [])
        assert rl.split_result(()) == ([], [])
