"""Tests for run() orchestrator pipeline.

Covers: discover → generate configs → process.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from omegaconf import DictConfig, OmegaConf

from tcm import _constants, cli, config, config_yaml, processing
import tcm.scan_probe

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def project_dir(tmp_path):
    """Project directory with _raw/ containing test CSV files."""
    raw = tmp_path / _constants.RAW_DIR_NAME
    raw.mkdir()
    for name in ("i_01.txt", "i_02.txt"):
        (raw / name).write_text(
            "2024,06,13,12,00,00,100,200,300\n2024,06,13,12,00,01,101,201,301\n",
            encoding="utf-8",
        )
    return tmp_path


@pytest.fixture()
def make_cfg():
    """Factory fixture: build a DictConfig for run()."""

    def _make(project_dir: Path, ids=None):
        raw = project_dir / _constants.RAW_DIR_NAME
        return DictConfig(
            {
                "raw": {"path": str(raw / "*i*.txt")},
                "processing": {"binning": {"dt_bins": [0]}},
                "control": {"execution": {"return_": config.Return.END}},
                "ids": ids,
            }
        )

    return _make


def _mock_config_yaml(mocker, *, existed=None, stale=None, save_ret=None):
    """Patch all config_yaml functions run() calls."""
    mocker.patch.object(config_yaml, "get_existed_cfgs", return_value=existed or {})
    mocker.patch.object(config_yaml, "find_stale_cfgs", return_value=set())
    mocker.patch.object(config_yaml, "save_config_to_yaml", return_value=save_ret or {})
    mocker.patch.object(tcm.scan_probe, "sync_yamls_devmeta_and_hydra")


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path_val", "ids_val", "existed", "exc_type", "match"),
    [
        pytest.param(None, None, {}, ValueError, "raw.path", id="no-path"),
        pytest.param("/raw/i.txt", ["i99"], {"i01": ["@i_01"]}, ValueError, "no configs", id="unknown-id"),
    ],
)
def test_run_errors(path_val, ids_val, existed, exc_type, match, tmp_path, mocker):
    """run() raises the expected error for invalid inputs."""
    if path_val and not path_val.startswith("/no"):
        p = tmp_path / _constants.RAW_DIR_NAME / "i.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
        path_val = str(p)

    cfg = DictConfig(
        {
            "raw": {"path": path_val},
            "control": {"execution": {"return_": config.Return.END}},
            "ids": ids_val,
        }
    )
    _mock_config_yaml(mocker, existed=existed)
    with pytest.raises(exc_type, match=match):
        processing.run(cfg)


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------


class TestRunPipeline:
    """run(cfg) happy-path scenarios."""

    def test_generates_and_processes(self, project_dir, make_cfg, mocker):
        """Empty config dir → save_config_to_yaml → process each."""
        cfg = make_cfg(project_dir)
        raw_dir = project_dir / _constants.RAW_DIR_NAME
        run_dir = raw_dir / "cfg_proc" / "run"

        mocker.patch(
            "tcm.config_yaml.get_existed_cfgs",
            side_effect=[{}, {"i01": ["@i_01"], "i02": ["@i_02"]}],
        )
        mocker.patch.object(config_yaml, "find_stale_cfgs", return_value=set())
        mocker.patch.object(config_yaml, "save_config_to_yaml", return_value={})
        mock_sync = mocker.patch.object(tcm.scan_probe, "sync_yamls_devmeta_and_hydra")

        def _load_matching_stem(yaml_path):
            """Return config with raw.path stem matching the YAML stem."""
            yaml_stem = Path(yaml_path).stem.rsplit("@", 1)[-1]
            return DictConfig(
                {
                    "raw": {"path": str(raw_dir / f"{yaml_stem}.txt")},
                    "processing": {"binning": {"dt_bins": [0]}},
                }
            )

        mocker.patch.object(OmegaConf, "load", side_effect=_load_matching_stem)
        mock_proc = mocker.patch.object(processing, "run_processing")

        run_dir.mkdir(parents=True)
        for stem in ("@i_01", "@i_02"):
            yaml_stem = stem.rsplit("@", 1)[-1]
            (run_dir / f"{stem}.yaml").write_text(f"raw:\n    path: {raw_dir / f'{yaml_stem}.txt'}\n")

        processing.run(cfg)
        assert mock_proc.call_count == 2
        mock_sync.assert_called_once()  # regression: time_ranges sync invoked

    @pytest.mark.parametrize(
        ("ids", "expected_count"),
        [pytest.param(None, 2, id="all-configs"), pytest.param(["i01"], 1, id="filter-by-ids")],
    )
    def test_processes_with_or_without_filter(self, project_dir, make_cfg, mocker, ids, expected_count):
        """Empty id → all configs; explicit ids → filtered."""
        cfg = make_cfg(project_dir, ids=ids)
        raw_dir = project_dir / _constants.RAW_DIR_NAME
        run_dir = raw_dir / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        for stem in ("@i_01", "@i_02"):
            yaml_stem = stem.rsplit("@", 1)[-1]
            (run_dir / f"{stem}.yaml").write_text(f"raw:\n    path: {raw_dir / f'{yaml_stem}.txt'}\n")
        _mock_config_yaml(mocker, existed={"i01": ["@i_01"], "i02": ["@i_02"]})

        def _load_matching_stem(yaml_path):
            yaml_stem = Path(yaml_path).stem.rsplit("@", 1)[-1]
            return DictConfig(
                {
                    "raw": {"path": str(raw_dir / f"{yaml_stem}.txt")},
                    "processing": {"binning": {"dt_bins": [0]}},
                }
            )

        mocker.patch.object(OmegaConf, "load", side_effect=_load_matching_stem)
        mock_proc = mocker.patch.object(processing, "run_processing")

        processing.run(cfg)
        assert mock_proc.call_count == expected_count

    def test_backup_only_dir_regenerates(self, project_dir, make_cfg, mocker):
        """Lone explicit-only backup in run dir → excluded from discovery,
        canonical config regenerated and processed; backup never processed."""
        cfg = make_cfg(project_dir)
        raw_dir = project_dir / _constants.RAW_DIR_NAME
        run_dir = raw_dir / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        raw_file = raw_dir / "i_01.txt"
        backup = run_dir / "@i_01 - backup260908_150251.yaml"
        backup.write_text(f"raw:\n    path: {raw_file}\n")

        def _fake_save(_cfg, _dirs, **_kwargs):  # generation writes the correctly-named config
            (run_dir / "@i_01.yaml").write_text(f"raw:\n    path: {raw_file}\n")

        mocker.patch.object(config_yaml, "save_config_to_yaml", side_effect=_fake_save)
        mocker.patch.object(tcm.scan_probe, "sync_yamls_devmeta_and_hydra")
        mock_proc = mocker.patch.object(processing, "run_processing")

        processing.run(cfg)

        assert mock_proc.call_count == 1
        assert Path(mock_proc.call_args.args[0].raw.path).stem == "i_01"
        assert backup.exists()  # user backup kept on disk, never processed

    def test_trigger_only_dir_regenerates(self, project_dir, make_cfg, mocker):
        """Trigger artifacts / no-``@`` names are not configs: regenerate the canonical one."""
        cfg = make_cfg(project_dir)
        raw_dir = project_dir / _constants.RAW_DIR_NAME
        run_dir = raw_dir / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        raw_file = raw_dir / "i_01.txt"
        trigger = run_dir / "(000101_0000-i_01).yaml"
        trigger.write_text(f"raw:\n    path: {raw_file}\n")
        bare = run_dir / "000101_0000-i_01.yaml"
        bare.write_text(f"raw:\n    path: {raw_file}\n")

        def _fake_save(_cfg, _dirs, **_kwargs):
            (run_dir / "@i_01.yaml").write_text(f"raw:\n    path: {raw_file}\n")

        mocker.patch.object(config_yaml, "save_config_to_yaml", side_effect=_fake_save)
        mocker.patch.object(tcm.scan_probe, "sync_yamls_devmeta_and_hydra")
        mock_proc = mocker.patch.object(processing, "run_processing")

        processing.run(cfg)

        assert mock_proc.call_count == 1, "ignored stems must not suppress regeneration"
        assert Path(mock_proc.call_args.args[0].raw.path).stem == "i_01"
        assert trigger.exists() and bare.exists(), "ignored YAMLs stay untouched, never processed"

    def test_no_configs_exits_cleanly(self, project_dir, make_cfg, mocker):
        """No configs + no files → no processing, no crash."""
        cfg = make_cfg(project_dir)
        _mock_config_yaml(mocker)
        mock_proc = mocker.patch.object(processing, "run_processing")

        processing.run(cfg)
        mock_proc.assert_not_called()

    def test_sync_devmeta_called_after_generation(self, project_dir, make_cfg, mocker):
        """Regression: run() must invoke sync_yamls_devmeta_and_hydra after generation.

        Was lost in xr-native replacement (old 24xx_clc_hy.py called it;
        processing.run did not), so time_ranges from info_devices.yaml were
        never recorded in run YAMLs.
        """
        cfg = make_cfg(project_dir)
        raw_dir = project_dir / _constants.RAW_DIR_NAME
        run_dir = raw_dir / "cfg_proc" / "run"

        mocker.patch.object(config_yaml, "get_existed_cfgs", side_effect=[{}, {"i01": ["@i_01"]}])
        mocker.patch.object(config_yaml, "find_stale_cfgs", return_value=set())
        mocker.patch.object(config_yaml, "save_config_to_yaml", return_value={})
        mock_sync = mocker.patch.object(tcm.scan_probe, "sync_yamls_devmeta_and_hydra")

        def _load_matching_stem(yaml_path):
            yaml_stem = Path(yaml_path).stem.rsplit("@", 1)[-1]
            return DictConfig(
                {
                    "raw": {"path": str(raw_dir / f"{yaml_stem}.txt")},
                    "processing": {"binning": {"dt_bins": [0]}},
                }
            )

        mocker.patch.object(OmegaConf, "load", side_effect=_load_matching_stem)
        mocker.patch.object(processing, "run_processing")

        run_dir.mkdir(parents=True)
        (run_dir / "@i_01.yaml").write_text("raw:\n    path: dummy\n")

        processing.run(cfg)
        mock_sync.assert_called_once()
        # dev_dir = dir_raw.parent (cruise folder, where info_devices.yaml lives)
        assert mock_sync.call_args.args[0] == raw_dir.parent
        assert mock_sync.call_args.args[1] == run_dir

    def test_ghost_config_skipped_when_stem_mismatches_input_path(
        self,
        project_dir,
        make_cfg,
        mocker,
        caplog,
    ):
        """YAML whose stem ≠ raw.path stem is skipped (manual copy/backup)."""
        cfg = make_cfg(project_dir)
        raw_dir = project_dir / _constants.RAW_DIR_NAME
        run_dir = raw_dir / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)

        real_input = raw_dir / "@i_01.txt"
        real_input.write_text("data\n")  # create actual file so stale check passes
        # Real config: stem matches raw.path stem
        (run_dir / "@i_01.yaml").write_text(f"raw:\n    path: {real_input}\n")
        # Ghost config: manually copied YAML — same raw.path as the real one
        ghost_name = "@i_p1 \u2014 \u043a\u043e\u043f\u0438\u044f.yaml"
        (run_dir / ghost_name).write_text(f"raw:\n    path: {real_input}\n")

        _mock_config_yaml(
            mocker,
            existed={
                "i01": ["@i_01", "@i_p1 \u2014 \u043a\u043e\u043f\u0438\u044f"],
            },
        )

        # Both YAMLs point to the same real_input file (simulates copy scenario)
        cfg_for_real = DictConfig(
            {
                "raw": {"path": str(real_input)},
                "processing": {"binning": {"dt_bins": [0]}},
            }
        )
        cfg_for_ghost = DictConfig(
            {
                "raw": {"path": str(real_input)},
                "processing": {"binning": {"dt_bins": [0]}},
            }
        )
        mocker.patch(
            "tcm.processing.OmegaConf.load",
            # Loaded once for the pre-compute burst fill and again during
            # process_loading_yaml — real & ghost cfgs are identical here,
            # so repeat the sequence to cover both passes.
            side_effect=[cfg_for_real, cfg_for_ghost] * 2,
        )
        mock_proc = mocker.patch.object(processing, "run_processing")

        with caplog.at_level("WARNING", logger="tcm.processing"):
            processing.run(cfg)

        # Only the real config is processed; the whitespace-named one is skipped
        # (identity differs) under the new discovery rules.
        assert mock_proc.call_count == 1
        assert "skipping" in caplog.text.lower()
        assert "manual copy" in caplog.text.lower()

    @pytest.mark.parametrize(
        ("filter_kind", "pattern", "expected"),
        [
            # raw.path regex — matches resolved filenames i_01.txt, i_02.txt
            pytest.param("raw.path", r"i_(01|02).txt", 2, id="raw.path-regex"),
            # raw.path glob — extension dot unescaped triggers glob mode
            pytest.param("raw.path", "*_01.txt", 1, id="raw.path-glob"),
            # raw.path .yaml suffix regex — matches stems @i_01, @i_02
            pytest.param("yaml_path", r"@i_(01|02)", 2, id="yaml_path-regex"),
            # raw.path .yaml suffix regex with .yaml in pattern — Path.stem strips it
            pytest.param("yaml_path", r"@i_(01|02).yaml", 2, id="yaml_path-regex-yaml"),
            # raw.path .yaml suffix glob — starts with * (invalid regex → glob mode)
            pytest.param("yaml_path", "*_01", 1, id="yaml_path-glob"),
            # raw.path .yaml suffix glob with .yaml in pattern
            pytest.param("yaml_path", "*_01.yaml", 1, id="yaml_path-glob-yaml"),
        ],
    )
    def test_filter_by_pattern(self, project_dir, mocker, filter_kind, pattern, expected):
        """Regex/glob patterns in raw.path filter correctly.

        Creates 3 YAMLs (i01, i02, i03) and verifies that only those matching
        the pattern are processed.  YAMLs store resolved absolute paths (never
        the user's CLI pattern).  The filter matches the CLI pattern against
        each YAML's resolved raw.path filename (or stem for .yaml suffix).
        """
        raw_dir = project_dir / _constants.RAW_DIR_NAME
        run_dir = raw_dir / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)

        existed: dict[str, list[str]] = {}
        for i in (1, 2, 3):
            stem = f"@i_{i:02d}"
            yaml_stem = stem.split("@", 1)[-1]  # "i_01", "i_02", "i_03"
            (run_dir / f"{stem}.yaml").write_text(f"raw:\n    path: {raw_dir / f'{yaml_stem}.txt'}\n")
            existed.setdefault(f"i{i:02d}", []).append(stem)

        _mock_config_yaml(mocker, existed=existed)

        input_cfg: dict = {"path": str(raw_dir / "*i*.txt"), "ids": None}
        if filter_kind == "raw.path":
            input_cfg["path"] = str(raw_dir / pattern)
        else:
            # .yaml suffix → processing.run derives yaml_path from path_in.stem
            input_cfg["path"] = str(run_dir / f"{pattern}.yaml")

        cfg = DictConfig(
            {
                "raw": input_cfg,
                "processing": {"binning": {"dt_bins": [0]}},
                "control": {"execution": {"return_": config.Return.END}},
            }
        )

        def _load_stem(yaml_path):
            s = Path(yaml_path).stem.rsplit("@", 1)[-1]
            return DictConfig(
                {
                    "raw": {"path": str(raw_dir / f"{s}.txt")},
                    "processing": {"binning": {"dt_bins": [0]}},
                }
            )

        mocker.patch.object(OmegaConf, "load", side_effect=_load_stem)
        mock_proc = mocker.patch.object(processing, "run_processing")

        processing.run(cfg)
        assert mock_proc.call_count == expected, (
            f"{filter_kind}={pattern!r}: expected {expected} calls, got {mock_proc.call_count}"
        )

    def test_pattern_naming_original_file_keeps_corrected_config(self, project_dir, mocker):
        """A pattern written with the raw spelling ``I_058.TXT`` keeps a config storing ``@i_58.txt``.

        Regression: the stored path is normalised (``@``, zero-stripped number,
        lower-case extension), so a literal pattern over original names missed it.
        """
        raw_dir = project_dir / _constants.RAW_DIR_NAME
        run_dir = raw_dir / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        (run_dir / "@i_58.yaml").write_text(
            f"raw:\n    path: {(raw_dir / '@i_58.txt').as_posix()}\n", encoding="utf-8"
        )
        (raw_dir / "I_058.TXT").write_bytes(b"")  # raw counterpart still on disk
        _mock_config_yaml(mocker, existed={"i58": ["@i_58"]})

        cfg = DictConfig(
            {
                "raw": {"path": (raw_dir / "I_058.TXT").as_posix()},
                "processing": {"binning": {"dt_bins": [0]}},
                "control": {"execution": {"return_": config.Return.CFG_FROM_ARGS}},
            }
        )
        mock_proc = mocker.patch.object(processing, "run_processing")

        processing.run(cfg)

        assert mock_proc.call_count == 1, (
            f"raw-spelling pattern must keep the corrected config, got {mock_proc.call_count} calls"
        )

    def test_composite_selection_keeps_raw_counterpart(self, project_dir, mocker):
        """Composite ``(@i_66[.]TXT|@i_70[.]TXT)`` keeps a YAML backed by raw ``I_70.TXT``.

        Regression: the GUI joins two corrected file names into one composite
        path.  A pre-existing config for the second probe may still point to the
        raw source; a literal filename full-match dropped it, so only one tab
        was produced despite both files being selected.
        """
        raw_dir = project_dir / _constants.RAW_DIR_NAME
        run_dir = raw_dir / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        corrected = ("@i_66.TXT", "@i_70.TXT")
        (run_dir / "@i_66.yaml").write_text(f"raw:\n    path: {raw_dir / corrected[0]}\n", encoding="utf-8")
        (run_dir / "@i_70.yaml").write_text(f"raw:\n    path: {raw_dir / 'I_70.TXT'}\n", encoding="utf-8")
        _mock_config_yaml(mocker, existed={"i66": ["@i_66"], "i70": ["@i_70"]})
        # Same normalization the GUI applies to a multi-file Browse.
        composite = f"({'|'.join(name.replace('.', '[.]') for name in corrected)})"

        cfg = DictConfig(
            {
                "raw": {"path": str(raw_dir / composite)},
                "processing": {"binning": {"dt_bins": [0]}},
                "control": {"execution": {"return_": config.Return.CFG_FROM_ARGS}},
            }
        )
        mock_proc = mocker.patch.object(processing, "run_processing")

        processing.run(cfg)

        assert mock_proc.call_count == 2, (
            "composite selection must keep corrected config and raw counterpart; "
            f"expected 2 calls, got {mock_proc.call_count}"
        )

    def test_pattern_keeps_repaired_config_without_raw_sibling(self, project_dir, mocker):
        """Selected raw names keep configs whose raw file the repair already consumed.

        Regression: repairing ``INKL_B28.txt`` renames it to the corrected
        ``221103_0752@i_b28.txt``; the raw.path filter then found no on-disk raw
        sibling, the literal pattern missed the corrected path, and the second
        selected file silently produced no config.  Identity matching on the
        pattern literals keeps it regardless of disk state.
        """
        raw_dir = project_dir / _constants.RAW_DIR_NAME
        run_dir = raw_dir / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        (raw_dir / "I_019.TXT").write_bytes(b"")  # untouched raw counterpart
        (raw_dir / "221103_0752@i_b28.txt").write_bytes(b"")  # repair output; INKL_B28.txt gone
        (run_dir / "231012_1624@i19.yaml").write_text(
            f"raw:\n    path: {(raw_dir / 'I_019.TXT').as_posix()}\n", encoding="utf-8"
        )
        (run_dir / "221004_0752@i_b28.yaml").write_text(
            f"raw:\n    path: {(raw_dir / '221103_0752@i_b28.txt').as_posix()}\n", encoding="utf-8"
        )
        _mock_config_yaml(
            mocker,
            existed={"i19": ["231012_1624@i19"], "i_b28": ["221004_0752@i_b28"]},
        )

        cfg = DictConfig(
            {
                "raw": {"path": str(raw_dir / r"(I_019\.TXT|INKL_B28\.txt)")},
                "processing": {"binning": {"dt_bins": [0]}},
                "control": {"execution": {"return_": config.Return.CFG_FROM_ARGS}},
            }
        )
        mock_proc = mocker.patch.object(processing, "run_processing")

        processing.run(cfg)

        assert mock_proc.call_count == 2, (
            "both selected files must keep their configs even after repair renamed the raw; "
            f"expected 2 calls, got {mock_proc.call_count}"
        )

    def test_unmatched_entered_file_warns(self, project_dir, mocker, caplog):
        """An explicitly entered file that produced no config is warned by name."""
        raw_dir = project_dir / _constants.RAW_DIR_NAME
        run_dir = raw_dir / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        (raw_dir / "I_019.TXT").write_bytes(b"")
        (run_dir / "231012_1624@i19.yaml").write_text(
            f"raw:\n    path: {(raw_dir / 'I_019.TXT').as_posix()}\n", encoding="utf-8"
        )
        _mock_config_yaml(mocker, existed={"i19": ["231012_1624@i19"]})

        cfg = DictConfig(
            {
                "raw": {"path": str(raw_dir / r"(I_019\.TXT|INKL_B28\.txt)")},
                "processing": {"binning": {"dt_bins": [0]}},
                "control": {"execution": {"return_": config.Return.CFG_FROM_ARGS}},
            }
        )
        mock_proc = mocker.patch.object(processing, "run_processing")

        with caplog.at_level("WARNING", logger="tcm.processing"):
            processing.run(cfg)

        assert mock_proc.call_count == 1
        assert "INKL_B28.txt matched no config" in caplog.text, (
            f"the unmatched entered file must be named, got:\n{caplog.text}"
        )

    def test_entered_file_matched_via_dated_spelling_stays_silent(self, project_dir, mocker, caplog):
        """Entered raw name vs dated ``@`` in the config: identity match — DEBUG only, no warning."""
        raw_dir = project_dir / _constants.RAW_DIR_NAME
        run_dir = raw_dir / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        (raw_dir / "INKL_P19.TXT").write_bytes(b"")
        (run_dir / "261225_1005@i_p19.yaml").write_text(
            f"raw:\n    path: {(raw_dir / '261225_1005@i_p19.txt').as_posix()}\n", encoding="utf-8"
        )
        _mock_config_yaml(mocker, existed={"i_p19": ["261225_1005@i_p19"]})

        cfg = DictConfig(
            {
                "raw": {"path": str(raw_dir / r"(INKL_P19\.TXT)")},
                "processing": {"binning": {"dt_bins": [0]}},
                "control": {"execution": {"return_": config.Return.CFG_FROM_ARGS}},
            }
        )
        mock_proc = mocker.patch.object(processing, "run_processing")

        with caplog.at_level("DEBUG", logger="tcm.processing"):
            processing.run(cfg)

        assert mock_proc.call_count == 1
        assert "matched no config" not in caplog.text, (
            f"an identity match through the dated spelling must not warn, got:\n{caplog.text}"
        )
        assert "matched config via 261225_1005@i_p19.txt" in caplog.text, (
            f"the debug trace must name the stored spelling that matched: {caplog.text}"
        )

    def test_unselected_config_stays_silent(self, project_dir, mocker, caplog):
        """Configs the pattern did not select are the normal case — no warning."""
        raw_dir = project_dir / _constants.RAW_DIR_NAME
        run_dir = raw_dir / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        (raw_dir / "I_019.TXT").write_bytes(b"")
        (raw_dir / "221103_0752@i_b28.txt").write_bytes(b"")
        (run_dir / "231012_1624@i19.yaml").write_text(
            f"raw:\n    path: {(raw_dir / 'I_019.TXT').as_posix()}\n", encoding="utf-8"
        )
        (run_dir / "221004_0752@i_b28.yaml").write_text(
            f"raw:\n    path: {(raw_dir / '221103_0752@i_b28.txt').as_posix()}\n", encoding="utf-8"
        )
        _mock_config_yaml(
            mocker,
            existed={"i19": ["231012_1624@i19"], "i_b28": ["221004_0752@i_b28"]},
        )

        cfg = DictConfig(
            {
                "raw": {"path": str(raw_dir / r"(I_019\.TXT)")},
                "processing": {"binning": {"dt_bins": [0]}},
                "control": {"execution": {"return_": config.Return.CFG_FROM_ARGS}},
            }
        )
        mock_proc = mocker.patch.object(processing, "run_processing")

        with caplog.at_level("WARNING", logger="tcm.processing"):
            processing.run(cfg)

        assert mock_proc.call_count == 1
        assert "matched no config" not in caplog.text, (
            f"unselected configs must not warn, got:\n{caplog.text}"
        )

    def test_replaced_entered_file_rewrites_search_pattern(self, project_dir, mocker):
        """A repair-replaced entered file is swapped in the pattern for its corrected names.

        ``INKL_B28.txt`` was consumed by the repair and split into
        ``221103_0752@i_b28.txt`` + ``.part2``: the alternation must drop the
        deleted raw spelling and name both parts instead (published to the GUI
        as ``rt.search_path`` for the search field).
        """
        from tcm_gui.progress_bridge import set_runtime
        from tcm_gui.runtime import Runtime

        raw_dir = project_dir / _constants.RAW_DIR_NAME
        run_dir = raw_dir / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        (raw_dir / "I_019.TXT").write_bytes(b"")
        (raw_dir / "221103_0752@i_b28.txt").write_bytes(b"")
        (raw_dir / "221103_0752@i_b28.part2.txt").write_bytes(b"")
        (run_dir / "231012_1624@i19.yaml").write_text(
            f"raw:\n    path: {(raw_dir / 'I_019.TXT').as_posix()}\n", encoding="utf-8"
        )
        (run_dir / "221004_0752@i_b28.yaml").write_text(
            f"raw:\n    path: {(raw_dir / '221103_0752@i_b28.txt').as_posix()}\n", encoding="utf-8"
        )
        _mock_config_yaml(
            mocker,
            existed={"i19": ["231012_1624@i19"], "i_b28": ["221004_0752@i_b28"]},
        )

        cfg = DictConfig(
            {
                "raw": {"path": str(raw_dir / r"(I_019\.TXT|INKL_B28\.txt)")},
                "processing": {"binning": {"dt_bins": [0]}},
                "control": {"execution": {"return_": config.Return.CFG_FROM_ARGS}},
            }
        )
        mock_proc = mocker.patch.object(processing, "run_processing")
        rt = Runtime()
        rt.search_path = None
        set_runtime(rt)
        try:
            processing.run(cfg)
        finally:
            set_runtime(None)

        expected = (
            f"{raw_dir.as_posix()}/(I_019\\.TXT|221103_0752@i_b28\\.txt|221103_0752@i_b28\\.part2\\.txt)"
        )
        assert rt.search_path == expected, (
            f"search pattern must name the replacements, got {rt.search_path!r}, expected {expected!r}"
        )
        assert mock_proc.call_count == 2, f"both surviving configs must run, got {mock_proc.call_count} calls"

    def test_yaml_path_composite_with_regex_specials(self, project_dir, mocker):
        """Composite ``(s1|s2).yaml`` keeps stems with literal regex specials.

        tcm_gui.worker._run joins stems verbatim into "(s1|s2).yaml" and
        processing.run matches the composite alternatives literally — "(tube)"
        in a file name is a literal, not a regex group (regression: RUN
        dropped the zeroing config from the alternation).
        """
        raw_dir = project_dir / _constants.RAW_DIR_NAME
        run_dir = raw_dir / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        stems = ["230811_1622@i_p05-маг", "260625_1708@i_p05-zeroing(tube)"]
        for stem in stems:
            (run_dir / f"{stem}.yaml").write_text(f"raw:\n    path: {(raw_dir / 'x.txt').as_posix()}\n")
        _mock_config_yaml(mocker, existed={"i_p05": stems})

        def _load(yp):
            s = Path(yp).stem  # full stem incl date prefix → identity-checkable raw.path
            return DictConfig(
                {
                    "raw": {"path": str(raw_dir / f"{s}.txt")},
                    "processing": {"binning": {"dt_bins": [0]}},
                },
            )

        mocker.patch.object(OmegaConf, "load", side_effect=_load)
        mock_proc = mocker.patch.object(processing, "run_processing")

        cfg = DictConfig(
            {
                # Built exactly as tcm_gui.worker._run does (plain join)
                "raw": {"path": str(run_dir / f"({'|'.join(stems)}).yaml")},
                "processing": {"binning": {"dt_bins": [0]}},
                "control": {"execution": {"return_": config.Return.END}},
            }
        )

        processing.run(cfg)
        assert mock_proc.call_count == 2, "Stem with '(tube)' dropped from composite filter"

    def test_copied_file_with_new_comment_regenerates_config(self, project_dir, mocker):
        """A copied source file (same probe, new comment) is a new source for generation."""
        raw_dir = project_dir / _constants.RAW_DIR_NAME
        copy_file = raw_dir / "@i_p5-zeroing(tube) — копия.TXT"
        copy_file.write_text("dummy\n", encoding="utf-8")
        mocker.patch.object(
            config_yaml,
            "get_existed_cfgs",
            return_value={"i_p05": ["@i_p05-zeroing(tube)"]},
        )
        mocker.patch.object(config_yaml, "find_stale_cfgs", return_value=set())
        mock_save = mocker.patch.object(config_yaml, "save_config_to_yaml")
        mocker.patch.object(tcm.scan_probe, "sync_yamls_devmeta_and_hydra")
        mocker.patch.object(processing, "run_processing")

        cfg = DictConfig(
            {
                "raw": {"path": str(copy_file)},
                "processing": {"binning": {"dt_bins": [0]}},
                "control": {"execution": {"return_": config.Return.END}},
            }
        )

        processing.run(cfg)

        # Existing config is for the original comment; the copy must trigger
        # generation instead of being filtered out silently.
        mock_save.assert_called_once()

    def test_data_composite_with_regex_specials(self, project_dir, mocker):
        """Data multi-selection matches each literal relative path under root."""
        import re

        raw_dir = project_dir / _constants.RAW_DIR_NAME
        run_dir = raw_dir / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        files = [
            raw_dir / "sub1" / "INKL_P05_zeroing(tube).TXT",
            raw_dir / "sub2" / "INKL_P06_zeroing(tube).TXT",
        ]
        stems = ["@i_p05-zeroing(tube)", "@i_p06-zeroing(tube)"]
        cfg_by_stem = {stem: f for stem, f in zip(stems, files, strict=True)}
        for stem, src in cfg_by_stem.items():
            src.parent.mkdir(parents=True, exist_ok=True)
            src.write_text("dummy\n", encoding="utf-8")
            (run_dir / f"{stem}.yaml").write_text(f"raw:\n    path: {src.as_posix()}\n", encoding="utf-8")
        _mock_config_yaml(mocker, existed={"i_p05": [stems[0]], "i_p06": [stems[1]]})

        def _load(yp):
            stem = Path(yp).stem
            return DictConfig(
                {
                    "raw": {"path": str(cfg_by_stem[stem])},
                    "processing": {"binning": {"dt_bins": [0]}},
                }
            )

        mocker.patch.object(OmegaConf, "load", side_effect=_load)
        mock_proc = mocker.patch.object(processing, "run_processing")

        rels = [f.relative_to(raw_dir).as_posix() for f in files]
        composite = f"({'|'.join(re.escape(r) for r in rels)})"
        cfg = DictConfig(
            {
                "raw": {"path": f"{raw_dir.as_posix()}/{composite}"},
                "processing": {"binning": {"dt_bins": [0]}},
                "control": {"execution": {"return_": config.Return.END}},
            }
        )

        processing.run(cfg)
        assert mock_proc.call_count == 2


# ---------------------------------------------------------------------------
# Binary inputs (NC/HDF5) — skip text-file probe discovery
# ---------------------------------------------------------------------------


class TestBinaryInputSkipsDiscovery:
    """run(cfg) bypasses ``cfg_proc/run/*.yaml`` discovery for NC/HDF5.

    Binary files carry their own coefs (``/{tbl}/coef/``) and are not part of
    the per-text-file discovery pipeline.  ``run`` must call ``run_processing``
    directly per ``input.tables`` entry and never touch ``config_yaml.*``.
    """

    def _cfg(self, project_dir, tables):
        raw = project_dir / _constants.RAW_DIR_NAME
        raw.mkdir(exist_ok=True)
        return DictConfig(
            {
                "raw": {"path": str(raw / "260624.raw.nc"), "tables": list(tables)},
                "processing": {"binning": {"dt_bins": [0]}},
                "control": {"execution": {"return_": config.Return.END}},
            }
        )

    def test_skip_discovery_for_nc(self, tmp_path, mocker):
        """NC path → configs generated per table, no discovery sweep, one process each."""
        cfg = self._cfg(tmp_path, ["incl_p05"])
        mock_get = mocker.patch.object(config_yaml, "get_existed_cfgs")
        mock_save = mocker.patch.object(config_yaml, "save_config_to_yaml")
        mock_sync = mocker.patch.object(tcm.scan_probe, "sync_yamls_devmeta_and_hydra")
        mock_proc = mocker.patch.object(processing, "run_processing")

        processing.run(cfg)

        mock_get.assert_not_called()
        mock_save.assert_called_once()
        mock_sync.assert_not_called()
        mock_proc.assert_called_once()
        assert mock_proc.call_args[0][0].raw.tables == ["incl_p05"]

    @pytest.mark.parametrize("ext", sorted(processing._EXT_BINARY), ids=str)
    def test_callable_for_all_binary_exts(self, tmp_path, mocker, ext):
        """Every binary extension triggers the direct path."""
        cfg = self._cfg(tmp_path, ["incl63"])
        cfg.raw.path = cfg.raw.path.replace(".nc", ext)
        mocker.patch.object(processing, "run_processing")
        for name in ("get_existed_cfgs", "save_config_to_yaml"):
            mocker.patch(f"tcm.config_yaml.{name}")
        mocker.patch.object(tcm.scan_probe, "sync_yamls_devmeta_and_hydra")
        processing.run(cfg)  # must not raise / not fall through to discovery

    def test_one_run_processing_per_table(self, tmp_path, mocker):
        """Multiple tables in one binary file → one ``run_processing`` each."""
        cfg = self._cfg(tmp_path, ["incl63", "incl64"])
        mocker.patch.object(config_yaml, "get_existed_cfgs")
        mocker.patch.object(config_yaml, "save_config_to_yaml")
        mocker.patch.object(tcm.scan_probe, "sync_yamls_devmeta_and_hydra")
        mock_proc = mocker.patch.object(processing, "run_processing")

        processing.run(cfg)

        assert mock_proc.call_count == 2
        pinned = [list(c.args[0].raw.tables) for c in mock_proc.call_args_list]
        assert pinned == [["incl63"], ["incl64"]]

    def test_scan_mode_returns_tuple_not_none(self, tmp_path, mocker):
        """CFG_FROM_ARGS on NC falls through to the shared sweep (never None).

        Regression: the binary branch bare-returned ``None``, which crashed
        ``tcm_gui.Worker._scan`` at ``ScanResult.from_raw(None)``.  Scan must
        also pass the concrete file to generation — binary
        ``_gen_metadata`` maps ``Path`` over its inputs.
        """
        cfg = self._cfg(tmp_path, ["incl*"])
        cfg.control.execution.return_ = config.Return.CFG_FROM_ARGS
        mock_save = mocker.patch.object(config_yaml, "save_config_to_yaml")
        mock_proc = mocker.patch.object(processing, "run_processing")
        mocker.patch.object(tcm.scan_probe, "sync_yamls_devmeta_and_hydra", return_value={})

        result = processing.run(cfg)

        assert result is not None and len(result) in (4, 5)
        assert result[3] == []  # save mocked → no YAMLs exist → nothing collected
        mock_proc.assert_not_called()  # no configs → process_loading_yaml early-out
        assert mock_save.call_args.args[1] == [Path(cfg.raw.path)]

    def test_scan_collects_all_table_probes_best_source(self, tmp_path, mocker):
        """Scan on a multi-probe NC collects every table probe's best config.

        Regression (261217.raw.nc): only the YAML whose ``raw.path`` was the
        NC itself survived the filename filter — probes whose existing
        config points at their txt original were dropped.  Identity scope
        now matches by table probe; per probe the entered-file source wins
        over a comment-bearing txt config, and non-table probes stay out.
        """
        cfg = self._cfg(tmp_path, ["incl*"])
        cfg.control.execution.return_ = config.Return.CFG_FROM_ARGS
        raw = Path(cfg.raw.path).parent
        nc_path = Path(cfg.raw.path)
        nc_path.write_bytes(b"")  # concrete trigger; table list is mocked below
        run_dir = raw / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)

        def _txt(name):
            p = raw / name
            p.write_text("2024,06,13,12,00,00,1,2,3\n", encoding="utf-8")
            return p

        def _yaml(stem, path, extra=""):
            (run_dir / f"{stem}.yaml").write_text(
                f"# @package _global_\nraw:\n  path: '{path}'\n{extra}", encoding="utf-8"
            )

        _yaml("260101_0000@i_01", _txt("260101_0000@i_01.txt"))  # txt config, table probe
        _yaml("260101_0000@i_02", nc_path, "  tables: [incl02]\n")  # NC config, table probe
        _yaml("260101_0000@i_02-компас", _txt("260101_0000@i_02-компас.txt"))  # comment twin
        _yaml("260101_0000@i_03", _txt("260101_0000@i_03.txt"))  # not a table probe

        mocker.patch.object(config_yaml, "_discover_tables", return_value=["incl01", "incl02"])
        mocker.patch.object(config_yaml, "save_config_to_yaml")
        mocker.patch.object(tcm.scan_probe, "sync_yamls_devmeta_and_hydra", return_value={})
        mocker.patch.object(processing, "run_processing", side_effect=lambda c: c)

        result = processing.run(cfg)

        assert sorted(stem for stem, _, _ in result[3]) == ["260101_0000@i_01", "260101_0000@i_02"]


# ---------------------------------------------------------------------------
# main() end-to-end
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_hydra():
    """Reset GlobalHydra state between tests."""
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    yield
    GlobalHydra.instance().clear()
    sys.modules.pop("scripts.tcm_proc", None)


class TestMainEndToEnd:
    """main() → @hydra.main → run(cfg)."""

    def test_composes_and_calls_run(self, tmp_path, monkeypatch, mocker):
        """Reproduces: python -m scripts.tcm_proc D:/data/_raw/*i*.txt"""
        raw_dir = tmp_path / _constants.RAW_DIR_NAME
        raw_dir.mkdir()
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["prog", str(raw_dir / "*I*.txt")])

        mock_run = mocker.patch.object(processing, "run")
        cli.call_in_raw_dir(processing.run)

        mock_run.assert_called_once()
        cfg = mock_run.call_args[0][0]
        assert cfg.raw.path is not None
        assert cfg.raw is not None
        assert cfg.coefficients is not None
        assert cfg.processing is not None
        assert cfg.write is not None
        assert cfg.control is not None

    @pytest.mark.parametrize(
        "extra_args,check",
        [
            pytest.param(
                ["write.tsv.text_path=./custom"],
                lambda cfg: "custom" in str(cfg.write.tsv.text_path),
                id="override-out-path",
            ),
            pytest.param(
                ["+ids=[i01]"],
                lambda cfg: list(cfg.ids) == ["i01"],
                id="override-ids",
            ),
        ],
    )
    def test_main_passes_overrides(self, tmp_path, monkeypatch, mocker, extra_args, check):
        """Hydra CLI overrides flow through to run(cfg)."""
        raw_dir = tmp_path / _constants.RAW_DIR_NAME
        raw_dir.mkdir()
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["prog", str(raw_dir / "*I*.txt")] + extra_args)

        mock_run = mocker.patch.object(processing, "run")
        cli.call_in_raw_dir(processing.run)

        cfg = mock_run.call_args[0][0]
        assert check(cfg), f"Override not applied: {extra_args}"

    def test_main_rejects_missing_raw(self, tmp_path, monkeypatch, mocker):
        """main() exits or errors when input has no _raw/ ancestor."""
        f = tmp_path / "no_raw_here.txt"
        f.touch()
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["prog", "no_raw_here.txt"])

        mock_run = mocker.patch.object(processing, "run")
        cli.call_in_raw_dir(processing.run)
        cfg = mock_run.call_args[0][0]
        # Path resolved without _raw/ — find_dir_raw_absolute falls back to parent
        assert cfg.raw.path is not None

    def test_main_autoassigns_raw_dir(self, tmp_path, monkeypatch, mocker, caplog):
        """main() proceeds when input lacks `_raw/` ancestor — with a warning."""
        no_raw = tmp_path / "incoming"
        no_raw.mkdir()
        (no_raw / "i_01.txt").write_text("2024,06,13,12,00,00,100,200,300\n")

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["prog", str(no_raw / "i_01.txt")])

        mock_run = mocker.patch.object(processing, "run")
        with caplog.at_level("WARNING", logger="tcm.processing"):
            cli.call_in_raw_dir(processing.run)

        mock_run.assert_called_once()
        assert "Using deepest dir as anchor" in caplog.text, (
            f"Expected 'Using deepest dir as anchor' warning in log, got: {caplog.text}"
        )

    def test_main_rejects_data_inside_project(self, tmp_path, monkeypatch, mocker, caplog):
        """Data inside the code project is rejected up front (before Hydra).

        The guard reads :data:`_constants.REPO_ROOT` — dev checkout, envs
        nested in the repo, and the frozen distributive (exe dir) alike.
        It must fire BEFORE ``find_dir_raw_absolute`` — otherwise the
        misleading "Not standard input path" warning precedes the error.
        """
        raw_dir = tmp_path / _constants.RAW_DIR_NAME
        raw_dir.mkdir()
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["prog", str(raw_dir / "*I*.txt")])
        monkeypatch.setattr(_constants, "REPO_ROOT", tmp_path)

        mock_run = mocker.patch.object(processing, "run")
        with caplog.at_level("WARNING"):
            with pytest.raises(FileNotFoundError, match="inside the code project"):
                cli.call_in_raw_dir(processing.run)
        mock_run.assert_not_called()
        assert "Not standard input path" not in caplog.text, (
            f"inside-repo rejection must precede anchor resolution, got: {caplog.text}"
        )

    def test_empty_path_means_cwd_rejected_inside_project(self, tmp_path, monkeypatch, mocker):
        """Empty raw.path means "./" — rejected when cwd is in the project.

        Regression: an empty path skipped the worker in the GUI and anchored
        the pipeline at the launch cwd, creating cfg_proc/ in the repo.
        """
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["prog"])
        monkeypatch.setattr(_constants, "REPO_ROOT", tmp_path)

        mock_run = mocker.patch.object(processing, "run")
        with pytest.raises(FileNotFoundError, match="inside the code project"):
            cli.call_in_raw_dir(processing.run, raw={"path": ""})
        mock_run.assert_not_called()

    def test_empty_path_means_cwd_allowed_outside_project(self, tmp_path, monkeypatch, mocker):
        """Empty raw.path = "./" is a legitimate scan when cwd holds data."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["prog"])
        # Project lives elsewhere — cwd is plain data territory.
        monkeypatch.setattr(_constants, "REPO_ROOT", tmp_path / "somewhere_else")

        mock_run = mocker.patch.object(processing, "run")
        cli.call_in_raw_dir(processing.run, raw={"path": ""})
        mock_run.assert_called_once()
        # "./" resolved to the real cwd before reaching the pipeline
        cfg = mock_run.call_args[0][0]
        assert Path(cfg.raw.path) == tmp_path.resolve()


class TestSafeCfgDir:
    """Last-line guard: cfg_proc/ subdirs are never created in the project."""

    def test_refuses_inside_repo(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_constants, "REPO_ROOT", tmp_path)
        with pytest.raises(SystemExit):
            cli.safe_cfg_dir(tmp_path / "cfg_proc" / "run")
        assert not (tmp_path / "cfg_proc").exists()

    def test_creates_outside_repo(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_constants, "REPO_ROOT", tmp_path / "repo")
        target = tmp_path / "data" / "cfg_proc" / "run"
        created = cli.safe_cfg_dir(target)
        assert created == target.resolve()
        assert target.is_dir()

    def test_repo_root_frozen_distributive(self, monkeypatch, tmp_path):
        """Frozen build: the protected root is the executable's directory."""
        exe = tmp_path / "dist" / "tcm_proc.exe"
        exe.parent.mkdir(parents=True)
        exe.touch()
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        monkeypatch.setattr(sys, "executable", str(exe))
        assert _constants._repo_root() == exe.parent.resolve()


def test_nonstandard_notice_once_per_directory(tmp_path, caplog):
    """One notice per non-standard dir; a standard ``_raw`` dir is silent."""
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    raw = tmp_path / _constants.RAW_DIR_NAME
    raw.mkdir()
    with caplog.at_level("WARNING", logger="tcm.cli"):
        cli._warn_nonstandard_dir(incoming)
        cli._warn_nonstandard_dir(incoming)
        cli._warn_nonstandard_dir(raw)
    assert caplog.text.count("Not standard input path") == 1, caplog.text


class TestCounterpartMatching:
    """Stored corrected config retained when the user enters the raw filename."""

    def test_stored_corrected_config_retained_for_raw_entry(self, tmp_path, mocker):
        data_dir = tmp_path / "incoming"
        data_dir.mkdir()
        src = data_dir / "INKL_P01.TXT"
        src.write_text("dummy\n", encoding="utf-8")
        (data_dir / "@i_p1.TXT").write_text("dummy\n", encoding="utf-8")
        cfgdir = data_dir / "cfg_proc" / "run"
        cfgdir.mkdir(parents=True)
        (cfgdir / "@i_p1.yaml").write_text(
            f"# @package _global_\nraw:\n    path: '{data_dir / '@i_p1.TXT'}'\n"
            "processing:\n  binning:\n    dt_bins: [0]\n",
            encoding="utf-8",
        )
        # Non-probe YAML: get_existed_cfgs keeps it via its raw-stem fallback;
        # sync must not re-parse it as a probe (regression: TypeError on None).
        notes_src = data_dir / "notes.txt"
        notes_src.write_text("dummy\n", encoding="utf-8")
        (cfgdir / "notes.yaml").write_text(
            f"# @package _global_\nraw:\n    path: '{notes_src}'\nprocessing:\n  binning:\n    dt_bins: [0]\n",
            encoding="utf-8",
        )
        mocker.patch("tcm.config_yaml.gen_metadata", return_value=iter([]))
        mocker.patch(
            "tcm.processing.run_processing",
            return_value=OmegaConf.create({"raw": {"path": str(data_dir / "@i_p1.TXT")}}),
        )

        cfg = DictConfig(
            {
                "raw": {"path": str(src)},
                "ids": None,
                "processing": {"binning": {"dt_bins": [0]}},
                "control": {"execution": {"return_": config.Return.CFG_FROM_ARGS}},
            }
        )
        res = processing.run(cfg)
        collected_stems = [stem for stem, _, _ in (res[3] if res else [])]
        assert "@i_p1" in collected_stems, f"counterpart config dropped: {collected_stems!r}"

    def test_sync_ignores_unparseable_config_stem(self, tmp_path):
        """A non-probe YAML must not crash the metadata sync."""
        dir_cfgs = tmp_path / "run"
        dir_cfgs.mkdir()
        (dir_cfgs / "notes.yaml").write_text("raw:\n    path: x\n", encoding="utf-8")
        result = tcm.scan_probe.sync_yamls_devmeta_and_hydra(tmp_path, dir_cfgs, {"notes": ["notes"]})
        assert result is None, "no metadata file must yield no sync result"


class TestRunDirWithoutRaw:
    """Arbitrary data dir without ``_raw`` on path — scan then yaml-trigger Run.

    Regression: Run re-derived the anchor from the ``cfg_proc/run/(stems).yaml``
    trigger (built by ``tcm_gui.worker._run``); without a ``_raw`` ancestor the
    fallback returned the config dir itself, so run() found 0 configs and
    nothing was processed. Anchor inside ``cfg_proc`` resolves to its parent.
    """

    @pytest.fixture()
    def data_dir(self, tmp_path, mocker):
        """Temp dir (no ``_raw``) with a device file; gen_metadata stubbed."""
        data_dir = tmp_path / "incoming"
        data_dir.mkdir()
        src = data_dir / "INKL_P01.TXT"
        src.write_text("dummy\n", encoding="utf-8")
        cfg1 = {"raw": {"path": str(src)}, "coefficients": {}}
        mocker.patch(
            "tcm.config_yaml.gen_metadata",
            return_value=iter([(cfg1, (False, "i_p01", None))]),
        )
        mocker.patch.object(tcm.scan_probe, "sync_yamls_devmeta_and_hydra")
        return data_dir

    @staticmethod
    def _cfg(path: str, return_: config.Return) -> DictConfig:
        return DictConfig(
            {
                "raw": {"path": path},
                "ids": None,
                "processing": {"binning": {"dt_bins": [0]}},
                "control": {"execution": {"return_": return_}},
            }
        )

    def test_scan_then_yaml_trigger_run(self, data_dir, mocker):
        """Scan generates configs; Run via the (stems).yaml trigger processes them."""
        # Scan (as GUI does): CFG_FROM_ARGS discovers + generates configs without processing.
        scan = processing.run(self._cfg(str(data_dir), config.Return.CFG_FROM_ARGS))
        run_dir = data_dir / "cfg_proc" / "run"
        stems = sorted(f.stem for f in run_dir.glob("*.yaml"))
        assert stems == ["@i_p01"], f"scan must generate the config, got {stems}"
        assert scan[4]["@i_p01"]["newly_generated"] is True, (
            f"scan must mark the generated config for the GUI overlay - {scan[4]!r}"
        )

        # Run (worker._run): trigger = cfg_proc/run/(stems).yaml under dir_raw.
        trigger = run_dir / f"({'|'.join(stems)}).yaml"
        mock_run_processing = mocker.patch("tcm.processing.run_processing")
        processed, failed, last_cfg, _, _rebinds = processing.run(self._cfg(str(trigger), config.Return.END))

        assert processed == ["i_p01"], f"failed: {failed!r}"  # NOT [] — probe found and processed
        assert processed and not failed
        mock_run_processing.assert_called_once()
        assert Path(last_cfg.raw.path) == data_dir / "@i_p1.TXT"
