"""Tests for tcm/config_yaml.py — run YAML generation and loading."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from tcm._constants import RAW_DIR_NAME
from tcm.config_yaml import (
    _ry,
    find_stale_cfgs,
    gen_metadata,
    get_existed_cfgs,
    is_ignored_config_stem,
    save_config_to_yaml,
    update_run_yaml,
)


def _cfg(path: Path) -> dict:
    """Minimal unified-model run config for generation tests."""
    return {
        "raw": {"path": path, "tables": ["incl*"], "time_correction": {}},
        "coefficients": {},
        "processing": {"binning": {}},
        "write": {},
    }


def _cfg1(path: Path, **raw) -> dict:
    """Per-probe config stub as gen_metadata yields it (raw + empty stages)."""
    return {
        "raw": {"path": str(path), **raw, "time_correction": {}},
        "coefficients": {},
        "processing": {"binning": {}},
        "write": {},
    }


class TestSaveRunYaml:
    """save_config_to_yaml writes to cfg_proc/run/{source_stem}.yaml."""

    @pytest.mark.parametrize(
        "stem",
        [
            pytest.param("@i_01", id="corrected-stem"),
        ],
    )
    def test_creates_file_at_project_level(self, tmp_path, mocker, stem):
        """YAML written to project_dir/cfg_proc/run/ (parent of _raw/)."""
        raw_dir = tmp_path / RAW_DIR_NAME
        raw_dir.mkdir()
        src_file = raw_dir / f"{stem}.txt"
        src_file.write_text("dummy\n")

        cfg1 = _cfg1(src_file)
        mocker.patch(
            "tcm.config_yaml.gen_metadata",
            return_value=iter([(cfg1, (False, "i_01", None))]),
        )

        save_config_to_yaml(_cfg(src_file), [src_file])

        # Configs at _raw/cfg_proc/run/ (not project_dir)
        run_dir = raw_dir / "cfg_proc" / "run"
        assert run_dir.is_dir(), f"cfg_proc/run/ not created at {run_dir}"
        yaml_files = list(run_dir.glob("*.yaml"))
        assert len(yaml_files) >= 1, "No YAML files created"
        for f in yaml_files:
            assert not re.search(r"_\d{8}_\d{6}", f.stem), (
                f"Filename {f.name} contains full timestamp — expected stem-only naming"
            )

    def test_dated_name_when_time_ranges(self, tmp_path, mocker):
        """cfg1 with time_ranges[0] → filename ``{yymmdd_hhmm}@{pcid}.yaml``."""
        raw_dir = tmp_path / RAW_DIR_NAME
        raw_dir.mkdir()
        src_file = raw_dir / "@i_01.txt"
        src_file.write_text("dummy\n")

        cfg1 = _cfg1(
            src_file,
            time_ranges=["2025-07-05T14:19:00", "2025-07-05T15:00:00"],
        )
        mocker.patch(
            "tcm.config_yaml.gen_metadata",
            return_value=iter([(cfg1, (False, "i_01", None))]),
        )

        save_config_to_yaml(_cfg(src_file), [src_file])

        run_dir = raw_dir / "cfg_proc" / "run"
        yaml_files = list(run_dir.glob("*.yaml"))
        assert len(yaml_files) == 1
        assert yaml_files[0].name == "250705_1419@i_01.yaml"

    def test_out_overrides_apply_to_written_yaml(self, tmp_path, mocker):
        """``out_overrides`` overwrite full defaults only in the generated YAML."""
        raw_dir = tmp_path / RAW_DIR_NAME
        raw_dir.mkdir()
        src_file = raw_dir / "@i_01.txt"
        src_file.write_text("dummy\n")

        cfg1 = _cfg1(src_file)
        cfg1["processing"]["binning"] = {"dt_bins": [0, 2, 600, 3600, 7200], "dt_bins_min_save_text": 1}
        mocker.patch(
            "tcm.config_yaml.gen_metadata",
            return_value=iter([(cfg1, (False, "i_01", None))]),
        )

        save_config_to_yaml(
            _cfg(src_file),
            [src_file],
            out_overrides={"processing": {"binning": {"dt_bins": [0], "dt_bins_min_save_text": 0}}},
        )

        yaml_file = next((raw_dir / "cfg_proc" / "run").glob("*.yaml"))
        with yaml_file.open(encoding="utf-8") as f:
            data = _ry(write=False).load(f)
        binning = data["processing"]["binning"]
        assert binning["dt_bins"] == [0], f"binning override lost: {binning!r}"
        assert binning["dt_bins_min_save_text"] == 0, f"min-save override lost: {binning!r}"

    def test_undated_name_when_no_time_ranges(self, tmp_path, mocker):
        """cfg1 without time_ranges → filename ``@{pcid}.yaml`` (no date prefix)."""
        raw_dir = tmp_path / RAW_DIR_NAME
        raw_dir.mkdir()
        src_file = raw_dir / "@i_01.txt"
        src_file.write_text("dummy\n")

        cfg1 = _cfg1(src_file)
        mocker.patch(
            "tcm.config_yaml.gen_metadata",
            return_value=iter([(cfg1, (False, "i_01", None))]),
        )

        save_config_to_yaml(_cfg(src_file), [src_file])

        run_dir = raw_dir / "cfg_proc" / "run"
        yaml_files = list(run_dir.glob("*.yaml"))
        assert len(yaml_files) == 1
        assert yaml_files[0].name == "@i_01.yaml"

    def test_generation_keeps_discovered_edges_over_info_devices(self, tmp_path, mocker):
        """New configs keep data-discovered edges; info_devices overlays only in the GUI."""
        raw_dir = tmp_path / RAW_DIR_NAME
        raw_dir.mkdir()
        src_file = raw_dir / "@i_p05.txt"
        src_file.write_text("dummy\n")
        metadata_row = [
            "st1",
            10.0,
            2.0,
            "i_p",
            60.0,
            30.0,
            "2024-02-02 00:00:00",
            "2024-02-02 01:30:00",
            "-",
            "-",
            "note",
        ]
        (tmp_path / "info_devices.yaml").write_text(yaml.safe_dump({"ip05": metadata_row}), encoding="utf-8")

        cfg1 = _cfg1(src_file, time_ranges=["2024-01-01T00:00:00", "2024-01-01T06:00:00"])
        mocker.patch(
            "tcm.config_yaml.gen_metadata",
            return_value=iter([(cfg1, (False, "i_p05", None))]),
        )

        save_config_to_yaml(_cfg(raw_dir), [raw_dir])

        run_dir = raw_dir / "cfg_proc" / "run"
        yaml_files = list(run_dir.glob("*.yaml"))
        assert [f.name for f in yaml_files] == ["240101_0000@i_p05.yaml"], (
            "data-discovered edges must supply the config date prefix"
        )
        stored = (_ry(write=False).load(yaml_files[0]) or {})["raw"]["time_ranges"]
        assert stored == ["2024-01-01T00:00:00", "2024-01-01T06:00:00"], (
            "initial generation must stay metadata-free; info_devices overlays the GUI only"
        )

    def test_comment_from_raw_device_name(self, tmp_path, mocker):
        """Raw (non-canonical) device file name suffix → ``-{comment}`` in config name.

        ``INKL_P05_маг.TXT`` has no ``-`` separator — the comment comes from the
        parse_name suffix after the pcid (separators stripped), so files of one
        probe get distinct names instead of colliding on ``@{pcid}.yaml``.
        """
        raw_dir = tmp_path / RAW_DIR_NAME
        raw_dir.mkdir()
        src_file = raw_dir / "INKL_P05_маг.TXT"
        src_file.write_text("dummy\n")

        cfg1 = _cfg1(src_file)
        mocker.patch(
            "tcm.config_yaml.gen_metadata",
            return_value=iter([(cfg1, (False, "i_p05", None))]),
        )

        save_config_to_yaml(_cfg(src_file), [src_file])

        yaml_files = list((raw_dir / "cfg_proc" / "run").glob("*.yaml"))
        assert [f.name for f in yaml_files] == ["@i_p05-маг.yaml"]

    def test_existing_same_identity_suppresses_generation(self, tmp_path, mocker):
        """Any valid same-identity config wins, regardless of its source path.

        A second source of the same probe is a copy; the user must add a comment
        to the data filename to keep multiple sources of one probe.
        """
        raw_dir = tmp_path / RAW_DIR_NAME
        raw_dir.mkdir()
        old_file = raw_dir / "old_I064.TXT"
        old_file.write_text("dummy\n")
        new_file = raw_dir / "@i_064.TXT"
        new_file.write_text("dummy\n")
        run_dir = raw_dir / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        existing_text = f"# @package _global_\nraw:\n    path: {old_file.as_posix()}\n"
        (run_dir / "@i64.yaml").write_text(existing_text, encoding="utf-8")

        cfg1 = _cfg1(new_file)
        mocker.patch(
            "tcm.config_yaml.gen_metadata",
            return_value=iter([(cfg1, (False, "i64", None))]),
        )

        save_config_to_yaml(_cfg(raw_dir), [raw_dir])

        assert [f.name for f in run_dir.glob("*.yaml")] == ["@i64.yaml"], "no second config for same identity"
        assert (run_dir / "@i64.yaml").read_text(encoding="utf-8") == existing_text, (
            "existing config must be left untouched"
        )

    def test_best_source_wins_and_duplicate_source_skipped(self, tmp_path, mocker):
        """One config per identity; binary source ranks above text, duplicates warn."""
        raw_dir = tmp_path / RAW_DIR_NAME
        raw_dir.mkdir()
        txt_file = raw_dir / "@i_064.TXT"
        txt_file.write_text("dummy\n")
        h5_file = raw_dir / "251205.raw@i64,67,90.h5"
        h5_file.write_text("dummy\n")
        cfg_txt = _cfg1(txt_file)
        cfg_h5 = _cfg1(h5_file, tables=["incl_064"])
        mocker.patch(
            "tcm.config_yaml.gen_metadata",
            return_value=iter([(cfg_txt, (False, "i64", None)), (cfg_h5, (False, "i64", None))]),
        )

        save_config_to_yaml(_cfg(raw_dir), [raw_dir])

        run_dir = raw_dir / "cfg_proc" / "run"
        yamls = list(run_dir.glob("*.yaml"))
        assert [f.name for f in yamls] == ["@i64.yaml"], f"one config per identity expected, got {yamls!r}"
        stored = (_ry(write=False).load(yamls[0]) or {})["raw"]

        assert Path(stored["path"]) == h5_file, f"H5 source must win over text, got {stored['path']!r}"
        assert stored["tables"] == ["incl_064"], (
            f"per-table probe must be pinned, got {stored.get('tables')!r}"
        )

    def test_multiprobe_h5_source_generated(self, tmp_path, mocker):
        """A multi-probe H5 file yields one config per table probe (date@probe.yaml)."""
        raw_dir = tmp_path / RAW_DIR_NAME
        raw_dir.mkdir()
        h5_file = raw_dir / "251205.raw@i64,67,90.h5"
        h5_file.write_text("dummy\n")
        cfg1 = _cfg1(h5_file, tables=["incl_064"])
        mocker.patch(
            "tcm.config_yaml.gen_metadata",
            return_value=iter([(cfg1, (False, "i64", None))]),
        )

        save_config_to_yaml(_cfg(raw_dir), [raw_dir])

        run_dir = raw_dir / "cfg_proc" / "run"
        yamls = list(run_dir.glob("*.yaml"))
        assert [f.name for f in yamls] == ["@i64.yaml"], f"expected one per-probe config, got {yamls!r}"
        stored = (_ry(write=False).load(yamls[0]) or {})["raw"]
        assert stored["tables"] == ["incl_064"], f"table must be pinned, got {stored.get('tables')!r}"

    def test_undated_binary_config_gains_date_prefix(self, tmp_path, mocker):
        """Valid undated binary config with stored ``time_ranges`` is renamed in place.

        Legacy ``@pcid.yaml`` files (generated before binary time edges) gain
        the ``yymmdd_hhmm@`` prefix from their stored first edge: pure rename,
        byte-identical content, no backup, same identity.
        """
        raw_dir = tmp_path / RAW_DIR_NAME
        raw_dir.mkdir()
        h5_file = raw_dir / "251201.raw@i68,60,61.h5"
        h5_file.write_text("dummy\n")
        run_dir = raw_dir / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        body = (
            "raw:\n"
            f"    path: {h5_file.as_posix()}\n"
            "    tables: [incl58]\n"
            "    time_ranges: ['2025-12-09T01:10:00', '2025-12-19T02:51:20']\n"
            "coefficients: {}\n"
            "processing:\n"
            "  binning:\n"
            "    dt_bins: [0]\n"
        )
        legacy = run_dir / "@i58.yaml"
        legacy.write_text(body, encoding="utf-8")
        before = legacy.read_bytes()
        mocker.patch("tcm.config_yaml.gen_metadata", return_value=iter([]))

        save_config_to_yaml(_cfg(raw_dir), [raw_dir])

        assert [f.name for f in run_dir.glob("*.yaml")] == ["251209_0110@i58.yaml"]
        assert (run_dir / "251209_0110@i58.yaml").read_bytes() == before

    def test_diagnostics_source_skipped(self, tmp_path, mocker):
        """Files under ``diagnostics/`` are outputs, not config targets."""
        raw_dir = tmp_path / RAW_DIR_NAME
        raw_dir.mkdir()
        diag = raw_dir / "251205_0426_st" / "diagnostics"
        diag.mkdir(parents=True)
        src_file = diag / "@i_064.TXT"
        src_file.write_text("dummy\n")
        cfg1 = _cfg1(src_file)
        mocker.patch(
            "tcm.config_yaml.gen_metadata",
            return_value=iter([(cfg1, (False, "i64", None))]),
        )

        save_config_to_yaml(_cfg(raw_dir), [raw_dir])

        run_dir = raw_dir / "cfg_proc" / "run"
        assert not list(run_dir.glob("*.yaml")), "diagnostics output must not get a config"

    def test_stale_same_identity_regenerates_in_place(self, tmp_path, mocker):
        """A stale same-identity config does not suppress; its name is reused."""
        raw_dir = tmp_path / RAW_DIR_NAME
        raw_dir.mkdir()
        new_file = raw_dir / "@i_064.TXT"
        new_file.write_text("dummy\n")
        run_dir = raw_dir / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        stale = run_dir / "251204_1817@i64.yaml"
        stale.write_text("raw:\n    path: D:/nonexistent/old_I064.TXT\n", encoding="utf-8")

        cfg1 = _cfg1(new_file, time_ranges=["2025-12-04T18:17:26", "2026-05-02T16:51:41"])
        mocker.patch(
            "tcm.config_yaml.gen_metadata",
            return_value=iter([(cfg1, (False, "i64", None))]),
        )

        save_config_to_yaml(_cfg(raw_dir), [raw_dir])

        configs = [f for f in run_dir.glob("*.yaml") if " " not in f.stem]
        assert [f.name for f in configs] == ["251204_1817@i64.yaml"], "stale name reused"
        stored = (_ry(write=False).load(stale) or {})["raw"]

        assert Path(stored["path"]) == new_file, f"stale config must be repointed, got {stored['path']!r}"
        backups = list(run_dir.glob("251204_1817@i64 - original*.yaml"))
        assert len(backups) == 1, (
            f"regeneration must keep the stale config as an original backup: {backups!r}"
        )
        assert "D:/nonexistent/old_I064.TXT" in backups[0].read_text(encoding="utf-8")

    def test_generated_yaml_keys_sorted(self, tmp_path, mocker):
        """Generated YAML field order is stable and alphabetical."""
        raw_dir = tmp_path / RAW_DIR_NAME
        raw_dir.mkdir()
        src_file = raw_dir / "@i_01.txt"
        src_file.write_text("dummy\n")
        cfg1 = _cfg1(src_file)
        cfg1["processing"]["nan_out"] = {"max": {"M": 3.0}}
        mocker.patch(
            "tcm.config_yaml.gen_metadata",
            return_value=iter([(cfg1, (False, "i01", None))]),
        )

        save_config_to_yaml(_cfg(src_file), [src_file])

        text = next((raw_dir / "cfg_proc" / "run").glob("*.yaml")).read_text(encoding="utf-8")
        body = [line for line in text.splitlines() if line and not line.startswith("#")]
        tops = [line for line in body if not line.startswith(" ")]
        assert tops == sorted(tops), f"top-level keys must be sorted, got {tops!r}"

    def test_stale_configs_kept(self, tmp_path, mocker):
        """Stale configs of any identity are never deleted; regeneration
        writes a fresh file alongside (same-name overwrite only)."""
        raw_dir = tmp_path / RAW_DIR_NAME
        raw_dir.mkdir()
        src_file = raw_dir / "INKL_P05_маг.TXT"
        src_file.write_text("dummy\n")
        run_dir = raw_dir / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        # Stale: same identity (i_p05, маг), input.path gone (old machine copy)
        (run_dir / "230811_1622@i_p5-маг.yaml").write_text("raw:\n    path: D:/nonexistent/@i_p5-маг.TXT\n")
        # Stale: different identity (i_p05, 0_v_trube) — no data file, must stay
        (run_dir / "260625_1708@i_p5-0_v_trube.yaml").write_text(
            "raw:\n    path: D:/nonexistent/@i_p5-0_v_trube.TXT\n"
        )

        cfg1 = _cfg1(src_file)
        mocker.patch(
            "tcm.config_yaml.gen_metadata",
            return_value=iter([(cfg1, (False, "i_p05", None))]),
        )

        save_config_to_yaml(_cfg(raw_dir), [raw_dir])

        stems = {f.stem for f in run_dir.glob("*.yaml")}
        assert "@i_p05-маг" in stems, f"{stems=!r}"  # regenerated
        assert "230811_1622@i_p5-маг" in stems, f"{stems=!r}"  # stale same identity kept
        assert "260625_1708@i_p5-0_v_trube" in stems, f"{stems=!r}"  # stale other identity kept

    def test_identity_mismatch_does_not_block_regen(self, tmp_path, mocker):
        """A valid config of another identity pointing at the same file
        (comment-less stem) does not suppress the correctly-named config."""
        raw_dir = tmp_path / RAW_DIR_NAME
        raw_dir.mkdir()
        src_file = raw_dir / "INKL_P05_маг.TXT"
        src_file.write_text("dummy\n")
        run_dir = raw_dir / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        # Valid path, mismatched (comment-less) stem — leftover after rename
        (run_dir / "260624_1255@i_p05.yaml").write_text(f"raw:\n    path: {src_file.as_posix()}\n")

        cfg1 = _cfg1(src_file)
        mocker.patch(
            "tcm.config_yaml.gen_metadata",
            return_value=iter([(cfg1, (False, "i_p05", None))]),
        )

        save_config_to_yaml(_cfg(raw_dir), [raw_dir])

        stems = {f.stem for f in run_dir.glob("*.yaml")}
        assert "@i_p05-маг" in stems, f"{stems=!r}"  # correctly-named config generated
        assert "260624_1255@i_p05" in stems, f"{stems=!r}"  # old mismatched kept (never deleted)

    def test_space_named_copies_do_not_suppress_generation(self, tmp_path, mocker):
        """A space-named copy neither suppresses regeneration nor gets deleted;
        it is skipped at use time because its comment differs."""
        raw_dir = tmp_path / RAW_DIR_NAME
        raw_dir.mkdir()
        src_file = raw_dir / "INKL_P05_маг.TXT"
        src_file.write_text("dummy\n")
        run_dir = raw_dir / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        # Space-named copy with a VALID path: its comment differs, so it must not suppress generation.
        (run_dir / "@i_p05-маг - Copy.yaml").write_text(f"raw:\n    path: {src_file.as_posix()}\n")
        # Space-named copy with a MISSING path: skipped at use, not tracked as stale either.
        (run_dir / "@i_p05-маг — копия.yaml").write_text("raw:\n    path: D:/nonexistent/x.TXT\n")

        cfg1 = _cfg1(src_file)
        mocker.patch(
            "tcm.config_yaml.gen_metadata",
            return_value=iter([(cfg1, (False, "i_p05", None))]),
        )

        save_config_to_yaml(_cfg(raw_dir), [raw_dir])

        stems = {f.stem for f in run_dir.glob("*.yaml")}
        assert "@i_p05-маг" in stems, f"{stems=!r}"  # generated despite valid-path copy
        assert "@i_p05-маг - Copy" in stems, f"{stems=!r}"  # copies never deleted
        assert "@i_p05-маг — копия" in stems, f"{stems=!r}"


class TestPrecomputedDiscovery:
    """The processing.run discovery result is reused by configuration generation."""

    def test_gen_metadata_skips_rescan_when_discovered(self, tmp_path, mocker):
        """Passing the discovery map prevents a second search_csv_files call."""
        raw_dir = tmp_path / RAW_DIR_NAME
        raw_dir.mkdir()
        src = raw_dir / "@i_01.txt"
        src.write_text("dummy\n", encoding="utf-8")
        mocker.patch(
            "tcm.csv_load.search_csv_files",
            side_effect=AssertionError("precomputed discovery must suppress the rescan"),
        )
        rows = list(
            gen_metadata(
                _cfg(raw_dir),
                [src],
                eager=False,
                discovered={("i", "01"): [src]},
            )
        )
        assert len(rows) == 1, f"one probe stub expected, got {rows!r}"
        cfg1, (_, pcid, _) = rows[0]
        assert Path(cfg1["raw"]["path"]) == src, "precomputed source path must reach the config"
        assert pcid == "i01", f"discovered key must determine pcid, got {pcid!r}"

    def test_save_config_forwards_discovered(self, tmp_path, mocker):
        """save_config_to_yaml forwards the caller's discovery map to gen_metadata."""
        raw_dir = tmp_path / RAW_DIR_NAME
        raw_dir.mkdir()
        src = raw_dir / "@i_01.txt"
        src.write_text("dummy\n", encoding="utf-8")
        discovered = {("i", "01"): [src]}
        cfg1 = _cfg1(src)
        gen = mocker.patch("tcm.config_yaml.gen_metadata", return_value=iter([(cfg1, (False, "i_01", None))]))
        save_config_to_yaml(_cfg(raw_dir), [src], discovered=discovered)
        assert gen.call_args.kwargs["discovered"] is discovered, (
            f"save_config_to_yaml must forward discovery kwargs, got {gen.call_args!r}"
        )


class TestGetExistedCfgs:
    """get_existed_cfgs reads from cfg_proc/run/."""

    @pytest.mark.parametrize(
        ("files", "expected_count"),
        [
            pytest.param(["@i_01.yaml", "@i_02.yaml"], 2, id="two-configs"),
            pytest.param([], 0, id="empty-dir"),
        ],
    )
    def test_get_existed_cfgs(self, tmp_path, files, expected_count):
        run_dir = tmp_path / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        for fname in files:
            (run_dir / fname).write_text("raw:\n    path: test.txt\n")

        cfgs = get_existed_cfgs(run_dir)
        assert len(cfgs) >= expected_count

    def test_explicit_only_backup_excluded(self, tmp_path):
        """Explicit-only backups are invisible to discovery — a lone backup
        does not count as an existing config."""
        run_dir = tmp_path / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        (run_dir / "@i_01.yaml").write_text("raw:\n    path: test.txt\n")
        (run_dir / "@i_01 - backup260908_1502.yaml").write_text("raw:\n    path: test.txt\n")

        cfgs = get_existed_cfgs(run_dir)
        stems = [s for ss in cfgs.values() for s in ss]
        assert stems == ["@i_01"], f"explicit-only backup leaked into discovery: {cfgs!r}"

    def test_trigger_stems_excluded(self, tmp_path):
        """GUI Run-trigger artifacts like ``(000101_0000-i_p01).yaml`` are not configs."""
        run_dir = tmp_path / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        (run_dir / "@i_p01.yaml").write_text("raw:\n    path: test.txt\n", encoding="utf-8")
        (run_dir / "(000101_0000-i_p01).yaml").write_text("raw:\n    path: test.txt\n", encoding="utf-8")
        # Missing the documented ``@`` delimiter → not a generated run config.
        (run_dir / "000101_0000-i_p01.yaml").write_text("raw:\n    path: test.txt\n", encoding="utf-8")

        cfgs = get_existed_cfgs(run_dir)
        stems = [s for ss in cfgs.values() for s in ss]
        assert stems == ["@i_p01"], f"ignored stems leaked into discovery: {cfgs!r}"

    @pytest.mark.parametrize(
        ("stem", "expected"),
        [
            pytest.param("@i_p01", False, id="plain"),
            pytest.param("i_p01", True, id="missing-at"),
            pytest.param("000101_0000-i_p01", True, id="missing-at-dated"),
            pytest.param("@i_p01 - Copy", False, id="whitespace-not-ignored"),
            pytest.param("(000101_0000-i_p01)", True, id="trigger-parentheses"),
            pytest.param("(a|b)", True, id="trigger-pipe"),
            pytest.param("260625_1708@i_p05-zeroing(tube)", False, id="comment-parentheses"),
            pytest.param("@i_p05-(tube)", False, id="trailing-comment-parentheses"),
        ],
    )
    def test_is_ignored_config_stem(self, stem, expected):
        assert is_ignored_config_stem(stem) is expected

    def test_calib_stems_explicit_only(self, tmp_path):
        """Retired ``-calib`` configs are invisible unless explicitly requested."""
        run_dir = tmp_path / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        (run_dir / "@i_01.yaml").write_text("raw:\n    path: test.txt\n", encoding="utf-8")
        (run_dir / "@i_01-calib.yaml").write_text("raw:\n    path: test.txt\n", encoding="utf-8")

        default = get_existed_cfgs(run_dir)
        explicit = get_existed_cfgs(run_dir, include_temporary=True)

        default_stems = {s for stems in default.values() for s in stems}
        explicit_stems = {s for stems in explicit.values() for s in stems}
        assert default_stems == {"@i_01"}, f"calib leaked into discovery: {default_stems!r}"
        assert explicit_stems == {"@i_01", "@i_01-calib"}, f"explicit calib missing: {explicit_stems!r}"

    def test_find_stale_cfgs_skips_calib(self, tmp_path):
        """A retired calibration config is not reported as stale."""
        run_dir = tmp_path / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        (run_dir / "@i_01-calib.yaml").write_text("raw:\n    path: /nonexistent/file.txt\n", encoding="utf-8")

        stale = find_stale_cfgs({"i01": ["@i_01-calib"]}, run_dir)

        assert stale == {}, f"calib config must not be stale: {stale!r}"

    def test_find_stale_cfgs(self, tmp_path):
        run_dir = tmp_path / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        (run_dir / "@i_01.yaml").write_text("raw:\n    path: /nonexistent/file.txt\n")

        cfgs = get_existed_cfgs(run_dir)
        stale = find_stale_cfgs(cfgs, run_dir)
        assert "i01" in stale

    @pytest.mark.parametrize(
        ("fname", "expected_pcid"),
        [
            pytest.param("@i_01.yaml", "i01", id="plain-@-prefix"),
            pytest.param("250705_1419@i_01.yaml", "i01", id="dated-prefix"),
            pytest.param("250705_1419@i_p02.yaml", "i_p02", id="dated-prefix-p-model"),
            pytest.param("anything@i_05.yaml", "i05", id="arbitrary-prefix"),
            # Regression: "-1" is a file comment, not a descending device range —
            # a generated config for INKL_P11_1.TXT was silently invisible.
            pytest.param("261218_1325@i_p11-1.yaml", "i_p11", id="dated-prefix-comment"),
            # Ascending tail is still a comment for file names (no ranges in raw files).
            pytest.param("261218_1325@i_p1-2.yaml", "i_p01", id="dated-prefix-ascending-comment"),
        ],
    )
    def test_pcid_extraction_ignores_prefix_before_at(self, tmp_path, fname, expected_pcid):
        """``@`` delimiter: anything before it is not significant for pcid."""
        run_dir = tmp_path / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        (run_dir / fname).write_text("raw:\n    path: test.txt\n")

        cfgs = get_existed_cfgs(run_dir)
        assert expected_pcid in cfgs, f"Expected pcid {expected_pcid} from {fname}, got {list(cfgs)}"

    def test_non_probe_stem_excluded(self, tmp_path):
        """A stem naming no probe per device grammar is skipped, not counted."""
        run_dir = tmp_path / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        (run_dir / "@zzz9.yaml").write_text("raw:\n    path: test.txt\n", encoding="utf-8")

        cfgs = get_existed_cfgs(run_dir)
        assert cfgs == {}, f"non-probe stem leaked into discovery: {cfgs!r}"


class TestUpdateRunYamlRetarget:
    """``target_path`` retargets a generated config without a second rename."""

    def test_target_path_moves_live_config_and_keeps_original_backup(self, tmp_path):
        """Merged result lands at ``target_path``; source is gone; backup keeps old stem."""
        test_description = "update_run_yaml target_path retarget"
        source = tmp_path / "260625_1708@i_p05.yaml"
        target = tmp_path / "230811_1622@i_p05.yaml"
        original = "# @package _global_\nraw:\n    path: old.txt\n"
        source.write_text(original, encoding="utf-8")

        written = update_run_yaml(
            source,
            {"raw": {"time_ranges": ["2023-08-11T16:22:00", "2023-08-11T16:42:00"]}},
            newly_generated=True,
            target_path=target,
        )

        assert written, f"{test_description}: write reported no change"
        assert target.is_file(), f"{test_description}: target missing: {target}"
        assert not source.exists(), f"{test_description}: source still exists: {source}"
        backups = list(tmp_path.glob("260625_1708@i_p05 - original*.yaml"))
        assert len(backups) == 1, f"{test_description}: expected one original backup, got {backups!r}"
        assert backups[0].read_text(encoding="utf-8") == original, (
            f"{test_description}: backup does not hold the pre-write text"
        )
        data = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert data["raw"]["path"] == "old.txt", f"{test_description}: untouched key lost: {data!r}"
        assert data["raw"]["time_ranges"] == ["2023-08-11T16:22:00", "2023-08-11T16:42:00"], (
            f"{test_description}: patch not merged: {data!r}"
        )

    def test_existing_target_keeps_source_untouched(self, tmp_path):
        """A collision must not overwrite the target or drop the source."""
        test_description = "update_run_yaml target collision"
        source = tmp_path / "260625_1708@i_p05.yaml"
        target = tmp_path / "230811_1622@i_p05.yaml"
        source.write_text("# @package _global_\nraw:\n    path: old.txt\n", encoding="utf-8")
        target.write_text("# @package _global_\nraw:\n    path: existing.txt\n", encoding="utf-8")

        written = update_run_yaml(source, {"raw": {"path": "new.txt"}}, target_path=target)

        assert not written, f"{test_description}: collision must be a no-op"
        assert source.is_file(), f"{test_description}: source was removed"
        assert "existing.txt" in target.read_text(encoding="utf-8"), (
            f"{test_description}: target was overwritten"
        )


class TestUpdateRunYamlLegacyPrune:
    """Saving a legacy-spelled config deletes the old spellings, keeps hand extras."""

    def test_legacy_keys_pruned_on_save(self, tmp_path):
        """input.time_ranges next to the new raw.time_ranges patch must not survive the save."""
        test_description = "update_run_yaml prunes legacy keys on save"
        yp = tmp_path / "260101_0000@i_01.yaml"
        yp.write_text(
            "# @package _global_\n"
            "input:\n"
            "    time_ranges: ['2020-01-01T00:00:00']\n"
            "    custom_keep: 7\n"
            "raw:\n"
            "    path: old.txt\n",
            encoding="utf-8",
        )

        written = update_run_yaml(
            yp, {"raw": {"time_ranges": ["2024-01-01T00:00:00", "2024-01-01T01:00:00"]}}
        )

        assert written, f"{test_description}: write reported no change"
        data = yaml.safe_load(yp.read_text(encoding="utf-8"))
        assert "time_ranges" not in (data.get("input") or {}), (
            f"{test_description}: legacy input.time_ranges survived the save: {data!r}"
        )
        assert (data.get("input") or {}).get("custom_keep") == 7, (
            f"{test_description}: hand-edited extra lost: {data!r}"
        )
        assert data["raw"]["time_ranges"] == ["2024-01-01T00:00:00", "2024-01-01T01:00:00"], (
            f"{test_description}: patch not merged: {data!r}"
        )
        assert data["raw"]["path"] == "old.txt", f"{test_description}: untouched key lost: {data!r}"
