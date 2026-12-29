"""Tests for find_stale_cfgs — stale detection without ProbeFiles."""

from __future__ import annotations


import pytest

from tcm.config_yaml import find_stale_cfgs
from tcm.format import pcid_key


class TestFindStaleCfgs:
    """find_stale_cfgs detects stale configs by checking YAML input.path existence."""

    def test_all_valid_returns_empty(self, tmp_path):
        """When all YAML input.paths exist, returns empty dict."""
        run_dir = tmp_path / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        real_file = tmp_path / "data.txt"
        real_file.write_text("data\n")
        (run_dir / "@i_01.yaml").write_text(f"input:\n path: {real_file}\n")
        assert find_stale_cfgs({"i01": ["@i_01"]}, run_dir) == {}

    def test_missing_path_detected(self, tmp_path):
        """YAML referencing non-existent file → pcid in stale dict with its stem."""
        run_dir = tmp_path / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        (run_dir / "@i_01.yaml").write_text("input:\n path: /nonexistent/file.txt\n")
        result = find_stale_cfgs({"i01": ["@i_01"]}, run_dir)
        assert "i01" in result, f"{result=!r}"
        assert result["i01"] == ["@i_01"], f"{result=!r}"

    def test_missing_yaml_file_detected(self, tmp_path):
        """When YAML file itself doesn't exist, pcid is stale with its stem."""
        run_dir = tmp_path / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        result = find_stale_cfgs({"i01": ["@i_01"]}, run_dir)
        assert "i01" in result, f"{result=!r}"
        assert result["i01"] == ["@i_01"], f"{result=!r}"

    def test_no_probe_files_needed(self, tmp_path):
        """Signature has no ProbeFiles parameter — works without discover_probes."""
        run_dir = tmp_path / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        real_file = tmp_path / "data.txt"
        real_file.write_text("data\n")
        (run_dir / "@i_01.yaml").write_text(f"input:\n path: {real_file}\n")
        (run_dir / "@i_02.yaml").write_text("input:\n path: /nonexistent/other.txt\n")
        result = find_stale_cfgs({"i01": ["@i_01"], "i02": ["@i_02"]}, run_dir)
        assert result == {"i02": ["@i_02"]}, f"{result=!r}"

    @pytest.mark.parametrize(
        ("name", "fragment"),
        [
            pytest.param("@i_1.txt", "dated file with this suffix will be generated", id="undated"),
            pytest.param("240101_0000@i_1.txt", "does not exist yet", id="dated"),
        ],
    )
    def test_missing_corrected_with_raw_sibling_is_generatable_info(self, tmp_path, caplog, name, fragment):
        """``@`` absent but raw present: INFO in the journal, config is not stale."""
        run_dir = tmp_path / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        raw = tmp_path / "I_001.TXT"
        raw.write_text("data\n")
        at = tmp_path / name
        (run_dir / "@i_01.yaml").write_text(f"raw:\n  path: {at}\n")
        with caplog.at_level("INFO", logger="tcm.config_yaml"):
            result = find_stale_cfgs({"i01": ["@i_01"]}, run_dir)
        assert result == {}, f"generatable config must not be stale: {result=}"
        assert fragment in caplog.text and "I_001.TXT" in caplog.text and "first full read" in caplog.text, (
            f"the journal must name the missing file, its raw source and the full read: {caplog.text!r}"
        )

    def test_missing_without_counterpart_warns_stale(self, tmp_path, caplog):
        """No file and no raw counterpart: WARNING naming the stale config."""
        run_dir = tmp_path / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        (run_dir / "@i_01.yaml").write_text("raw:\n  path: /nonexistent/file.txt\n")
        with caplog.at_level("WARNING", logger="tcm.config_yaml"):
            result = find_stale_cfgs({"i01": ["@i_01"]}, run_dir)
        assert result == {"i01": ["@i_01"]}, f"{result=}"
        assert "matches no existing raw data" in caplog.text, (
            f"the journal must warn about the stale config: {caplog.text!r}"
        )

    def test_multiple_stems_per_pcid(self, tmp_path):
        """When a pcid has multiple stems, all stale ones are listed."""
        run_dir = tmp_path / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        real_file = tmp_path / "data.txt"
        real_file.write_text("data\n")
        # i67 has two YAMLs — one stale, one valid
        (run_dir / "251204_1823@i_067.yaml").write_text("input:\n path: /nonexistent/old.txt\n")
        (run_dir / "251204_1823@i_67.yaml").write_text(f"input:\n path: {real_file}\n")
        result = find_stale_cfgs({"i67": ["251204_1823@i_067", "251204_1823@i_67"]}, run_dir)
        assert result == {"i67": ["251204_1823@i_067"]}, f"{result=!r}"


class TestPcidKey:
    """format.pcid_key — canonical identity for config stem ↔ input.path matching.

    Regression: raw device file names (``INKL_P05_маг``) were skipped against
    generated config stems (``i_p05-маг``) — comment separators not normalized.
    """

    @pytest.mark.parametrize(
        ("a", "b"),
        [
            pytest.param("i_p05-маг", "INKL_P05_маг", id="dash-vs-underscore-comment"),
            pytest.param("260624_1255@i_p05-маг", "INKL_P05_маг", id="dated-stem-vs-raw-file"),
            pytest.param("@i_p5-маг", "INKL_P05_маг", id="legacy-stem-vs-raw-file"),
            pytest.param("i_p5-press", "INKL_P05_Press", id="case-insensitive-comment"),
            pytest.param("i_90", "i90", id="pcid-formatting"),
        ],
    )
    def test_matching_identities(self, a, b):
        assert pcid_key(a) == pcid_key(b), f"{pcid_key(a)!r} != {pcid_key(b)!r}"

    @pytest.mark.parametrize(
        ("a", "b"),
        [
            pytest.param("i_90-backup260723", "i_90", id="backup-copy"),
            pytest.param("i_p05-маг", "INKL_P05_Press", id="different-comments"),
            pytest.param("i_p05", "i_b05", id="different-models"),
        ],
    )
    def test_distinct_identities(self, a, b):
        assert pcid_key(a) != pcid_key(b), f"{pcid_key(a)!r} == {pcid_key(b)!r}"
