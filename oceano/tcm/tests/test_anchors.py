"""Anchor discovery — collect_anchors branching + merge_existed_cfgs (tcm/anchors.py).

Single-anchor paths never touch meta_finder; the multi-anchor sweep delegates
to meta_finder.file_finder (no unfiltered rglob, no file reads).
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from tcm import anchors


def _device_dir(root: Path, name: str) -> Path:
    raw = root / name / "_raw"
    raw.mkdir(parents=True)
    return raw


class TestCollectAnchors:
    def test_raw_dir_trigger(self, tmp_path):
        """Trigger IS the _raw dir → [dir_raw], no discovery."""
        raw = tmp_path / "_raw"
        raw.mkdir()
        assert anchors.collect_anchors(raw, raw) == [raw]

    def test_file_trigger(self, tmp_path):
        """File trigger → [dir_raw]."""
        raw = tmp_path / "_raw"
        raw.mkdir()
        f = raw / "@i_01.txt"
        f.write_text("x", encoding="utf-8")
        assert anchors.collect_anchors(f, raw) == [raw]

    def test_multi_anchor_real_discovery(self, tmp_path):
        """Parent trigger with N device dirs → sorted _raw anchors via meta_finder."""
        r1 = _device_dir(tmp_path, "251201_ABP64@i,t-chain")
        r2 = _device_dir(tmp_path, "251202_ABP65@i")
        assert anchors.collect_anchors(tmp_path, tmp_path) == sorted([r1.resolve(), r2.resolve()])

    def test_device_dir_itself_as_trigger(self, tmp_path):
        """Trigger == device dir (fallback dir_raw) → its own _raw via the root branch."""
        raw = _device_dir(tmp_path, "251201_ABP64@i,t-chain")
        dev = raw.parent
        assert anchors.collect_anchors(dev, dev) == [raw.resolve()]

    def test_no_device_dirs_single_anchor(self, tmp_path, monkeypatch):
        """Discovery miss → [dir_raw]; caller enumerates and raises if empty."""
        monkeypatch.setattr(anchors, "_anchors_via_meta_finder", lambda root: None)
        assert anchors.collect_anchors(tmp_path, tmp_path) == [tmp_path]

    def test_meta_finder_failure_fast(self, tmp_path, monkeypatch):
        """Discovery crash → FileNotFoundError (never fabricated anchors)."""

        def _boom(root):
            raise RuntimeError("meta_finder down")

        monkeypatch.setattr(anchors, "_anchors_via_meta_finder", _boom)
        with pytest.raises(FileNotFoundError, match="Anchor discovery requires meta_finder"):
            anchors.collect_anchors(tmp_path, tmp_path)


class TestMetaFinderGuard:
    def test_file_trigger_returns_none_without_device_scan(self, tmp_path, monkeypatch, caplog):
        """A file trigger must not reach meta_finder.find_device_dirs and must stay silent."""
        from meta_finder import file_finder

        def _boom(_path):
            raise AssertionError("file trigger must be rejected before find_device_dirs")

        monkeypatch.setattr(file_finder, "find_device_dirs", _boom)
        src = tmp_path / "@i_66.TXT"
        src.write_text("dummy\n", encoding="utf-8")
        with caplog.at_level(logging.DEBUG, logger="tcm.anchors"):
            assert anchors._anchors_via_meta_finder(src) is None, (
                "non-directory triggers have no device anchors and must not warn in meta_finder"
            )
        assert not caplog.records, "non-directory trigger is an expected branch — log nothing"


class TestMergeExistedCfgs:
    def _run_dir(self, raw: Path, *stems: str) -> Path:
        d = raw / "cfg_proc" / "run"
        d.mkdir(parents=True, exist_ok=True)
        for s in stems:
            (d / f"{s}.yaml").write_text("# @package _global_\ninput:\n  path: 'x'\n", encoding="utf-8")
        return d

    def test_merge_and_primary(self, tmp_path):
        """{pcid: stems} merged across anchors; primary = first anchor's run dir."""
        r1 = _device_dir(tmp_path, "251201_ABP64@i,t-chain")
        r2 = _device_dir(tmp_path, "251202_ABP65@i")
        self._run_dir(r1, "@i_01", "@i_02")
        self._run_dir(r2, "@i_01")
        merged, primary = anchors.merge_existed_cfgs([r1, r2])
        assert primary == r1 / "cfg_proc" / "run"
        assert merged["i01"] == ["@i_01"]
        assert merged["i02"] == ["@i_02"]

    def test_anchor_without_run_dir_skipped(self, tmp_path):
        """Anchors lacking cfg_proc/run contribute nothing (no crash)."""
        r1 = _device_dir(tmp_path, "251201_ABP64@i,t-chain")
        merged, _ = anchors.merge_existed_cfgs([r1])
        assert merged == {}

    def test_empty_anchors_raises(self):
        with pytest.raises(ValueError, match="anchors must not be empty"):
            anchors.merge_existed_cfgs([])

    def test_explicit_only_backup_ignored(self, tmp_path):
        """Explicit-only backup yamls stay invisible to matching."""
        r1 = _device_dir(tmp_path, "251201_ABP64@i,t-chain")
        self._run_dir(r1, "@i_01", "@i_01 - backup251201_120000")
        merged, _ = anchors.merge_existed_cfgs([r1])
        assert merged == {"i01": ["@i_01"]}
