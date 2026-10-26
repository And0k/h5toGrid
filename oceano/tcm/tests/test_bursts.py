"""Burst metadata — GET (scan) vs WRITE (run) paths (tcm/bursts.py).

Extraction itself belongs to meta_finder (stubbed here); these tests cover
path resolution, placeholder gating, sid indexing, and the merge/write logic.
"""

from __future__ import annotations

import sys
from pathlib import Path, PurePosixPath

import pytest

from tcm import bursts

_CSV = (
    "yyyy,mm,dd,HH,MM,SS,Ax,Ay,Az,Mx,My,Mz\n"
    "2024,06,13,12,00,00,100,0,1000,200,0,0\n"
    "2024,06,13,12,00,01,101,1,1001,201,1,1\n"
)
_STEM = "230811_1622@i_p5-маг"
_T0, _T1 = "2024-06-13T12:00:00", "2024-06-13T12:00:01"


def _raw_csv(tmp_path: Path, name: str = "i_p05-маг.TXT") -> tuple[Path, Path]:
    raw = tmp_path / "dev" / "_raw"
    raw.mkdir(parents=True)
    f = raw / name
    f.write_text(_CSV, encoding="utf-8")
    return raw, f


def _collected(path: Path, tr=(_T0, _T1)):
    return [(_STEM, "", {"input": {"path": str(path), "time_ranges": list(tr)}})]


class TestIsPlaceholder:
    @pytest.mark.parametrize("v", ["?", "-", "", None])
    def test_placeholders(self, v):
        assert bursts._is_placeholder(v)

    @pytest.mark.parametrize("v", ["x", 0, "2024-01-01"])
    def test_real_values(self, v):
        assert not bursts._is_placeholder(v)


class TestResolveBurstPath:
    def test_loose_existing_parent(self, tmp_path):
        raw, f = _raw_csv(tmp_path)
        assert bursts._resolve_burst_path(str(f), raw) == (raw, PurePosixPath(f.name))

    def test_loose_missing_parent_falls_back(self, tmp_path):
        raw, _ = _raw_csv(tmp_path)
        assert bursts._resolve_burst_path(str(raw / "nope" / "i_01.txt"), raw) == (
            raw,
            PurePosixPath("i_01.txt"),
        )

    def test_archive_composite(self, tmp_path):
        raw, _ = _raw_csv(tmp_path)
        arch = raw / "arch.zip"
        arch.write_bytes(b"PK")
        assert bursts._resolve_burst_path(f"{arch.as_posix()}/inner.txt", raw) == (
            arch,
            PurePosixPath("inner.txt"),
        )


def _hide_submodule(monkeypatch, name: str):
    """Force ``from meta_finder import <name>`` to ImportError in any order.

    Hiding ``sys.modules`` alone is not enough: once any earlier test imported
    the submodule, the package attribute short-circuits the import system.
    """
    import meta_finder

    monkeypatch.setitem(sys.modules, f"meta_finder.{name}", None)
    monkeypatch.delattr(meta_finder, name, raising=False)


class TestExtractBurst:
    def test_no_meta_finder_returns_none(self, tmp_path, monkeypatch):
        """ImportError inside _extract_burst → None (GET/WRITE treat as no-burst)."""
        _hide_submodule(monkeypatch, "data_proc_funcs")
        assert bursts._extract_burst(tmp_path, PurePosixPath("i_01.txt"), 2) is None


class TestCollectBursts:
    def test_empty_collected(self, tmp_path):
        assert bursts.collect_bursts(tmp_path, []) == {}

    def test_missing_path_skipped(self, tmp_path):
        assert bursts.collect_bursts(tmp_path, [("s", "", {"input": {}})]) == {}

    def test_get_returns_tuple(self, tmp_path, monkeypatch):
        raw, f = _raw_csv(tmp_path)
        monkeypatch.setattr(bursts, "_extract_burst", lambda *a: ("2024-06-13T12:00:00", "burst-x"))
        assert bursts.collect_bursts(raw, _collected(f)) == {_STEM: ("2024-06-13T12:00:00", "burst-x")}

    def test_extract_none_skipped(self, tmp_path, monkeypatch):
        raw, f = _raw_csv(tmp_path)
        monkeypatch.setattr(bursts, "_extract_burst", lambda *a: None)
        assert bursts.collect_bursts(raw, _collected(f)) == {}


class TestFillMissingBursts:
    def test_empty_collected_no_write(self, tmp_path):
        raw, _ = _raw_csv(tmp_path)
        assert bursts.fill_missing_bursts(raw, []) is None
        assert not (tmp_path / "dev" / "info_devices.yaml").exists()

    def test_no_io_module_skips(self, tmp_path, monkeypatch):
        raw, f = _raw_csv(tmp_path)
        _hide_submodule(monkeypatch, "io_info_files")
        bursts.fill_missing_bursts(raw, _collected(f))
        assert not (tmp_path / "dev" / "info_devices.yaml").exists()

    def test_fallback_anchor_writes_sibling(self, tmp_path, monkeypatch):
        """Non-``_raw`` anchor dir → info_devices.yaml in anchor.parent (sibling).

        Regression: ``device_dir`` used to be the anchor itself when no ``_raw``
        subdir existed — duplicating ``info_devices.yaml`` inside the data dir
        while the GUI metadata write targeted ``anchor.parent``.
        """
        raw = tmp_path / "data"
        raw.mkdir()
        f = raw / "i_p05-маг.TXT"
        f.write_text(_CSV, encoding="utf-8")
        collected = [(_STEM, "", {"input": {"path": str(f), "time_ranges": [_T0, _T1]}})]
        monkeypatch.setattr(bursts, "_extract_burst", lambda *a: ("2024-06-13T12:00:00", "burst-x"))
        bursts.fill_missing_bursts(raw, collected)
        from meta_finder import io_info_files as _io

        assert not (raw / "info_devices.yaml").exists()
        info = _io.read_metadata_file(tmp_path / "info_devices.yaml")
        assert (info["i_p05"]["0"][8], info["i_p05"]["0"][9]) == ("2024-06-13T12:00:00", "burst-x")

    def test_write_new_entry(self, tmp_path, monkeypatch):
        """Absent info file → 11-array created: bursts at [8,9], time_ranges at [6,7]."""
        raw, f = _raw_csv(tmp_path)
        monkeypatch.setattr(bursts, "_extract_burst", lambda *a: ("2024-06-13T12:00:00", "burst-x"))
        bursts.fill_missing_bursts(raw, _collected(f))
        from meta_finder import io_info_files as _io

        info = _io.read_metadata_file(tmp_path / "dev" / "info_devices.yaml")
        arr = info["i_p05"]["0"]
        assert (arr[8], arr[9]) == ("2024-06-13T12:00:00", "burst-x")
        assert (arr[6], arr[7]) == (_T0, _T1)

    def test_keeps_existing_bursts(self, tmp_path, monkeypatch):
        """Fully-set [8,9] → byte-identical file (no-op, no rewrite)."""
        raw, f = _raw_csv(tmp_path)
        from meta_finder import io_info_files as _io

        arr = [None] * 11
        arr[6], arr[7], arr[8], arr[9] = _T0, _T1, "2024-06-13T12:00:00", "burst-x"
        target = tmp_path / "dev" / "info_devices.yaml"
        _io.write_metadata_file(tmp_path / "dev", target, {"i_p05": {"0": arr}})
        before = target.read_bytes()
        monkeypatch.setattr(bursts, "_extract_burst", lambda *a: ("SHOULD-NOT-APPEAR", "x"))
        bursts.fill_missing_bursts(raw, _collected(f))
        assert target.read_bytes() == before

    def test_fills_only_missing_end(self, tmp_path, monkeypatch):
        """[8] set + [9] placeholder → [9] updated, [8] preserved."""
        raw, f = _raw_csv(tmp_path)
        from meta_finder import io_info_files as _io

        arr = [None] * 11
        arr[6], arr[7], arr[8], arr[9] = _T0, _T1, "2024-06-13T12:00:00", "-"
        target = tmp_path / "dev" / "info_devices.yaml"
        _io.write_metadata_file(tmp_path / "dev", target, {"i_p05": {"0": arr}})
        monkeypatch.setattr(bursts, "_extract_burst", lambda *a: ("2024-06-13T12:00:00", "burst-x"))
        bursts.fill_missing_bursts(raw, _collected(f))
        out = _io.read_metadata_file(target)["i_p05"]["0"]
        assert (out[8], out[9]) == ("2024-06-13T12:00:00", "burst-x")
