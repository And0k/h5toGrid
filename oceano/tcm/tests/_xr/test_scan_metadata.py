"""Scan probe consumption: canonical columns and cheap pre-Run chunk plans."""

from __future__ import annotations

from pathlib import Path

import pytest
from csv_io.read import CsvScanStats, read_csv_io
from meta_finder.data_proc_funcs import TextFileProbe, probe_text_file
from meta_finder.instruments import tcm as tcm_instrument
from meta_finder.probe import (
    ProbeStage,
    StageStatus,
    probe_path,
    read_probe_sample,
    snapshot_from_text_probe,
)

from tcm import csv_load

_TCM_TEXT = (
    "Inkl P05 firmware\n"
    "Y,M,D,H,M,S,Ax,Ay,Az,Mx,My,Mz,ADC,T,TP,Bat\n"
    "2024,3,15,10,30,0,8000,12000,-6500,-300,-500,35,0,22.5,9.8\n"
    "2024,3,15,10,30,2,8000,12000,-6500,-300,-500,35,0,22.5,9.8\n"
)


@pytest.fixture
def tcm_file(tmp_path: Path) -> Path:
    path = tmp_path / "@i_p5.TXT"
    path.write_text(_TCM_TEXT, encoding="utf-8")
    return path


class TestPlannedChunksFromProbe:
    @pytest.mark.parametrize(
        "file_size,sample_bytes,sample_newlines,skiprows,blocksize,expected",
        [
            pytest.param(1_000_000, 1_000_000, 1_000, 0, 100, 10, id="exact-density"),
            pytest.param(1_000_000, 1_000_000, 1_000, 5, 100, 10, id="skiprows-reduces-data"),
            pytest.param(0, 0, 0, 0, 100, 0, id="empty-file-zero"),
            pytest.param(None, None, None, 0, 100, 0, id="unreadable-zero"),
            pytest.param(1_000_000, 1_000_000, 1_000, 0, 0, 1, id="falsy-blocksize-one"),
        ],
    )
    def test_chunk_math_mirrors_estimate(
        self, file_size, sample_bytes, sample_newlines, skiprows, blocksize, expected
    ):
        probe = TextFileProbe(
            file_size=file_size,
            sample_bytes=sample_bytes,
            sample_newlines=sample_newlines,
            skiprows=skiprows,
        )
        actual = csv_load.planned_chunks_from_probe(probe, blocksize)
        assert actual == expected, (
            f"chunk plan mismatch for {file_size=}/{sample_bytes=}/{sample_newlines=}/"
            f"{skiprows=}/{blocksize=}: {actual!r} != {expected!r}"
        )


class TestScanColumnsForPath:
    def test_tcm_file_yields_canonical_columns(self, tcm_file: Path):
        actual = csv_load.scan_columns_for_path(tcm_file, {}, "p")
        assert actual == ("Ax", "Ay", "Az", "Mx", "My", "Mz", "P_counts", "Temp", "TempP"), (
            f"canonical column order mismatch: {actual!r}"
        )

    @pytest.mark.parametrize("kind", ["missing", "directory", "archive", "binary"])
    def test_unsafe_paths_never_read(self, tmp_path: Path, kind: str, monkeypatch):
        target = {
            "missing": tmp_path / "missing.txt",
            "directory": tmp_path,
            "archive": tmp_path / "data.zip" / "inner.txt",
            "binary": tmp_path / "data.nc",
        }[kind]
        if kind == "binary":
            target.write_text("x", encoding="utf-8")
        called = False

        def _probe(_path):
            nonlocal called
            called = True
            return TextFileProbe(columns=("Ax",))

        monkeypatch.setattr("meta_finder.data_proc_funcs.probe_text_file", _probe)
        actual = csv_load.scan_columns_for_path(target, {}, "p")
        assert actual == (), f"{kind} path must not yield columns: {actual!r}"
        assert called is False, f"{kind} path must not be probed"


class TestProbeTextFile:
    def test_shared_reader_returns_scan_stats(self, tcm_file: Path):
        frame, stats = read_csv_io(
            tcm_file,
            cfg_in={"text_type": "p"},
            instrument=tcm_instrument,
            return_scan_stats=True,
        )
        assert frame is not None and not frame.empty, "shared edge reader must parse the TCM file"
        assert isinstance(stats, CsvScanStats), f"expected CsvScanStats, got {type(stats)!r}"
        assert stats.columns and "Ax" in stats.columns and "Time" not in stats.columns, (
            f"stats columns mismatch: {stats.columns!r}"
        )
        assert stats.file_size == tcm_file.stat().st_size, "stats must carry the probed file size"

    def test_probe_carries_columns_and_density(self, tcm_file: Path):
        probe = probe_text_file(tcm_file, averaging_interval=2)
        assert probe is not None, "TCM probe must succeed"
        assert probe.time_info is not None and probe.time_info[:2] == (
            "2024-03-15 10:30:00",
            "2024-03-15 10:30:02",
        ), f"edge mismatch: {probe.time_info!r}"
        assert probe.columns and "Ax" in probe.columns and "Time" not in probe.columns, (
            f"canonical columns mismatch: {probe.columns!r}"
        )
        assert probe.file_size == tcm_file.stat().st_size, "file size must describe the probed file"
        assert probe.sample_bytes and probe.sample_newlines, "density sample must be populated"


class TestProbeSnapshot:
    def test_columns_survive_missing_edges(self):
        """A failed edge stage must not hide discovered columns."""
        snapshot = snapshot_from_text_probe("sample.txt", TextFileProbe(columns=("Ax", "Ay")))
        assert snapshot.columns == ("Ax", "Ay"), "columns must be retained in the partial snapshot"
        assert snapshot.stage(ProbeStage.COLUMNS).status == StageStatus.OK, "columns stage must be ok"
        assert snapshot.stage(ProbeStage.EDGES).status == StageStatus.FAILED, "missing edges must be failed"

    def test_probe_path_reports_burst_stage(self, tcm_file: Path):
        snapshot = probe_path(tcm_file, averaging_interval=2)
        assert snapshot.stage(ProbeStage.LAYOUT).status == StageStatus.OK, "layout must be available"
        assert snapshot.columns and "Ax" in snapshot.columns, "snapshot must carry canonical columns"
        assert snapshot.time_info is not None, "snapshot must carry extracted edges"

    def test_read_probe_sample_keeps_head_tail_and_density(self, tcm_file: Path):
        sample = read_probe_sample(tcm_file, max_lines=10)

        assert sample is not None, "a readable text file must produce a sample"
        assert sample.head_lines and sample.head_lines[0].startswith("Inkl"), "head window must be captured"
        assert sample.tail_line is not None, "tail line must be captured"
        assert sample.file_size == tcm_file.stat().st_size, "sample must carry the file size"
        assert sample.sample_newlines == _TCM_TEXT.count("\n"), "density sample must count newlines"
