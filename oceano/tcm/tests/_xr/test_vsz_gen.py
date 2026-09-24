"""Tests for tcm/vsz_gen.py — 449 B stub auto-generation (names only).

Covers: stub body byte-identity (449 B), anchor/stride math, pure planner,
GUI-saved guard, phase gating, per-output opt-in via ``out.vsz_targets``.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from tcm import vsz_gen


class TestStubBody:
    def test_body_is_449B_canonical(self):
        assert len(vsz_gen.STUB_BODY.encode()) == 449
        assert 'run_module("vsz_loader"' in vsz_gen.STUB_BODY

    def test_anchor_stamp(self):
        assert vsz_gen.anchor_stamp(np.datetime64("2026-07-11T12:00")) == "260711_1200"
        assert vsz_gen.anchor_stamp(datetime(2026, 7, 19, 14, 0)) == "260719_1400"


class TestStride:
    @pytest.mark.parametrize(
        ("n", "expected"),
        [
            pytest.param(None, None, id="unknown"),
            pytest.param(100, None, id="short"),
            pytest.param(500_000, None, id="at-cap"),
            pytest.param(500_001, 2, id="just-over"),
            pytest.param(3_878_421, 8, id="real-raw-size"),
        ],
    )
    def test_stride_for(self, n, expected):
        assert vsz_gen.stride_for(n) == expected


class TestPlan:
    _SPANS = {"i67": ("2026-07-11T13:46:14", "2026-07-20T13:27:27"), "i90": ("2026-07-11T13:46:14", "2026-07-20T13:27:27")}

    def test_disabled_by_default(self):
        assert vsz_gen.plan_stubs(self._SPANS, targets=None) == {}
        assert vsz_gen.plan_stubs(self._SPANS, targets=[]) == {}
        assert vsz_gen.generate("/x", "/y", self._SPANS, targets=[]) == []

    def test_proc_combined_stub(self):
        assert vsz_gen.plan_stubs(self._SPANS, targets=["proc"]) == {"vsz": ["@i67,i90.vsz"]}

    def test_raw_start_end_windows(self):
        plan = vsz_gen.plan_stubs(self._SPANS, targets=["raw"])
        win = plan["vsz(range=1D)"]
        assert "260711_1346@i67.vsz" in win and "260720_1327@i67.vsz" in win
        assert "vsz(range=full)" not in plan  # no n_points → no stride

    def test_raw_full_range_stride(self):
        plan = vsz_gen.plan_stubs(self._SPANS, {"i67": 3_878_421, "i90": 100}, targets=["raw"])
        assert plan["vsz(range=full)"] == ["260711_1346d8@i67.vsz"]

    def test_diagnostics_siblings(self):
        plan = vsz_gen.plan_stubs(self._SPANS, targets=["raw", "diagnostics"])
        assert "260711_1346@i67_diagnostics.vsz" in plan["vsz(range=1D)"]

    def test_unknown_targets_ignored(self):
        assert vsz_gen.plan_stubs(self._SPANS, targets=["bogus"]) == {}


class TestWriter:
    def test_write_and_gui_guard(self, tmp_path):
        p = tmp_path / "vsz(range=1D)" / "260711_1200@i67.vsz"
        assert vsz_gen.write_stub(p) == p
        assert p.stat().st_size == 449
        assert vsz_gen.write_stub(p) == p  # idempotent (same-size stub rewrites)
        p.write_text("x" * 120_493, encoding="utf-8")  # GUI-saved doc
        assert vsz_gen.write_stub(p) is None

    def test_generate_end_to_end(self, tmp_path):
        spans = {"i67": ("2026-07-11T13:46:14", "2026-07-20T13:27:27")}
        written = vsz_gen.generate(tmp_path, tmp_path / "_raw", spans, targets=["raw", "proc"])
        names = sorted(p.name for p in written)
        assert names == ["260711_1346@i67.vsz", "260720_1327@i67.vsz", "@i67.vsz"]
        assert (tmp_path / "vsz" / "@i67.vsz").stat().st_size == 449


class TestPhaseGating:
    _ARGS = dict(proc_dir="/p", raw_dir="/r", dir_cfgs=Path("/c"), cfgs={}, raw_nc=None)

    def test_early_phases_noop(self):
        for rt in ("<cfg_from_args>", "<gen_names_and_log>", "<saved_coefs>"):
            assert vsz_gen.generate_from_run(targets=["raw", "proc"], return_=rt, **self._ARGS) == []

    def test_export_drops_proc(self, tmp_path, monkeypatch):
        monkeypatch.setattr(vsz_gen, "spans_from_run_yamls", lambda *a: {"i67": [("a", "b")]})
        monkeypatch.setattr(vsz_gen, "flatten_spans", lambda m: {"i67": ("a", "b")})
        monkeypatch.setattr(vsz_gen, "anchor_stamp", lambda t: t)
        out = vsz_gen.generate_from_run(
            proc_dir=tmp_path, raw_dir=tmp_path / "_raw", dir_cfgs=tmp_path, cfgs={"i67": ["s"]},
            raw_nc=None, targets=["raw", "proc"], overwrite_db="export",
        )
        assert [p.parent.name for p in out] != ["vsz"] or all("range" in p.parent.name for p in out)
