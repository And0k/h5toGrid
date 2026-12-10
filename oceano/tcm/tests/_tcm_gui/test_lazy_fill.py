"""Lazy per-row fill — guards, edge/burst reader, idempotent apply (tcm_gui/app/pages.py).

The deferred chain (thread → root.after → patch) runs headless via a
synchronous Thread fake; no Tk interpreter needed.
"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from meta_finder.probe import ProbeSnapshot, ProbeStage, StageOutcome

from tcm_gui.app.pages import AppPagesMixin

_HEADER = [
    "Y,M,D,H,M,S,Ax,Ay,Az,Mx,My,Mz,ADC,T,Bat",
    "Inkl P01 Firmware 2560_V1.0b",
    "Y,M,D,H,M,S,Ax,Ay,Az,Mx,My,Mz,ADC,Tempr,TemprPress,Bat",
]


def _csv(path: Path, start_s: int, n: int = 100):
    lines = list(_HEADER)
    for i in range(n):
        s = start_s + i
        lines.append(f"2000,1,1,0,{s // 60},{s % 60},-15728,-480,-1136,455,152,-231,0,20.12,25.00,9.42")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _app(pages=None, yaml_paths=None):
    ns = SimpleNamespace(
        _pages=pages or {},
        _yaml_paths=yaml_paths or {},
        _full_mode=False,
        _rail=SimpleNamespace(set_dirty=MagicMock()),
        root=SimpleNamespace(after=lambda ms, fn, *a: fn()),
    )
    # Mixin methods under test resolve via self — bind them onto the namespace.
    ns._apply_lazy_fill = AppPagesMixin._apply_lazy_fill.__get__(ns)
    return ns


def _sync_thread(monkeypatch):
    """threading.Thread fake that runs target synchronously on start()."""

    class _T:
        def __init__(self, target, daemon=None):
            self._target = target

        def start(self):
            self._target()

    monkeypatch.setattr(threading, "Thread", _T)


def _cs(cfg):
    return SimpleNamespace(
        _cfg=cfg,
        _lazy_pending=False,
        load=MagicMock(),
        sh=SimpleNamespace(redraw=MagicMock()),
    )


class TestFmtMulti:
    def test_single_passthrough(self):
        assert AppPagesMixin._fmt_multi(("d/f.txt",)) == "d/f.txt"

    def test_multi_condensed(self):
        assert AppPagesMixin._fmt_multi(("d/a.txt", "d/b.txt")) == "d/(a\\.txt|b\\.txt)"

    def test_multi_keeps_literal_specials(self):
        """Each selected relative path is re.escape'd independently."""
        assert (
            AppPagesMixin._fmt_multi(("d/a(tube).txt", "d/sub/b[T].txt"))
            == "d/(a\\(tube\\)\\.txt|sub/b\\[T\\]\\.txt)"
        )

    def test_multi_yaml_canonical(self):
        """YAML suffix outside the alternation so processing.run sees the filter."""
        assert AppPagesMixin._fmt_multi(("d/a.yaml", "d/b.yaml")) == "d/(a|b).yaml"


class TestLazyFillGuards:
    def test_unknown_stem_noop(self, monkeypatch):
        """No page → return, no thread spawned."""
        _sync_thread(monkeypatch)
        app = _app()
        AppPagesMixin._lazy_fill_for_stem(app, "ghost")
        assert app._pages == {}

    def test_has_time_ranges_noop(self, monkeypatch):
        """Complete time_ranges → return, pending never set."""
        _sync_thread(monkeypatch)
        cs = _cs({"input": {"time_ranges": ["2024-01-01T00:00:00", "2024-01-01T01:00:00"]}})
        app = _app(pages={"s": cs})
        AppPagesMixin._lazy_fill_for_stem(app, "s")
        assert cs._lazy_pending is False
        cs.load.assert_not_called()

    def test_pending_noop(self, monkeypatch):
        """Already scheduled → second trigger returns."""
        _sync_thread(monkeypatch)
        cs = _cs({"input": {}})
        cs._lazy_pending = True
        app = _app(pages={"s": cs})
        AppPagesMixin._lazy_fill_for_stem(app, "s")
        cs.load.assert_not_called()

    def test_known_edges_and_burst_noop(self, monkeypatch):
        """Held data edges + known burst → no thread, no reload."""
        _sync_thread(monkeypatch)
        cs = _cs({"input": {}})
        cs._data_time_ranges = ["2000-01-01T00:14:00", "2000-01-01T00:15:39"]
        md = [None] * 11
        md[8], md[9] = 60, 600
        cs._metadata = md
        app = _app(pages={"s": cs})
        AppPagesMixin._lazy_fill_for_stem(app, "s")
        assert cs._lazy_pending is False
        cs.load.assert_not_called()

    def test_data_known_but_burst_missing_still_reads(self, tmp_path, monkeypatch):
        """A scan-generated config holds data edges but still needs the burst GET."""
        _sync_thread(monkeypatch)
        f = tmp_path / "i_p1a.TXT"
        _csv(f, 840)
        cs = _cs({"input": {"path": str(f)}})
        cs._data_time_ranges = ["2000-01-01T00:14:00", "2000-01-01T00:15:39"]
        app = _app(pages={"s": cs})
        AppPagesMixin._lazy_fill_for_stem(app, "s")
        cs.load.assert_called_once()
        assert cs._lazy_burst_checked is True

    def test_reads_edges_when_config_has_time_ranges(self, tmp_path, monkeypatch):
        """Config metadata does not suppress the file-edge default read."""
        _sync_thread(monkeypatch)
        f = tmp_path / "i_p1a.TXT"
        _csv(f, 840)
        cfg_tr = ["2000-01-01T00:00:00", "2000-01-01T01:00:00"]
        cs = _cs({"input": {"path": str(f), "time_ranges": list(cfg_tr)}})
        app = _app(pages={"s": cs})
        AppPagesMixin._lazy_fill_for_stem(app, "s")
        assert cs._cfg["input"]["time_ranges"] == cfg_tr, "existing config time_ranges must stay untouched"
        assert cs._data_time_ranges == ["2000-01-01T00:14:00", "2000-01-01T00:15:39"], (
            "file edges must become the held GUI default"
        )
        cs.load.assert_called_once()


class TestApplyLazyFill:
    def _page(self, tmp_path, tr_in=None):
        yp = tmp_path / "s.yaml"
        yp.write_text("# @package _global_\ninput: {}\n", encoding="utf-8")
        from tcm.config_yaml import _ry

        if tr_in is not None:
            cur = _ry().load(yp) or {}
            cur.setdefault("input", {})["time_ranges"] = tr_in
            _ry().dump(cur, stream=yp.open(encoding="utf-8", mode="w"))
        cs = _cs({"input": ({} if tr_in is None else {"time_ranges": list(tr_in)})})
        return _app(pages={"s": cs}, yaml_paths={"s": yp}), cs, yp

    def test_fills_cfg_and_yaml(self, tmp_path):
        """Empty cfg + YAML → both patched; pending cleared; sheet reloaded."""
        app, cs, yp = self._page(tmp_path)
        AppPagesMixin._apply_lazy_fill(app, "s", ["2000-01-01T00:14:00", "2000-01-01T00:15:39"], None, None)
        assert cs._cfg["input"]["time_ranges"] == ["2000-01-01T00:14:00", "2000-01-01T00:15:39"]
        from tcm.config_yaml import _ry

        assert (_ry().load(yp) or {})["input"]["time_ranges"] == [
            "2000-01-01T00:14:00",
            "2000-01-01T00:15:39",
        ]
        cs.load.assert_called_once()
        assert cs._lazy_pending is False

    def test_idempotent_second_apply(self, tmp_path):
        """Filled state → YAML bytes and cfg stable (reload itself is unconditional)."""
        tr = ["2000-01-01T00:14:00", "2000-01-01T00:15:39"]
        app, cs, yp = self._page(tmp_path, tr_in=tr)
        before = yp.read_bytes()
        AppPagesMixin._apply_lazy_fill(app, "s", tr, None, None)
        assert yp.read_bytes() == before
        assert cs._cfg["input"]["time_ranges"] == tr

    def test_dirty_config_keeps_unsaved_cells(self, tmp_path):
        """A late lazy fill must not patch/reload over an edited tab."""
        app, cs, yp = self._page(tmp_path)
        cs.is_dirty = True
        before = yp.read_bytes()
        tr = ["2000-01-01T00:14:00", "2000-01-01T00:15:39"]
        AppPagesMixin._apply_lazy_fill(app, "s", tr, None, None)
        test_description = "Dirty config tab must keep its unsaved cells"
        assert cs._cfg == {"input": {}}, f"{test_description}: cfg was patched - {cs._cfg!r}"
        assert yp.read_bytes() == before, f"{test_description}: YAML was rewritten"
        cs.load.assert_not_called()
        assert cs._data_time_ranges == tr, (
            f"{test_description}: held default missing - {cs._data_time_ranges!r}"
        )
        assert cs._lazy_pending is False, f"{test_description}: pending flag not cleared"

    def test_dirty_metadata_skips_burst_rebuild(self, tmp_path):
        """Burst autofill rebuilds metadata rows — never over uncommitted cell edits."""
        app, cs, _yp = self._page(tmp_path)
        cs.is_dirty = False
        cs.is_metadata_dirty = lambda: True
        cs.autofill_burst = MagicMock()
        AppPagesMixin._apply_lazy_fill(app, "s", None, 60, 600)
        test_description = "Dirty metadata tab must not be rebuilt by burst autofill"
        cs.autofill_burst.assert_not_called()
        assert cs._lazy_burst_checked is True, f"{test_description}: read not marked done"

    def test_unknown_stem_noop(self, tmp_path):
        AppPagesMixin._apply_lazy_fill(_app(), "ghost", ["a", "b"], None, None)

    def test_full_chain_headless(self, tmp_path, monkeypatch):
        """Guards → sync thread → root.after → apply: end-to-end without Tk."""
        _sync_thread(monkeypatch)
        f = tmp_path / "i_p1a.TXT"
        _csv(f, 840)
        cs = _cs({"input": {"path": str(f)}})
        app = _app(pages={"s": cs})
        AppPagesMixin._lazy_fill_for_stem(app, "s")
        assert cs._cfg["input"]["time_ranges"] == ["2000-01-01T00:14:00", "2000-01-01T00:15:39"]
        assert cs._lazy_pending is False

    def test_scan_metadata_hit_skips_probe(self, tmp_path, monkeypatch):
        """A cached per-scan snapshot supplies edges/columns without a file read."""
        _sync_thread(monkeypatch)
        f = tmp_path / "i_p1a.TXT"
        _csv(f, 840)
        cs = _cs({"input": {"path": str(f)}})
        app = _app(pages={"s": cs})
        stages = {
            stage: StageOutcome(status="ok")
            for stage in (ProbeStage.LAYOUT, ProbeStage.COLUMNS, ProbeStage.EDGES, ProbeStage.BURST)
        }
        app.rt = SimpleNamespace(
            scan_metadata={
                f.as_posix(): ProbeSnapshot(
                    path=f,
                    columns=("Ax",),
                    time_info=("2000-01-01 00:14:00", "2000-01-01 00:15:39", 60, 600),
                    stages=stages,
                )
            }
        )
        monkeypatch.setattr(
            "meta_finder.probe.probe_path",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("cached probe must not reread")),
        )
        AppPagesMixin._lazy_fill_for_stem(app, "s")
        assert cs._data_time_ranges == ["2000-01-01T00:14:00", "2000-01-01T00:15:39"], (
            "cached snapshot must fill the held data window"
        )

    def test_partial_snapshot_applies_columns_without_edges(self, tmp_path):
        app, cs, _yp = self._page(tmp_path)
        app._apply_probe_snapshot = AppPagesMixin._apply_probe_snapshot.__get__(app)
        snapshot = ProbeSnapshot(
            path=tmp_path / "x.TXT",
            columns=("Ax", "Ay"),
            stages={
                ProbeStage.LAYOUT: StageOutcome(status="ok"),
                ProbeStage.COLUMNS: StageOutcome(status="ok"),
                ProbeStage.EDGES: StageOutcome(status="failed"),
                ProbeStage.BURST: StageOutcome(status="skipped"),
            },
        )
        app._apply_probe_snapshot("s", snapshot)

        assert cs._lazy_columns == ("Ax", "Ay"), "partial columns must reach the sheet"
        assert cs._data_time_ranges == [], "a terminal partial read must not stay pending"
        assert cs._lazy_pending is False, "terminal stages must clear the pending guard"

    def test_simplified_mode_hides_lazy_min_max_rows(self, tmp_path):
        """Simplified mode must not reveal input.min/input.max via lazy fill."""
        app, cs, _yp = self._page(tmp_path)
        app._full_mode = False
        cs._lazy_columns = ("Ax", "Ay")
        cs.ensure_columns_for = MagicMock(return_value=True)

        AppPagesMixin._apply_lazy_fill(app, "s", None, None, None)

        cs.ensure_columns_for.assert_not_called()

    def test_full_mode_new_columns_inherit_styles(self, tmp_path):
        """Inserted rows must repaint with the same default/node/validation styling."""
        app, cs, _yp = self._page(tmp_path)
        app._full_mode = True
        cs._lazy_columns = ("Ax",)
        cs.ensure_columns_for = MagicMock(return_value=True)
        for name in ("_apply_styles", "_apply_default_fg", "_apply_node_label_colors", "_apply_validations"):
            setattr(cs, name, MagicMock())

        AppPagesMixin._apply_lazy_fill(app, "s", None, None, None)

        cs.ensure_columns_for.assert_called_once_with(("Ax",))
        for name in ("_apply_styles", "_apply_default_fg", "_apply_node_label_colors", "_apply_validations"):
            getattr(cs, name).assert_called_once()
