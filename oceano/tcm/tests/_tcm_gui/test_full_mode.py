"""Full (non-simplified) GUI mode — all Config sections visible, editable, persisted.

Regression: a Shift-started GUI showed only ``input`` — the placeholder page used
``default_cfg()`` (input-only) and ``_build_full`` rendered whatever keys the
dict carried, leaking internal keys (``_page_stem``) as rows. Edits to
``out``/``filter``/``program`` additionally never reached the run YAML.
"""

from __future__ import annotations

import copy
import sys
from contextlib import suppress
from pathlib import Path

import pytest

from tcm import _constants, config_yaml, schema
from tcm_gui.cli_cfg import SIMPLE_OUT_DEFAULTS, default_cfg, ensure_full_cfg, full_default_cfg
from tcm_gui.runtime import Runtime
from tcm_gui.worker import Worker

_ALL_SECTIONS = ("input", "out", "filter", "program")


class TestFullDefaults:
    @pytest.mark.parametrize(
        ("factory", "expected", "test_description"),
        [
            pytest.param(
                default_cfg,
                ["input"],
                "simple-mode placeholder stays input-only",
                id="simple-stays-input-only",
            ),
            pytest.param(
                full_default_cfg,
                list(_ALL_SECTIONS),
                "full-mode placeholder carries every Config section",
                id="full-has-all-sections",
            ),
        ],
    )
    def test_section_keys(self, factory, expected, test_description):
        """Section keys of default cfgs — {test_description}."""
        assert sorted(factory()) == sorted(expected), (
            f"{test_description}: keys={sorted(factory())} != {sorted(expected)}"
        )

    def test_ensure_full_cfg_backfills_thin_dict(self):
        """Input-only dict gains all sections; existing values are preserved."""
        cfg = {"input": {"path": "D:/data/_raw/i_01.txt"}}
        out = ensure_full_cfg(cfg)
        assert sorted(out) == sorted(_ALL_SECTIONS), f"sections={sorted(out)}"
        assert out["input"]["path"] == "D:/data/_raw/i_01.txt", "input.path must survive backfill"
        assert out["out"].get("text_path") is not None, "out leaves must be filled with defaults"

    def test_ensure_full_cfg_keeps_overrides(self):
        """Pre-set values win over structured defaults."""
        cfg = {"input": {"path": "p"}, "out": {"text_path": "custom"}}
        out = ensure_full_cfg(cfg)
        assert out["out"]["text_path"] == "custom", f"text_path={out['out']['text_path']!r} overwritten"


class TestSimplifiedOutDefaults:
    """Simplified (Shift-less) mode writes ``out`` binning overrides at Scan.

    `Worker._out_overrides` feeds `SIMPLE_OUT_DEFAULTS` into Scan's generated
    run YAMLs — full resolution only — unless the launch CLI already overrides
    a `dt_bins` key or the GUI started in full mode.  Run never applies them:
    averaging parameters come from the YAML or the full-mode schema defaults.
    """

    @staticmethod
    def _overrides(full_mode: bool) -> dict:
        rt = Runtime()
        rt.full_mode = full_mode
        return Worker(rt)._out_overrides()

    def test_defaults_pinned(self):
        assert SIMPLE_OUT_DEFAULTS == {"dt_bins": [0], "dt_bins_min_save_text": 0}

    def test_injected_when_simplified(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["tcm_gui"])
        assert self._overrides(False) == {"out": SIMPLE_OUT_DEFAULTS}

    def test_skipped_when_full_mode(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["tcm_gui"])
        assert self._overrides(True) == {}, "full mode must keep schema defaults"

    @pytest.mark.parametrize("argv", [["out.dt_bins=[0,2,600]"], ["+out.dt_bins_min_save_text=2"]])
    def test_skipped_when_cli_overrides(self, monkeypatch, argv):
        monkeypatch.setattr(sys, "argv", ["tcm_gui", *argv])
        assert self._overrides(False) == {}, f"CLI override must win: {argv}"

    def test_run_never_injects_out_overrides(self, monkeypatch, tmp_path):
        """Run leaves averaging parameters to the YAML or full-mode defaults."""
        from tcm import cli as tcm_cli
        from tcm import paths as tcm_paths

        rt = Runtime()
        rt.full_mode = False
        worker = Worker(rt)
        captured: dict = {}

        def fake_call(fun, **kwargs):
            captured.update(kwargs)
            return [], [], None, []

        monkeypatch.setattr(worker, "_setup", lambda *_a, **_k: None)
        monkeypatch.setattr(worker, "_wrap", lambda fun: fun)
        monkeypatch.setattr(tcm_cli, "call_in_raw_dir", fake_call)
        monkeypatch.setattr(tcm_paths, "find_dir_raw_absolute", lambda _p: tmp_path)
        worker._run("D:/data/_raw", ["i_01"])
        assert "out" not in captured, f"Run must not inject out overrides: {captured}"
        assert not rt.config_gen_out, "Run must leave no generation overrides behind"

    def test_scan_keeps_base_defaults_and_sets_generation_overrides(self, monkeypatch, tmp_path):
        """Scan stores overrides for written YAMLs, never in the base composition."""
        from tcm import cli as tcm_cli
        from tcm import csv_load as tcm_csv_load

        rt = Runtime()
        rt.full_mode = False
        worker = Worker(rt)
        captured: dict = {}

        def fake_call(fun, **kwargs):
            captured.update(kwargs)
            return [], [], None, []

        monkeypatch.setattr(worker, "_setup", lambda *_a, **_k: None)
        monkeypatch.setattr(worker, "_wrap", lambda fun: fun)
        monkeypatch.setattr(tcm_cli, "call_in_raw_dir", fake_call)
        monkeypatch.setattr(tcm_csv_load, "search_csv_files", lambda *_a, **_k: {})
        worker._scan(["tcm_gui"], str(tmp_path))
        assert "out" not in captured, f"Scan base composition must keep full defaults: {captured}"
        assert rt.config_gen_out == SIMPLE_OUT_DEFAULTS, (
            f"Scan generation overrides lost: {rt.config_gen_out!r}"
        )


def _load_full_sheet(root, cfg):
    """Real ConfigSheet with full-mode tree; caller must destroy ``sheet.sh``."""
    from tcm_gui.sheet import ConfigSheet

    sheet = ConfigSheet(root)
    sheet.sh.pack(fill="both", expand=True)
    sheet.load(cfg, full=True, config_root=schema.Config)
    root.update_idletasks()
    return sheet


class TestFullTree:
    def test_all_sections_rendered(self, _session_tk_root):
        """Full tree contains input/out/filter/program rows — {stem} placeholder."""
        import tkinter as tk

        if _session_tk_root is None:
            pytest.skip("Tk not available")
        root = _session_tk_root
        try:
            root.deiconify()
        except tk.TclError:
            pytest.skip("Tk not available")
        sheet = _load_full_sheet(root, full_default_cfg())
        try:
            tops = {m.get("path", "").split(".", 1)[0] for m in sheet._meta.values() if m.get("path")}
            missing = [s for s in _ALL_SECTIONS if s not in tops]
            assert not missing, f"full tree missing sections: {missing}"
        finally:
            sheet.sh.destroy()

    def test_thin_cfg_renders_all_sections(self, _session_tk_root):
        """Backfilled input-only cfg still renders every section (scan-thin-YAML path)."""
        import tkinter as tk

        if _session_tk_root is None:
            pytest.skip("Tk not available")
        root = _session_tk_root
        try:
            root.deiconify()
        except tk.TclError:
            pytest.skip("Tk not available")
        sheet = _load_full_sheet(root, ensure_full_cfg(default_cfg()))
        try:
            tops = {m.get("path", "").split(".", 1)[0] for m in sheet._meta.values() if m.get("path")}
            missing = [s for s in _ALL_SECTIONS if s not in tops]
            assert not missing, f"backfilled tree missing sections: {missing}"
        finally:
            sheet.sh.destroy()

    def test_internal_keys_not_rendered(self, _session_tk_root):
        """``_page_stem``/``hydra``-style keys never become tree rows."""
        import tkinter as tk

        if _session_tk_root is None:
            pytest.skip("Tk not available")
        root = _session_tk_root
        try:
            root.deiconify()
        except tk.TclError:
            pytest.skip("Tk not available")
        cfg = full_default_cfg()
        cfg["_page_stem"] = "i_01"
        cfg["hydra"] = {"run": {"dir": "x"}}
        sheet = _load_full_sheet(root, cfg)
        try:
            bad = [
                m.get("path")
                for m in sheet._meta.values()
                if (m.get("path") or "").split(".", 1)[0] in ("_page_stem", "hydra", "defaults")
            ]
            assert not bad, f"internal keys rendered as rows: {bad}"
        finally:
            sheet.sh.destroy()

    def test_clean_load_has_empty_patch(self, _session_tk_root):
        """Defaults-only load → ``get_edited_full()`` is empty (at-default omitted)."""
        import tkinter as tk

        if _session_tk_root is None:
            pytest.skip("Tk not available")
        root = _session_tk_root
        try:
            root.deiconify()
        except tk.TclError:
            pytest.skip("Tk not available")
        sheet = _load_full_sheet(root, full_default_cfg())
        try:
            assert sheet.get_edited_full() == {}, (
                f"clean load must give empty patch, got {sheet.get_edited_full()}"
            )
        finally:
            sheet.sh.destroy()

    def test_edited_out_cell_in_patch(self, _session_tk_root):
        """Edited ``out.text_path`` cell lands in the patch; untouched sections stay out."""
        import tkinter as tk

        if _session_tk_root is None:
            pytest.skip("Tk not available")
        root = _session_tk_root
        try:
            root.deiconify()
        except tk.TclError:
            pytest.skip("Tk not available")
        sheet = _load_full_sheet(root, full_default_cfg())
        try:
            iid = next(i for i, m in sheet._meta.items() if m.get("path") == "out.text_path")
            sheet.sh.set_cell_data(sheet._internal_row(iid), 0, "custom_out", redraw=False)
            patch = sheet.get_edited_full()
            assert patch == {"out": {"text_path": "custom_out"}}, f"unexpected patch: {patch}"
        finally:
            sheet.sh.destroy()


class TestDefaultOnlyOpenState:
    """All-default containers contract; overrides expand except at level two."""

    @staticmethod
    def _iid(sheet, path: str):
        return next(i for i, m in sheet._meta.items() if m.get("path") == path)

    @pytest.mark.parametrize(
        ("section", "test_description"),
        [
            pytest.param("input", "all-default input root", id="input-default-only"),
            pytest.param("metadata", "all-default metadata root", id="metadata-default-only"),
            pytest.param("out", "all-default out section", id="out-default-only"),
            pytest.param("filter", "all-default filter section", id="filter-default-only"),
            pytest.param("program", "all-default program section", id="program-default-only"),
        ],
    )
    def test_default_only_sections_start_contracted(self, _session_tk_root, section, test_description):
        """Defaults-only section roots start contracted — {test_description}."""
        import tkinter as tk

        if _session_tk_root is None:
            pytest.skip("Tk not available")
        root = _session_tk_root
        try:
            root.deiconify()
        except tk.TclError:
            pytest.skip("Tk not available")
        sheet = _load_full_sheet(root, full_default_cfg())
        try:
            iid = self._iid(sheet, section)
            assert not sheet._is_open(iid), (
                f"{test_description}: section root must start contracted, open={sheet._is_open(iid)!r}"
            )
        finally:
            sheet.sh.destroy()

    def test_non_default_section_starts_expanded(self, _session_tk_root):
        """A section with an override starts expanded on first show."""
        import tkinter as tk

        if _session_tk_root is None:
            pytest.skip("Tk not available")
        root = _session_tk_root
        try:
            root.deiconify()
        except tk.TclError:
            pytest.skip("Tk not available")
        cfg = full_default_cfg()
        cfg["out"]["text_path"] = "custom_out"
        sheet = _load_full_sheet(root, cfg)
        try:
            iid = self._iid(sheet, "out")
            assert sheet._is_open(iid), "out section with a non-default value must start expanded"
        finally:
            sheet.sh.destroy()

    def test_second_level_contracts_while_deeper_override_stays_expanded(self, _session_tk_root):
        """A deep override expands its own container but leaves level two contracted."""
        import tkinter as tk

        if _session_tk_root is None:
            pytest.skip("Tk not available")
        root = _session_tk_root
        try:
            root.deiconify()
        except tk.TclError:
            pytest.skip("Tk not available")
        cfg = full_default_cfg()
        cfg["input"]["coefs"]["kVabs"][0] = 99.0
        sheet = _load_full_sheet(root, cfg)
        try:
            coefs = self._iid(sheet, "input.coefs")
            kvabs = next(
                iid for iid, m in sheet._meta.items() if m.get("type") == "1d" and m.get("key") == "kVabs"
            )
            assert not sheet._is_open(coefs), (
                "second-level coefs must stay contracted even when a deep value is non-default"
            )
            assert sheet._is_open(kvabs), (
                "third-level kVabs must stay expanded so expanding coefs reveals the override"
            )
            assert kvabs not in sheet._vis, "contracted coefs must hide its subtree"
            sheet.sh.item(coefs, open_=True, undo=False)
            assert kvabs in sheet._vis, "expanding coefs must reveal the already-expanded override"
        finally:
            sheet.sh.destroy()

    def test_reload_contracts_default_and_expands_non_default(self, _session_tk_root):
        """Reload follows the new subtree state: default contracts, override expands."""
        import tkinter as tk

        if _session_tk_root is None:
            pytest.skip("Tk not available")
        root = _session_tk_root
        try:
            root.deiconify()
        except tk.TclError:
            pytest.skip("Tk not available")
        sheet = _load_full_sheet(root, full_default_cfg())
        try:
            out = self._iid(sheet, "out")
            assert not sheet._is_open(out), "default out section must start contracted"

            cfg = full_default_cfg()
            cfg["out"]["text_path"] = "custom_out"
            sheet.load(cfg, full=True, config_root=schema.Config)
            root.update_idletasks()
            out = self._iid(sheet, "out")
            assert sheet._is_open(out), "out section must expand after a non-default reload"

            sheet.load(full_default_cfg(), full=True, config_root=schema.Config)
            root.update_idletasks()
            out = self._iid(sheet, "out")
            assert not sheet._is_open(out), "out section must contract after returning to defaults"
        finally:
            sheet.sh.destroy()


class TestRebuildRobustness:
    """Mode-switch / metadata rebuild must tolerate stale tksheet row space."""

    def test_mode_switch_reload_tolerates_stale_rows(self, _session_tk_root):
        """A second ``load`` must not crash when the sheet has stale data rows.

        Regression: ``del_rows(range(total_rows()))`` indexed past
        ``len(_row_index)`` and raised ``IndexError`` inside tksheet's
        treeview path during a simplified→full mode switch.
        """
        import tkinter as tk

        from tcm_gui.sheet import ConfigSheet

        if _session_tk_root is None:
            pytest.skip("Tk not available")
        root = _session_tk_root
        try:
            root.deiconify()
        except tk.TclError:
            pytest.skip("Tk not available")
        sheet = ConfigSheet(root)
        sheet.sh.pack(fill="both", expand=True)
        try:
            sheet.load(default_cfg(), full=False, config_root=schema.Config)
            root.update_idletasks()
            # Simulate a stale/phantom data row left by a prior mutation.
            sheet.sh.MT.data.append(["phantom"] + [""] * (sheet._nv - 1))
            cfg = ensure_full_cfg(copy.deepcopy(sheet._cfg))
            sheet.load(cfg, full=True, config_root=schema.Config)
            root.update_idletasks()
            assert sheet.sh.total_rows() > 0
        finally:
            sheet.sh.destroy()

    def test_metadata_rebuild_missing_row_is_noop(self, _session_tk_root):
        """``_rebuild_metadata_rows`` must not delete row ``-1`` when a row is absent."""
        import tkinter as tk

        from tcm_gui.sheet import ConfigSheet

        if _session_tk_root is None:
            pytest.skip("Tk not available")
        root = _session_tk_root
        try:
            root.deiconify()
        except tk.TclError:
            pytest.skip("Tk not available")
        sheet = ConfigSheet(root)
        sheet.sh.pack(fill="both", expand=True)
        try:
            sheet.load(default_cfg(), full=False, config_root=schema.Config)
            root.update_idletasks()
            before = sheet.sh.total_rows()
            # Force a metadata iid that is not present in _row_map.
            sheet._meta["__missing__"] = {"is_metadata": True}
            with suppress(Exception):
                sheet._rebuild_metadata_rows()
            # Rebuild removes/recreates metadata rows; no bogus -1 delete.
            assert sheet.sh.total_rows() == before, (
                f"metadata rebuild changed row count: {before=}, {sheet.sh.total_rows()=}"
            )
        finally:
            sheet.sh.destroy()


class TestFullWriteBack:
    def test_update_run_yaml_merges_sections(self, tmp_path):
        """Generic patch merges; untouched sections and the header survive."""
        yp = tmp_path / "run.yaml"
        yp.write_text(
            "# @package _global_\ninput:\n  path: 'D:/d/_raw/i_01.txt'\nout:\n  text_path: 'text_output'\n",
            encoding="utf-8",
        )
        config_yaml.update_run_yaml(yp, {"filter": {"max": {"g_minus_1": 2}}, "out": {"text_path": "custom"}})
        with yp.open(encoding="utf-8") as f:
            data = config_yaml._ry(write=False).load(f)
        assert data["input"]["path"] == "D:/d/_raw/i_01.txt", "input.path must be preserved"
        assert data["out"]["text_path"] == "custom", f"out not merged: {data['out']}"
        assert data["filter"]["max"]["g_minus_1"] == 2, f"filter not merged: {data.get('filter')}"
        assert yp.read_text(encoding="utf-8").startswith("# @package _global_"), "package header lost"

    def test_update_coefs_keeps_flat_contract(self, tmp_path):
        """Flat coefs mapping still lands under ``input.coefs`` (no ``input`` nesting)."""
        yp = tmp_path / "run.yaml"
        yp.write_text("# @package _global_\ninput:\n  path: 'p'\n", encoding="utf-8")
        config_yaml.update_coefs_in_run_yaml(yp, {"Ag": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]})
        with yp.open(encoding="utf-8") as f:
            data = config_yaml._ry(write=False).load(f)
        assert data["input"]["coefs"]["Ag"][0][0] == 1, f"coefs misplaced: {data['input'].get('coefs')}"
        assert "input" not in (data["input"].get("coefs") or {}), "nested input.input.coefs regression"

    def test_app_write_coefs_persists_full_sections(self, _session_tk_root, tmp_path):
        """``App._write_coefs`` in full mode persists out edits alongside coefs."""
        import tkinter as tk

        if _session_tk_root is None:
            pytest.skip("Tk not available")
        root = _session_tk_root
        try:
            root.deiconify()
        except tk.TclError:
            pytest.skip("Tk not available")
        from tcm_gui.app import App

        yp = tmp_path / "i_01.yaml"
        yp.write_text("# @package _global_\ninput:\n  path: 'D:/d/_raw/i_01.txt'\n", encoding="utf-8")
        sheet = _load_full_sheet(root, full_default_cfg())
        try:
            iid = next(i for i, m in sheet._meta.items() if m.get("path") == "out.text_path")
            sheet.sh.set_cell_data(sheet._internal_row(iid), 0, "custom_out", redraw=False)
            assert sheet.is_dirty, "edited sheet must be dirty"
            app = App.__new__(App)
            app._yaml_paths = {"i_01": yp}
            app._full_mode = True
            app._write_coefs("i_01", sheet)
            with yp.open(encoding="utf-8") as f:
                data = config_yaml._ry(write=False).load(f)
            assert data["out"]["text_path"] == "custom_out", f"out edit lost: {data.get('out')}"
            assert not sheet.is_dirty, "sheet must be clean after write"
        finally:
            sheet.sh.destroy()

    def test_dt_bins_roundtrip_stays_int(self, _session_tk_root):
        """``out.dt_bins: list[int]`` sheet edit lands in the patch as ``int`` (not ``float``)."""
        import tkinter as tk

        if _session_tk_root is None:
            pytest.skip("Tk not available")
        root = _session_tk_root
        try:
            root.deiconify()
        except tk.TclError:
            pytest.skip("Tk not available")
        sheet = _load_full_sheet(root, full_default_cfg())
        try:
            rows = [(i, m) for i, m in sheet._meta.items() if m.get("path") == "out.dt_bins"]
            assert rows, "out.dt_bins row missing from full tree"
            iid, m = rows[0]
            r = sheet._internal_row(iid)
            for j, v in enumerate(["0", "600"]):
                sheet.sh.set_cell_data(r, j, v, redraw=False)
            for j in range(2, int(m.get("max_col") or 6)):
                sheet.sh.set_cell_data(r, j, "", redraw=False)
            patch = sheet.get_edited_full()
            assert patch["out"]["dt_bins"] == [0, 600], f"unexpected patch: {patch}"
            assert all(type(x) is int for x in patch["out"]["dt_bins"]), f"int lost: {patch}"
        finally:
            sheet.sh.destroy()

    def test_calib_roundtrip_via_generic(self, _session_tk_root):
        """``input.calib.*`` rows go through the generic reader with ``sections=None``."""
        import tkinter as tk

        if _session_tk_root is None:
            pytest.skip("Tk not available")
        root = _session_tk_root
        try:
            root.deiconify()
        except tk.TclError:
            pytest.skip("Tk not available")
        cfg = full_default_cfg()
        cfg["input"]["calib"] = {"g0xyz": [1.0, 2.0, 3.0], "azimuth_add": 1.5}
        sheet = _load_full_sheet(root, cfg)
        try:
            by_path = {m.get("path"): i for i, m in sheet._meta.items() if m.get("path")}
            assert "input.calib.g0xyz" in by_path, "calib g0xyz row missing"
            iid = by_path["input.calib.azimuth_add"]
            sheet.sh.set_cell_data(sheet._internal_row(iid), 0, "5", redraw=False)
            patch = sheet.get_edited_full(None)
            assert patch["input"]["calib"]["azimuth_add"] == 5.0, f"unexpected patch: {patch}"
        finally:
            sheet.sh.destroy()


class TestContainerNotEditable:
    """Container rows (section roots, dict parents) reject edits at every gate."""

    _ROOTS = ("out", "filter", "program")

    def test_container_meta_max_col_zero(self, _session_tk_root):
        """Full-mode section roots render as non-editable rows (max_col=0)."""
        import tkinter as tk

        if _session_tk_root is None:
            pytest.skip("Tk not available")
        root = _session_tk_root
        try:
            root.deiconify()
        except tk.TclError:
            pytest.skip("Tk not available")
        sheet = _load_full_sheet(root, full_default_cfg())
        try:
            for sec in self._ROOTS:
                iid = next(i for i, m in sheet._meta.items() if m.get("path") == sec)
                assert sheet._meta[iid]["max_col"] == 0, f"{sec} root must be non-editable"
        finally:
            sheet.sh.destroy()

    def test_on_begin_edit_vetoes_container(self, _session_tk_root):
        """``_on_begin_edit_cell`` refuses to open an editor on a container cell."""
        import tkinter as tk
        from types import SimpleNamespace

        if _session_tk_root is None:
            pytest.skip("Tk not available")
        root = _session_tk_root
        try:
            root.deiconify()
        except tk.TclError:
            pytest.skip("Tk not available")
        sheet = _load_full_sheet(root, full_default_cfg())
        try:
            for sec in self._ROOTS:
                iid = next(i for i, m in sheet._meta.items() if m.get("path") == sec)
                r = sheet._internal_row(iid)
                ev = SimpleNamespace(row=r, column=0)
                assert sheet._on_begin_edit_cell(ev) is None, f"{sec} container editor must not open"
        finally:
            sheet.sh.destroy()

    def test_on_edit_rejects_container_value(self, _session_tk_root):
        """``_on_edit`` rejects a typed value on a container cell (no silent drop)."""
        import tkinter as tk
        from types import SimpleNamespace

        if _session_tk_root is None:
            pytest.skip("Tk not available")
        root = _session_tk_root
        try:
            root.deiconify()
        except tk.TclError:
            pytest.skip("Tk not available")
        sheet = _load_full_sheet(root, full_default_cfg())
        try:
            for sec in self._ROOTS:
                iid = next(i for i, m in sheet._meta.items() if m.get("path") == sec)
                r = sheet._internal_row(iid)
                ev = SimpleNamespace(row=r, column=0, value="x", eventname="cell_edited")
                assert sheet._on_edit(ev) is None, f"{sec} container value must be REJECTED"
        finally:
            sheet.sh.destroy()

    def test_container_predicate(self, _session_tk_root):
        """``_is_container_row`` covers section roots/dict parents, never browse/date rows."""
        import tkinter as tk

        if _session_tk_root is None:
            pytest.skip("Tk not available")
        root = _session_tk_root
        try:
            root.deiconify()
        except tk.TclError:
            pytest.skip("Tk not available")
        sheet = _load_full_sheet(root, full_default_cfg())
        try:
            by_path = {m.get("path"): i for i, m in sheet._meta.items() if m.get("path")}
            assert sheet._is_container_row(sheet._meta[by_path["out"]]), "section root is a container"
            assert sheet._is_container_row(sheet._meta[by_path["filter"]]), "section root is a container"
            browse = next(m for m in sheet._meta.values() if m.get("browse"))
            assert not sheet._is_container_row(browse), "browse row edits"
            ag_parent = next(m for m in sheet._meta.values() if m.get("key") == "Ag")
            assert not sheet._is_container_row(ag_parent), "2d date parent keeps date routing"
        finally:
            sheet.sh.destroy()

    def test_double_click_toggles_container(self, _session_tk_root):
        """Double-click on a disabled row's cells expands/collapses it (editor stays vetoed)."""
        import tkinter as tk
        from types import SimpleNamespace

        if _session_tk_root is None:
            pytest.skip("Tk not available")
        root = _session_tk_root
        try:
            root.deiconify()
        except tk.TclError:
            pytest.skip("Tk not available")
        sheet = _load_full_sheet(root, full_default_cfg())
        try:
            iid = next(i for i, m in sheet._meta.items() if m.get("path") == "out")
            mt = sheet.sh.MT
            r = sheet._vis.index(iid)  # row_positions is DISPLAY-row indexed
            assert not sheet._is_open(iid), "section root starts collapsed"
            ev = SimpleNamespace(
                x=int(mt.col_positions[0]) + 2,
                y=int(mt.row_positions[r]) + 2,
                state=0,
            )
            sheet._redirect_overflow_double(ev)
            assert sheet._is_open(iid), "double-click must EXPAND the container"
            assert not getattr(mt.text_editor, "open", False), "editor must stay vetoed"
            # Top-level row — its own y is stable (children open BELOW it)
            sheet._redirect_overflow_double(ev)
            assert not sheet._is_open(iid), "second double-click must COLLAPSE it back"
        finally:
            sheet.sh.destroy()

    def test_tree_label_click_toggles_parent(self, _session_tk_root):
        """Single click on a parent node's tree label (not the arrow) toggles it."""
        import tkinter as tk
        from types import SimpleNamespace

        if _session_tk_root is None:
            pytest.skip("Tk not available")
        root = _session_tk_root
        try:
            root.deiconify()
        except tk.TclError:
            pytest.skip("Tk not available")
        sheet = _load_full_sheet(root, full_default_cfg())
        try:
            ri = sheet.sh.RI
            iid = next(i for i, m in sheet._meta.items() if m.get("path") == "out")
            assert list(sheet.sh.get_children(iid)), "section root must have children"
            r = sheet._vis.index(iid)
            # Click on the label area (right of the arrow glyph) — same y band.
            ev = SimpleNamespace(
                x=int(ri.current_width) - 4,
                y=int(sheet.sh.MT.row_positions[r]) + 2,
            )
            assert not sheet._is_open(iid), "section root starts collapsed"
            sheet._on_tree_col_click(ev)
            assert sheet._is_open(iid), "tree-label click must EXPAND the parent"
            sheet._on_tree_col_click(ev)
            assert not sheet._is_open(iid), "second click must COLLAPSE it back"
        finally:
            sheet.sh.destroy()

    def test_tree_label_click_leaf_inert(self, _session_tk_root):
        """Clicking a leaf's tree label does not toggle (nothing to expand)."""
        import tkinter as tk
        from types import SimpleNamespace

        if _session_tk_root is None:
            pytest.skip("Tk not available")
        root = _session_tk_root
        try:
            root.deiconify()
        except tk.TclError:
            pytest.skip("Tk not available")
        sheet = _load_full_sheet(root, full_default_cfg())
        try:
            ri = sheet.sh.RI
            # Expand `out` first so its leaf children are reachable & visible.
            parent = next(i for i, m in sheet._meta.items() if m.get("path") == "out")
            sheet.sh.item(parent, open_=True, undo=False)
            sheet._rebuild_row_caches()
            leaf = next(i for i, m in sheet._meta.items() if m.get("path") == "out.text_path")
            assert not list(sheet.sh.get_children(leaf)), "text_path is a leaf"
            r = sheet._vis.index(leaf)
            ev = SimpleNamespace(
                x=int(ri.current_width) - 4,
                y=int(sheet.sh.MT.row_positions[r]) + 2,
            )
            # Leaf has no children → handler must be a no-op (no exception, no toggle).
            sheet._on_tree_col_click(ev)
        finally:
            sheet.sh.destroy()


@pytest.fixture
def instant_sheet(_session_tk_root):
    """Loaded full-mode sheet factory for instant-apply box states."""
    import tkinter as tk

    if _session_tk_root is None:
        pytest.skip("Tk not available")
    try:
        _session_tk_root.deiconify()
    except tk.TclError:
        pytest.skip("Tk not available")

    sheets = []

    def _load(cfg):
        sheet = _load_full_sheet(_session_tk_root, cfg)
        sheets.append(sheet)
        return sheet

    yield _load
    for sheet in sheets:
        sheet.sh.destroy()


class TestInstantApplyBoxes:
    @pytest.mark.parametrize(
        ("calib", "expected"),
        [
            pytest.param(
                {},
                {"g0xyz": ("empty", False), "coordinates": ("empty", False), "azimuth_add": ("empty", False)},
                id="defaults-synced",
            ),
            pytest.param(
                {"g0xyz": [1.0, 2.0, 3.0]},
                {"g0xyz": ("ready", True), "coordinates": ("empty", False), "azimuth_add": ("empty", False)},
                id="g0xyz-ready-only",
            ),
            pytest.param(
                {"azimuth_add": 2.5},
                {"g0xyz": ("empty", False), "coordinates": ("empty", False), "azimuth_add": ("ready", True)},
                id="add-ready-only",
            ),
            pytest.param(
                {"g0xyz": ["", "", "1"]},
                {
                    "g0xyz": ("incomplete", False),
                    "coordinates": ("empty", False),
                    "azimuth_add": ("empty", False),
                },
                id="g0xyz-incomplete",
            ),
            pytest.param(
                {"coordinates": [54.7, ""]},
                {
                    "g0xyz": ("empty", False),
                    "coordinates": ("incomplete", False),
                    "azimuth_add": ("empty", False),
                },
                id="coordinates-incomplete",
            ),
            pytest.param(
                {"azimuth_add": "abc"},
                {
                    "g0xyz": ("empty", False),
                    "coordinates": ("empty", False),
                    "azimuth_add": ("incomplete", False),
                },
                id="add-incomplete",
            ),
        ],
    )
    def test_box_state_matrix(self, instant_sheet, calib, expected):
        """Each trigger owns its box state: empty | ready | incomplete."""
        cfg = full_default_cfg()
        cfg["input"]["calib"] = {**cfg["input"]["calib"], **calib}
        sheet = instant_sheet(cfg)
        actual = {kind: (box["state"], box["pending"]) for kind, box in sheet._apply_boxes.items()}
        assert actual == expected, f"box state mismatch: {actual!r} != {expected!r}"
        blocking = any(state == "incomplete" for state, _ in expected.values())
        assert sheet.calib_blocking() is blocking, f"blocking should be {blocking}"
        for kind, (state, _) in expected.items():
            if state == "incomplete":
                iid = sheet._calib_iid(f"input.calib.{kind}")
                assert sheet._node_has_error(iid) is True, f"{kind} trigger row must flag error"
                assert sheet._node_has_error(sheet._calib_iid("input.calib")) is True, (
                    "error must propagate to input.calib"
                )

    def test_boxes_render_without_calib_key(self, instant_sheet):
        """Consumed YAML (no input.calib) still renders triggers + synced boxes."""
        cfg = full_default_cfg()
        cfg["input"].pop("calib", None)
        sheet = instant_sheet(cfg)
        assert sheet._calib_iid("input.calib.g0xyz") is not None, "g0xyz row must render"
        assert set(sheet._apply_boxes) == {"g0xyz", "coordinates", "azimuth_add"}, "boxes must exist"

    def test_each_box_anchors_on_own_row(self, instant_sheet):
        """Every apply box lives on its own trigger row."""
        sheet = instant_sheet(full_default_cfg())
        for kind, path in (
            ("g0xyz", "input.calib.g0xyz"),
            ("coordinates", "input.calib.coordinates"),
            ("azimuth_add", "input.calib.azimuth_add"),
        ):
            iid = sheet._calib_iid(path)
            assert iid is not None, f"{path} row must render"
            assert sheet._apply_boxes[kind]["iid"] == iid, f"{kind} box must anchor on own row"


@pytest.mark.skipif(not _constants.NC4_AVAILABLE, reason="h5netcdf unavailable")
class TestFillGeneratedOutPaths:
    """Page-level fill of missing ``out`` NC paths — resolve-only, no hardcoded paths.

    Thin YAMLs carry overrides only; an absent/blank path renders as its
    generated default (gray) unless explicitly disabled (``null`` in the raw
    YAML) or unneeded (no positive ``dt_bins`` / binary output off).
    """

    @staticmethod
    def _cfg(tmp_path, out):
        raw = tmp_path / "_raw"
        raw.mkdir(parents=True, exist_ok=True)
        src = raw / "i_01.txt"
        src.touch()
        return {"input": {"path": str(src)}, "out": dict(out)}

    @staticmethod
    def _write_yaml(tmp_path, payload) -> Path:
        from omegaconf import OmegaConf

        p = tmp_path / "run.yaml"
        OmegaConf.save(OmegaConf.create(payload), p)
        return p

    def test_positive_bins_fill_all_nc_paths(self, tmp_path):
        """Positive bins → every missing NC path fills with its generated default."""
        from tcm_gui.app.pages import _fill_generated_out_paths

        cfg = self._cfg(tmp_path, {"dt_bins": [0, 600]})
        _fill_generated_out_paths(cfg)
        assert str(cfg["out"]["db_path"]).endswith(".proc.nc"), f"db not filled: {cfg['out']!r}"
        assert str(cfg["out"]["avg_db_path"]).endswith(".proc_Avg.nc"), f"avg not filled: {cfg['out']!r}"
        assert str(cfg["out"]["not_joined_db_path"]).endswith(".proc_noAvg.nc"), (
            f"noavg not filled: {cfg['out']!r}"
        )
        assert str(cfg["out"]["raw_db_path"]).endswith(".raw.nc"), f"raw not filled: {cfg['out']!r}"

    def test_no_positive_bins_fill_nothing(self, tmp_path):
        """``dt_bins=[0]`` → db/avg stay empty (correctly unneeded), noavg still fills."""
        from tcm_gui.app.pages import _fill_generated_out_paths

        cfg = self._cfg(tmp_path, {"dt_bins": [0]})
        _fill_generated_out_paths(cfg)
        assert cfg["out"].get("db_path") is None, f"db must stay empty: {cfg['out']!r}"
        assert cfg["out"].get("avg_db_path") is None, f"avg must stay empty: {cfg['out']!r}"
        assert str(cfg["out"]["not_joined_db_path"]).endswith(".proc_noAvg.nc"), (
            f"bin 0 still needs noavg: {cfg['out']!r}"
        )

    def test_explicit_null_never_filled(self, tmp_path):
        """Keys named in *explicitly_disabled* survive the fill untouched."""
        from tcm_gui.app.pages import _fill_generated_out_paths

        cfg = self._cfg(tmp_path, {"dt_bins": [0, 600], "db_path": None, "avg_db_path": None})
        _fill_generated_out_paths(cfg, explicitly_disabled={"db_path", "avg_db_path"})
        assert cfg["out"]["db_path"] is None, f"explicit disable must survive: {cfg['out']!r}"
        assert cfg["out"]["avg_db_path"] is None, f"explicit disable must survive: {cfg['out']!r}"

    def test_existing_value_kept(self, tmp_path):
        """A configured path is never overwritten by generation."""
        from tcm_gui.app.pages import _fill_generated_out_paths

        cfg = self._cfg(tmp_path, {"dt_bins": [0, 600], "db_path": "custom.proc.nc"})
        _fill_generated_out_paths(cfg)
        assert cfg["out"]["db_path"] == "custom.proc.nc", f"custom value lost: {cfg['out']!r}"

    def test_raw_yaml_out_empty_reports_nothing_disabled(self, tmp_path):
        """Thin ``out: {}`` YAML has no explicit nulls → nothing is disabled."""
        from tcm_gui.app.pages import _explicit_out_path_disables

        yp = self._write_yaml(tmp_path, {"out": {}})
        assert _explicit_out_path_disables(yp) == set(), "empty out must disable nothing"

    def test_raw_yaml_null_keys_reported_disabled(self, tmp_path):
        """``out: {db_path: null}`` YAML → that key is reported as user-disabled."""
        from tcm_gui.app.pages import _explicit_out_path_disables

        yp = self._write_yaml(tmp_path, {"out": {"db_path": None, "avg_db_path": None}})
        assert _explicit_out_path_disables(yp) == {"db_path", "avg_db_path"}, (
            f"explicit nulls not detected: {_explicit_out_path_disables(yp)!r}"
        )

    def test_missing_yaml_reports_nothing_disabled(self, tmp_path):
        """No YAML (placeholder page) → nothing disabled."""
        from tcm_gui.app.pages import _explicit_out_path_disables

        assert _explicit_out_path_disables(None) == set(), "None path must disable nothing"
        assert _explicit_out_path_disables(tmp_path / "absent.yaml") == set(), (
            "missing file must disable nothing"
        )

    def test_full_cfg_schema_none_filled_when_yaml_thin(self, tmp_path):
        """Regression: merged full cfg carries ``db_path: None`` but the thin YAML
        does not — the fill must still produce the generated path.

        Reproduces the reported empty ``out.db_path``: the scan merges the schema
        over ``out: {}`` so the cell receives schema-default ``None``; only the
        raw YAML tells it apart from a user disable.
        """
        from tcm_gui.app.pages import _explicit_out_path_disables, _fill_generated_out_paths
        from tcm_gui.cli_cfg import ensure_full_cfg

        cfg = self._cfg(tmp_path, {})
        ensure_full_cfg(cfg)  # simulate the merged full config (db_path=None present)
        yp = self._write_yaml(tmp_path, {"out": {}})
        _fill_generated_out_paths(cfg, explicitly_disabled=_explicit_out_path_disables(yp))
        assert str(cfg["out"]["db_path"]).endswith(".proc.nc"), (
            f"schema-default None masked the fill: {cfg['out']!r}"
        )

    def test_full_cfg_explicit_null_stays_disabled(self, tmp_path):
        """Merged full cfg + raw YAML ``db_path: null`` → stays disabled."""
        from tcm_gui.app.pages import _explicit_out_path_disables, _fill_generated_out_paths
        from tcm_gui.cli_cfg import ensure_full_cfg

        cfg = self._cfg(tmp_path, {})
        ensure_full_cfg(cfg)
        yp = self._write_yaml(tmp_path, {"out": {"db_path": None}})
        _fill_generated_out_paths(cfg, explicitly_disabled=_explicit_out_path_disables(yp))
        assert cfg["out"]["db_path"] is None, f"explicit null must stay disabled: {cfg['out']!r}"
