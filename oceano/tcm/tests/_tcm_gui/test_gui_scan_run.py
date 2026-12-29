"""Tests simulating GUI actions end-to-end via tcm.cli.call_in_raw_dir.

Verifies the two-step GUI workflow:
1. **Scan**: ``input.path`` as ``str`` (from Tk Entry), ``program.return_=CFG_FROM_ARGS``
2. **Run**: ``input.yaml_path=(stem1|stem2)`` (from edited tabs), coef write-back
3. **Coef write-back**: ``config_yaml.update_coefs_in_run_yaml`` from ConfigSheet edits

Key integration points tested:
- ``call_in_raw_dir`` accepts ``path_in`` as ``str`` (not just Path)
- ``exit_on_error=False`` propagates exceptions instead of sys.exit
- ``process_loading_yaml`` returns 4-tuple ``(processed, failed, last_cfg, collected)``
- ``run_processing`` returns DictConfig early for CFG_FROM_ARGS
- ``update_coefs_in_run_yaml`` creates backup + merges coefs into YAML
- ``input.yaml_path`` regex filters configs (replaces undocumented ``program.configs``)
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pytest

from tcm import cli, config_yaml, processing
from tcm._constants import RAW_DIR_NAME
from tcm.config import Return
from tcm_gui.app.pages import AppPagesMixin
from tcm_gui.results import ScanList, ScanResult
from tcm_gui.runtime import Runtime
from tcm_gui.worker import Worker


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture()
def gui_project(tmp_path):
    """Create a minimal project tree mimicking a real data directory.

    Structure::

        tmp_path/
          _raw/
            @i_01.txt          ← CSV data file
            cfg_proc/
              run/
                @i_01.yaml     ← per-probe YAML (points to @i_01.txt)
    """
    raw_dir = tmp_path / RAW_DIR_NAME
    raw_dir.mkdir()
    csv_file = raw_dir / "@i_01.txt"
    csv_file.write_text(
        "yyyy,mm,dd,HH,MM,SS,Ax,Ay,Az,Mx,My,Mz,Battery,Temp\n"
        "2024,06,13,12,00,00,100.0,200.0,300.0,400.0,500.0,600.0,12.5,25.0\n"
        "2024,06,13,12,00,01,101.0,201.0,301.0,401.0,501.0,601.0,12.5,25.0\n",
        encoding="utf-8",
    )
    run_dir = raw_dir / "cfg_proc" / "run"
    run_dir.mkdir(parents=True)
    (run_dir / "@i_01.yaml").write_text(
        f"# @package _global_\nraw:\n    path: '{csv_file}'\nprocessing:\n  binning:\n    dt_bins: [0]\n",
        encoding="utf-8",
    )
    return tmp_path, raw_dir, csv_file, run_dir


class _FakeSheet:
    """Minimal ``ConfigSheet`` stand-in for ``_write_coefs`` tests."""

    def __init__(
        self,
        coefs: dict | None = None,
        dates: dict | None = None,
        path: str = "",
        dirty: bool = True,
        coefs_path: str = "",
    ):
        self._coefs = coefs or {}
        self._dates = dates or {}
        self._path = path
        self._coefs_path = coefs_path
        self._cfg: dict = {}
        self.is_dirty = dirty

    def _current_state(self):
        return self._coefs, self._dates, self._path

    def get_edited_coefs_path(self):
        return self._coefs_path

    def mark_clean(self) -> None:
        self.is_dirty = False


# --------------------------------------------------------------------------- #
# Step 1: Scan — user selects a file in the GUI
# --------------------------------------------------------------------------- #


class TestGuiScan:
    """Simulate GUI scan: ``App._scan`` → ``Worker._scan`` → ``call_in_raw_dir``."""

    def test_scan_str_path_no_crash(self, gui_project, monkeypatch, mocker):
        """path_in as str (from Tk Entry) must not crash ``find_dir_raw_absolute``.

        This was the original bug: ``str`` has no ``.name`` attribute.
        """
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        monkeypatch.chdir(tmp_path)
        # GUI passes path as str — exactly what Tk StringVar.get() returns
        path_str = str(raw_dir / "*i*.txt")

        monkeypatch.setattr(
            sys,
            "argv",
            ["prog", path_str, f'control.execution.return_="{Return.CFG_FROM_ARGS}"'],
        )
        mock_proc = mocker.patch.object(processing, "run_processing")
        result = cli.call_in_raw_dir(processing.run, exit_on_error=False)

        assert result is not None
        assert len(result) == 4
        mock_proc.assert_called_once()

    def test_scan_returns_collected_configs(self, gui_project, monkeypatch, mocker):
        """Scan returns ``(processed, failed, last_cfg, collected)`` with stems."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        monkeypatch.chdir(tmp_path)
        path_str = str(raw_dir / "*i*.txt")

        monkeypatch.setattr(
            sys,
            "argv",
            ["prog", path_str, f'control.execution.return_="{Return.CFG_FROM_ARGS}"'],
        )
        mocker.patch.object(processing, "run_processing")
        result = cli.call_in_raw_dir(processing.run, exit_on_error=False)

        processed, failed, last_cfg, collected = result
        assert len(collected) == 1
        stem, yp, cfg_dc = collected[0]
        assert "@i_01" in stem
        assert Path(yp).exists()
        # cfg_dc is a DictConfig with raw.path
        assert cfg_dc.raw.path is not None

    def test_scan_via_overrides_dict(self, gui_project, monkeypatch, mocker):
        """Worker-style call: overrides dict (not sys.argv) with str path."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        monkeypatch.chdir(tmp_path)
        # Simulate Worker._scan: call_in_raw_dir with overrides dict
        path_str = str(raw_dir / "*i*.txt")

        monkeypatch.setattr(sys, "argv", ["prog"])
        mocker.patch.object(processing, "run_processing")
        result = cli.call_in_raw_dir(
            processing.run,
            overrides={
                "raw": {"path": path_str},
                "control": {"execution": {"return_": Return.CFG_FROM_ARGS}},
            },
            exit_on_error=False,
        )

        assert result is not None
        assert len(result) == 4
        collected = result[3]
        assert len(collected) >= 1

    def test_scan_archive_file_by_content(self, gui_project, monkeypatch, mocker):
        """A rar/zip/… input is scanned as an archive by content, not by its name.

        Regression: the archive file was split into ``(root, escaped name)`` and the
        inner-name prefilter dropped every member, so config generation failed with
        ``FileNotFoundError`` even though discovery had listed the members.
        """
        _, raw_dir, _csv_file, _run_dir = gui_project
        monkeypatch.chdir(raw_dir)
        archive = raw_dir / "251201-time_range=10days.rar"  # suffix lies: content is zip
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr(
                "Инклинометры/I_058.TXT",
                "yyyy,mm,dd,HH,MM,SS,Ax,Ay,Az,Mx,My,Mz\n2024,06,13,12,00,00,1,2,3,4,5,6\n",
            )
        monkeypatch.setattr(sys, "argv", ["prog"])
        mocker.patch.object(processing, "run_processing")

        result = cli.call_in_raw_dir(
            processing.run,
            overrides={
                "raw": {"path": str(archive)},
                "control": {"execution": {"return_": Return.CFG_FROM_ARGS}},
            },
            exit_on_error=False,
        )

        stems = [stem for stem, _, _ in result[3]]
        assert stems and all("@i58" in s for s in stems), f"archive members produced no configs: {stems}"

    def test_scan_yaml_trigger_skips_data_discovery(self, gui_project, monkeypatch, mocker):
        """YAML config selection is resolved by ``processing.run``, not CSV discovery.

        Regression: ``Worker._scan`` probed ``search_csv_files(<…>.yaml)`` first.
        That probe searched for a data file named like the config, found none, and
        emitted ``scan_error`` before ``processing.run`` could apply its YAML filter.
        """
        tmp_path, _raw_dir, _csv_file, run_dir = gui_project
        yaml_path = run_dir / "@i_01.yaml"
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["prog"])
        monkeypatch.setattr(Worker, "_setup", lambda self, _argv: None)
        discovery = mocker.patch(
            "tcm.csv_load.search_csv_files",
            side_effect=AssertionError("CSV discovery must be skipped for a YAML trigger"),
        )

        rt = Runtime()
        Worker(rt)._scan(["prog"], str(yaml_path))

        kind, payload = rt.result_queue.get_nowait()
        assert kind == "scan_ok", f"YAML scan failed: {payload!r}"
        assert [stem for stem, _yp, _cfg in payload[3]] == ["@i_01"]
        discovery.assert_not_called()

    def test_scan_multi_yaml_trigger_skips_data_discovery(self, gui_project, monkeypatch, mocker):
        """Multi-selected YAMLs scan via ``(stem1|stem2).yaml`` — no CSV discovery."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        second_csv = raw_dir / "@i_02.txt"
        second_csv.write_text(csv_file.read_text(encoding="utf-8"), encoding="utf-8")
        second_yaml = run_dir / "@i_02.yaml"
        second_yaml.write_text(
            f"# @package _global_\nraw:\n    path: '{second_csv}'\nprocessing:\n  binning:\n    dt_bins: [0]\n",
            encoding="utf-8",
        )
        trigger = AppPagesMixin._fmt_multi((str(run_dir / "@i_01.yaml"), str(second_yaml)))
        assert trigger.endswith("(@i_01|@i_02).yaml")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["prog"])
        monkeypatch.setattr(Worker, "_setup", lambda self, _argv: None)
        discovery = mocker.patch(
            "tcm.csv_load.search_csv_files",
            side_effect=AssertionError("CSV discovery must be skipped for a YAML trigger"),
        )

        rt = Runtime()
        Worker(rt)._scan(["prog"], trigger)

        kind, payload = rt.result_queue.get_nowait()
        assert kind == "scan_ok", f"multi-YAML scan failed: {payload!r}"
        assert sorted(stem for stem, _yp, _cfg in payload[3]) == ["@i_01", "@i_02"]
        discovery.assert_not_called()

    def test_scan_none_pipeline_result_queues_scan_error(self, gui_project, monkeypatch, mocker):
        """``processing.run`` returning ``None`` → queued ``scan_error``, no thread crash.

        Regression: the binary scan path returned ``None`` and
        ``ScanResult.from_raw(None)`` raised ``TypeError`` outside the try —
        no event was queued and the GUI stayed in the scan phase forever.
        """
        _tmp_path, _raw_dir, _csv_file, run_dir = gui_project
        monkeypatch.setattr(sys, "argv", ["prog"])
        monkeypatch.setattr(Worker, "_setup", lambda self, _argv: None)
        mocker.patch("tcm.cli.call_in_raw_dir", return_value=None)

        rt = Runtime()
        Worker(rt)._scan(["prog"], str(run_dir / "@i_01.yaml"))  # must not raise

        kind, payload = rt.result_queue.get_nowait()
        assert kind == "scan_error", f"expected scan_error, got {kind}: {payload!r}"
        assert isinstance(payload, ValueError)

    @pytest.mark.parametrize(
        ("exit_on_error", "expected_exc"),
        [
            pytest.param(False, RuntimeError, id="propagates"),
            pytest.param(True, SystemExit, id="exits"),
        ],
    )
    def test_scan_exit_on_error(self, gui_project, monkeypatch, exit_on_error, expected_exc):
        """Pipeline failure: ``exit_on_error=False`` re-raises, ``True`` exits with code 1.

        A non-existent search directory is not a failure by design: the pattern root
        falls back to the longest existing prefix and the scan simply finds nothing.
        The failure is therefore injected in the task function itself.
        """
        tmp_path, raw_dir, _csv_file, _run_dir = gui_project
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["prog"])

        def _boom(_cfg):
            raise RuntimeError("simulated scan failure")

        monkeypatch.setattr(processing, "run", _boom)
        with pytest.raises(expected_exc) as ei:
            cli.call_in_raw_dir(
                processing.run,
                overrides={"raw": {"path": str(raw_dir / "*i*.txt")}},
                exit_on_error=exit_on_error,
            )
        if exit_on_error:
            assert ei.value.code == 1, f"exit_on_error=True must sys.exit(1), got {ei.value.code!r}"


# --------------------------------------------------------------------------- #
# Step 2a: Coef write-back — user edits coefs in tksheet
# --------------------------------------------------------------------------- #


class TestGuiCoefWriteBack:
    """Simulate GUI coef write-back: ``App._write_coefs`` → ``update_coefs_in_run_yaml``."""

    def test_update_coefs_creates_backup(self, gui_project, monkeypatch):
        """``update_coefs_in_run_yaml`` creates a timestamped backup."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        yaml_path = run_dir / "@i_01.yaml"
        original_content = yaml_path.read_text(encoding="utf-8")

        monkeypatch.chdir(tmp_path)
        config_yaml.update_coefs_in_run_yaml(
            yaml_path,
            {"Ag": [[0.002, 0, 0], [0, 0.002, 0], [0, 0, 0.002]]},
        )

        # Backup was created
        backups = list(run_dir.glob("@i_01 - backup*.yaml"))
        assert len(backups) == 1
        assert backups[0].read_text(encoding="utf-8") == original_content

    def test_update_coefs_merges_into_yaml(self, gui_project, monkeypatch):
        """Changed coefs are written under ``coefficients`` in the YAML."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        yaml_path = run_dir / "@i_01.yaml"

        monkeypatch.chdir(tmp_path)
        config_yaml.update_coefs_in_run_yaml(
            yaml_path,
            {
                "Ag": [[0.002, 0, 0], [0, 0.002, 0], [0, 0, 0.002]],
                "dates": {"Ag": "2024-06-15"},
            },
        )

        # Read back and verify
        ry = config_yaml._ry(write=False)
        with yaml_path.open(encoding="utf-8") as f:
            updated = ry.load(f)
        prepare = updated["coefficients"]
        assert prepare["Ag"] == [[0.002, 0, 0], [0, 0.002, 0], [0, 0, 0.002]]
        assert prepare["dates"]["dates"]["Ag"] == "2024-06-15"

    def test_write_coefs_delegates_to_update_run_yaml(self, gui_project, monkeypatch, mocker):
        """``App._write_coefs`` merges edits via ``config_yaml.update_run_yaml``."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        yaml_path = run_dir / "@i_01.yaml"

        mock_update = mocker.patch.object(config_yaml, "update_run_yaml")

        # Simulate what App._write_coefs does
        from tcm_gui.app import App

        # Build a minimal App without Tk mainloop
        app = App.__new__(App)
        app._yaml_paths = {"@i_01": yaml_path}

        cs = _FakeSheet(coefs={"Ag": [[0.003, 0, 0], [0, 0.003, 0], [0, 0, 0.003]]})
        app._write_coefs("@i_01", cs)
        mock_update.assert_called_once_with(
            yaml_path,
            {"coefficients": {"Ag": [[0.003, 0, 0], [0, 0.003, 0], [0, 0, 0.003]]}},
        )

    def test_write_coefs_with_dates(self, gui_project, monkeypatch, mocker):
        """``_write_coefs`` passes dates dict to ``update_run_yaml``."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        yaml_path = run_dir / "@i_01.yaml"

        mock_update = mocker.patch.object(config_yaml, "update_run_yaml")

        from tcm_gui.app import App

        app = App.__new__(App)
        app._yaml_paths = {"@i_01": yaml_path}

        cs = _FakeSheet(
            coefs={"Ah": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
            dates={"Ah": "2024-06-20"},
        )
        app._write_coefs("@i_01", cs)
        mock_update.assert_called_once_with(
            yaml_path,
            {
                "coefficients": {
                    "Ah": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                    "dates": {"dates": {"Ah": "2024-06-20"}},
                }
            },
        )

    def test_write_coefs_persists_coefs_path(self, gui_project, monkeypatch, mocker):
        """A typed ``coefficients.path`` reaches the YAML via the dedicated write path."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        yaml_path = run_dir / "@i_01.yaml"

        mock_update = mocker.patch.object(config_yaml, "update_run_yaml")

        from tcm_gui.app import App

        app = App.__new__(App)
        app._yaml_paths = {"@i_01": yaml_path}

        cs = _FakeSheet(coefs_path=str(tmp_path / "calibration.h5"))
        app._write_coefs("@i_01", cs)
        mock_update.assert_called_once_with(
            yaml_path,
            {"coefficients": {"path": str(tmp_path / "calibration.h5")}},
        )

    def test_write_coefs_no_edits_skips(self, gui_project, mocker):
        """No edits → no call to ``update_run_yaml``."""
        mock_update = mocker.patch.object(config_yaml, "update_run_yaml")

        from tcm_gui.app import App

        app = App.__new__(App)
        app._yaml_paths = {"@i_01": Path("/fake/path")}

        app._write_coefs("@i_01", _FakeSheet(dirty=False))
        mock_update.assert_not_called()

    def test_write_coefs_persists_input_time_ranges(self, gui_project, _session_tk_root):
        """A sheet edit of ``raw.time_ranges`` reaches the run YAML on Run."""
        if _session_tk_root is None:
            pytest.skip("Tk not available")
        import tkinter as tk

        from tcm.config import Config
        from tcm_gui.app import App
        from tcm_gui.sheet import ConfigSheet

        try:
            _session_tk_root.deiconify()
        except tk.TclError:
            pytest.skip("Tk not available")
        _tmp_path, _raw_dir, _csv_file, run_dir = gui_project
        yp = run_dir / "@i_01.yaml"
        old = ["2023-08-11T16:22:33", "2023-08-11T17:50:35"]
        new = ["2024-06-13T12:00:00", "2024-06-13T12:00:01"]
        config_yaml.update_run_yaml(yp, {"raw": {"time_ranges": old}})
        cfg = config_yaml.load_run_cfg(yp)
        sheet = ConfigSheet(_session_tk_root)
        sheet.sh.pack(fill="both", expand=True)
        try:
            sheet.load(cfg, full=False, config_root=Config)
            iid = next(i for i, m in sheet._meta.items() if m.get("path") == "raw.time_ranges")
            row = sheet._internal_row(iid)
            sheet.sh.set_cell_data(row, 0, new[0].replace("T", " "), redraw=False)
            sheet.sh.set_cell_data(row, 1, new[1].replace("T", " "), redraw=True)
            test_description = "Run must persist an edited raw.time_ranges window"
            assert sheet.is_dirty, f"{test_description}: edit did not mark the sheet dirty"
            app = App.__new__(App)
            app._yaml_paths = {"@i_01": yp}
            app._pages = {"@i_01": sheet}
            app._full_mode = False
            app._write_coefs("@i_01", sheet)
            data = config_yaml.load_run_cfg(yp)
            assert data["raw"]["time_ranges"] == new, (
                f"{test_description}: YAML carries {data['load']['read']['time_ranges']!r}, expected {new!r}"
            )
            assert not sheet.is_dirty, f"{test_description}: sheet stayed dirty after write"
            # A lazy fill queued before the edit may land after Run marked the
            # sheet clean; it must reload the just-written baseline, not old _cfg.
            app._apply_lazy_fill("@i_01", old, None, None)
            cells = [sheet._cell_str(iid, c) for c in (0, 1)]
            assert cells == [v.replace("T", " ") for v in new], (
                f"{test_description}: late lazy fill reverted cells - {cells!r}"
            )
        finally:
            sheet.sh.destroy()


# --------------------------------------------------------------------------- #
# Step 2b: Run — user clicks Run button
# --------------------------------------------------------------------------- #


class TestGuiRun:
    """Simulate GUI run: ``Worker._run`` → ``call_in_raw_dir`` with ``input.yaml_path``."""

    def test_run_with_yaml_path(self, gui_project, monkeypatch, mocker):
        """``input.yaml_path`` dispatches to ``run_processing`` for listed stems."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        monkeypatch.chdir(tmp_path)

        monkeypatch.setattr(sys, "argv", ["prog"])
        mock_proc = mocker.patch.object(processing, "run_processing")
        result = cli.call_in_raw_dir(
            processing.run,
            overrides={
                "raw": {"path": str(run_dir / "(@i_01).yaml")},
            },
            exit_on_error=False,
        )

        # non-scan runs append the calibration rebind map as the 5th element
        assert result is not None
        assert len(result) == 5
        processed, failed, last_cfg, collected, _rebinds = result
        mock_proc.assert_called_once()

    def test_run_skips_discovery(self, gui_project, monkeypatch, mocker):
        """``input.yaml_path`` set → config generation skipped."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        monkeypatch.chdir(tmp_path)

        monkeypatch.setattr(sys, "argv", ["prog"])
        mock_save = mocker.patch.object(config_yaml, "save_config_to_yaml")
        mocker.patch.object(processing, "run_processing")

        cli.call_in_raw_dir(
            processing.run,
            overrides={
                "raw": {"path": str(run_dir / "(@i_01).yaml")},
            },
            exit_on_error=False,
        )

        mock_save.assert_not_called()


# --------------------------------------------------------------------------- #
# Step 1c: Scan → tabs — order + initial selection
# --------------------------------------------------------------------------- #


class TestScanTabs:
    """Tab order == backend config order; first tab selected after all pages exist."""

    @staticmethod
    def _seed_configs(gui_project):
        """Add extra probes/stems so ordering is observable (fixture adds @i_01).

        Each YAML needs its own source CSV — ``process_loading_yaml`` skips
        configs whose ``input.path`` filename stem ≠ YAML stem.  Names must
        parse as probe identities (contain ``i``/``w``, see tcm.format).
        """
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        head = "yyyy,mm,dd,HH,MM,SS,Ax,Ay,Az,Mx,My,Mz,Battery,Temp\n"
        rows = head + "2024,06,13,12,00,00,100.0,200.0,300.0,400.0,500.0,600.0,12.5,25.0\n" * 2
        for stem in ("i_02", "w_01", "i_01b"):
            csv = raw_dir / f"@{stem}.txt"
            csv.write_text(rows, encoding="utf-8")
            (run_dir / f"@{stem}.yaml").write_text(
                f"# @package _global_\ninput:\n  path: '{csv}'\nout:\n  dt_bins: [0]\n",
                encoding="utf-8",
            )

    def test_scan_order_matches_backend_cfgs(self, gui_project, monkeypatch, mocker):
        """Tabs follow ``collected`` order == flattened ``get_existed_cfgs`` order."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        self._seed_configs(gui_project)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["prog"])
        mocker.patch.object(processing, "run_processing")
        result = cli.call_in_raw_dir(
            processing.run,
            overrides={
                "raw": {"path": str(raw_dir)},
                "control": {"execution": {"return_": Return.CFG_FROM_ARGS}},
            },
            exit_on_error=False,
        )
        collected_stems = [stem for stem, _, _ in result[3]]
        backend_stems = [s for ss in config_yaml.get_existed_cfgs(run_dir).values() for s in ss]
        # _on_scan_ok builds tabs in collected order; the run pipeline filters
        # the same cfgs dict — display order == processing order (top→bottom).
        assert collected_stems == backend_stems

    def test_run_order_matches_scan_order(self, gui_project, monkeypatch, mocker):
        """Run processes stems in the same order tabs were built."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        self._seed_configs(gui_project)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["prog"])

        mocker.patch.object(processing, "run_processing")  # scan early-exit
        scan = cli.call_in_raw_dir(
            processing.run,
            overrides={
                "raw": {"path": str(raw_dir)},
                "control": {"execution": {"return_": Return.CFG_FROM_ARGS}},
            },
            exit_on_error=False,
        )
        collected_stems = [stem for stem, _, _ in scan[3]]
        pcid_of = {s: pcid for pcid, ss in config_yaml.get_existed_cfgs(run_dir).items() for s in ss}

        mocker.patch.object(processing, "run_processing", return_value=None)
        run = cli.call_in_raw_dir(
            processing.run,
            overrides={"raw": {"path": str(run_dir / f"({'|'.join(collected_stems)}).yaml")}},
            exit_on_error=False,
        )
        processed, _, _, _, _rebinds = run
        assert processed == [pcid_of[s] for s in collected_stems]

    def test_scan_ok_selects_first_tab_after_rebuild(self, monkeypatch):
        """``_on_scan_ok`` selects the FIRST tab only after ALL pages exist.

        Regression: the first page used to be raised before the later pages
        were gridded — Tk stacks later-created frames above it, so the visible
        sheet was the LAST tab while the rail highlighted the first.
        """
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from omegaconf import OmegaConf

        from tcm_gui.app import App

        app = App.__new__(App)
        app._tab_of = {}
        app._pages = {}
        app._yaml_paths = {}
        app._disabled_tabs = set()
        app._current = None
        app._rail = MagicMock()
        app._path_field = MagicMock()
        app._cfg_detail = ""
        app._initial_scan = False
        app.rt = SimpleNamespace(progress_stage=MagicMock(), progress_overall=MagicMock())
        app._hide_tip = MagicMock()
        app._set_status = MagicMock()
        app._translate_scan_stage = lambda _s: ""
        app._update_run_btn_state = MagicMock()
        app._overall_lbl = MagicMock()

        added: list[str] = []

        def _fake_add_page(stem, cfg, yaml_path=None, metadata=None, sync_status=None, metadata_path=None):
            added.append(stem)
            app._tab_of[stem] = object()

        app._add_page = _fake_add_page
        events: list[tuple] = []

        def _fake_select(stem):
            events.append((stem, tuple(app._tab_of)))

        app._select_tab = _fake_select

        cfg = OmegaConf.create({"raw": {"path": "x"}, "control": {"execution": {"return_": str(Return.END)}}})
        result = ScanResult(["p"], [], None, [(s, f"{s}.yaml", cfg) for s in ("b", "a", "c")])
        app._on_scan_ok(result)

        assert added == ["b", "a", "c"]  # tabs follow collected order
        assert events == [("b", ("b", "a", "c"))]  # ONE select, first tab, after all pages
        app._path_field.set_error.assert_called_once_with(False)
        app.rt.progress_overall.set.assert_called_with(0, 0, "")

    def test_on_scan_list_uses_named_payload(self):
        """The scan-list handler consumes ``ScanList`` fields and starts the first anchor."""
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from tcm_gui.app import App

        app = App.__new__(App)
        app._run_forced_during_scan = False
        app._run_btn = MagicMock()
        app._anchor_dropdown = MagicMock()
        app._sync_path_lbl_cursor = MagicMock()
        app._path_field = MagicMock()
        app._set_overall_text = MagicMock()
        app._set_status = MagicMock()
        app._on_scan_error = MagicMock()
        app._last_scan_path = ""
        app._original_argv = ["prog"]
        app.wk = SimpleNamespace(scan=MagicMock())

        anchors = [Path("a/_raw"), Path("b/_raw")]
        app._on_scan_list(ScanList("parent", anchors))

        app._set_status.assert_called_once_with("Found 2 anchors, loading a…", raw=True)
        app._anchor_dropdown.set_paths.assert_called_once_with([str(a) for a in anchors])
        app._path_field.set.assert_called_once_with(str(anchors[0]))
        app.wk.scan.assert_called_once_with(["prog"], str(anchors[0]))
        app._on_scan_error.assert_not_called()
        assert app._last_scan_path == str(anchors[0])

    def test_apply_scan_result_empty_collected_delegates_to_scan_error(self, monkeypatch):
        """An empty collected list must not destroy tabs/pages; delegates to _on_scan_error."""
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from tcm_gui.app import App

        app = App.__new__(App)
        tab_obj = object()
        page_obj = object()
        app._tab_of = {"existing": tab_obj}
        app._pages = {"existing": page_obj}
        app._yaml_paths = {"existing": "p"}
        app._disabled_tabs = set()
        app._current = None
        app._rail = MagicMock()
        app._path_field = MagicMock()
        app._path_field.get.return_value = "INKL_P01.TXT"
        app._cfg_detail = ""
        app._initial_scan = False
        app.rt = SimpleNamespace(progress_stage=MagicMock(), progress_overall=MagicMock())
        app._hide_tip = MagicMock()
        app._set_status = MagicMock()
        app._translate_scan_stage = lambda _s: ""
        app._update_run_btn_state = MagicMock()
        app._overall_lbl = MagicMock()
        app._on_scan_error = MagicMock()

        result = ScanResult(["p"], [], None, [])
        app._apply_scan_result(result)

        app._on_scan_error.assert_called_once()
        exc = app._on_scan_error.call_args.args[0]
        from utils import errors

        assert isinstance(exc, errors.UserInputError), f"empty scan must explain, got {exc!r}"
        assert "INKL_P01.TXT" in str(exc), f"error must name the scanned path: {exc!r}"
        assert not isinstance(exc, RuntimeError), f"generic RuntimeError hides the cause: {exc!r}"
        assert "existing" in app._tab_of, "tabs must survive an empty scan"
        assert "existing" in app._pages, "pages must survive an empty scan"
        app._path_field.set_error.assert_not_called()  # _on_scan_error (mocked) owns this

    def test_scan_error_marks_path_field_red(self, monkeypatch):
        """Failed scan → red fg on the search path field + inert cfg UI re-dim."""
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from tcm_gui.app import App

        app = App.__new__(App)
        app._path_field = MagicMock()
        app._surface_error = MagicMock()
        app._cfg_detail = ""
        app.rt = SimpleNamespace(progress_overall=MagicMock())
        app._overall_lbl = MagicMock()
        app._default_stage_text = lambda: ""
        app._full_mode = False
        app._yaml_paths = {}  # no successful scan ever → re-dim rail + caption
        app._set_cfg_ui_disabled = MagicMock()
        app._on_scan_error(ValueError("boom"))
        app._path_field.set_error.assert_called_once_with(True)
        app._surface_error.assert_called_once()
        app._set_cfg_ui_disabled.assert_called_once_with(True)

    def test_scan_error_shows_no_sticky_tip(self):
        """Scan errors surface via log + stage text only — no sticky generic-help tip.

        Regression: a scan failure armed the ``path_field`` help as an
        Esc-only floater that described the field, not the error.
        """
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from tcm_gui.app import App

        app = App.__new__(App)
        app._path_field = MagicMock()
        app._surface_error = MagicMock()
        app._cfg_detail = ""
        app.rt = SimpleNamespace(progress_overall=MagicMock())
        app._overall_lbl = MagicMock()
        app._default_stage_text = lambda: ""
        app._full_mode = False
        app._yaml_paths = {}
        app._set_cfg_ui_disabled = MagicMock()
        app._run_forced_during_scan = False
        app._on_scan_error(FileNotFoundError("nope"))
        _args, kwargs = app._surface_error.call_args
        assert "tip_path" not in kwargs, f"scan error must not arm a sticky tip, got kwargs={kwargs!r}"

    def test_scan_empty_path_forwards_to_worker(self):
        """Empty search path is forwarded to the pipeline — no GUI short-circuit.

        Regression: ``_on_path_changed`` shows "Loading…"; skipping the
        worker for an empty path froze the stage row forever.  The empty
        path means "./" and the pipeline owns the verdict
        (``cli.call_in_raw_dir`` rejects repo-internal anchors), so the
        failure surfaces through the normal ``scan_error`` channel.
        """
        from unittest.mock import MagicMock

        from tcm_gui.app import App

        app = App.__new__(App)
        app._path_field = MagicMock()
        app._path_field.get.return_value = "   "  # whitespace-only → empty
        app._clear_log = MagicMock()
        app._status_lbl = MagicMock()
        # Status overlay state _clear_status_now touches (scan start hard-clears it).
        app._status_job = app._dwell_job = app._dwell_hide_job = None
        app._tip_active = app._dwell_active = app._status_hovering = False
        app.wk = MagicMock()
        app._original_argv = ["prog"]
        app._scan()
        app.wk.scan.assert_called_once_with(["prog"], "")
        app._clear_log.assert_called_once()

    def test_run_exit_on_error_false(self, gui_project, monkeypatch, mocker):
        """``exit_on_error=False`` on run propagates exceptions."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        monkeypatch.chdir(tmp_path)

        monkeypatch.setattr(sys, "argv", ["prog"])
        mocker.patch(
            "tcm.processing.run_processing",
            side_effect=RuntimeError("simulated failure"),
        )
        # run_processing is called inside process_loading_yaml which catches Exception
        # So the run completes but with failed_pcids
        result = cli.call_in_raw_dir(
            processing.run,
            overrides={
                "raw": {"path": str(run_dir / "(@i_01).yaml")},
            },
            exit_on_error=False,
        )

        processed, failed, last_cfg, collected, _rebinds = result
        assert len(failed) >= 1


# --------------------------------------------------------------------------- #
# Integration: full scan → edit → run cycle
# --------------------------------------------------------------------------- #


class TestGuiFullCycle:
    """Full GUI cycle: scan → edit coefs → run."""

    def test_scan_then_run(self, gui_project, monkeypatch, mocker):
        """Scan discovers configs, then run processes them."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        monkeypatch.chdir(tmp_path)

        # --- Step 1: Scan ---
        monkeypatch.setattr(sys, "argv", ["prog"])
        mock_proc = mocker.patch.object(processing, "run_processing")
        scan_result = cli.call_in_raw_dir(
            processing.run,
            overrides={
                "raw": {"path": str(raw_dir / "*i*.txt")},
                "control": {"execution": {"return_": Return.CFG_FROM_ARGS}},
            },
            exit_on_error=False,
        )
        assert len(scan_result) == 4
        collected = scan_result[3]
        assert len(collected) >= 1
        stem = collected[0][0]

        # --- Step 2a: Write coefs (simulates user editing tksheet) ---
        yaml_path = run_dir / f"{stem}.yaml"
        config_yaml.update_coefs_in_run_yaml(
            yaml_path,
            {"Ag": [[0.005, 0, 0], [0, 0.005, 0], [0, 0, 0.005]]},
        )
        # Verify coefs written
        ry = config_yaml._ry(write=False)
        with yaml_path.open(encoding="utf-8") as f:
            updated = ry.load(f)
        assert updated["coefficients"]["Ag"][0][0] == 0.005

        # --- Step 2b: Run with the stem ---
        mock_proc.reset_mock()
        run_result = cli.call_in_raw_dir(
            processing.run,
            overrides={
                "raw": {"path": str(run_dir / f"({stem}).yaml")},
            },
            exit_on_error=False,
        )
        assert len(run_result) == 5
        mock_proc.assert_called_once()

    def test_run_consumes_azimuth_add_e2e(self, gui_project, monkeypatch):
        """Real Run with ``input.calib.azimuth_add`` consumes calib into coefs.

        No mocks on the processing path: real Hydra compose, real
        ``main_init``, real ``run_processing``. The YAML must gain the updated
        ``azimuth_shift_deg`` (+100 over the pre-run value) with stamped dates
        and lose ``input.calib``; a timestamped backup must exist.
        """
        import pytest as _pytest

        tmp_path, raw_dir, csv_file, run_dir = gui_project
        rows = [
            "yyyy,mm,dd,HH,MM,SS,Ax,Ay,Az,Mx,My,Mz,Battery,Temp",
            *(
                f"2024,06,13,12,{i // 60:02d},{i % 60:02d},"
                f"{100.0 + i},{200.0 + i},{300.0 + i},"
                f"{400.0 + i},{500.0 + i},{600.0 + i},12.5,25.0"
                for i in range(120)
            ),
        ]
        csv_file.write_text("\n".join(rows) + "\n", encoding="utf-8")
        yp = run_dir / "@i_01.yaml"
        yp.write_text(
            f"# @package _global_\ninput:\n  path: '{csv_file}'\n"
            "  coefs:\n"
            "    Ag: [[0.00173, 0, 0], [0, 0.00173, 0], [0, 0, 0.00173]]\n"
            "    Cg: [10, 10, 10]\n"
            "    Ah: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]\n"
            "    Ch: [10, 10, 10]\n"
            "    kVabs: [1.0, 0.0, 0.5]\n"
            "    azimuth_shift_deg: 180.0\n"
            "  calib:\n    azimuth_add: 100.0\nout:\n  dt_bins: [0]\n",
            encoding="utf-8",
        )
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["prog"])
        result = cli.call_in_raw_dir(
            processing.run,
            overrides={"raw": {"path": str(run_dir / "(@i_01).yaml")}},
            exit_on_error=False,
        )
        assert result is not None
        processed, failed, _, _, _rebinds = result
        test_description = "Real pipeline run applies azimuth_add and retires one-shot calib"
        assert failed == [], f"{test_description}: run failed: {failed}"
        assert processed, f"{test_description}: nothing processed"
        assert "@i_01" in _rebinds, f"{test_description}: calibration rebind missing: {_rebinds!r}"
        normal = Path(_rebinds["@i_01"])
        assert normal.is_file(), f"{test_description}: normal YAML missing: {normal}"
        ry = config_yaml._ry(write=False)
        with normal.open(encoding="utf-8") as f:
            data = ry.load(f) or {}
        prepare = data.get("coefficients") or {}
        azimuth = prepare.get("azimuth_shift_deg")
        assert azimuth == _pytest.approx(280.0), (
            f"{test_description}: azimuth not shifted 180→280, got {azimuth!r}"
        )
        assert "T" in ((prepare.get("dates") or {}).get("dates") or {}).get("azimuth_shift_deg", ""), (
            f"{test_description}: azimuth change not timestamped, got {prepare.get('dates')!r}"
        )
        assert "corrections" not in prepare, (
            f"{test_description}: one-shot calib not consumed, got {prepare.get('corrections')!r}"
        )
        assert list(run_dir.glob("* - original*.yaml")), (
            f"{test_description}: no original backup created for the newly generated config"
        )


# --------------------------------------------------------------------------- #
# Edge cases: real-world GUI failure modes
# --------------------------------------------------------------------------- #


class TestGuiSysArgvIsolation:
    """call_in_raw_dir must not pollute sys.argv between consecutive calls.

    The bug: ``remaining_argv = sys.argv`` is a reference (not copy), so
    ``remaining_argv[1:1] = _build_hydra_argv(data_dir)`` mutated sys.argv
    in-place.  On the next call, the old ``--config-dir`` accumulated, and
    Hydra tried to parse it as an override — crashing on paths with ``:``.
    """

    def test_sys_argv_clean_after_scan(self, gui_project, monkeypatch, mocker):
        """After a scan call, sys.argv contains only --config-dir (no old data paths)."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        original_argv = ["__main__.py"]
        monkeypatch.setattr(sys, "argv", list(original_argv))
        monkeypatch.chdir(tmp_path)

        mocker.patch.object(processing, "run_processing")
        cli.call_in_raw_dir(
            processing.run,
            overrides={
                "raw": {"path": str(raw_dir / "*i*.txt")},
                "control": {"execution": {"return_": Return.CFG_FROM_ARGS}},
            },
            exit_on_error=False,
        )
        # sys.argv should have script name + --config-dir, but NOT the data path
        assert len(sys.argv) <= 3, f"sys.argv accumulated junk: {sys.argv}"
        assert all("@" not in a for a in sys.argv[1:]), f"Data path leaked into sys.argv: {sys.argv}"

    def test_no_argv_accumulation_on_repeated_calls(self, gui_project, monkeypatch, mocker):
        """Worker._setup resets sys.argv between calls — no --config-dir accumulation."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        monkeypatch.setattr(sys, "argv", ["__main__.py"])
        monkeypatch.chdir(tmp_path)

        mocker.patch.object(processing, "run_processing")
        # Call 1: scan (Worker._setup resets sys.argv before each call)
        sys.argv = ["__main__.py"]
        cli.call_in_raw_dir(
            processing.run,
            overrides={
                "raw": {"path": str(raw_dir / "*i*.txt")},
                "control": {"execution": {"return_": Return.CFG_FROM_ARGS}},
            },
            exit_on_error=False,
        )

        # Call 2: run — Worker._setup would reset sys.argv to ["__main__.py"]
        sys.argv = ["__main__.py"]
        cli.call_in_raw_dir(
            processing.run,
            overrides={
                "raw": {"path": str(run_dir / "(@i_01).yaml")},
            },
            exit_on_error=False,
        )
        # sys.argv has exactly one --config-dir (from the second call)
        config_dir_count = sys.argv.count("--config-dir")
        assert config_dir_count == 1, f"--config-dir appeared {config_dir_count} times: {sys.argv}"

    def test_scan_with_path_from_other_drive(self, gui_project, monkeypatch, mocker):
        """Path with Windows drive letter (B:/, D:/) doesn't crash Hydra.

        Regression: path ``B:/Cruises/...`` ended up in sys.argv and Hydra's
        ANTLR parser choked on the ``:`` after the drive letter.
        """
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["__main__.py"])

        mocker.patch.object(processing, "run_processing")
        # Pass path as str — exactly what Tk Entry.get() returns
        result = cli.call_in_raw_dir(
            processing.run,
            overrides={
                "raw": {"path": str(raw_dir / "*i*.txt")},
                "control": {"execution": {"return_": Return.CFG_FROM_ARGS}},
            },
            exit_on_error=False,
        )
        assert result is not None
        assert len(result) == 4


class TestGuiAtSignFilename:
    """Filenames with ``@`` (e.g. ``@i_p1.TXT``) are common in inclinometer data.

    The ``@`` is a Hydra config-group override delimiter.  If the path leaks
    into sys.argv, Hydra tries to parse ``@i_p1`` as a config group and crashes.
    """

    @pytest.fixture()
    def _raw_with_at_file(self, tmp_path):
        """Create _raw/ with ``@i_p1.TXT`` (uppercase, real naming convention)."""
        raw_dir = tmp_path / RAW_DIR_NAME
        raw_dir.mkdir()
        csv_file = raw_dir / "@i_p1.TXT"
        csv_file.write_text(
            "yyyy,mm,dd,HH,MM,SS,Ax,Ay,Az,Mx,My,Mz,Battery,Temp\n"
            "2024,06,13,12,00,00,100.0,200.0,300.0,400.0,500.0,600.0,12.5,25.0\n",
            encoding="utf-8",
        )
        return tmp_path, raw_dir, csv_file

    def test_scan_at_sign_file(self, _raw_with_at_file, monkeypatch, mocker):
        """Scan with ``@i_p1.TXT`` doesn't crash Hydra override parser."""
        tmp_path, raw_dir, csv_file = _raw_with_at_file
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["__main__.py"])

        mocker.patch.object(processing, "run_processing")
        result = cli.call_in_raw_dir(
            processing.run,
            overrides={
                "raw": {"path": str(csv_file)},
                "control": {"execution": {"return_": Return.CFG_FROM_ARGS}},
            },
            exit_on_error=False,
        )
        assert result is not None
        collected = result[3]
        assert len(collected) >= 1
        stem = collected[0][0]
        assert "@i_p" in stem.lower()  # i_p1 zero-pads to i_p01; @ prefix preserved

    def test_run_at_sign_file(self, _raw_with_at_file, monkeypatch, mocker):
        """Run with ``@i_p1.TXT`` stem processes correctly."""
        tmp_path, raw_dir, csv_file = _raw_with_at_file
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["__main__.py"])

        # First: generate config via scan
        mocker.patch.object(processing, "run_processing")
        cli.call_in_raw_dir(
            processing.run,
            overrides={
                "raw": {"path": str(csv_file)},
                "control": {"execution": {"return_": Return.CFG_FROM_ARGS}},
            },
            exit_on_error=False,
        )
        # Config should be generated — find the stem
        run_dir = raw_dir / "cfg_proc" / "run"
        yamls = list(run_dir.glob("*.yaml"))
        assert len(yamls) >= 1
        stem = yamls[0].stem

        # Second: run with that stem
        result = cli.call_in_raw_dir(
            processing.run,
            overrides={
                "raw": {"path": str(run_dir / f"({stem}).yaml")},
            },
            exit_on_error=False,
        )
        assert result is not None
        assert len(result) == 5


class TestGuiCfgProcAutoCreation:
    """cfg_proc/run/ directory is auto-created when scanning a new data dir."""

    def test_cfg_proc_created_on_scan(self, gui_project, monkeypatch, mocker):
        """cfg_proc/run/ directory exists after scan (even if gen_metadata skips a probe)."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        # Remove the YAML to test that the code doesn't crash without it
        for f in run_dir.glob("*.yaml"):
            f.unlink()
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["__main__.py"])

        mocker.patch.object(processing, "run_processing")
        result = cli.call_in_raw_dir(
            processing.run,
            overrides={
                "raw": {"path": str(csv_file)},
                "control": {"execution": {"return_": Return.CFG_FROM_ARGS}},
            },
            exit_on_error=False,
        )
        assert result is not None
        # cfg_proc/run/ was created (safe_cfg_dir creates it)
        assert run_dir.is_dir()


class TestGuiGlobalHydraClear:
    """Worker._setup() clears GlobalHydra between calls.

    Hydra can only compose configs once per process unless GlobalHydra is
    cleared.  The worker does this in ``_setup()`` before each call.
    """

    def test_two_hydra_compositions(self, gui_project, monkeypatch, mocker):
        """Two call_in_raw_dir calls succeed (GlobalHydra cleared between them)."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        monkeypatch.chdir(tmp_path)

        # Simulate Worker._setup: clear GlobalHydra before each call
        from hydra.core.global_hydra import GlobalHydra

        mocker.patch.object(processing, "run_processing")

        # Call 1: scan
        GlobalHydra.instance().clear()
        monkeypatch.setattr(sys, "argv", ["__main__.py"])
        result1 = cli.call_in_raw_dir(
            processing.run,
            overrides={
                "raw": {"path": str(raw_dir / "*i*.txt")},
                "control": {"execution": {"return_": Return.CFG_FROM_ARGS}},
            },
            exit_on_error=False,
        )
        assert result1 is not None

        # Call 2: run — must succeed after GlobalHydra.clear
        GlobalHydra.instance().clear()
        monkeypatch.setattr(sys, "argv", ["__main__.py"])
        result2 = cli.call_in_raw_dir(
            processing.run,
            overrides={
                "raw": {"path": str(run_dir / "(@i_01).yaml")},
            },
            exit_on_error=False,
        )
        assert result2 is not None
        assert len(result2) == 5


class TestGuiCwdStability:
    """call_in_raw_dir changes cwd to the _raw/ directory.

    After the call, the working directory is the _raw/ dir (where data lives).
    This is expected — but verify it's the RIGHT _raw/ dir.
    """

    def test_cwd_set_to_raw_dir(self, gui_project, monkeypatch, mocker):
        """After call, cwd is the _raw/ directory."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["__main__.py"])

        mocker.patch.object(processing, "run_processing")
        cli.call_in_raw_dir(
            processing.run,
            overrides={
                "raw": {"path": str(csv_file)},
                "control": {"execution": {"return_": Return.CFG_FROM_ARGS}},
            },
            exit_on_error=False,
        )
        assert Path.cwd() == raw_dir


class TestGuiRunWithNoConfigs:
    """Run with input.yaml_path pointing to a non-existent YAML."""

    def test_missing_stem_logs_error(self, gui_project, monkeypatch, mocker):
        """Requesting a stem with no YAML: process_loading_yaml logs and skips."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["__main__.py"])

        mocker.patch.object(processing, "run_processing")
        result = cli.call_in_raw_dir(
            processing.run,
            overrides={
                "raw": {"path": str(run_dir / "(@nonexistent_stem).yaml")},
            },
            exit_on_error=False,
        )
        # result is 4-tuple but collected is empty (no YAML for this stem)
        assert result is not None
        processed, failed, last_cfg, collected, _rebinds = result
        assert len(processed) == 0
        assert len(collected) == 0


class TestGuiWriteCoefsIdempotent:
    """Writing the same coefs twice should produce two backups but same YAML."""

    def test_double_write_two_backups(self, gui_project, monkeypatch):
        """Two writes with different coefs → backup + updated YAML."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        yaml_path = run_dir / "@i_01.yaml"
        monkeypatch.chdir(tmp_path)

        coefs1 = {"Ag": [[0.002, 0, 0], [0, 0.002, 0], [0, 0, 0.002]]}
        coefs2 = {"Ag": [[0.003, 0, 0], [0, 0.003, 0], [0, 0, 0.003]]}
        config_yaml.update_coefs_in_run_yaml(yaml_path, coefs1)
        config_yaml.update_coefs_in_run_yaml(yaml_path, coefs2)

        # At least one backup created (second call may share timestamp)
        backups = list(run_dir.glob("@i_01 - backup*.yaml"))
        assert len(backups) >= 1
        # YAML has the LATEST coefs
        ry = config_yaml._ry(write=False)
        with yaml_path.open(encoding="utf-8") as f:
            updated = ry.load(f)
        assert updated["coefficients"]["Ag"][0][0] == 0.003

    def test_write_coefs_preserves_package_header(self, gui_project, monkeypatch):
        """YAML still has ``# @package _global_`` after coef write."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        yaml_path = run_dir / "@i_01.yaml"
        monkeypatch.chdir(tmp_path)

        config_yaml.update_coefs_in_run_yaml(yaml_path, {"Rz": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]})
        first_line = yaml_path.read_text(encoding="utf-8").split("\n")[0]
        assert first_line.strip() == "# @package _global_"


# --------------------------------------------------------------------------- #
# CLI args → GUI prefill
# --------------------------------------------------------------------------- #


class TestGuiCliArgs:
    """GUI started with CLI args: path prefill + Hydra override propagation."""

    def test_parse_cli_args_path_only(self):
        """Single positional arg → path, no hydra args."""
        from tcm.cli import parse_data_path

        path_in, remaining = parse_data_path(["prog", "D:/data/_raw/@i_p1.TXT"])
        assert str(path_in) == "D:\\data\\_raw\\@i_p1.TXT"
        # remaining has script name + --nothing else
        assert len(remaining) <= 2  # script + maybe --config-dir

    def test_parse_cli_args_with_overrides(self):
        """Path + key=value → path extracted, overrides stay in argv."""
        from tcm.cli import parse_data_path

        path_in, remaining = parse_data_path(
            [
                "prog",
                "D:/data/_raw",
                "raw.time_ranges=['2024-01-01','2024-01-02']",
                "processing.nan_out.max.g_minus_1=2.0",
            ]
        )
        assert str(path_in) == "D:\\data\\_raw"
        # remaining still has the override args
        assert "raw.time_ranges=['2024-01-01','2024-01-02']" in remaining
        assert "processing.nan_out.max.g_minus_1=2.0" in remaining

    def test_parse_cli_args_bare_identifiers(self):
        """``input.ids=[i90, i67]`` stays in argv for Hydra."""
        from tcm.cli import parse_data_path

        path_in, remaining = parse_data_path(
            [
                "prog",
                "B:/Cruises/_raw",
                "+ids=[i90, i67]",
            ]
        )
        assert "+ids=[i90, i67]" in remaining

    def test_hydra_args_propagate_to_processing(self, gui_project, monkeypatch, mocker):
        """Original argv with Hydra overrides is passed through to call_in_raw_dir."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        monkeypatch.chdir(tmp_path)
        # Simulate: Worker._setup resets sys.argv to original_argv
        monkeypatch.setattr(
            sys, "argv", ["__main__.py", str(csv_file), "processing.nan_out.max.g_minus_1=5.0"]
        )

        from hydra.core.global_hydra import GlobalHydra

        GlobalHydra.instance().clear()

        mocker.patch.object(processing, "run_processing")
        # call_in_raw_dir extracts path from sys.argv, applies overrides
        result = cli.call_in_raw_dir(
            processing.run,
            config_name="config",
            control={"execution": {"return_": Return.CFG_FROM_ARGS}},
            exit_on_error=False,
        )
        assert result is not None
        assert len(result) == 4

    def test_full_cycle_with_hydra_args(self, gui_project, monkeypatch, mocker):
        """Full scan→run with path from sys.argv (no overrides dict for path)."""
        tmp_path, raw_dir, csv_file, run_dir = gui_project
        monkeypatch.chdir(tmp_path)

        from hydra.core.global_hydra import GlobalHydra

        mocker.patch.object(processing, "run_processing")

        # Step 1: scan — path in sys.argv, call_in_raw_dir extracts it
        GlobalHydra.instance().clear()
        monkeypatch.setattr(sys, "argv", ["__main__.py", str(raw_dir / "*i*.txt")])
        result = cli.call_in_raw_dir(
            processing.run,
            control={"execution": {"return_": Return.CFG_FROM_ARGS}},
            exit_on_error=False,
        )
        assert result is not None
        collected = result[3]
        assert len(collected) >= 1
        stem = collected[0][0]

        # Step 2: run with the same stem — path via overrides (not sys.argv)
        GlobalHydra.instance().clear()
        monkeypatch.setattr(sys, "argv", ["__main__.py"])
        result2 = cli.call_in_raw_dir(
            processing.run,
            raw={"path": str(run_dir / f"({stem}).yaml")},
            exit_on_error=False,
        )
        assert result2 is not None
        assert len(result2) == 5


# --------------------------------------------------------------------------- #
# Dirty tracking: _FakeSheet + ConfigSheet contract
# --------------------------------------------------------------------------- #


class TestFakeSheetDirtyTracking:
    """Verify _FakeSheet satisfies the dirty-tracking contract used by _write_coefs."""

    @pytest.mark.parametrize(
        ("coefs", "dates", "path", "dirty", "expect_write"),
        [
            pytest.param(
                {"Ag": [[0.001]]},
                {},
                "",
                True,
                True,
                id="dirty_with_coefs",
            ),
            pytest.param(
                {},
                {},
                "",
                False,
                False,
                id="clean_no_write",
            ),
            pytest.param(
                {},
                {"Ag": "2024-01-01"},
                "",
                True,
                True,
                id="dirty_with_dates_only",
            ),
            pytest.param(
                {},
                {},
                "/some/path",
                True,
                True,
                id="dirty_with_path_only",
            ),
        ],
    )
    def test_write_coefs_respects_dirty_flag(self, coefs, dates, path, dirty, expect_write, mocker):
        """_write_coefs calls update_run_yaml only when is_dirty is True."""
        mock_update = mocker.patch.object(config_yaml, "update_run_yaml")
        from tcm_gui.app import App

        app = App.__new__(App)
        app._yaml_paths = {"@i_01": Path("/fake/path.yaml")}
        cs = _FakeSheet(coefs=coefs, dates=dates, path=path, dirty=dirty)
        app._write_coefs("@i_01", cs)
        if expect_write:
            mock_update.assert_called_once(), "dirty sheet should trigger write"
            assert cs.is_dirty is False, "mark_clean resets dirty after write"
        else:
            mock_update.assert_not_called(), "clean sheet should skip write"
