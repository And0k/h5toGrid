"""Post-Run reload composition and tab guards without requiring Tk."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tcm_gui.app import reload
from tcm_gui.results import DeviceMeta


class _ReloadSheet:
    """Minimal ConfigSheet stand-in capturing reload arguments."""

    def __init__(self, cfg: dict, *, dirty: bool = False, metadata_dirty: bool = False):
        self._cfg = cfg
        self.is_dirty = dirty
        self._metadata_dirty = metadata_dirty
        self.loaded = None

    def is_metadata_dirty(self) -> bool:
        return self._metadata_dirty

    def load(self, cfg: dict, **kwargs) -> None:
        self.loaded = (cfg, kwargs)


def _reload_app(yaml_paths: dict, *, full_mode: bool = False) -> SimpleNamespace:
    """App stand-in with only the attributes used by reload helpers."""
    return SimpleNamespace(
        _yaml_paths=yaml_paths,
        _full_mode=full_mode,
        _pages={},
        _load_device_meta=lambda: DeviceMeta(),
    )


def test_rebind_moves_tab_to_normal_yaml(tmp_path):
    """A calibration rebind moves every keyed tab map to the normal YAML."""
    old = "@i64"
    normal = tmp_path / "251204_1817@i64.yaml"
    normal.write_text("input:\n  path: data/@i_064.TXT\n", encoding="utf-8")
    frame = object()
    sheet = _ReloadSheet({"input": {}})
    sheet._page_stem = old

    class _Rail:
        renamed = None

        def rename_tab(self, before, after):
            self.renamed = (before, after)

    app = SimpleNamespace(
        _yaml_paths={old: tmp_path / f"{old}.yaml"},
        _tab_of={old: frame},
        _pages={old: sheet},
        _disabled_tabs={old},
        _current=old,
        _rail=_Rail(),
        _full_mode=False,
        _load_device_meta=lambda: DeviceMeta(),
    )

    reload.reload_tabs_after_run(app, [], {old: str(normal)})

    assert normal.stem in app._tab_of and old not in app._tab_of, "page/frame key not rebound"
    assert normal.stem in app._pages and old not in app._pages, "sheet key not rebound"
    assert app._yaml_paths[normal.stem] == normal and old not in app._yaml_paths, "yaml path not rebound"
    assert app._disabled_tabs == {normal.stem}, "muted set not remapped"
    assert app._current == normal.stem, "current selection not rebound"
    assert app._rail.renamed == (old, normal.stem), "rail label not renamed"
    assert sheet._page_stem == normal.stem and sheet._cfg["_page_stem"] == normal.stem, (
        "sheet page stem not rebound"
    )


def test_reload_processed_clean_tab(tmp_path):
    """A clean processed tab rebuilds from disk with consumed calib removed."""
    stem = "@i_01"
    yaml_path = tmp_path / f"{stem}.yaml"
    yaml_path.write_text(
        "# @package _global_\n"
        "raw:\n"
        "    path: 'data/@i_01.txt'\n"
        "coefficients:\n"
        "    Rz: [[1,0,0],[0,1,0],[0,0,1]]\n"
        "    dates:\n"
        "      date: '2024-06-13T12:00:05'\n",
        encoding="utf-8",
    )
    prev_cfg = {
        "raw": {"path": "data/@i_01.txt"},
        "coefficients": {
            "Rz": "old",
            "corrections": {"zeroing": {"g0xyz": [1.0, 2.0, 3.0]}},
        },
        "processing": {"nan_out": {"max": {"M": 5.0}}},
        "_page_stem": stem,
    }
    sheet = _ReloadSheet(prev_cfg)
    app = _reload_app({stem: yaml_path})
    test_description = "Post-Run reload applies stamped YAML and clears consumed triggers"

    assert reload.reload_tab_after_run(app, stem, sheet, {"i01"}) is True
    assert sheet.loaded is not None, f"{test_description}: clean processed tab did not reload"
    merged, kwargs = sheet.loaded
    assert "corrections" not in merged["coefficients"], (
        f"{test_description}: consumed calib survived reload, got "
        f"{merged['coefficients'].get('corrections')!r}"
    )
    assert "processing" not in merged, (
        f"{test_description}: key deleted on disk must disappear, got {merged.get('processing')!r}"
    )
    # The loader may hand the stamp back as datetime or ISO text; compare the moment.
    assert str(merged["coefficients"]["dates"]["date"]).replace(" ", "T") == (
        "2024-06-13T12:00:05"
    ), f"{test_description}: stamped date lost, got {merged['coefficients']!r}"
    assert kwargs["metadata"] is None and kwargs["metadata_path"] is None, (
        f"{test_description}: reload must omit unavailable metadata, got {kwargs!r}"
    )
    assert kwargs["preserve_plot"] is True, (
        f"{test_description}: reload must preserve the plot bitmap/viewport, got {kwargs!r}"
    )
    assert "sync_status" not in kwargs, (
        f"{test_description}: post-run sync status must not be reused, got {kwargs!r}"
    )


@pytest.mark.parametrize(
    ("dirty", "metadata_dirty", "processed", "test_description"),
    [
        pytest.param(
            True,
            False,
            {"i01"},
            "In-flight config edits are preserved instead of being overwritten",
            id="dirty-config",
        ),
        pytest.param(
            False,
            True,
            {"i01"},
            "In-flight metadata edits are preserved instead of being overwritten",
            id="dirty-metadata",
        ),
        pytest.param(
            False,
            False,
            {"i02"},
            "Failed or unprocessed probes retain their pre-Run sheet",
            id="unprocessed-probe",
        ),
    ],
)
def test_reload_skips_guarded_tabs(tmp_path, dirty, metadata_dirty, processed, test_description):
    """Dirty and unprocessed tabs are left untouched after Run."""
    stem = "@i_01"
    yaml_path = tmp_path / f"{stem}.yaml"
    yaml_path.write_text("# @package _global_\ninput:\n  path: 'data/@i_01.txt'\n", encoding="utf-8")
    sheet = _ReloadSheet({"raw": {}}, dirty=dirty, metadata_dirty=metadata_dirty)
    app = _reload_app({stem: yaml_path})

    assert reload.reload_tab_after_run(app, stem, sheet, processed) is False
    assert sheet.loaded is None, f"{test_description}: guarded tab was reloaded"
