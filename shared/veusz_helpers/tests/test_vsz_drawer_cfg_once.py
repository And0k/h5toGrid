"""Data-dir drawer-cfg overrides resolve by suffix priority and run exactly once.

Regression tests for the double-run bug: a ``vsz_drawer_cfg.py`` next to the stub used to be
executed once via ``exec_module_into_globals`` and again when ``vsz_drawer`` imported it.
The loader now resolves the override file first, executes it once under a registered alias,
and the drawer re-imports that alias from the ``sys.modules`` cache.
"""

import importlib
import sys

from veusz_helpers.common.vsz_loader import (
    import_file_module_once,
    local_drawer_cfg_name,
    resolve_local_drawer_cfg,
)


def test_resolve_prefers_prioritized_suffix(tmp_path):
    (tmp_path / "vsz_drawer_cfg.py").write_text("X = 1\n", encoding="utf-8")
    (tmp_path / "vsz_drawer_cfg@i76,77.py").write_text("X = 2\n", encoding="utf-8")
    suffix, path = resolve_local_drawer_cfg(tmp_path, ["@i76,77", ""])
    assert (suffix, path) == ("@i76,77", tmp_path / "vsz_drawer_cfg@i76,77.py")


def test_resolve_falls_back_to_bare(tmp_path):
    (tmp_path / "vsz_drawer_cfg.py").write_text("X = 1\n", encoding="utf-8")
    suffix, path = resolve_local_drawer_cfg(tmp_path, ["@i76,77", ""])
    assert (suffix, path) == ("", tmp_path / "vsz_drawer_cfg.py")


def test_resolve_none_without_override(tmp_path):
    assert resolve_local_drawer_cfg(tmp_path, ["@i76,77", ""]) is None


def test_local_alias_never_collides_with_shared():
    assert local_drawer_cfg_name("") != "vsz_drawer_cfg"
    assert local_drawer_cfg_name("@i76,77") == "_vsz_local_vsz_drawer_cfg_i76_77"


def test_evicted_module_reruns_top_level(tmp_path):
    """Drawer ``pg_*`` calls live at module top level: evicting the cache must re-execute them."""
    target = tmp_path / "fake_drawer.py"
    target.write_text("CALLS.append('draw')\n", encoding="utf-8")
    calls: list = []
    try:
        import_file_module_once(target, "fake_drawer", {"CALLS": calls})
        sys.modules.pop("fake_drawer", None)
        import_file_module_once(target, "fake_drawer", {"CALLS": calls})
        assert calls == ["draw", "draw"], f"top-level drawing calls ran {len(calls)} times instead of twice"
    finally:
        sys.modules.pop("fake_drawer", None)


def test_file_module_executes_once(tmp_path):
    target = tmp_path / "vsz_drawer_cfg.py"
    target.write_text("CALLS.append('run')\n", encoding="utf-8")
    calls: list = []
    try:
        first = import_file_module_once(target, "_vsz_local_test_once", {"CALLS": calls})
        second = import_file_module_once(target, "_vsz_local_test_once", {"CALLS": calls})
        assert first is second
        assert importlib.import_module("_vsz_local_test_once") is first
        assert calls == ["run"], f"override executed {len(calls)} times instead of once"
    finally:
        sys.modules.pop("_vsz_local_test_once", None)
