"""Ctrl-held full-mode hint in hover status (warning color).

Simplified → full is one-way via Ctrl (startup or a committed search/coefs
path). While simplified and Ctrl is held, the search-field / browse-button
hover status gains the ``full_mode.ctrl_hint`` suffix, rendered in the warning
color via ``{#warning}`` markup. A cancelled browse dialog commits nothing, so
it must not engage full mode.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml

import tcm_gui
from tcm_gui._i18n import STRINGS as _S

# NOTE: ``tcm_gui.app`` is imported lazily in ``_stub_app``, following the
# ``test_full_mode`` / ``test_gui_scan_run`` convention (App only inside test
# bodies, never at module scope).

_STR_DIR = Path(tcm_gui.__file__).parent


@pytest.mark.parametrize("fname", ["str.yaml", "str_ru.yaml"], ids=["en", "ru"])
def test_ctrl_hint_key_warning_colored(fname):
    """Both chrome string tables define the Ctrl hint in warning markup."""
    data = yaml.safe_load((_STR_DIR / fname).read_text(encoding="utf-8"))
    assert "full_mode.ctrl_hint" in data, f"{fname} misses full_mode.ctrl_hint"
    assert "{#warning}" in data["full_mode.ctrl_hint"], f"{fname}: hint is not warning-colored"


def _stub_app(**kw):
    from tcm_gui.app import App

    app = App.__new__(App)
    app._full_mode = kw.get("full_mode", False)
    app._path_hovering = kw.get("path_hovering", False)
    app._search_locked = kw.get("search_locked", False)
    app._path_field = SimpleNamespace(_path_status="base dirs", _shift_status="base files")
    app._set_status = MagicMock()
    return app


class TestWithCtrlHint:
    def test_appended_when_simplified_and_ctrl_held(self, monkeypatch):
        """Simplified mode + Ctrl → base status + warning hint."""
        import tcm_gui.app.status as _st

        monkeypatch.setattr(_st, "_is_ctrl_pressed", lambda: True)
        app = _stub_app()
        out = app._with_ctrl_hint("base dirs")
        assert out.startswith("base dirs"), f"base status lost: {out!r}"
        assert _S["full_mode.ctrl_hint"] in out, f"hint missing: {out!r}"

    def test_plain_when_ctrl_released(self, monkeypatch):
        """Ctrl released → hover status unchanged."""
        import tcm_gui.app.status as _st

        monkeypatch.setattr(_st, "_is_ctrl_pressed", lambda: False)
        assert _stub_app()._with_ctrl_hint("base dirs") == "base dirs"

    def test_plain_in_full_mode(self, monkeypatch):
        """Full mode → Ctrl does nothing, so no hint even when held."""
        import tcm_gui.app.status as _st

        monkeypatch.setattr(_st, "_is_ctrl_pressed", lambda: True)
        assert _stub_app(full_mode=True)._with_ctrl_hint("base dirs") == "base dirs"

    def test_mode_switch_repaints_hintless_browse_status(self):
        """A stale simplified-mode hint is repainted without the suffix."""
        from tcm_gui.app import App

        app = _stub_app(full_mode=True)
        app._browse_hovering = True
        app._browse_status_text = "browse hint"
        app._with_ctrl_hint = App._with_ctrl_hint.__get__(app)

        App._refresh_status_after_mode_switch(app)

        app._set_status.assert_called_once_with("browse hint")

    def test_mode_switch_strips_stale_hint_without_hover(self):
        """No live hover: strip the suffix from the last applied label text."""
        from tcm_gui.app import App

        app = _stub_app(full_mode=True)
        app._status_last_text = f"base dirs {_S['full_mode.ctrl_hint']}"

        App._refresh_status_after_mode_switch(app)

        app._set_status.assert_called_once_with("base dirs")


class TestHoverPublish:
    def test_browse_hover_appends_hint(self, monkeypatch):
        """Browse-button hover while Ctrl held shows hinted status."""
        import tcm_gui.app.status as _st

        monkeypatch.setattr(_st, "_is_ctrl_pressed", lambda: True)
        app = _stub_app()
        app._on_browse_status("browse hint")
        (text,), _ = app._set_status.call_args
        assert text.startswith("browse hint"), f"browse hint lost: {text!r}"
        assert _S["full_mode.ctrl_hint"] in text, f"ctrl hint missing: {text!r}"

    def test_button_leave_restores_hinted_field_status(self, monkeypatch):
        """Button leave with pointer on the field restores the composed field status."""
        import tcm_gui.app.status as _st

        monkeypatch.setattr(_st, "_is_ctrl_pressed", lambda: True)
        monkeypatch.setattr(_st, "_is_shift_pressed", lambda: False)
        app = _stub_app(path_hovering=True)
        app._on_browse_status("")
        (text,), _ = app._set_status.call_args
        assert _S["full_mode.ctrl_hint"] in text, f"ctrl hint missing: {text!r}"

    def test_top_ctrl_republishes_only_while_hovering(self, monkeypatch):
        """Ctrl toggle re-composes the field status; ignored off-field."""
        import tcm_gui.app.status as _st

        monkeypatch.setattr(_st, "_is_ctrl_pressed", lambda: True)
        monkeypatch.setattr(_st, "_is_shift_pressed", lambda: False)
        hovering = _stub_app(path_hovering=True)
        hovering._on_top_ctrl(True)
        (text,), _ = hovering._set_status.call_args
        assert "base dirs" in text and _S["full_mode.ctrl_hint"] in text, f"bad recompose: {text!r}"
        away = _stub_app(path_hovering=False)
        away._on_top_ctrl(True)
        away._set_status.assert_not_called()

    def test_top_shift_keeps_ctrl_hint(self, monkeypatch):
        """Shift toggle while Ctrl held keeps the warning suffix on the files base."""
        import tcm_gui.app.status as _st

        monkeypatch.setattr(_st, "_is_ctrl_pressed", lambda: True)
        app = _stub_app(path_hovering=True)
        app._on_top_shift(True)
        (text,), _ = app._set_status.call_args
        assert text.startswith("base files"), f"files base lost: {text!r}"
        assert _S["full_mode.ctrl_hint"] in text, f"ctrl hint missing: {text!r}"


class TestPathHintsMuted:
    """Path-area hints are moot while the search path is locked (scan/Run)."""

    @pytest.mark.parametrize("locked", [True, False], ids=["locked", "unlocked"])
    def test_browse_hover_publishes_only_when_unlocked(self, locked):
        app = _stub_app(search_locked=locked)
        app._on_browse_status("browse hint")
        assert app._set_status.called is not locked, (
            f"browse hint publish must be muted by the search lock ({locked=})"
        )

    @pytest.mark.parametrize("method", ["_on_top_ctrl", "_on_top_shift"], ids=["ctrl", "shift"])
    def test_shift_ctrl_republish_muted(self, method):
        app = _stub_app(path_hovering=True, search_locked=True)
        getattr(app, method)(True)
        app._set_status.assert_not_called()

    def test_path_hover_in_muted(self):
        from tcm_gui.app import App

        app = _stub_app(search_locked=True)
        app._cancel_dwell = MagicMock()
        app._arm_dwell = MagicMock()
        App._on_path_hover_in(app)
        app._set_status.assert_not_called()
        app._arm_dwell.assert_not_called()

    @pytest.mark.parametrize(("locked", "expected"), [(True, 0), (False, 1)], ids=["locked", "unlocked"])
    def test_chrome_hover_path_lbl_respects_lock(self, locked, expected):
        from tcm_gui.app import App
        from tcm_gui.const import set_widget_meta, widget_meta

        app = _stub_app(search_locked=locked)
        app._path_lbl = w = object()
        app._dwell_widget = None
        app._cancel_dwell = MagicMock()
        app._arm_dwell = MagicMock()
        set_widget_meta(w, status="hint")
        try:
            App._on_chrome_hover(app, SimpleNamespace(widget=w))
        finally:
            widget_meta.pop(w, None)
        assert app._set_status.call_count == expected, (
            f"path caption hover must publish only when unlocked ({locked=})"
        )


class TestFullModeCommit:
    def test_switch_repaints_status(self):
        """The mode switch repaints the label so no simplified hint stays."""
        from tcm_gui.app import App

        app = App.__new__(App)
        app._full_mode = False
        app.rt = SimpleNamespace(full_mode=False)
        app._set_cfg_ui_disabled = MagicMock()
        app._refresh_status_after_mode_switch = MagicMock()

        App._switch_to_full_mode(app)

        assert app._full_mode is True and app.rt.full_mode is True
        app._refresh_status_after_mode_switch.assert_called_once()

    def test_held_argument_overrides_live_probe(self, monkeypatch):
        """A browse pick uses its click-time flag, not the post-dialog keyboard."""
        import tcm_gui._browse_button as _bb
        from tcm_gui.app import App

        monkeypatch.setattr(_bb, "_is_ctrl_pressed", lambda: True)
        app = App.__new__(App)
        app._full_mode = False
        app._switch_to_full_mode = MagicMock()

        assert App._maybe_switch_to_full_mode(app, held=False) is False
        app._switch_to_full_mode.assert_not_called()

        assert App._maybe_switch_to_full_mode(app, held=True) is True
        app._switch_to_full_mode.assert_called_once()

    def test_coefs_commit_switches_and_reloads_full(self, monkeypatch):
        """A confirmed coefs path is the commit point that engages full mode."""
        import tcm_gui._browse_button as _bb
        import tcm_gui.app.pages as _pages
        from tcm_gui.app import App

        monkeypatch.setattr(_bb, "_is_ctrl_pressed", lambda: True)
        monkeypatch.setattr(_pages.incl_calc.coefs, "get_coefs", lambda *_a, **_k: {})
        app = App.__new__(App)
        app._full_mode = False
        app._switch_to_full_mode = lambda: setattr(app, "_full_mode", True)
        app._maybe_switch_to_full_mode = App._maybe_switch_to_full_mode.__get__(app)
        cs = SimpleNamespace(_cfg={}, load=MagicMock())
        app._pages = {"i90": cs}

        App._set_coefs_and_reload(app, "i90", "C:/coefs")

        assert app._full_mode is True
        cs.load.assert_called_once()
        assert cs.load.call_args.kwargs["full"] is True


class TestOverlayCtrlPoll:
    def test_ctrl_transition_fires_callback_and_republishes(self, monkeypatch):
        """80 ms poll: Ctrl press fires on_ctrl + re-publishes the hovered hint."""
        from tcm_gui import _browse_button as _bb

        monkeypatch.setattr(_bb, "_is_shift_pressed", lambda: False)
        monkeypatch.setattr(_bb, "_is_ctrl_pressed", lambda: True)
        ov = _bb.BrowseOverlay.__new__(_bb.BrowseOverlay)
        ov._button = MagicMock()
        ov._host = MagicMock()
        ov._files_only = False
        ov._last_is_file = False
        ov._last_ctrl = False
        ov._hovered = True
        ov._on_shift = None
        ov._on_ctrl = MagicMock()
        ov._on_status = MagicMock()
        ov._resolve_hint = lambda: "hint"
        ov._update_icon()
        ov._on_ctrl.assert_called_once_with(True)
        ov._on_status.assert_called_once_with("hint")
        # Steady state — no repeat fire.
        ov._on_ctrl.reset_mock()
        ov._on_status.reset_mock()
        ov._update_icon()
        ov._on_ctrl.assert_not_called()
        ov._on_status.assert_not_called()
