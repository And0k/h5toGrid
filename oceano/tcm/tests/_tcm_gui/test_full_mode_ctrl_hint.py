"""Ctrl-held full-mode hint in hover status (warning color).

Simplified → full is one-way via Ctrl (startup, search-path commit, browse
click). While simplified and Ctrl is held, the search-field / browse-button
hover status gains the ``full_mode.ctrl_hint`` suffix, rendered in the warning
color via ``{#warning}`` markup.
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
