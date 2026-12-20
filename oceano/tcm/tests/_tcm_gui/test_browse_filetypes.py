"""Browse dialog options: an empty filetypes filter must be omitted, not passed as None.

Regression: Tk's ``Open._fixoptions`` iterates ``filetypes`` unconditionally, so
``filetypes=None`` crashed every Browse click with ``TypeError: 'NoneType' object
is not iterable`` (the unrestricted search-path dialog passes no filter).
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from tcm_gui._browse_button import BrowseOverlay


@pytest.fixture(autouse=True)
def _headless(monkeypatch):
    monkeypatch.setattr("tcm_gui._browse_button._is_shift_pressed", lambda: True)
    monkeypatch.setattr("tcm_gui._browse_button._is_ctrl_pressed", lambda: False)


def _overlay(**kwargs) -> BrowseOverlay:
    """Files-only overlay (``dir_title=""``) over magic hosts."""
    return BrowseOverlay(MagicMock(), MagicMock(), lambda: "", dir_title="", **kwargs)


def test_no_filetypes_omits_option(monkeypatch):
    captured: dict = {}
    monkeypatch.setattr("tkinter.filedialog.askopenfilenames", lambda **kw: captured.update(kw) or ())
    _overlay(filetypes=None)._browse()
    assert "filetypes" not in captured, f"Tk crashes on filetypes=None: {captured}"


def test_filetypes_forwarded_when_given(monkeypatch):
    captured: dict = {}
    monkeypatch.setattr("tkinter.filedialog.askopenfilenames", lambda **kw: captured.update(kw) or ())
    filetypes = [("Data", "*.txt")]
    _overlay(filetypes=filetypes)._browse()
    assert captured["filetypes"] == filetypes
