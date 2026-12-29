"""Browse dialog options: an empty filetypes filter must be omitted, not passed as None.

Regression: Tk's ``Open._fixoptions`` iterates ``filetypes`` unconditionally, so
``filetypes=None`` crashed every Browse click with ``TypeError: 'NoneType' object
is not iterable`` (the unrestricted search-path dialog passes no filter).
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from tcm import config, policy
from tcm_gui._browse_button import BrowseOverlay, search_files_title


@pytest.fixture(autouse=True)
def _headless(monkeypatch):
    monkeypatch.setattr("tcm_gui._browse_button._is_shift_pressed", lambda: True)
    monkeypatch.setattr("tcm_gui._browse_button._is_ctrl_pressed", lambda: False)


@pytest.fixture
def io_policy(monkeypatch):
    """Force the live I/O policy (``h5`` on/off) read by the title."""

    def _set(h5: bool) -> None:
        monkeypatch.setattr(policy, "io", lambda: policy.IOPolicy(request=config.UseH5.AUTO, available=h5))

    return _set


def _overlay(**kwargs) -> BrowseOverlay:
    """Files-only overlay (``dir_title=""``) over magic hosts."""
    return BrowseOverlay(MagicMock(), MagicMock(), lambda: "", dir_title="", **kwargs)


@pytest.mark.parametrize(
    ("h5", "must", "must_not"),
    [
        pytest.param(False, {"txt", "csv", "tsv"}, {"nc", "h5"}, id="h5_unavailable"),
        pytest.param(True, {"txt", "csv", "tsv", "nc", "h5"}, set(), id="h5_available"),
    ],
)
def test_search_files_title_follows_policy(io_policy, h5, must, must_not):
    io_policy(h5)
    exts = set(search_files_title().split("(*.")[1].split(")")[0].split("/"))
    assert must <= exts and not (must_not & exts), (
        f"title must follow policy h5={h5}: listed {sorted(exts)}, expected ⊇ {sorted(must)}, "
        f"∩ {sorted(must_not)} = ∅"
    )


def test_callable_files_title_resolved_at_pick(monkeypatch):
    captured: dict = {}
    monkeypatch.setattr("tkinter.filedialog.askopenfilenames", lambda **kw: captured.update(kw) or ())
    _overlay(files_title=lambda: "live title")._browse()
    assert captured["title"] == "live title", (
        f"callable title must be resolved at dialog-open time: {captured.get('title')!r}"
    )


def test_no_filetypes_omits_option(monkeypatch):
    captured: dict = {}
    monkeypatch.setattr("tkinter.filedialog.askopenfilenames", lambda **kw: captured.update(kw) or ())
    _overlay(filetypes=None)._browse()
    assert "filetypes" not in captured, f"Tk crashes on filetypes=None: {captured}"


def test_shift_selects_dir_defaults_to_files(monkeypatch):
    """``shift_selects_dir=True`` (coefs/search mapping): no Shift → files dialog, Shift → directory."""
    opened: list[str] = []
    monkeypatch.setattr("tkinter.filedialog.askopenfilenames", lambda **kw: opened.append("files") or ())
    monkeypatch.setattr("tkinter.filedialog.askdirectory", lambda **kw: opened.append("dirs") or "")
    ov = BrowseOverlay(MagicMock(), MagicMock(), lambda: "", dir_title="dirs", shift_selects_dir=True)
    monkeypatch.setattr("tcm_gui._browse_button._is_shift_pressed", lambda: False)
    ov._browse()
    assert opened == ["files"], f"no Shift must open the files dialog by default: {opened=}"
    monkeypatch.setattr("tcm_gui._browse_button._is_shift_pressed", lambda: True)
    ov._browse()
    assert opened == ["files", "dirs"], f"Shift held must switch to the directory dialog: {opened=}"


def test_filetypes_forwarded_when_given(monkeypatch):
    captured: dict = {}
    monkeypatch.setattr("tkinter.filedialog.askopenfilenames", lambda **kw: captured.update(kw) or ())
    filetypes = [("Data", "*.txt")]
    _overlay(filetypes=filetypes)._browse()
    assert captured["filetypes"] == filetypes
