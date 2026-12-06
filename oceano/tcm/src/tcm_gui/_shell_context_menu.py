"""Windows Shell context menu for a single file (system menu).

Provides :func:`show_file_context_menu` — the OS-native right-click menu for a
file/directory, invoked through ``IContextMenu`` (pywin32).  No hand-rolled
menu items: Shell owns the entries and executes the chosen command.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Any

from utils import log_init

_lf = log_init.LoggingStyleAdapter(__name__)

# Optional Win32 stack — the GUI runs on Windows, but tests/import may happen
# without it.  Names stay module globals so tests can monkeypatch them.
try:
    import pythoncom
    import win32con
    import win32gui
    from win32com.shell import shell, shellcon

    _WIN32_AVAILABLE = True
except Exception:  # pragma: no cover - non-Windows import path
    pythoncom = win32con = win32gui = shell = shellcon = None  # type: ignore[assignment]
    _WIN32_AVAILABLE = False


def _to_path(value: Any) -> str:
    """Accept a filesystem path or a ``file:`` URI and return an absolute path."""
    text = os.fspath(value) if not isinstance(value, str) else value
    if isinstance(text, str) and text.lower().startswith("file:"):
        from urllib.parse import urlsplit

        parts = urlsplit(text.split("#", 1)[0])
        if parts.netloc:
            text = rf"\\{parts.netloc}{urllib.request.url2pathname(parts.path)}"
        else:
            text = urllib.request.url2pathname(parts.path)
    return os.path.abspath(text)


def show_file_context_menu(path, x: int, y: int, parent) -> None:
    """Show the Windows Shell context menu for *path* at screen coords.

    *parent* is any Tk widget; its toplevel supplies the owner HWND.  No-op
    off Windows or without the pywin32 stack.
    """
    if os.name != "nt" or not _WIN32_AVAILABLE or parent is None:
        return
    target = _to_path(path)
    try:
        hwnd = parent.winfo_toplevel().winfo_id()
    except Exception:
        return

    pythoncom.CoInitialize()
    desktop = folder = context_menu = None
    hmenu = None
    try:
        desktop = shell.SHGetDesktopFolder()
        _, pidl, _ = desktop.ParseDisplayName(hwnd, None, target)

        folder = desktop
        while len(pidl) > 1:
            folder = folder.BindToObject([pidl.pop(0)], None, shell.IID_IShellFolder)

        _, context_menu = folder.GetUIObjectOf(hwnd, [pidl], shell.IID_IContextMenu, 0)

        hmenu = win32gui.CreatePopupMenu()
        id_cmd_first = 1
        context_menu.QueryContextMenu(hmenu, 0, id_cmd_first, 0x7FFF, shellcon.CMF_NORMAL)

        flags = win32con.TPM_LEFTALIGN | win32con.TPM_RIGHTBUTTON | win32con.TPM_RETURNCMD
        selected = win32gui.TrackPopupMenu(hmenu, flags, int(x), int(y), 0, hwnd, None)
        if selected:
            context_menu.InvokeCommand(
                (
                    0,
                    hwnd,
                    selected - id_cmd_first,
                    None,
                    None,
                    win32con.SW_SHOWNORMAL,
                    0,
                    0,
                )
            )
    except Exception:
        _lf.exception("Shell context menu failed for {}", target)
    finally:
        if hmenu is not None:
            try:
                win32gui.DestroyMenu(hmenu)
            except Exception:
                pass
        context_menu = folder = desktop = None
        try:
            pythoncom.CoUninitialize()
        except Exception:
            pass
