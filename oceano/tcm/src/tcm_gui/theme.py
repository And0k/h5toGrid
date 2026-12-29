"""Mutable runtime theme state for tcm_gui.

Color globals, :data:`THEME`, :data:`TAG_COLORS`, :data:`widget_meta`,
:data:`STR`, and the functions that manage them
(:func:`apply_theme_defaults`, :func:`set_widget_meta`, :func:`get_widget_meta`).

All color values are **mutable** — updated at startup by
:func:`apply_theme_defaults` for dark/light mode.  Immutable user settings
(:data:`UI_SCALE`, :data:`FONT_SCALE`, :data:`TTK_THEME`, :data:`COLOR_MODE`)
live in :mod:`tcm_gui.const`.
"""

import ctypes
import operator
import sys
import tkinter as tk
from collections.abc import Mapping
from contextlib import suppress
from tkinter import ttk

from utils import log_init

from tcm_gui.const import COLOR_MODE, UI_SCALE

_lf = log_init.LoggingStyleAdapter(__name__)

# ── single source for transparent (same as widget bg) ─────────────────────
_TRANSPARENT: str = ""  # Tk ``background=""`` → inherit widget bg

# ── foreground colors ────────────────────────────────────────────────────────
# Mutable — all updated by apply_theme_defaults() for dark/light mode.

CELL_DEFAULT_VAL_FG: str = "#0055CC"  # cell value == config default
NODE_DEFAULT_VALS_FG: str = "#0055CC"  # header text + node label when subtree at default
LINK_FG: str = "#0066CC"  # markdown links (MarkdownLabel) + doc-tree leaves
DONE_FG: str = "#2E7D32"  # completed stages — readable green on light bg
LINK_SEL_FG: str = "#FFFFFF"  # link text during selection (light)
CODE_FG: str = "#465E5A"  # inline code text (MarkdownLabel)
CODE_BG: str = _TRANSPARENT  # inline code background — transparent, same as widget
CODE_SEL_FG: str = _TRANSPARENT  # inline code selection fg — same as widget
CODE_SEL_BG: str = _TRANSPARENT  # inline code selection bg — same as widget
FG_DEFAULT: str = "#000000"  # normal (non-default) text color
FUNC_COLOR: str = "#0070A0"  # function name in log bridge
INVALID_FG: str = "#CC0000"  # cell value failed validation (e.g. path not found)
# ── background fallbacks (when ttk.Style().lookup returns None) ──────────────
# Mutable — updated by apply_theme_defaults() for dark/light mode.
FRAME_BG_FALLBACK: str = "#F0F0F0"  # TFrame background fallback
ENTRY_BG_FALLBACK: str = "#FFFFFF"  # TEntry fieldbackground fallback
CELL_NON_DATA_BG: str = "#E8E8E8"  # subtle gray for read-only cells
META_TREE_BG: str = "#ECEBDD"  # metadata tree column tint — greenish-brown (light)
CONFIG_TREE_BG: str = "#E8E7F0"  # non-metadata config tree column tint — cool lavender (light)
STAGE_CURRENT_BG: str = "#D3E3FD"  # active stage row — tksheet header_selected_cells_bg (light)
# Detected theme — set by :func:`apply_theme_defaults`, read by widget modules
# to choose tksheet theme, configure ttk.Style, etc.
THEME: str = "light"
# ── log level → ScrolledText tag colors ──────────────────────────────────────
# Mutable — updated by apply_theme_defaults() for dark/light mode.
TAG_COLORS: dict[str, str] = {
    "debug": "#808080",
    "info": "#1a1a1a",
    "warning": "#CC7000",
    "error": "#CC0000",
    "critical": "#CC0000",
}
# Stage prefix colors by hierarchy level (1=probe/Done, 2=stage, 3=sublevel).
STAGE_COLORS: dict[int, str] = {1: "#2E7D32", 2: "#388E3C", 3: "#43A047"}


# Dark/light palettes — single source, transparent code bg via ``_TRANSPARENT``.
_DARK: dict[str, str] = {
    "FUNC_COLOR": "#5CB8D6",
    "CELL_DEFAULT_VAL_FG": "#4DA6FF",  # | old: #808080
    "NODE_DEFAULT_VALS_FG": "#4DA6FF",
    "LINK_FG": "#66AAFF",
    "DONE_FG": "#81C784",
    "LINK_SEL_FG": "#FFFFFF",
    "CODE_FG": "#6FB3B2",
    "CODE_BG": _TRANSPARENT,
    "CODE_SEL_FG": _TRANSPARENT,
    "CODE_SEL_BG": _TRANSPARENT,
    "FG_DEFAULT": "#D4D4D4",
    "INVALID_FG": "#FF6B6B",
    "FRAME_BG_FALLBACK": "#2D2D2D",
    "ENTRY_BG_FALLBACK": "#1E1E1E",
    "CELL_NON_DATA_BG": "#383838",
    "META_TREE_BG": "#3E3D31",
    "CONFIG_TREE_BG": "#373640",
    "STAGE_CURRENT_BG": "#4B4B4B",
    "THEME": "dark",
    "debug": "#707070",
    "info": "#D4D4D4",
    "warning": "#FFB84D",
    "error": "#FF6B6B",
    "critical": "#FF6B6B",
    "STAGE_COLORS": {1: "#81C784", 2: "#A5D6A7", 3: "#C8E6C9"},
}
_LIGHT: dict[str, str] = {
    "FUNC_COLOR": "#0070A0",
    "CELL_DEFAULT_VAL_FG": "#0055CC",  # | old: #999999
    "NODE_DEFAULT_VALS_FG": "#0055CC",
    "LINK_FG": "#0066CC",
    "DONE_FG": "#2E7D32",
    "LINK_SEL_FG": "#FFFFFF",
    "CODE_FG": "#465E5A",
    "CODE_BG": _TRANSPARENT,
    "CODE_SEL_FG": _TRANSPARENT,
    "CODE_SEL_BG": _TRANSPARENT,
    "FG_DEFAULT": "#000000",
    "INVALID_FG": "#CC0000",
    "FRAME_BG_FALLBACK": "#F0F0F0",
    "ENTRY_BG_FALLBACK": "#FFFFFF",
    "CELL_NON_DATA_BG": "#E8E8E8",
    "META_TREE_BG": "#ECEBDD",
    "CONFIG_TREE_BG": "#E8E7F0",
    "STAGE_CURRENT_BG": "#D3E3FD",
    "THEME": "light",
    "debug": "#808080",
    "info": "#1a1a1a",
    "warning": "#CC7000",
    "error": "#CC0000",
    "critical": "#CC0000",
    "STAGE_COLORS": {1: "#2E7D32", 2: "#388E3C", 3: "#43A047"},
}

# Global keys = uppercase palette entries (TAG_COLORS are lowercase) — DRY.
_GLOBAL_KEYS = tuple(k for k in _LIGHT if k.isupper() and k != "STAGE_COLORS")


def palette(mode: str | None = None) -> Mapping[str, str]:
    """tcm_gui colour palette for *mode* (default :data:`THEME`) — the source globals copy."""
    return _DARK if (mode or THEME) == "dark" else _LIGHT


# ── theme detection ─────────────────────────────────────────────────────────


def _detect_windows_theme() -> str:
    """Read the Windows ``AppsUseLightTheme`` registry value.

    Returns ``"dark"`` or ``"light"``.  Falls back to ``"light"`` on
    non-Windows platforms or when the key is absent.
    """
    if sys.platform != "win32":
        return "light"
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
        ) as key:
            val, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
            return "light" if val else "dark"
    except (OSError, FileNotFoundError):
        return "light"


def _apply_ttk_dark(root: tk.Tk) -> None:
    """Switch to ``clam`` and configure dark-mode colors.

    Called by :func:`apply_theme_defaults` when the detected theme is ``"dark"``.
    Dark mode forces ``clam`` regardless of :data:`TTK_THEME` policy — native
    Windows themes (``vista``, ``xpnative``) ignore ``ttk.Style().configure()``
    for visual rendering.

    Also sets the root window background so that ``root.cget("background")``
    returns the dark frame color (used by some widgets as implicit parent bg).
    """
    style = ttk.Style()
    style.theme_use("clam")
    bg, fg, entry_bg, non_data = FRAME_BG_FALLBACK, FG_DEFAULT, ENTRY_BG_FALLBACK, CELL_NON_DATA_BG
    # TFrame / TLabel — container-level widgets.
    style.configure(".", background=bg, foreground=fg)
    # TButton — slightly lighter bg for contrast.
    style.configure("TButton", background=non_data, foreground=fg)
    style.map(
        "TButton",
        background=[("active", bg), ("pressed", bg)],
        foreground=[("disabled", "#808080")],
    )
    # TCheckbutton (debug-mode toggle) — keep label bg/fg in sync with TButton
    # so hover does not leave light text on a light active background.
    style.configure("TCheckbutton", background=non_data, foreground=fg)
    style.map(
        "TCheckbutton",
        background=[("active", bg), ("pressed", bg)],
        foreground=[("disabled", "#808080")],
    )
    # TNotebook + tabs.
    style.configure("TNotebook", background=bg)
    style.configure(
        "TNotebook.Tab",
        background=non_data,
        foreground=fg,
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", bg)],
        foreground=[("selected", fg)],
    )
    # TEntry — input field.
    style.configure("TEntry", fieldbackground=entry_bg, foreground=fg, insertcolor=fg)
    style.map("TEntry", fieldbackground=[("focus", entry_bg)])
    # TProgressbar — trough and bar.
    style.configure("TProgressbar", troughcolor=bg, background=non_data)
    # Scrollbar — shared style for log ScrolledText replacement and tksheet.
    # tksheet uses scrollbar_theme_inheritance="default" so its scrollbars
    # inherit the same ttk theme as App.Vertical.TScrollbar.
    style.configure(
        "App.Vertical.TScrollbar",
        troughcolor=bg,
        background=non_data,
        arrowcolor="#808080",
        bordercolor=bg,
        lightcolor=bg,
        darkcolor=bg,
    )
    style.map(
        "App.Vertical.TScrollbar",
        background=[("pressed", fg), ("active", non_data)],
        arrowcolor=[("pressed", fg), ("active", "#a0a0a0")],
    )
    # Root window bg — used by tk.Frame/Label as implicit parent color.
    root.configure(bg=bg)
    _lf.debug("ttk.Style switched to 'clam' for dark mode: bg={}, fg={}, entry_bg={}", bg, fg, entry_bg)


def _opt_into_dark_titlebar(root: tk.Tk) -> None:
    """Tell Windows DWM to honor the system dark/light theme for the title bar.

    ``DWMWA_USE_IMMERSIVE_DARK_MODE = 20`` does **not** force dark — it means
    "this window supports dark mode; follow the system setting".  On a light
    system the title bar stays light; on a dark system it becomes dark.

    Requires Windows 11 build 22000+.  On older Windows or non-Win32 platforms
    this is a silent no-op.

    Tk's ``winfo_id()`` returns a **child** HWND (the internal Tk widget window),
    not the actual top-level frame that DWM renders.  ``GetAncestor(GA_ROOT)``
    walks up to the real toplevel HWND that DWM controls.
    """
    if sys.platform != "win32":
        return
    with suppress(OSError, ValueError):
        root.update_idletasks()
        tk_hwnd = root.winfo_id()
        if not tk_hwnd:
            return
        # Walk up to the real toplevel HWND — winfo_id() is a child widget.
        user32 = ctypes.WinDLL("user32")
        user32.GetAncestor.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        user32.GetAncestor.restype = ctypes.c_void_p
        GA_ROOT = 2
        hwnd = user32.GetAncestor(tk_hwnd, GA_ROOT) or tk_hwnd
        # Set DWMWA_USE_IMMERSIVE_DARK_MODE = TRUE on the real HWND.
        dwm = ctypes.WinDLL("dwmapi")
        dwm.DwmSetWindowAttribute.argtypes = [
            ctypes.c_void_p,  # HWND
            ctypes.c_uint,  # DWMWINDOWATTRIBUTE
            ctypes.c_void_p,  # LPCVOID
            ctypes.c_uint,  # cbAttribute
        ]
        dwm.DwmSetWindowAttribute.restype = ctypes.c_long  # HRESULT
        value = ctypes.c_int(1)
        hr = dwm.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(value), ctypes.sizeof(value))
        _lf.debug(
            "DwmSetWindowAttribute(HWND={:#x}, DWMWA_USE_IMMERSIVE_DARK_MODE=TRUE) → HRESULT={:#010x}",
            hwnd,
            hr & 0xFFFFFFFF,
        )


def apply_theme_defaults(root: tk.Tk) -> str:
    """Apply dark/light color palette to all color globals.

    When :data:`COLOR_MODE` is ``"auto"``, reads the Windows
    ``AppsUseLightTheme`` registry key.  When ``"light"`` or ``"dark"``,
    uses that value directly (no OS detection).

    Call once after :func:`configure_ui` — before any widget uses
    :data:`FUNC_COLOR`, :data:`TAG_COLORS`, or the background fallbacks.
    Mutates the module-level dicts and globals in place so all importers
    see the updated values.  Also configures ``ttk.Style`` for dark mode
    so that ``resolved_frame_bg()`` and ``resolved_entry_bg()`` return
    dark colors, and all ttk widgets render with dark backgrounds.

    :returns: ``"dark"`` or ``"light"``.
    """
    theme = _detect_windows_theme() if COLOR_MODE == "auto" else COLOR_MODE
    colors = palette(theme)
    # Update module-level globals.
    import sys as _sys

    _self = _sys.modules[__name__]
    for key in _GLOBAL_KEYS:
        setattr(_self, key, colors[key])
    # Update TAG_COLORS dict.
    TAG_COLORS.update((k, colors[k]) for k in ("debug", "info", "warning", "error", "critical"))
    STAGE_COLORS.update((int(k), v) for k, v in colors["STAGE_COLORS"].items())
    if theme == "dark":
        _apply_ttk_dark(root)
    # Opt into dark title bar unconditionally — DWMWA_USE_IMMERSIVE_DARK_MODE
    # means "honor system dark mode", not "force dark".  On a light system
    # this produces a light title bar; on a dark system, a dark one.
    _opt_into_dark_titlebar(root)
    _lf.debug(
        "Theme detected: {} → FUNC_COLOR={}, FRAME_BG_FALLBACK={}, ENTRY_BG_FALLBACK={}",
        theme,
        FUNC_COLOR,
        FRAME_BG_FALLBACK,
        ENTRY_BG_FALLBACK,
    )
    return theme


# ── Tk color helpers ────────────────────────────────────────────────────────


def tk_color_to_rgb(widget, color: str) -> tuple[int, int, int]:
    """Any Tk color spec → 8-bit RGB via the display's pixel mapping."""
    r, g, b = widget.winfo_rgb(color)
    return r >> 8, g >> 8, b >> 8


def tk_color_to_hex(widget, color: str) -> str:
    """Convert any Tk color spec to hex — tksheet rejects system names like 'SystemButtonFace'."""
    try:
        return "#{:02x}{:02x}{:02x}".format(*tk_color_to_rgb(widget, color))
    except tk.TclError:
        return color


# ── resolved theme colors (call after Tk root exists) ───────────────────────


def resolved_frame_bg(widget) -> str:
    """TFrame background resolved from the current ttk theme, hex-encoded."""
    return tk_color_to_hex(widget, ttk.Style().lookup("TFrame", "background") or FRAME_BG_FALLBACK)


def resolved_entry_bg(widget) -> str:
    """TEntry fieldbackground resolved from the current ttk theme, hex-encoded."""
    style = ttk.Style()
    return tk_color_to_hex(
        widget,
        style.lookup("TEntry", "fieldbackground")
        or style.lookup("TEntry", "background")
        or ENTRY_BG_FALLBACK,
    )


# ── text selection (mirrors the active tksheet theme) ──────────────────────

_LUMA = (0.2126, 0.7152, 0.0722)  # Rec. 709 R, G, B weights of WCAG 2.x relative luminance
_MIN_SELECT_CONTRAST: float = 4.5  # WCAG AA body-text ratio; below it selected text drowns


def _luminance(widget: tk.Misc, color: str) -> float:
    """WCAG 2.x relative luminance of any Tk colour spec; ``winfo_rgb`` resolves names."""
    linear = [
        (c / 12.92 if (c := v / 0xFFFF) <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
        for v in widget.winfo_rgb(color)
    ]  # sRGB → linear light
    return sum(map(operator.mul, _LUMA, linear))


def contrast(widget: tk.Misc, fg: str, bg: str) -> float:
    """WCAG contrast ratio ∈ [1, 21]; ≥ 3 large text / UI, ≥ 4.5 body text."""
    hi, lo = sorted((_luminance(widget, fg), _luminance(widget, bg)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def sheet_theme(mode: str | None = None) -> Mapping[str, str]:
    """tksheet palette for *mode* (default :data:`THEME`) — what ``Sheet.change_theme`` applies.

    Imported lazily because :mod:`tcm_gui.theme` also serves the Panel-based
    ``mult`` app, whose environment carries no tksheet.
    """
    from tksheet.themes import theme_dark, theme_light_blue

    return theme_dark if (mode or THEME) == "dark" else theme_light_blue


def selection_colors(widget: tk.Misc, *, mode: str | None = None) -> tuple[str, str]:
    """``(background, foreground)`` for text selection, taken from the sheet palette.

    The pair is tksheet's own in-cell editor selection — the direct analogue of
    a ``Text`` ``sel``.  When its foreground drops below
    :data:`_MIN_SELECT_CONTRAST`, the most contrasting colour already present in
    the same palette replaces it (never an invented hex value): colours of the
    selected content must not drown in the selection.  *mode* overrides
    :data:`THEME` for surfaces that are dark regardless of the app theme.
    """
    colors = sheet_theme(mode)
    bg, fg = colors["table_editor_select_bg"], colors["table_editor_select_fg"]
    if contrast(widget, fg, bg) < _MIN_SELECT_CONTRAST:
        fg = max(colors.values(), key=lambda color: contrast(widget, color, bg))
    return bg, fg


def apply_selection(widget: tk.Text | tk.Entry, *, mode: str | None = None) -> tk.Text | tk.Entry:
    """Paint *widget*'s selection like the sheet editor and keep it legible.

    ``inactiveselectbackground`` mirrors the active colour where the widget has
    it (``Text``): read-only text surfaces never hold focus, and Tk hides an
    unfocused selection otherwise.  For ``Text`` the ``sel`` tag is raised above
    every content tag so ``selectforeground`` wins over level/link colours; call
    again after configuring new tags.  *mode* selects a fixed palette for a
    surface whose background does not follow :data:`THEME`.
    """
    bg, fg = selection_colors(widget, mode=mode)
    options = {"selectbackground": bg, "selectforeground": fg}
    if "inactiveselectbackground" in widget.keys():
        options["inactiveselectbackground"] = bg
    widget.configure(**options)
    if isinstance(widget, tk.Text):
        widget.tag_raise("sel")
    return widget


# ── mixing / scaling helpers ────────────────────────────────────────────────


def mix_hex(a: str, b: str, t: float) -> str:
    """Mix two #rrggbb colors: t=0 → a, t=1 → b."""
    ca = tuple(int(a[i : i + 2], 16) for i in (1, 3, 5))
    cb = tuple(int(b[i : i + 2], 16) for i in (1, 3, 5))
    return "#{:02x}{:02x}{:02x}".format(*(round(x + (y - x) * t) for x, y in zip(ca, cb)))


# Ghost/placeholder tint — 1/3 CELL_DEFAULT_VAL_FG + 2/3 background: ≈3× fainter than
# the gray default, so hints stay noticeably below real data (lighter in the
# light theme, darker in dark).  Resolved live — never snapshot the result:
# apply_theme_defaults() swaps CELL_DEFAULT_VAL_FG and the bg fallbacks.
_GHOST_TOWARD_BG: float = 2 / 3


def ghost_fg(bg: str) -> str:
    """Placeholder fg above *bg* — call at render time, see :data:`_GHOST_TOWARD_BG`."""
    return mix_hex(CELL_DEFAULT_VAL_FG, bg, _GHOST_TOWARD_BG)


def scaled(px: int) -> int:
    """Scale manual pixel geometry (Canvas art, fixed heights) by UI_SCALE.

    ``tk scaling`` does not affect canvas coordinates — see
    :func:`apply_ui_scale`.  Every manual pixel in widget modules goes
    through this helper.
    """
    return round(px * UI_SCALE)


# ── tab strip palette (derived from the live theme) ─────────────────────────


def strip_palette(widget) -> dict[str, str]:
    """TabStrip colors — derived from theme + existing tokens, no new hues."""
    bg = resolved_frame_bg(widget)
    # Hover face: move toward the frame bg in light mode (lighter) and away
    # from it in dark mode (darker) — mirrors TButton's active state, which
    # darkens on hover in dark mode and lightens in light mode, so the label
    # text never ends up close to its background.
    if THEME == "dark":
        hover = bg
    else:
        hover = mix_hex(bg, "#FFFFFF", 0.60)
    return {
        "base": bg,  # strip background
        "track": mix_hex(bg, "#000000", 0.07),  # resting cell face
        "hover": hover,  # hovered cell face
        "run": mix_hex(NODE_DEFAULT_VALS_FG, "#FFFFFF", 0.55),  # running fill — steel
        "done": mix_hex("#2E7D32", "#FFFFFF", 0.60),  # done fill — soft green
        "error": mix_hex(TAG_COLORS["error"], "#FFFFFF", 0.60),
        # "edge": mix_hex(NODE_DEFAULT_VALS_FG, "#FFFFFF", 0.85),  # glimmer at fill front
        "sel": NODE_DEFAULT_VALS_FG,  # selection underline
        "text": FG_DEFAULT,  # selected tab — full contrast
        "dim": mix_hex(FG_DEFAULT, bg, 0.38),  # unselected — slightly dimmer than selected, no blue
    }
