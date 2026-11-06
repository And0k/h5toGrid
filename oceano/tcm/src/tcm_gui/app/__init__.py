"""Tk root: Tk construction/layout, F1 dispatch, window chrome, lifecycle (``main``).

Functionality lives in per-concern mixins (:mod:`tcm_gui.app.status`,
:mod:`tcm_gui.app.pages`, :mod:`tcm_gui.app.metadata`, :mod:`tcm_gui.app.run`,
:mod:`tcm_gui.app.engine`) — this module owns only Tk construction + lifecycle."""

from __future__ import annotations

import ctypes
import logging
from utils import log_init
import os
import sys
import tkinter as tk
from collections.abc import Sequence
from pathlib import Path
from tkinter import ttk
import tcm_gui.theme
from tcm import cli
from tcm.states import ScanStage
from tcm_gui.cli_cfg import default_cfg, full_default_cfg
from .._about import AboutDialog, local_readme
from .._browse_button import SEARCH_FILETYPES
from .. import _browse_button as _bb
from .._help import doc_path, help_for_path
from .._i18n import (
    STRINGS as _S,
    resolve_lang,
)  # Chrome with auto-detection of OS locale if LANG=auto
from .._numbered_dropdown import NumberedPathDropdown
from .._path_field import PathField
from .._tab_rail import TabRail
from ..browser import get_documentation_browser, open_md_link
from ..sheet import ConfigSheet
from ..stage_tree import StageTree
from ..const import (
    UIScale,
    configure_ui,
    fit_to_workarea,
    nudge_window,
)
from ..keyboard import LayoutIndependentShortcuts
from ..log_bridge import LogText, install
from ..md_label import MarkdownLabel, bind_link_hover
from ..runtime import Runtime
from ..theme import apply_theme_defaults
from ..worker import Worker
from .close import AppCloseMixin
from .engine import AppEngineMixin
from .metadata import AppMetadataMixin
from .pages import AppPagesMixin
from .run import AppRunMixin
from .status import AppStatusMixin

_lf = log_init.LoggingStyleAdapter(__name__)

if sys.platform == "win32":
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    user32 = ctypes.WinDLL("user32", use_last_error=True)

    LRESULT = getattr(ctypes.wintypes, "LRESULT", ctypes.c_ssize_t)
    HRESULT = getattr(ctypes.wintypes, "HRESULT", ctypes.c_long)
    HICON = getattr(ctypes.wintypes, "HICON", ctypes.c_void_p)

    shell32.ExtractIconExW.argtypes = (
        ctypes.wintypes.LPCWSTR,
        ctypes.c_int,
        ctypes.POINTER(HICON),
        ctypes.POINTER(HICON),
        ctypes.c_uint,
    )
    shell32.ExtractIconExW.restype = ctypes.c_uint

    shell32.SetCurrentProcessExplicitAppUserModelID.argtypes = (ctypes.wintypes.LPCWSTR,)
    shell32.SetCurrentProcessExplicitAppUserModelID.restype = HRESULT

    user32.SendMessageW.argtypes = (
        ctypes.wintypes.HWND,
        ctypes.wintypes.UINT,
        ctypes.wintypes.WPARAM,
        ctypes.wintypes.LPARAM,
    )
    user32.SendMessageW.restype = LRESULT

    user32.GetAncestor.argtypes = (
        ctypes.wintypes.HWND,
        ctypes.c_uint,
    )
    user32.GetAncestor.restype = ctypes.wintypes.HWND

    user32.DestroyIcon.argtypes = (HICON,)
    user32.DestroyIcon.restype = ctypes.wintypes.BOOL


def main(argv: list[str] | None = None) -> None:
    # Windowed processes (pythonw / PyInstaller --noconsole) have no console:
    # sys.stdout/stderr are None and ANY stream write raises
    # AttributeError: 'NoneType' object has no attribute 'write'.  Worst
    # offender: hydra's JobReturn.return_value writes to sys.stderr before
    # re-raising a *failed* job's exception — the AttributeError raised there
    # replaces the real error, making scan failures unexplainable.  Devnull
    # sinks keep such writes harmless so real exceptions propagate (rendered
    # with tracebacks into the GUI log, see log_bridge.drain).
    sys.stdout = sys.stdout or open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 — process-lifetime sink
    sys.stderr = sys.stderr or open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 — process-lifetime sink
    App(argv).run()


class App(AppStatusMixin, AppPagesMixin, AppMetadataMixin, AppRunMixin, AppEngineMixin, AppCloseMixin):
    """Tk root composition base — construction, chrome, F1 dispatch, lifecycle."""

    APP_ID = "Vendor.Product"  # todo: Fix, not hardcode here

    GEOMETRY = (1100, 800)  # desired initial size — clamped to work area at start

    POLL = 300  # ms

    _DWELL_MS = 6000  # dwell tooltip delay — show detailed help after hover

    _DWELL_HIDE_MS = 1500  # dwell tooltip auto-close delay after show

    _STATUS_SETTLE_MS = 300  # status message switch/close debounce

    def __init__(self, argv: Sequence[str] | None = None) -> None:
        if sys.platform == "win32":
            shell32.SetCurrentProcessExplicitAppUserModelID(self.APP_ID)

        self.root = tk.Tk()
        self.root.withdraw()  # unmapped while building — fit_to_workarea deiconifies
        # once the geometry is final (no top-left default-size blink at start)
        self.ui = UIScale(self.root)
        configure_ui(self.root)
        # Layout-independent Ctrl+A/C/X/V/Z/Y/F — physical-key detection so
        # shortcuts work on non-Latin layouts (see keyboard.py). Installed once
        # here so every widget (Entry, Text, tksheet, dialogs) is covered.
        self._kbd = LayoutIndependentShortcuts(self.root)
        self._theme = apply_theme_defaults(self.root)  # dark/light log colors
        # Custom label style matching the config tree column tint.
        ttk.Style().configure("Overall.TLabel", background=tcm_gui.theme.CONFIG_TREE_BG)
        self.root.title(_S.get("window.title", "TCM"))
        # Alt+←/→/↑/↓ shifts the window (Shift = ×10) — a mouse drag can't
        # carry the title bar above the screen top, keyboard nudges can
        for key, d in (("Left", (-1, 0)), ("Right", (1, 0)), ("Up", (0, -1)), ("Down", (0, 1))):
            self.root.bind(f"<Alt-KeyPress-{key}>", lambda e, d=d: self._on_nudge(e, d))

        # use exe icon
        self._icons: tuple[int, ...] = ()
        self.root.bind("<Destroy>", self._free_icons, add=True)
        self.set_window_icon()

        self.rt = Runtime()
        self._current: str | None = None  # currently selected page stem
        # Install the QueueHandler on the root logger once, for the lifetime
        # of the app, so log calls from the GUI main thread (e.g.
        # ``_reload_coefs`` triggered by treeview/cell interactions) reach
        # ``rt.log_queue`` → ScrolledText.  Worker's ``_wrap.wrapped``
        # re-attaches it after Hydra's ``dictConfig`` replaces root handlers,
        # so worker-thread logs also reach the queue.
        self.rt.queue_handler = install(self.rt.log_queue, self.rt.pause_gate)
        # Root defaults to WARNING — pre-Hydra worker probe INFO (e.g. parent
        # B:\Cruises\BalticSea trigger) would be filtered before reaching the
        # queue. Allow INFO+ from startup so parent scan_list traces survive.
        logging.getLogger().setLevel(logging.INFO)
        # Tkinter catches exceptions in callbacks itself and hands them to
        # ``report_callback_exception`` (default: stderr print only — sys.excepthook
        # never fires).  Route through logging so they reach ``_log``; frozen
        # builds have no console.  Since ``drain`` renders full tracebacks for
        # ``exc_info`` records, the hook can pass the exception object as exc_info.
        self.root.report_callback_exception = self._report_tk_exception
        self.wk = Worker(self.rt)
        self._tip_active: bool = False  # error detail shown in _status_lbl; suppresses status updates
        self._error_active = False
        # Dwell tooltip state — detailed help shown after _DWELL_MS of hover.
        # Unlike _tip_active (error), cleared on widget leave / Esc.
        self._dwell_job: str | None = None  # pending after() id
        self._dwell_active: bool = False  # dwell tip currently shown
        self._dwell_widget: tk.Widget | None = None  # widget that armed the dwell
        self._dwell_hide_job: str | None = None  # pending dwell auto-close after()
        self._status_job: str | None = None  # pending debounced _apply_status
        self._status_last_text: str = ""  # last applied label text (mode-switch repaint)
        self._status_hovering: bool = False  # pointer on _status_lbl — hold the dwell tip
        self._pages: dict[str, ConfigSheet] = {}
        self._yaml_paths: dict[str, Path] = {}
        self._disabled_tabs: set[str] = set()  # muted stems — visible, skipped on Run
        self._tab_of: dict[str, ttk.Frame] = {}  # stem → notebook tab frame
        self._run_forced_during_scan: bool = False
        self._scan_active: bool = False  # scan phase owns the clock + search lock
        self._search_locked: bool = False  # path edits/picks prohibited
        self._last_scan_path: str = ""  # restore target for late path commits
        # Store original argv — Worker passes it to call_in_raw_dir which
        # extracts the data path via cli.parse_data_path(sys.argv) internally.
        self._original_argv = list(argv or sys.argv)

        # Configuration state — drives _overall_lbl caption transitions
        self._cfg_state = ScanStage.DEFAULT
        self._cfg_detail = ""  # suffix appended to _cfg_state in label (e.g. " - Done 100%")

        # watch Ctrl globally on root (Windows doesn't send Ctrl to widgets)
        self._full_mode = _bb._is_ctrl_pressed()
        self.rt.full_mode = self._full_mode  # worker injects simplified-mode `out` defaults per mode
        self._chrome_hovering: tk.Widget | None = None  # generic chrome hover guard
        self._browse_hovering: bool = False  # browse button Shift-hint hover guard
        self._browse_status_text: str = ""  # last browse hint (mode-switch repaint)
        self._stage_tree: StageTree | None = None
        self._stage_tree_pcid: str | None = None
        self._stage_tree_hide_job: str | None = None
        self._stage_tree_h: int = 0  # max fitted height — stable across tabs
        self._stage_tree_margin: int = 8  # logical px right of the trigger before hiding

        self._build()
        self._status_font_fitted = False  # one-shot flag for _fit_status_font
        # Prefill path entry from CLI args — only when user explicitly provided one.
        # parse_data_path returns None when no positional arg is found (e.g.
        # ``python -m tcm_gui`` without a data path), so the GUI starts empty.
        path_in, _ = cli.parse_data_path(self._original_argv)
        self._initial_scan = path_in is not None
        if path_in is not None:
            self._path_field.set(str(path_in))
            try:
                self._anchor_dropdown.refresh(str(path_in))
            except Exception:
                pass
            # First paint is the scan in progress: the clock cursor is set
            # before deiconify, so it never flashes an idle frame.
            self._begin_scan()
            self.root.after(100, self._scan)
        else:
            # No CLI path — show a placeholder page so the notebook isn't empty.
            # Full mode gets every Config section (not just input) — same tree as post-scan.
            self._add_page(
                _S.get("default_page.stem", "(default)"),
                full_default_cfg() if self._full_mode else default_cfg(),
            )
            # Non-full mode: disable editing until scan finds configs.
            if not self._full_mode:
                for cs in self._pages.values():
                    cs.set_readonly(True)
                self._set_cfg_ui_disabled(True)
        # Fit within screen space minus taskbar, centered (one-shot, after the
        # window is built so the chrome-measured size is final) — no geometry
        # handler is left behind, so the user's mouse resize/move is untouched;
        # its deiconify() reveals the built window — first pixels on screen
        fit_to_workarea(self.root, *self.GEOMETRY)
        _lf.debug("Root geometry {} after work-area clamp", self.root.geometry())
        self._capture_split_default()
        self._poll()

    def _log_min_h(self) -> int:
        """Minimum log-pane height: one text row + frame padding."""
        try:
            import tkinter.font as tkfont

            return tkfont.Font(self._log, self._log.cget("font")).metrics("linespace") + 4
        except Exception:
            return 20

    def _split_sash_y(self) -> int | None:
        """Current sash y (px from the paned top) — None when not laid out yet."""
        try:
            _x, y = self._split.sash_coord(0)
            return y
        except Exception:
            return None

    def _capture_split_default(self) -> None:
        """Record the initial sash position + clamp the log pane to one row (once laid out)."""
        try:
            self.root.update_idletasks()
            if self._split_default is None:
                self._split_default = self._split_sash_y()
            self._split.paneconfigure(self._split.panes()[1], minsize=self._log_min_h())
            self.root.after(300, self._capture_split_default_once)
        except Exception:
            pass

    def _capture_split_default_once(self) -> None:
        """Late re-capture: first show may settle at a different sash position."""
        try:
            if self._split_default is None:
                self._split_default = self._split_sash_y()
        except Exception:
            pass

    def _on_split_dbl(self, event) -> str | None:
        """Sash double-click: below default → default (initial), else → 1-row minimum."""
        try:
            if self._split.identify(event.x, event.y)[1] != "sash":
                return None
            cur, default, min_h = (self._split_sash_y(), self._split_default, self._log_min_h())
            if cur is None or default is None:
                return None
            if cur > default + 2:  # sash dragged down (log shrunk) → restore initial
                self._split.sash_place(0, 0, default)
            else:  # at/above default → collapse log to one row
                self._split.sash_place(0, 0, self._split.winfo_height() - min_h)
            return "break"
        except Exception:
            return None

    def _on_nudge(self, event: tk.Event, d: tuple[int, int]) -> str:
        """Alt+Arrow → shift the window by 10 px (Shift = ×10) in *d* direction."""
        step = 100 if event.state & 0x1 else 10
        nudge_window(self.root, d[0] * step, d[1] * step)
        return "break"

    def _build(self) -> None:
        r = self.root
        r.grid_rowconfigure(2, weight=1)  # §3+§5 PanedWindow (main + log panes)
        r.grid_columnconfigure(0, weight=1)

        # §1 input.path
        f0 = ttk.Frame(r)
        f0.grid(row=0, column=0, sticky="ew", padx=4, pady=2)
        f0.columnconfigure(1, weight=1)
        self._path_lbl_default = _S["path_lbl.text"]
        self._path_lbl = ttk.Label(f0, text=self._path_lbl_default)
        self._path_lbl.grid(row=0, column=0, padx=(0, 4))
        self._allowed_dir_key: str | None = None  # link-root cache key (field value)
        self._allowed_dir_val = ""
        self._path_field = PathField(
            f0,
            on_commit=self._on_path_changed,
            on_begin_edit=self._hide_progress_widgets,
            on_end_edit=self._unfreeze_status,
            on_browse_click=self._hide_progress_widgets,
            on_browse_end=self._unfreeze_status,
            on_browse_pick=self._maybe_switch_to_full_mode,
            filetypes=SEARCH_FILETYPES,
            on_status=self._on_browse_status,
            status_hint=_S["browse_btn.status"],
            status_hint_files=_S["browse_btn.status_files"],
            on_shift=self._on_top_shift,
            on_ctrl=self._on_top_ctrl,
        )
        self._path_field.grid(row=0, column=1, sticky="ew")
        # Numbered anchor popup on the path cell; the ordinal lives in
        # _path_lbl as "selected/total" (default text on no popup match).
        self._anchor_dropdown = NumberedPathDropdown(
            self._path_field.sh,
            0,
            0,
            [],
            number_label=self._path_lbl,
            default_text=self._path_lbl_default,
            on_select=self._on_anchor_dropdown_select,
        )
        # Up/Down on the cell opens the list (PathField.expand_dropdown).
        # The caption toggles the list — same path, no arrow aim.
        self._path_lbl.bind("<Button-1>", lambda _e: self._path_field.toggle_dropdown(), add="+")

        # Vertical separator + button bar (extensible container for future buttons)
        ttk.Separator(f0, orient="vertical").grid(row=0, column=2, sticky="ns", padx=(4, 2))
        self._button_bar = ttk.Frame(f0)
        self._button_bar.grid(row=0, column=3, sticky="e", padx=(0, 2))
        self._help_btn = ttk.Button(
            self._button_bar,
            text="?",
            width=2,
            command=self._on_help,
        )
        self._help_btn.pack(side="right")

        # Status message on hover — rebind on the Sheet's MT canvas
        self._path_hovering = False
        self._path_field.sh.MT.bind("<Enter>", lambda _: self._on_path_hover_in(), add="+")
        self._path_field.sh.MT.bind("<Leave>", lambda _: self._on_path_hover_out(), add="+")

        # §2 Status row — one line that COLLAPSES to the centered overall
        # caption while the stage progress is inactive.  _overall_lbl spans
        # column 0 (weight=1): its anchor centers the idle caption across the
        # whole row and left-aligns the text once the stage widgets (columns
        # 1–2) are gridded: overall caption, bar, stage description.
        f1 = ttk.Frame(r)
        f1.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 0))
        f1.columnconfigure(0, weight=1)
        self._status_hovering = False  # pointer on _status_lbl — hold the dwell tip
        self._status_lbl_f1_anchor: str | None = None  # F1 anchor for what's shown in _status_lbl
        self._stage_hovering = False  # pointer over the stage widgets — keep them hidden
        self._prog_show_job: str | None = None  # after() id for delayed show
        # Use mode-specific default stage text: full mode is editable, non-full is readonly.
        self._overall_lbl = ttk.Label(
            f1, text=self._default_stage_text(), anchor="center", style="Overall.TLabel"
        )
        self._overall_lbl.grid(row=0, column=0, sticky="ew")
        # §2b Stage progress — never gridded at build; only active stages grid
        # them (see _show_stage_progress), so the row starts collapsed.
        self._prog_stage = ttk.Progressbar(f1, mode="determinate", length=220)
        self._prog_stage_text = ttk.Label(f1, text="", anchor="w", justify="left")
        # Last-seen stage snapshot — a change = progress advanced (see _poll_progress).
        self._stage_last: tuple[int, int, str] = (0, 0, "")

        # §3+§5 Main area + Log in one vertical PanedWindow — thin sash (4 px),
        # zero border (gap visually unchanged vs the old grid rows 2/3).
        # tk.PanedWindow (not ttk): working identify()/sash_coord() for the
        # double-click toggle + enforced minsize for the 1-row log minimum.
        # No notebook: rail owns selection entirely, tkraise() switches pages.
        self._split = tk.PanedWindow(
            r,
            orient="vertical",
            sashwidth=4,
            borderwidth=0,
            sashrelief="flat",
            background=tcm_gui.theme.FRAME_BG_FALLBACK,
        )
        self._split.grid(row=2, column=0, rowspan=2, sticky="nsew", padx=4, pady=2)
        self._main = ttk.Frame(self._split)
        self._main.columnconfigure(1, weight=1)
        self._main.rowconfigure(0, weight=1)
        self._rail = TabRail(
            self._main,
            on_select=self._select_tab,
            on_hover=self._on_rail_hover,
            on_context=self._on_rail_context,
        )
        self._rail.grid(row=0, column=0, sticky="ns")
        self._stack = ttk.Frame(self._main)
        self._stack.grid(row=0, column=1, sticky="nsew")
        self._stack.rowconfigure(0, weight=1)
        self._stack.columnconfigure(0, weight=1)

        # §4 Run button — floats at main area bottom-right, parented on root for z-order
        self._run_btn = ttk.Button(r, text=_S["run_btn.text"], command=self._on_run, state="disabled")
        self._run_btn.place(in_=self._main, relx=1.0, rely=1.0, anchor="se", x=-24, y=-24)
        r.bind("<Configure>", lambda _e: (self._place_stage_tree(), self._raise_overlays()), add="+")

        # §5 Log — tk.Text + ttk.Scrollbar in a ttk.Frame (ScrolledText uses a
        # classic tk.Scrollbar that can't be styled via ttk.Style; a manual
        # container gives us a real ttk.Scrollbar matching tksheet's scrollbars).
        _log_frame = ttk.Frame(self._split)
        self._split.add(self._main, minsize=100, stretch="always")
        self._split.add(_log_frame, minsize=20, stretch="always")
        _log_frame.grid_rowconfigure(0, weight=1)
        _log_frame.grid_columnconfigure(0, weight=1)
        self._log = LogText(
            _log_frame,
            height=10,
            state="disabled",
            wrap="word",
            bg=tcm_gui.theme.ENTRY_BG_FALLBACK,
            fg=tcm_gui.theme.FG_DEFAULT,
            insertbackground=tcm_gui.theme.FG_DEFAULT,
            borderwidth=0,
            highlightthickness=0,
        )
        self.ui.set_font(self._log)  # same scaled font as status label
        self._log.grid(row=0, column=0, sticky="nsew")
        self._log.bind("<Configure>", lambda _e: self._place_stage_tree(), add="+")
        self._log_vbar = ttk.Scrollbar(
            _log_frame,
            orient="vertical",
            command=self._log.yview,
            style="App.Vertical.TScrollbar",
        )
        self._log_vbar.grid(row=0, column=1, sticky="ns")
        self._log.configure(yscrollcommand=self._log_vbar.set)
        # Auto-scroll: follow new log lines unless user scrolled up manually.
        self._log_autoscroll: bool = True
        self._log.bind("<MouseWheel>", self._on_log_scroll, add="+")
        self._log.bind("<Button-4>", self._on_log_scroll, add="+")  # Linux scroll up
        self._log.bind("<Button-5>", self._on_log_scroll, add="+")  # Linux scroll down
        # Log status: show only while mouse is actively moving over the log.
        # A short timer clears the text when motion stops or pointer leaves.
        self._log_status_job: str | None = None
        self._log_status_fade_ms = 600
        self._log_link_hover: str = ""  # link URL under the log pointer ("" = none)
        self._log.bind("<Motion>", self._on_log_motion, add="+")
        self._log.bind("<Leave>", self._on_log_leave, add="+")
        for lvl, clr in tcm_gui.theme.TAG_COLORS.items():
            self._log.tag_configure(lvl, foreground=clr)
        self._log.tag_configure("func", foreground=tcm_gui.theme.FUNC_COLOR)
        # ``<<Copy>>`` is the virtual event Tk synthesises from Ctrl+C /
        # Ctrl+Ins at the C level (``<Control-Key-c>`` → ``<<Copy>>`` via
        # ``event add``).  Binding ``<Control-c>`` on root is dead code: the
        # virtual event mapping intercepts the raw keypress BEFORE any
        # ``<Control-c>`` binding sees it.  ``_log`` is ``state='disabled'``
        # so it can never take keyboard focus — a widget-scoped binding would
        # never fire.  The root ``<<Copy>>`` handler checks for a ``_log``
        # selection first; if present it serialises colored RTF via
        # :func:`copy_rich` and returns ``'break'`` to suppress further
        # propagation.  Otherwise it falls through so the focused widget
        # (e.g. ``_path_field`` ttk.Entry) keeps normal copy behaviour.
        # Non-Latin layouts are covered by ``LayoutIndependentShortcuts``
        # (installed in ``__init__``): it re-emits ``<<Copy>>`` from the
        # physical C key, which lands here the same way.
        self.root.bind("<<Copy>>", self._on_copy_rich, add="+")
        # Splitter double-click: below default → default, else → 1-row minimum.
        self._split_default: int | None = None  # captured after first layout (see below)
        self._split.bind("<Double-Button-1>", self._on_split_dbl, add="+")
        # F1 — context help: top path_field / focused-or-current sheet row
        # (selection first) / readme fallback.  One root binding — pages
        # bind nothing (per-sheet F1 bindings fired once per opened tab).
        self.root.bind("<F1>", self._on_f1_help, add="+")

        # §6 GUI status — MarkdownLabel overlaid bottom-left, dynamic width.
        self._status_lbl = MarkdownLabel(
            r,
            font=self.ui.font(),
            background=tcm_gui.theme.FRAME_BG_FALLBACK,
            foreground=tcm_gui.theme.FG_DEFAULT,
            colors=tcm_gui.theme.TAG_COLORS,
            on_link=open_md_link,
            # Bare data paths auto-link under the device dir / anchor parent
            allowed_dir=self._allowed_dir,
        )
        # Sheet color legend — bind markup names to actual theme colors so
        # {#sheet_*} spans in empty_area.* strings render with live values.
        self._status_lbl._colors.update(
            {
                "sheet_default": tcm_gui.theme.CELL_DEFAULT_VAL_FG,
                "sheet_placeholder": tcm_gui.theme.ghost_fg(tcm_gui.theme.ENTRY_BG_FALLBACK),
                "sheet_changed": tcm_gui.theme.FG_DEFAULT,
                "sheet_invalid": tcm_gui.theme.INVALID_FG,
                "sheet_warning": tcm_gui.theme.TAG_COLORS["warning"],
            }
        )
        self._status_lbl.place(rely=1.0, relx=0.0, anchor="sw", x=4, y=0)
        # Hovering the status text itself: pause the dwell auto-close so the
        # user can keep reading / click a link; the countdown resumes on leave.
        self._status_lbl.bind("<Enter>", self._on_status_enter, add="+")
        # Link hover → the full target in a row below the status text.  The row
        # persists for any in-widget motion (it is not itself a link) — only a
        # real Leave clears it, same persistence as the status text.
        bind_link_hover(self._status_lbl, self._show_link_hover, clear_on_off_link=False)
        self._status_lbl.bind("<Leave>", self._on_status_leave, add="+")

        # Esc dismisses the error detail tooltip shown in _status_lbl.
        r.bind("<Escape>", lambda _e: (self._hide_tip(), self._cancel_dwell(force=True)), add="+")
        # Hover-hide: root <Motion> hides ONLY when the live pointer is over the
        # visible stage widgets; motion anywhere else never hides them.  <Enter>
        # bindings proved unreliable — _poll_progress re-grids the widgets
        # mid-motion, so <Enter> can't fire while the pointer is already inside.
        # Once hidden, only programmatic activation restores (progress advance /
        # explicit placement) — pointer leave alone never re-shows.
        r.bind("<Motion>", self._on_status_motion, add="+")
        r.bind("<Motion>", self._on_stage_tree_motion, add="+")
        # Root <Leave> fires when the pointer exits the window from the gap
        # between widgets (root border).  Without it, a dwell tip shown while
        # hovering a widget would never start its linger if the pointer left
        # via the root border — the widget <Leave> is suppressed by the
        # root-border guard, so no one schedules the auto-close.
        r.bind("<Leave>", lambda _e: self._cancel_dwell(), add="+")

        # One pass: bind every chrome ``self._*`` widget to its help text / status
        # from STR.  No per-widget ``set_widget_meta`` calls above — role is derived
        # from the attribute name (without the leading underscore).  Widgets absent
        # from the registry get no help ("не ко всему").  Help is opt-in via STR.
        self._register_chrome_help()
        self._bind_chrome_hover()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    @staticmethod
    def _pointer_inside(event: tk.Event, w: tk.Widget) -> bool:
        """True when *event*'s screen coords fall inside *w*'s live bbox."""
        return (
            w.winfo_rootx() <= event.x_root <= w.winfo_rootx() + w.winfo_width()
            and w.winfo_rooty() <= event.y_root <= w.winfo_rooty() + w.winfo_height()
        )

    def _pointer_widget(self) -> tk.Widget | None:
        """Topmost widget under the pointer, or ``None`` if outside the window."""
        x, y = self.root.winfo_pointerxy()
        return self.root.winfo_containing(x, y)

    @property
    def _stage_tree_shown(self) -> bool:
        st = getattr(self, "_stage_tree", None)
        if st is None:
            return False
        try:
            return bool(st.place_info())
        except Exception:
            return getattr(self, "_stage_tree_shown_state", False)

    def _stage_tree_line_h(self) -> int:
        """One text row in the log font — the bottom anchor offset."""
        try:
            import tkinter.font as tkfont

            return tkfont.Font(self._log, self._log.cget("font")).metrics("linespace")
        except Exception:
            return max(12, self._log_min_h() - 4)

    def _stage_tree_trigger_rect(self) -> tuple[int, int, int, int] | None:
        """Screen rect: rail progress-column x, log-panel y."""
        rail, log = getattr(self, "_rail", None), getattr(self, "_log", None)
        if rail is None or log is None:
            return None
        try:
            from tcm_gui._tab_rail import TabRail as _TR

            x0 = rail.winfo_rootx()
            y0 = log.winfo_rooty()
            return x0, y0, x0 + tcm_gui.theme.scaled(_TR.PROG_W), y0 + log.winfo_height()
        except Exception:
            return None

    def _show_stage_tree(self) -> None:
        if getattr(self, "_stage_tree_shown", False):
            return
        if not getattr(self, "_yaml_paths", {}):
            return
        pcid = getattr(self, "_stage_tree_pcid", None)
        if pcid is None:
            try:
                from tcm import format as _fmt

                pcid = (
                    _fmt.to_pcid_from_name(_fmt.stem_to_pcid(self._current))
                    if getattr(self, "_current", None)
                    else "test"
                )
            except Exception:
                pcid = "test"
            self._stage_tree_pcid = str(pcid)
        if self._stage_tree is None:
            try:
                self._stage_tree = StageTree(
                    self.root,
                    pcid=str(pcid),
                    on_pick=self._on_tree_pick,
                    on_layout=self._place_stage_tree,
                )
                self._stage_tree.place_forget()
                self._bind_stage_tree_hover(self._stage_tree)
            except Exception:
                self._stage_tree = None
                return
        self._place_stage_tree(force=True)
        self._stage_tree_shown_state = True

    def _remap_stage_tree(self, pcid: str | None) -> None:
        """Point the single tree widget at *pcid* and replay its snapshot."""
        if not pcid:
            return
        self._stage_tree_pcid = str(pcid)
        st = getattr(self, "_stage_tree", None)
        if st is None:
            return
        if getattr(st, "pcid", None) != str(pcid):
            st.set_pcid(str(pcid))
            self._restore_stage_tree()

    def _reader_for_pick(self):
        """Cached journal Reader; reopen when absent."""
        rd = getattr(self, "_reader", None)
        if rd is None:
            try:
                from tcm import journal, paths

                data_dir = paths.find_dir_raw_absolute(Path(self._path_field.get()))
                rd = journal.Reader.open(data_dir)
                self._reader = rd
            except Exception:
                rd = None
        return rd

    def _restore_stage_tree(self) -> None:
        """Rebuild the active tree from the journal (tab switch / scan)."""
        st, pcid = getattr(self, "_stage_tree", None), getattr(self, "_stage_tree_pcid", None)
        if st is None or not pcid:
            return
        try:
            from tcm import stage_ctx

            busy = bool(getattr(self.wk, "busy", False))
            plan = stage_ctx.stage_plan() if busy else []
            rd = self._reader_for_pick()
            if rd is not None and pcid in getattr(rd, "probes", {}):
                st.apply_snap(
                    rd.probes[pcid], rd.ended, plan=plan or None, active=bool(getattr(self.wk, "busy", False))
                )
            else:
                st.reset(plan or None)
        except Exception:
            pass

    def _place_stage_tree(self, force: bool = False) -> None:
        """Anchor the tree one text row above the window bottom; height fits rows."""
        st = getattr(self, "_stage_tree", None)
        if st is None or (not force and not self._stage_tree_shown):
            return
        try:
            root_h = self.root.winfo_height()
            line_h = self._stage_tree_line_h()
            bottom = root_h - line_h
            rows = st.visible_rows()
            content_h = st.row_height() * (rows + 1) + 4  # headings + rows + border
            avail = max(line_h, bottom)
            h = min(content_h, avail)
            if self._stage_tree_h:
                h = min(max(h, self._stage_tree_h), avail)
            self._stage_tree_h = h
            x = self._rail.winfo_rootx() - self.root.winfo_rootx()
            w = min(tcm_gui.theme.scaled(260), max(tcm_gui.theme.scaled(120), self._log.winfo_width()))
            st.place(x=x, y=bottom - h, width=w, height=h)
            st.lift()
            if hasattr(self, "_status_lbl"):
                self._status_lbl.lift()
        except Exception:
            pass

    def _hide_stage_tree(self) -> None:
        st = getattr(self, "_stage_tree", None)
        if st is not None:
            try:
                st.place_forget()
            except Exception:
                pass
        self._stage_tree_shown_state = False
        self._stage_tree_hide_job = None

    def _on_stage_tree_motion(self, event: tk.Event) -> None:
        if not getattr(self, "_yaml_paths", {}):
            return
        rect = self._stage_tree_trigger_rect()
        if rect is None:
            return
        x0, y0, x1, y1 = rect
        if x0 <= event.x_root <= x1 and y0 <= event.y_root <= y1:
            # Cancel any pending delayed hide — pointer returned to trigger.
            if self._stage_tree_hide_job is not None:
                try:
                    self.root.after_cancel(self._stage_tree_hide_job)
                except Exception:
                    pass
                self._stage_tree_hide_job = None
            if not self._stage_tree_shown:
                self._show_stage_tree()
            return
        if not self._stage_tree_shown or self._stage_tree_hide_job is not None:
            return
        leave_x = x1 + tcm_gui.theme.scaled(self._stage_tree_margin)
        outside = event.x_root > leave_x or event.x_root < x0 or not (y0 <= event.y_root <= y1)
        if outside:
            self._stage_tree_hide_job = self.root.after(
                getattr(self, "_STATUS_SETTLE_MS", 300),
                self._hide_stage_tree_delayed,
            )

    def _hide_stage_tree_delayed(self) -> None:
        self._stage_tree_hide_job = None
        if getattr(self, "_stage_tree_shown", False):
            self._hide_stage_tree()

    def _on_tree_pick(self, pcid, num, sub) -> None:
        try:
            self._set_status(f"{pcid} stage {num}" + (f" {sub}" if sub else ""), raw=True)
        except Exception:
            pass
        # Show the selected stage's log segment in the log panel.
        try:
            rd = self._reader_for_pick()
            if rd is not None and pcid in getattr(rd, "probes", {}):
                lines = list(rd.segment(pcid, num, sub))
                self._log.config(state="normal")
                self._log.delete("1.0", "end")
                for line in lines:
                    self._log.insert("end", line)
                self._log.config(state="disabled")
        except Exception:
            pass

    def _bind_stage_tree_hover(self, tree) -> None:
        try:
            tree.bind("<Motion>", lambda e, t=tree: self._on_stage_tree_hover(t, e), add="+")
            tree.bind("<Leave>", lambda _e: self._set_status("", raw=True), add="+")
        except Exception:
            pass

    def _on_stage_tree_hover(self, tree, event) -> None:
        try:
            from .._i18n import STRINGS as _S

            item = tree.identify("item", event.x, event.y)
            if item:
                text = tree.item(item, "text")
                if ":" in item:
                    status = _S.get("stage_tree.sub_hover", "Sublevel within this stage: {name}").format(
                        name=text
                    )
                else:
                    status = _S.get("stage_tree.stage_hover", "Processing stage: {name}").format(name=text)
            else:
                pcid = getattr(tree, "pcid", "")
                status = _S.get("stage_tree.status", "Stage journal: {pcid}").format(pcid=pcid)
            self._set_status(status, raw=True)
        except Exception:
            pass

    def _on_help(self) -> None:
        """Open the About dialog (version, runtime info, docs browser)."""
        dlg = AboutDialog(
            self.root,
            full_mode=self._full_mode,
            ui=self.ui,
            on_status=lambda msg: self._set_status(msg, raw=True),  # hover URLs/paths
        )
        # dialog closed → restore Ready (its hover texts die with the window)
        dlg.bind(
            "<Destroy>", lambda e: e.widget is dlg and self._set_status(_S["status.ready"], raw=True), add="+"
        )

    @staticmethod
    def _within(widget, ancestor) -> bool:
        """True iff *widget* is *ancestor* or nested in it (master walk)."""
        while widget is not None:
            if widget is ancestor:
                return True
            widget = getattr(widget, "master", None)
        return False

    def _on_f1_help(self, _event=None) -> None:
        """F1 — open the doc browser for the focused/selected widget.

        Resolution: top path field (focus inside its subtree) → mouse over
        the status label (``_status_lbl`` — shows both the short status and
        the dwell tooltip; detected by pointer position at press time, not a
        tracked flag) → focused or current page's SELECTED row, or if
        nothing selected the mouse is inside the dwell tooltip widget
        (``_hover_field``) — (:meth:`ConfigSheet._f1_anchor`; child rows walk
        up to the parent's section) → localized readme when nothing is
        selected or the tooltip is not hovered.  The served doc MUST be the
        same localized file the entries were parsed from
        (``doc_path(resolve_lang())`` — exactly what ``_help._load`` reads);
        plain ``doc_path()`` always serves English and a localized anchor
        then finds no element — the page opens but never scrolls.
        """
        try:
            w = self.root.focus_get()  # KeyError on menu focus, TclError on dead widgets
        except Exception:  # noqa: BLE001 — focus anomalies degrade to no-focus
            w = None
        if self._within(w, self._path_field):
            anchor = e.anchor if (e := help_for_path("path_field")) else ""
        elif self._pointer_on_status_label() and self._status_lbl_f1_anchor:
            # Mouse over the status label (short status or dwell tooltip) — use the stored anchor.
            anchor = self._status_lbl_f1_anchor
        else:
            # Focused page owns the answer; no focus inside any sheet → current page.
            cs = next((p for p in self._pages.values() if self._within(w, p.sh)), None) or self._pages.get(
                self._current
            )
            anchor = cs._f1_anchor() if cs else ""
        try:
            br = get_documentation_browser()
            if anchor:
                br.open(doc_path(resolve_lang()), anchor=anchor)
            else:
                br.open(local_readme())
        except (OSError, ValueError):
            _lf.exception("F1: failed to open documentation")

    def run(self) -> None:
        self.root.mainloop()

    def set_window_icon(self, icon_index: int = 0) -> None:
        """Set title/taskbar icon from the executable's RT_GROUP_ICON."""
        if sys.platform != "win32":
            return

        WM_SETICON = 0x0080
        GA_ROOT = 2
        EXTRACT_FAIL = 0xFFFFFFFF

        self.root.update_idletasks()

        base = ctypes.wintypes.HWND(int(str(self.root.winfo_id()), 0))
        if not (hwnd := user32.GetAncestor(base, GA_ROOT) or base):
            return

        large, small = HICON(), HICON()

        n = shell32.ExtractIconExW(
            sys.executable,
            icon_index,
            ctypes.byref(large),
            ctypes.byref(small),
            1,
        )

        if not n or n == EXTRACT_FAIL:
            return

        # Если доступен только один размер, использовать его для обоих.
        large.value, small.value = (
            large.value or small.value,
            small.value or large.value,
        )

        if not (large.value or small.value):
            return

        new = tuple(dict.fromkeys(filter(None, (large.value, small.value))))

        for wparam, h in zip(
            (1, 0),  # ICON_BIG, ICON_SMALL
            (large.value, small.value),
            strict=False,
        ):
            if h:
                user32.SendMessageW(hwnd, WM_SETICON, wparam, h)

        # Старые иконки уничтожаются только после установки новых.
        for h in set(self._icons) - set(new):
            user32.DestroyIcon(h)

        self._icons = new

    def _free_icons(self, event: tk.Event) -> None:
        if sys.platform == "win32" and event.widget is self.root:
            for h in self._icons:
                user32.DestroyIcon(h)
            self._icons = ()
