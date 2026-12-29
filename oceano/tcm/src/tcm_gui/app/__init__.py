"""Tk root: Tk construction/layout, F1 dispatch, window chrome, lifecycle (``main``).

Functionality lives in per-concern mixins (:mod:`tcm_gui.app.status`,
:mod:`tcm_gui.app.pages`, :mod:`tcm_gui.app.metadata`, :mod:`tcm_gui.app.run`,
:mod:`tcm_gui.app.engine`) — this module owns only Tk construction + lifecycle."""

from __future__ import annotations

import copy
import ctypes
import logging
import os
import sys
import tempfile
import tkinter as tk
import tkinter.font as tkfont
from collections.abc import Sequence
from contextlib import suppress
from datetime import timedelta
from itertools import chain, islice
from pathlib import Path
from queue import Queue
from tkinter import ttk

from utils import log_init

import tcm_gui.theme
from tcm import cli, config, to_omegaconf
from tcm.states import ScanStage, Stage
from tcm_gui.cli_cfg import default_cfg, ensure_full_cfg, full_default_cfg

from .. import _browse_button as _bb
from .. import _threads
from .._about import AboutDialog, local_readme
from .._browse_button import SEARCH_FILETYPES, search_files_title
from .._help import doc_path, help_for_path
from .._i18n import (
    STRINGS as _S,
)  # Chrome with auto-detection of OS locale if LANG=auto
from .._i18n import (
    resolve_lang,
)
from .._numbered_dropdown import NumberedPathDropdown
from .._path_field import PathField
from .._stage_progress import StageProgress
from .._tab_rail import TabRail
from ..browser import get_documentation_browser, open_md_link
from ..const import (
    UIScale,
    configure_ui,
    fit_to_workarea,
    nudge_window,
)
from ..hangwatch import HangWatch
from ..keyboard import LayoutIndependentShortcuts
from ..log_bridge import LogText, install, split_stage_prefix, stage_level
from ..log_index import StageLogIndex
from ..md_label import MarkdownLabel, bind_link_hover
from ..planned_files import PlannedFiles, planned_files
from ..runtime import Runtime
from ..sheet import ConfigSheet
from ..stage_tree import FileRoots, StageTree
from ..theme import apply_theme_defaults
from ..worker import Worker
from ._pending import _cancel_pending, _schedule_pending
from .close import AppCloseMixin
from .engine import AppEngineMixin
from .metadata import AppMetadataMixin
from .pages import (
    AppPagesMixin,
    _explicit_out_path_disables,
    _fill_generated_out_paths,
)
from .plot import AppPlotMixin
from .run import AppRunMixin
from .status import AppStatusMixin

_lf = log_init.LoggingStyleAdapter(__name__)

# Project packages whose DEBUG records must reach App._log: they stay in the
# buffer (elided by default) and a saved log exports them completely.  The root
# logger stays INFO so third-party libraries remain quiet.
_DEBUG_PACKAGES = ("tcm", "tcm_gui", "csv_io", "meta_finder", "utils", "veusz_helpers", "hdf5_pandas")


def enable_project_debug() -> None:
    """Let every project logger emit DEBUG into the GUI queue (root stays INFO).

    Without this the root's INFO level drops DEBUG at the source: ``App._log``
    never sees it, so even a full log export cannot contain it.
    """
    for name in _DEBUG_PACKAGES:
        logging.getLogger(name).setLevel(logging.DEBUG)


def _stage_plan_text(
    plan: Sequence[str] | None = None,
    write_subs: Sequence[str] | None = None,
    proc_subs: Sequence[str] | None = None,
    dt_min_proc: timedelta | None = None,
    totals: dict[str, int] | None = None,
) -> str:
    """One-line diagnostic plan for DEBUG restore/live logs."""
    return (
        f"plan={', '.join(map(str, plan or ()))} "
        f"write={', '.join(map(str, write_subs or ()))} "
        f"proc={', '.join(map(str, proc_subs or ()))} "
        f"dt_min={dt_min_proc} totals={totals if totals is not None else {}}"
    )


def _rail_progress_tab_at_screen(app: object, x_root: int, y_root: int) -> str | None:
    """Stem of the rail tab whose progress segment is under a screen point."""
    rail = getattr(app, "_rail", None)
    if rail is None:
        return None
    try:
        x0, y0 = rail.winfo_rootx(), rail.winfo_rooty()
        progress_x1 = x0 + tcm_gui.theme.scaled(TabRail.PROG_W)
        if not (x0 <= x_root <= progress_x1 and y0 <= y_root <= y0 + rail.winfo_height()):
            return None
        return rail._at(y_root - y0)
    except Exception:
        return None


# Log context-menu commands backed by the same virtual events as the
# layout-independent Ctrl+letter shortcuts.  The log is a disabled (read-only)
# Text that never takes focus: Tk drops insert/delete there, so Paste, Cut,
# Undo and Redo were inert (Cut merely copied) and are not offered.
_LOG_MENU_SHORTCUTS = (
    ("log.menu.select_all", "Select All", "<<SelectAll>>"),
    ("log.menu.copy", "Copy", "<<Copy>>"),
)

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


class App(
    AppStatusMixin,
    AppPagesMixin,
    AppMetadataMixin,
    AppRunMixin,
    AppEngineMixin,
    AppPlotMixin,
    AppCloseMixin,
):
    """Tk root composition base — construction, chrome, F1 dispatch, lifecycle."""

    APP_ID = "Vendor.Product"  # todo: Fix, not hardcode here

    GEOMETRY = (1100, 800)  # desired initial size — clamped to work area at start

    POLL = 300  # ms

    _CTRL_TAB_SEQUENCES = ("<Control-Tab>", "<Control-Shift-Tab>", "<Control-ISO_Left_Tab>")

    _LOG_DEBUG_HOT_W = 130  # logical px — hover target at the log's top-right
    _LOG_DEBUG_HOT_H = 30
    _LOG_DEBUG_PAD = 5

    _DWELL_MS = 10000  # dwell tooltip delay — show detailed help after hover | 6000

    _DWELL_HIDE_MS = 500  # dwell tooltip auto-close delay after show | 1500

    _STATUS_SETTLE_MS = 300  # status message switch/close debounce

    _LOG_STATUS_MS = 1000  # DEBUG→status mirror throttle: at most one replacement per window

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
        self._pending_tab_switch: int = 0  # coalesced Ctrl+Tab steps
        self._tab_switch_job: str | None = None
        self._lazy_fill_queue: Queue = Queue()  # worker → main-thread legacy lazy-fill results
        self._probe_queue: Queue = Queue()  # worker → main-thread ProbeSnapshot results
        self._probe_tasks: dict[str, object] = {}  # stem → active ProbeTask (cancelled on Run)
        self._plan_memo: dict[str, object] | None = None  # one tab-switch plan cache
        # Install the QueueHandler on the root logger once, for the lifetime
        # of the app, so log calls from the GUI main thread (e.g.
        # ``_reload_coefs`` triggered by treeview/cell interactions) reach
        # ``rt.log_queue`` → ScrolledText.  Worker's ``_wrap.wrapped``
        # re-attaches it after Hydra's ``dictConfig`` replaces root handlers,
        # so worker-thread logs also reach the queue.
        self.rt.queue_handler = install(self.rt.log_queue, self.rt.pause_gate)
        # Threads are started by a pre-started dispatcher, never by a Tk callback
        # (Thread.start can freeze the GUI while another thread holds the GIL).
        _threads.ensure_dispatcher()
        # Hang diagnostics: when the 300 ms poll stops beating, dump all thread
        # stacks (faulthandler) so a deadlock is provable from the log file.
        self._hangwatch = HangWatch(
            Path(tempfile.gettempdir()) / "tcm_gui_hang.log", path_source=self._hang_log_path
        )
        self._hangwatch.start()
        # Root defaults to WARNING — pre-Hydra worker probe INFO (e.g. parent
        # B:\Cruises\BalticSea trigger) would be filtered before reaching the
        # queue. Allow INFO+ from startup so parent scan_list traces survive.
        logging.getLogger().setLevel(logging.INFO)
        enable_project_debug()  # our DEBUG still reaches App._log (elided until shown)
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
        self._log_status_job: str | None = None  # pending DEBUG→status flush (throttle window)
        self._log_status_pending = ""  # latest DEBUG line awaiting the window end
        self._log_status_shown = ""  # DEBUG line the mirror currently owns on _status_lbl ("" = none)
        self._status_hovering: bool = False  # pointer on _status_lbl — hold the dwell tip
        self._pages: dict[str, ConfigSheet] = {}
        self._yaml_paths: dict[str, Path] = {}
        self._disabled_tabs: set[str] = set()  # muted stems — visible, skipped on Run
        self._tab_of: dict[str, ttk.Frame] = {}  # stem → notebook tab frame
        self._run_forced_during_scan: bool = False
        self._scan_active: bool = False  # scan phase owns the clock + search lock
        self._search_locked: bool = False  # path edits/picks prohibited
        self._last_scan_path: str = ""  # restore target for late path commits
        self._poll_errors: set[tuple[str, str]] = set()  # unique poll-step failures (log once)
        # Store original argv — Worker passes it to call_in_raw_dir which
        # extracts the data path via cli.parse_data_path(sys.argv) internally.
        self._original_argv = list(argv or sys.argv)
        self._log_launch_args()  # first journal line, before any user action

        # Configuration state — drives _overall_lbl caption transitions
        self._cfg_state = ScanStage.DEFAULT
        self._cfg_detail = ""  # suffix appended to _cfg_state in label (e.g. " - Done 100%")

        # watch Ctrl globally on root (Windows doesn't send Ctrl to widgets)
        self._full_mode = _bb._is_ctrl_pressed()
        self.rt.full_mode = self._full_mode  # Scan writes simplified-mode `out` overrides per mode
        self._chrome_hovering: tk.Widget | None = None  # generic chrome hover guard
        self._browse_hovering: bool = False  # browse button Shift-hint hover guard
        self._browse_status_text: str = ""  # last browse hint (mode-switch repaint)
        self._stage_tree: StageTree | None = None
        self._stage_tree_pcid: str | None = None
        # Last installed planned-files state per (stem, pcid); diagnostics are
        # emitted only when the derived plan actually changes (not on hovers).
        self._planned_state: dict[tuple[str, str], PlannedFiles] = {}
        self._stage_tree_source: str | None = None  # "live" | "restore"
        self._stage_tree_hover_stem: str | None = None  # progress-column hover target
        self._stage_tree_error_pcid: str | None = None
        self._stage_tree_show_job: str | None = None
        self._stage_tree_hide_job: str | None = None
        self._stage_tree_h: int = 0  # max fitted height — stable across tabs
        # Run follow / stage-log navigation state.
        self._run_active = False  # a processing Run owns the tree follow
        self._last_section: str = "scan"  # last started Scan/Run — log-save file name suffix
        self._pending_run = False  # start Run once a cancelled Scan has stopped
        self._scan_cancel_requested = False  # Scan is being stopped from the pause dialog
        self._run_followed_cfg: str | None = None  # last config the tree followed
        self._user_editing = False  # an open cell editor suppresses tab follow
        self._last_tree_pick: tuple[str, int, str | None] | None = None  # repeated-click cycle
        self._log_index = StageLogIndex()  # live/restored stage line index
        self._log_restored = False  # log currently shows a restored historical section
        self._log_show_debug = False  # DEBUG records stay buffered but elided by default
        self._log_debug_show_job: str | None = None
        self._log_debug_hide_job: str | None = None
        self._journal_error = ""  # last journal-open failure (shown in restore log)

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
            from .pages import _set_window_title

            _set_window_title(self)
        # Fit within screen space minus taskbar, centered (one-shot, after the
        # window is built so the chrome-measured size is final) — no geometry
        # handler is left behind, so the user's mouse resize/move is untouched;
        # its deiconify() reveals the built window — first pixels on screen
        fit_to_workarea(self.root, *self.GEOMETRY)
        _lf.debug("Root geometry {} after work-area clamp", self.root.geometry())
        self._capture_split_default()
        # Show the top search-field browse button on first paint when there is no
        # pending scan, so it is visible immediately (not only on hover).
        if not self._initial_scan:
            with suppress(Exception):
                self._path_field.show_browse_initially()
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

    def _bind_ctrl_tab(self, widget: tk.Misc) -> None:
        """Bind Ctrl+Tab on *widget* so tksheet's plain ``<Tab>`` cannot consume it."""
        for sequence in self._CTRL_TAB_SEQUENCES:
            widget.bind(sequence, self._on_ctrl_tab, add="+")

    def _build(self) -> None:
        r = self.root
        r.grid_rowconfigure(2, weight=1)  # §3+§5 PanedWindow (main + log panes)
        r.grid_columnconfigure(0, weight=1)

        # §1 raw.path
        f0 = ttk.Frame(r)
        f0.grid(row=0, column=0, sticky="ew", padx=4, pady=2)
        f0.columnconfigure(1, weight=1)
        self._path_lbl_default = _S["path_lbl.text"]
        self._path_lbl_font = self.ui.font()
        self._path_lbl_bold = self.ui.font()
        self._path_lbl_bold.configure(weight="bold")
        # Idle caption fits exactly its own text; the busy width (probe/scan)
        # is reserved only while processing and never widens mid-phase.
        self._path_lbl_idle_width = len(self._path_lbl_default)
        self._path_lbl_busy_width = self._path_lbl_idle_width
        self._path_lbl = ttk.Label(
            f0,
            text=self._path_lbl_default,
            font=self._path_lbl_font,
            anchor="w",
            width=self._path_lbl_idle_width,
        )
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
            files_title=search_files_title,
            shift_selects_dir=True,
            on_status=self._on_browse_status,
            status_hint=_S["browse_btn.status_dirs"],
            status_hint_files=_S["browse_btn.status_dir"],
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
        self._status_leaving = False  # Leave in progress — clears the hover row
        self._status_lbl_f1_anchor: str | None = None  # F1 anchor for what's shown in _status_lbl
        self._stage_hovering = False  # pointer over the stage widgets — keep them hidden
        self._prog_show_job: str | None = None  # after() id for delayed show
        # Rich single-line state widget: tags carry the index/denominator blue,
        # red hierarchy separators, and subscript totals.  Tk Text (not Label)
        # because only Text supports per-span colors and baseline offsets.
        self._overall_font = self.ui.font()
        self._denom_font = self.ui.font(size_diff=-2)
        self._overall_last: str | None = None
        self._overall_justify = "center"
        self._overall_lbl = tk.Text(
            f1,
            height=1,
            wrap="none",
            borderwidth=0,
            highlightthickness=0,
            padx=0,
            pady=0,
            state="disabled",
            takefocus=0,
            cursor="arrow",
            font=self._overall_font,
            background=tcm_gui.theme.CONFIG_TREE_BG,
            foreground=tcm_gui.theme.FG_DEFAULT,
        )
        self._overall_lbl.grid(row=0, column=0, sticky="ew")
        self._set_overall_text(self._default_stage_text())
        tcm_gui.theme.apply_selection(self._overall_lbl)  # tags are created lazily above → sel last
        # §2b Stage progress — never gridded at build; only active stages grid
        # them (see _show_stage_progress), so the row starts collapsed.
        self._prog_stage = StageProgress(f1, length=73)
        # Plain tk.Label: ttk adds theme padding (3 px taller than the overall
        # line), which would leave an empty strip and resize the sheet on toggle.
        self._prog_stage_text = tk.Label(
            f1,
            text="",
            anchor="w",
            justify="left",
            font=self._overall_font,
            borderwidth=0,
            padx=0,
            pady=0,
            highlightthickness=0,
            background=tcm_gui.theme.CONFIG_TREE_BG,
            foreground=tcm_gui.theme.FG_DEFAULT,
        )
        # The row keeps the overall line's height: gridding/removing the bar
        # and its text must never resize the sheet area above.
        self._reserve_stage_row()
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
        self.root.after_idle(self._place_run_button)
        r.bind(
            "<Configure>",
            lambda _e: (self._place_stage_tree(), self._place_run_button(), self._raise_overlays()),
            add="+",
        )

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
        # Bold face for stage-start lines; kept on self so Tk does not drop it.
        self._log_stage_font = tkfont.Font(self._log, self._log.cget("font"))
        self._log_stage_font.configure(weight="bold")
        # Italic face for restored-section provenance header/footer.
        self._log_restored_font = tkfont.Font(self._log, self._log.cget("font"))
        self._log_restored_font.configure(slant="italic")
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
        self._log_scroll_pending: bool = False  # a user scroll is still settling
        self._log_scroll_job: str | None = None
        for seq in (
            "<MouseWheel>",
            "<Button-4>",  # Linux scroll up
            "<Button-5>",  # Linux scroll down
            "<Prior>",
            "<Next>",
            "<Up>",
            "<Down>",
            "<Home>",
            "<End>",
            "<Control-Home>",
            "<Control-End>",
        ):
            self._log.bind(seq, self._on_log_scroll, add="+")
        # Scrollbar dragging / clicking must also toggle auto-follow: otherwise a
        # user who scrolls up with the bar keeps auto-scroll on and new lines
        # drag the viewport back down.
        for seq in ("<ButtonPress-1>", "<B1-Motion>", "<ButtonRelease-1>", "<MouseWheel>"):
            self._log_vbar.bind(seq, self._on_log_scroll, add="+")
        # Log status: show only while mouse is actively moving over the log.
        # A short timer clears the text when motion stops or pointer leaves.
        self._log_status_job: str | None = None
        self._log_status_fade_ms = 600
        self._log_link_hover: str = ""  # link URL under the log pointer ("" = none)
        self._log.bind("<Motion>", self._on_log_motion, add="+")
        self._log.bind("<Leave>", self._on_log_leave, add="+")
        for lvl, clr in tcm_gui.theme.TAG_COLORS.items():
            self._log.tag_configure(lvl, foreground=clr)
        for lvl, clr in tcm_gui.theme.STAGE_COLORS.items():
            # Body+prefix of a stage-start line: green and bold.
            self._log.tag_configure(f"stage{lvl}", foreground=clr, font=self._log_stage_font)
            # Its timestamp: green but normal weight (function name stays `func`).
            self._log.tag_configure(f"stage{lvl}_time", foreground=clr)
        self._log.tag_configure("done", foreground=tcm_gui.theme.DONE_FG, font=self._log_stage_font)
        self._log.tag_configure("func", foreground=tcm_gui.theme.FUNC_COLOR)
        self._log.tag_configure(
            "restored_header", foreground=tcm_gui.theme.FUNC_COLOR, font=self._log_restored_font
        )
        self._log.tag_configure("restored_rule", foreground=tcm_gui.theme.TAG_COLORS["debug"])
        # DEBUG records remain in the text buffer (copy/export and restored
        # sections stay intact), but Tk elides every span carrying this tag.
        # The checkbox below flips ``elide`` instantly.
        self._log.tag_configure("debug", elide=not self._log_show_debug)
        tcm_gui.theme.apply_selection(self._log)  # sel must outrank every tag above
        self._log_debug_var = tk.BooleanVar(self.root, value=self._log_show_debug)
        self._log_debug_cb = ttk.Checkbutton(
            self._log,
            text=_S.get("log.debug.toggle", "Debug"),
            variable=self._log_debug_var,
            command=self._on_log_debug_checkbox,
        )
        self._log_debug_cb.place_forget()
        self._log_debug_cb.bind("<Motion>", self._on_log_debug_motion, add="+")
        self._log_debug_cb.bind("<Leave>", self._on_log_debug_leave, add="+")
        self._log.bind("<Motion>", self._on_log_debug_motion, add="+")
        self._log.bind("<Leave>", self._on_log_debug_leave, add="+")
        self._log_menu = tk.Menu(self.root, tearoff=0)
        self._log.bind("<Button-3>", self._show_log_menu, add="+")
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
        # (e.g. ``_path_field`` tk.Entry) keeps normal copy behaviour.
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
        # Ctrl+Tab / Ctrl+Shift+Tab — cycle config tabs (page stack, no Notebook).
        self._bind_ctrl_tab(self.root)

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
        # Leave runs first: it flags a real leave so the link-hover handler
        # clears the row instead of arming the error tip's "Esc to close" hint.
        self._status_lbl.bind("<Leave>", self._on_status_leave, add="+")
        # Link hover → the full target in a row below the status text.  The row
        # persists for any in-widget motion (it is not itself a link) — only a
        # real Leave clears it, same persistence as the status text.
        bind_link_hover(self._status_lbl, self._show_link_hover, clear_on_off_link=False)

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
        self._init_plot_ui()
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
        """One text row in the log font — the minimum tree height."""
        try:
            import tkinter.font as tkfont

            return tkfont.Font(self._log, self._log.cget("font")).metrics("linespace")
        except Exception:
            return max(12, self._log_min_h() - 4)

    def _stage_tree_trigger_rect(self) -> tuple[int, int, int, int] | None:
        """Screen rect: the rail's full progress column (no vertical restriction)."""
        rail = getattr(self, "_rail", None)
        if rail is None:
            return None
        try:
            from tcm_gui._tab_rail import TabRail as _TR

            x0 = rail.winfo_rootx()
            y0 = rail.winfo_rooty()
            return x0, y0, x0 + tcm_gui.theme.scaled(_TR.PROG_W), y0 + rail.winfo_height()
        except Exception:
            return None

    def _stage_tree_trigger_rects(self) -> list[tuple[int, int, int, int]]:
        """All screen rects that show the tree: rail progress column and Run/Pause."""
        rects = [r for r in (self._stage_tree_trigger_rect(),) if r is not None]
        if (btn := getattr(self, "_run_btn", None)) is not None:
            try:
                if btn.winfo_ismapped():
                    x0, y0 = btn.winfo_rootx(), btn.winfo_rooty()
                    rects.append((x0, y0, x0 + btn.winfo_width(), y0 + btn.winfo_height()))
            except Exception:
                pass
        return rects

    @staticmethod
    def _in_rect(x_root: int, y_root: int, rect: tuple[int, int, int, int]) -> bool:
        """True iff the screen point lies inside *rect*."""
        x0, y0, x1, y1 = rect
        return x0 <= x_root <= x1 and y0 <= y_root <= y1

    def _pointer_in_rects(self, x_root: int, y_root: int) -> bool:
        """True iff the screen point lies in any tree trigger rect."""
        return any(self._in_rect(x_root, y_root, rect) for rect in self._stage_tree_trigger_rects())

    def _pcid_of(self, stem: str | None) -> str:
        """Canonical probe id for a config stem (stem itself on failure)."""
        if not stem:
            return "test"
        try:
            from tcm import format as _fmt

            return str(_fmt.to_pcid_from_name(_fmt.stem_to_pcid(stem)))
        except Exception:
            return str(stem)

    def _resolved_output_plan(self, stem: str | None):
        """Resolved ``tcm.plan.OutputPlan`` for a tab, or ``None``.

        The sheet's thin YAML may omit model defaults the worker resolves
        (``write.tsv.text_path``, generated NC paths).  Backfill a copy exactly like
        :meth:`_add_page` so the tree plan matches what the pipeline will
        actually produce instead of greying a live output as "disabled".

        ``_plan_memo`` is a per-operation cache (set by :meth:`_select_tab`):
        plan/subs/totals/proc all ask for the same tab during one remap, and
        re-resolving the config for each of them dominated the switch cost.
        """
        memo = getattr(self, "_plan_memo", None)
        if memo is not None and stem in memo:
            return memo[stem]
        try:
            from tcm import plan as _plan

            if (cs := self._pages.get(stem)) is None:
                result = None
            else:
                cfg = copy.deepcopy(cs._cfg)
                ensure_full_cfg(cfg)
                _fill_generated_out_paths(
                    cfg, _explicit_out_path_disables(getattr(self, "_yaml_paths", {}).get(stem))
                )
                result = _plan.resolve(cfg)
        except Exception:
            result = None
        if memo is not None:
            memo[stem] = result
        return result

    def _run_pcids(self) -> set[str]:
        """Distinct probe ids that a Run would process (muted tabs excluded)."""
        pages = getattr(self, "_pages", {})
        disabled = getattr(self, "_disabled_tabs", set())
        return {self._pcid_of(stem) for stem in pages if stem not in disabled}

    def _hang_log_path(self) -> Path | None:
        """Preferred hang-dump target: the newest hydra log dir of the current anchor.

        Read from the watchdog thread: plain attribute/filesystem access only, no Tk.
        ``None`` keeps the ``%TEMP%`` fallback.
        """
        anchor = getattr(self, "_last_scan_path", "") or ""
        if not anchor:
            return None
        try:
            from tcm import paths as tcm_paths

            base = Path(str(anchor))
            while not base.is_dir() and base != base.parent:
                base = base.parent
            log_root = tcm_paths.find_dir_raw_absolute(base) / "cfg_proc" / "log"
            if log_root.is_dir() and (runs := [d for d in log_root.iterdir() if d.is_dir()]):
                log_root = max(runs, key=lambda d: d.stat().st_mtime)  # current session's dir
            return log_root / "gui_hang.log"
        except Exception:
            return None

    def _stage_plan_for(self, stem: str | None) -> tuple[list[str] | None, list[str] | None]:
        """Config-derived ``(logical_stages, write_subplan)``; ``(None, None)`` on failure."""
        if (resolved := self._resolved_output_plan(stem)) is None:
            return None, None
        stages, subs = list(resolved.logical_stages), list(resolved.write_subplan)
        # Combine is a run-level pass over DISTINCT probes; a single-probe Run
        # never executes it, so do not plan a permanently pending Combine row.
        if Stage.COMBINE in subs and len(self._run_pcids()) <= 1:
            subs = [sub for sub in subs if sub != Stage.COMBINE]
            if not subs and Stage.WRITE in stages:
                stages = [stage for stage in stages if stage != Stage.WRITE]
        return stages, subs

    def _proc_plan_for(self, stem: str | None) -> tuple[list[str] | None, timedelta | None]:
        """Config-derived ``(proc_subs, dt_min_proc)``; ``(None, None)`` on failure."""
        try:
            resolved = self._resolved_output_plan(stem)
        except Exception:
            return None, None
        if resolved is None:
            return None, None
        return list(resolved.proc_subplan), resolved.dt_min_proc

    def _stage_totals_for(self, stem: str | None) -> dict[str, int]:
        """Planned denominators for substages that report numbered passes."""
        if (resolved := self._resolved_output_plan(stem)) is None:
            return {}
        totals = {}
        if Stage.PROC in resolved.logical_stages:
            totals["binning_raw"] = resolved.n_raw_bins
            totals["velocity"] = resolved.n_calc_bins
            totals["pressure"] = resolved.n_calc_bins
        write_subs = resolved.write_subplan
        if Stage.NC in write_subs:
            totals["NC"] = resolved.n_bins
        if Stage.TSV in write_subs and resolved.n_tsv_bins:
            totals["TSV"] = resolved.n_tsv_bins
        return totals

    def _journal_file_roots(self, stem: str | None) -> FileRoots:
        """Categorized directories that resolve relative journal file names.

        Output roots come from :class:`tcm.paths.PathLayout`, so a relative
        ``write.tsv.text_path`` resolves at ``proc_dir`` as documented — never at the
        process cwd, which is often the ``_raw`` anchor.
        """
        try:
            from tcm import paths

            cs = self._pages.get(stem)
            cfg = getattr(cs, "_cfg", None) or {}
            layout = paths.PathLayout.from_cfg(cfg)
        except Exception:
            _lf.debug("Journal file roots: output layout unavailable for {}", stem)
            try:
                from tcm import paths

                raw = (str(paths.find_dir_raw_absolute(Path(self._path_field.get()))),)
            except Exception:
                raw = ()
            return FileRoots(raw=raw)
        input_roots: tuple[str, ...] = ()
        if value := to_omegaconf.select_path(cfg, "raw.path"):
            input_path = Path(str(value))
            input_roots = (str(input_path if input_path.is_dir() else input_path.parent),)
        db_roots = tuple(
            str(path.parent)
            for entity in paths.NC_DEFAULT_ENTITIES
            if (path := getattr(layout, entity, None)) is not None
        )
        return FileRoots(
            raw=(str(layout.raw_dir),),
            input=tuple(dict.fromkeys(input_roots)),
            text=(str(layout.text),),
            db=tuple(dict.fromkeys((*db_roots, str(layout.proc_dir)))),
        )

    def _planned_files_for(self, stem: str | None, pcid: str) -> PlannedFiles:
        """Config-derived paths the current tab intends to produce."""
        try:
            cs = self._pages.get(stem)
            if cs is None:
                return PlannedFiles()
            cfg = copy.deepcopy(cs._cfg)
            ensure_full_cfg(cfg)
            _fill_generated_out_paths(
                cfg, _explicit_out_path_disables(getattr(self, "_yaml_paths", {}).get(stem))
            )
            return planned_files(cfg, str(pcid))
        except Exception:
            _lf.debug("Planned files unavailable for {} / {}", stem, pcid, exc_info=True)
            return PlannedFiles()

    def _install_planned_files(
        self, st: StageTree, stem: str | None, pcid: str, *, refresh: bool = False
    ) -> None:
        """Install one tab's planned paths; log only when the plan changes.

        Tree hover/show calls this repeatedly, so the previous value is the
        change detector — an unchanged plan must stay silent.
        """
        planned = self._planned_files_for(stem, pcid)
        st.set_planned_files(planned.all, raw_nc=planned.raw_nc, groups=planned.by_stage, refresh=refresh)
        key = (str(stem), str(pcid))
        state = getattr(self, "_planned_state", None)
        if state is None:
            state = self._planned_state = {}
        if state.get(key) != planned:
            state[key] = planned
            _lf.debug(
                "Stage tree {}: planned input={}, NC={}, raw NC={}, TSV={}, VSZ={}",
                pcid,
                len(planned.input),
                len(planned.nc),
                len(planned.raw_nc),
                len(planned.tsv),
                len(planned.vsz),
            )

    def _ensure_stage_tree(self, pcid: str) -> StageTree | None:
        """Create the single hidden tree widget on first use."""
        if (st := getattr(self, "_stage_tree", None)) is not None:
            return st
        try:
            st = StageTree(
                self.root,
                pcid=str(pcid),
                on_pick=self._on_tree_pick,
                on_layout=self._place_stage_tree,
                on_header_click=self._cycle_stage_tree_config,
            )
            st.place_forget()
            self._stage_tree = st
            self._bind_stage_tree_hover(st)
            return st
        except Exception:
            self._stage_tree = None
            return None

    def _planned_load_work(self, stem: str | None) -> int:
        """Pre-Run Load chunk plan for *stem* (scan sidecar → cheap file sample)."""
        if stem is None:
            return 0
        try:
            cs = self._pages.get(stem)
            cfg = getattr(cs, "_cfg", None) or {}
            read_cfg = to_omegaconf.select_path(cfg, "raw") or {}
            path = read_cfg.get("path")
            if not path:
                return 0
            key = str(path)
            rt = getattr(self, "rt", None)
            chunks = getattr(rt, "scan_chunks", None) if rt is not None else None
            if chunks and key in chunks:
                return int(chunks[key])
            from tcm import csv_load

            return csv_load.planned_chunks_for_path(
                path,
                read_cfg,
                read_cfg.get("text_type"),
                read_cfg.get("blocksize", config.ReadConfig().blocksize),
            )
        except Exception:
            _lf.debug("Pre-Run Load chunk plan unavailable for {}", stem, exc_info=True)
            return 0

    def _point_stage_tree(
        self,
        stem: str | None,
        pcid: str,
        *,
        plan: Sequence[str] | None = None,
        write_subs: Sequence[str] | None = None,
        sub_totals: dict[str, int] | None = None,
        fresh: bool = False,
        restore: bool = True,
        proc_subs: Sequence[str] | None = None,
        dt_min_proc: timedelta | None = None,
        load_work: int | None = None,
    ) -> None:
        """Point the single tree widget at *pcid*; optionally replay history.

        *fresh* replaces the tree with the current plan only (live Run follow);
        otherwise each stage retains its restored state colors.  Planned
        denominators make pending numbered rows render ``0/T``; *load_work*
        seeds Load›Read before Run publishes its authoritative chunk count.
        """
        self._stage_tree_pcid = str(pcid)
        totals = self._stage_totals_for(stem) if sub_totals is None else sub_totals
        proc_fn = getattr(self, "_proc_plan_for", None)
        derived_proc, derived_dt_min = proc_fn(stem) if callable(proc_fn) else (None, None)
        proc_subs = proc_subs if proc_subs is not None else derived_proc
        dt_min_proc = dt_min_proc if dt_min_proc is not None else derived_dt_min
        if load_work is None:
            load_work = getattr(self, "_planned_load_work", lambda _stem: 0)(stem)
        if (st := self._ensure_stage_tree(pcid)) is None:
            return
        if getattr(st, "pcid", None) != str(pcid):
            st.set_pcid(str(pcid))
        st.heading("#0", text=str(stem or pcid))
        with suppress(Exception):
            st.file_roots = self._journal_file_roots(stem)
        if fresh:
            st.reset(
                plan,
                write_subs,
                totals,
                proc_subs=proc_subs,
                dt_min_proc=dt_min_proc,
                load_work=load_work,
            )
            self._stage_tree_source = "live"
            _lf.debug(
                "Stage tree {}: live {}",
                pcid,
                _stage_plan_text(plan, write_subs, proc_subs, dt_min_proc, totals),
            )
        elif plan is not None:
            st.set_plan(
                plan,
                write_subs,
                totals,
                proc_subs=proc_subs,
                dt_min_proc=dt_min_proc,
                load_work=load_work,
                preserve_counts=True,
            )
        if (install := getattr(self, "_install_planned_files", None)) is not None:
            install(st, stem, pcid)
        else:  # minimal test hosts may inject only ``_planned_files_for``
            planned = self._planned_files_for(stem, pcid)
            st.set_planned_files(
                getattr(planned, "all", planned),
                raw_nc=getattr(planned, "raw_nc", ()),
                groups=getattr(planned, "by_stage", None),
            )
        if restore and not fresh:
            self._restore_stage_tree(
                plan,
                write_subs,
                sub_totals=totals,
                proc_subs=proc_subs,
                dt_min_proc=dt_min_proc,
            )

    def _show_stage_tree(self, stem: str | None = None) -> None:
        """Show the tree, optionally for the progress segment under the pointer.

        A progress-column hover names its config explicitly; Run/Pause and the
        selected-tab rules apply only when no progress target is active.
        """
        self._cancel_stage_tree_job("_stage_tree_show_job")
        self._cancel_stage_tree_job("_stage_tree_hide_job")
        if not getattr(self, "_yaml_paths", {}):
            return
        hover_stem = stem if stem is not None else getattr(self, "_stage_tree_hover_stem", None)
        known = {
            key for attr in ("_tab_of", "_pages", "_yaml_paths") for key in getattr(self, attr, {}) or ()
        }
        if hover_stem is not None and known and hover_stem not in known:
            hover_stem = None
        if hover_stem is not None:
            run_active, stem, pcid = False, hover_stem, self._pcid_of(hover_stem)
        else:
            run_active = bool(getattr(self, "_run_active", False))
            stem = (
                getattr(self, "_run_followed_cfg", None) or getattr(self, "_current", None)
                if run_active
                else getattr(self, "_current", None)
            )
            pcid = self._pcid_of(stem)
        if (st := self._ensure_stage_tree(str(pcid))) is None:
            return
        plan, subs = self._stage_plan_for(stem)
        totals = self._stage_totals_for(stem)
        proc_fn = getattr(self, "_proc_plan_for", None)
        proc_subs, dt_min_proc = proc_fn(stem) if callable(proc_fn) else (None, None)
        load_work = getattr(self, "_planned_load_work", lambda _stem: 0)(stem)
        # A tree already showing this probe's plan keeps its live/restored
        # state: hide/show must not replay the journal and wipe counters.
        keep = (
            str(st.pcid) == str(pcid)
            and st.plan_matches(
                plan,
                subs,
                totals,
                proc_subs=proc_subs,
                dt_min_proc=dt_min_proc,
                load_work=load_work,
            )
            and getattr(self, "_stage_tree_source", None) in ("live", "restore")
        )
        if keep:
            st.heading("#0", text=str(stem or pcid))
            if (install := getattr(self, "_install_planned_files", None)) is not None:
                install(st, stem, pcid, refresh=True)
            else:  # minimal test hosts may inject only ``_planned_files_for``
                planned = self._planned_files_for(stem, pcid)
                st.set_planned_files(
                    getattr(planned, "all", planned),
                    raw_nc=getattr(planned, "raw_nc", ()),
                    groups=getattr(planned, "by_stage", None),
                    refresh=True,
                )
        elif run_active:
            # A Run owns the tree: never replay the journal into a config
            # that is about to be (or is being) reprocessed.
            self._point_stage_tree(stem, str(pcid), plan=plan, write_subs=subs, sub_totals=totals, fresh=True)
        else:
            self._point_stage_tree(
                stem, str(pcid), plan=plan, write_subs=subs, sub_totals=totals, restore=True
            )
        self._place_stage_tree(force=True)
        self._stage_tree_shown_state = True

    def _reader_for_pick(self):
        """Cached journal Reader; reopen when absent."""
        rd = getattr(self, "_reader", None)
        if rd is None:
            try:
                from tcm import paths

                from .. import journal

                data_dir = paths.find_dir_raw_absolute(Path(self._path_field.get()))
                rd = journal.Reader.open(data_dir)
                self._journal_error = ""
                self._reader = rd
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                if reason != getattr(self, "_journal_error", ""):
                    _lf.debug("Journal: cannot open reader — {}", reason)
                self._journal_error = reason
                rd = None
        return rd

    def _restore_stage_tree(
        self,
        plan: Sequence[str] | None = None,
        write_subs: Sequence[str] | None = None,
        *,
        sub_totals: dict[str, int] | None = None,
        log_level: int = logging.DEBUG,
        proc_subs: Sequence[str] | None = None,
        dt_min_proc: timedelta | None = None,
    ) -> None:
        """Rebuild the active tree from the journal (tab switch / scan).

        The current plan comes from the tab's config so stages that can no
        longer be produced stay visible as gray ``disabled`` history rows.
        *log_level* makes the scan-time restore visible while hover/tab
        restores stay at DEBUG.
        """
        st, pcid = getattr(self, "_stage_tree", None), getattr(self, "_stage_tree_pcid", None)
        if st is None or not pcid:
            _lf.log(log_level, "Stage tree: no widget/probe to restore")
            return
        self._stage_tree_source = "restore"
        with suppress(Exception):
            st.file_roots = self._journal_file_roots(getattr(self, "_current", None))
        try:
            stem = getattr(self, "_current", None)
            load_work = getattr(self, "_planned_load_work", lambda _stem: 0)(stem)
            if plan is None:
                plan, write_subs = self._stage_plan_for(stem)
            proc_fn = getattr(self, "_proc_plan_for", None)
            derived_proc, derived_dt_min = proc_fn(stem) if callable(proc_fn) else (None, None)
            proc_subs = proc_subs if proc_subs is not None else derived_proc
            dt_min_proc = dt_min_proc if dt_min_proc is not None else derived_dt_min
            totals = sub_totals
            if totals is None:
                totals_fn = getattr(self, "_stage_totals_for", None)
                totals = totals_fn(stem) if callable(totals_fn) else {}
            busy = bool(getattr(self.wk, "busy", False))
            rd = self._reader_for_pick()
            plan_text = _stage_plan_text(plan, write_subs, proc_subs, dt_min_proc, totals)
            if rd is None:
                if reason := getattr(self, "_journal_error", ""):
                    _lf.log(log_level, "Stage tree {}: journal unavailable — {}", pcid, reason)
                else:
                    _lf.log(log_level, "Stage tree {}: no cfg_proc/log journal", pcid)
                _lf.debug("Stage tree {}: {}", pcid, plan_text)
                st.reset(
                    plan,
                    write_subs,
                    totals,
                    proc_subs=proc_subs,
                    dt_min_proc=dt_min_proc,
                    load_work=load_work,
                    preserve_counts=True,
                    preserve_planned=True,
                )
            elif pcid not in getattr(rd, "probes", {}):
                known = ", ".join(rd.probes) or "none"
                _lf.log(
                    log_level,
                    "Stage tree {}: no stage history in {} (probes: {})",
                    pcid,
                    rd.latest,
                    known,
                )
                _lf.debug("Stage tree {}: {}", pcid, plan_text)
                st.reset(
                    plan,
                    write_subs,
                    totals,
                    proc_subs=proc_subs,
                    dt_min_proc=dt_min_proc,
                    load_work=load_work,
                    preserve_counts=True,
                    preserve_planned=True,
                )
            else:
                ps = rd.probes[pcid]
                # Combine is journaled once, under the probe active after the
                # loop; its explicit done marker is the run-level truth for
                # every probe's planned Combine row.
                run_combine_done = any(
                    seg.done and str(seg.name).lower() == Stage.COMBINE
                    for probe in rd.probes.values()
                    for ssegs in probe.subs.values()
                    for seg in ssegs
                )
                st.apply_snap(
                    ps,
                    rd.ended,
                    plan=plan,
                    write_subs=write_subs,
                    sub_totals=totals,
                    active=busy,
                    proc_subs=proc_subs,
                    dt_min_proc=dt_min_proc,
                    load_work=load_work,
                    preserve_counts=True,
                    run_combine_done=run_combine_done,
                )
                with suppress(Exception):
                    st.set_files_from_log(rd, pcid, self._journal_file_roots(stem))
                _lf.log(
                    log_level,
                    "Stage tree {}: restored from {} (ended={})",
                    pcid,
                    rd.latest,
                    rd.ended,
                )
                _lf.debug("Stage tree {}: {}", pcid, plan_text)
            if self._stage_tree_error_pcid == pcid:
                st.fail()
        except Exception:
            _lf.exception("Stage tree {}: restore failed", pcid)

    def _stage_tree_anchor(self):
        """The tksheet widget whose top-left corner anchors the stage tree."""
        stem = getattr(self, "_current", None) or getattr(self, "_run_followed_cfg", None)
        pages = getattr(self, "_pages", {})
        page = pages.get(stem) if stem and hasattr(pages, "get") else None
        for widget in (
            getattr(page, "sh", None),
            getattr(page, "sheet", None),
            page,
            getattr(self, "_sheet", None),
        ):
            if widget is not None and hasattr(widget, "winfo_rootx"):
                return widget
        return None

    def _place_stage_tree(self, force: bool = False) -> None:
        """Anchor the tree to the tksheet top-left; width fits row names."""
        st = getattr(self, "_stage_tree", None)
        if st is None or (not force and not self._stage_tree_shown):
            return
        try:
            root_h = self.root.winfo_height()
            line_h = self._stage_tree_line_h()
            anchor = self._stage_tree_anchor()
            if anchor is not None:
                x = anchor.winfo_rootx() - self.root.winfo_rootx()
                y = anchor.winfo_rooty() - self.root.winfo_rooty()
            else:
                x = self._rail.winfo_rootx() - self.root.winfo_rootx()
                y = self._log.winfo_rooty() - self.root.winfo_rooty()
            tree_space = max(line_h, root_h - y - 4)
            h = min(st.content_height(), tree_space)
            if self._stage_tree_h:
                h = min(max(h, self._stage_tree_h), tree_space)
            self._stage_tree_h = h
            max_w = max(tcm_gui.theme.scaled(80), self.root.winfo_width() - x - 4)
            tree_w = min(st.preferred_width(), max_w)
            st.column("#0", width=max(40, tree_w - 4), stretch=False)
            st.place(x=x, y=y, width=tree_w, height=h)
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
        self._cancel_stage_tree_job("_stage_tree_show_job")
        self._cancel_stage_tree_job("_stage_tree_hide_job")

    def _cancel_stage_tree_job(self, attr: str) -> None:
        """Cancel one pending show/hide job by attribute name."""
        _cancel_pending(self.root, self, attr)

    def _on_stage_tree_motion(self, event=None) -> None:
        # Allow a call without an event (e.g. after a Run finishes) by reading
        # the live pointer position, so the tree can arm itself without a
        # physical <Motion> event.
        if event is None:
            try:
                x_root, y_root = self.root.winfo_pointerxy()
            except Exception:
                return
        else:
            x_root, y_root = getattr(event, "x_root", None), getattr(event, "y_root", None)
            if x_root is None or y_root is None:
                try:
                    x_root, y_root = self.root.winfo_pointerxy()
                except Exception:
                    return
        if not getattr(self, "_yaml_paths", {}):
            return
        rects = self._stage_tree_trigger_rects()
        if not rects:
            return
        delay = getattr(self, "_log_status_fade_ms", 600)
        # The progress column is the only hover surface that changes the
        # shown config: each segment belongs to its own tab.
        progress_stem = _rail_progress_tab_at_screen(self, x_root, y_root)
        if progress_stem is not None:
            self._stage_tree_hover_stem = progress_stem
            self._cancel_stage_tree_job("_stage_tree_hide_job")
            if not self._stage_tree_shown:
                _schedule_pending(
                    self.root, self, "_stage_tree_show_job", delay, self._show_stage_tree_delayed
                )
            elif str(getattr(self, "_stage_tree_pcid", "")) != str(self._pcid_of(progress_stem)):
                # Moving along the bar must swap the visible tree immediately.
                self._show_stage_tree(progress_stem)
            return
        self._stage_tree_hover_stem = None
        if self._pointer_in_rects(x_root, y_root):
            self._cancel_stage_tree_job("_stage_tree_hide_job")
            if not self._stage_tree_shown:
                _schedule_pending(
                    self.root, self, "_stage_tree_show_job", delay, self._show_stage_tree_delayed
                )
            elif (pcid_of := getattr(self, "_pcid_of", None)) is not None and callable(
                show := getattr(self, "_show_stage_tree", None)
            ):
                # Run/Pause and empty progress area restore the default target.
                run_active = bool(getattr(self, "_run_active", False))
                stem = (
                    getattr(self, "_run_followed_cfg", None) or getattr(self, "_current", None)
                    if run_active
                    else getattr(self, "_current", None)
                )
                if stem and str(getattr(self, "_stage_tree_pcid", "")) != str(pcid_of(stem)):
                    show()
            return
        self._cancel_stage_tree_job("_stage_tree_show_job")
        if not self._stage_tree_shown:
            return
        # Off-region = outside every trigger and outside the tree itself.
        tree = getattr(self, "_stage_tree", None)
        if tree is not None:
            if self._within(self._pointer_widget(), tree):
                self._cancel_stage_tree_job("_stage_tree_hide_job")
                return
            try:
                x0, y0 = tree.winfo_rootx(), tree.winfo_rooty()
                tree_rect = (x0, y0, x0 + tree.winfo_width(), y0 + tree.winfo_height())
                if self._in_rect(x_root, y_root, tree_rect):
                    self._cancel_stage_tree_job("_stage_tree_hide_job")
                    return
            except Exception:
                pass
        _schedule_pending(self.root, self, "_stage_tree_hide_job", delay, self._hide_stage_tree_delayed)

    def _arm_stage_tree_hide(self) -> None:
        """Restart the auto-hide timer for a visible tree (tab selection)."""
        if not getattr(self, "_stage_tree_shown", False):
            return
        delay = getattr(self, "_log_status_fade_ms", 600)
        _schedule_pending(self.root, self, "_stage_tree_hide_job", delay, self._hide_stage_tree_delayed)

    def _show_stage_tree_delayed(self) -> None:
        self._stage_tree_show_job = None
        if not self._stage_tree_shown or getattr(self, "_stage_tree_hover_stem", None):
            self._show_stage_tree()

    def _hide_stage_tree_delayed(self) -> None:
        self._stage_tree_hide_job = None
        if getattr(self, "_stage_tree_shown", False):
            self._hide_stage_tree()

    def _log_debug_hot_rect(self) -> tuple[int, int, int, int] | None:
        """Screen rect of the log's top-right hover target (excludes scrollbars)."""
        log = getattr(self, "_log", None)
        if log is None:
            return None
        try:
            x1, y0 = log.winfo_rootx() + log.winfo_width(), log.winfo_rooty()
            y0 += self._run_overlay_drop()  # the checkbox moved with Run
            return (
                x1 - tcm_gui.theme.scaled(self._LOG_DEBUG_HOT_W),
                y0,
                x1,
                y0 + tcm_gui.theme.scaled(self._LOG_DEBUG_HOT_H),
            )
        except Exception:
            return None

    def _pointer_over_log_debug_cb(self) -> bool:
        """True while the pointer is inside the visible debug checkbox."""
        cb = getattr(self, "_log_debug_cb", None)
        if cb is None:
            return False
        try:
            if not cb.winfo_ismapped():
                return False
            x0, y0 = cb.winfo_rootx(), cb.winfo_rooty()
            return self._in_rect(
                *self.root.winfo_pointerxy(), (x0, y0, x0 + cb.winfo_width(), y0 + cb.winfo_height())
            )
        except Exception:
            return False

    def _pointer_in_log_debug_hot(self) -> bool:
        """True while the pointer is inside the log's top-right hot corner."""
        try:
            rect = self._log_debug_hot_rect()
            return rect is not None and self._in_rect(*self.root.winfo_pointerxy(), rect)
        except Exception:
            return False

    def _on_log_debug_motion(self, event: tk.Event) -> None:
        """Delayed show/hide for the debug checkbox, confined to its own corner."""
        if (rect := self._log_debug_hot_rect()) is None:
            return
        delay = getattr(self, "_log_status_fade_ms", 600)
        if self._in_rect(event.x_root, event.y_root, rect) or self._pointer_over_log_debug_cb():
            _cancel_pending(self.root, self, "_log_debug_hide_job")
            if not self._log_debug_cb.winfo_ismapped():
                _schedule_pending(self.root, self, "_log_debug_show_job", delay, self._show_log_debug_cb)
            return
        _cancel_pending(self.root, self, "_log_debug_show_job")
        if self._log_debug_cb.winfo_ismapped():
            _schedule_pending(self.root, self, "_log_debug_hide_job", delay, self._hide_log_debug_cb)

    def _on_log_debug_leave(self, _event: tk.Event) -> None:
        """Arm the hide delay when the pointer leaves either hot area."""
        _cancel_pending(self.root, self, "_log_debug_show_job")
        if self._log_debug_cb.winfo_ismapped():
            _schedule_pending(
                self.root,
                self,
                "_log_debug_hide_job",
                getattr(self, "_log_status_fade_ms", 600),
                self._hide_log_debug_cb,
            )

    def _show_log_debug_cb(self) -> None:
        """Place the checkbox at the log's top-right, shifted with Run."""
        self._log_debug_show_job = None
        cb = getattr(self, "_log_debug_cb", None)
        if cb is None:
            return
        try:
            pad = tcm_gui.theme.scaled(self._LOG_DEBUG_PAD)
            cb.place(relx=1.0, rely=0.0, x=-pad, y=pad + self._run_overlay_drop(), anchor="ne")
            cb.lift()
        except Exception:
            pass

    def _hide_log_debug_cb(self) -> None:
        """Hide the checkbox after the pointer leaves its corner."""
        self._log_debug_hide_job = None
        if self._pointer_over_log_debug_cb() or self._pointer_in_log_debug_hot():
            return
        cb = getattr(self, "_log_debug_cb", None)
        if cb is not None:
            try:
                cb.place_forget()
            except Exception:
                pass

    def _on_log_debug_checkbox(self) -> None:
        """Checkbox command — apply the state the user just selected."""
        self._set_log_debug(self._log_debug_var.get())

    def _toggle_log_debug(self) -> None:
        """Menu command — flip debug visibility."""
        self._set_log_debug(not self._log_show_debug)

    def _set_log_debug(self, visible: bool) -> None:
        """Instantly show/hide DEBUG spans; the buffer itself is never edited."""
        self._log_show_debug = bool(visible)
        self._log.tag_configure("debug", elide=not self._log_show_debug)
        self._log_debug_var.set(self._log_show_debug)
        if getattr(self, "_log_autoscroll", False):
            try:
                self._log.see("end")
            except Exception:
                pass

    def _populate_log_menu(self, selection: bool = False) -> None:
        """Rebuild the log context menu for the current state.

        *selection* is True only when the right click landed inside the current
        selection: the save entry then exports the selection (``-sel`` name).
        A stale selection elsewhere in the log must not switch the entry.
        """
        menu = getattr(self, "_log_menu", None)
        if menu is None:
            return
        menu.delete(0, "end")
        menu.add_command(
            label=str(
                _S.get(
                    "log.menu.hide_debug" if self._log_show_debug else "log.menu.show_debug",
                    "Hide debug messages" if self._log_show_debug else "Show debug messages",
                )
            ),
            command=self._toggle_log_debug,
        )
        menu.add_separator()
        for key, fallback, event in _LOG_MENU_SHORTCUTS:
            menu.add_command(
                label=str(_S.get(key, fallback)),
                command=lambda virtual=event: self._log.event_generate(virtual),
            )
        menu.add_separator()
        menu.add_command(
            label=str(
                _S.get(
                    "log.menu.save_selection" if selection else "log.menu.save",
                    "Save selection to file…" if selection else "Save to file…",
                )
            ),
            command=lambda sel=selection: self._save_log_to_file(selection=sel),
        )
        menu.add_command(label=str(_S.get("log.menu.clear", "Clear")), command=self._clear_log)

    def _log_selection_at(self, index: str) -> bool:
        """True when *index* lies inside the log's current selection."""
        log = getattr(self, "_log", None)
        if log is None or not (ranges := log.tag_ranges("sel")):
            return False
        idx = log.index(index)
        return any(
            log.compare(a, "<=", idx) and log.compare(idx, "<", b) for a, b in zip(ranges[::2], ranges[1::2])
        )

    def _show_log_menu(self, event: tk.Event) -> None:
        """Right-click menu for the log: debug toggle + working Ctrl shortcuts.

        A right-click on a file link replaces the log menu with the Windows
        Shell context menu for that file - unless the click lands inside the
        current selection: selected text is the target then (copy, save
        selection), so the ordinary log menu wins over the link menu.
        """
        url = None
        log = getattr(self, "_log", None)
        x, y = getattr(event, "x", 0), getattr(event, "y", 0)
        try:
            inside_selection = self._log_selection_at(f"@{x},{y}")
        except Exception:  # dead widget / odd coords - fall back to link logic
            inside_selection = False
        link_at_event = getattr(log, "_link_at_event", None)
        if not inside_selection and callable(link_at_event):
            try:
                url = link_at_event(event)
            except Exception:
                url = None
        if not inside_selection and not url and log is not None and hasattr(log, "link_at"):
            try:
                url = log.link_at(x, y)
            except Exception:
                url = None
        if url and str(url).lower().startswith("file:"):
            from tcm_gui._shell_context_menu import show_file_context_menu

            show_file_context_menu(url, event.x_root, event.y_root, log)
            return "break"
        self._populate_log_menu(selection=inside_selection)
        try:
            self._log_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self._log_menu.grab_release()

    def _fail_stage_tree(self) -> None:
        """Paint the active tree node red for a surfaced error (also on later hover)."""
        pcid = getattr(self, "_stage_tree_pcid", None)
        if not pcid and (cur := getattr(self, "_current", None)):
            try:
                from tcm import format as _fmt

                pcid = _fmt.to_pcid_from_name(_fmt.stem_to_pcid(cur))
            except Exception:
                pcid = cur
        self._stage_tree_error_pcid = pcid
        if (st := getattr(self, "_stage_tree", None)) is not None:
            try:
                st.fail()
            except Exception:
                pass

    def _cycle_stage_tree_config(self) -> None:
        """Cycle the visible stage tree to the next config's tab (wraps around)."""
        try:
            stems = list(getattr(self, "_tab_of", {}) or getattr(self, "_yaml_paths", {}) or {})
            if not stems:
                return
            st = getattr(self, "_stage_tree", None)
            current = None
            if st is not None:
                try:
                    current = str(st.heading("#0")["text"])
                except Exception:
                    current = str(getattr(st, "pcid", ""))
            if current not in stems:
                pcid = getattr(self, "_stage_tree_pcid", None)
                if pcid is not None:
                    for stem in stems:
                        try:
                            if str(self._pcid_of(stem)) == str(pcid):
                                current = stem
                                break
                        except Exception:
                            pass
            if current not in stems:
                current = getattr(self, "_current", None)
            idx = stems.index(current) if current in stems else -1
            nxt = stems[(idx + 1) % len(stems)]
            show = getattr(self, "_show_stage_tree", None)
            if callable(show):
                show(nxt)
            else:
                pcid = self._pcid_of(nxt) if hasattr(self, "_pcid_of") else nxt
                self._point_stage_tree(nxt, str(pcid))
        except Exception:
            _lf.exception("Stage tree config cycle failed")

    _on_stage_tree_header_click = _cycle_stage_tree_config
    _on_stage_tree_heading_click = _cycle_stage_tree_config
    _on_stage_tree_config_click = _cycle_stage_tree_config
    _next_stage_tree_config = _cycle_stage_tree_config
    _stage_tree_next_config = _cycle_stage_tree_config
    # Aliases: a finished Run re-checks the pointer using the same hover logic.
    _stage_tree_check_pointer = _on_stage_tree_motion
    _stage_tree_maybe_show = _on_stage_tree_motion
    _stage_tree_consider_pointer = _on_stage_tree_motion
    _stage_tree_handle_pointer = _on_stage_tree_motion
    _stage_tree_pointer_check = _on_stage_tree_motion
    _stage_tree_after_run = _on_stage_tree_motion
    _on_run_finished_stage_tree = _on_stage_tree_motion

    def _on_tree_pick(self, pcid, num, sub) -> None:
        """Stage-tree click: scroll to the item start, repeat-click cycles warnings."""
        try:
            name = (st := getattr(self, "_stage_tree", None)) and st.name_at(num) or ""
            key = (pcid, num, sub)
            start = self._log_index.start(pcid, name, sub) if name else None
            if start is None:
                if getattr(self, "_run_active", False):
                    return  # live Run never replaces the log
                if not self._load_restored_section(pcid, num, sub, name):
                    return
                first = True
                start = self._log_index.start(pcid, name, sub)
            else:
                first = self._last_tree_pick != key
            self._last_tree_pick = key
            self._jump_log(self._target_index(pcid, name, sub, start, first))
        except Exception:
            _lf.exception("Stage-tree pick failed: pcid={} stage={}", pcid, num)
        try:
            self._set_status(f"{pcid} stage {num}" + (f" {sub}" if sub else ""), raw=True)
        except Exception:
            pass

    def _target_index(
        self, pcid: str, name: str, sub: str | None, start: str | None, first: bool
    ) -> str | None:
        """First click → item start; repeated → next WARNING/ERROR, then done message."""
        if first or not start or not name:
            return start
        top = self._log.index("@0,0")
        warnings = self._log_index.warnings(pcid, name, sub)
        nxt = next((idx for idx in warnings if self._log.compare(idx, ">", top)), None)
        if nxt is not None:
            return nxt
        if warnings:
            # Nothing below the current viewport in warnings; fall through to done.
            pass
        dones = self._log_index.dones(pcid, name, sub)
        nxt = next((idx for idx in dones if self._log.compare(idx, ">", top)), None)
        if nxt is not None:
            return nxt
        if dones:
            return dones[-1]
        if warnings:
            return warnings[-1]
        return start

    def _jump_log(self, index: str | None) -> None:
        """Scroll to *index* and pause auto-scroll until the bottom is reached again."""
        if not index:
            return
        self._log_autoscroll = False
        self._log.yview(index)
        self.root.after_idle(self._check_log_scroll_position)

    def _load_restored_section(self, pcid: str, num: int, sub: str | None, name: str) -> bool:
        """Replace the log with the item's journal section; index it while inserting.

        Normal stages/sublevels load the *whole latest probe section* so the
        clicked row is shown in its run context; ``combine`` loads its
        occurrences from every probe.  Raw journal fields are re-rendered with
        the live log's ``time│func│message`` tags; the provenance header above
        one rule holds the auto-linked source file, and ``End of loaded log``
        closes the section above the final rule.
        """
        rd = self._reader_for_pick()
        if rd is None:
            return False
        combine = str(sub or "").lower() == "combine"
        end_file: Path | None = None
        end_idx: int | None = None
        if combine:
            spans = [sseg for probe in rd.probes.values() for sseg in rd.segments(probe.pcid, num, "combine")]
            lines = chain.from_iterable(rd.lines(span) for span in spans)
            source = spans[0].file if spans else None
            if spans:
                end_file = spans[-1].file
                end_idx = spans[-1].b
        else:
            span = rd.probe_segment(pcid)
            if span is not None:
                source = span[0]
                lines = rd.probe_lines(pcid)
                end_file = span[0]
                end_idx = span[2]
            else:
                spans = rd.segments(pcid, num, sub)
                source = spans[0].file if spans else None
                lines = chain.from_iterable(rd.lines(s) for s in spans)
                if spans:
                    end_file = spans[-1].file
                    end_idx = spans[-1].b
        if source is None:
            return False
        next_name = App._next_boundary_name(end_file, end_idx)
        self._log.config(state="normal")
        self._log.delete("1.0", "end")
        self._log_index.clear()
        linked = getattr(self._log, "insert_linked", None)
        root = getattr(self, "_allowed_dir", lambda: "")()

        def insert(text: str, tags) -> None:
            if linked:
                linked(text, tags, root)
            else:
                self._log.insert("end", text, tags)

        sep = self._restored_separator()
        # One rule above the provenance header; the closing rule at EOF is
        # preceded by a footer so the loaded block cannot pass for live output.
        insert(f"{sep}\n", "restored_rule")
        header = self._restored_header(rd, source, pcid, name, sub, combine, next_name)
        insert(header + "\n", "restored_header")
        for raw in lines:
            idx = self._log.index("end-1c")
            parts = raw.rstrip("\r\n").split("|", 3)
            if len(parts) == 4:
                ts, func, level, msg = parts
                tag = level.strip().lower()
                if tag not in {"debug", "info", "warning", "error", "critical"}:
                    tag = "info"
                prefix, body = split_stage_prefix(msg)
                stage_start = bool(prefix) and tag in ("debug", "info")
                func_tags = ("func", "debug", "aligned") if tag == "debug" else ("func", "aligned")
                if stage_start:
                    stag = f"stage{stage_level(prefix)}"
                    # Timestamp keeps the record's level colour; only the message
                    # body may take the stage colour.
                    insert(f"{ts} ", (tag, "aligned"))
                    insert(f"{func}\t", func_tags)
                    insert(prefix, (stag, tag, "aligned"))
                    insert(f"{body}\n", (stag, tag, "aligned"))
                else:
                    insert(f"{ts} ", (tag, "aligned"))
                    insert(f"{func}\t", func_tags)
                    insert(f"{msg}\n", (tag, "aligned"))
            else:
                insert(raw, "info")
            self._log_index.add(idx, raw, parts[2] if len(parts) > 2 else "")
        insert(
            App._restored_footer(rd, source, pcid, name, sub, combine, next_name) + "\n", "restored_header"
        )
        insert(f"{sep}\n", "restored_rule")
        self._log.config(state="disabled")
        self._log_restored = True
        return True

    def _restored_separator(self) -> str:
        """Horizontal rule filling the log row — restored-section boundary."""
        try:
            import tkinter.font as tkfont

            width = max(1, self._log.winfo_width())
            char_w = max(1, tkfont.Font(self._log, self._log.cget("font")).measure("\u2500"))
            return "\u2500" * max(20, width // char_w)
        except Exception:
            return "\u2500" * 80

    @staticmethod
    def _restored_part(
        rd, pcid: str, name: str, sub: str | None, combine: bool, next_name: str = "Done"
    ) -> str:
        """Provenance ``part`` segment shared by the header and footer."""
        return f"{pcid} part till {next_name}"

    @staticmethod
    def _restored_header(
        rd, source: Path, pcid: str, name: str, sub: str | None, combine: bool, next_name: str = "Done"
    ) -> str:
        """``Loaded {file}›{pcid} part till {next_name} (Run #{latest})`` provenance."""
        from .._i18n import STRINGS as _S, fmt_status

        part = App._restored_part(rd, pcid, name, sub, combine, next_name)
        return fmt_status(
            _S.get("stage_tree.log_header", "Loaded {file}\u203a{part} (Run #{latest})"),
            latest=getattr(rd, "latest", "") or "?",
            file=source,
            part=part,
        )

    @staticmethod
    def _restored_footer(
        rd, source: Path, pcid: str, name: str, sub: str | None, combine: bool, next_name: str = "Done"
    ) -> str:
        """``End of loaded {file}›{pcid} part till {next_name} (Run #{latest})`` closing provenance."""
        from .._i18n import STRINGS as _S, fmt_status

        part = App._restored_part(rd, pcid, name, sub, combine, next_name)
        return fmt_status(
            _S.get("stage_tree.log_footer", "End of loaded {file}\u203a{part} (Run #{latest})"),
            latest=getattr(rd, "latest", "") or "?",
            file=source,
            part=part,
        )

    @staticmethod
    def _next_boundary_name(path: Path | None, end_idx: int | None) -> str:
        """Name of the boundary following the loaded span (or ``Done``)."""
        if path is None or end_idx is None:
            return "Done"
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                line = next(islice(fh, end_idx, end_idx + 1), None)
        except OSError:
            return "Done"
        if not line:
            return "Done"
        from tcm_gui.journal import parse_prefix as _parse, _MARK_RE

        m = _MARK_RE.search(line)
        if not m:
            return "Done"
        pf = _parse(m["prefix"])
        if not pf:
            return "Done"
        if "terminal" in pf:
            return "Done"
        from tcm.states import display_name as _dn

        if "sub" in pf:
            return _dn(pf["sub"])
        if "name" in pf:
            return _dn(pf["name"])
        if "pcid" in pf:
            return pf["pcid"]
        return "Done"

    def _bind_stage_tree_hover(self, tree) -> None:
        try:
            tree.bind("<Motion>", lambda e, t=tree: self._on_stage_tree_hover(t, e), add="+")
            tree.bind("<Leave>", lambda _e: self._set_status("", raw=True), add="+")
        except Exception:
            pass

    _STAGE_TREE_WARNING_HINT = "stage_tree.warning_hover_suffix"
    _STAGE_TREE_MISSING_HINT = "stage_tree.file_missing_hover_suffix"
    _STAGE_TREE_DISABLED_DEFAULT = (
        "not produced by the current configuration — historical stage only; click to open its log."
    )
    _STAGE_TREE_COUNT_DEFAULT = "{n}/{total} bins."
    _WARNING_TAGS = frozenset({"warning", "error", "critical", "interrupted"})

    def _with_stage_tree_hint(self, status, tree, item):
        """Append the warning-colored click hint for a warning/error row."""
        if not item or not (tags := tree.item(item, "tags")) or str(tags[0]) not in self._WARNING_TAGS:
            return status
        missing = any(not tree._path_exists(path) for path in tree.files_at(item))
        key = self._STAGE_TREE_MISSING_HINT if missing else self._STAGE_TREE_WARNING_HINT
        return f"{status} {hint}".strip() if (hint := _S.get(key)) else status

    @staticmethod
    def _stage_tree_hover_subject(key: str, fallback: str) -> str:
        """Localized subject for a row, e.g. ``NetCDF (NC) write:``."""
        return _S.get(f"stage_tree.hover_subject.{key}", fallback)

    def _on_stage_tree_hover(self, tree, event) -> None:
        try:
            from .._i18n import STRINGS as _S

            item = tree.identify("item", event.x, event.y)
            if item and (path := getattr(tree, "file_at", lambda *_: None)(item, event.x)) is not None:
                self._set_status(getattr(tree, "file_status_text", str)(path), raw=True)
                with suppress(Exception):
                    tree.configure(cursor="hand2")
                return
            with suppress(Exception):
                tree.configure(cursor="")
            if item:
                text = tree.item(item, "text")
                if tree.is_disabled(item):
                    reason = tree.disabled_reason(item)
                    subject = self._stage_tree_hover_subject(
                        reason, _S.get("stage_tree.hover_subject.stage", "Stage:")
                    )
                    status = f"{subject} {_S.get('stage_tree.hover_disabled', self._STAGE_TREE_DISABLED_DEFAULT)}".strip()
                elif ":" in item:
                    bare, n, total = tree.count_hint(item)
                    key = bare.lower()
                    subject = self._stage_tree_hover_subject(key, text)
                    if total <= 0:
                        # A restored green row may have no counter at all (for
                        # example Read after a single-pass scan); never show 0/0.
                        status = (
                            f"{subject} {body}"
                            if (body := _S.get(f"stage_tree.hover_count.{key}.no_total"))
                            else _S.get("stage_tree.sub_hover", "Sublevel within this stage: {name}").format(
                                name=text
                            )
                        )
                    else:
                        body = _S.get(f"stage_tree.hover_count.{key}") or _S.get(
                            "stage_tree.hover_count.bins", self._STAGE_TREE_COUNT_DEFAULT
                        )
                        dt_min = getattr(tree, "dt_min_proc", None)
                        dt_min_s = f"{int(dt_min.total_seconds())}s" if dt_min else "?"
                        status = f"{subject} {body.format(n=n, total=total, dt_min=dt_min_s)}"
                else:
                    status = _S.get("stage_tree.stage_hover", "Processing stage: {name}").format(name=text)
                status = self._with_stage_tree_hint(status, tree, item)
            else:
                pcid = getattr(tree, "pcid", "")
                status = _S.get("stage_tree.status", "Stage journal: {pcid}").format(pcid=pcid)
            # Row hints carry ``{#warning}`` markup; file paths above returned
            # early as raw text, so normal Markdown rendering is safe here.
            self._set_status(status)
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
