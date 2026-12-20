# GUI Dark / Light Theme

Companion pages: [GUI Architecture](architecture.md) · [GUI Internals](_index.md).

Three layers cooperate to render the entire GUI in a consistent dark or light
palette.  `theme.apply_theme_defaults(root)` runs once at startup (before any
widget is created) and orchestrates all three.

Startup flow:
```
App.__init__
  → UIScale(root)                 # tk scaling = platform × UI_SCALE + named font scaling
  → configure_ui(root)            # ttk theme selection (native/clam)
  → apply_theme_defaults(root)    # detect theme → mutate globals → ttk.Style → root.bg
  → _build()                      # widgets created with correct const values
    → PathField(sheet uses ENTRY_BG_FALLBACK at construction)
    → ConfigSheet created on scan
      → __init__: change_theme("dark") if THEME == "dark"
```

## UI_SCALE / FONT_SCALE — independent settings

`UI_SCALE` and `FONT_SCALE` are independent user-facing multipliers,
both defaulting to `1.0` (no change from platform defaults).

`UI_SCALE` scales **all** Tk geometry by setting `tk scaling` to
`platform_scaling × UI_SCALE`.  This affects every widget, padding, font,
and measurement uniformly — no per-widget configuration needed.

`FONT_SCALE` is an additional multiplier on named fonts only
(`TkDefaultFont`, `TkTextFont`, `TkMenuFont`, `TkHeadingFont`).
`FONT_SCALE=1.0` is a no-op.

| Setting | Effect |
|---------|--------|
| `UI_SCALE = 1.0` | all Tk geometry unchanged |
| `UI_SCALE = 1.5` | all Tk geometry × 1.5 (widgets, padding, fonts, measurements) |
| `FONT_SCALE = 1.0` | named font sizes unchanged |
| `FONT_SCALE = 1.2` | named font sizes × 1.2 (on top of UI_SCALE) |

Tk measurements returned by `dlineinfo`, `bbox`, `count ypixels` etc.
are already in the scaled coordinate system — no multiplier needed.

| Layer | What it styles | Mechanism |
|---|---|---|
| **theme globals** | Log tags, per-cell highlights, log ``tk.Text`` bg/fg, `MarkdownLabel` bg/fg, `tk.Frame`/`tk.Label` bg/fg | `_DARK` / `_LIGHT` palettes → `setattr` on theme module globals (`FUNC_COLOR`, `CELL_DEFAULT_VAL_FG`, `NODE_DEFAULT_VALS_FG`, `LINK_FG`, `LINK_SEL_FG`, `CODE_FG`, `CODE_BG`, `CODE_SEL_FG`, `CODE_SEL_BG`, `FG_DEFAULT`, `FRAME_BG_FALLBACK`, `ENTRY_BG_FALLBACK`, `CELL_NON_DATA_BG`, `THEME`) + `TAG_COLORS.update()` |
| **ttk.Style** | All `ttk.Frame`, `ttk.Label`, `ttk.Button`, `ttk.Entry`, `ttk.Notebook`, `ttk.Progressbar` | `theme._apply_ttk_dark(root)` → switches to ``clam`` theme (native themes ``vista``/``xpnative`` ignore ``Style().configure()`` for rendering), then ``ttk.Style().configure()`` with bg/fg from theme globals + ``style.map()`` for active/selected states; root window ``bg`` set directly |
| **tksheet** | Sheet canvas (table, header, index, scrollbars, selection) | `ConfigSheet.__init__` calls `self.sh.change_theme("dark")` when `theme.THEME == "dark"` + `scrollbar_theme_inheritance="default"` so tksheet's canvas scrollbars inherit the same ttk theme as `App.Vertical.TScrollbar`; `PathField` uses explicit `table_bg`/`table_fg` from theme at construction (no `change_theme` needed — headers/index/scrollbars hidden) |

## Text selection

Every text surface (`LogText`, `MarkdownLabel`, `_overall_lbl`, the PathField
`tk.Entry` editor) takes its selection look from the same tksheet palette the
sheet uses: `theme.apply_selection` reads `table_editor_select_bg` /
`table_editor_select_fg` from `theme.sheet_theme()` (`theme_dark` or
`theme_light_blue`, chosen by `THEME` exactly like `ConfigSheet.change_theme`).
It mirrors the background into `inactiveselectbackground` where the widget has
it (`Text`; these surfaces never hold focus, and Tk hides an unfocused selection
otherwise) and raises the `sel` tag above content tags, so a level/link colour
cannot drown the selected text.  If the pair ever falls below the WCAG AA
body-text ratio (4.5), `selection_colors` replaces the foreground with the most
contrasting colour already present in the palette.

A surface that is dark regardless of the app theme passes `mode="dark"` and
gets the dark palette always: the About header and its version line are black
(`theme_dark` table background), so their text and selection both come from the
dark palette; the metadata block below keeps the dialog surface.

## Widget-specific notes

| Widget | bg/fg source |
|---|---|
| `tk.Text` + `ttk.Scrollbar` (log) | `bg=theme.ENTRY_BG_FALLBACK`, `fg=theme.FG_DEFAULT`, `insertbackground=theme.FG_DEFAULT`; manual container replaces `ScrolledText` to get a real `ttk.Scrollbar`; selection via `theme.apply_selection` |
| Log scrollbar | `ttk.Scrollbar` with `style="App.Vertical.TScrollbar"` — matches tksheet via shared theme inheritance (`scrollbar_theme_inheritance="default"`) |
| `MarkdownLabel` (status) | `background=theme.FRAME_BG_FALLBACK`, `foreground=theme.FG_DEFAULT`; selection via `theme.apply_selection` |
| `ttk.Label` + `StageProgress` (§2 status row) | `ttk.Label` inherits `TLabel`; `_prog_stage` is the custom `StageProgress` frame pair (`_stage_progress.py`): the planned-but-not-done remainder is `TAG_COLORS["warning"]`, the completed fill is `DONE_FG` (green). It is not a `ttk.Progressbar`, so it does not inherit a native theme element. |
| `ConfigSheet` (tksheet) | `change_theme("dark")` + `scrollbar_theme_inheritance="default"` in `__init__`; `_apply_styles` uses `theme.resolved_frame_bg()` + `theme.FG_DEFAULT` |
| `PathField` (1×1 tksheet) | `table_bg=theme.ENTRY_BG_FALLBACK`, `table_fg=theme.FG_DEFAULT` — set at construction |
| `tk.Entry` (PathField editor) | explicit `ENTRY_BG_FALLBACK`/`FG_DEFAULT`/insert colour + `theme.apply_selection` (classic Entry: the ttk element ignores selection colours) |
| Root window + title bar | `root.configure(bg=...)` + `GetAncestor(winfo_id(), GA_ROOT)` to get real toplevel HWND (Tk's `winfo_id()` returns a child widget, not the DWM-controlled frame) + `DwmSetWindowAttribute(DWMWA_USE_IMMERSIVE_DARK_MODE=TRUE)` via `ctypes.WinDLL("dwmapi")` (Win32 only, Win11 22000+) |
| `ttk.Notebook` + tabs | `style.configure("TNotebook.Tab", ...)` + `style.map` for selected state |
| `ttk.Button` (Run) | `style.configure("TButton", ...)` + `style.map` for active/pressed |
| **Scrollbars** | Log `ttk.Scrollbar` + tksheet internal scrollbars | `App.Vertical.TScrollbar` ttk style configured in `_apply_ttk_dark` (dark) / default theme (light); tksheet uses `scrollbar_theme_inheritance="default"` so its canvas scrollbars inherit the same ttk theme as the App; log uses manual `ttk.Frame` + `tk.Text` + `ttk.Scrollbar` instead of `ScrolledText` (which uses an unstyled classic `tk.Scrollbar`) |

