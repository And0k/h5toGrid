# GUI Architecture

Optional Tkinter frontend wrapping `tcm.cli.call_in_raw_dir` in a background
thread.  No custom CLI parsing — Hydra handles all config keys natively via
`sys.argv` (see [CLI entry point](../../../readme.md)).

Companion pages: [GUI Widgets](widgets.md) · [GUI Help System](help_system.md) ·
[GUI Key Decisions with Rationale](decisions.md) — index: [GUI Internals](_index.md).

## Architecture

Module map (row) and layout, data flow, theme, i18n, rendering and mode topics.
The per-mixin maps moved to the package pages that mirror the source tree:
[GUI `app/` package](app.md) and [GUI `sheet/` package](sheet.md).

### `app/` package — see [GUI `app/` package](app.md)

The `App` mixin composition (`status`/`pages`/`metadata`/`run`/`engine`) lives in
[GUI `app/` package](app.md).

### `md_label.py`

`MarkdownLabel` (`tk.Text` subclass): Tk renderer for Markdown AST from `_md_parse`; `_current` holds parsed `Block` tuple (not raw text) — `set_text(text, raw=False, base=None)` parses Markdown by default so `STR["{role}.status"]` with `**bold**` renders bold; `raw=True` bypasses parsing for paths/keys that interpolate untrusted content (e.g. `tab.status` after `.format(path=...)`) **and disables bare-path auto-linking** (`_autolink` flag) — a path revealed in the status bar (e.g. a log-hover target) must display as plain text and never re-link into a hyperlink; `rerender()` replays `_render` without reparse; `mark_font_ready()` (enables auto-sizing without resizing), `fit_to_height` (rescales + enables), dynamic width (`_fit_width` via font metrics, `wrap="none"` → `wrap="word"`), auto-height (`_fit_height` on `<Configure>`), table tab-stop alignment.  **Inline links are first-class**: ``[text](url)`` spans carry the URL as their span tag; `_insert_inline` styles them with the ``link`` tag (`theme.LINK_FG` + underline, raised above base tags), the tag's `<Enter>`/`<Leave>` bindings switch the widget cursor to `hand2`, and `<Button-1>` forwards `(url, base)` to the `on_link` callback (App and the About dialog pass `open_md_link`, no lambdas); link ranges are recorded in `_links` and `link_at(x, y)` resolves the URL under a point.  `set_text(..., base=…)` stores the source doc's directory so relative link targets resolve on click — dwell/error tips and every debounced status apply (`_apply_status`) pass `_help.doc_path().parent`.  **Bare filesystem paths auto-link**: link-free spans are split by `_path_spans` using `tcm_gui._allowed_paths` — absolute paths beneath the `allowed_dir` provider value (App passes `lambda: self._path_field.get()`; `''`/`None` → any absolute path) become link spans: files (2–4 alnum extension) display shrunk to the file name, directories (existence-checked) in full — the full path rides in a `file:` URI tag; explicit `[text](url)` spans pass through untouched; path links register in `_links` like parser links (clicks + Ctrl+C hyperlink export).  **Link hover row**: `set_hover_line(text)` appends the link target as a **plain** raw span below the rendered text — paths never re-enter Markdown parsing (``_raw``-style names intact) and are **not re-linked** (no `link` tag, no click), the row survives same-content re-renders (font rescale), but `set_text` clears it on any *new* content; `''` removes it.  `bind_link_hover(widget, show)` / `make_link_hover_handler` (extracted from the About dialog) publish the URL under the pointer; the status-label use keeps the row for in-widget motion (`clear_on_off_link=False`), the About/log uses clear off-link.

### `_md_parse.py`

Pure Markdown parser (zero Tk dependency): `parse_inline()`, `parse_markdown()`, `split_table_row()`; AST types `Heading`/`Paragraph`/`CodeBlock`/`Table`/`Inline`.  Inline ``[text](url)`` links parse recursively — the **URL tag unions onto every nested span** of the link text (``[`code`](url)`` → ``(code, {code, url})``: code font under one clickable link) — so the renderer tells styles apart (their own font variants) from links (any other tag), and URLs are never measured as text.

### `worker.py`

Background thread: `call_in_raw_dir` for Scan and Run.
In simplified mode (`Runtime.full_mode`, set from `App._full_mode`) it injects
`out = SIMPLE_OUT_DEFAULTS` (`cli_cfg.py` — `dt_bins=[0]`,
`dt_bins_min_save_text=0`) into both compositions, so Scan writes those values
into the generated run YAMLs and Run re-applies them over YAMLs lacking the
override.  Skipped when `sys.argv[1:]` (the surviving launch-time overrides,
see [CLI integration](#cli-integration)) mentions `dt_bins` — CLI args win —
and in full mode, which keeps the `schema.ConfigOut_InclProc` defaults.

### `states.py` (tcm)

`ScanStage(StrEnum)` — scan lifecycle labels (`DEFAULT`, `SCAN`, `DONE`), value = `scan_stage.*` i18n key in `str.yaml`; `Stage(StrEnum)` — per-probe processing phase labels, value = display text

### `sheet/` package — see [GUI `sheet/` package](sheet.md)

Dirty tracking, the `ConfigSheet` composition root and its mixin contracts
live in [GUI `sheet/` package](sheet.md); `metadata_node`/`undo`/`popup`/`patch`
contracts are described alongside the other key GUI decisions in
[GUI Key Decisions with Rationale](decisions.md) and in their module docstrings.

### `_path_field.py`

1×1 tksheet for display + `ttk.Entry` overlay for editing — frame-anchored hover button, column-width tracking via `<Configure>`. Parent `scan_list` attaches the inherent numbered dropdown (`_numbered_dropdown.py`) to cell `(0, 0)`; the ordinal is shown in the existing path caption (`_path_lbl`), not a second widget. `_on_begin_edit` yields arrow-band clicks to tksheet (`_is_dropdown_expand` — same band `b1_release` checks) so the list expands; double-click / Return / typing / Ctrl+V (single click) keep the custom Entry; Ctrl+V opens it via _on_paste (tksheet's own paste is unbound). Structural invariant arrow-visible ⟺ no Entry open: edit start restores full-width layout (arrow scrolls off-screen), binder motion neither re-shrinks nor re-shows while `_editing`, expand restores the double-click-like full layout too (full width + `_orig_hide`, but keeping the edit text right-aligned like the custom Entry — only the list itself stays left-aligned; a frozen shrunk layout hid the value) and `_patched_hide` skips restore while `dropdown.open`. The caption toggles the list (`toggle_dropdown` — close when open, else expand). Every tksheet editor/dropdown close (Esc, FocusOut, click-away) re-scrolls the viewport to the value (`_patched_hide_editor_dropdown` — opening scrolls the 4096 px column left while right-aligned text stays far right, which showed a blank field until the next hover).

### `_numbered_dropdown.py`

Library-only (no demo): `NumberedPathDropdown(sheet, row, col, paths, number_label, default_text, on_select)` — display `N. path`, cell keeps the bare path. `set_paths()` on `scan_list`, `refresh()` after programmatic `set()` (bypasses `end_edit_cell`), selection strips `N. ` and rescans that anchor via `App._on_anchor_dropdown_select`. Attach uses `edit_data=False` (never rewrites the cell); selection writes the stripped path back into `event.value` (tksheet commits it after `selection_function`); `end_edit_cell` chains a prior handler (single slot); `set_paths([])` drops the dropdown. The list itself is tksheet's inherent dropdown with the overflow patch (`_dropdown_overflow.py`), opened via arrow click, path-caption click (`hand2` cursor once anchors arrive) or Up/Down on the cell (`PathField.expand_dropdown`, tksheet nav unbound on the 1×1 cell); the pick commits with `redraw=True` so the field updates synchronously.

### `_dropdown_overflow.py`

Instance-level monkey patch for tksheet dropdowns on tiny sheets: the path
field is 1×1 (~18 px) and tksheet embeds the list inside the canvas viewport
(measured list window: 1 px — opens but invisible). `enable_dropdown_overflow`
keeps tksheet's `Dropdown` intact and only replaces the canvas embedding with
`place()` in the sheet's toplevel (per-instance `MethodType` patch of
`open/hide/refresh_positions/newline_binding`, no installed-package edits).
Explicit geometry: not clipped by the sheet (always downward); width
`max(visible cell width, widest item + padding)` capped at the screen (the
*visible* cell width is the floor — a 4096 px column would span screens);
text always left-aligned; height fits *all* items (no six-item / 500 px cap),
capped at the window bottom (a `place()` child is clipped by its window —
short list whole, tall list scrolls);
recalculated after zoom/resize/editing — plus a forced row repaint after
placement. Editor arrows navigate the list: Up/Down/Prior/Next step the
highlight (`_step_open_list`, highlight-only like mouse hover — Return still
commits the editor text) and navigation-key releases skip filter research
(`_dropdown_editor_key_release`, else every release would snap back to the
text match).

### `_browse_button.py`

`BrowseOverlay` (widget core + `pending` state + `on_status`/`status_hint` hover-to-status-bar wiring), `BrowseButtonManager` (sheet-edit policy + injectable `editor_place`), `SheetHoverBinder` (MT motion → overlay show/hide with pending-aware veto), `bind_hover_browse` (hover policy for plain `Entry` fields off the sheet).  Dialog `initialdir` follows the user-visible reopen rule — see [Browse modes](../../user_guide/gui.md#browse-modes).

### `_cell_spec.py`

Hydra dataclass → ``CellSpec`` (bool/enum/text/number/date) for cell rendering.
Date helpers keep two contracts: `display_date` → GUI `YYYY-MM-DD HH:MM:SS`,
`iso_secs` → stored ISO-T seconds; `as_date` is the tolerant parser used by both.

### `_about.py`

About dialog: modal `tk.Toplevel` shown only when ready (`withdraw()` → build → single centering `geometry` → `deiconify()` → `_refit()` → `grab_set()` — no top-left corner flash). System title carries the runtime statuses via `about.title` template (`{name} — {mode}, HDF5: {h5}`). Two widgets — `_header` (`MarkdownLabel`: metadata as separate list items: description paragraph, Version, Company, Copyright, clickable repo URL; the meta label's links are plain markdown syntax — `[repo](repo_url)`, a clickable Company link `[company](company_url)` (`_company_label`), docs `[internet](docs_url) / [local](readme path)`, and the copyright's ``<email>`` auto-converted to a clickable `mailto:` link whose percent-encoded target is the RFC 5322 mailbox `Display Name <email>` (`_mailto_link` via `_EMAIL_LINK` — brackets dropped, the mail client shows the name; scheme routed by `open_md_link`'s external whitelist, `link_display` percent-decodes other URIs for hover) — styled, hover-cursored and clicked by `MarkdownLabel` itself (`on_link=open_md_link`), and the hover URL lands in the main status bar via `_on_header_motion` → `label.link_at(x, y)`);
docs widget `_docs_view` (`ttk.Treeview`, `show="tree"`, style `Docs.Treeview`): directory-nested parents (each filesystem folder is a node; a folder holding `_index.md` links that row to the index with no separate `_index.md` leaf, its label is the index title), doc titles as leaves, only the first level expanded by default (deeper folders start collapsed). Tree styling: themed like the main window — `background`/`fieldbackground` = `theme.ENTRY_BG_FALLBACK`, `foreground` = `theme.FG_DEFAULT` (folder nodes are NOT the gray default), selected row = `mix_hex(entry_bg, NODE_DEFAULT_VALS_FG, 0.3)`; row font = ⅔ of the theme `Treeview` font (`_docs_font`), doc rows link-blue (`tag "doc"` via `theme.LINK_FG` — leaves and `_index.md`-linked parents alike; plain folder containers keep the default fg); `rowheight = linespace + 2` synced to that font so descenders ("g", "p") never clip against the next row. All theme colors read at BUILD time via the `theme.X` module attribute — `from .theme import NAME` would freeze the light palette bound before `apply_theme_defaults` mutates the globals.
**Manual word-wrap** (`_populate(width)`): treeview has no native row wrap AND Tk 8.6 items have no per-row `-height` → each extra wrapped line is its own continuation item (`iid = f"{path}#n"`); `_wrap_px` is a greedy word-wrap against `font.measure` with depth-aware budget `width − (_ICON_PX + depth × _INDENT_PX)`. `_iid_path` maps EVERY row segment (leaf + linked parent, first + continuations) to its file path → click/hover resolve uniformly; plain folders (no `_index.md`) only toggle expand.
**Auto scrollbar**: `yscrollcommand=_on_tree_yview` inspects the `(first, last)` fractions (Tk's own pattern) — `_docs_vbar` appears only while the tree can scroll and is `place`d in the tree's right padding strip (`_place_vbar`), so the tree box itself never shifts.
**Screen fit**: all clamping uses `const.work_area()` — per-monitor Win32 `MonitorFromWindow` + `GetMonitorInfo` `rcWork` (taskbar excluded; `SPI_GETWORKAREA` only knows the primary monitor), never `winfo_screenheight`. The main window uses `const.fit_to_workarea(root, *GEOMETRY)` at start (clamp + center + `maxsize`). The dialog stays vertically CENTERED on the work area: `__init__` centers the initial `_W×_H`; `_refit` re-centers on every fitted-height change (`y = top + max(need_gap, 0) // 2`) reading the position via `_pos()` (`wm_geometry()` — the same coordinate space `geometry()` writes; `winfo_x/y` semantics differ per platform); capped content pins to the work-area top. `_fit_label_height` +1-unit growth shifts the window up by `unit // 2` — fixed-y growth would drift the bottom off-center and past the screen. Header px via `_content_px` (tree collapsed to 1 row during measurement): request growing heights (`n_display + 8/16/24`), take the last display line's `dlineinfo` bottom (spacing tags included — never predicted from fonts); growth that stops increasing `winfo_height` = pack-squeeze → bail at the allocation. Docs px = display rows × row px calibrated from two `height` settings (DPI-safe). Chrome px = `_PADS` only (no separator between header and tree — the tree is visually distinct; never the window spare, which would feed back per reflow). `<Configure>` → `_on_resize`: width change >100px → full `_refit` (titles re-wrap at the new width); height-only change → re-glue the vbar. **Hover → main-window status bar**: `on_status` callback injected by `App._on_help` (`_set_status(msg, raw=True)`); header `<Motion>` shows the URL under the pointer (the label's `link_at`), tree `<Motion>` shows the hovered leaf's file path AND switches the widget cursor to `hand2` on leaves (`_on_tree_motion` with a state-deduped `tree.configure(cursor=...)`, `_on_tree_leave` restores it) — folders keep the default cursor; `<Leave>` clears, `_hover_status` dedups motion storms, dialog `<Destroy>` clears; `App` restores `status.ready` on the dialog's `<Destroy>`.
All chrome strings AND the meta VALUES are i18n via `STRINGS` `about.*` keys (`about.meta.description`/`about.meta.company` override build meta; `version_meta.json` stays EN for the exe version info; `©` copyright renders bare).
`parse_markdown` merges consecutive lines into one paragraph, so each header field must be its own block. `<<Copy>>` → `copy_rich` from the _header. `discover_docs` returns `(folder, title, path)` 3-tuples with titles Markdown-stripped via `_md_parse.plain_text` (treeview rows are single-font — `` `ticks` `` inside a ``# `` heading must not display literally), then `_lang_filter` keeps only the app language (`resolve_lang`): `en` → drop suffixed stems (`_lang_parts` splits the `_ru`-style `_([a-z]{2})$` suffix); other langs → per base name prefer the `_{lang}` version, else the unsuffixed original, else any translation. `_docs_tree()`/`_readme_doc_order()` follow the *UI-language* readme (``readme_Ru.md`` etc., English base as fallback), so a translation-only doc (e.g. `tcm_gui_walkthrough_Ru.md`, listed only in `readme_Ru.md`) keeps its subsection position instead of sinking to the tree tail; the same `_readmes` helper serves `local_readme()`. `_docs_tree()` builds the directory-nested hierarchy from real paths (`_readme_doc_order()` supplies sibling order only); text click on a title or linked parent opens `open_md_link(path)` while the disclosure indicator (`Treeitem.indicator` via `_click_target()`/`_hover_path()`) keeps native expand/collapse with a normal cursor — row text shows `hand2` — a localhost HTTP server serves the document to the system default browser, rendered client-side by vendored marked.js + MathJax (see [`tcm_gui/browser/`](../../../src/tcm_gui/browser/) below)

### `tcm_gui/browser/` — documentation browser

Local document browser subsystem. One localhost HTTP server (`127.0.0.1:<random-port>`) starts on first `open(path)` and is reused afterwards. Serves four document classes — markdown (marked.js + MathJax TeX — math tokenizers `MATH_INLINE`/`MATH_BLOCK` in [`web/viewer.js`](../../../src/tcm_gui/browser/web/viewer.js) extract `$…$`/`$$…$$`/`$`…`$` TeX spans *before* CommonMark parsing so `_`, `*`, `[]` inside formulas stay literal, then MathJax typesets the emitted spans; raw HTML is not sanitized, which is acceptable only because the viewer serves repo-controlled documents inside `allowed_roots` — revisit with DOMPurify if untrusted sources ever appear), source/text (highlight.js, `#L42` line anchors), images (`/api/asset`, native MIME) and external links (handed to the OS browser). Source files cover only repo-present languages (`server._SOURCE_LANG` mirrors [`web/viewer.js`](../../../src/tcm_gui/browser/web/viewer.js)).

Split: [`browser.py`](../../../src/tcm_gui/browser/browser.py) = public `DocumentationBrowser` + singleton (`get_documentation_browser()`); [`server.py`](../../../src/tcm_gui/browser/server.py) = `_Handler`/`_Server`, document classification and static locations; `web/` = first-party viewer page ([`index.html`](../../../src/tcm_gui/browser/web/index.html), [`viewer.js`](../../../src/tcm_gui/browser/web/viewer.js), [`viewer.css`](../../../src/tcm_gui/browser/web/viewer.css), bundled with the package). `_Handler` routes: viewer page at `/` `/index.html` `/viewer.js` `/viewer.css`, JSON `{kind, file, language, content}` at `/api/document?file=<path>` (415 for unsupported kinds), image bytes at `/api/asset`, vendored runtime under `/assets/` (suffix whitelist + root containment). The third-party runtime is generated into [`_build/browser-runtime/`](../../../_build/browser-runtime/) by [`browser/vendor.mjs`](../../../browser/vendor.mjs) (pixi `browser-runtime`; see that script header for the file map and the MathJax newcm font-package constraints — the stub must stay vendored AND `loader.paths["mathjax-newcm"]` pins it, else fonts fall back to the jsdelivr CDN). The frozen build bundles [`_build/browser-runtime/`](../../../_build/browser-runtime/) → `_build/browser-runtime` as PyInstaller datas; `open()` guards a missing runtime with `pixi run -e bin-optim-tcm browser-runtime`.  `open(path, anchor=…)` appends the URL-encoded `#anchor` fragment — the viewer's startup reads `location.hash` and scrolls to the GitHub-slug heading / `L42` line.  Module-level `open_md_link(url, base=None)` is the single dispatcher for every markdown link rendered in the GUI: whitelisted external schemes (`http/https/mailto/ftp/ftps/file:`) → `open_os_target` — the shared OS-associated-application opener (`os.startfile` / `open` / `xdg-open`; `file:` URIs are unquoted to their filesystem path first, UNC netloc restored); anything else is a local doc path (relative ones resolved against `base` — the source `.md`'s directory) → `DocumentationBrowser.open(path, anchor)`; failures are logged, never raised. Only files within `allowed_roots` (default: `resource_root()` — the whole `tcm` package, since docs cross-link files above `docs/`) are served. Browser-side JavaScript handles relative links (Windows paths) and anchors (`slugify`/`addHeadingIds` assign GitHub-style heading ids — `{#explicit-id}` suffix honored, punctuation dropped, each space → `-`, dupes get `-N`; `navigationSerial` guards stale fetches) — no new server starts for in-page navigation. Panel visibility is toggled by inline `display:"block"` (never `""`, which would fall back to the stylesheet's hidden state and blank the page).

### `_help.py`

Auto-extract config-cell help from [`config_reference.md`](../../reference/config_reference.md) tables (``HelpEntry``, ``help_for_path``, ``parse_reference``, ``doc_path``); index-stripping for arrays (``Ag[0]`` → ``Ag``); mode-tagged `###` sections with `####` detail sub-blocks; per-lang cache (`_CACHE` dict, not `lru_cache`); `detail=` kwarg for `#### Detailed` blocks.  ``doc_path()`` resolves the localized source doc — its directory is also the `base` for relative markdown links inside rendered bodies (dwell/error tooltips)

### `const.py`

Immutable user settings (`UI_SCALE`, `FONT_SCALE`, `TTK_THEME`, `COLOR_MODE`); `UIScale` (sets `tk scaling = platform × UI_SCALE` for uniform geometry scaling + named font multiplier via `FONT_SCALE`; `font()` returns scaled `TkDefaultFont` copy; `set_font(*widgets)` applies per-widget copies to any widget); `configure_ui` (ttk theme selection); `work_area` (per-monitor taskbar-excluded rect `(left, top, right, bottom)`, full screen fallback); `fit_to_workarea` (clamp + center; `<Map>` pass re-fits with measured chrome — Tk's `geometry` is the CLIENT rect while the work area bounds the OUTER window — and writes SIZE-ONLY geometry: an explicit `+x+y` stays stored in Tk which re-applies it on every later content-resize, teleporting the window back to its startup spot after the user moved it; its `deiconify()` doubles as the main window's first show — the root stays `withdraw()`n during `_build()` so the default 200×200 top-left mapping never reaches the screen); `tk_font_family`

### `theme.py`

Mutable runtime state: color globals (`FUNC_COLOR`, `FG_DEFAULT`, `NODE_DEFAULT_VALS_FG`, `CELL_DEFAULT_VAL_FG`, `LINK_FG`, `LINK_SEL_FG`, `CODE_FG`, `CODE_BG`, `CODE_SEL_FG`, `CODE_SEL_BG`, `FRAME_BG_FALLBACK`, `ENTRY_BG_FALLBACK`, `CELL_NON_DATA_BG`); `THEME`; `TAG_COLORS`; `widget_meta` registry; `STR` i18n surface; `get_widget_meta` (callable-resolving); `apply_theme_defaults` (dark/light via `COLOR_MODE` or Windows registry); `_apply_ttk_dark` (clam + dark ttk.Style); `_opt_into_dark_titlebar` (`DwmSetWindowAttribute`); `tk_color_to_rgb`/`tk_color_to_hex`; `resolved_frame_bg`/`resolved_entry_bg`

### `cli_cfg.py`

`CFG_DEFAULTS` (config-tree defaults) + `COEF_SHAPES` (auto-derived) + `COEFS_TYPE` — all derived from `Config` via `get_type_hints`, no per-section imports

### `progress_bridge.py`

`GuiTqdm` (tqdm replacement) + module-level runtime injection + `set_cfg`/`get_cfg` per-config attribution + `stage_desc` feeding both `progress_overall` and `ProgressBank`

### `log_bridge.py`

`install()` once at App startup → root logger captures GUI-thread AND worker logs → `QueueHandler` (consecutive dedup + emit-time text freeze) → `tk.Text` drain.  `emit` degrades gracefully: a record whose message cannot survive stdlib `%`-formatting (a `{}`-style string on a plain logger, or a stray `%` in user content) still reaches the queue with its raw text — a logging bug must never crash the GUI callback that produced it.  `drain` also renders `exc_info` records' full traceback (`traceback.format_exception`) so worker-side `lf.exception(...)`/`exception(...)` errors surface their exact location (file:line of each frame) in the GUI log instead of only in the console.  **`LogText`** (the App log widget) renders message/traceback chunks through `insert_linked(text, tags, root)` — bare paths under the `root` allowed dir (App passes the path field's current value) become links via `tcm_gui._allowed_paths`: files display shrunk to the file name, directories (existence-checked on disk) in full.  Link chunks carry the shared `loglink` visual tag plus a per-target data tag `link:<file: URI>` — the "tag IS the URL" convention of `_md_parse` spans, so `link_url_at(index)` is a one-line `tag_names` lookup with no index bookkeeping; clicks route through `open_md_link` → the OS-associated application.  `drain` duck-types `insert_linked` (plain fallback for dummy widgets).  Log hover: `_on_log_motion` checks `link_at(x, y)` first — the status bar shows the full target (`link_display` decodes `file:` URIs; files render shrunk in the log, so hover reveals the path) and wins over the row status; `_on_log_status_fade` skips clearing while a link is hovered

### `_rtf_clipboard.py`

`Ctrl+C` on log → RTF + HTML + plain text on clipboard (colors preserved; `MarkdownLabel` and `LogText` links → RTF `HYPERLINK` fields / HTML anchors via their `link_url_at` hooks)

### `runtime.py`

Shared state: queues, `ProgressState` (with one-shot `clear_and_reset`/`consume_clear`), `ProgressBank`, `PauseGate`, persistent `queue_handler` reference

### `_tab_rail.py`

Vertical tab rail: progress column + tab column, configs stacked top→down.  No `ttk.Notebook` — a page stack + `tkraise()` gives zero-theme page switching.  Hover via `on_hover` callback, per-cell fill animation (lerp), content-based vertical sizing (waterfill on shortage, even split on extreme shortage, capped grow on surplus).  `set_disabled` — inert rail: dim text, hidden selection accent, click veto, no `hand2` cursor (simple mode before the first successful scan; survives `clear()`/`add_tab` rebuilds).  Tab order == `_on_scan_ok` collected order (== `cfgs` dict order); the first tab is selected right after all pages exist — never inside `_add_page`, because a page gridded later stacks ABOVE an earlier `tkraise()`'d one, so a mid-loop raise would leave the visible page on the LAST tab while the rail highlights the first

### `progress_bank.py`

Per-configuration progress: fixed stage weights → overall fraction.  Thread-safe: workers mutate under lock, the GUI polls `snapshot_all()`.  States: pending/running/done/error; `canon_stage()` maps free-form descriptions to canonical stages |

## Data flow

### Scan

```
Browse / Enter input.path
  → app._clear_log (flush queue + clear tk.Text log)
  → app._scan → worker._scan (thread)
    → call_in_raw_dir(processing.run,
        input={path: live-path-field},
        return_="<cfg_from_args>")
       → processing.run:
           if input.path.suffix in (.yaml, .yml):
               yaml_path = path.stem → skip discovery → filter by stem
           else: discovery → gen_metadata → process_loading_yaml
         → run_processing: main_init → return DictConfig (early exit)
         → collected [(stem, yaml_path, DictConfig)]
       → return (processed_pcids, failed_pcids, last_cfg, collected)
     → result_queue.put(("scan_ok", result))
   → app._poll_results → _on_scan_ok
     → one tab per config (stem) with ConfigSheet (clean snapshot taken)
     → after ALL pages exist: _select_tab(first tab) — rail indicator + raised page
```

### Run

```
Edit coefs in tabs → tab title gets "*" (dirty indicator, polled 300ms)
  → click Run
    → app._clear_log (flush queue + clear tk.Text log)
    → app._write_coefs per tab (skips tabs where is_dirty == False)
      → config_yaml.update_run_yaml(yaml_path, patch)
      → cs.mark_clean() → removes "*"
    → worker._run (thread)
      → call_in_raw_dir(processing.run,
          input={path: "<dir>/cfg_proc/run/(stem1|stem2).yaml"})
        → processing.run: yaml_path filter → process_loading_yaml
          → run_processing: full pipeline (load → coefs → process → persist)
          → return (processed_pcids, failed_pcids, last_cfg, collected)
      → result_queue.put(("run_ok", result))
    → app._poll_results → _on_run_done → reset bars → reload processed tabs
```

### Post-Run tab reload

`app.reload.reload_tabs_after_run` rebuilds each successfully processed tab from its
updated run YAML. `compose_reload_cfg` merges the on-disk YAML over the scan-time sheet config
and drops consumed `input.calib`; tabs with unsaved edits or unprocessed/failed probes are
skipped. Full mode backfills structured defaults and device metadata is re-resolved, while stale
`sync_status` is omitted until the next scan.

### Pause / Resume

```
Click Run while processing → PauseGate
  → pause(): gate.clear()
    → QueueHandler.emit: gate.wait() blocks → log freeze
    → GuiTqdm.update: gate.wait() blocks → dask task freeze
  → resume(): gate.set() → both unblock
```

## Dark / light theme architecture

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

### UI_SCALE / FONT_SCALE — independent settings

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

### Widget-specific notes

| Widget | bg/fg source |
|---|---|
| `tk.Text` + `ttk.Scrollbar` (log) | `bg=theme.ENTRY_BG_FALLBACK`, `fg=theme.FG_DEFAULT`, `insertbackground=theme.FG_DEFAULT`; manual container replaces `ScrolledText` to get a real `ttk.Scrollbar` |
| Log scrollbar | `ttk.Scrollbar` with `style="App.Vertical.TScrollbar"` — matches tksheet via shared theme inheritance (`scrollbar_theme_inheritance="default"`) |
| `MarkdownLabel` (status) | `background=theme.FRAME_BG_FALLBACK`, `foreground=theme.FG_DEFAULT` |
| `ttk.Label` + `ttk.Progressbar` (§2 status row) | inherits from `ttk.Style` (TLabel/TProgressbar) — no explicit colors |
| `ConfigSheet` (tksheet) | `change_theme("dark")` + `scrollbar_theme_inheritance="default"` in `__init__`; `_apply_styles` uses `theme.resolved_frame_bg()` + `theme.FG_DEFAULT` |
| `PathField` (1×1 tksheet) | `table_bg=theme.ENTRY_BG_FALLBACK`, `table_fg=theme.FG_DEFAULT` — set at construction |
| `ttk.Entry` (PathField editor) | inherits from `ttk.Style("TEntry")` dark configuration |
| Root window + title bar | `root.configure(bg=...)` + `GetAncestor(winfo_id(), GA_ROOT)` to get real toplevel HWND (Tk's `winfo_id()` returns a child widget, not the DWM-controlled frame) + `DwmSetWindowAttribute(DWMWA_USE_IMMERSIVE_DARK_MODE=TRUE)` via `ctypes.WinDLL("dwmapi")` (Win32 only, Win11 22000+) |
| `ttk.Notebook` + tabs | `style.configure("TNotebook.Tab", ...)` + `style.map` for selected state |
| `ttk.Button` (Run) | `style.configure("TButton", ...)` + `style.map` for active/pressed |
| **Scrollbars** | Log `ttk.Scrollbar` + tksheet internal scrollbars | `App.Vertical.TScrollbar` ttk style configured in `_apply_ttk_dark` (dark) / default theme (light); tksheet uses `scrollbar_theme_inheritance="default"` so its canvas scrollbars inherit the same ttk theme as the App; log uses manual `ttk.Frame` + `tk.Text` + `ttk.Scrollbar` instead of `ScrolledText` (which uses an unstyled classic `tk.Scrollbar`) |

## i18n architecture

All user-visible strings are centralized in `str.yaml` (loaded once at startup
via `const.load_str()`, cached).  No hardcoded display text in `app/`,
`worker.py`, `_browse_button.py`, `_path_field.py`, `_tab_rail.py`, or
`sheet/` — every label, button text, dialog title, status message,
context menu item, and format template is read from the cached STR dict
at runtime.

### String categories in `str.yaml`

| Category | Key pattern | Example |
|----------|-------------|---------|
| Window chrome | `window.*`, `default_page.*` | `window.title: "TCM"` |
| Chrome tooltips / hover status | `{role}.tooltip`, `{role}.status` | `run.start: "Start processing"` |
| Browse dialog titles | `dialog.*` | `dialog.data_dir: "Browse data path"`, `dialog.filter_search: "Data & configs"` |
| Browse button labels | `browse.*` | `browse.dir_label: "…📁"` |
| Sheet context menu | `sheet.*` | `sheet.insert_col: "Add column"` (append-only extras are *Add*, never *Insert*) |
| Button labels | `run_btn.*` | `run_btn.pause: "Pause"` |
| Status / progress text | `status.*` | `status.ready: "Ready"` |
| Completion template | `overall_lbl.done_detail` | `" - Done {pct}% ({ok}/{n} ok)"` |
| Error prefixes | `error.*` | `error.scan: "Scan: {p}"` |
| PathField placeholder | `path_field.placeholder` / `path_field.placeholder_files` | `"D:/data"` / `"D:/data/_raw/(i*raw_file1[.]txt\|i*raw_file2[.]txt)"` |

### Locale switching

`LANG` in `const.py` controls language selection (same pattern as
`COLOR_MODE`):

| Value | Behavior |
|-------|----------|
| `"auto"` (default) | Detect from OS locale via `locale.getlocale()` → two-letter code (e.g. `"ru"`). Falls back to `"en"`. |
| `"en"`, `"ru"`, etc. | Explicit language code — loads `str_{lang}.yaml` |

Resolution: `const.resolve_lang()` → cached two-letter code.
Loading: `const.load_str()` → `str_{lang}.yaml` if exists, else `str.yaml`.
Result is cached — all modules calling `load_str()` get the same dict.

Modules that need i18n: `app/`, `worker.py`, `_browse_button.py`,
`_path_field.py`, `_tab_rail.py`, `sheet/` — each imports
`load_str` from `const`.

To add a language: create `str_{lang}.yaml` with the same keys as `str.yaml`.

### PathField placeholder

When the path field is empty, a dim-gray placeholder example is shown
(`path_field.placeholder` from str.yaml — simple directory hint).  Holding
**Shift** swaps to `path_field.placeholder_files` (advanced pattern syntax);
releasing Shift restores the simple one.  The swap only applies when the
placeholder is visible (cell empty) and no edit is active — it does not
alter `_has_placeholder` state.

`path_field.status` / `path_field.status_shift` are doc+STR: PathField reads
the config_reference `path_field` general short (pre-``####``) and appends
STR suffixes `path_field.status.dirs` (default) / `path_field.status.files`
(Shift-held variant) at init (`_status_body` — same augmentation as
`time_ranges.hover.*`); `_on_shift_press`/`_on_shift_release` swap the
status bar text alongside the placeholder. See [GUI Help System](help_system.md).

The placeholder clears on first keystroke or double-click edit, and
reappears when the field is committed empty.  `PathField.get()` returns
`""` while the placeholder is visible — the placeholder text is never
treated as user input.

### YAML config selection in PathField

When the PathField value ends with `.yaml`/`.yml`, `processing.run` detects
the suffix, derives `yaml_path` from `path_in.stem`, and skips data
discovery — loading only matching configs into tabs.  No GUI-side plumbing
needed — the detection happens in the CLI layer.

Callers pass
``input.path=<dir>/cfg_proc/run/(stem1|stem2).yaml``.  The
``.yaml`` suffix must be **outside** the alternation (``Path.stem`` strips
it); ``Path("(file1[.]yaml|file2[.]yaml)").stem`` gives
``"(file1[.]yaml|file2"`` — broken.  Correct: ``(file1|file2).yaml``.

See [config_reference.md `input.path`](../../reference/config_reference.md#input--data-source--its-initial-processing-parameters)
for the CLI equivalent.

### `states.py` enum values

`Stage` and `ScanStage` in `tcm/states.py` are `StrEnum` whose values travel
through `progress_overall` / `progress_stage` and are translated by the GUI
(`_translate_desc` → `_S.get(desc, desc)`, free-form text passes through):

| Enum | Value | Example |
|------|-------|---------|
| `Stage` | backend-owned display text | `LOAD = "load"` |
| `ScanStage` | `scan_stage.*` key in `str.yaml` — display text lives there only | `SCAN = "scan_stage.scan"` |

## Type-aware cell rendering

`ConfigSheet.load()` always receives the full `Config` dataclass as
`config_root` (both modes).  Each cell's type is resolved via
`_cell_spec.spec_for_path(config_root, path, Return)`:

| CellSpec.kind | Rendering | Example fields |
|---|---|---|
| `"bool"` | tksheet checkbox | `program.b_interact`|
| `"enum"` | tksheet dropdown | `program.return_` (7 `Return` values) |
| `"text"` | left-aligned | `input.path`, `out.text_path`, `program.log` |
| `"number"` | right-aligned (default) | `input.calib.azimuth_add`, coefs matrices |
| `"date"` | right-aligned | `datetime` fields |

The `path` stored in `_meta[iid]["path"]` is the dotted Hydra path (e.g.
`"program.return_"`, `"out.dt_bins"`).  Resolution walks the dataclass
tree using `dataclasses.fields` + `get_type_hints(include_extras=True)`.
`Annotated`, `Optional`, and `Union` are unwrapped by `_cell_spec._unwrap`.

## Full mode (Ctrl at startup or a committed path)

When `Ctrl` is held at startup, `App._full_mode = True`; holding `Ctrl` while
committing the search path (`_on_path_changed`), confirming any browse pick
(`BrowseOverlay.on_pick`), or committing a typed coefs path
(`_set_coefs_and_reload`) switches simplified → full one-way via
`_maybe_switch_to_full_mode` (no switch back), and
`ConfigSheet.load()` is called with `full=True`.  A browse click alone does
**not** switch: Esc/cancel changes no config, so simplified mode and its Ctrl
hint survive until a real commit.  A successful pick carries Ctrl held at
click time or while confirming (`BrowseOverlay`), so interacting with the
native dialog cannot cancel the escalation.  The switch
repaints the visible status without the suffix
(`_refresh_status_after_mode_switch`), so a hint rendered just before the
commit cannot linger in full mode.  The difference:

| Aspect | Simple mode (`full=False`) | Full mode (`full=True`) |
|--------|---------------------------|------------------------|
| Row builder | `_build_coefs` — only `input` section | `_build_full` — all config sections (missing sections/leaves backfilled from structured defaults via `cli_cfg.ensure_full_cfg`; `full_default_cfg()` feeds the pre-scan placeholder; internal keys — `_`-prefixed, `defaults`, `hydra` — never become rows) |
| Visible sections | `input.path`, `time_ranges`, `coefs` (coef source `input.coefs.path` shown inline in the `coefs` row), `calib` | `input`, `out`, `filter`, `program` |
| Editing before scan | Read-only (default page) | Editable |
| Config rail + `_overall_lbl` before scan | Dimmed + click-ignored (`set_disabled` / `_set_cfg_ui_disabled`) | Active |
| Editing after scan | Editable | Editable |
| Overlays before scan | Hidden (hover PathField, browse buttons) | Visible |
| Overlays after scan | Visible | Visible |

Both modes use identical type-aware cell rendering (see above).  The only
difference is **which rows are built**, not how cells are rendered.

Full-mode edits to `out`/`filter`/`program` persist on Run — and since the
generic reader (`tcm_gui/sheet./patch.py`) covers every non-skipped section,
`input.calib`/`input.time_ranges` edits persist in simple mode too:
`ConfigSheet.get_edited_full()` (thin delegate to `build_patch`) reads generic
rows back into a minimal changed-vs-defaults patch (empty = at-default,
omitted), and `App._write_coefs` merges it into the run YAML via
`config_yaml.update_run_yaml` (deep-merge, backup + `# @package _global_`
header preserved).  Typing comes from the Hydra structured-config dataclass
(`_leaf_kind`/`_elem_kind` via `resolve_dataclass_field`) — `out.dt_bins:
list[int]` round-trips as `int` (strict `parse_int_strict` drops float
spellings instead of writing `600.0`); `check:"sorted"` date rows are
validated + canonicalized before writing (`iso_secs` — ISO `T`-separated
seconds; a row with an unparseable cell is skipped with a warning, and
`ConfigSheet.is_dates_valid` gates the Run button — see
[config_tuning §Inverted time_ranges](../../reference/config_tuning.md#inverted-time_ranges));
`input.path`/`input.coefs`
(matrix/date/`dates` machinery), `metadata*` and `has_date` cells keep their
dedicated write paths (`is_skipped`).  `update_coefs_in_run_yaml` keeps its flat
`{coef: values}` contract and delegates to the same writer.

Containers are never editable: `_ins` defaults `max_col=0` ("no values on this
row"), so every edit gate (`_on_edit`, `_on_begin_edit_cell`, `_on_cell_select`)
rejects cells on section roots, dict parents (`input.calib`, `input.min`) and
2-D parents; only data rows state their width explicitly.  A container's cells
are therefore inert: the generic reader has no typed value at those paths, so an
editable-looking container cell would drop its edit silently on Run.  A disabled
row's cells double-click to expand/collapse it (`_redirect_overflow_double` →
`_is_container_row` → `sh.item(iid, open_=…)` with `undo=False`, the same
mechanism as tksheet's own tree-arrow click); date-only rows keep their
date-editor routing and `browse` rows their overflow redirect.  For every
parent node, a single click on its tree-view **label** also toggles
expand/collapse (`_on_tree_col_click`, bound on the RI canvas after tksheet's
own `b1_release` so the arrow keeps its native toggle and there is no double
toggle); clicking a leaf's label is inert.

In readonly mode (`set_readonly(True)`), `_on_begin_edit_cell` vetoes
editing and `_on_sheet_motion` suppresses hover overlays.  Calling
`set_readonly(True)` also tears down any active overlays immediately.  The
same startup branch calls `_set_cfg_ui_disabled(True)` — the rail and the
centered `_overall_lbl` (fg `theme.CELL_DEFAULT_VAL_FG`) join the inert look until a
new search (`_on_path_changed`) or a successful scan (`_on_scan_ok`) enables
them; a failed scan re-dims only while `_yaml_paths` is empty (tabs from an
earlier successful scan stay active).


## Progress

Three layers: per-config fills on the rail, overall description in `_overall_lbl`,
and the collapsible stage row — all driven by snapshots read every 300 ms in
`App._poll_progress`.

### Per-config fills — `ProgressBank` → `TabRail`

`ProgressBank` tracks each config's processing state (pending → running → done
/error) with stage-weighted fractional progress.  Stage weights are defined in
`progress_bank.WEIGHTS` (Processing dominates at 60%).  `canon_stage()` maps
free-form `stage_desc` text to canonical stages by 4-letter prefix.

Feeding:
- `cli.process_loading_yaml` calls `progress_bridge.set_cfg(stem)` per config
  so subsequent `stage_desc` / `GuiTqdm` ticks land in the correct bank cell.
- `stage_desc(desc)` (called at each processing phase boundary) updates
  `progress_overall` AND calls `bank.stage_start(current_cfg, canon_stage(desc))`.
- `GuiTqdm.update(n)` calls `bank.inner(current_cfg, n, total)` alongside
  `progress_stage.set`.

Rendering: `App._poll_progress` reads `bank.snapshot_all()` →
`rail.set_state(cfg, state, frac)` per config.  Aggregate % appended to
`_overall_lbl` text during run.  On completion, `bank.finish(stem, ok)` →
rail cell shows full fill (done) or error tint.

**Terminal states are final**: `stage_start` only acts on `pending`/`running`
cells.  Post-loop phases (h5 `combine`) still carry the last config's
attribution — without the guard their `stage_desc` would flip a `done` cell
back to `running` (fill regresses ~1.0 → 0.8), stalling the last config's
bar below 100% (`finish` already ran per-config and never repeats).
`run()` additionally detaches attribution via `progress_bridge.set_cfg(None)`
before combine (see [CLI Internals](../CLI.md) — Combine
attribution detach).

### Stage-level overlay — `progress_stage` + `GuiTqdm`

Per-item progress via `GuiTqdm` — a tqdm replacement that routes
`(n, total, desc)` to `progress_stage` (read by `App._poll_progress`).

Two code paths activate `GuiTqdm`:
- **Binning loop** (`physical.py`): `get_tqdm_class() or tqdm` — iterates bins,
  updating `progress_stage` per bin. GUI active → `GuiTqdm`, CLI → terminal tqdm.
- **Dask NC write** (`processing.py`): `TqdmCallback(tqdm_class=GuiTqdm)` —
  task-level progress during `.compute()` on dask arrays.

`physical.py` and `io.py` import `get_tqdm_class` with `try/except ImportError`
fallback (same pattern as `processing.py`'s `progress_bridge` import).

### Status bar layout (§2 + §6)

One gridded status row at row=1 plus one bottom-left overlay:

```
root
│
├── row=0: path field (§1)
│
├── row=1: status row (§2) — COLLAPSES when the stage progress is inactive
│   └── f1 (ttk.Frame)
│       ├── column=0 (weight=1): _overall_lbl (ttk.Label)
│       │   Spans the whole row when collapsed (anchor="center" — caption
│       │   centers across the full width).  anchor="w" while expanded.
│       │   ScanStage.DEFAULT → scan_stage.default → "Default configuration"
│       │   ScanStage.DONE → completion text + aggregated % from bank
│       │   During run: stage_desc text + " — 62%" from bank snapshot
│       ├── column=1: _prog_stage (ttk.Progressbar, length=220)      ┐ gridded
│       └── column=2: _prog_stage_text (ttk.Label, anchor="w")        ┘ together
│           Current stage description (or appended error line).  Both are
│           grid_remove'd when tot == 0 (and at build) — column 0 then
│           re-expands and the overall caption re-centers.
│
├── row=2: main area (§3)
│   └── _main (ttk.Frame)
│       ├── column=0: _rail (TabRail) — vertical tab rail
│       │   ├── progress column (PROG_W) — per-config fills top→down
│       │   └── tab column — rotated labels, selection accent, dirty `*`
│       └── column=1: _stack (ttk.Frame) — page stack, tkraise() switching
│   └── _run_btn (ttk.Button, place(in_=self._main, relx=1.0, rely=1.0, anchor="se"))
│       floats at main area bottom-right with scrollbar margin
│
├── row=3: log (§5, weight=1)
│   └── _log_frame (ttk.Frame)
│       ├── _log (tk.Text, row=0, weight=1)   ← scrolling log
│       └── _log_vbar (ttk.Scrollbar, row=0 col=1)
│
└── place(rely=1.0, relx=0.0, anchor="sw")  ← bottom-left
    └── _status_lbl (MarkdownLabel)
        wrap="none" by default; switches to wrap="word" only if
        content exceeds window width (_fit_width via font metrics).
        Width contracts to text width.
        Height = exact pixel via place_configure (dlineinfo walk).
        Font: ui.font() copy of TkDefaultFont (same as _log via set_font).
        mark_font_ready() enables auto-sizing; does NOT crush to bar height.
        (error tooltip is rendered here too)
```

**Expand / collapse** (gridded widgets never compete with the `_status_lbl`
overlay, so no z-order management is needed):
`_show_stage_progress()` grids bar + text into columns 1–2 and flips
`_overall_lbl` to `anchor="w"`; `_hide_stage_progress()` `grid_remove`s both
and restores `anchor="center"`.  Column 0 keeps `weight=1` in both states, so
the caption centers over the *entire* row when collapsed — the geometry
manager expresses the two layouts, not per-text `justify` tricks.

**Show delay**: the row is shown via `root.after(400, _show_prog_stage)`
— avoids flashing for very short operations.  Cancelled if `tot` drops to 0
before the delay fires.

### Status bar text — one-shot clear signal

The status `StringVar` is **not** owned by `_poll_progress`.  Explicit setters
control it:

| Setter | When | Widget | Text |
|--------|------|--------|------|
| `_fit_status_font` | startup, no CLI args | `_status_lbl` | `"Ready"` (calls `mark_font_ready()` — does NOT crush font to bar height; status auto-grows for multi-line content) |
| `_fit_status_font` | startup, CLI args | §2 stage row | `"Loading…"` (immediate, no delay) |
| `_on_path_changed` | browse button / Enter | §2 stage row | `"Loading…"` (immediate, no delay) |
| `processing.run` | scan phases | §2 stage row | "Discovering…", "Generating…", "Composing {stem}…" |
| `process_loading_yaml` | per-config | §2 stage row | "Composing {stem}…" (via `_pb`) |
| `_on_scan_ok` | scan completion | `_status_lbl` | `"Ready"` |
| `_on_run_done` | run completion | `_status_lbl` | `"Done — {pct}% ({ok}/{n} ok)"` |
| `_on_path_hover_in` | mouse enters path field | `_status_lbl` | hover hint |
| `_poll_progress` (clear flag) | probe boundary | `_status_lbl` | `""` (one-shot) |

`_poll_progress` only writes `""` when `progress_stage.consume_clear()`
returns `True` — a one-shot flag set by `ProgressState.clear_and_reset()`
at each probe boundary in `processing.run_processing`.  This prevents
aggressive clearing of "Ready", "Done …", and hover hints during idle
and inter-probe gaps, while still wiping stale stage text from the
previous probe.

### Scan phase: clock cursor + search lock

`AppEngineMixin._begin_scan` / `_end_scan` own a single scan-phase state
(`_scan_active`).  Start (path commit, anchor pick, startup CLI path)
sets the whole-window `watch` cursor — root + explicit-`xterm` surfaces
(`_log`, `_status_lbl`, `PathField.set_busy`) — and locks search actions
(`PathField.set_locked`, `NumberedPathDropdown.set_selectable(False)`).
End is in the `finally` of `_on_scan_ok` / `_on_scan_error`, i.e. after
every tab and its metadata are rebuilt, not when the worker thread exits.
The anchor dropdown stays expandable under the lock (items unselectable);
config sheets are untouched.  Run reuses only the lock (`_on_run` →
`_set_search_locked(True)`, released by `_on_run_done`/`_on_run_error`)
and **never** changes the cursor — the UI stays inspectable and metadata
editable.  `_on_path_changed` ignores late commits while a pipeline is
busy and restores `_last_scan_path`.

Decision matrix for `_status_lbl` clearing (``_any_hovering`` = ``_path_hovering``
or ``_nb_hovering`` or ``_chrome_hovering is not None`` or ``_browse_hovering``).  Stage `desc` is
written to `_prog_stage_text` (overlay) unconditionally — `_any_hovering`
only gates `_status_lbl` clearing.

| `progress_stage.tot` | `_clear_status` | `_any_hovering` | Action on `_status_lbl` |
|---|---|---|---|
| `> 0` | any | any | no-op — `desc` goes to overlay |
| `0` | `True` | `False` | **clear** — flag consumed |
| `0` | `True` | `True` | preserve — flag deferred |
| `0` | `False` | any | **preserve** — no-op |

### Chrome widget hover bindings

``_bind_chrome_hover`` (called once at end of ``_build``) adds
``<Motion>``/``<Leave>`` bindings to every widget registered by
``_register_chrome_help`` — Run button, progress bars, labels.  Widgets with
their own dedicated hover handling (``_path_field``, ``nb``, ``_log``) are skipped.

``_on_chrome_hover`` reads ``get_widget_meta(w, "status")`` (static string or
live callable) and writes to ``self._status``.  ``_on_chrome_leave`` clears
``_chrome_hovering`` so the poll cycle can resume writing status.

### Hover-hide for the stage progress row

Shown always while active; the row collapses only while the pointer is over
the bar **or** the stage text, or the user starts an editing interaction.
Root ``<Motion>`` (``_on_status_motion``) checks both widgets' live bboxes
(``_pointer_inside``) — bar and text hide together as one group
(``_stage_hovering``).

1. Pointer over a gridded stage widget → ``_stage_hovering`` is set and both
   widgets are ``grid_remove()``d (overall caption re-centers).
2. User starts editing → ``_hide_progress_widgets()`` sets the flag and
   collapses the row immediately.  Triggered by: tksheet cell edit begin
   (``ConfigSheet.on_edit_begin`` → fired from ``_on_begin_edit_cell`` and
   from the overlay-field hook ``_on_field_edit_start``), top PathField
   edit begin (``on_begin_edit``), PathField browse click
   (``on_browse_click``), and ConfigSheet browse button click
    (``BrowseButtonManager`` → ``BrowseOverlay.on_click``).  It also sets
    ``_status_hovering`` so hover hints don't replace the label while an
    editor holds focus; the freeze is released on edit-end
    (``on_end_edit`` → ``App._unfreeze_status`` — editor close funnels through
    ``_on_editor_closed`` / ``_commit_entry`` → ``_on_field_edit_end``) or after
    a browse dialog closes (``BrowseOverlay.on_end`` → ``App._unfreeze_status``;
    fires for both a pick and Esc/cancel, so Ctrl hover status resumes).
3. Once hidden, the row STAYS collapsed after the pointer leaves — restoration
   is exclusively programmatic: ``_poll_progress`` compares the stage snapshot
   to ``_stage_last`` and clears the flag on change (progress advance / new
   stage), then re-grids via the regular branches.  Pointer leave alone never
   re-shows.

**Why Motion, not ``<Enter>``**: ``_poll_progress`` re-grids the row
mid-motion with the pointer already inside it — Tk only fires ``<Enter>`` on a
boundary crossing, so the widgets can never "catch" the mouse that way
(flicker: disappears while the mouse moves, reappears when it stops).  Root
``<Motion>`` re-evaluates live bounds on every event, so the hide triggers
only when the pointer is genuinely over the widgets and never on motion
elsewhere.

**Error row hides too**: ``_error_active`` does NOT veto hover-hide — the
error row collapses when the pointer is over it, exactly like live progress.
While active, the stage snapshot is frozen (``tot == 0``), so it stays hidden
until a fresh scan/run changes the snapshot (or expands it explicitly); the
error itself persists until cleared by ``_clear_log`` / ``_on_scan_ok`` /
``_on_run_done`` / ``_on_path_changed``.

``_show_stage_progress()`` is the single expansion point; it also clears
``_stage_hovering`` — any explicit expansion is a programmatic activation.
Used by the initial scan, ``_show_prog_stage``, ``_on_path_changed`` and
``_surface_error``.

``winfo_ismapped()`` is not used (unreliable before window realization and on
withdrawn test roots); ``grid_info()`` (via the ``_stage_shown`` property) is
used instead.

## CLI integration

GUI accepts CLI args: first positional = data path (prefills GUI entry, auto-scans), then
`key=value` = Hydra overrides passed verbatim via `sys.argv`
(see [`cli.py` internals](../CLI.md#entry-point) for
`call_in_raw_dir`, `parse_data_path`, `hydra_main`)
Example: `python -m tcm_gui "D:/data/_raw/@i_p1.TXT" "input.ids=[i90]"`.

`App.__init__` stores `self._original_argv`.  Both **Scan** and **Run** feed
the **live path-field value** to `call_in_raw_dir` as `input.path` (OmegaConf
merge — bypasses Hydra's ANTLR parser, the documented safe channel for paths
carrying `@`/`:`/`,` as in `D:/data/_raw/@i_p1.TXT`).  `Worker._setup` strips
the positional path from `original_argv` via `cli.parse_data_path`, so only
the launch-time `key=value` overrides remain in `sys.argv` and survive
rescans after a GUI browse selection.  Without this, the stale startup
positional would leak into Hydra's override parser (the `@`-crash guarded by
`TestGuiAtSignFilename`).  For **Run**, `original_argv` is `["__main__"]`:
the user-edited YAML files are the sole config source, plus the simplified-mode
`out` binning defaults ([`worker.py`](#workerpy)).
