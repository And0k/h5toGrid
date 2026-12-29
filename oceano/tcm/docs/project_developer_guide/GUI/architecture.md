# GUI Architecture

Optional Tkinter frontend wrapping `tcm.cli.call_in_raw_dir` in a background
thread.  No custom CLI parsing — Hydra handles all config keys natively via
`sys.argv` (see [CLI entry point](../../../readme.md)).

This page is the **top-level overview**: the module map of the remaining
(non-mixin) GUI modules lives below; each cross-cutting topic has its own
dedicated page linked under [Cross-cutting topics](#cross-cutting-topics) and in [GUI Internals](_index.md).

Companion pages: [GUI `app/` package](app.md) · [GUI `sheet/` package](sheet.md) ·
[Plot Canvas Core](plot_core.md) · [Interactive Time Plot](plot.md) ·
[GUI Widgets](widgets.md) · [GUI Help System](help_system.md) ·
[GUI Dark / Light Theme](theme.md) · [GUI Internationalization (i18n)](i18n.md) ·
[GUI Data Flow](data_flow.md) · [GUI Runtime Modes (Simple / Full)](modes.md) ·
[GUI Progress Plumbing](progress.md) · [GUI Status Bar and Layout](layout.md) ·
index: [GUI Internals](_index.md).

## Top-level module map

Module map of the top-level (non-mixin) GUI modules.  The per-mixin maps
live in [GUI `app/` package](app.md) and [GUI `sheet/` package](sheet.md);
widget overlays in [GUI Widgets](widgets.md); help/doc-browser in
[GUI Help System](help_system.md).  Cross-cutting topics (data flow,
theme, i18n, modes, progress, layout) are split into their own pages — see
[Cross-cutting topics](#cross-cutting-topics).

### `app/` package — see [GUI `app/` package](app.md)

The `App` mixin composition (`status`/`pages`/`metadata`/`run`/`engine`) lives in
[GUI `app/` package](app.md).

### `md_label.py`

`MarkdownLabel` (`tk.Text` subclass): Tk renderer for Markdown AST from `_md_parse`; `_current` holds parsed `Block` tuple (not raw text) — `set_text(text, raw=False, base=None)` parses Markdown by default so `STR["{role}.status"]` with `**bold**` renders bold; `raw=True` bypasses parsing for paths/keys that interpolate untrusted content (e.g. `tab.status` after `.format(path=...)`) — literal characters survive, **but bare paths still auto-link** (no Markdown reparse): every status surface showing a data path is clickable (rail hover, tree hover, reveals); `set_text(..., link=url)` renders the literal text as a single `link`-tagged span instead (display text equals the target — the log-hover reveal), and `set_hover_line(text, url=None)` appends the link-hover row below the status text as the same kind of span (absolute-path text derives its `file:` URI when no explicit `url` is passed); `rerender()` replays `_render` without reparse; `mark_font_ready()` (enables auto-sizing without resizing), `fit_to_height` (rescales + enables), dynamic width (`_fit_width` via font metrics over the **rendered** spans — shrunk path display and the link-hover row included, so no dead space and no clipped reveal; `wrap="none"` → `wrap="word"`), auto-height (`_fit_height` on `<Configure>`), table tab-stop alignment.

**Inline links are first-class**: ``[text](url)`` spans carry the URL as their span tag; `_insert_inline` styles them with the ``link`` tag (`theme.LINK_FG` + underline, raised above base tags), the tag's `<Enter>`/`<Leave>` bindings switch the widget cursor to `hand2`, and `<Button-1>` records the pressed link while `<ButtonRelease-1>` activates it only if the pointer is still over the same link, forwarding `(url, base)` to the `on_link` callback (App and the About dialog pass `open_md_link`, no lambdas); link ranges are recorded in `_links` and `link_at(x, y)` resolves the URL under a point.

Selection uses the sheet palette too: `theme.apply_selection` at build and `tag_raise("sel")` after every render keep `selectforeground` above the span tags ([Text selection](theme.md#text-selection)).

`set_text(..., base=…)` stores the source doc's directory so relative link targets resolve on click — dwell/error tips and every debounced status apply (`_apply_status`) pass `_help.doc_path().parent`.  **Bare filesystem paths auto-link**: link-free spans are split by `_path_spans` using `tcm_gui._allowed_paths` — absolute paths beneath the `allowed_dir` provider value (App passes `lambda: self._path_field.get()`; `''`/`None` → any absolute path) become link spans: files (2–4 alnum extension) display shrunk to the file name, directories (existence-checked) in full — the full path rides in a `file:` URI tag; explicit `[text](url)` spans pass through untouched; path links register in `_links` like parser links (clicks + Ctrl+C hyperlink export).

**Link hover row**: `set_hover_line(text)` appends the link target as a **plain** raw span below the rendered text — paths never re-enter Markdown parsing (``_raw``-style names intact) and are **not re-linked** (no `link` tag, no click), the row survives same-content re-renders (font rescale), but `set_text` clears it on any *new* content; `''` removes it.  `bind_link_hover(widget, show)` / `make_link_hover_handler` (extracted from the About dialog) publish the URL under the pointer; the status-label use keeps the row for in-widget motion (`clear_on_off_link=False`), the About/log uses clear off-link.

### `_md_parse.py`

Pure Markdown parser (zero Tk dependency): `parse_inline()`, `parse_markdown()`, `split_table_row()`; AST types `Heading`/`Paragraph`/`CodeBlock`/`Table`/`Inline`.  Inline ``[text](url)`` links parse recursively — the **URL tag unions onto every nested span** of the link text (``[`code`](url)`` → ``(code, {code, url})``: code font under one clickable link) — so the renderer tells styles apart (their own font variants) from links (any other tag), and URLs are never measured as text.

### `worker.py`

Background thread: `call_in_raw_dir` for Scan and Run.
In simplified mode (`Runtime.full_mode`, set from `App._full_mode`) **Scan**
stores `SIMPLE_OUT_DEFAULTS` (`cli_cfg.py` — the `processing.binning` leaves
`dt_bins=[0]`, `dt_bins_min_save_text=0`) in `Runtime.config_gen_out`.
`processing.run` passes that mapping to `save_config_to_yaml`, which applies
it **only to the YAMLs it writes**, so the generated run YAMLs explicitly
overwrite the full-mode model defaults with full-resolution averaging.  The
base config never carries the overrides: existing YAMLs merge over the
`config.BinningConfig` defaults, so omitted keys keep their full-mode values.
**Run** never applies the overrides.  Injection is skipped when
`sys.argv[1:]` (the surviving launch-time overrides, see
[CLI integration](#cli-integration)) mentions `dt_bins` — CLI args win — and
in full mode, which keeps the model defaults.

`hydra_main` runs in the worker thread rather than the Compose API: logging,
resolvers and runtime state require `@hydra.main`.

### `states.py` (tcm)

`ScanStage(StrEnum)` — scan lifecycle labels (`DEFAULT`, `SCAN`, `DONE`), value =
`scan_stage.*` i18n key in `str.yaml`; `Stage(StrEnum)` — per-probe processing
phase labels, value = display text.  The stage sequence these labels map to is
in [Processing Guide §Pipeline stages](../../user_guide/processing.md#pipeline-stages).

### `sheet/` package — see [GUI `sheet/` package](sheet.md)

Dirty tracking, the `ConfigSheet` composition root and its mixin contracts
live in [GUI `sheet/` package](sheet.md); `metadata_node`/`undo`/`popup`/`patch`
contracts are described in [GUI `sheet/` package](sheet.md) and in their module
docstrings.

### `_path_field.py`

1×1 tksheet for display + `tk.Entry` overlay for editing — frame-anchored hover button, column-width tracking via `<Configure>`. Parent `scan_list` attaches the inherent numbered dropdown (`_numbered_dropdown.py`) to cell `(0, 0)`; the ordinal is shown in the existing path caption (`_path_lbl`), not a second widget. `_on_begin_edit` yields arrow-band clicks to tksheet (`_is_dropdown_expand` — same band `b1_release` checks) so the list expands; double-click / Return / typing / Ctrl+V (single click) keep the custom Entry; Ctrl+V opens it via _on_paste (tksheet's own paste is unbound). Structural invariant arrow-visible ⟺ no Entry open: edit start restores full-width layout (arrow scrolls off-screen), binder motion neither re-shrinks nor re-shows while `_editing`, expand restores the double-click-like full layout too (full width + `_orig_hide`, but keeping the edit text right-aligned like the custom Entry — only the list itself stays left-aligned; a frozen shrunk layout hid the value) and `_patched_hide` skips restore while `dropdown.open`. The caption toggles the list (`toggle_dropdown` — close when open, else expand). Every tksheet editor/dropdown close (Esc, FocusOut, click-away) re-scrolls the viewport to the value (`_patched_hide_editor_dropdown` — opening scrolls the 4096 px column left while right-aligned text stays far right, which showed a blank field until the next hover).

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
Date helpers keep two contracts: `display_date` → GUI `YYYY-MM-DD HH:MM:SS[.ffffff]`,
`iso_secs` → stored ISO-T (fraction preserved trimmed when present, whole
seconds plain); `as_date` is the tolerant parser used by both.

### `_about.py`

About dialog: modal `tk.Toplevel` shown only when ready (`withdraw()` → build → single centering `geometry` → `deiconify()` → `_refit()` → `grab_set()` — no top-left corner flash). System title carries the runtime statuses via `about.title` template (`{name} — {mode}, HDF5: {h5}`). Two widgets — `_header` (`MarkdownLabel`: metadata as separate list items: description paragraph, Version, Company, Copyright, clickable repo URL; the meta label's links are plain markdown syntax — `[repo](repo_url)`, a clickable Company link `[company](company_url)` (`_company_label`), docs `[internet](docs_url) / [local](readme path)`, and the copyright's ``<email>`` auto-converted to a clickable `mailto:` link whose percent-encoded target is the RFC 5322 mailbox `Display Name <email>` (`_mailto_link` via `_EMAIL_LINK` — brackets dropped, the mail client shows the name; scheme routed by `open_md_link`'s external whitelist, `link_display` percent-decodes other URIs for hover) — styled, hover-cursored and clicked by `MarkdownLabel` itself (`on_link=open_md_link`), and the hover URL lands in the main status bar via `_on_header_motion` → `label.link_at(x, y)`);
docs widget `_docs_view` (`ttk.Treeview`, `show="tree"`, style `Docs.Treeview`): directory-nested parents (each filesystem folder is a node; a folder holding `_index.md` links that row to the index with no separate `_index.md` leaf, its label is the index title), doc titles as leaves, only the first level expanded by default (deeper folders start collapsed). Tree styling: themed like the main window — `background`/`fieldbackground` = `theme.ENTRY_BG_FALLBACK`, `foreground` = `theme.FG_DEFAULT` (folder nodes are NOT the gray default), selected row = `mix_hex(entry_bg, NODE_DEFAULT_VALS_FG, 0.3)`; row font = ⅔ of the theme `Treeview` font (`_docs_font`), doc rows link-blue (`tag "doc"` via `theme.LINK_FG` — leaves and `_index.md`-linked parents alike; plain folder containers keep the default fg); `rowheight = linespace + 2` synced to that font so descenders ("g", "p") never clip against the next row. All theme colors read at BUILD time via the `theme.X` module attribute — `from .theme import NAME` would freeze the light palette bound before `apply_theme_defaults` mutates the globals.
**Manual word-wrap** (`_populate(width)`): treeview has no native row wrap AND Tk 8.6 items have no per-row `-height` → each extra wrapped line is its own continuation item (`iid = f"{path}#n"`); `_wrap_px` is a greedy word-wrap against `font.measure` with depth-aware budget `width − (_ICON_PX + depth × _INDENT_PX)`. `_iid_path` maps EVERY row segment (leaf + linked parent, first + continuations) to its file path → click/hover resolve uniformly; plain folders (no `_index.md`) only toggle expand.
**Auto scrollbar**: `yscrollcommand=_on_tree_yview` inspects the `(first, last)` fractions (Tk's own pattern) — `_docs_vbar` appears only while the tree can scroll and is `place`d in the tree's right padding strip (`_place_vbar`), so the tree box itself never shifts.
**Screen fit**: all clamping uses `const.work_area()` — per-monitor Win32 `MonitorFromWindow` + `GetMonitorInfo` `rcWork` (taskbar excluded; `SPI_GETWORKAREA` only knows the primary monitor), never `winfo_screenheight`. The main window uses `const.fit_to_workarea(root, *GEOMETRY)` at start (clamp + center + `maxsize`).

The dialog stays vertically CENTERED on the work area: `__init__` centers the initial `_W×_H`; `_refit` re-centers on every fitted-height change (`y = top + max(need_gap, 0) // 2`) reading the position via `_pos()` (`wm_geometry()` — the same coordinate space `geometry()` writes; `winfo_x/y` semantics differ per platform); capped content pins to the work-area top. `_fit_label_height` +1-unit growth shifts the window up by `unit // 2` — fixed-y growth would drift the bottom off-center and past the screen.

Header px via `_content_px` (tree collapsed to 1 row during measurement): request growing heights (`n_display + 8/16/24`), take the last display line's `dlineinfo` bottom (spacing tags included — never predicted from fonts); growth that stops increasing `winfo_height` = pack-squeeze → bail at the allocation. Docs px = display rows × row px calibrated from two `height` settings (DPI-safe). Chrome px = `_PADS` only (no separator between header and tree — the tree is visually distinct; never the window spare, which would feed back per reflow).

`<Configure>` → `_on_resize`: width change >100px → full `_refit` (titles re-wrap at the new width); height-only change → re-glue the vbar.

**Hover → main-window status bar**: `on_status` callback injected by `App._on_help` (`_set_status(msg, raw=True)`); header `<Motion>` shows the URL under the pointer (the label's `link_at`), tree `<Motion>` shows the hovered leaf's file path AND switches the widget cursor to `hand2` on leaves (`_on_tree_motion` with a state-deduped `tree.configure(cursor=...)`, `_on_tree_leave` restores it) — folders keep the default cursor; `<Leave>` clears, `_hover_status` dedups motion storms, dialog `<Destroy>` clears; `App` restores `status.ready` on the dialog's `<Destroy>`.

All chrome strings AND the meta VALUES are i18n via `STRINGS` `about.*` keys (`about.meta.description`/`about.meta.company` override build meta; `version_meta.json` stays EN for the exe version info; `©` copyright renders bare).

`parse_markdown` merges consecutive lines into one paragraph, so each header field must be its own block. `<<Copy>>` → `copy_rich` from the _header. `discover_docs` returns `(folder, title, path)` 3-tuples with titles Markdown-stripped via `_md_parse.plain_text` (treeview rows are single-font — `` `ticks` `` inside a ``# `` heading must not display literally), then `_lang_filter` keeps only the app language (`resolve_lang`): `en` → drop suffixed stems (`_lang_parts` splits the `_ru`-style `_([a-z]{2})$` suffix); other langs → per base name prefer the `_{lang}` version, else the unsuffixed original, else any translation. `_docs_tree()`/`_readme_doc_order()` follow the *UI-language* readme (``readme_Ru.md`` etc., English base as fallback), so a translation-only doc (e.g. `tcm_gui_walkthrough_Ru.md`, listed only in `readme_Ru.md`) keeps its subsection position instead of sinking to the tree tail; the same `_readmes` helper serves `local_readme()`. `_docs_tree()` builds the directory-nested hierarchy from real paths (`_readme_doc_order()` supplies sibling order only); text click on a title or linked parent opens `open_md_link(path)` while the disclosure indicator (`Treeitem.indicator` via `_click_target()`/`_hover_path()`) keeps native expand/collapse with a normal cursor — row text shows `hand2` — a localhost HTTP server serves the document to the system default browser, rendered client-side by vendored marked.js + MathJax (see [`tcm_gui/browser/`](../../../src/tcm_gui/browser/) below)

### `tcm_gui/browser/` — documentation browser

Local document browser subsystem. One localhost HTTP server (`127.0.0.1:<random-port>`) starts on first `open(path)` and is reused afterwards. Serves four document classes — markdown (marked.js + MathJax TeX — math tokenizers `MATH_INLINE`/`MATH_BLOCK` in [`web/viewer.js`](../../../src/tcm_gui/browser/web/viewer.js) extract `$…$`/`$$…$$`/`$`…`$` TeX spans *before* CommonMark parsing so `_`, `*`, `[]` inside formulas stay literal, then MathJax typesets the emitted spans; raw HTML is not sanitized, which is acceptable only because the viewer serves repo-controlled documents inside `allowed_roots` — revisit with DOMPurify if untrusted sources ever appear), source/text (highlight.js, `#L42` line anchors), images (`/api/asset`, native MIME) and external links (handed to the OS browser). Source files cover only repo-present languages (`server._SOURCE_LANG` mirrors [`web/viewer.js`](../../../src/tcm_gui/browser/web/viewer.js)).

Split: [`browser.py`](../../../src/tcm_gui/browser/browser.py) = public `DocumentationBrowser` + singleton (`get_documentation_browser()`); [`server.py`](../../../src/tcm_gui/browser/server.py) = `_Handler`/`_Server`, document classification and static locations; `web/` = first-party viewer page ([`index.html`](../../../src/tcm_gui/browser/web/index.html), [`viewer.js`](../../../src/tcm_gui/browser/web/viewer.js), [`viewer.css`](../../../src/tcm_gui/browser/web/viewer.css), bundled with the package).

`_Handler` routes: viewer page at `/` `/index.html` `/viewer.js` `/viewer.css`, JSON `{kind, file, language, content}` at `/api/document?file=<path>` (415 for unsupported kinds), image bytes at `/api/asset`, vendored runtime under `/assets/` (suffix whitelist + root containment).

The third-party runtime is generated into [`_build/browser-runtime/`](../../../_build/browser-runtime/) by [`browser/vendor.mjs`](../../../browser/vendor.mjs) (pixi `browser-runtime`; see that script header for the file map and the MathJax newcm font-package constraints — the stub must stay vendored AND `loader.paths["mathjax-newcm"]` pins it, else fonts fall back to the jsdelivr CDN). The frozen build bundles [`_build/browser-runtime/`](../../../_build/browser-runtime/) → `_build/browser-runtime` as PyInstaller datas; `open()` guards a missing runtime with `pixi run -e bin-optim-tcm browser-runtime`.

`open(path, anchor=…)` appends the URL-encoded `#anchor` fragment — the viewer's startup reads `location.hash` and scrolls to the GitHub-slug heading / `L42` line.

Module-level `open_md_link(url, base=None)` is the single dispatcher for every markdown link rendered in the GUI: whitelisted external schemes (`http/https/mailto/ftp/ftps/file:`) → `open_os_target(target, line)` — `file:` URIs with `#L<n>` jump to that line via `open_file` (VS Code/Sublime/IDEA/PyCharm/Vim/Nano; `VISUAL`/`EDITOR` wins, otherwise only the actual associated editor — no editor substitution; executable file types and interpreter/shell handlers are refused), while links without a line keep the OS opener (`os.startfile` / `open` / `xdg-open`; `file:` URIs are unquoted to their filesystem path first, UNC netloc restored); anything else is a local doc path (relative ones resolved against `base` — the source `.md`'s directory) → `DocumentationBrowser.open(path, anchor)`; failures are logged, never raised.

Only files within `allowed_roots` (default: `resource_root()` — the whole `tcm` package, since docs cross-link files above `docs/`) are served.

Browser-side JavaScript handles relative links (Windows paths) and anchors (`slugify`/`addHeadingIds` assign GitHub-style heading ids — `{#explicit-id}` suffix honored, punctuation dropped, each space → `-`, dupes get `-N`; `navigationSerial` guards stale fetches) — no new server starts for in-page navigation. Panel visibility is toggled by inline `display:"block"` (never `""`, which would fall back to the stylesheet's hidden state and blank the page).

### `_help.py`

Auto-extract config-cell help from [`config_reference.md`](../../reference/config_reference.md) tables (``HelpEntry``, ``help_for_path``, ``parse_reference``, ``doc_path``); index-stripping for arrays (``Ag[0]`` → ``Ag``); mode-tagged `###` sections with `####` detail sub-blocks; per-lang cache (`_CACHE` dict, not `lru_cache`); `detail=` kwarg for `#### Detailed` blocks.  ``doc_path()`` resolves the localized source doc — its directory is also the `base` for relative markdown links inside rendered bodies (dwell/error tooltips)

### `const.py`

Immutable user settings (`UI_SCALE`, `FONT_SCALE`, `TTK_THEME`, `COLOR_MODE`); `UIScale` (sets `tk scaling = platform × UI_SCALE` for uniform geometry scaling + named font multiplier via `FONT_SCALE`; `font()` returns scaled `TkDefaultFont` copy; `set_font(*widgets)` applies per-widget copies to any widget); `configure_ui` (ttk theme selection); `work_area` (per-monitor taskbar-excluded rect `(left, top, right, bottom)`, full screen fallback); `fit_to_workarea` (clamp + center; `<Map>` pass re-fits with measured chrome — Tk's `geometry` is the CLIENT rect while the work area bounds the OUTER window — and writes SIZE-ONLY geometry: an explicit `+x+y` stays stored in Tk which re-applies it on every later content-resize, teleporting the window back to its startup spot after the user moved it; its `deiconify()` doubles as the main window's first show — the root stays `withdraw()`n during `_build()` so the default 200×200 top-left mapping never reaches the screen); `tk_font_family`

### `theme.py`

Mutable runtime state: color globals (`FUNC_COLOR`, `FG_DEFAULT`, `NODE_DEFAULT_VALS_FG`, `CELL_DEFAULT_VAL_FG`, `LINK_FG`, `LINK_SEL_FG`, `CODE_FG`, `CODE_BG`, `CODE_SEL_FG`, `CODE_SEL_BG`, `FRAME_BG_FALLBACK`, `ENTRY_BG_FALLBACK`, `CELL_NON_DATA_BG`); `THEME`; `TAG_COLORS`; `widget_meta` registry; `STR` i18n surface; `get_widget_meta` (callable-resolving); `apply_theme_defaults` (dark/light via `COLOR_MODE` or Windows registry); `_apply_ttk_dark` (clam + dark ttk.Style); `_opt_into_dark_titlebar` (`DwmSetWindowAttribute`); `tk_color_to_rgb`/`tk_color_to_hex`; `resolved_frame_bg`/`resolved_entry_bg`

### `cli_cfg.py`

`CFG_DEFAULTS` (config-tree defaults), `COEF_SHAPES` (auto-derived), `COEFS_TYPE`
(flat coefficient view), `SIMPLE_OUT_DEFAULTS` and the model-path helpers
`set_path`/`explicit_none`/`default_for_path` — all derived from
`tcm.config.Config` via `get_type_hints`, no per-section imports.
`COEFS_TYPE` is synthesised from `config.leaf_paths()` (each leaf's type resolved
in the nested model, default from `config.coef_defaults()`), so
`infer_coef_shapes()` keeps its contract: shape comes from the default value
structure (when not `None`) or `Annotated` metadata; `P_t` is annotated `(3, 3)`
because its default is `None`.

### `progress_bridge.py`

`GuiTqdm` (tqdm replacement) + module-level runtime injection + `set_cfg`/`get_cfg` per-config attribution + `stage_desc` feeding both `progress_overall` and `ProgressBank`

### `log_bridge.py`

`install()` once at App startup → root logger captures GUI-thread AND worker logs → `QueueHandler` (consecutive dedup + emit-time text freeze) → `tk.Text` drain.  `emit` degrades gracefully: a record whose message cannot survive stdlib `%`-formatting (a `{}`-style string on a plain logger, or a stray `%` in user content) still reaches the queue with its raw text — a logging bug must never crash the GUI callback that produced it.  `drain` also renders `exc_info` records' full traceback (`traceback.format_exception`) so worker-side `lf.exception(...)`/`exception(...)` errors surface their exact location (file:line of each frame) in the GUI log instead of only in the console.

**`LogText`** (the App log widget) renders message/traceback chunks through `insert_linked(text, tags, root)` — bare paths under the `root` allowed dir (App passes the path field's current value) become links via `tcm_gui._allowed_paths`: files display shrunk to the file name, directories (existence-checked on disk) in full; a match containing `//` links only its part before the first `//` (the tail stays plain).  Link chunks carry the shared `loglink` visual tag plus a per-target data tag `link:<file: URI>` — the "tag IS the URL" convention of `_md_parse` spans, so `link_url_at(index)` is a one-line `tag_names` lookup with no index bookkeeping; `<Button-1>` records the pressed link and `<ButtonRelease-1>` opens it through `open_md_link` only when the pointer is still over the same link.  `drain` duck-types `insert_linked` (plain fallback for dummy widgets).

Right-clicking a file link replaces the log context menu with the Windows Shell context menu for that file — except inside the current selection: `App._log_selection_at` (index vs `sel` tag ranges) makes the ordinary log menu win there, so selected text stays copyable regardless of the link under the pointer.  The log's selection colours come from `theme.apply_selection` ([Text selection](theme.md#text-selection)): tksheet's editor-selection pair, the active colour mirrored into `inactiveselectbackground` (a disabled Text never keeps focus, and an unfocused Text hides its selection otherwise) and `sel` kept above content tags; without the mirror Select All looked broken, and a stale invisible selection switched the save entry.

The log menu itself offers only live actions (`<<SelectAll>>`, `<<Copy>>`) plus **Save to file…** (label switches to **Save selection to file…** only when the right click landed inside the selection) and **Clear**: Paste/Cut/Undo/Redo are omitted because a disabled `Text` that never takes focus drops those edits (Cut only copied).  Copy payloads (RTF, HTML, plain) walk `_rtf_clipboard.segments` with its default `include_elided=False`, so hidden DEBUG never reaches the clipboard.  Save (`App._save_log_to_file`) exports the buffer or the current selection through `LogText.to_markdown(selection=…)` (`include_elided=True` keeps the complete export) — link spans become `[text](url)`, plain text is Markdown-escaped, lines get hard breaks — with the default name `{ISO date}_{HH-MM}{scan|run}{-sel}.md` under the anchor's `cfg_proc/log` (`_last_section` follows the last started Scan/Run; both clear the log when they start).  Clear is the existing `_clear_log`: queue flush, widget, stage index and restored state.

Log hover: `_on_log_motion` checks `link_at(x, y)` first — the status text is always replaced with the full target as a literal link span (`_set_status(display, raw=True, link_url=url)`; display text equals the target, no Markdown parsing, no auto-link re-split), so a stale `log.status` hint never survives; `_on_log_status_fade` skips clearing while a link is hovered.  `_show_link_hover` (row below the status text, itself a link) serves status-label-internal links and is skipped when that link's displayed text already equals the target (`link_text_for_url`) — the revealed full path gets no duplicate row on the next line.

`QueueHandler.emit` also stamps `rec.cfg` from `progress_bridge.get_cfg()` before freezing — config attribution survives a late drain — and `drain(on_line=…)` reports the pre-insert `tk.Text` index for each record.  `split_stage_prefix` (shared with restored sections) separates a leading `[### …]` boundary span: that span gets the `stage_prefix` hierarchy colour while the body keeps the record's severity tag.  DEBUG rows tag timestamp, function, message, and traceback chunks with `debug`; the App starts that tag with `elide=True`, so debug lines stay in the buffer but are invisible until the top-right **Debug** checkbox or the log context menu flips `elide` via `_set_log_debug`.

### Log bridge invariants

- **`QueueHandler` installed once at App startup; re-attached in `_wrap` after Hydra `dictConfig`.** Hydra's `logging.config.dictConfig` replaces ALL root handlers with `[console, file]` each worker task, removing the `QueueHandler` from root. `_wrap.wrapped` (running after dictConfig) re-adds it so both worker-thread and GUI-main-thread logs (e.g. `_reload_coefs` from treeview interaction) reach the log `tk.Text` widget. `reset_dedup()` per task prevents the first record of a new task from being swallowed as a duplicate of the previous task's tail.
- **Consecutive dedup** drops equivalent records (same msg at same call site), keyed by `funcName+msg`. It freezes the rendered text onto the `LogRecord` (`rec.msg = text; rec.args = ()`) at emit time so deferred `drain`-time `getMessage()` cannot be corrupted by the mutable `Message` reused across log calls in `LoggingStyleAdapter` (mirrors Hydra's `job_logging/colorlog` formatter, which renders once synchronously). The non-standard-directory notice is emitted by `cli.call_in_raw_dir` (the Scan/Run entry), not by `paths.find_dir_raw_absolute` (which runs per file/anchor and would repeat it); `cli._warn_nonstandard_dir` keeps a process-level set, so the first Scan/Run shows it once per directory.
- **Only stage-start lines are green; severity owns everything else.** A stage start is the first record after a setter below WARNING (`stage_fresh > 0`) or a clean `Done`; only that line's message body may be stage-coloured. `drain` keeps the timestamp on the record's log-level colour, the function name on the usual `func` colour, and the prefix+body on `stage{level}` (green, bold from `theme.STAGE_COLORS`); the level tag rides along so DEBUG elide and RTF export keep working. A WARNING/ERROR inside a stage is NOT a stage start: its whole body keeps the severity colour, and failed summaries stay red. Restored sections use the same rule with the file's level and `split_stage_prefix` (`[#…]` only). Tests: `test_log_bridge.py::test_stage_start_line_body_green_time_level`, `test_warning_inside_stage_is_not_green`.

### `stage_tree.py`, `planned_files.py`, `log_index.py`, `journal.py`

Stage-tree hover/click targets, config-derived planned file names (`planned_files.planned_files`), stage-log navigation, and journal restore — detail in [progress.md §Stage tree and log navigation](progress.md#stage-tree-and-log-navigation).

### `_rtf_clipboard.py`

`Ctrl+C` on log → RTF + HTML + plain text on clipboard (colors preserved; `MarkdownLabel` and `LogText` links → RTF `HYPERLINK` fields / HTML anchors via their `link_url_at` hooks)

### `runtime.py`

Shared state: queues, `ProgressState` (with one-shot `clear_and_reset`/`consume_clear`), `ProgressBank`, `PauseGate`, persistent `queue_handler` reference.
`_runtime` is module-level, not `threading.local`: `TqdmCallback` creates
`GuiTqdm` in dask worker threads.

### `_tab_rail.py`

Vertical tab rail: progress column + tab column, configs stacked top→down.  No `ttk.Notebook` — a page stack + `tkraise()` gives zero-theme page switching.  Hover via `on_hover` callback, per-cell fill animation (lerp), content-based vertical sizing (waterfill on shortage, even split on extreme shortage, capped grow on surplus).  `set_disabled` — inert rail: dim text, hidden selection accent, click veto, no `hand2` cursor (simple mode before the first successful scan; survives `clear()`/`add_tab` rebuilds).  Tab order == `_on_scan_ok` collected order (== `cfgs` dict order); the first tab is selected right after all pages exist — never inside `_add_page`, because a page gridded later stacks ABOVE an earlier `tkraise()`'d one, so a mid-loop raise would leave the visible page on the LAST tab while the rail highlights the first

### `progress_bank.py`

Per-configuration progress: fixed stage weights → overall fraction.  Thread-safe: workers mutate under lock, the GUI polls `snapshot_all()`.  States: pending/running/done/error; `canon_stage()` maps free-form descriptions to canonical stages |


## Cross-cutting topics

- [GUI Data Flow](data_flow.md) — Scan / Run / Pause / poll loop / post-Run reload / CLI handoff
- [GUI Dark / Light Theme](theme.md) — three-layer theming, UI_SCALE/FONT_SCALE, widget notes
- [GUI Internationalization (i18n)](i18n.md) — str.yaml categories, locale switching, PathField placeholder
- [GUI Runtime Modes (Simple / Full)](modes.md) — Ctrl-at-startup escalation, row builders, persistence
- [GUI Progress Plumbing](progress.md) — ProgressBank, progress_stage, stage tree, log navigation, bridges
- [GUI Status Bar and Layout](layout.md) — status row geometry, one-shot clear, scan phase, hover-hide
- [Plot Canvas Core](plot_core.md) — Tk time canvas: render ladder, unloaded-span fill, gestures, view history
- [Interactive Time Plot](plot.md) — paging, sources, previews, merge/fill semantics, the `plot/` data and legend modules
- [GUI Type-aware cell rendering](sheet.md#type-aware-cell-rendering) — `_cell_spec` CellSpec kinds

## CLI integration


GUI accepts CLI args: first positional = data path (prefills GUI entry, auto-scans), then
`key=value` = Hydra overrides passed verbatim via `sys.argv`
(see [`cli.py` internals](../CLI.md#entry-point) for
`call_in_raw_dir`, `parse_data_path`, `hydra_main`)
Example: `python -m tcm_gui "D:/data/_raw/@i_p1.TXT" "+ids=[i90]"`.

`App.__init__` stores `self._original_argv`.  Both **Scan** and **Run** feed
the **live path-field value** to `call_in_raw_dir` as `raw.path` (OmegaConf
merge — bypasses Hydra's ANTLR parser, the documented safe channel for paths
carrying `@`/`:`/`,` as in `D:/data/_raw/@i_p1.TXT`).  `Worker._setup` strips
the positional path from `original_argv` via `cli.parse_data_path`, so only
the launch-time `key=value` overrides remain in `sys.argv` and survive
rescans after a GUI browse selection.  Without this, the stale startup
positional would leak into Hydra's override parser (the `@`-crash guarded by
`TestGuiAtSignFilename`).  For **Run**, `original_argv` is `["__main__"]`:
the user-edited YAML files are the sole config source — averaging parameters
come from the YAML or the full-mode schema defaults, never a simplified-mode
override ([`worker.py`](#workerpy)).
