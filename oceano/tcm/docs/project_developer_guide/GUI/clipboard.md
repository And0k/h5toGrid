# GUI Rich Clipboard

Companion pages: [GUI Widgets](widgets.md) · [GUI Architecture](architecture.md) —
index: [GUI Internals](_index.md).

`Ctrl+C` on the log `tk.Text` widget calls `copy_rich` from
[`_rtf_clipboard.py`](../../../src/tcm_gui/_rtf_clipboard.py).  `segments` walks all tag
boundaries, skips spans hidden by an elided tag by default (a copy mirrors the
visible log; the Markdown export reuses it with
`use_selection=False, include_elided=True`), maps each tag's `foreground` to
an 8-bit RGB via `winfo_rgb`, and
resolves link URLs duck-typed through `MarkdownLabel.link_url_at` and
`LogText.link_url_at` (widgets without the hook simply carry no URL).  The
plain-text fallback concatenates the same visible spans, so all three formats
agree.  `build_rtf` emits a
single `{\cfN …}` run per span into an RTF `\colortbl`; link spans wrap in
`{\field{\*\fldinst{HYPERLINK "url"}}{\fldrslt …}}` (+`\ul`) so Word keeps
them clickable, `build_html` wraps them in `<a href>`.  Three formats are
placed on the clipboard:

- **`CF_UNICODETEXT`** — plain text fallback for all targets
- **`CF_RTF`** — Word / Outlook preserve foreground colors and links
- **`HTML Format`** — CopyQ and other clipboard managers that prefer HTML over RTF

Word may still show its paste-options flyout defaulting to *Merge Formatting*
— that is Word's own "Pasting from other programs" setting (set it to *Keep
Source Formatting* once via *Set Default Paste…*); the RTF itself is
well-formed (fonttbl+`\deff0`, `\cfN` runs, `\uN?` unicode escapes).

When `pywin32` is unavailable, falls back to `widget.clipboard_append(plain)`.

## Binding placement

The binding is `self.root.bind("<<Copy>>", ...)`,
NOT `<Control-c>`.  Tk maps `<Control-Key-c>` → `<<Copy>>` via
`event add` at the C level — a `<Control-c>` binding is dead code on real
keypresses.  `_log` is `state='disabled'` → never gets keyboard focus →
widget-scoped binding would never fire.  Root `<<Copy>>` fires for any
focused widget.

## Layout-independent shortcuts (`keyboard.py`)

Tk's `<<Copy>>` /
`<<SelectAll>>` / … only fire for Latin keysyms.  On Cyrillic/Greek layouts
the physical key produces a different character, so the shortcut is broken
for `tksheet`, `_log` RTF, and the About dialog.  `LayoutIndependentShortcuts`
(bound once via `bind_all("<KeyPress>", ...)` in `App.__init__`, so every
widget is covered) detects the physical key by its platform `keycode`
(win32 VK / X11 codes in `keyboard._KEYCODES`) and re-emits the semantic
virtual event on the focused widget: Ctrl+A → `<<SelectAll>>`, Ctrl+C →
`<<Copy>>`, Ctrl+X → `<<Cut>>`, Ctrl+V → `<<Paste>>`, Ctrl+Z → `<<Undo>>`,
Ctrl+Y → `<<Redo>>`, Ctrl+F → `<<Find>>` (app-level hook, no default Tk
target).  Latin layouts pass through (`keysym` already Latin) so Tk handles
them unchanged — no double-fire; non-Latin returns `"break"` so the
translated keysym leaks nowhere.

## Copy event routing

`tksheet` binds `<Control-c>` (not `<<Copy>>`) on its canvas, so its
`ctrl_c` handler runs for `<Control-c>` dispatches but **not** for real
Ctrl+C keypresses (which generate `<<Copy>>`).  The `<<Copy>>` event
propagates through bindtags (widget → Canvas class → root → all) to our
root handler.  Python's `event_generate("<<Copy>>")` on a tksheet canvas
does NOT propagate (a tkinter quirk); Tcl-level `event generate` does.
Tests use Tcl-level dispatch to match reality.

`App._on_copy_rich` resolves the copy target in priority order: the event
widget itself when it is a surface (`_log`, `_status_lbl`) is rich-copied and
returns `"break"`; a focused widget with a live selection of its own
(tksheet Text editor, PathField `tk.Entry`, sheet canvas via `_owns_copy`)
returns `None` so its class binding's plain copy stands; only otherwise is
the first surface with a `sel` tag served via `copy_rich` (RTF + HTML + plain
overwrite the plain copy).  The fallback keeps the disabled log copyable (it
can never take focus), while an active editor can no longer be overridden by
a stale log selection.  `_owns_copy` covers `tk.Text` (`tag_ranges("sel")`),
`tk.Entry`/`ttk.Entry` (`selection_present()`) and tksheet canvases
(`MT.selected`, delegated from RI/CH/TL).

## Hardening

`copy_rich` builds RTF + HTML payloads BEFORE touching the OS
clipboard (a failed build leaves the prior clipboard contents intact rather
than empty-but-nothing).  `win32clipboard.OpenClipboard` is retried with
backoff — it can raise `pywintypes.error` ("Отказано в доступе"/Access denied)
briefly while another viewer holds the clipboard or while Tk's own idle-time
clipboard propagation is in flight (`widget.update()` is called each retry to
drain Tk's pending clipboard writes).  Plain text is written with
`SetClipboardText`, never `SetClipboardData`: pywin32 first parses the payload
as an integer memory handle ([pywin32#2132](https://github.com/mhammond/pywin32/issues/2132)),
so a digit-only selection such as `18` raised
`(6, 'SetClipboardData', 'Неверный дескриптор.')` or even crashed the process;
RTF/HTML payloads start with markup and cannot parse as ints.  On exhausted
retries, `ImportError` (no `pywin32`) or any failed native write, falls back
to Tk's plain-text clipboard so the user still gets text — never an
unhandled exception from Ctrl+C.

## Tests

The `TestRtfClipboard` tests that write the real OS clipboard carry
`@pytest.mark.clipboard` and are deselected by default
(`addopts -m "not clipboard"` in `pyproject.toml`) — each run would otherwise
fill clipboard-manager history (CopyQ / Win+V) with test junk.  Run them
explicitly with `pytest -m clipboard`.  Builder-level tests (`build_rtf` /
`build_html`, incl. link preservation) are pure and always run.
