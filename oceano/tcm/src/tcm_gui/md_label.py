"""Markdown-rendering Tk Text widget for help/status messages.

Renders a small Markdown subset directly into tagged Tk Text ranges.
The parser lives in :mod:`tcm._md_parse`; this module provides only
the Tk renderer (:class:`MarkdownLabel`).

Tables are aligned by measured tab stops.  Bare absolute filesystem
paths auto-link to file-name links (:func:`_path_spans`).
"""

from __future__ import annotations

from utils import log_init
import os
import re
import tkinter as tk
import tkinter.font as tkfont
from collections.abc import Callable, Iterator
from itertools import accumulate, chain, zip_longest
from pathlib import Path
from typing import TypeAlias

from tcm._md_parse import (
    STYLE_TAGS,
    Block,
    CodeBlock,
    Heading,
    Inline,
    List,
    Paragraph,
    Span,
    Table,
    Tags,
    parse_inline,
    parse_markdown,
)

from . import _allowed_paths, theme
from ._shell_context_menu import show_file_context_menu as show_file_context_menu

FontSpec: TypeAlias = tkfont.Font | str | tuple[str | int, ...] | None

_lf = log_init.LoggingStyleAdapter(__name__)

# The parser's ``{#name}`` color grammar (see ``_md_parse.py``) — a tag shaped
# like a color name is a color even when unmapped; anything else is a link URL.
_COLOR_NAME = re.compile(r"[a-z_]+\Z")


def _path_spans(text: str, tags: Tags, root: str) -> Inline:
    """Split *text* so each linkable path becomes a link span.

    Linkable = absolute path beneath *root* (``''`` → files anywhere), per
    :mod:`tcm_gui._allowed_paths`: files (2–4 alnum extension) display shrunk
    to the file name, directories in full.  The full path travels in the URI
    tag — ``file:`` scheme routed to the OS-associated application by
    :func:`tcm_gui.browser.browser.open_md_link`.  Spans already carrying a
    URL tag (explicit ``[text](url)``) pass through untouched.
    """
    if any(t not in STYLE_TAGS and not _COLOR_NAME.fullmatch(t) for t in tags):
        return ((text, tags),)
    out: list[Span] = []
    pos = 0
    for m in _allowed_paths.allowed_path_re(root).finditer(text):
        if not (kind := _allowed_paths.path_kind(p := m[0])):
            continue  # odd extension / nonexistent dir → stays plain
        display = Path(p).name if kind == "file" else p
        out += ((text[pos : m.start()], tags), (display, tags | {_allowed_paths.to_uri(p)}))
        pos = m.end()
    out.append((text[pos:], tags))
    return tuple(span for span in out if span[0])


def make_link_hover_handler(
    widget, show: Callable[[str], None], *, clear_on_off_link: bool = True
) -> Callable[[tk.Event], None]:
    """Deduped ``<Motion>`` handler publishing the link URL under the pointer.

    ``show(url)`` fires only on change (the About-window pattern, extracted);
    off-link motion publishes ``show("")`` when ``clear_on_off_link`` — the
    row-style behavior (status label) keeps the last target while the pointer
    stays inside the widget, clearing only on Leave.  While ``widget._tip_active``
    (an error tooltip owns the label), off-link motion publishes ``show("")`` to
    swap a link row for the localized Esc-close hint.  *widget* duck-types
    ``link_at(x, y)`` (``MarkdownLabel``, ``LogText``) and carries the hover-row
    state ``_hover_line`` / ``_hover_line_url``.
    """
    last = ""

    def motion(event: tk.Event) -> None:
        nonlocal last
        url = widget.link_at(event.x, event.y) or ""
        # Sync with the row actually displayed: an external set_text (e.g. the
        # About window publishing to the same status label) clears _hover_line
        # but not our private last — without this, re-hovering the same link
        # would be deduped away and the row would never reappear.
        displayed = getattr(widget, "_hover_line", last)
        if displayed != last:
            last = displayed
        if url:
            if url != last:
                last = url
                show(url)
        elif getattr(widget, "_tip_active", False):
            # Error tooltip: replace a link row with the Esc-close hint; an
            # existing plain hint row (no URL) is left untouched.
            if not displayed or getattr(widget, "_hover_line_url", ""):
                show("")
        elif clear_on_off_link and last:
            last = ""
            show("")

    return motion


def bind_link_hover(widget, show: Callable[[str], None], *, clear_on_off_link: bool = True) -> None:
    """Bind ``<Motion>``/``<Leave>`` so hovering a link publishes its URL via *show*.

    ``clear_on_off_link=False`` (status-label hover row): once a link is
    hovered, the row persists for any in-widget motion (the row itself is not
    a link) and clears only when the pointer leaves the widget.  ``<Leave>``
    clears directly (``show("")``) instead of routing through
    ``link_at(-1, -1)`` — the latter clamps to text index ``1.0`` and would
    read the first link on the way out.
    """
    publish = make_link_hover_handler(widget, show, clear_on_off_link=clear_on_off_link)
    widget.bind("<Motion>", publish, add="+")
    widget.bind("<Leave>", lambda _e: show(""), add="+")


# ── link activation (browser click: press records, release activates) ────────


class LinkActivationMixin:
    """Browser-like link activation for Text widgets exposing ``link_url_at``.

    Press records the URL under the pointer but never activates it; release
    activates only when it still resolves to that same URL.  Both sequences
    return ``"break"`` so the Text class binding does not start a selection.
    """

    _pressed_link: str | None = None

    def _link_at_event(self, event: tk.Event) -> str | None:
        """Link under *event*, or ``None`` when Tk only clamped outside coords.

        ``Text.index("@x,y")`` clamps coordinates outside a character cell to
        the nearest index, so a release after dragging off a link would still
        resolve that link.  Require the point to fall in the glyph bbox; a
        degenerate bbox (empty/unmapped headless widget) keeps the index-only
        fallback.
        """
        index = self.index(f"@{event.x},{event.y}")
        url = self.link_url_at(index)
        if url is None:
            return None
        bbox = self.bbox(index)
        if bbox is None or (bbox[2] <= 1 and bbox[3] <= 1):
            return url
        x, y, width, height = bbox
        # 1 px tolerance absorbs font anti-aliasing at the glyph edge.
        inside = x - 1 <= event.x < x + width + 1 and y - 1 <= event.y < y + height + 1
        return url if inside else None

    def _on_link_press(self, event: tk.Event) -> str:
        self._pressed_link = self._link_at_event(event)
        return "break"

    def _on_link_release(self, event: tk.Event) -> str:
        pressed, self._pressed_link = self._pressed_link, None
        if pressed is not None and self._link_at_event(event) == pressed:
            self._activate_link(pressed)
        return "break"

    def _open_link(self, event: tk.Event) -> None:
        """Open the link under *event* directly (callers without a press)."""
        if url := self._link_at_event(event):
            self._activate_link(url)

    def _activate_link(self, url: str) -> None:
        raise NotImplementedError


def bind_link_activation(widget, *tags: str) -> None:
    """Bind *tags* on *widget* to the shared press/release activation handlers."""
    for tag in tags:
        widget.tag_bind(tag, "<Button-1>", widget._on_link_press)
        widget.tag_bind(tag, "<ButtonRelease-1>", widget._on_link_release)


# ── Tk widget ────────────────────────────────────────────────────────────────


class MarkdownLabel(LinkActivationMixin, tk.Text):
    """Read-only label-like Tk Text widget rendering a Markdown subset.

    Inline ``[text](url)`` links parse recursively: the URL tag unions onto
    every nested span's tags (:mod:`tcm._md_parse`), so ``[`code`](url)``
    renders ``code`` in the code font while the whole text stays clickable.
    This renderer styles such spans (``link`` tag: link
    color + underline), switches the cursor to ``hand2`` on hover, and
    forwards clicks to the ``on_link`` callback with the URL and the ``base``
    set via :meth:`set_text` (for relative-link resolution).

    Beyond explicit links, spans that merely *contain* bare absolute
    filesystem paths (2–4 letter extension, beneath the directory returned by
    ``allowed_dir`` — ``''``/``None`` → any root) auto-link: the display
    shrinks to the file name while the full path rides in a ``file:`` URI
    tag; clicks reach ``on_link`` like any link.
    """

    _CELL_PAD = 8

    def __init__(
        self,
        master: tk.Misc | None = None,
        *,
        font: FontSpec = None,
        background: str | None = None,
        foreground: str | None = None,
        autoheight: bool = True,
        colors: dict[str, str] | None = None,
        on_link: Callable[[str, str | None], None] | None = None,
        allowed_dir: Callable[[], str | None] | None = None,
        **kwargs,
    ):
        super().__init__(
            master,
            **{
                "borderwidth": 0,
                "highlightthickness": 0,
                "relief": "flat",
                "wrap": "none",
                "cursor": "",
                "width": 0,
                "height": 0,
                "padx": 2,
                "pady": 0,
                **kwargs,
                "takefocus": 0,
                "state": "disabled",
            },
        )

        self._autoheight = autoheight
        self._wrap = kwargs.get("wrap", "none")  # caller-requested wrap; _render restores it
        self._autosizing = False
        self._sizing_width = False
        self._font_scaled = False
        self._current: tuple[Block, ...] | None = None
        self._table_uid = 0
        self._fitted_h: int | None = None  # cached height from _fit_height
        self._fitted_w: int = 0  # cached width from _fit_height
        self._colors: dict[str, str] = colors or {}  # {#name} → hex foreground
        self._composed_fonts: dict[frozenset[str], tkfont.Font] = {}  # style-tag set → composed font
        self._on_link = on_link
        self._allowed_dir = allowed_dir  # current allowed-dir provider; ''/None → unrestricted
        self._base: Path | None = None  # source-doc dir for relative links
        self._links: list[tuple[str, str, str]] = []  # (start, end, url) spans
        self._hover_line = ""  # link-hover row appended below the rendered text
        self._hover_line_url = ""  # its target ("" = plain row, no link)
        self._hover_line_md = False  # parse the plain row as inline Markdown
        self._tip_active = False  # error tooltip owns the label — hover shows Esc hint

        self._fonts = self._build_fonts(font)
        self._configure_tags()
        self._raise_span_tags()
        theme.apply_selection(self)
        bind_link_activation(self, "link")
        self.tag_bind("link", "<Enter>", lambda _e: self.configure(cursor="hand2"))
        self.tag_bind("link", "<Leave>", lambda _e: self.configure(cursor=""))

        if background is None and master is not None:
            try:
                background = master.cget("background")
            except tk.TclError:
                background = None

        if background is not None:
            self.configure(background=background)
        if foreground is not None:
            self.configure(foreground=foreground)

        # Re-compute height when widget resizes (window resize, etc.)
        self.bind("<Configure>", self._on_configure, add="+")

    # ── public API ───────────────────────────────────────────────────────

    def set_text(
        self,
        text: str,
        /,
        *,
        raw: bool = False,
        base: str | os.PathLike | None = None,
        link: str | None = None,
    ) -> bool:
        """Render *text* as Markdown (default) or as a literal single span (``raw=True``).

        ``raw`` bypasses :func:`parse_markdown` — for strings that interpolate
        untrusted content (e.g. filesystem paths in ``STR["tab.status"]``),
        preventing ``_``/``*``/``\\``/`` ` `` in the substitution from being
        reinterpreted as inline markup.  Bare paths still auto-link in raw
        text (no Markdown reparse), so every status surface showing a path is
        clickable.  No-op if parsed blocks are unchanged.

        ``base`` is the source document directory for relative link targets
        (e.g. ``docs/reference/`` when *text* came from ``config_reference.md``);
        ``raw=True`` text contains no explicit links, so *base* is irrelevant.

        ``link`` renders the literal *text* as a single link span to that URL
        (e.g. a hovered log target: display text equals the target, clickable,
        no Markdown parsing and no auto-link re-split of the display).
        """
        self._base = Path(base) if base else None
        if not text:
            blocks: tuple[Block, ...] = ()
        elif link is not None:
            blocks = (Paragraph(((text, frozenset({link})),)),)
        elif raw:
            blocks = (Paragraph(((text, frozenset()),)),)
        else:
            blocks = parse_markdown(text)
        if blocks == self._current:
            return False
        self._current = blocks
        self._hover_line = ""  # new status text — drop any stale link-hover row
        self._hover_line_url = ""
        self._hover_line_md = False
        self._render(blocks)
        return True

    def rerender(self) -> bool:
        """Re-run _render on cached blocks (after font scale). No reparse.

        ``_current`` stays set — :meth:`_render` schedules ``_fit_width`` on
        idle which measures ``self._current``; clearing it would collapse the
        widget to 1 px (a hover-row rerender made the whole status vanish).
        """
        if self._current is None:
            return False
        self._render(self._current)
        return True

    def set_hover_line(self, text: str, url: str | None = None, *, md: bool = False) -> None:
        """Set/remove (``''``) the link-hover row appended below the rendered text.

        Render-level state: the row survives same-content re-renders (font
        rescale) and is cleared whenever :meth:`set_text` renders new content.
        Forces a re-render — the row must appear even when the status text is
        empty or equal to ``self._current`` (no-op guard would skip it).

        A non-empty row is itself a link: *url* is its target, defaulting to
        the ``file:`` URI of *text* when it is an absolute path — display text
        equals the target, so hovering a shrunk file link reveals its full path
        as a clickable row.  The text inserts literally unless *md* requests
        inline Markdown parsing (the error-tooltip ``Esc to close`` hint).
        """
        if url is None and text:
            try:
                url = _allowed_paths.to_uri(text) if Path(text).is_absolute() else None
            except Exception:
                url = None
        if text == self._hover_line and (url or "") == self._hover_line_url and md == self._hover_line_md:
            return
        self._hover_line = text
        self._hover_line_url = url or ""
        self._hover_line_md = md
        self._render(self._current or ())  # keep _current for _fit_width; empty → render past
        self._current = self._current  # keep set; _render already ran

    def _hover_md_inline(self) -> Inline | None:
        """Parsed spans for an inline-Markdown hover row; ``None`` keeps it literal."""
        return parse_inline(self._hover_line) if self._hover_line_md and not self._hover_line_url else None

    def clear(self) -> None:
        self.set_text("")

    def mark_font_ready(self) -> None:
        """Enable auto-sizing without changing font sizes.

        Call after the font is finalized (e.g. by ``UIScale.font()``) so
        that ``_fit_width`` / ``_fit_height`` / ``_on_configure`` can run.
        Separate from :meth:`fit_to_height` which *also* rescales fonts.
        """
        self._font_scaled = True

    def fit_to_height(self, max_px: int) -> None:
        """Scale fonts so the tallest single display line fits within *max_px*.

        Uses the maximum linespace across **all** font variants (plain,
        bold, heading, code) — heading is ``size+1`` and would otherwise
        overflow *max_px* when only ``plain`` is checked.
        """
        if max_px <= 4:
            return
        max_ls = max(f.metrics("linespace") for f in self._fonts.values())
        if max_ls <= max_px:
            self._font_scaled = True
            return
        ratio = max_px / max_ls
        for f in self._fonts.values():
            cur = abs(int(f.cget("size")))
            new = max(6, int(cur * ratio))
            if new != cur:
                f.configure(size=new)
        self._font_scaled = True

    # ── rendering ────────────────────────────────────────────────────────

    def _render(self, blocks: tuple[Block, ...]) -> None:
        # wrap="none" during insert (stable positions); restored below —
        # tables stay un-wrapped via per-tag ``wrap="none"``.
        self.configure(state="normal", wrap="none")
        self.delete("1.0", "end")
        self._table_uid = 0
        self._links = []

        for block in blocks:
            match block:
                case Heading(text=text):
                    self._insert_inline(text, ("heading",))
                    self.insert("end", "\n")

                case Paragraph(text=text):
                    self._insert_inline(text, ("normal",))
                    self.insert("end", "\n")

                case CodeBlock(text=text):
                    self.insert("end", text, "codeblock")
                    self.insert("end", "\n")

                case List(items=items):
                    for item in items:
                        self.insert("end", "• ", ("normal",))
                        self._insert_inline(item, ("normal",))
                        self.insert("end", "\n")

                case Table() as table:
                    self._render_table(table)

        if self.compare("end-1c", ">", "1.0") and self.get("end-2c", "end-1c") == "\n":
            self.delete("end-2c", "end-1c")

        if self._hover_line:  # hover row below the rendered text
            if self.compare("end-1c", ">", "1.0"):
                self.insert("end", "\n")
            if self._hover_line_url:  # the row is itself a link to the revealed target
                self.insert("end", self._hover_line, ("normal", "link"))
                end = self.index("insert")
                self._links.append((f"{end}-{len(self._hover_line)}c", end, self._hover_line_url))
            elif (inline := self._hover_md_inline()) is not None:
                self._insert_inline(inline, ("normal",))
            else:
                self.insert("end", self._hover_line, "normal")

        self.tag_raise("sel")  # spans created during the render outrank sel again
        self.configure(state="disabled", wrap=self._wrap)
        self.configure(cursor="")  # content swapped → stale hand2 from a link hover
        self._fitted_h = None  # content changed → re-measure height
        self.after_idle(self._fit_width)
        self.after_idle(self._fit_height)

    def _render_table(self, table: Table) -> None:
        self._table_uid += 1
        tag = f"tbl{self._table_uid}"

        widths = self._table_widths(table)
        tabs = tuple(accumulate(widths[:-1])) if len(widths) > 1 else ()

        self.tag_configure(
            tag,
            tabs=tabs,
            wrap="none",
            lmargin1=0,
            lmargin2=0,
            spacing1=2,
            spacing3=2,
        )

        self._render_table_row(tag, table.header, len(widths), header=True)
        for row in table.rows:
            self._render_table_row(tag, row, len(widths))

    def _render_table_row(
        self,
        tag: str,
        row: tuple[Inline, ...],
        ncols: int,
        *,
        header: bool = False,
    ) -> None:
        base = (tag, "table_header" if header else "table_cell")

        for j in range(ncols):
            if j:
                self.insert("end", "\t", tag)

            cell = row[j] if j < len(row) else ()
            self._insert_inline(cell, base)

        self.insert("end", "\n", tag)

    # ── style / tag resolution (DRY, cached, theme-aware) ──────────────────

    def _compose_font(self, style_tags: frozenset[str]) -> tkfont.Font:
        """Compose a Tk font from a set of inline style tags (bold/italic/code).

        Composes on the base (plain) font: ``code`` switches the family to
        Consolas, ``bold`` sets weight, ``bold`` + ``code`` → Consolas bold.
        Result is cached keyed by the tag set.
        """
        if style_tags in self._composed_fonts:
            return self._composed_fonts[style_tags]
        base = self._fonts["plain"]
        family = self._fonts["code"].cget("family") if "code" in style_tags else base.cget("family")
        weight = "bold" if "bold" in style_tags else "normal"
        slant = "italic" if "italic" in style_tags else "roman"
        font = tkfont.Font(family=family, size=int(base.cget("size")), weight=weight, slant=slant)
        self._composed_fonts[style_tags] = font
        return font

    def _style_tag(self, style: frozenset[str]) -> str:
        """Resolve *style* set to a Tk tag name, creating a composed tag if needed.

        Single-tag styles reuse the existing tag (``bold``/``italic``/``code``);
        multi-tag styles (``bold+code``) get a cached composed tag
        ``bold_code`` with themed foreground for code.  Idempotent — repeated
        calls for the same *style* reuse the cached tag/font.
        """
        if len(style) == 1:
            return next(iter(style))
        tag = "_".join(sorted(style))
        if style not in self._composed_fonts:
            cfg: dict[str, object] = {"font": self._compose_font(style)}
            if "code" in style:
                cfg["foreground"] = theme.CODE_FG
            self.tag_configure(tag, **cfg)
            self.tag_raise(tag)
        return tag

    def _classify_tags(self, tags: frozenset[str]) -> tuple[frozenset[str], frozenset[str], str | None]:
        """Partition *tags* into (style, colors, link_url).

        * style — subset of :data:`STYLE_TAGS` (bold/italic/code)
        * colors — color names (in ``self._colors`` or matching ``_COLOR_NAME``)
        * link_url — remaining tag, if any, treated as link URL
        """
        style = tags & STYLE_TAGS
        colors = frozenset(
            t for t in tags if t not in style and (t in self._colors or _COLOR_NAME.fullmatch(t))
        )
        link_url = next((t for t in tags if t not in style and t not in colors), None)
        return style, colors, link_url

    def _insert_inline(self, inline: Inline, base_tags: tuple[str, ...]) -> None:
        """Insert inline spans with correct tag application.

        Link-free spans are first expanded by :func:`_path_spans` — bare
        filesystem paths become clickable file-name links.
        """
        for text, tags in self._rendered_spans(inline):
            if not tags:
                self.insert("end", text, base_tags)
                continue

            style, colors, link_url = self._classify_tags(tags)
            applied: list[str] = list(base_tags)

            # Color tags — configure foreground once, reuse tag
            for c in colors:
                if c in self._colors:
                    self.tag_configure(c, foreground=self._colors[c])
                applied.append(c)

            if style:
                applied.append(self._style_tag(style))

            if link_url is not None:
                applied.append("link")
                self.insert("end", text, tuple(applied))
                end = self.index("insert")
                self._links.append((f"{end}-{len(text)}c", end, link_url))
            else:
                self.insert("end", text, tuple(applied))

    def link_text_for_url(self, url: str) -> str | None:
        """Displayed text of the first link span targeting *url* (``None`` if absent)."""
        return next((self.get(start, end) for start, end, u in self._links if u == url), None)

    def link_url_at(self, index: str) -> str | None:
        """Target URL of the link span containing *index* (``None`` outside links).

        Duck-typed hook for :mod:`tcm_gui._rtf_clipboard` — any Text widget
        exposing it exports clickable links (RTF ``HYPERLINK`` / HTML ``<a>``).
        """
        return next(
            (
                url
                for start, end, url in self._links
                if self.compare(start, "<=", index) and self.compare(index, "<", end)
            ),
            None,
        )

    def link_at(self, x: int, y: int) -> str | None:
        """Target URL of the link span at widget coordinates ``(x, y)``."""
        return self.link_url_at(self.index(f"@{x},{y}"))

    def _activate_link(self, url: str) -> None:
        """Forward the activated link and its source base to ``on_link``."""
        if self._on_link is not None:
            self._on_link(url, self._base)

    # ── table metrics ────────────────────────────────────────────────────

    def _rendered_spans(self, inline: Inline) -> Iterator[Span]:
        """Spans exactly as :meth:`_insert_inline` renders them — paths shrunk.

        Measurement must use this too, otherwise a status showing a shrunk file
        name reserves width for the full path and leaves dead space after the text.
        """
        root = self._allowed_dir() if self._allowed_dir else ""
        return chain.from_iterable(_path_spans(text, tags, root) for text, tags in inline)

    def _table_widths(self, table: Table) -> tuple[int, ...]:
        def width(cell: Inline) -> int:
            return self._CELL_PAD + sum(
                self._span_font(tags, "plain").measure(text) for text, tags in self._rendered_spans(cell)
            )

        return tuple(
            max(map(width, column), default=0)
            for column in zip_longest(table.header, *table.rows, fillvalue=())
        )

    # ── fonts / tags ─────────────────────────────────────────────────────

    def _build_fonts(self, spec: FontSpec) -> dict[str, tkfont.Font]:
        base = self._font_from(spec)
        family = base.cget("family")
        size = int(base.cget("size"))
        heading_size = size + 1 if size > 0 else size - 1

        return {
            "plain": base,
            "bold": tkfont.Font(family=family, size=size, weight="bold"),
            "italic": tkfont.Font(family=family, size=size, slant="italic"),
            "heading": tkfont.Font(family=family, size=heading_size, weight="bold"),
            "code": tkfont.Font(family="Consolas", size=size),
        }

    @staticmethod
    def _font_from(spec: FontSpec) -> tkfont.Font:
        if spec is None:
            return tkfont.nametofont("TkDefaultFont").copy()

        if isinstance(spec, tkfont.Font):
            return spec.copy()

        if isinstance(spec, str):
            try:
                return tkfont.nametofont(spec).copy()
            except tk.TclError:
                return tkfont.Font(family=spec)

        return tkfont.Font(font=spec)

    def _configure_tags(self) -> None:
        # Data-driven tag setup — single source for font/foreground/background
        for tag, font_key, extra in (
            ("normal", "plain", {}),
            ("bold", "bold", {}),
            ("italic", "italic", {}),
            (
                "code",
                "code",
                {
                    "foreground": theme.CODE_FG,
                    "background": theme.CODE_BG,
                    "selectforeground": theme.CODE_SEL_FG,
                    "selectbackground": theme.CODE_SEL_BG,
                },
            ),
            ("heading", "heading", {"spacing1": 4, "spacing3": 2}),
            ("codeblock", "code", {"lmargin1": 8, "lmargin2": 8, "spacing1": 2, "spacing3": 2}),
            ("table_header", "bold", {}),
            ("table_cell", "plain", {}),
        ):
            self.tag_configure(tag, font=self._fonts[font_key], **extra)
        self.tag_configure(
            "link", foreground=theme.LINK_FG, selectforeground=theme.LINK_SEL_FG, underline=True
        )

    def _raise_span_tags(self) -> None:
        for tag in ("code", "bold", "italic", "link"):
            self.tag_raise(tag)

    # ── size management ──────────────────────────────────────────────────

    def _on_configure(self, _event: tk.Event) -> None:
        """Widget resized — recompute width and height (only after font scaled)."""
        if self._font_scaled and not self._autosizing and not self._sizing_width:
            self.after_idle(self._fit_width)
            self.after_idle(self._fit_height)

    def _fit_width(self) -> None:
        """Measure natural content width from AST + per-span font metrics.

        Walks the parsed blocks (not raw widget text) so each inline
        span is measured with its **actual** font — code (Consolas) is
        wider than bold (Segoe UI) for the same text, so using
        ``bold.measure()`` for everything underestimates.

        If the natural width fits the window, keeps ``wrap="none"``
        (tight contraction).  Otherwise switches to ``wrap="word"`` and
        caps to window width.  Once ``wrap="word"`` is set, does not
        switch back — prevents oscillation on ``<Configure>`` cycles.
        """
        if not self._font_scaled or self._sizing_width:
            return

        if str(self.cget("wrap")) == "word":
            return

        self._sizing_width = True
        try:
            blocks = self._current or ()
            if not blocks and not self._hover_line:
                self.place_configure(width=1)
                return
            px_pad = int(self.cget("padx")) * 2
            natural = self._natural_width(blocks, px_pad)
            if natural == 0:
                self.place_configure(width=1)
                return

            win_w = self.winfo_toplevel().winfo_width() - 16
            if natural <= win_w:
                self.place_configure(width=natural)
            else:
                self.configure(wrap="word")
                self.place_configure(width=win_w)
        finally:
            self._sizing_width = False

    def _natural_width(self, blocks: tuple[Block, ...], px_pad: int) -> int:
        """Widest display-line pixel width from AST + font metrics."""
        mx = 0
        for block in blocks:
            match block:
                case Heading(text=inline):
                    mx = max(mx, self._inline_width(inline, "heading") + px_pad)
                case Paragraph(text=inline):
                    mx = max(mx, self._inline_width(inline, "plain") + px_pad)
                case CodeBlock(text=text):
                    code = self._fonts["code"]
                    for line in text.split("\n"):
                        w = code.measure(line or " ") + px_pad + 16  # lmargin
                        mx = max(mx, w)
                case List(items=items):
                    for item in items:
                        mx = max(mx, self._inline_width(item, "plain") + px_pad + 12)  # "• " prefix
                case Table() as table:
                    mx = max(mx, sum(self._table_widths(table)) + px_pad)
        if self._hover_line:  # the hover row is rendered content too — never clipped
            row_w = (
                self._inline_width(inline, "plain")
                if (inline := self._hover_md_inline()) is not None
                else self._fonts["plain"].measure(self._hover_line)
            )
            mx = max(mx, row_w + px_pad)
        return mx

    def _span_font(self, tags: frozenset[str], fallback: str) -> tkfont.Font:
        """Resolve the Tk font for a span's style-tag set."""
        style = tags & STYLE_TAGS
        return (
            self._fonts[fallback]
            if not style
            else self._fonts[next(iter(style))]
            if len(style) == 1
            else self._compose_font(style)
        )

    def _inline_width(self, inline: Inline, fallback: str) -> int:
        """Pixel width of one inline span sequence using rendered spans and per-span fonts."""
        return sum(
            self._span_font(tags, fallback).measure(text) for text, tags in self._rendered_spans(inline)
        )

    def _fit_height(self) -> None:
        """Set height so all display lines (incl. tag spacing) are visible.

        ``dlineinfo`` clips reported height to the widget's visible area,
        so we expand to a generous height first.  The widget is moved
        off-screen during measurement so the expand→shrink cycle is
        invisible (no flicker).

        ``_fitted_h``/``_fitted_w`` cache prevents the
        ``<Configure>`` re-entry loop.
        """
        if not self._autoheight or self._autosizing or not self._font_scaled:
            return

        if self.winfo_width() <= 10:
            self.after(50, self._fit_height)
            return

        cur_w = self.winfo_width()
        if self._fitted_h is not None and self._fitted_w == cur_w:
            if abs(self.winfo_height() - self._fitted_h) <= 1:
                return

        self._autosizing = True
        try:
            text = self.get("1.0", "end-1c")
            if not text:
                self.place_configure(height="")
                self.configure(height=1)
                self._fitted_h = 1
                self._fitted_w = cur_w
                return

            # Move off-screen + expand so dlineinfo reports true geometry.
            saved_x = self.place_info().get("x", "") or "0"
            self.place_configure(x=-10000, height=2000)
            self.update_idletasks()

            # Walk display lines → actual required pixel height.
            idx = "1.0"
            max_bottom = 0
            for _ in range(200):
                dl = self.dlineinfo(idx)
                if dl is None:
                    break
                max_bottom = max(max_bottom, dl[1] + dl[3])
                nxt = self.index(f"{idx} + 1 displayline")
                if self.compare(nxt, "==", idx):
                    break
                idx = nxt

            # Restore position + set exact pixel height.
            self._fitted_h = max(1, max_bottom)
            self._fitted_w = cur_w
            self.place_configure(x=saved_x, height=self._fitted_h)
            self.update_idletasks()
        finally:
            self._autosizing = False
