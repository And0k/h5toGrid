"""Locale switching for the workbench.

The Tk chrome already ships EN/RU strings, so the workbench **reuses those files** rather
than typing a second set: each language is the Tk mapping overlaid with the workbench's
own keys (``str.yaml``/``str_ru.yaml`` beside this module).  A translator therefore edits
one place per language, and a key dropped in one language fails
``test_every_language_carries_every_key`` instead of surfacing as an English word in a
Russian pane.

Locale detection reuses :func:`tcm_gui._i18n.resolve_lang` (the same
``LANG``/locale decision as the desktop app), read directly from that YAML rather than
through the module-level ``STRINGS``, which caches only the detected language.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import yaml
from utils import log_init

lf = log_init.LoggingStyleAdapter(__name__)

#: Languages the workbench offers — the two the chrome ships.
LANGS: tuple[str, ...] = ("en", "ru")
# tcm/ is a sibling of mult/ under oceano/, not a child: this file is mult/src/mult/i18n.py.
_TK_STR = Path(__file__).resolve().parents[3] / "tcm" / "src" / "tcm_gui"
_OWN_STR = Path(__file__).resolve().parent


def _load(path: Path) -> dict[str, str]:
    """One string file → mapping; a missing file is an empty contribution, not a crash."""
    if not path.is_file():
        lf.debug("no string file at {}", path)
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise TypeError(f"{path.name} must contain a YAML mapping")
    return {k: v for k, v in data.items() if isinstance(v, str)}


def _tk_strings(lang: str) -> dict[str, str]:
    return _load(_TK_STR / ("str.yaml" if lang == "en" else f"str_{lang}.yaml"))


def _own_strings(lang: str) -> dict[str, str]:
    return _load(_OWN_STR / ("str.yaml" if lang == "en" else f"str_{lang}.yaml"))


#: Chrome translations per language — the Tk files, before the workbench overlay.
TK_STRINGS: Mapping[str, Mapping[str, str]] = {lang: _tk_strings(lang) for lang in LANGS}
#: Effective translations: chrome first, workbench keys overlaid.
STRINGS: Mapping[str, Mapping[str, str]] = {
    lang: {**TK_STRINGS[lang], **_own_strings(lang)} for lang in LANGS
}


def resolved_loc(loc: str | None = None) -> str:
    """The locale to render in — the caller's, else the app's detected one.

    A builder that defaulted to ``"en"`` silently rendered English labels inside a
    Russian session: the path bar said "Directory (scan + Run)" while everything around
    it was translated.
    """
    loc = loc or detect()
    return loc


def label(loc: str | None, key: str) -> str:
    """One lookup; an untranslated key renders as itself rather than raising.

    ``loc=None`` means "no language chosen yet" and resolves to the detected session, so a
    menu that has not been used yet does not silently render English.
    """
    return STRINGS.get(resolved_loc(loc), STRINGS["en"]).get(key, key)


def detect() -> str:
    """The desktop app's language decision, clamped to what the workbench ships."""
    from tcm_gui._i18n import resolve_lang

    return resolve_lang() if resolve_lang() in STRINGS else "en"


#: Flag → language: Panel's dict options are ``{displayed label: value}``, so this is
#: ordered the way the dropdown is. A captioned Select in the first row was a top-level
#: control competing with Scan and Run for the eye.
FLAGS: Mapping[str, str] = {"🇬🇧": "en", "🇷🇺": "ru"}
#: Two letters wide plus a little padding for the glyph — no caption, no arrow.
FLAG_WIDTH = 34
#: Set by :func:`mult.__main__.serve_marimo` before it spawns ``marimo edit``. The
#: editor and the app view are different pages: only the editor has chrome to collide
#: with, and only the editor offers a language control of its own. A child process
#: inherits the environment, so the notebook sees the same answer the launcher acted on.
EDIT_ENV = "MULT_MARIMO_EDIT"


def in_editor() -> bool:
    """Is the workbench being served by ``marimo edit``? Set by the launcher, not guessed."""
    import os

    return os.environ.get(EDIT_ENV, "") not in ("", "0")


#: Where the workbench's own chrome sits relative to the viewport.
#:
#: Both this and :data:`STATUS_FLOAT_STYLE` are `position: fixed`, because the workbench is
#: no longer the page — under the marimo host it is one cell output, where a
#: `position: absolute` element is bounded by the cell box and lands mid-page.
#:
#: The flag is top-**right**, but *below* the host's own top-right controls rather than
#: beside them. Reported twice: first "the flag is inside the cell", then "it is behind the
#: buttons". omarchy — and any window manager — owns a band at the top-right where marimo's
#: Shutdown/panel buttons sit, so the flag starts under that band. The offset is in ``rem``
#: so it tracks the host's chrome height rather than a pixel guess.
FLOAT_STYLE: dict[str, str] = {
    "position": "fixed",
    "top": "3.25rem",  # clear of the host's top-right control band
    "right": "0.75rem",
    "z-index": "100",
}

#: The status line is pinned to the **bottom** of the viewport, above the omarchy bar and
#: outside the cell, so it never scrolls away with the panes. A full-width overlay: the
#: workbench reserves no space for it, which is the point — a status you have to scroll to
#: is not a status line.
STATUS_FLOAT_STYLE: dict[str, str] = {
    "position": "fixed",
    "left": "0",
    "right": "0",
    "bottom": "1.9rem",  # just above the omarchy status bar
    "z-index": "100",
    "padding": "2px 10px",
    "background": "var(--panel-background-color, rgba(255, 255, 255, 0.92))",
    "border-top": "1px solid var(--panel-border-color, #ccc)",
    "font-size": "0.9rem",
}
#: Only the button box is stripped: the dropdown arrow stays, because it is the affordance
#: that says "clicking me opens something". The list itself is the browser's own.
FLAG_CSS: str = """
.locale-flag.bk-btn {
  padding: 0 4px;
  font-size: 1.05rem;
  line-height: 1.4;
  background: transparent;
  border: 1px solid transparent;
}
.locale-flag.bk-btn:hover { background: rgba(0, 0, 0, 0.06); border-color: rgba(0, 0, 0, 0.12); }
"""


@dataclass
class LocalePicker:
    """One ``MenuButton``: the flag is its face, ``clicked`` is the chosen language.

    ``root`` is what the layout places; ``button`` is the whole control.  ``MenuButton`` has no
    ``value`` — the language arrives on ``clicked`` as the item's *value*, and ``None`` means
    "nothing chosen yet", which :func:`label` routes through :func:`resolved_loc` so the
    detected session still applies.
    """

    root: Any
    button: Any


def locale_picker() -> LocalePicker:
    """A bare flag, floated to the top right; clicking it opens the language list.

    ``pn.widgets.MenuButton`` is exactly this control, so it is used rather than imitated: a
    Column of a Button plus a hidden ``Select`` needed two clicks and painted a ``description``
    tooltip that read as a stray panel.  Panel is right for this — just not a ``Select``
    restyled with CSS, which can strip chrome but never the browser's own option list.
    """
    import panel as pn

    button = pn.widgets.MenuButton(
        label=flag_of(detect()),
        items=[(flag, code) for flag, code in FLAGS.items()],
        color="light",
        width=FLAG_WIDTH,
        margin=(0, 0, 0, 0),
        styles={"class": "locale-flag"},
        stylesheets=[FLAG_CSS],  # a plain string: the param wants CSS text, not a model
    )

    def _repaint(event: Any) -> None:
        """The face is the current language, so choosing one must repaint it.

        This watcher lived on the earlier Column+Button version and was lost in the move to a
        single MenuButton: the list worked while the button kept showing the old flag.

        `param.watch` hands the callback an **Event**, not the value - passing it straight to
        `flag_of` silently returned the *fallback* flag, so the face froze on the first entry.
        """
        clicked = event.new
        button.label = flag_of(clicked) if clicked else flag_of(detect())

    button.param.watch(_repaint, "clicked")
    return LocalePicker(
        # The editor's own toolbar owns the viewport corner and it already carries a
        # language control, so there the flag is an ordinary part of the workbench's first
        # row; only the app view has free space worth floating into.
        root=button if in_editor() else pn.Column(button, styles=FLOAT_STYLE, margin=(0, 0, 0, 0)),
        button=button,
    )


def flag_of(lang: str) -> str:
    """The language's flag — the picker's displayed value."""
    return next((flag for flag, code in FLAGS.items() if code == lang), next(iter(FLAGS)))


def _lookup(lang: str | None, key: str, fallback: str) -> str:
    """One translation in *lang*, with an explicit *fallback* when no language carries *key*."""
    return STRINGS.get(resolved_loc(lang), STRINGS["en"]).get(key, fallback)


def _write(obj: Any, attr: str, text: str) -> None:
    """Set the attribute if it has actually changed - a watcher fires on every click."""
    if getattr(obj, attr, None) != text:
        setattr(obj, attr, text)


def follow(lp: LocalePicker, obj: Any, attr: str, text: str | Any) -> None:
    """Keep ``obj.attr`` at *text* in the current language, now and after every choice.

    **Why a watcher and not ``pn.bind``:** a bound expression assigned to a String param —
    ``Button(label=pn.bind(...))`` — is resolved *once*, at assignment.  Panel hands the
    value to the parameter and the binding is gone: ``button.label`` is a plain ``str`` and
    changing the language changes nothing.  Only a *pane-returning* bind stays live, which
    is no use for a button caption.  So reactivity for a plain attribute is an explicit
    watch, and the initial write belongs to it - a caption must be right before any click.
    """
    resolve = text if callable(text) else lambda lang, _t=text: _lookup(lang, _t, _t)
    _write(obj, attr, resolve(lp.button.clicked))
    lp.button.param.watch(lambda event: _write(obj, attr, resolve(event.new)), "clicked")


def _header(lang: str | None, head: str, key: str, tail: str) -> str:
    """``### {caption}: {tail}`` — a caption and a value in one string."""
    caption = _lookup(lang, key, key)
    return f"{head}{caption}: {tail}" if tail else f"{head}{caption}"


def caption_line(lang: str | None, key: str, value: str) -> str:
    """One caption and a literal value on the same line — the shape the path hint needs."""
    return f"{_lookup(lang, key, key)} `{value}`"


@dataclass(frozen=True)
class Loc:
    """The workbench's locale handle: captions that follow the flag, and the language now.

    A builder must never capture ``detect()`` — that reads the machine's locale once, so a
    *frozen* string went into every label while the flag's own watcher repainted the face
    beside it.  So a locale travels instead of a language, and :meth:`apply` is the single
    door into reactivity; with no picker attached every method is a plain value, which is
    what the headless tests want.
    """

    lang: str = ""
    picker: LocalePicker | None = None

    @property
    def current(self) -> str:
        """The language in force *right now* — for text composed at call time."""
        return (self.picker.button.clicked if self.picker else None) or self.lang or detect()

    def caption(self, key: str, fallback: str | None = None) -> str:
        """The caption for *key*, in the language in force — a plain string.

        A tab caption must not leak ``workbench.<name>`` into the bar, hence the fallback.
        """
        return _lookup(self.current, key, key if fallback is None else fallback)

    def apply(
        self,
        obj: Any,
        attr: str,
        key: str | None = None,
        *,
        fallback: str | None = None,
        fmt: Callable[[str | None], str] | None = None,
    ) -> None:
        """Point *obj*.<attr> at a caption and keep it there across language changes.

        Exactly one of *key* (a single translation) or *fmt* — a ``fn(language)`` for a
        caption composed with a value, such as a header carrying its probe's stem.
        """
        resolve = fmt or partial(_lookup, key=key or "", fallback=key if fallback is None else fallback)
        if self.picker is None:
            _write(obj, attr, resolve(self.current))
        else:
            follow(self.picker, obj, attr, resolve)

    def widget(self, factory: Any, key: str, *, attr: str = "label", fallback: str | None = None) -> Any:
        """Build a widget whose *attr* is caption(*key*) and follows the flag.

        The caption is written twice on purpose: once so the widget reads correctly before
        anyone clicks, once as a live watch.
        """
        obj = factory(**{attr: self.caption(key, fallback)})  # Panel widgets are keyword-only
        self.apply(obj, attr, key, fallback=fallback)
        return obj

    def md(self, key: str, tail: str = "", level: int = 3) -> Any:
        """A ``### {caption}: {tail}`` header whose text follows the flag."""
        import panel as pn

        head = f"{'#' * level} "
        pane = pn.pane.Markdown(f"{head}{self.caption(key)}: {tail}")
        self.apply(pane, "object", fmt=partial(_header, head=head, key=key, tail=tail))
        return pane
