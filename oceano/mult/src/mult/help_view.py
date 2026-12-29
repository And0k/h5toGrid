"""Field help — the `config_reference.md` reader, reused and placed next to the sheet.

``tcm_gui`` answers a field's hover with a short line in the status bar and a long one on
dwell, both parsed out of ``config_reference.md`` by :mod:`tcm_gui._help`.  The workbench
reuses that reader rather than writing a second one: a second copy of the same tables is a
second thing to forget when the reference grows, and the Tk help would still be right while
the web one lied.

Nothing here parses markdown.  The short line is what the reference's own summary column
holds; the body is the same text plus the section's detail, which is what the Tk dwell tip
shows.  A path with no entry answers ``("", "")`` — the sheet has rows the reference does
not describe, and a lookup that raised would break the page on an undocumented field.
"""

from __future__ import annotations

import re
from typing import Any

from utils import log_init

from mult import i18n

lf = log_init.LoggingStyleAdapter(__name__)

#: `Ag[0]` → `Ag`: the sheet shows an indexed row, the reference documents the field.
_INDEX = re.compile(r"\[\d+\]")

#: language → parsed reference. Bounded by the language list, not by usage.
_CACHE: dict[str, dict[str, Any]] = {}

#: What the pane shows when no field is selected — never a blank box, which renders as a
#: silent gap beside the sheet.
IDLE_HINT = "Select a field to read what it does."


def entries_in(lang: str | None) -> dict[str, Any]:
    """The parsed ``config_reference`` for *lang*, cached.

    ``tcm_gui._help.help_for_path`` resolves the *application's* language through
    ``tcm_gui._i18n``, which under the marimo host is not the one in force — the flag here
    belongs to :mod:`mult.i18n`.  So the per-language pair is used directly: ``doc_path``
    names the localized document and ``parse_reference`` reads it.  Both are public; the
    module's own ``_load`` cache is not, so the cache lives here.
    """
    from tcm_gui import _help

    lang = lang or i18n.detect()
    if lang not in _CACHE:
        try:
            _CACHE[lang] = _help.parse_reference(_help.doc_path(lang).read_text(encoding="utf-8"))
        except OSError:  # a missing reference degrades to no help, never to a broken page
            lf.warning("config_reference missing for {} — field help disabled", lang, exc_info=True)
            _CACHE[lang] = {}
    return _CACHE[lang]


def entry_in(path: str, lang: str | None = None) -> tuple[str, str]:
    """``(short, body)`` for a dotted config *path* in *lang*; ``("", "")`` when unknown.

    Array indices are stripped the way the reference is written:
    ``raw.time_ranges[0]`` is documented as ``raw.time_ranges``, and the
    sheet shows the indexed row.  One regex, one rule, both surfaces.
    """
    entry = entries_in(lang).get(_INDEX.sub("", path))
    if entry is None or not entry.short:
        return "", ""
    detail = entry.body.get("detail") if isinstance(entry.body, dict) else entry.body
    return entry.short, getattr(detail, "short", "") or entry.short


def entry_for(path: str) -> tuple[str, str]:
    """:func:`entry_in` in the detected language — the form a hover and the sheet share."""
    from mult import i18n

    return entry_in(path, i18n.detect())


def build_help(path: str, loc: Any = None) -> Any:
    """The pane beside the sheet, showing *path*'s help and following the language flag.

    The text is a watched attribute, not a bound expression: ``pn.bind`` would re-run on
    every language change *and* on every keystroke elsewhere, and a help pane that flickers
    while you type is worse than one that waits for the flag.
    """
    import panel as pn

    loc = loc or i18n.Loc()
    short, _body = entry_in(path, loc.current)
    pane = pn.pane.Markdown(
        short or i18n.label(loc.current, "workbench.help_idle"), sizing_mode="stretch_width"
    )
    loc.apply(
        pane, "object", fmt=lambda lang: entry_in(path, lang)[0] or i18n.label(lang, "workbench.help_idle")
    )
    return pane


def show_help(pane: Any, path: str, loc: Any = None) -> None:
    """Repoint an existing pane at another field — a selection, not a rebuild.

    Rebuilding would drop the pane's scroll position and re-mount it, which is visible as a
    flash every time the user moves down the sheet.
    """
    loc = loc or i18n.Loc()
    short, _body = entry_in(path, loc.current)
    pane.object = short or i18n.label(loc.current, "workbench.help_idle")
    lf.debug("help → {}", path or "(none)")
