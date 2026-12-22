"""Local-first frontend resources — and a loud failure when they are missing.

Two Panel knobs, and only together are the page local: ``pn.config.inline`` inlines the
*JavaScript*, while every model's own CSS and the bundled themes keep their
``https://cdn.holoviz.org/…`` addresses and are fetched at run time, so ``inline`` alone leaves a
page that reaches out to the internet for its styling — the browser test ``test_browser_ui``
fails on the CSS *after* the JS is local. The CSS half is bokeh's prioritized
``settings.resources``, whose ``inline`` mode covers both. Complain here, at startup, with the
installing command — never silently fall back to the public CDN, whose outage would render an
unstyled workbench with no error anywhere.

Every decision this module makes is logged at ``debug``: the resource mode, whether it took, the
extensions Panel loaded and the payload directory. A resource fix that does not apply is
indistinguishable from one that does until a user on a closed network sees an empty window, so
the state is stated rather than assumed.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from utils import log_init

lf = log_init.LoggingStyleAdapter(__name__)


class MissingLocalResources(RuntimeError):
    """The installed ``panel`` cannot serve its own frontend without the CDN."""


def _has(relative: str) -> bool:
    spec = importlib.util.find_spec("panel")
    if spec is None or not spec.submodule_search_locations:
        return False
    base = Path(spec.submodule_search_locations[0])
    models = [p for p in (base / "dist").rglob("*.js") if p.is_file()]
    css = [p for p in (base / "dist").rglob("*.css") if p.is_file()]
    return bool(models and css) if relative == "dist" else False


def require_local(pn, *extensions: str) -> list[str]:
    """Set local resource mode; raise with the fix when the package cannot do it.

    Loads *extensions* first: without them, their JS/CSS never enter the inlined bundle
    and the page fetches them from the CDN — no error, just a half-local page. Returns
    the extensions Panel actually loaded, so the caller can assert on them.

    Asks Panel what it can serve rather than asserting on its version: ``pn.config.inline``
    makes marimo inline the bundles it *has*. When the ``dist/`` payload is absent (a bad
    install, a stripped wheel), that flag silently produces a page that still fetches —
    so check the payload first and fail with the installing command instead.
    """
    if not _has("dist"):
        raise MissingLocalResources(
            "the installed `panel` has no local dist/ payload, so the workbench cannot be "
            "served without the public CDN. Reinstall it, e.g.:\n"
            "  pixi run -e mult -- python -m pip install --force-reinstall panel\n"
            "and re-run the off-origin browser test to prove it."
        )
    pn.extension(*extensions)
    pn.config.inline = True
    # `inline` alone only covers the JavaScript: every model's own CSS (`dist/css/button.css`,
    # the bundled themes) is still addressed to the CDN and fetched at run time, so a "local"
    # page reaches out to the internet for its styling. `resources` is the one mode for both.
    #
    # The knob is bokeh's *prioritized* setting, not `pn.config.resources` — that attribute does
    # not exist on panel 1.9, and `hasattr` around it turned the whole fix into a silent no-op
    # (the guard the module docstring warns against, one layer down). It also must be
    # `set_value`: plain assignment writes the descriptor and `use_cdn()` keeps answering True.
    # EAFP is kept honest by reading the mode back and complaining when it did not take.
    from bokeh.settings import settings
    from panel.config import panel_extension

    settings.resources.set_value("inline")
    loaded = list(panel_extension._loaded_extensions)
    mode = settings.resources(default="server")
    lf.debug(
        "local frontend: resources={} inline={} extensions={} panel={}",
        mode,
        pn.config.inline,
        loaded,
        _panel_dir(),
    )
    if mode != "inline":
        lf.warning(
            "bokeh refused resources=inline (mode={}) — the workbench will fetch its CSS from "
            "cdn.holoviz.org and render unstyled when that CDN is unreachable",
            mode,
        )
    return loaded


def _panel_dir() -> str:
    """The installed panel's own directory — the payload :func:`_has` measured, named in the log."""
    spec = importlib.util.find_spec("panel")
    return (
        str(Path(spec.submodule_search_locations[0]).resolve())
        if spec and spec.submodule_search_locations
        else "?"
    )
