"""Shared fixtures for tcm_gui tests."""

from __future__ import annotations

import re
import tkinter as tk
from itertools import takewhile
from types import SimpleNamespace

import pytest

from tcm import _constants, policy, schema

_REF_DOC = {"en": "config_reference.md", "ru": "config_reference_Ru.md"}
"""Reference doc filename per language — single source of truth for doc-driven tests."""


def ref_doc_text(lang: str) -> str:
    """Raw ``config_reference[_Ru].md`` source for *lang*.

    Derive test expectations from this text, never hardcode doc phrases —
    the markdown stays the single source of truth.
    """
    return (_constants.DOC_DIR / "reference" / _REF_DOC[lang]).read_text(encoding="utf-8")


@pytest.fixture(params=["en", "ru"], ids=["en", "ru"])
def real_reference(request):
    """Parsed real reference doc — ``SimpleNamespace(lang, text, entries)``.

    ``text`` is the raw markdown (source of truth); ``entries`` is
    ``parse_reference(text)``.  Skips when the doc file is absent.
    """
    from tcm_gui._help import parse_reference

    lang = request.param
    path = _constants.DOC_DIR / "reference" / _REF_DOC[lang]
    if not path.is_file():
        pytest.skip(f"{path} not found")
    text = path.read_text(encoding="utf-8")
    return SimpleNamespace(lang=lang, text=text, entries=parse_reference(text))


@pytest.fixture
def detailed_prose():
    """Callable ``(text, section)`` → leading fragment of the section's ``### Detailed`` prose.

    Derives expectations from the reference markdown — the single source of
    truth (same contract as :func:`ref_doc_text`); never hardcode doc phrases.
    """

    def get(text: str, section: str) -> str:
        after = text.partition(f"## {section}")[2].partition("### Detailed")[2]
        para = " ".join(takewhile(str.strip, after.strip().splitlines()))
        return " ".join(re.split(r"[(`]", para, maxsplit=1)[0].split())

    return get


# Auto-configure use_h5 for all tests (mirrors policy._io.set(policy.IOPolicy.resolve(cfg)))
@pytest.fixture(autouse=True)
def _auto_use_h5_set():
    """Set use_h5 based on H5_AVAILABLE before each test.

    Restores the previous value after the test (ContextVar token), preventing
    state leakage into tests running after this suite (e.g. root tests' H5
    discovery must not inherit a forced ``use_h5=False``).
    """
    token = policy._io.set(policy.IOPolicy(schema.UseH5.AUTO, _constants.H5_AVAILABLE))
    yield
    policy._io.reset(token)
    import gc

    gc.collect()  # force HDF5 C-object cleanup while handles are still valid


# Theme isolation: ``theme.apply_theme_defaults`` mutates module globals in
# place (see ``theme.apply_theme_defaults``), so any earlier test that calls it
# (e.g. ``test_hover_hide._build_app_minimal``) leaves dark-palette values
# (``CELL_DEFAULT_VAL_FG == "#4DA6FF"``) behind for all later tests. Tests below
# that pin light-mode colors fail after such a test runs first — restore the
# light palette snapshot after each test.
@pytest.fixture(autouse=True)
def _restore_theme_globals():
    """Snapshot light-palette globals around each test; restore them after."""
    import tcm_gui.theme as _theme

    snap = {k: getattr(_theme, k) for k in _theme._GLOBAL_KEYS}
    snap_colors = dict(_theme.TAG_COLORS)
    yield
    for k, v in snap.items():
        setattr(_theme, k, v)  # type: ignore[attr-defined]
    _theme.TAG_COLORS.clear()
    _theme.TAG_COLORS.update(snap_colors)


@pytest.fixture(scope="session", autouse=True)
def _session_tk_root():
    """Keep the first Tk interpreter alive for the entire test session.

    tksheet caches ``PhotoImage`` objects (``sheet_ops.select_all_image`` etc.)
    in the **first** Tk interpreter that creates a ``Sheet``.  When that
    interpreter is destroyed, the cached images become stale — any later test
    that creates a *new* Tk interpreter and opens a text editor will crash
    with ``TclError: image "pyimageNN" doesn't exist``.

    Creating the session's first Tk root once and keeping it alive until the
    end ensures all tksheet PhotoImage objects remain valid throughout.
    A dummy ``Sheet`` is created in this interpreter to force ``sheet_ops``
    to bind its images here (before any test-specific interpreter exists).
    """
    try:
        root = tk.Tk()
        root.withdraw()
        # Force tksheet's sheet_ops to bind its PhotoImage objects in this
        # interpreter — the one that stays alive for the entire session.
        from tksheet import Sheet

        _init_sh = Sheet(root, show_header=False, show_horizontal_grid=False, show_vertical_grid=False)
        _init_sh.destroy()
        yield root
        root.destroy()
    except tk.TclError:
        yield None
