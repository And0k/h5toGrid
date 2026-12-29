"""Shared fixtures for tcm_gui tests."""

from __future__ import annotations

import fnmatch
import re
import tkinter as tk
from itertools import takewhile
from pathlib import Path
from types import SimpleNamespace

import pytest

from tcm import _constants, config, policy

# Filename patterns → disjoint GUI subgroup marker (first match wins).  The
# groups partition `tests/_tcm_gui/` by feature so each can run independently;
# `gui_other` catches future files until they are assigned explicitly.
_GUI_GROUP_MARKERS: dict[str, tuple[str, ...]] = {
    "gui_workflow": (
        "test_gui_scan_run.py",
        "test_reload.py",
        "test_entry_streams.py",
        "test_worker_scan_log.py",
        "test_progress_bridge.py",
        "test_poll_resilience.py",
        "test_pause_gate.py",
        "test_log_bridge.py",
        "test_log_debug_filter.py",
        "test_log_splitter.py",
        "test_stage_tree_*.py",
        "test_stage_log_nav.py",
        "test_journal*.py",
        "test_tab_rail_disable.py",
    ),
    "gui_sheet": (
        "test_sheet*.py",
        "test_metadata_*.py",
        "test_cell_spec.py",
        "test_dirty_revision.py",
        "test_path_*.py",
        "test_numbered_dropdown_expand.py",
        "test_date_placeholder_edit.py",
        "test_placeholder_write_untrack.py",
        "test_lazy_fill.py",
        "test_hover_hide.py",
        "test_layout_independent_copy.py",
        "test_rtf_clipboard.py",
        "test_meta_pairs.py",
        "test_instant_calib.py",
    ),
    "gui_docs": (
        "test_help_*.py",
        "test_md_parse.py",
        "test_status_*.py",
        "test_about_build_meta.py",
        "test_documentation_browser.py",
        "test_allowed_paths.py",
        "test_i18n_fmt.py",
        "test_const_meta.py",
        "test_f1_status_label.py",
    ),
    "gui_window": ("test_close_guard.py", "test_window_placement.py", "test_full_mode*.py"),
}


def pytest_collection_modifyitems(items):
    """Apply one disjoint GUI subgroup marker from the test file's name."""
    gui_dir = Path(__file__).parent
    for item in items:
        if gui_dir not in item.path.parents:
            continue
        for marker, patterns in _GUI_GROUP_MARKERS.items():
            if any(fnmatch.fnmatchcase(item.path.name, pattern) for pattern in patterns):
                item.add_marker(getattr(pytest.mark, marker))
                break
        else:
            item.add_marker(pytest.mark.gui_other)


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
    token = policy._io.set(policy.IOPolicy(config.UseH5.AUTO, _constants.H5_AVAILABLE))
    yield
    policy._io.reset(token)
    # NOTE: gc.collect() intentionally omitted — it dominated runtime (~3x
    # slower) and full suites stay green; HDF5 handles are released by their
    # owning context managers/fixture teardown.


# Theme isolation: ``theme.apply_theme_defaults`` mutates module globals in
# place (see ``theme.apply_theme_defaults``), so any earlier test that calls it
# (e.g. ``test_hover_hide._build_app_minimal``) leaves dark-palette values
# (``CELL_DEFAULT_VAL_FG == "#4DA6FF"``) behind for all later tests. Tests below
# that pin light-mode colors fail after such a test runs first — restore the
# light palette snapshot after each test.
@pytest.fixture(autouse=True)
def _isolate_stage_sections():
    """A GUI action may open a journal span (``User``): never leak it into the next test."""
    from tcm import stage_ctx

    before = stage_ctx._cv_section.get()
    yield
    stage_ctx._cv_section.set(before)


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
