"""RTF/HTML clipboard copy for the GUI log widget.

Split from test_gui_actions.py.  Pure RTF/HTML builder tests stay in the
normal suite; every test that reads or WRITES the real OS clipboard carries
``@pytest.mark.clipboard``.  Those are deselected by default
(``-m "not clipboard"`` in ``pyproject.toml``) and run explicitly with
``pytest -m clipboard``.
"""

from __future__ import annotations

import time

import pytest


# --------------------------------------------------------------------------- #
# RTF clipboard: _esc and build_rtf produce valid RTF with color table
# --------------------------------------------------------------------------- #


class TestRtfClipboard:
    """_esc and build_rtf produce well-formed RTF for colored ScrolledText."""

    @pytest.fixture(scope="class")
    @classmethod
    def _tk_root(cls):
        """One root per class — `tk.Tk()` N times in one process exhausts Tcl's
        `tcl_findLibrary` lookup on Windows pixi.

        If a previous module's Tk root exhausted that lookup (see
        ``test_const_meta.py`` for the same pattern), ``tk.Tk()`` raises
        ``TclError`` — yield ``None`` so dependent tests skip instead of erroring.
        """
        import tkinter as tk

        try:
            root = tk.Tk()
            root.withdraw()
            yield root
            root.destroy()
        except tk.TclError:
            yield None

    @pytest.fixture()
    def _tk_text(self, _tk_root):
        """Fresh Text widget on the shared root; tag configs declared once
        and inherited cheaply across the class."""
        import tkinter as tk

        if _tk_root is None:
            pytest.skip("Tk unavailable — Tcl interpreter already destroyed")
        w = tk.Text(_tk_root, font=("Consolas", 11))
        w.tag_configure("err", foreground="red")
        w.tag_configure("info", foreground="#0070A0")
        yield w
        w.destroy()

    @pytest.mark.parametrize(
        ("input_s", "expected"),
        [
            pytest.param("hello world", "hello world", id="ascii-passthrough"),
            pytest.param("test 123", "test 123", id="ascii-digits"),
            pytest.param("a{b}c", "a\\{b\\}c", id="braces"),
            pytest.param("a\\b", "a\\\\b", id="backslash"),
            pytest.param("line1\nline2", "line1\\par\nline2", id="newline"),
        ],
    )
    def test_esc_basic(self, input_s, expected):
        """_esc handles ASCII, braces, backslash, newline."""
        from tcm_gui._rtf_clipboard import _esc

        assert _esc(input_s) == expected

    def test_esc_unicode_above_127(self):
        """Unicode >127 → \\uN? (codepoints ≤ 32767 used directly; >32767 signed)."""
        from tcm_gui._rtf_clipboard import _esc

        # © = U+00A9 = 169 → ≤ 32767 → \u169?
        assert "\\u169?" in _esc("\u00a9")
        # Cyrillic 'й' = U+0439 = 1081 → ≤ 32767 → \u1081? (direct codepoint)
        assert "\\u1081?" in _esc("\u0439")
        # Emoji 😀 = U+1F600 = 128512 → > 32767 → signed: 128512-65536 = 62976
        # But 128512-65536 = 62976 which is also > 32767... let me recalculate:
        # 128512 - 65536 = 62976 — that's wrong, 128512-65536 = -62976... no:
        # 128512 - 65536 = 62976? No: 65536 - 128512 = -62976, but subtracting gives 62976.
        # Actually: 128512 - 65536 = 62976. But that's not signed 16-bit.
        # The formula `cp - 65536` maps to signed 16-bit range:
        # 65535 → -1, 65534 → -2, ..., 32768 → -32768
        # For U+1F600 (128512): 128512 > 65535 → needs surrogate pair.
        # RTF \u only handles up to U+FFFF. Beyond that is emoji territory.
        # We test with U+8000 = 32768 → signed: 32768-65536 = -32768
        assert "\\u-32768?" in _esc("\u8000")

    def test_build_rtf_no_tags(self, _tk_text):
        """Plain text → RTF with empty colortbl."""
        from tcm_gui._rtf_clipboard import build_rtf

        _tk_text.insert("1.0", "plain")
        rtf = build_rtf(_tk_text)
        assert rtf.startswith("{\\rtf1")
        assert "plain" in rtf
        # No color tags → empty colortbl entry
        assert "{\\colortbl;}" in rtf

    def test_build_skips_elided_text(self, _tk_text):
        """Hidden text (elide=True, e.g. DEBUG filter off) never reaches copy payloads."""
        from tcm_gui._rtf_clipboard import build_html, build_rtf, segments

        _tk_text.tag_configure("debug", foreground="#999999", elide=True)
        _tk_text.insert("end", "visible ", "info")
        _tk_text.insert("end", "hidden", "debug")
        _tk_text.insert("end", " tail")

        assert "hidden" not in build_rtf(_tk_text), "RTF must skip elided spans"
        assert b"hidden" not in build_html(_tk_text), "HTML must skip elided spans"
        assert "hidden" not in "".join(_tk_text.get(a, b) for a, b, *_ in segments(_tk_text)), (
            "the plain-text fallback shares the same visible spans"
        )
        assert "visible" in build_rtf(_tk_text) and "tail" in build_rtf(_tk_text)

        _tk_text.tag_configure("debug", elide=False)
        assert "hidden" in build_rtf(_tk_text), "revealed spans must be copied again"

    def test_copy_rich_numeric_text_is_not_a_handle(self, _tk_text, monkeypatch):
        """Digit-only copies take the buffer path (pywin32 #2132), not a memory handle."""
        import sys
        from types import SimpleNamespace

        from tcm_gui import _rtf_clipboard

        calls = []
        fake = SimpleNamespace(
            CF_UNICODETEXT=13,
            RegisterClipboardFormat=lambda name: {"Rich Text Format": 1001, "HTML Format": 1002}[name],
            OpenClipboard=lambda: None,
            EmptyClipboard=lambda: None,
            CloseClipboard=lambda: None,
            SetClipboardText=lambda text, fmt: calls.append(("text", text, fmt)),
            SetClipboardData=lambda fmt, data: calls.append(("data", fmt, data)),
        )
        monkeypatch.setitem(sys.modules, "win32clipboard", fake)
        _tk_text.insert("1.0", "n 18 m")
        _tk_text.tag_add("sel", "1.2", "1.4")  # the number alone

        _rtf_clipboard.copy_rich(_tk_text)

        assert calls[0] == ("text", "18", 13), "plain text must use SetClipboardText, never SetClipboardData"
        assert [c[1] for c in calls[1:]] == [1001, 1002], "RTF and HTML still go through SetClipboardData"

    def test_copy_rich_clipboard_error_falls_back_to_tk(self, _tk_text, monkeypatch):
        """A failed native write must still leave the plain text on the clipboard."""
        import sys
        from types import SimpleNamespace

        from tcm_gui import _rtf_clipboard

        def boom(*_a):
            raise OSError("clipboard write failed")

        fake = SimpleNamespace(
            CF_UNICODETEXT=13,
            RegisterClipboardFormat=lambda _name: 1001,
            OpenClipboard=lambda: None,
            EmptyClipboard=lambda: None,
            CloseClipboard=lambda: None,
            SetClipboardText=boom,
            SetClipboardData=lambda *a: None,
        )
        monkeypatch.setitem(sys.modules, "win32clipboard", fake)
        appended: list[str] = []
        cleared: list[bool] = []
        monkeypatch.setattr(_tk_text, "clipboard_clear", lambda: cleared.append(True))
        monkeypatch.setattr(_tk_text, "clipboard_append", appended.append)
        _tk_text.insert("1.0", "hello")

        _rtf_clipboard.copy_rich(_tk_text)

        assert cleared and appended == ["hello"], "Tk plain-text fallback must still deliver the text"

    def test_build_rtf_with_colors(self, _tk_text, capsys):
        """Colored text → colortbl + \\cf references + \\fonttbl for Word."""
        from tcm_gui._rtf_clipboard import build_rtf

        _tk_text.insert("end", "ERROR: ", "err")
        _tk_text.insert("end", "disk full\n", "err")
        _tk_text.insert("end", "INFO: ", "info")
        _tk_text.insert("end", "done")
        rtf = build_rtf(_tk_text)

        # Echo the literal RTF to stdout for ad-hoc paste-into-Word debugging.
        print(f"\n---EMITTED_RTF_START---\n{rtf}\n---EMITTED_RTF_END---")

        # \fonttbl is mandatory for Word to honour \cfN runs (\deff0 references \f0).
        assert r"{\fonttbl{" in rtf
        # Color table must have red and the info color
        assert "\\red" in rtf
        # \\cf1 and \\cf2 reference the two colors
        assert "\\cf1" in rtf
        assert "ERROR" in rtf
        assert "INFO" in rtf
        # Brace balancing — outer \rtf1 group must close exactly once.
        assert rtf.count("{") == rtf.count("}")

    def test_build_keeps_link_text(self, _tk_root):
        """MarkdownLabel ``[text](url)`` spans → RTF HYPERLINK field + HTML anchor.

        Pure builder test (no OS clipboard write): colors alone are not enough —
        Word must keep the link clickable, so link spans resolve their URL via
        ``MarkdownLabel.link_url_at`` (:func:`_rtf_clipboard.segments`).
        """
        if _tk_root is None:
            pytest.skip("Tk unavailable — Tcl interpreter already destroyed")
        import re

        from tcm_gui._rtf_clipboard import build_html, build_rtf
        from tcm_gui.md_label import MarkdownLabel

        md = MarkdownLabel(_tk_root)
        try:
            md.set_text("See [docs](https://example.com/docs?a=1&b=2) for details")
            rtf = build_rtf(md)
            # URL escaped for RTF (& is literal there), display text inside \fldrslt
            assert 'HYPERLINK "https://example.com/docs?a=1&b=2"' in rtf
            assert re.search(r"\\fldrslt\{[^}]*docs[^}]*\}", rtf), "display text lost from field result"
            assert "See " in rtf and " for details" in rtf, "non-link text lost"
            assert rtf.count("{") == rtf.count("}"), "unbalanced braces → RTF parse fails"

            html = build_html(md).decode("utf-8")
            assert '<a href="https://example.com/docs?a=1&amp;b=2">' in html
            assert "docs</span></a>" in html, "anchor must wrap the colored display text"
            assert "See " in html and " for details" in html
        finally:
            md.destroy()

    @pytest.mark.clipboard  # Tk clipboard_append lands on the OS clipboard too
    def test_copy_rich_fallback_without_pywin32(self, _tk_text, monkeypatch):
        """When pywin32 is missing, fall back to plain-text + clipboard_append."""
        from tcm_gui._rtf_clipboard import copy_rich

        _tk_text.insert("1.0", "hello")
        monkeypatch.setitem(__import__("sys").modules, "win32clipboard", None)
        # Just verify it runs without crashing (fallback to plain text)
        copy_rich(_tk_text)
        # After copy_rich, clipboard contents should be the plain text
        result = _tk_text.clipboard_get()
        assert result == "hello"

    # ── win32 real-path tests: exercise copy_rich with pywin32 ACTUALLY installed
    # (the path Windows users hit). Skip if pywin32 missing OR no display.  These
    # were missing from the suite — the existing tests only force the fallback —
    # so a bug in the win32 path (a real one: see note in ``copy_rich``) went
    # uncaught.  Configure the Text as ``App._log`` would: per-level tag colors
    # from ``theme.TAG_COLORS`` plus the ``func`` tag, and verify RTF + plain text
    # both land on the OS clipboard and Word sees the color runs.
    #
    # ``@pytest.mark.clipboard`` (all tests below): every one WRITES the real OS
    # clipboard → clipboard-manager history (CopyQ / Win+V) fills with test junk
    # on each run.  Deselected by default (``addopts -m "not clipboard"`` in
    # pytest.ini); run explicitly with ``pytest -m clipboard``.  ────────────────

    @pytest.fixture()
    def _log_text(self, _tk_text):
        """``Text`` widget configured exactly like ``App._log`` (tags from theme).

        Also clears the OS clipboard + drains Tk events so each test starts
        from a known-empty clipboard.  Tk's ``clipboard_clear``/``append``
        defer the actual OS clipboard write to idle time, so without an
        ``update()`` here, the next ``win32clipboard.OpenClipboard`` racing
        with Tk's pending propagation raises ``pywintypes.error`` (Access
        denied) — which is *exactly* the real-world contention the hardened
        :func:`copy_rich` is built to survive, but a flaky test-fixture
        failure mode we want to avoid.
        """
        import tcm_gui.theme

        for lvl, clr in tcm_gui.theme.TAG_COLORS.items():
            _tk_text.tag_configure(lvl, foreground=clr)
        _tk_text.tag_configure("func", foreground=tcm_gui.theme.FUNC_COLOR)
        _tk_text.update()  # drain any pending Tk clipboard propagation
        try:
            import win32clipboard as wcb

            wcb.OpenClipboard()
            try:
                wcb.EmptyClipboard()
            finally:
                wcb.CloseClipboard()
        except Exception:  # noqa: BLE001 — best-effort; copy_rich retries too.
            pass
        _tk_text.update()  # drain anything Tk queued from the EmptyClipboard
        return _tk_text

    @staticmethod
    def _win32_clipboard_formats() -> list[int]:
        """Enumerate current OS-clipboard format IDs via win32clipboard."""
        import win32clipboard as wcb

        wcb.OpenClipboard()
        try:
            fmts: list[int] = []
            fmt = wcb.EnumClipboardFormats(0)
            while fmt:
                fmts.append(fmt)
                fmt = wcb.EnumClipboardFormats(fmt)
            return fmts
        finally:
            wcb.CloseClipboard()

    @staticmethod
    def _get_clipboard_format_data(fmt: int, widget=None) -> bytes | None:
        """Read one clipboard format with a short retry on contention.

        ``OpenClipboard`` raises ``pywintypes.error`` ("Access denied") when
        another test (or Tk's idle clipboard-update for a left-over clipboard
        viewer) still holds the OS clipboard — a brief retry + a Tk event
        drain lets it release.  Test-only helper; app code is hardened
        separately (see :func:`tcm_gui._rtf_clipboard.copy_rich`).
        """
        import time

        import win32clipboard as wcb

        for attempt in range(40):
            if widget is not None:
                widget.update()  # let Tk finish its pending clipboard propagation
            try:
                wcb.OpenClipboard()
                try:
                    return wcb.GetClipboardData(fmt)
                finally:
                    wcb.CloseClipboard()
            except Exception:  # noqa: BLE001 — contention; retry.
                time.sleep(0.05)
        return None

    @pytest.mark.clipboard
    def test_copy_rich_places_rtf_on_os_clipboard(self, _log_text):
        """``copy_rich`` with pywin32 present → ``CF_RTF`` & ``CF_UNICODETEXT`` on OS clipboard.

        Regression for the user-reported bug: Ctrl+C on ``App._log`` placed NO
        RTF on the clipboard (Word/CopyQ showed plain text, never colors).
        Root cause coverage in :mod:`_rtf_clipboard`.
        Requires pywin32 + a display; skipped otherwise.
        """
        pytest.importorskip("win32clipboard")
        import re

        import win32clipboard as wcb

        from tcm_gui._rtf_clipboard import copy_rich

        # Two log records worth of segments, like log_bridge.drain would produce.
        _log_text.insert("1.0", "12:00:00\u2502", "error")
        _log_text.insert("end", "process.run\u2502", "func")
        _log_text.insert("end", "disk full\n", "error")
        _log_text.insert("end", "12:01:02\u2502", "info")
        _log_text.insert("end", "cli.load\u2502", "func")
        _log_text.insert("end", "found 1 file", "info")

        # Mirror App._log initially selecting nothing — Ctrl+C copies whole log.
        assert not _log_text.tag_ranges("sel"), "test premise: no selection → full text"

        copy_rich(_log_text)

        # CF_RTF must be on the OS clipboard, not just Tk's.
        rtf_fmt = wcb.RegisterClipboardFormat("Rich Text Format")
        rtf_raw = self._get_clipboard_format_data(rtf_fmt, _log_text)
        assert rtf_raw is not None, "CF_RTF missing from OS clipboard — Word will show no colors"
        rtf = rtf_raw.decode("ascii", errors="replace") if isinstance(rtf_raw, bytes) else str(rtf_raw)
        # Real RTF preamble + color table + color run for the err tag.
        assert rtf.startswith("{\\rtf1"), f"bad RTF start: {rtf[:40]!r}"
        assert "\\colortbl" in rtf, "no colortbl → Word renders monochrome"
        assert "\\red" in rtf, "no \\red entry → palette empty"
        assert re.search(r"\\cf\d+\s", rtf), "\\cfN run absent → colors never applied"
        assert rtf.count("{") == rtf.count("}"), "unbalanced braces → RTF parse fails"

        # CF_UNICODETEXT plain-text fallback must ALSO be present.
        txt = self._get_clipboard_format_data(wcb.CF_UNICODETEXT, _log_text)
        assert txt is not None, "CF_UNICODETEXT plain-text fallback missing"
        assert "disk full" in (txt if isinstance(txt, str) else txt.decode("utf-16-le", errors="replace"))

        # And the box-drawing separator survives emoji-tier codepoints.
        if isinstance(rtf_raw, bytes):
            assert "\\u9474?" in rtf, "│ (U+2502 = 9474) must be escaped as \\u9474?"

    @pytest.mark.clipboard
    def test_copy_rich_real_app_log_config(self, _tk_root):
        """``copy_rich`` on a ``state='disabled'`` ``App._log`` stand-in.

        The user's bug: Copy from the REAL ``App._log`` (a ``state='disabled'``
        Text populated by ``log_bridge.drain``) places NO RTF on the clipboard,
        even though the win32-clipboard path works in isolation
        (:meth:`test_copy_rich_places_rtf_on_os_clipboard`).  This test
        reproduces the exact ``App._log`` configuration to localise the bug:

        - state='disabled' (only ``'normal'`` during ``drain()`` inserts)
        - tags configured from ``theme.TAG_COLORS`` + ``FUNC_COLOR``
        - mouse-style selection via ``sel`` tag (programmatic; the user
          would drag-select with the mouse, which produces the same ``sel``
          tag ranges)

        Requires pywin32 + a display; skipped otherwise.
        """
        if _tk_root is None:
            pytest.skip("Tk unavailable — Tcl interpreter already destroyed")
        pytest.importorskip("win32clipboard")
        import re
        import tkinter as tk

        import tcm_gui.theme
        import win32clipboard as wcb

        from tcm_gui._rtf_clipboard import copy_rich

        log = tk.Text(
            _tk_root,
            state="disabled",  # App._log's state for the body of the GUI
            wrap="word",
            background=tcm_gui.theme.ENTRY_BG_FALLBACK,
            foreground=tcm_gui.theme.FG_DEFAULT,
        )
        # Mirror App._build §5: configure per-level tags BEFORE inserting text
        # (app.py:195-197).  Without this, tag_cget(t,'foreground') returns ''
        # and build_rtf's palette filter skips the tag → empty colortbl.
        for lvl, clr in tcm_gui.theme.TAG_COLORS.items():
            log.tag_configure(lvl, foreground=clr)
        log.tag_configure("func", foreground=tcm_gui.theme.FUNC_COLOR)
        try:
            # drain() enters 'normal' to insert, then restores 'disabled'.
            log.config(state="normal")
            log.insert("end", "12:00:00\u2502", "error")
            log.insert("end", "process.run\u2502", "func")
            log.insert("end", "disk full\n", "error")
            log.insert("end", "12:01:02\u2502", "info")
            log.insert("end", "cli.load\u2502", "func")
            log.insert("end", "found 1 file", "info")
            log.config(state="disabled")

            # User drag-selects the first two lines.
            log.tag_add("sel", "1.0", "2.0")
            assert log.tag_ranges("sel"), "test premise: selection present"

            copy_rich(log)

            rtf_fmt = wcb.RegisterClipboardFormat("Rich Text Format")
            rtf_raw = self._get_clipboard_format_data(rtf_fmt, log)
            assert rtf_raw is not None, (
                "CF_RTF missing after Ctrl+C on disabled App._log — "
                "Word shows no colors. See _rtf_clipboard.copy_rich."
            )
            rtf = rtf_raw.decode("ascii", errors="replace") if isinstance(rtf_raw, bytes) else str(rtf_raw)
            assert rtf.startswith("{\\rtf1"), f"bad RTF start: {rtf[:40]!r}"
            assert "\\colortbl" in rtf, "disabled Text → missing colortbl"
            assert re.search(r"\\cf\d+\s", rtf), "disabled Text → no \\cfN run"
            assert "disk full" in rtf, "selected text not in RTF"
        finally:
            log.destroy()

    @pytest.mark.clipboard
    def test_copy_rich_fires_when_log_disabled_no_focus(self, _tk_root):
        """Root-scoped ``<<Copy>>`` fires ``copy_rich`` even when disabled
        ``_log`` cannot take keyboard focus — the user's reported bug.

        ``App._log`` is ``state='disabled'`` and so cannot take keyboard focus.
        The user's actual flow: focus is on a ttk.Entry (path field), ``_log``
        is disabled with a ``sel`` range from mouse drag, and the user presses
        Ctrl+C.  Tk maps ``<Control-Key-c>`` → ``<<Copy>>`` at the virtual
        event level, so the real event is ``<<Copy>>``, not ``<Control-c>``.
        Binding ``<Control-c>`` on root is dead code — it never fires on a
        real Ctrl+C keypress.  The ``<<Copy>>`` binding must be at root level
        so it fires regardless of which widget has focus.

        This test reproduces the real flow: focus is on a ttk.Entry,
        ``<<Copy>>`` is dispatched to that Entry (matching the real Ctrl+C
        path: Tk synthesises ``<<Copy>>`` on the focused widget), and the
        Entry's class ``<<Copy>>`` handler fires first (copies Entry plain
        text), then the root handler fires and overwrites with RTF from _log.

        Requires pywin32 + a display; skipped otherwise.
        """
        if _tk_root is None:
            pytest.skip("Tk unavailable — Tcl interpreter already destroyed")
        pytest.importorskip("win32clipboard")
        import re
        import tkinter as tk
        from tkinter import ttk

        import win32clipboard as wcb

        import tcm_gui.theme

        log = tk.Text(
            _tk_root,
            state="disabled",
            wrap="word",
            background=tcm_gui.theme.ENTRY_BG_FALLBACK,
            foreground=tcm_gui.theme.FG_DEFAULT,
        )
        log.pack()
        for lvl, clr in tcm_gui.theme.TAG_COLORS.items():
            log.tag_configure(lvl, foreground=clr)
        log.tag_configure("func", foreground=tcm_gui.theme.FUNC_COLOR)

        # Stand-in App installing the real root-level <<Copy>> binding.
        from tcm_gui.app import App

        stub = type("_AppStub", (), {"_log": log, "_on_copy_rich": App._on_copy_rich})()
        _tk_root.bind("<<Copy>>", stub._on_copy_rich, add="+")

        # Focus is on a ttk.Entry (path field) — _log cannot take focus.
        ent = ttk.Entry(_tk_root, width=30)
        ent.insert(0, "B:/Cruises/_raw")
        ent.pack()
        ent.focus_set()

        try:
            log.config(state="normal")
            log.insert("end", "12:00:00\u2502", "error")
            log.insert("end", "process.run\u2502", "func")
            log.insert("end", "disk full\n", "error")
            log.config(state="disabled")

            # User has drag-selected text on the disabled log → 'sel' tag is set.
            log.tag_add("sel", "1.0", "2.0")
            assert log.tag_ranges("sel"), "test premise: log has selection"

            # Simulate the user pressing Ctrl+C while Entry has focus — Tk
            # synthesises <<Copy>> on the focused widget (Entry).  The Entry's
            # class <<Copy>> binding copies Entry text first, then the root
            # handler fires and overwrites with RTF from _log.
            _tk_root.update()
            ent.event_generate("<<Copy>>")
            _tk_root.update_idletasks()
            _tk_root.update()

            rtf_fmt = wcb.RegisterClipboardFormat("Rich Text Format")
            rtf_raw = self._get_clipboard_format_data(rtf_fmt, log)
            assert rtf_raw is not None, (
                "CF_RTF missing after Ctrl+C on disabled App._log — the live bug.  "
                "Was the binding on <Control-c> instead of <<Copy>>?"
            )
            rtf = rtf_raw.decode("ascii", errors="replace") if isinstance(rtf_raw, bytes) else str(rtf_raw)
            assert rtf.startswith("{\\rtf1"), f"bad RTF start: {rtf[:40]!r}"
            assert "\\colortbl" in rtf, "no colortbl → Word renders monochrome"
            assert re.search(r"\\cf\d+\s", rtf), "\\cfN run absent → colors never applied"
            assert "disk full" in rtf, "selected log text not in RTF"
        finally:
            ent.destroy()
            log.destroy()

    # ── copy priority: the focused widget's own selection wins over the log ──

    def _copy_stub(self, monkeypatch, log, status):
        """App copy handler with ``copy_rich`` swapped for a recorder (no OS clipboard)."""
        import tcm_gui.app.engine as engine
        from tcm_gui.app import App

        copied: list = []
        monkeypatch.setattr(engine, "copy_rich", copied.append)
        stub = type(
            "_AppStub",
            (),
            {"_log": log, "_status_lbl": status, "_on_copy_rich": App._on_copy_rich},
        )()
        return stub, copied

    @pytest.mark.parametrize("kind", ["entry", "text", "tksheet"])
    def test_copy_prefers_focused_widget_selection(self, _tk_root, monkeypatch, kind):
        """A focused editor with its own selection must beat the log fallback.

        Regression: while a cell was being edited (Entry overlay or tksheet's
        Text editor) and the log kept an old selection, Ctrl+C re-copied the
        log instead of the editor text.
        """
        if _tk_root is None:
            pytest.skip("Tk unavailable")
        import tkinter as tk
        from tkinter import ttk

        log = tk.Text(_tk_root, state="disabled")
        status = tk.Text(_tk_root)
        editor = owner = None
        try:
            log.config(state="normal")
            log.insert("end", "stale log line")
            log.tag_add("sel", "1.0", "end-1c")
            log.config(state="disabled")
            stub, copied = self._copy_stub(monkeypatch, log, status)
            match kind:
                case "entry":
                    editor = ttk.Entry(_tk_root)
                    editor.insert(0, "editor text")
                    editor.selection_range(0, "end")
                case "text":
                    editor = tk.Text(_tk_root)
                    editor.insert("1.0", "editor text")
                    editor.tag_add("sel", "1.0", "end-1c")
                case "tksheet":
                    from tksheet import Sheet

                    owner = Sheet(_tk_root, total_rows=2, total_columns=2)
                    owner.select_cell(0, 0)
                    editor = owner.MT
            ev = tk.Event()
            ev.widget = editor
            assert stub._on_copy_rich(ev) is None, f"{kind} selection must not fall back to the log"
            assert copied == [], f"log rich-copy ran although {kind} owns a selection"
        finally:
            for w in (owner, editor, log, status):
                if w is not None:
                    w.destroy()

    def test_copy_falls_back_to_log_when_focused_widget_has_no_selection(self, _tk_root, monkeypatch):
        """Focused editor without a selection → the log's selection is still served."""
        if _tk_root is None:
            pytest.skip("Tk unavailable")
        import tkinter as tk
        from tkinter import ttk

        log = tk.Text(_tk_root, state="disabled")
        status = tk.Text(_tk_root)
        ent = ttk.Entry(_tk_root)
        try:
            log.config(state="normal")
            log.insert("end", "log line")
            log.tag_add("sel", "1.0", "end-1c")
            log.config(state="disabled")
            stub, copied = self._copy_stub(monkeypatch, log, status)
            ev = tk.Event()
            ev.widget = ent
            assert stub._on_copy_rich(ev) == "break"
            assert copied == [log], "log selection must be served when the focused widget has none"
        finally:
            for w in (ent, log, status):
                w.destroy()

    @pytest.mark.clipboard  # status-label branch calls copy_rich → OS clipboard
    def test_copy_rich_falls_through_when_log_no_selection(self, _tk_root):
        """``_on_copy_rich`` returns ``None`` (lets default ``<<Copy>>`` run)
        when ``_log`` has no mouse selection — so the focused ttk.Entry keeps
        normal copy behaviour (the 'fall through' half of the root binding).

        Without this half, root-level ``<Control-c>`` would *always* intercept
        and break the user's path-field copy etc.
        """
        if _tk_root is None:
            pytest.skip("Tk unavailable — Tcl interpreter already destroyed")

        import tkinter as tk

        from tcm_gui.app import App

        log = tk.Text(_tk_root, state="disabled")
        status = tk.Text(_tk_root)
        log.pack()
        try:
            stub = type(
                "_AppStub",
                (),
                {"_log": log, "_status_lbl": status, "_on_copy_rich": App._on_copy_rich},
            )()
            assert log.tag_ranges("sel") == () and status.tag_ranges("sel") == (), (
                "test premise: no selection anywhere"
            )
            ret = stub._on_copy_rich(None)
            assert ret is None, f"no sel → must return None (fall through); got {ret!r}"

            # Selection on the status MarkdownLabel (no focus needed) → rich copy.
            status.insert("1.0", "status message text")
            status.tag_add("sel", "1.0", "end-1c")
            ret = stub._on_copy_rich(None)
            assert ret == "break", f"status sel → must copy rich + break; got {ret!r}"
        finally:
            log.destroy()
            status.destroy()
