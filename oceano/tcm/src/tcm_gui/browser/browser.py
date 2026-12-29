"""Local documentation browser — one localhost server, four resource classes.

Architecture
------------
Tkinter link click → :meth:`DocumentationBrowser.open` → start the
localhost server once → system browser opens ``/?file=<absolute-path>`` →
JavaScript fetches ``/api/document?file=...`` and dispatches by class:

===========  =============================================================
markdown     GFM via vendored marked.js; TeX via vendored MathJax 4
             (``typesetPromise`` after every dynamic load; marked math
             extensions tokenize ``$...$`` / ``$$...$$`` / ``$`...`$``
             before CommonMark parsing and emit literal-TeX spans for
             MathJax — see ``MATH_INLINE``/``MATH_BLOCK`` in
             ``web/viewer.js``)
source/text  verbatim text + vendored highlight.js, ``#L42`` line anchors
images       raw bytes from ``/api/asset`` with native MIME type
external     ``http(s)/mailto/ftp/file`` links are handed to the OS handler
             (``file:`` unquoted to its filesystem path first)
===========  =============================================================

Subsequent ``open`` calls and all in-page navigation (relative links,
same-file/cross-file anchors) reuse the same server — handled browser-side
by JavaScript; back/forward is the browser's own history.

The HTTP server binds to 127.0.0.1 only.  Documents must resolve beneath
``allowed_roots`` (default: :func:`~tcm._constants.resource_root` — the
whole ``tcm`` package, since docs cross-link files above ``docs/`` — plus
:data:`~tcm._constants.REPO_ROOT` so sibling-project docs like
``meta_finder/`` are reachable).
First-party viewer files ship inside this package (``web/``); the
third-party runtime is generated into ``_build/browser-runtime`` by
``browser/vendor.mjs`` (pixi task ``browser-runtime``).  Fully offline:
no CDN.  Windows-path link resolution (``resolveLinkUrl``, GitHub-slug
heading ids) is pinned by ``tests/_tcm_gui/test_documentation_browser.py``.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path

from utils import log_init

from tcm._constants import REPO_ROOT, resource_root
from tcm_gui.browser.server import _VEND_DIR, _kind_of, _rel_error, _Server

_lf = log_init.LoggingStyleAdapter(__name__)


class DocumentationBrowser:
    """Singleton-style documentation service for the application.

    The first call to :meth:`open` starts a localhost HTTP server; subsequent
    calls reuse it.  Links inside rendered documents are handled by
    JavaScript and never start another server.

    Example::

        browser = DocumentationBrowser()
        browser.open(path_to_doc)

    Parameters
    ----------
    allowed_roots
        Filesystem roots from which documents may be served — the security
        boundary.  Default: :func:`~tcm._constants.resource_root` plus
        :data:`~tcm._constants.REPO_ROOT` (sibling-project docs like
        ``meta_finder/`` are linked from tcm docs).
    """

    def __init__(self, *, allowed_roots: list[str | os.PathLike[str]] | None = None) -> None:
        self._roots: tuple[Path, ...] = tuple(
            Path(r).resolve() for r in (allowed_roots or [resource_root(), REPO_ROOT])
        )
        self._server: _Server | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def running(self) -> bool:
        """Return True when the local HTTP server is running."""
        return self._server is not None

    def add_root(self, root: str | os.PathLike[str]) -> None:
        """Add an approved document root at runtime."""
        path = Path(root).resolve()
        with self._lock:
            if path not in self._roots:
                self._roots = (*self._roots, path)

    def is_allowed(self, path: Path) -> bool:
        """Return True when *path* belongs to an approved root."""
        if not self._roots:
            return True
        return any(not _rel_error(path, root) for root in self._roots)

    def _ensure_server(self) -> tuple[str, int]:
        """Start the singleton server if needed and return its address."""
        with self._lock:
            if self._server is not None:
                return self._server.server_address
            server = _Server(("127.0.0.1", 0), self)
            thread = threading.Thread(target=server.serve_forever, name="doc-browser", daemon=True)
            thread.start()
            self._server = server
            self._thread = thread
            _lf.debug("Documentation server started at {}:{}", *server.server_address)
            return server.server_address

    def open(self, path: str | os.PathLike[str], *, anchor: str | None = None) -> None:
        """Open a supported local document in the system default browser.

        Starts the localhost server on the first call and reuses it afterwards.
        :param anchor: an optional heading id (GitHub-slug) or ``L42`` source-line
        anchor — becomes the ``#fragment`` of the served URL, which the viewer
        resolves and scrolls to.
        """
        file_path = Path(path).resolve()
        if not file_path.is_file():
            raise FileNotFoundError(file_path)
        if _kind_of(file_path) is None:
            raise ValueError(f"Unsupported documentation file type: {file_path}")
        if not self.is_allowed(file_path):
            raise PermissionError(f"Document is outside allowed roots: {file_path}")
        if not (_VEND_DIR / "marked" / "marked.min.js").is_file():
            raise FileNotFoundError(
                f"Browser runtime is not installed: {_VEND_DIR}\n"
                "Run: pixi run -e bin-optim-tcm browser-runtime"
            )

        host, port = self._ensure_server()
        url = f"http://{host}:{port}/?file={urllib.parse.quote(str(file_path), safe='')}"
        if anchor:
            url += f"#{urllib.parse.quote(anchor, safe='')}"
        webbrowser.open_new_tab(url)
        _lf.debug("Opened in browser: {} ({})", file_path.name, _kind_of(file_path))

    def close(self) -> None:
        """Stop the localhost server."""
        with self._lock:
            server = self._server
            self._server = None
            self._thread = None
        if server:
            server.shutdown()
            server.server_close()
            _lf.debug("Documentation server stopped")


# ─────────────────────────────────────────────────────────────────────────────
# Markdown link dispatcher
# ─────────────────────────────────────────────────────────────────────────────

# Schemes handed to the OS handler unchanged (everything else is a local path;
# a Windows drive letter like ``C:`` can never match this whitelist).
_EXTERNAL_SCHEME = re.compile(r"^(?:https?|mailto|ftp|ftps|file):", re.IGNORECASE)


def _uri_path(parts: urllib.parse.SplitResult) -> str:
    """``file:`` URI parts → filesystem path (UNC ``//netloc`` restored)."""
    path = urllib.request.url2pathname(parts.path)
    return rf"\\{parts.netloc}{path}" if parts.netloc else path


def _file_uri_path(uri: str) -> str:
    """``file:`` URI → filesystem path."""
    return _uri_path(urllib.parse.urlsplit(uri))


def link_display(url: str) -> str:
    """Human-readable link target for hover/status display: ``file:`` URI → path,
    other URIs percent-decoded (mailto mailboxes keep their display name).  A
    ``#L<n>`` fragment (source-line links) is rendered as ``path:n``."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme.lower() == "file":
        # Full paths display with POSIX separators; the URI itself stays native.
        path = Path(_uri_path(parts)).as_posix()
        if m := re.fullmatch(r"L(\d+)", parts.fragment):
            path = f"{path}:{m.group(1)}"
        return path
    return urllib.parse.unquote(url)


_EDITOR_CLI: dict[str, tuple[str, ...]] = {
    # Associated executable stem → line-jump CLI arguments.
    "code": ("--goto", "{path}:{line}"),
    "code-insiders": ("--goto", "{path}:{line}"),
    "codium": ("--goto", "{path}:{line}"),
    "vscodium": ("--goto", "{path}:{line}"),
    "subl": ("{path}:{line}",),
    "sublime_text": ("{path}:{line}",),
    "idea": ("--line", "{line}", "{path}"),
    "idea64": ("--line", "{line}", "{path}"),
    "pycharm": ("--line", "{line}", "{path}"),
    "pycharm64": ("--line", "{line}", "{path}"),
    "webstorm": ("--line", "{line}", "{path}"),
    "webstorm64": ("--line", "{line}", "{path}"),
    "vim": ("+{line}", "{path}"),
    "nvim": ("+{line}", "{path}"),
    "gvim": ("+{line}", "{path}"),
    "nano": ("+{line}", "{path}"),
}

# File types that must never be opened through a line-jump handler.
_EXECUTABLE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".exe",
        ".com",
        ".bat",
        ".cmd",
        ".msi",
        ".msp",
        ".scr",
        ".cpl",
        ".ps1",
        ".psm1",
        ".vbs",
        ".vbe",
        ".js",
        ".jse",
        ".wsf",
        ".wsh",
        ".hta",
        ".sh",
        ".bash",
        ".zsh",
        ".fish",
        ".command",
        ".desktop",
        ".app",
        ".jar",
        ".class",
        ".lnk",
        ".url",
        ".reg",
        ".html",
        ".htm",
        ".svg",
        ".chm",
        ".docm",
        ".xlsm",
        ".pptm",
        ".xlam",
        ".ppam",
        ".dotm",
    }
)
_INTERPRETERS: frozenset[str] = frozenset(
    {
        "py",
        "python",
        "pythonw",
        "pypy",
        "node",
        "nodejs",
        "bun",
        "deno",
        "ruby",
        "perl",
        "php",
        "lua",
        "rscript",
        "sh",
        "bash",
        "zsh",
        "dash",
        "fish",
        "cmd",
        "powershell",
        "pwsh",
        "wscript",
        "cscript",
        "osascript",
        "mshta",
        "rundll32",
        "regsvr32",
    }
)
_INTERPRETER_RE = re.compile(r"(?:pythonw?|pypy|node|ruby|perl|php|lua|rscript)\d*(?:\.\d+)*")


def _exe_name(executable: str) -> str:
    """Executable stem, ignoring surrounding quotes."""
    return Path(executable.strip('"')).stem.lower()


def _unsafe_handler(path: Path, executable: str | None) -> str | None:
    """Reason *path* must not reach *executable*, or ``None`` when safe."""
    if path.suffix.lower() in _EXECUTABLE_EXTENSIONS:
        return f"executable file type: {path.suffix}"
    name = _exe_name(executable) if executable else ""
    if name in _INTERPRETERS or _INTERPRETER_RE.fullmatch(name):
        return f"interpreter is the registered handler: {executable}"
    return None


def _open_with_os(target: str | Path) -> None:
    """Open *target* with the OS handler; failures are logged, never raised."""
    try:
        if sys.platform == "win32":
            os.startfile(target)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])
    except OSError:
        _lf.exception("Failed to open with OS application: {}", target)


def _default_app(path: Path) -> str | None:
    """OS-associated executable for *path*, or ``None``."""
    if sys.platform == "win32":
        return _windows_default_app(path)
    if sys.platform == "linux":
        return _linux_default_app(path)
    if sys.platform == "darwin":
        return _macos_default_app(path)
    return None


def open_file(path: str | Path, line: int = 1) -> bool:
    """Open *path* in its associated editor at *line*.

    ``VISUAL``/``EDITOR`` wins; otherwise only a known associated editor gets
    the line-jump CLI.  A missing/unknown association keeps the plain OS open
    (no editor substitution).  Executable file types and interpreter/shell
    handlers are refused.  Returns True only when the line jump was launched.
    """
    path = Path(path).resolve()
    line = max(1, line)

    if editor := os.environ.get("VISUAL") or os.environ.get("EDITOR"):
        command = shlex.split(editor, posix=sys.platform != "win32")
    else:
        executable = _default_app(path)
        command = [executable] if executable else []

    if reason := _unsafe_handler(path, command[0] if command else None):
        _lf.warning("Refusing to open {}: {}", path, reason)
        return False

    name = _exe_name(command[0]) if command else ""
    if not (args := _EDITOR_CLI.get(name)):
        _open_with_os(path)
        return False

    command += [arg.format(path=path, line=line) for arg in args]
    try:
        subprocess.Popen(command)
    except OSError:
        _lf.exception("Failed to open with editor: {}", path)
        return False
    return True


def _exe_from_command(command: str | None) -> str | None:
    """First token of a shell command string, honoring quotes."""
    match = re.match(r'\s*"([^"]+)"|(\S+)', command or "")
    return (match.group(1) or match.group(2)) if match else None


def _windows_shell_app(ext: str) -> str | None:
    """Executable from the shell resolver (handles stale/missing ProgIds)."""
    try:
        import ctypes
        from ctypes import wintypes

        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(buf))
        shlwapi = ctypes.WinDLL("shlwapi", use_last_error=True)
        if shlwapi.AssocQueryStringW(0, 2, ext, None, buf, ctypes.byref(size)) == 0:
            return buf.value or None
    except (AttributeError, OSError):
        pass
    return None


def _windows_default_app(path: Path) -> str | None:
    """Return executable from the Windows file association.

    Registry ProgId entries come first; ``AssocQueryStringW`` is the shell's
    own resolver and covers stale/missing ProgIds the direct reads miss.
    """
    try:
        import winreg
    except ImportError:
        return _windows_shell_app(path.suffix)

    ext = path.suffix.lower()

    try:
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            rf"Software\Microsoft\Windows\CurrentVersion\Explorer\FileExts\{ext}\UserChoice",
        ) as key:
            prog_id = winreg.QueryValueEx(key, "ProgId")[0]
    except OSError:
        try:
            with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, ext) as key:
                prog_id = winreg.QueryValue(key, None)
        except OSError:
            return _windows_shell_app(ext)

    for root, subkey in (
        (winreg.HKEY_CURRENT_USER, rf"Software\Classes\{prog_id}\shell\open\command"),
        (winreg.HKEY_CLASSES_ROOT, rf"{prog_id}\shell\open\command"),
    ):
        try:
            with winreg.OpenKey(root, subkey) as key:
                command = winreg.QueryValue(key, None)
        except OSError:
            continue
        if exe := _exe_from_command(command):
            return exe

    return _windows_shell_app(ext)


def _linux_default_app(path: Path) -> str | None:
    """Return executable from the XDG default application."""
    try:
        mime = subprocess.check_output(
            ["xdg-mime", "query", "filetype", str(path)],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

        desktop_id = subprocess.check_output(
            ["xdg-mime", "query", "default", mime],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

        if not desktop_id:
            return None

        directories = [
            Path(os.environ.get("XDG_DATA_HOME", "~/.local/share")).expanduser() / "applications",
            Path("/usr/local/share/applications"),
            Path("/usr/share/applications"),
        ]

        for directory in directories:
            desktop_file = directory / desktop_id
            if not desktop_file.is_file():
                continue

            for line in desktop_file.read_text(errors="replace").splitlines():
                if line.startswith("Exec="):
                    command = shlex.split(line[5:])
                    return command[0] if command else None

    except (OSError, subprocess.SubprocessError, ValueError):
        pass

    return None


def _macos_default_app(path: Path) -> str | None:
    """Return the default application executable when duti is available."""
    duti = shutil.which("duti")
    if not duti:
        return None

    try:
        result = subprocess.check_output(
            [duti, "-x", path.suffix.lstrip(".")],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        app_path = Path(result.strip().splitlines()[-1])
        return str(app_path)
    except (OSError, subprocess.SubprocessError, IndexError):
        pass

    return None


def open_os_target(target: str, line: int | None = None) -> None:
    """Open *target* with its OS-associated application.

    Only a local file with an explicit *line* uses the associated editor's
    line-jump CLI; everything else keeps the plain OS handler.  Executable
    file types and interpreter handlers are refused.
    """
    if _EXTERNAL_SCHEME.match(target) and not target.lower().startswith("file:"):
        _open_with_os(target)
        return
    path = Path(target)
    if line is None:
        if path.is_file() and (reason := _unsafe_handler(path, _default_app(path))):
            _lf.warning("Refusing to open {}: {}", path, reason)
            return
        _open_with_os(target)
        return
    open_file(target, line)


def open_md_link(url: str, base: str | os.PathLike[str] | None = None) -> None:
    """Open a markdown link target.

    Handles any ``[text](target)`` link rendered by the GUI: ``file:`` URIs
    (explicit or auto-linked bare paths, see
    :func:`tcm_gui.md_label._path_spans`) and other external schemes
    (``http(s)/mailto/ftp``) via the OS-associated application; local
    document paths (relative ones resolved against *base* — the source
    ``.md`` file's path) via :class:`DocumentationBrowser`'s localhost server,
    also shown in the OS browser; a ``#anchor`` fragment scrolls to the
    heading.  Failures are logged, never raised — links live in tooltips.
    """
    target = url.strip()
    if not target:
        return
    file_part, _, anchor = target.partition("#")
    if _EXTERNAL_SCHEME.match(file_part):
        if file_part.lower().startswith("file:"):
            path = _file_uri_path(file_part)
            if m := re.fullmatch(r"L(\d+)", anchor):
                open_os_target(path, int(m.group(1)))
            else:
                open_os_target(path)
        else:
            open_os_target(target)
        return
    path = Path(file_part)
    if not path.is_absolute() and base:
        # Anchor-only link (#foo): base is the source .md file path, use it
        # directly.  Relative link (doc.md#foo): resolve against base's parent
        # directory.
        base_path = Path(base)
        path = base_path if not file_part else base_path.parent / path
    try:
        get_documentation_browser().open(path, anchor=anchor or None)
    except (OSError, ValueError):
        _lf.exception("Failed to open doc link: {}", target)


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton
# ─────────────────────────────────────────────────────────────────────────────

documentation_browser: DocumentationBrowser | None = None


def get_documentation_browser() -> DocumentationBrowser:
    """Return the application-wide :class:`DocumentationBrowser` singleton."""
    global documentation_browser
    if documentation_browser is None:
        documentation_browser = DocumentationBrowser()
    return documentation_browser
