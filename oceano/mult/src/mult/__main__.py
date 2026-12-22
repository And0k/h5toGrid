"""Launcher: serve the workbench notebook on one port.

``python -m mult`` (dev) and the PyInstaller exe both land here, so the entry point is the
same in both.  marimo is the only host: it runs ``notebooks/workbench.py``, which returns the
workbench as a cell output.  ``--edit`` opens marimo's editor instead of the read-only app
view.

There is no second host.  The hand-built FastAPI + ``add_application`` host was removed once
the marimo bridge carried the panes: it never protected anything (the session tick broke under
marimo while it sat unused), it carried a defect marimo does not have (``bokeh_fastapi`` mints
a 300 s session token and raises a stack trace on an aged one), and every later change would
have had to be verified against two runtimes.  See
``docs/project_developer_guide/marimo_host.md``.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
from pathlib import Path

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5006

#: The notebook the marimo host serves. A frozen build puts it under ``_internal/``, so both
#: layouts are searched — see :func:`workbench_notebook`.
NOTEBOOK_NAME = "workbench.py"

#: The files that decide what a scan sends to the pipeline. Their mtimes identify the build
#: without a version bump, which is the question a stale server actually raises.
_BUILD_FILES = ("app.py", "path_bar.py", "shell.py", "scan_probe.py")

#: marimo's only env override for "run the cells when the page opens"
#: (`marimo/_config/manager.py`). It has to be spelled "true", not "1" — see `serve_marimo`.
_AUTO_INSTANTIATE_ENV = "_MARIMO_CONFIG_OVERLOAD_RUNTIME_AUTO_INSTANTIATE"


def set_autorun_env() -> None:
    """Make the notebook draw itself when the page opens.

    marimo's Settings → Runtime "Autorun on startup" toggle is *per-profile session
    state*, not a notebook setting, so a fresh profile (and ``marimo run``) starts with
    nothing executed and the page shows an empty ``<marimo-panel>`` forever. This env
    override is the only one marimo reads (``marimo/_config/manager.py:451``); the
    ``[tool.marimo]`` block in a pyproject.toml is not, because marimo anchors that on
    the *root* one.

    The value must be ``"true"``, never ``"1"``: ``env_to_value`` types a value as bool
    only when it lowercases to ``"true"``/``"false"`` (``marimo/_utils/env.py``), so
    ``"1"`` lands in the config as a *string*, the editor echoes it back as
    ``autoRun: "1"``, and every instantiate is rejected —
    ``msgspec.ValidationError: Expected bool, got str`` → "Failed to instantiate".
    """
    os.environ[_AUTO_INSTANTIATE_ENV] = "true"


def workbench_notebook() -> Path:
    """Locate the workbench notebook in dev *and* frozen layouts.

    In dev this file is ``oceano/mult/src/mult/__main__.py`` (notebook at
    ``oceano/mult/notebooks/``); frozen, it is ``_internal/mult/__main__.py`` (notebook
    at ``_internal/notebooks/``).
    """
    here = Path(__file__).resolve()
    for path in (
        here.parents[2] / "notebooks" / NOTEBOOK_NAME,
        here.parents[1] / "notebooks" / NOTEBOOK_NAME,
    ):
        if path.is_file():
            return path
    raise FileNotFoundError(f"workbench notebook not found; looked next to {here.parent}")


def build_stamp() -> str:
    """One line identifying the running build: newest source mtime, by file."""
    here = Path(__file__).parent
    stamps = []
    for name in _BUILD_FILES:
        path = here / name
        when = _dt.datetime.fromtimestamp(path.stat().st_mtime, _dt.UTC).strftime("%Y-%m-%d %H:%M UTC")
        stamps.append(f"{name}={when}")
    return " ".join(stamps)


def banner() -> str:
    """The startup line: where the code lives and which build is running."""
    from mult.instruments import registry

    return (
        f"mult workbench: {Path(__file__).parent} | build {build_stamp()} "
        f"| instruments {registry.available()} | default {registry.default_name()}"
    )


def serve_marimo(
    notebook: Path, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, *, edit: bool = False
) -> None:
    """Run the notebook, which serves the workbench as a cell output."""
    import os
    import subprocess
    import sys

    from mult import i18n

    cmd = [
        sys.executable,
        "-m",
        "marimo",
        "edit" if edit else "run",
        "--headless",
        "--host",
        host,
        "--port",
        str(port),
        str(notebook),
    ]
    # Run the cells on startup, without the user pressing "Autorun" in the editor. Set
    # before the banner: it is part of which build is running.
    os.environ[i18n.EDIT_ENV] = "1" if edit else ""
    set_autorun_env()
    print(f"{banner()}\nmarimo: {' '.join(cmd)}", flush=True)
    raise SystemExit(subprocess.call(cmd))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_HOST, help="bind address (default: %(default)s)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="bind port (default: %(default)s)")
    parser.add_argument("--edit", action="store_true", help="open marimo's editor instead of the app view")
    args = parser.parse_args(argv)
    serve_marimo(workbench_notebook(), args.host, args.port, edit=args.edit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())