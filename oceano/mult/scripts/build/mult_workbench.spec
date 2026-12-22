# -*- mode: python ; coding: utf-8 -*-  # noqa: UP009 — spec files expect this header
"""PyInstaller spec for the ``mult`` Instrument Workbench (a marimo host over Panel).

Build: pixi run -e mult-build build-mult

The binary/data filters and first-party collection are **shared with the tcm builds** —
``spec_common`` lives in ``oceano/tcm/scripts/build`` and is imported, not copied, so the
two frozen distributions cannot drift apart.  What is specific here:

* the entry point is ``mult.__main__``, which spawns ``marimo edit``/``marimo run`` as a
  child process — the same frozen interpreter, so no second binary is needed;
* Panel/Bokeh/marimo static assets are collected as data — a frozen Panel cannot render
  without them;
* ``conf/instrument/*.yaml``, ``str*.yaml`` and ``notebooks/workbench.py`` are data files,
  not modules, so they must be listed explicitly.  The notebook is the *host*: without it
  the frozen exe starts marimo on a file that does not exist.
"""

import os
import sys
from pathlib import Path

from PyInstaller.building.build_main import COLLECT, EXE, PYZ, Analysis
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

# PyInstaller execs the spec with SPECPATH/SPEC only — __file__ is not defined.
if "SPECPATH" not in globals():
    SPEC_DIR = Path(os.path.abspath(__file__)).parent
else:
    SPEC_DIR = Path(SPECPATH)
OCEANO = SPEC_DIR.parents[2]  # oceano/ — SPEC_DIR is oceano/mult/scripts/build

# Reuse the tcm build helpers (binary filters, first-party datas, version metadata).
sys.path.insert(0, str(OCEANO / "tcm" / "scripts" / "build"))
from spec_common import (  # noqa: E402
    DATA_PKG_PREFIXES,
    EXCLUDE_BINARIES,
    collect_first_party_pkgs,
    load_meta,
    should_keep_binary,
    should_keep_data,
)

MULT_PROJ = OCEANO / "mult"
APP_NAME = "mult-workbench"

ENTRY = MULT_PROJ / "src" / "mult" / "__main__.py"

# Web-stack assets that are data, not importable code.
_WEB_PKGS = ("panel", "bokeh", "marimo")
_WEB_DATA = [d for pkg in _WEB_PKGS for d in collect_data_files(pkg, include_py_files=False)]
_WEB_HIDDEN = [m for pkg in _WEB_PKGS for m in collect_submodules(pkg)]

# Project data shipped verbatim into the frozen tree. The `mult` package itself is
# collected as ordinary modules via `pathex` — unlike tcm, its dependencies (tcm, utils,
# meta_finder) are installed in the env, so Analysis follows them without datas tricks.
# Only the non-importable files need listing: instrument configs, the string files and
# the notebooks. The workbench notebook is the **host** — the exe starts marimo on it, so
# a build without it starts a server that cannot render the UI.
_PROJ_DATA: list[tuple[str, str]] = [
    *[
        (str(p), str(Path("oceano/mult") / p.relative_to(MULT_PROJ)))
        for p in MULT_PROJ.rglob("*")
        if p.is_file()
        and p.suffix in {".yaml", ".yml"}
        and "__pycache__" not in p.parts
    ],
    # frozen: _internal/notebooks — `__main__.workbench_notebook` searches both layouts
    *[(str(p), "notebooks") for p in sorted((MULT_PROJ / "notebooks").glob("*.py"))],
]

META = load_meta(SPEC_DIR)
VERSION = META["version"]

datas = [*_WEB_DATA, *_PROJ_DATA, *collect_first_party_pkgs()]

analysis = Analysis(
    [str(ENTRY)],
    pathex=[str(MULT_PROJ / "src")],
    binaries=[],
    datas=datas,
    hiddenimports=[*_WEB_HIDDEN, "uvicorn.logging", "uvicorn.loops.auto", "uvicorn.protocols.http.auto"],
    hookspath=[],
    runtime_hooks=[],
    excludes=["tkinter", "PySide6", "PyQt5", "PyQt6", "notebook", "jupyter", "IPython"],
    noarchive=False,
)

pyz = PYZ(analysis.pure)

# Apply the shared binary/data filters (ICU, mkl, pyarrow, …) on the Analysis object,
# before COLLECT consumes it — PyInstaller 6's COLLECT has no .binaries/.datas to patch.
analysis.binaries = [b for b in analysis.binaries if should_keep_binary(b, EXCLUDE_BINARIES)]
analysis.datas = [d for d in analysis.datas if should_keep_data(d)]

exe = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    strip=False,
    upx=False,
    console=True,  # the workbench is a served app; Ctrl-C must reach the marimo child
    icon=None,
)

coll = COLLECT(
    exe,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=APP_NAME,
)
