"""POSIX display of full paths in the GUI.

Separators become ``/``; backslashes that escape regex text stay (the
escape-aware heuristic of :func:`utils.paths.normalize_user_path`).
"""

from __future__ import annotations

import os
from pathlib import Path

from utils.paths import normalize_user_path, path_str, split_user_path_pattern


def display_path(value: str | os.PathLike | None) -> str:
    """POSIX spelling of a full path or path pattern (regex escapes preserved).

    An existing file/directory is rendered verbatim with ``/`` separators; for a
    pattern the longest existing root is converted and separators in the
    remainder are normalized escape-aware (unlike the search split, which keeps
    the remainder untouched), so ``B:\\data\\I_058\\.TXT`` →
    ``B:/data/I_058\\.TXT`` even when an intermediate directory does not exist.
    """
    if value is None:
        return ""
    raw = os.fspath(value)
    if not raw.strip():
        return raw
    p = Path(raw)
    if p.is_file() or p.is_dir():
        return p.as_posix()
    try:
        root, pattern = split_user_path_pattern(raw)
    except (OSError, ValueError):
        return raw
    return path_str((root, normalize_user_path(pattern)))
