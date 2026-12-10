"""POSIX display of full paths in the GUI.

Only the filesystem part is converted: ``input.path`` may be a glob/regex
composite, whose pattern text keeps its backslashes (they are regex escapes,
not separators).
"""

from __future__ import annotations

import os
from pathlib import Path

from utils.paths import split_user_path_pattern


def display_path(value: str | os.PathLike | None) -> str:
    """POSIX spelling of a full path or path pattern (pattern text untouched).

    An existing file/directory is rendered verbatim with ``/`` separators; for a
    pattern the longest existing root is converted and the remainder is kept,
    so ``B:\\data\\I_058\\.TXT`` → ``B:/data/I_058\\.TXT``.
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
    return f"{root.as_posix()}/{pattern}" if pattern else root.as_posix()
