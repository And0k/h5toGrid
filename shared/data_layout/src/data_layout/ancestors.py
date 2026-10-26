"""Ancestor and wrapper-directory helpers."""

from __future__ import annotations

from pathlib import Path

from . import constants as c


def get_path_in_parents(
    dir_path: Path | str, *names: str, target_is_dir: bool = False
) -> Path:
    """Find the first matching *name* in *dir_path* or its ancestors.

    All names are checked at each level before climbing. Raises
    ``FileNotFoundError(str(names))`` if no match is found.
    """
    current = Path(dir_path)
    while True:
        for name in names:
            candidate = current / name
            if candidate.is_dir() if target_is_dir else candidate.is_file():
                return candidate
        parent = current.parent
        if parent == current:
            raise FileNotFoundError(str(names))
        current = parent


def find_named_ancestor(
    path: Path | str,
    name: str,
    *,
    include_self: bool = True,
    case_insensitive: bool = True,
) -> Path | None:
    """Return the nearest ancestor whose name equals *name*."""
    needle = name.lower() if case_insensitive else name
    current = Path(path)
    if not include_self:
        current = current.parent
    while True:
        if current == current.parent:
            return None
        haystack = current.name.lower() if case_insensitive else current.name
        if haystack == needle:
            return current
        current = current.parent


def find_raw_dir(path: Path | str) -> Path | None:
    """Return the nearest ``_raw`` ancestor, including *path* itself."""
    return find_named_ancestor(path, c.raw_dir, include_self=True, case_insensitive=True)


def resolve_device_dir(path: Path | str, *, extra_wrappers: tuple[str, ...] = ()) -> Path:
    """Strip wrapper/output directories from a path.

    Walks upward while the current directory is a known wrapper or one of its
    fragments (``vsz``, ``txt``), then returns the first non-wrapper ancestor.
    The original path is returned when no wrapper chain is found.
    """
    current = Path(path)
    wrappers = set(c.device_wrapper_dir_names) | {x.lower() for x in extra_wrappers}
    fragments = {x.lower() for x in c.wrapper_fragments}
    while True:
        name = current.name.lower()
        if name in wrappers or any(fragment in name for fragment in fragments):
            parent = current.parent
            if parent == current:
                return Path(path)
            current = parent
            continue
        return current
