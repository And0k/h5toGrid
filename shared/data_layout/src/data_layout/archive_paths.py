"""Archive-composite path helpers shared by discovery and readers."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from data_layout import constants


def is_archive_composite(path: Path) -> bool:
    """Return True when *path* contains an archive suffix plus ``/``."""
    posix = Path(path).as_posix().lower()
    return any(f"{ext}/" in posix for ext in constants.archive_exts)


def split_archive_path(path: Path) -> tuple[Path, PurePosixPath] | None:
    """Split ``archive/inner`` at the first archive suffix.

    :param path: composite path ``…/archive.zip/inner/file.txt``.
    :return: ``(archive_path, rel_posix)`` or ``None`` when not composite.
    """
    posix = Path(path).as_posix()
    lower = posix.lower()
    for ext in sorted(constants.archive_exts):
        idx = lower.find(ext + "/")
        if idx != -1 and (inner := posix[idx + len(ext) + 1 :]):
            return Path(posix[: idx + len(ext)]), PurePosixPath(inner)
    return None
