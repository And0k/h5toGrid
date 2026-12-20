"""Archive-composite path helpers shared by discovery and readers."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from data_layout import constants


def _split_by_extension(posix: str) -> tuple[Path, PurePosixPath] | None:
    """Split at an advertised archive suffix (works for paths that do not exist yet)."""
    lower = posix.lower()
    for ext in sorted(constants.archive_exts):
        if (idx := lower.find(ext + "/")) != -1 and (inner := posix[idx + len(ext) + 1 :]):
            return Path(posix[: idx + len(ext)]), PurePosixPath(inner)
    return None


def _split_by_existing_file(posix: str) -> tuple[Path, PurePosixPath] | None:
    """Split at the first existing file prefix: a file cannot be an intermediate dir.

    No extension list is consulted, so archives unknown to the hints (rar, iso, cab,
    …) are recognized as long as an available backend can read them later.
    """
    parts = posix.split("/")
    for i in range(1, len(parts)):
        prefix = Path("/".join(parts[:i]))
        if prefix.is_file() and prefix.suffix.lower() not in constants.text_exts | constants.binary_exts:
            return prefix, PurePosixPath("/".join(parts[i:]))
    return None


def is_archive_composite(path: Path) -> bool:
    """Return True when *path* addresses an archive member."""
    return split_archive_path(path) is not None


def split_archive_path(path: Path) -> tuple[Path, PurePosixPath] | None:
    """Split ``archive/inner`` at the archive boundary.

    Advertised suffixes decide first (string-only, path may not exist); otherwise the
    first existing file prefix is taken as the archive.

    :param path: composite path ``…/archive.zip/inner/file.txt``.
    :return: ``(archive_path, rel_posix)`` or ``None`` when not composite.
    """
    posix = Path(path).as_posix()
    if (split := _split_by_extension(posix)) is not None:
        return split
    if Path(path).is_file() or Path(path).is_dir():  # plain path, not composite
        return None
    return _split_by_existing_file(posix)


def flat_member_dir(archive: Path, inner: PurePosixPath) -> Path:
    """Directory materialising members of *inner*'s folder beside *archive*.

    The name is the flat archive path: archive file name plus the inner parent
    directories joined by ``-`` (``…/_raw/data.rar/sub`` ⇒ ``…/_raw/data.rar-sub``).
    A member at the archive root gets ``<archive name>-`` (a file and a directory
    cannot share one name); discovery maps every ``<archive name>-*`` entry back
    to its archive.

    :param archive: archive file (its name is the prefix).
    :param inner: member path inside the archive.
    :return: directory for the corrected member file and its undo diff.
    """
    archive = Path(archive)
    return archive.parent / "-".join(
        (archive.name, *inner.parent.parts) if inner.parent.parts else (archive.name, "")
    )
