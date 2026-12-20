"""
System utility functions for working with directories and files including archives in Windows
"""

import codecs
import io
import logging
import shutil
import subprocess
import tempfile
import zipfile
from collections import deque
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from io import TextIOWrapper
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

from data_layout import constants as dlc

from . import config

logger = logging.getLogger(__name__)

# Preferred decode order for time-column reads: BOM-stripping UTF-8 first (tcm header
# probing uses utf-8-sig), CP1251 fallback (tcm default encoding), plain UTF-8 last.
# ASCII timestamps decode identically under every candidate, so time parsing is
# encoding-agnostic; the order only matters for BOM stripping and non-ASCII headers.
TEXT_ENCODINGS = ("utf-8-sig", "cp1251", "utf-8")


def decode_bytes(data: bytes) -> str:
    """Decode *data* trying TEXT_ENCODINGS strictly, falling back to lossy UTF-8."""
    for enc in TEXT_ENCODINGS:
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, ValueError):
            continue
    return data.decode("utf-8", errors="ignore")


_TEXT_SAMPLE = 4096


def _known_exts() -> set[str]:
    """Suffixes of known files whose content is never read for archive detection.

    Data files may be corrupt (a broken ``*.txt`` is undecidable by content) and our
    own outputs (``*.xlsx``/``*.npz``/``*.vsz``) are not archive sources even when
    zip-based.
    """
    return config.extensions_text | config.extensions_binary | dlc.output_exts


def looks_text(path: Path) -> bool:
    """Heuristic text detection without extension lists: no NUL bytes in a sample.

    UTF-16/32 text is recognized by its BOM.  Archive headers are binary, so text
    files (yaml/json/log/md/ini/toml/… whatever their suffix) are never unpacked.
    """
    try:
        with Path(path).open("rb") as f:
            sample = f.read(_TEXT_SAMPLE)
    except OSError:
        return False
    if sample.startswith(
        (codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE, codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)
    ):
        return True
    return b"\x00" not in sample


# Try to import libarchive for better archive handling
try:
    import libarchive as la

    HAS_LIBARCHIVE = True
    logger.debug("libarchive-c is available for archive handling")
except ImportError:
    HAS_LIBARCHIVE = False
    logger.debug("libarchive-c not available, will use fallback methods")

try:  # Optional library for 7z archives
    import py7zr
except ImportError:
    py7zr = None


def _read_from_libarchive(
    archive_path: Path,
    target: str,
    n_head: int | None = None,
    skip_header: int = 0,
    n_tail: int = 10,
) -> tuple[list[str], list[str], str | None]:
    """
    Stream lines of one archive member in a single pass (no extraction).

    Args:
        archive_path: Path to archive file
        target: Internal file path within the archive
        n_head: Number of lines to keep from the start (None for all)
        skip_header: Number of header lines to skip
        n_tail: Number of trailing lines to keep (bounded tail window)

    Returns:
        Tuple of (head lines, tail lines, last line)
    """
    head_lines: list[str] = []
    tail: deque = deque(maxlen=n_tail)
    last_line = None
    buf = b""
    lines_read = 0

    with la.file_reader(str(archive_path)) as entries:
        for entry in entries:
            if entry.pathname != target:
                continue

            for block in entry.get_blocks():
                buf += block
                *lines, buf = buf.split(b"\n")

                for line in lines:
                    line_s = decode_bytes(line.rstrip(b"\r"))

                    if skip_header > 0:
                        skip_header -= 1
                        continue

                    if n_head is None or len(head_lines) < n_head:
                        head_lines.append(line_s)

                    tail.append(line_s)
                    last_line = line_s
                    lines_read += 1

            if buf:
                line_s = decode_bytes(buf.rstrip(b"\r"))
                if skip_header <= 0:
                    if n_head is None or len(head_lines) < n_head:
                        head_lines.append(line_s)
                    tail.append(line_s)
                    last_line = line_s
                    lines_read += 1

            break

    return head_lines, list(tail), last_line


def read_zip_member_head_tail(
    archive_path: Path, inner_file: str | PurePosixPath, n_head: int | None = None, n_tail: int = 10
) -> tuple[list[str], list[str]]:
    """Stream one ZIP member in a single pass, returning (head lines, tail lines) without extraction."""
    head: list[str] = []
    tail: deque = deque(maxlen=n_tail)
    with zipfile.ZipFile(archive_path) as zf, zf.open(str(inner_file)) as f:
        for i, raw in enumerate(f):
            line_s = decode_bytes(raw.rstrip(b"\r\n"))
            if n_head is None or i < n_head:
                head.append(line_s)
            tail.append(line_s)
    return head, list(tail)


def _list_libarchive_contents(archive_path: Path) -> Generator[dict[str, Any], None, None]:
    """
    List contents of an archive using libarchive.

    Args:
        archive_path: Path to the archive file

    Yields:
        Dictionary with 'rel_path' and 'is_folder' keys
    """
    with la.file_reader(str(archive_path)) as entries:
        for entry in entries:
            yield {"rel_path": PurePosixPath(entry.pathname), "is_folder": bool(entry.pathname.endswith("/"))}


def _read_sample_lines_from_file(
    dir_archive: Path, rel_path: PurePosixPath, num_lines: int, skip_header: int = 0
) -> list[str]:
    """
    Read a sample of lines from a file (directory or archive).

    Args:
        dir_archive: Path to archive or directory containing the file
        rel_path: Relative path to the file within archive/directory
        num_lines: Number of lines to read
        skip_header: Number of header lines to skip (default: 0)

    Returns:
        List of lines read from the file
    """
    lines = []

    if Path(dir_archive).is_dir():
        # Regular directory - read file directly
        file_path = dir_archive / rel_path
        with open(file_path, "r", encoding="utf-8-sig", errors="ignore") as f:
            # Skip header lines
            for _ in range(skip_header):
                f.readline()

            # Read requested number of lines
            for _ in range(num_lines):
                line = f.readline()
                if not line:
                    break
                lines.append(line.rstrip("\n"))
    else:
        # Archive file - use read_archive_file_lines
        lines, _ = read_archive_file_lines(dir_archive, rel_path, max_lines=num_lines + skip_header)
        # Remove header lines if skip_header > 0
        if skip_header > 0 and len(lines) > skip_header:
            lines = lines[skip_header:]

    return lines


def get_sampling_dt(
    lines: list[str], parse_datetime_func, is_raw, sample_shift: int, msg_add=""
) -> float | None:
    """
    Calculate seconds per line
    """
    if not lines or len(lines) < 2:
        logger.debug(f"Not enough lines to calculate time interval{msg_add}")
        return None

    # Get first and second sample lines
    line_sample1 = lines[0]
    idx_line_sample2 = min(sample_shift, len(lines) - 1)
    line_sample2 = lines[idx_line_sample2]

    # Parse timestamps from both lines
    sep = "\t" if "\t" in line_sample1 else "," if "," in line_sample1 else " "
    time_sample1 = parse_datetime_func(line_sample1, is_raw=is_raw, sep=sep)
    time_sample2 = parse_datetime_func(line_sample2, is_raw=is_raw, sep=sep)

    if not time_sample1 and time_sample2 and idx_line_sample2 < len(lines) - 1:
        # Previous 1st sample was bad, use 2nd sample instead and sample more
        time_sample1 = time_sample2
        idx_line_sample1 = idx_line_sample2
        idx_line_sample2 = min(idx_line_sample1 + sample_shift, len(lines) - 1)
        line_sample2 = lines[idx_line_sample2]
        time_sample2 = parse_datetime_func(line_sample2, is_raw=is_raw, sep=sep)
    else:
        idx_line_sample1 = 0
    if not time_sample1 or not time_sample2:
        logger.debug(f"Failed to parse timestamps for time interval calculation{msg_add}")
        return None

    # Calculate time difference in seconds between line 1 and line 20
    time_diff_seconds = (time_sample2 - time_sample1).total_seconds()

    if time_diff_seconds <= 0:
        logger.debug(f"Invalid time difference ({time_diff_seconds}s){msg_add}")
        return None

    lines_between = idx_line_sample2 - idx_line_sample1
    if lines_between <= 0:
        lines_between = 1  # Avoid division by zero

    return time_diff_seconds / lines_between


def calculate_lines_for_burst_time(
    dir_archive: Path,
    rel_path: PurePosixPath,
    max_burst_time_detection: int,
    parse_datetime_func,
    skip_header: int = 1,
    is_raw: bool = False,
    seconds_per_line: float | None = None,
) -> int | None:
    """
    Calculate the number of lines needed to read to cover max_burst_time_detection seconds.

    Reads lines 1 and 20 (or fewer if file is shorter) to extract timestamps and
    calculate the time interval between lines. Then calculates how many lines are
    needed to cover the configured max_burst_time_detection time.

    Args:
        dir_archive: Path to archive or directory containing the file
        rel_path: Relative path to the file within archive/directory
        max_burst_time_detection: Maximum time in seconds for burst detection
        parse_datetime_func: Function to parse datetime from a line (parse_datetime_from_row)
        skip_header: Number of header lines to skip
        is_raw: Whether the file is in raw inclinometer format (default: False)

    Returns:
        Number of lines to read for burst detection, or None if calculation fails
    """
    sample_shift = 20
    try:
        if not seconds_per_line:
            # Use common helper to read sample lines
            lines = _read_sample_lines_from_file(
                dir_archive, rel_path, num_lines=sample_shift * 2 + skip_header, skip_header=skip_header
            )
            if not (
                seconds_per_line := get_sampling_dt(
                    lines,
                    parse_datetime_func,
                    is_raw,
                    sample_shift,
                    msg_add=f" in {dir_archive.name}/{rel_path}",
                )
            ):
                return None

        # Calculate how many lines needed to cover max_burst_time_detection
        lines_needed = int(max_burst_time_detection / seconds_per_line)

        # Ensure we read at least sample_shift*2 lines for accurate burst detection
        lines_needed = max(lines_needed, sample_shift * 2)

        logger.debug(
            f"Time-based burst calculation for {dir_archive.name}/{rel_path}: "
            f"interval={seconds_per_line:.2f}s/line, need {lines_needed} lines for "
            f"{max_burst_time_detection}s burst detection"
        )

        return lines_needed

    except Exception as e:
        logger.debug(f"Error calculating lines for burst time in {dir_archive.name}/{rel_path}: {e}")
        return None


def read_first_last_lines(archive_path: Path, inner_file: str | PurePosixPath, skip_header: int = 0):
    """
    Reads the first and last lines of a file inside a ZIP or 7z archive.
    - Tries libarchive first for better performance
    - Falls back to zipfile/py7zr if libarchive unavailable
    Parameters:
        archive_path: Path - path to archive (.zip or .7z)
        inner_file: name of file inside archive
        skip_header: int - number of lines to skip from start before returning first line

    Returns (first_line, last_line)

    # Example
    # --- \u043f\u0440\u0438\u043c\u0435\u0440 \u0438\u0441\u043f\u043e\u043b\u044c\u0437\u043e\u0432\u0430\u043d\u0438\u044f ---
    fline, lline = read_first_last_lines(Path("archive.zip"), "file.txt", skip_header=2)
    print("first (skipped 2 lines):", fline)
    print("last:", lline)

    fline7, lline7 = read_first_last_lines(Path("archive.7z"), "file.txt", skip_header=2)
    print("first (skipped 2 lines):", fline7)
    print("last:", lline7)
    """
    target = str(inner_file)

    if HAS_LIBARCHIVE:
        try:
            lines, _, last_line = _read_from_libarchive(
                archive_path, target, n_head=1, skip_header=skip_header
            )
            first = lines[0] if lines else None
            return first, last_line
        except Exception as e:
            logger.debug(
                f"libarchive reading failed for {archive_path}: {e}, falling back to standard method"
            )

    chunk_size = 10 * 1024 * 1024  # 10 MB chunks

    # --- ZIP case ---
    if kind := _archive_kind(archive_path):
        if kind == "zip":
            with zipfile.ZipFile(archive_path) as zf, zf.open(target) as f:
                reader = TextIOWrapper(f, encoding="utf-8-sig", errors="ignore")
                first = None
                for _ in range(skip_header + 1):
                    first = reader.readline().rstrip("\n")
                f.seek(0, 2)  # конец файла
                # читаем последние 10 MB (или меньше)
                size = f.tell()
                f.seek(max(0, size - chunk_size), 0)
                chunk = decode_bytes(f.read())
                last = chunk.strip().splitlines()[-1] if chunk else first
            return first, last

        # --- 7z case ---
        elif kind == "7z":
            if py7zr is None:
                raise ImportError(f"py7zr was not found to extract {archive_path}")

            import tempfile

            # Create a temporary directory for extraction
            with tempfile.TemporaryDirectory() as temp_dir:
                temp_dir_path = Path(temp_dir)
                with py7zr.SevenZipFile(archive_path, mode="r") as archive:
                    # Extract only the specific file to the temporary directory
                    archive.extract(path=temp_dir, targets=[target])

                    # Read the extracted file
                    extracted_file_path = temp_dir_path / inner_file
                    if not extracted_file_path.exists():
                        raise FileNotFoundError(f"File {inner_file} not found in archive")

                    with open(extracted_file_path, "r", encoding="utf-8", errors="ignore") as f:
                        file_content = f.read()

                    # Split into lines
                    lines = file_content.splitlines()

                    # Get first line (with skip_header)
                    first = None
                    if len(lines) > skip_header:
                        first = lines[skip_header]

                    # Get last line
                    last = lines[-1] if lines else ""

                    return first, last

    else:
        raise ValueError(f"No archive backend could read {archive_path}")


def _archive_kind(path: Path) -> str:
    """Fallback backend selected by content: ``zip`` | ``7z`` | ``''`` (libarchive runs first)."""
    if zipfile.is_zipfile(path):
        return "zip"
    if py7zr is not None and py7zr.is_7zfile(path):
        return "7z"
    return ""


def gen_from_archive(archive_path: Path) -> Generator[dict[str, Any], None, None]:
    """
    Recursively lists files/folders in an archive readable by the available backends
    (libarchive first, then zipfile/py7zr).  Text files are never unpacked.
    Returns a flat list of all items in the archive:
    {
        'rel_path': PurePosixPath path within archive
        'is_folder': bool,
    }
    """
    archive_path = Path(archive_path)
    if archive_path.suffix.lower() in _known_exts():
        return  # known file: never read its content for archive detection
    if looks_text(archive_path):
        logger.debug("Skip text file as archive: %s", archive_path)
        return
    if HAS_LIBARCHIVE:
        try:
            yield from _list_libarchive_contents(archive_path)
            return
        except Exception as e:
            logger.debug(
                f"libarchive listing failed for {archive_path}: {e}, falling back to standard method"
            )

    kind = _archive_kind(archive_path)
    if kind == "zip":
        try:
            with zipfile.ZipFile(archive_path) as zf:
                for item in zf.namelist():
                    yield {"rel_path": PurePosixPath(item), "is_folder": bool(item.endswith("/"))}
        except Exception:
            logger.exception("Error listing archive contents %s", archive_path)
    elif kind == "7z":
        if py7zr is None:
            logger.debug("Skipping 7z archive %s (py7zr not available)", archive_path)
            return
        try:
            with py7zr.SevenZipFile(archive_path, mode="r") as archive:
                for item in archive.getnames():
                    yield {"rel_path": PurePosixPath(item), "is_folder": bool(item.endswith("/"))}
        except Exception:
            logger.exception("Error listing archive contents %s", archive_path)
    else:
        raise ValueError(f"Unsupported archive format {archive_path.suffix!r} for {archive_path}")


def is_archive(path: Path) -> bool:
    """True when an available backend reads *path* as an archive (content, not suffix).

    Known data extensions are never probed by content: raw ``*.txt`` may be corrupt,
    so a broken text file must not be mistaken for (or tested as) an archive.
    """
    path = Path(path)
    if not path.is_file() or path.suffix.lower() in _known_exts():
        return False
    gen = gen_from_archive(path)
    try:
        return next(gen, None) is not None
    except Exception:
        return False
    finally:
        gen.close()


def list_archive_recursive(archive_path: Path) -> list[dict[str, Any]]:
    """
    Recursively lists files/folders in ZIP or 7z archive.
    Returns a flat list of all items in the archive:
    {
        'name': str,  # name of file/dir within archive
        'rel_path': PurePosixPath path within archive
        'is_folder': bool,
        'children': []  # only for folders (but we flatten the structure)
    }
    """

    def build(node, path="", result=None):
        if result is None:
            result = []
        for k, v in node.items():
            entry_path = f"{path}/{k}" if path else k
            entry = {"rel_path": PurePosixPath(entry_path), "name": k, "is_folder": bool(v), "children": []}
            result.append(entry)
            if v:
                build(v, entry_path, result)
        return result

    def zip_walk(zf: zipfile.ZipFile):
        tree = {}
        for name in zf.namelist():
            parts = name.rstrip("/").split("/")
            node = tree
            for part in parts[:-1]:
                # Get or create directory node (don't overwrite if it already has content)
                if part not in node or not isinstance(node[part], dict):
                    node[part] = {}
                node = node[part]

            # Handle the final part - if it's a directory (ends with /) or if this path already exists as a directory
            if name.endswith("/") or (parts[-1] in node and isinstance(node[parts[-1]], dict)):
                # This is a directory, preserve any existing content
                if parts[-1] not in node:
                    node[parts[-1]] = {}
                # If it was already a file, we keep it as a file (this should be rare)
            else:
                # This is a file, set it as empty dict
                node[parts[-1]] = {}

        def build(node, path="", result=None):
            if result is None:
                result = []
            for k, v in node.items():
                entry_path = f"{path}/{k}" if path else k
                entry = {
                    "rel_path": PurePosixPath(entry_path),
                    "name": k,
                    "is_folder": bool(v),
                    "children": [],
                }
                result.append(entry)
                if v:
                    build(v, entry_path, result)
            return result

        return build(tree)

    if HAS_LIBARCHIVE:
        try:
            return list(_list_libarchive_contents(archive_path))
        except Exception as e:
            logger.debug(
                f"libarchive listing failed for {archive_path}: {e}, falling back to standard method"
            )

    try:
        kind = _archive_kind(archive_path)
        if kind:
            if kind == "zip":
                with zipfile.ZipFile(archive_path) as zf:
                    return zip_walk(zf)
            elif kind == "7z":
                if py7zr is None:
                    logger.debug(f"Skipping 7z archive {archive_path} (py7zr not available)")
                    return []

                def py7zr_walk(archive: py7zr.SevenZipFile):
                    tree = {}
                    for f in archive.getnames():
                        parts = f.rstrip("/").split("/")
                        node = tree
                        for part in parts[:-1]:
                            # Get or create directory node (don't overwrite if it already has content)
                            if part not in node or not isinstance(node[part], dict):
                                node[part] = {}
                            node = node[part]

                        # Handle the final part - if it's a directory (ends with /) or if this path already exists as a directory
                        if f.endswith("/") or (parts[-1] in node and isinstance(node[parts[-1]], dict)):
                            # This is a directory, preserve any existing content
                            if parts[-1] not in node:
                                node[parts[-1]] = {}
                            # If it was already a file, we keep it as a file (this should be rare)
                        else:
                            # This is a file, set it as empty dict
                            node[parts[-1]] = {}
                    return build(tree)

                with py7zr.SevenZipFile(archive_path, mode="r") as archive:
                    return py7zr_walk(archive)
        raise ValueError(f"No archive backend could read {archive_path}")
    except Exception as e:
        logger.error(f"Error listing archive contents {archive_path}: {e}", exc_info=True)
        return []  # Return empty list instead of None when there's an error


def read_archive_file_lines(
    archive_path: Path, inner_file: str | PurePosixPath, max_lines: int | None = None
):
    """
    Reads lines from a file inside a ZIP or 7z archive.

    Parameters:
        archive_path: Path - path to archive (.zip or .7z)
        inner_file: name of file inside archive
        max_lines: Optional[int] - maximum number of lines to read (None for all lines)

    Returns:
        Tuple of (list of lines, last line) from the file. Last line is None if file is empty.
    """
    target = str(inner_file)
    lines = []
    last_line = None

    if HAS_LIBARCHIVE:
        try:
            head, _, last_line = _read_from_libarchive(archive_path, target, n_head=max_lines, skip_header=0)
            return head, last_line
        except Exception as e:
            logger.debug(
                f"libarchive reading failed for {archive_path}: {e}, falling back to standard method"
            )

    # --- ZIP case ---
    if archive_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive_path) as zf, zf.open(str(inner_file)) as f:
            if max_lines is not None:
                # Read first max_lines lines
                for i in range(max_lines):
                    line = f.readline()
                    if not line:
                        break
                    lines.append(decode_bytes(line).rstrip("\n"))

                # Read the rest to get the last line
                remaining_lines = []
                for line in f:
                    remaining_lines.append(decode_bytes(line).rstrip("\n"))
                if remaining_lines:
                    last_line = remaining_lines[-1]
                elif lines:
                    last_line = lines[-1]
            else:
                # Read all lines
                for line in f:
                    lines.append(decode_bytes(line).rstrip("\n"))
                if lines:
                    last_line = lines[-1]

    # --- 7z case ---
    elif archive_path.suffix.lower() == ".7z":
        import tempfile

        # Create a temporary directory for extraction
        with tempfile.TemporaryDirectory() as temp_dir:
            if py7zr is None:
                raise ImportError(f"py7zr was not found to extract {archive_path}")

            temp_dir_path = Path(temp_dir)
            with py7zr.SevenZipFile(archive_path, mode="r") as archive:
                # Extract only the specific file to the temporary directory
                archive.extract(path=temp_dir, targets=[str(inner_file)])

                # Read the extracted file
                extracted_file_path = temp_dir_path / inner_file
                if not extracted_file_path.exists():
                    raise FileNotFoundError(f"File {inner_file} not found in archive")

                with open(extracted_file_path, "r", encoding="utf-8-sig", errors="ignore") as f:
                    if max_lines is not None:
                        # Read first max_lines lines
                        for i in range(max_lines):
                            line = f.readline()
                            if not line:
                                break
                            lines.append(line.rstrip("\n"))

                        # Read the rest to get the last line
                        remaining_lines = f.readlines()
                        # Strip newlines
                        remaining_lines = [line.rstrip("\n") for line in remaining_lines]
                        if remaining_lines:
                            last_line = remaining_lines[-1]
                        elif lines:
                            last_line = lines[-1]
                    else:
                        # Read all lines
                        lines = f.readlines()
                        # Strip newlines
                        lines = [line.rstrip("\n") for line in lines]
                        if lines:
                            last_line = lines[-1]

    else:
        raise ValueError(f"No archive backend could read {archive_path}")

    return lines, last_line


def extract_archive_with_command_line(src: Path, dst: Path, command: str) -> bool:
    """Extract an archive using command line tool.

    Args:
        src: Path - path to the archive file
        dst: Path - path to the destination directory
        command: Command to use for extraction (e.g., '7z', 'unzip')

    Returns:
        True if extraction was successful, False otherwise
    """
    try:
        # Make sure destination directory exists
        dst.mkdir(parents=True, exist_ok=True)

        if command == "7z":
            result = subprocess.run(["7z", "x", str(src), f"-o{dst}", "-y"], capture_output=True, text=True)
            if result.returncode == 0:
                return True
            else:
                print(f"Error extracting archive {src} with 7z command: {result.stderr}")
                return False
        elif command == "unzip":
            result = subprocess.run(["unzip", "-o", str(src), "-d", str(dst)], capture_output=True, text=True)
            if result.returncode == 0:
                return True
            else:
                print(f"Error extracting archive {src} with unzip command: {result.stderr}")
                return False
        else:
            print(f"Unsupported command: {command}")
            return False
    except Exception as e:
        print(f"Error extracting archive {src} with {command} command: {e}")
        return False


def extract_zip_archive(src: Path, dst: Path) -> bool:
    """Extract a ZIP archive using various methods.

    Args:
        src: Path - path to the ZIP file
        dst: Path - path to the destination directory

    Returns:
        True if extraction was successful, False otherwise
    """
    # Try command line tool as fallback
    return extract_archive_with_command_line(src, dst, "unzip")


def extract_7z_archive(src: Path, dst: Path) -> bool:
    """Extract a 7z archive using various methods.

    Args:
        src: Path - path to the 7z file
        dst: Path - path to the destination directory

    Returns:
        True if extraction was successful, False otherwise
    """
    if py7zr is not None:
        try:  # Pure Python extraction
            with py7zr.SevenZipFile(src, mode="r") as archive:
                archive.extractall(path=dst)
            return True
        except Exception as e:
            logger.debug(f"Pure Python 7z extraction failed: {e}")

    # Fall back to command line tool
    return extract_archive_with_command_line(src, dst, "7z")


def create_temp_directory(base_dir: Path | None = None) -> Path:
    """Create a temporary directory.

    Args:
        base_dir: Base directory for temporary directory (optional)

    Returns:
        Path to the temporary directory
    """
    if base_dir:
        temp_dir = Path(tempfile.mkdtemp(dir=base_dir))
    else:
        temp_dir = Path(tempfile.mkdtemp())

    return temp_dir


def remove_directory(path: Path) -> bool:
    """Remove a directory and all its contents.

    Args:
        path: Path to the directory to remove

    Returns:
        True if removal was successful, False otherwise
    """
    try:
        shutil.rmtree(path)
        return True
    except Exception as e:
        print(f"Error removing directory {path}: {e}")
        return False


def extract_archive_entry(archive_path: Path, rel: PurePosixPath) -> Path:
    """Extract single *rel* from *archive_path* next to archive (no cleanup).

    Creates folder ``<archive_stem>/<rel>`` next to the archive and extracts
    only *rel* there.  The folder is **not** deleted — callers that strictly
    need a real file (legacy APIs) can keep it.  All extraction logic lives
    here, not in ``tcm``.

    :param archive_path: archive file (``.zip`` or ``.7z``).
    :param rel: posix path inside archive.
    :return: absolute :class:`Path` to the extracted file.
    """
    archive_path = Path(archive_path)
    # Folder next to archive: <parent>/<archive_stem>/<rel>
    out_base = archive_path.parent / archive_path.stem
    out_path = out_base / rel
    if out_path.is_file():
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = archive_path.suffix.lower()
    try:
        if suffix == ".zip":
            with zipfile.ZipFile(archive_path) as zf:
                # zf.extract preserves inner path; force extraction to out_base
                # Use open/write to avoid polluting cwd
                with zf.open(str(rel)) as src, out_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        elif suffix == ".7z":
            if py7zr is None:
                raise ImportError(f"py7zr required to extract {archive_path}")
            import tempfile as _tmp

            with _tmp.TemporaryDirectory() as td:
                td_path = Path(td)
                with py7zr.SevenZipFile(archive_path, mode="r") as archive:
                    archive.extract(path=td, targets=[str(rel)])
                tmp_extracted = td_path / rel
                if not tmp_extracted.is_file():
                    raise FileNotFoundError(f"{rel} not found in {archive_path}")
                shutil.copy2(tmp_extracted, out_path)
        else:
            raise ValueError(f"Unsupported archive format {suffix!r} for {archive_path}")
    except Exception:
        logger.exception("Failed to extract %s from %s", rel, archive_path)
        raise
    return out_path


class _LibarchiveMemberReader(io.RawIOBase):
    """Non-seekable raw reader over one libarchive entry's blocks."""

    def __init__(self, entry) -> None:
        self._blocks = iter(entry.get_blocks())
        self._buf = b""
        self._eof = False

    def readable(self) -> bool:
        return True

    def readinto(self, b: bytearray | memoryview | bytes) -> int:
        mv = memoryview(b)
        total = 0
        while total < len(mv) and not self._eof:
            if not self._buf:
                try:
                    self._buf = next(self._blocks)
                except StopIteration:
                    self._eof = True
                    break
            n = min(len(mv) - total, len(self._buf))
            mv[total : total + n] = self._buf[:n]
            self._buf = self._buf[n:]
            total += n
        return total


@contextmanager
def open_archive_member(archive_path: Path, inner_file: str | PurePosixPath) -> Iterator[BinaryIO]:
    """Yield a binary stream for one archive member without unpacking the archive."""
    archive_path = Path(archive_path)
    inner = str(inner_file)
    suffix = archive_path.suffix.lower()

    # libarchive first — streams without extraction.  Keep the yield OUTSIDE the
    # setup try/except: an exception raised by the consumer must not be mistaken
    # for an archive-open failure and retried through the fallback.
    if HAS_LIBARCHIVE:
        entries_cm = None
        entries = None
        try:
            entries_cm = la.file_reader(str(archive_path))
            entries = entries_cm.__enter__()
            entry = next((e for e in entries if e.pathname == inner), None)
        except Exception as exc:
            if entries is not None:
                entries_cm.__exit__(type(exc), exc, exc.__traceback__)
            logger.debug("libarchive open failed for %s: %s — falling back", archive_path, exc)
        else:
            if entry is None:
                entries_cm.__exit__(None, None, None)
                raise FileNotFoundError(f"{inner} not found in {archive_path}")
            try:
                yield io.BufferedReader(_LibarchiveMemberReader(entry))
            finally:
                entries_cm.__exit__(None, None, None)
            return

    # ZIP fallback
    if suffix == ".zip":
        with zipfile.ZipFile(archive_path) as zf:
            try:
                zf.getinfo(inner)
            except KeyError as exc:
                raise FileNotFoundError(f"{inner} not found in {archive_path}") from exc
            with zf.open(inner) as src:
                yield src
        return

    # 7z fallback — extract only the requested member to a temp dir
    if suffix == ".7z":
        if py7zr is None:
            raise ImportError(f"py7zr required to read {archive_path}")
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            with py7zr.SevenZipFile(archive_path, mode="r") as archive:
                archive.extract(path=td, targets=[inner])
            extracted = td_path / PurePosixPath(inner)
            if not extracted.is_file():
                raise FileNotFoundError(f"{inner} not found in {archive_path}")
            with extracted.open("rb") as src:
                yield src
        return

    raise ValueError(f"Unsupported archive format {suffix!r} for {archive_path}")


def read_archive_member_bytes(archive_path: Path, inner_file: str | PurePosixPath) -> bytes:
    """Read all bytes of one archive member through :func:`open_archive_member`."""
    with open_archive_member(archive_path, inner_file) as src:
        return src.read()
