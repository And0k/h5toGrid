"""Regex-based raw CSV correction helpers (instrument-agnostic)."""

from __future__ import annotations

import io
import re
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path, PurePath
from re import Match
from typing import AnyStr, BinaryIO, TextIO

from utils import init, log_init

lf = log_init.LoggingStyleAdapter(__name__)


def _last_named[AnyStr: (bytes, str)](match: Match[AnyStr]) -> AnyStr | None:
    """Content of the last named group of *match*, else ``None``."""
    return match.group(match.lastgroup) if match.lastgroup else None


def recover_line[AnyStr: (bytes, str)](line: AnyStr, pattern: AnyStr | re.Pattern[AnyStr]) -> AnyStr:
    """Recover the valid part of *line* ⇒ last named group of the first match, else the whole match.

    The pattern is matched from the start of the line (``re.match``); no match ⇒ empty line.
    Anchor prefix patterns (``^…``) so the whole match is the valid prefix.
    """
    if not (m := re.match(pattern, line)):
        return type(line)()
    recovered = _last_named(m)
    return m.group(0) if recovered is None else recovered


def f_repl_by_dict[AnyStr: (bytes, str)](replist: Iterable[AnyStr], binary_str: bool = True) -> Callable[[Match[AnyStr]], AnyStr]:
    """Build a regex-substitution function from a list of alternative patterns.

    The returned ``fsub(line)`` keeps the last named capture group and deletes
    everything else. Unmatched lines become empty.
    """
    regex = re.compile((b"|" if binary_str else "|").join(x for x in replist))
    empty = b"" if binary_str else ""

    def fsub(line: AnyStr) -> AnyStr:
        return regex.sub(lambda match: _last_named(match) or empty, line)

    return fsub


def rep_in_file(
    file_in: str | Path | BinaryIO | TextIO,
    file_out: str | Path,
    f_replace: Callable[[bytes], bytes] | Callable[[str], str],
    header_rows: int | range = 0,
    block_size: int | None = None,
    min_out_length: int = 2,
    f_replace_in_header: Callable[[bytes], bytes] | None = None,
    binary_mode: bool = True,
) -> int | None:
    """Replace text in *file_in* via *f_replace*, keeping *header_rows* intact."""
    try:
        file_in_path = Path(file_in)
        if not file_in_path.is_file():
            lf.warning("{} not found", file_in_path)
            return None
    except TypeError:
        file_in_path = Path(file_in.name)

    lf.warning(
        "preliminary correcting csv file {:s} by removing irregular rows, writing to {:s}.",
        file_in_path.name,
        Path(file_out).name,
    )
    file_out = Path(file_out)
    if file_in_path == file_out:
        file_out, file_out_original = file_out.with_suffix(f"{file_out.suffix}.bak"), file_out
    else:
        file_out_original = ""

    sum_deleted = 0
    with (
        init.FakeContextIfOpen(
            lambda x: open(x, **({"mode": "rb"} if binary_mode else {"mode": "r", "errors": "ignore"})),
            file_in,
        ) as fin,
        open(file_out, "wb" if binary_mode else "w") as fout,
    ):
        if isinstance(header_rows, range):
            for _ in range(header_rows[0]):
                fin.readline()
            for _ in header_rows:
                fout.write(fin.readline())
        else:
            for _ in range(header_rows):
                fout.write(fin.readline())

        if block_size is None:
            for line in fin:
                newline = f_replace(line)
                if len(newline) > min_out_length:
                    fout.write(newline)
                else:
                    sum_deleted += 1
        else:
            the_end = b"" if binary_mode else ""
            for block in iter(lambda: fin.read(block_size), the_end):
                if (block := f_replace(block)) != the_end:
                    fout.write(block)

    if file_out_original:
        file_out.replace(file_out_original)
    return sum_deleted


def correct_txt(
    file_in: str | Path | BinaryIO | TextIO,
    file_out: Path | None = None,
    dir_out: PurePath | None = None,
    mod_file_name: Callable[[PurePath], PurePath] = lambda n: Path(n.name.replace(".", "_clean.")),
    sub_str_list: Sequence[bytes] | None = None,
    **kwargs,
) -> Path:
    """Replace bad strings in a CSV file and write the corrected version.

    Uses :func:`f_repl_by_dict` to build a regex filter from *sub_str_list*,
    then streams through :func:`rep_in_file`.
    """
    is_opened = isinstance(file_in, (io.TextIOBase, io.RawIOBase))
    msg_file_in = file_in

    if file_out:
        pass
    elif dir_out:
        msg_file_in = (Path(file_in) if isinstance(file_in, str) else file_in).name
        name_maybe_with_sub_dir = mod_file_name(Path(msg_file_in))
        file_out = dir_out / Path(name_maybe_with_sub_dir).name
    elif is_opened:
        inf = getattr(file_in, "_inf", None)
        if inf:
            file_in_path = Path(inf.volume_file)
            file_out = mod_file_name(file_in_path.parent / file_in.name)
            file_in_path /= file_in.name
        else:
            file_in_path = Path(file_in.name)
            file_out = mod_file_name(file_in_path)
        msg_file_in = file_in_path.name
    else:
        file_in_path = Path(file_in)
        file_out = file_in_path.with_name(str(mod_file_name(Path(file_in_path.name))))

    out_dir = file_out.parent.with_name(file_out.parent.name.replace(".", "-"))
    init.dir_create_if_need(out_dir)
    file_out = out_dir / file_out.name

    if file_out.is_file() and file_out.stat().st_size > 100:
        lf.warning(
            "skipping of pre-correcting csv file {} to {}: destination exist", msg_file_in, file_out.name
        )
        return file_out

    binary_mode = isinstance(file_in, io.RawIOBase)
    if sub_str_list:
        fsub = f_repl_by_dict(
            [x if binary_mode else bytes.decode(x) for x in sub_str_list],
            binary_str=binary_mode,
        )
        sum_deleted = rep_in_file(file_in, file_out, fsub, **{"binary_mode": binary_mode, **kwargs})
        if sum_deleted:
            lf.warning("{} bad lines deleted", sum_deleted)
    else:
        lf.warning(
            "skipping of pre-correcting csv file {} to {}: just extracting to output dir",
            msg_file_in,
            file_out.name,
        )
        block_size = 1_000_000
        the_end = b"" if binary_mode else ""
        with open(file_out, "w") as fout:
            for block in iter(lambda: file_in.read(block_size), the_end):
                if block != the_end:
                    fout.write(block)

    return file_out
