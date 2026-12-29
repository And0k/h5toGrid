"""Crash-safe sanitizer of instrument CSV/TSV logs ⇒ ``@name`` (clean copy) + ``<orig stem>(@name).diff`` (undo patch).

Cost ∝ bytes *scanned*, writes ∝ bytes *damaged* wherever the filesystem allows ⇒ typical damage (a few
lines at the start and/or end of an otherwise intact file) never costs a second pass over the middle.
Memory ≈ 3.6·`_BLOCK_BYTES` + bytes of flagged lines + one chunk (the frame is never held whole) ⇒
independent of file size.

Pipeline
    1. `scan`      numpy on LF-aligned raw blocks (``np.fromfile`` offset/count ⇒ no open handle, Windows-safe);
                   per-line `Why` flags {empty, ≠ncols fields, bad byte, tail, head} derived from *positions of
                   rare events* (separators, forbidden bytes, lone CR), not per-line reductions. Only flagged
                   lines are kept (numbers, offsets, bytes) + a block index ⇒ any line is re-found in O(block).
    2. parse       pandas C engine reads the ORIGINAL path with ``skiprows`` = flagged lines ⇒ no copy, no join
                   (``encoding_errors="replace"`` ⇒ junk bytes in skipped lines are harmless). Lone CR in the
                   file (pandas counts lines differently) or non-ASCII ``Fmt.allowed`` ⇒ survivors are streamed
                   to a temp file instead. EAFP ⇒ on error block-wise bisection flags the guilty rows.
    2b. trim       optional ``Fmt.row`` regex ⇒ flagged LF-terminated lines with junk AFTER a valid row keep the
                   row (:func:`csv_io.correct.recover_line`) ⇒ the few trimmed lines get a second, small parse
                   (same head and kwargs) and are merged back by line number; pandas-rejected ones become plain
                   drops.
    3. ``validate`` optional ``DataFrame ⇒ bool mask`` hook ⇒ semantic checks (ranges, monotone time, dates).
    4. commit      nothing flagged ⇒ ``name → @name`` rename (0 bytes written);
                   survivors = file prefix (tail damage only, nothing trimmed) ⇒ ``truncate`` in place + rename
                   (0 bytes of data written); otherwise one streaming write (no portable way to cut a file's
                   head). Changed lines ⇒ ``<orig stem>(@name).diff`` (unified ``-U0``, orig→clean: ``-``
                   original with bad bytes ⇒ ``?``, ``+`` trimmed replacement). Round trip is verified BEFORE
                   the original is touched ⇒ restore(``@name``, diff) streamed block-wise and compared with
                   the sanitised original; mismatch ⇒ temp outputs in ``quarantine/`` (original untouched).

Read-time contract
    - `clean_chunks` is the single entry point: ``mode=FULL`` corrects and commits, ``mode=GUARDED`` performs one
      caller-shaped read and only falls back to a full clean on a parse failure.
    - An existing ``@`` is read-only: it is parsed as-is; dtype-rejected rows are dropped in memory with a
      warning and the file is never rewritten.
    - A binary block stream (archive member) is consumed once into a staging file, which the normal pipeline
      then treats as a raw source ⇒ the archive stream is never re-read.

Undo (exact except replaced bytes):  ``patch -R --binary -o name @name -i "<orig>(@name).diff"``  ≡  `restore_csv`.

Assumptions
    - no quoted fields (``quoting=QUOTE_NONE``); the first ``n_head`` lines fit one block; flagged lines are
      held in RAM ⇒ a file that is mostly junk costs ≈ its size; the file does not change while processed.
    - tail path: a crash between ``truncate`` and rename can lose only the audit diff of already-junk lines.
    - pandas silently leaves unparsable ``parse_dates`` columns as ``object`` ⇒ check dates in ``validate``;
      ``dtype`` conflicts (e.g. ``"1.2.3"`` in a float column) raise ⇒ localised by bisection.

See also: pandas ``on_bad_lines`` callable gets fields only, no line number (pandas-dev/pandas#61978);
GNU patch(1) ``--binary``; ``git apply -R --unidiff-zero``.
"""

import collections
import contextlib
import csv
import dataclasses
import enum
import functools
import io
import itertools
import logging
import os
import pathlib
import re
import tempfile
import threading
import time
import typing
from collections.abc import Callable, Iterable, Iterator, Sequence

import numpy as np
import pandas as pd
from utils import log_init

from . import correct, read

__all__ = [
    "Fmt",
    "Lines",
    "Mode",
    "Why",
    "clean_chunks",
    "clean_csv",
    "diff_path",
    "lower_ext",
    "refilter_csv",
    "restore_csv",
    "scan",
]

lf = log_init.LoggingStyleAdapter(__name__)

PREFIX = "@"  # name prefix ⇒ file is checked ⇒ clean
_LF, _CR = 10, 13
_ASCII_OK = bytes([9, *range(32, 127)])  # TAB + printable ASCII
_SAN = bytes.maketrans(bytes(sorted(set(range(256)) - set(_ASCII_OK))), b"?" * (256 - len(_ASCII_OK)))
_NO_EOL = b"\\ No newline at end of file\n"
_BLOCK_BYTES = 1 << 25  # file block ⇒ transient scan memory ≈ 3.6× this; read as a global at call ⇒ patchable
_BLOCK = 1 << 14  # rows per bisection block ⇒ ≈ 3·block row-parses per bad row
_STREAM_CHUNK = 1 << 16  # rows per yielded frame when the caller names no chunk size
_STREAM_EDGE_ROWS = 1000  # rows held at each file edge for `drop_at` ⇒ same default as `time_corr.edge_drops`
_PARSE_ERRORS = (ValueError, OverflowError, TypeError)  # UnicodeDecodeError, ParserError ⊂ ValueError
_LINES = re.compile(rb"[^\n]*\n|[^\n]+")  # split on LF only (bytes.splitlines also splits on lone CR)
_HUNK = re.compile(
    rb"@@ -(\d+),(\d+) \+(\d+),(\d+) @@ ?(\S*)"
)  # old start, removed, new start, added, reasons
_META = re.compile(rb"# (\w+)=(.*)")  # provenance line of a diff header
_EMPTY = np.empty(0, dtype=np.uint8)
_PROCESS_START = (
    time.time()
)  # staged tmp files older than this belong to dead sessions (see `_sweep_stale_staged`)
_LOCKS: dict[pathlib.Path, threading.Lock] = {}  # one cleaner at a time per destination (process-wide)
_LOCKS_GUARD = threading.Lock()


def lower_ext(path: str | os.PathLike) -> pathlib.Path:
    """``path`` with a lower-case extension ⇒ every file this module creates."""
    p = pathlib.Path(path)
    return p.with_suffix(p.suffix.lower()) if p.suffix else p


def diff_path(original: str | os.PathLike | None, dest: str | os.PathLike) -> pathlib.Path:
    """Undo patch beside ``dest``: ``<original stem>(<dest name>).diff``.

    ``original=None`` (no source name, e.g. a consumed stream) reuses the dest stem.
    """
    dest = lower_ext(dest)
    stem = pathlib.Path(original).stem if original is not None else dest.stem
    return dest.with_name(f"{stem}({dest.name}).diff")


@contextlib.contextmanager
def _dest_lock(dest: pathlib.Path):
    """Serialise cleaners of one destination in this process (plot workers may race on ``@``)."""
    with _LOCKS_GUARD:
        lock = _LOCKS.setdefault(dest, threading.Lock())
    with lock:
        yield


class Why(enum.IntFlag):
    """Reasons to drop a line (bit flags ⇒ combinable)."""

    EMPTY = 1  # blank line
    FIELDS = 2  # ≠ ncols fields
    BYTES = 4  # byte outside `Fmt.allowed`, or lone CR
    TAIL = 8  # unterminated last line ⇒ row may be truncated
    PARSE = 16  # pandas rejected the row (dtype, encoding)
    VALID = 32  # ``validate`` hook or edge-window drop rejected the row
    TRIM = 64  # not dropped ⇒ replaced by its valid prefix (`Fmt.row`); other bits say why it was flagged
    HEAD = 128  # head line older than the last `Fmt.keep_head` ones


_NOT_TRIM = 0xFF ^ Why.TRIM.value  # uint8 mask clearing the TRIM bit
_TRIMMABLE = Why.FIELDS | Why.BYTES  # junk after a row; EMPTY and TAIL lines are never trimmed


class Mode(enum.Enum):
    """How much of the file a read may inspect before committing."""

    FULL = "full"  # scan + dtype parse of every block; always commit
    GUARDED = "guarded"  # one caller-shaped pandas read; full clean only on parse failure


@dataclasses.dataclass(frozen=True, kw_only=True)
class Fmt:
    """Table layout ⇒ ``n_head`` leading lines are kept verbatim, the last one names the columns.

    ``keep_head`` (optional) keeps only that many last head lines in the clean file ⇒ older ones are
    flagged `Why.HEAD` and removed. The parse still skips all of them.

    ``head_lines`` (optional) replaces the whole head area in the clean file ⇒ the source head lines
    leave as one ``head`` diff hunk (restore/`patch -R` reproduce the original head, bad bytes
    sanitised to ``?`` as everywhere) and the file is rewritten, never renamed/truncated. The
    in-stream parse still uses the source head/`n_head` ⇒ give ``ncols`` explicitly. Mutually
    exclusive with ``keep_head``; ignored by `refilter_csv` (it only drops data lines).

    ``row`` (bytes regex, optional) enables trimming ⇒ for a flagged, LF-terminated line the valid prefix
    recovered by :func:`csv_io.correct.recover_line` is kept and the trailing junk is cut. The prefix must
    still obey the byte/field rules. Unterminated tail lines are never trimmed.
    """

    sep: str = ","
    n_head: int = 1
    ncols: int | None = None  # None ⇒ inferred from the last head line
    allowed: bytes = _ASCII_OK  # data-line bytes besides `sep`, LF and the CR of CRLF
    drop_unterminated: bool = True  # last line without LF ⇒ possibly truncated ⇒ drop
    row: bytes | re.Pattern | None = None  # valid-row pattern ⇒ trim junk after it instead of dropping
    keep_head: int | None = None  # None ⇒ keep all head lines; else keep the last ones only
    head_lines: tuple[bytes, ...] | None = None  # replacement head ⇒ each entry one LF-terminated line

    def __post_init__(self):
        assert self.ncols or self.n_head, "ncols is required when n_head == 0"
        if self.keep_head is not None:
            assert self.n_head and 1 <= self.keep_head <= self.n_head, (
                f"keep_head needs 1 <= keep_head <= n_head: {self.keep_head=} {self.n_head=}"
            )
        if self.head_lines is not None:
            assert self.keep_head is None, "head_lines replaces the head area ⇒ keep_head must be None"

    @property
    def ascii_only(self) -> bool:
        """Surviving data lines are pure ASCII ⇒ junk bytes can only sit in lines pandas skips."""
        return max(self.allowed, default=0) < 0x80


_FMT = Fmt()  # immutable default for `clean_csv`


class Lines(typing.NamedTuple):
    """Flagged lines of a file (arrays ∝ #flagged) + the block index that re-locates any line."""

    line: np.ndarray  # int64 line numbers, ascending
    starts: np.ndarray  # absolute byte offset of the line start
    ce: np.ndarray  # content end ⇒ before the CR|LF terminator
    stops: np.ndarray  # past the terminator
    why: np.ndarray  # uint8 `Why` flags (never 0)
    text: list[bytes]  # original bytes of each flagged line, terminator included
    ncols: int
    lone_cr: int  # CRs not directly before LF ⇒ pandas would count extra lines ⇒ ``skiprows`` unusable
    n_lines: int
    size: int  # file size in bytes
    head: bytes  # the ``n_head`` leading lines
    bounds: np.ndarray  # byte offset of each scan block, + file size
    first: np.ndarray  # number of the first line of each scan block, + n_lines
    trim: dict[int, bytes]  # line number → replacement (valid prefix + original terminator) for TRIM lines


def _scan_block(
    raw: np.ndarray, *, fmt: Fmt, ncols: int | None, n_head: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Flag every line of ``raw`` (uint8, LF-aligned) ⇒ (starts, ce, stops, why, ncols, lone CRs).

    Rare events are located by position and attributed to lines with ``searchsorted``/``bincount``.
    Field counts take a fast path ⇒ if every line holds exactly ``ncols-1`` separators, the i-th block of
    that many sorted positions sits inside line i (and only then) ⇒ O(n_lines) comparison; else exact counts.
    ``n_head`` leading lines are never flagged; ``ncols=None`` ⇒ counted on the last head line.
    """
    lf = np.flatnonzero(raw == _LF)
    starts = np.r_[0, lf + 1]
    starts = starts[starts < raw.size]  # final LF opens no phantom line
    ends = np.r_[lf, raw.size][: starts.size]  # LF index ⇒ raw.size when unterminated
    terminated = ends < raw.size
    cr = terminated & (ends > starts) & (raw[np.maximum(ends - 1, 0)] == _CR)  # CR of CRLF
    ce, stops = ends - cr, ends + terminated

    # fields ⇒ ncols from the header line, then exact-count check
    sep = ord(fmt.sep)
    ps = np.flatnonzero(raw == sep)
    h = fmt.n_head - 1
    ncols = ncols or (np.searchsorted(ps, ends[h]) - np.searchsorted(ps, starts[h])).item() + 1
    try:
        blocks = ps.reshape(-1, ncols - 1)
        exact = blocks.shape[0] == starts.size and ((blocks[:, 0] >= starts) & (blocks[:, -1] < ends)).all()
    except ValueError:  # ps.size % m ≠ 0, or m == 0
        exact = False
    wrong_fields = (
        np.zeros(starts.size, dtype=bool)
        if exact
        else np.ediff1d(np.r_[np.searchsorted(ps, starts), ps.size]) != ncols - 1
    )

    # forbidden bytes and lone CRs (CR directly before LF is the terminator)
    bad_lut = np.ones(256, dtype=bool)
    bad_lut[[*fmt.allowed, _LF, _CR, sep]] = False
    crp = np.flatnonzero(raw == _CR)
    lone = crp[raw[np.minimum(crp + 1, raw.size - 1)] != _LF]
    offending = np.r_[np.flatnonzero(bad_lut[raw]), lone]
    n_bad = np.bincount(np.searchsorted(starts, offending, side="right") - 1, minlength=starts.size)

    empty = ce == starts
    why = (
        empty * Why.EMPTY.value
        | (wrong_fields & ~empty) * Why.FIELDS.value
        | (n_bad > 0) * Why.BYTES.value
        | (~terminated & fmt.drop_unterminated) * Why.TAIL.value
    ).astype(np.uint8)
    why[:n_head] = 0
    return starts, ce, stops, why, ncols, lone.size


_COLUMNS = {"line": np.int64, "starts": np.int64, "ce": np.int64, "stops": np.int64, "why": np.uint8}


def _collect(blocks: Iterable[tuple[int, np.ndarray]], *, fmt: Fmt, size: int) -> Lines:
    """Scan ``(offset, LF-aligned block)`` pairs one by one ⇒ keep flagged lines only (+ block index)."""
    parts, text, ncols, lone, line0, head = {k: [] for k in _COLUMNS}, [], fmt.ncols, 0, 0, b""
    bounds, first = [0], [0]
    for k, (off, buf) in enumerate(blocks):
        starts, ce, stops, why, ncols, n_lone = _scan_block(
            buf, fmt=fmt, ncols=ncols, n_head=0 if k else fmt.n_head
        )
        if not k:  # head lines sit in the first block (`_source` guarantees their LFs)
            head = buf[: stops[fmt.n_head - 1] if fmt.n_head else 0].tobytes()
            if fmt.keep_head is not None:  # old head rows cannot be cut by a rename ⇒ drop them explicitly
                why[: fmt.n_head - fmt.keep_head] = Why.HEAD.value
        bad = np.flatnonzero(why)
        for key, value in zip(
            _COLUMNS, (line0 + bad, off + starts[bad], off + ce[bad], off + stops[bad], why[bad])
        ):
            parts[key].append(value)
        text += [buf[s:e].tobytes() for s, e in zip(starts[bad].tolist(), stops[bad].tolist())]
        lone, line0 = lone + n_lone, line0 + starts.size
        bounds.append(off + buf.size)
        first.append(line0)
    cols = {key: np.concatenate([np.empty(0, dtype=dt), *parts[key]]) for key, dt in _COLUMNS.items()}
    return Lines(
        **cols,
        text=text,
        ncols=ncols or 0,
        lone_cr=lone,
        n_lines=line0,
        size=size,
        head=head,
        bounds=np.array(bounds),
        first=np.array(first),
        trim={},
    )


def scan(raw: np.ndarray, *, fmt: Fmt) -> Lines:
    """Flag the lines of an in-memory buffer (uint8) as one block ⇒ `Lines` holds the flagged ones only."""
    return _collect([(0, raw)], fmt=fmt, size=raw.size)


def _past_last_lf(buf: np.ndarray) -> int:
    """Index past the last LF of ``buf`` (0 ⇒ none) ⇒ searches a growing window from the end."""
    w = 1 << 12
    while True:
        if (lf := np.flatnonzero(buf[-w:] == _LF)).size:
            return buf.size - min(w, buf.size) + lf[-1].item() + 1
        if w >= buf.size:
            return 0
        w *= 8


def _source(path: pathlib.Path, *, size: int, need_lf: int) -> Iterator[tuple[int, np.ndarray]]:
    """LF-aligned blocks of ≈ `_BLOCK_BYTES` ⇒ ``(offset, bytes)``; a longer line grows its block.

    The first block holds ≥ ``need_lf`` LFs ⇒ the head lines (and the header's field count) are complete.
    """
    off, n = 0, _BLOCK_BYTES
    while off < size:
        buf = np.fromfile(path, dtype=np.uint8, count=min(n, size - off), offset=off)
        if off + buf.size < size:  # not EOF ⇒ cut after the last LF
            if not (cut := _past_last_lf(buf)) or (not off and np.count_nonzero(buf == _LF) < need_lf):
                n *= 2  # no LF, or too few head lines ⇒ read more
                continue
            buf = buf[:cut]
        yield off, buf
        off, n = off + buf.size, _BLOCK_BYTES


def _read_blocks(path: pathlib.Path, bounds: np.ndarray) -> Iterator[np.ndarray]:
    """Re-read the scan blocks ``[bounds[k], bounds[k+1])`` of ``path``."""
    for b0, b1 in itertools.pairwise(bounds.tolist()):
        yield np.fromfile(path, dtype=np.uint8, count=b1 - b0, offset=b0)


def _file_blocks(path: pathlib.Path) -> Iterator[np.ndarray]:
    """Whole file in blocks of `_BLOCK_BYTES` (arbitrary cuts, not LF-aligned)."""
    size = os.path.getsize(path)
    for off in range(0, size, _BLOCK_BYTES):
        yield np.fromfile(path, dtype=np.uint8, count=min(_BLOCK_BYTES, size - off), offset=off)


def _prefix(blocks: Iterable[np.ndarray], n: int) -> Iterator[np.ndarray]:
    """First ``n`` bytes of a block stream."""
    for b in blocks:
        if n <= 0:
            return
        yield b[:n]
        n -= b.size


def _salvage(st: Lines, *, fmt: Fmt) -> dict[int, bytes]:
    """Replacement lines ⇒ valid prefix (``fmt.row`` prefix match) + original terminator, by line number.

    Only LF-terminated lines flagged FIELDS/BYTES qualify, and only if junk really follows the match; the
    prefix must obey the byte and field rules too. Python work ∝ #flagged lines, independent of file size.
    """
    sep = fmt.sep.encode()
    keep = fmt.allowed + sep  # bytes a trimmed line may consist of
    eligible = ((st.why & _TRIMMABLE.value) > 0) & ((st.why & Why.TAIL.value) == 0) & (st.stops > st.ce)
    out = {}
    for p in np.flatnonzero(eligible).tolist():
        text, n = st.text[p], (st.ce[p] - st.starts[p]).item()
        if (
            (head := correct.recover_line(text[:n], fmt.row))
            and 0 < len(head) < n
            and head.count(sep) + 1 == st.ncols
            and not head.translate(None, delete=keep)
        ):
            out[st.line[p].item()] = head + text[n:]
    return out


def _splice_blocks(path: pathlib.Path, st: Lines, *, repl: Callable[[int], bytes]) -> Iterator[list]:
    """Per scan block ⇒ chunks of the file with the flagged line at position ``p`` of ``st`` ⇒ ``repl(p)``."""
    for (b0, b1), buf in zip(itertools.pairwise(st.bounds.tolist()), _read_blocks(path, st.bounds)):
        lo, hi = np.searchsorted(st.starts, [b0, b1]).tolist()
        chunks, pos = [], 0
        for p, s, e in zip(range(lo, hi), (st.starts[lo:hi] - b0).tolist(), (st.stops[lo:hi] - b0).tolist()):
            chunks += [buf[pos:s], repl(p)]
            pos = e
        yield [*chunks, buf[pos:]]


def _splice(path: pathlib.Path, st: Lines, *, repl: Callable[[int], bytes]) -> Iterator:
    """Flat stream of `_splice_blocks` chunks."""
    return itertools.chain.from_iterable(_splice_blocks(path, st, repl=repl))


def _arrays(chunks: Iterable) -> Iterator[np.ndarray]:
    """Non-empty bytes-like chunks as uint8 views ⇒ lazily."""
    return (a for c in chunks if (a := np.frombuffer(c, dtype=np.uint8)).size)


def _same_bytes(xs: Iterable, ys: Iterable) -> bool:
    """Do two streams of bytes-like chunks hold identical bytes? ⇒ lazy, no concatenation copy.

    Segments that start at the same address (views of one buffer) are equal by identity ⇒ cost ∝ bytes that
    actually differ in provenance.
    """
    xs, ys = _arrays(xs), _arrays(ys)
    x, y = next(xs, _EMPTY), next(ys, _EMPTY)
    while x.size and y.size:
        n = min(x.size, y.size)
        if x.ctypes.data != y.ctypes.data and not np.array_equal(x[:n], y[:n]):
            return False
        x, y = x[n:], y[n:]
        x, y = (x if x.size else next(xs, _EMPTY)), (y if y.size else next(ys, _EMPTY))
    return not x.size and not y.size


def _sanitised_line(st: Lines, p: int) -> bytes:
    """Flagged line ``p`` as the diff shows it ⇒ content through ``_SAN`` (bad bytes ⇒ ``?``) + terminator."""
    t, n = st.text[p], (st.ce[p] - st.starts[p]).item()
    return t[:n].translate(_SAN) + t[n:]


def _sanitised(st: Lines) -> list[bytes]:
    """Flagged lines as the diff shows them ⇒ content through ``_SAN`` (bad bytes ⇒ ``?``) + terminator."""
    return [_sanitised_line(st, p) for p in range(len(st.text))]


def _replaced(st: Lines) -> int:
    """Bytes of flagged lines that `_SAN` turns into ``?`` in the diff."""
    return sum(
        len(t[: c - s].translate(None, delete=_ASCII_OK))
        for t, s, c in zip(st.text, st.starts.tolist(), st.ce.tolist())
    )


def _head_lines_of(head: bytes) -> list[bytes]:
    """Head bytes ⇒ LF-terminated lines (the scanner guarantees the head ends at an LF)."""
    return [ln + b"\n" for ln in head.split(b"\n")[:-1]]


def _plus_lines(line: bytes) -> list[bytes]:
    """One replacement entry ⇒ its physical LF-terminated lines (an unterminated tail stays whole)."""
    parts = line.split(b"\n")
    return [*(p + b"\n" for p in parts[:-1]), *([parts[-1]] if parts[-1] else [])]


def _head_content(ln: bytes) -> bytes:
    """One LF-terminated head line without its terminator (a lone CR stays content)."""
    return ln[:-2] if ln.endswith(b"\r\n") else ln[:-1]


def _sanitised_head_line(ln: bytes) -> bytes:
    """Head line as the diff shows it ⇒ content through `_SAN` (bad bytes ⇒ ``?``) + terminator."""
    return _head_content(ln).translate(_SAN) + (b"\r\n" if ln.endswith(b"\r\n") else b"\n")


def _sanitised_head(head: bytes) -> bytes:
    """Source head as a head-hunk ``minus`` shows it ⇒ every line sanitised."""
    return b"".join(map(_sanitised_head_line, _head_lines_of(head)))


def _head_bad_bytes(head: bytes) -> int:
    """Head bytes `_SAN` turns into ``?`` in the diff (⇒ the `bytes_replaced` meta)."""
    return sum(len(_head_content(ln).translate(None, delete=_ASCII_OK)) for ln in _head_lines_of(head))


def _clean_head(st: Lines, fmt: Fmt) -> bytes | None:
    """Replacement head bytes ⇒ `None` when unset or identical to the source head (fast paths stay)."""
    if fmt.head_lines is None:
        return None
    head = b"".join(ln if ln.endswith(b"\n") else ln + b"\n" for ln in fmt.head_lines)
    return head if head != st.head else None


def _probe_head(head: bytes) -> bytes:
    """Head bytes for a pandas probe/staged parse ⇒ lone CRs neutralised to ``?``.

    Pandas counts a lone CR as a row break, so a head line containing one (glued records) would
    shift every ``skiprows``/row count by one; replacing it keeps the LF-line accounting exact.
    The head is skipped by the parse anyway ⇒ its content here does not matter.
    """
    return re.sub(rb"\r(?!\n)", b"?", head)


def _label(flags: int) -> str:
    return "+".join(m.name.lower() for m in Why(flags))


class _DiffWriter:
    """Incremental unified ``-U0`` diff orig→clean ⇒ hunks appended in file order.

    Header arithmetic is the one of `_unidiff`: ``first`` is the 0-based original line of the
    hunk's first removed line, ``K`` = clean lines before the hunk (+1 when it replaces lines)
    ⇒ ``first - gone + bool(plus)``, ``gone`` = net lines removed by earlier hunks. Keeping the
    running count here is what lets a streaming producer append hunks without the whole file.
    """

    def __init__(
        self,
        *,
        name: str,
        meta: dict[str, object],
        line_offset: int = 0,
        head_added: Sequence[bytes] = (),
    ):
        self._line_offset = line_offset
        self._gone = 0
        self._meta_head = [f"# {k}={v}\n".encode() for k, v in meta.items()]
        self._names = [f"--- {name}\n".encode(), f"+++ {PREFIX}{name}\n".encode()]
        self._out: list[bytes] = []
        if head_added:  # part file: its own head is not part of the original segment
            self._out.append(f"@@ -0,0 +1,{len(head_added)} @@ head\n".encode())
            self._out += [b"+" + ln for ln in head_added]

    def hunk(
        self, first: int, why: int, minus: Sequence[tuple[bytes, bool]], plus: Sequence[bytes] = ()
    ) -> None:
        """Append one hunk ⇒ ``minus`` = (original line, unterminated), ``plus`` = clean replacements.

        A ``plus`` entry may hold several LF-terminated lines (a merged head replacement, see
        `_merge_hunks`) ⇒ it is written as one ``+`` line per physical line.
        """
        first -= self._line_offset
        plus_lines = [part for line in plus for part in _plus_lines(line)]
        new = first - self._gone + bool(plus_lines)  # 1-based start of the replacements, else lines before
        self._out.append(f"@@ -{first + 1},{len(minus)} +{new},{len(plus_lines)} @@ {_label(why)}\n".encode())
        self._gone += len(minus) - len(plus_lines)
        for t, open_ in minus:
            self._out += [b"-", t, *([b"\n", _NO_EOL] if open_ else [])]
        self._out += [b"+" + line for line in plus_lines]

    def bytes(self, meta: dict[str, object] | None = None) -> bytes:
        """The diff as written so far ⇒ *meta*, when given, replaces the header provenance."""
        head = self._meta_head if meta is None else [f"# {k}={v}\n".encode() for k, v in meta.items()]
        return b"".join([*head, *self._names, *self._out])


def _unidiff(
    st: Lines,
    *,
    name: str,
    meta: dict[str, object],
    line_offset: int = 0,
    head_added: Sequence[bytes] = (),
    head_repl: tuple[Sequence[bytes], Sequence[bytes]] | None = None,
) -> bytes:
    """Unified ``-U0`` diff orig→clean ⇒ one hunk per run of flagged lines (``@@ -L,n +K,m @@ reasons``).

    Body = all ``n`` original lines (``-``, bad bytes ⇒ ``?``), then the ``m`` trimmed replacements (``+``).
    ``K`` = clean-file lines before the hunk (+1 when ``m > 0``, the unified-diff convention for non-empty
    ranges) ⇒ ``L - 1 - net lines removed earlier``.  *line_offset* re-bases ``L``/``K`` (a part of a
    bigger file: the part's clean file starts with the same head, so offset = part line start − head).
    Leading ``#`` lines are skipped by patch(1) as garbage/comments ⇒ carry provenance. CRLF terminators
    are kept verbatim, unterminated last line ⇒ ``\\ No newline at end of file``.
    *head_repl* ``(minus, plus)`` ⇒ a leading ``head`` hunk replacing the whole source head area
    (part 1 of a split commit, see `Fmt.head_lines`); never combined with *head_added*.
    """
    out = _DiffWriter(name=name, meta=meta, line_offset=line_offset, head_added=head_added)
    if head_repl is not None:
        minus, plus = head_repl
        out.hunk(0, Why.HEAD.value, [(ln, False) for ln in minus], list(plus))
    san, open_ = _sanitised(st), (st.stops == st.ce).tolist()
    runs = np.split(np.arange(st.line.size), np.flatnonzero(np.ediff1d(st.line) > 1) + 1)
    for run in runs:
        if not run.size:  # a part segment without flagged lines ⇒ no hunks (only a possible head hunk)
            continue
        lines = st.line[run].tolist()
        out.hunk(
            lines[0],
            np.bitwise_or.reduce(st.why[run]).item(),
            [(san[p], open_[p]) for p in run.tolist()],
            [st.trim[ln] for ln in lines if ln in st.trim],
        )
    return out.bytes()


class Hunk(typing.NamedTuple):
    """One hunk of `_unidiff` ⇒ clean-file coordinates (``at``) and original coordinates (``first``)."""

    first: int  # 0-based original line of the first removed line (-1 for a head-addition hunk)
    at: int  # clean lines before the hunk
    added: int  # clean lines it replaces (trimmed rows) or adds (head hunk)
    why: int  # `Why` bits of its reasons label
    minus: list[bytes]  # removed original lines (sanitised, terminator included)
    plus: list[bytes]  # replacement/head lines as in the clean file


def _parse_diff(diff: bytes) -> list[Hunk]:
    """Hunks of `_unidiff` ⇒ `Hunk` list, file order. Malformed input raises ``ValueError``."""
    it, hunks = iter(_LINES.findall(diff)), []
    for line in it:
        if m := _HUNK.match(line):
            first, n, start, added = map(int, m.groups()[:4])
            minus = [ln[1:] for ln in itertools.islice(it, n)]
            if len(minus) != n:
                raise ValueError("diff ends inside a hunk")
            why = sum(Why[w].value for w in m[5].decode().upper().split("+") if w in Why.__members__)
            hunks.append(Hunk(first - 1, start - bool(added), added, why, minus, []))
        elif line.startswith(b"\\"):  # marker ⇒ last removed line had no LF
            hunks[-1].minus[-1] = hunks[-1].minus[-1].removesuffix(b"\n")
        elif hunks and line.startswith(b"+"):  # replacement line (the `+++` header precedes all hunks)
            hunks[-1].plus.append(line[1:])
    return hunks


def _meta(diff: bytes) -> dict[str, str]:
    """Provenance of a diff ⇒ its leading ``# key=value`` lines."""
    head = itertools.takewhile(lambda ln: ln.startswith(b"#"), _LINES.findall(diff))
    return {m[1].decode(): m[2].decode() for ln in head if (m := _META.fullmatch(ln.rstrip(b"\n")))}


def _check_pair(clean: pathlib.Path, diff: bytes) -> None:
    """Refuse a diff written for another version of ``clean`` ⇒ recorded ``clean_size`` ≠ file size."""
    if (want := _meta(diff).get("clean_size")) is not None and int(want) != (have := clean.stat().st_size):
        raise ValueError(
            f"{clean.name}: diff expects {want} bytes, file has {have} ⇒ edited or interrupted refilter?"
        )


def _merge_hunks(hunks: list[Hunk], st: Lines) -> tuple[Lines, list[bytes]]:
    """Flagged lines of the ORIGINAL file once the clean-file lines ``st.line`` are dropped too ⇒ for `_unidiff`.

    Hunks speak in clean-file lines, so a newly dropped clean line ``j`` is either
    - a trimmed replacement (inside the ``+`` range of a hunk) ⇒ it just vanishes, the hunk keeps its ``-``
      lines (their reasons gain the new bits), or
    - a survivor between hunks ⇒ a new original line numbered ``j`` + net lines the earlier hunks removed;
      `_unidiff` fuses it with a neighbouring hunk when the original line numbers touch.
    Old lines carry the (already sanitised) text of the ``-`` lines; which ``-`` line a ``+`` replaced is not
    recorded and not needed ⇒ the first ``m`` lines of a hunk take its ``m`` surviving replacements in order.
    More replacements than removed lines (a head replacement) ⇒ joined onto the first removed line.
    A head-addition hunk (part files) is returned separately ⇒ `_unidiff(head_added=…)`; it does not shift
    the original line numbers.
    """
    head = [t for h in hunks if h.first < 0 for t in h.plus]
    hunks = [h for h in hunks if h.first >= 0]
    at, added = (np.array([getattr(h, f) for h in hunks], dtype=np.int64) for f in ("at", "added"))
    net = np.array([len(h.minus) for h in hunks], dtype=np.int64) - added
    k = np.searchsorted(np.r_[-1, at], st.line, side="right") - 1  # 1 + last hunk starting at/before the line
    inside = st.line < np.r_[-1, at + added][k]  # k = 0 is a sentinel ⇒ never inside
    gone, extra = (
        collections.defaultdict(set),
        collections.defaultdict(int),
    )  # dropped `+` rows, their reasons
    for p in np.flatnonzero(inside).tolist():
        gone[k[p] - 1].add(st.line[p].item() - at[k[p] - 1].item())
        extra[k[p] - 1] |= st.why[p].item() & _NOT_TRIM

    line, text, why, trim = [], [], [], {}
    for i, h in enumerate(hunks):
        plus = [t for j, t in enumerate(h.plus) if j not in gone[i]]
        # A head replacement may add lines (more `+` than `-`) ⇒ they ride on the first `-` line as
        # one multi-line trim entry (`_DiffWriter.hunk` writes it back per physical line).
        reps = [b"".join(plus)] if len(plus) > len(h.minus) > 0 else plus
        for j, t in enumerate(h.minus):
            line.append(h.first + j)
            text.append(t)
            why.append(((h.why & _NOT_TRIM) | extra[i]) | (Why.TRIM.value if j < len(reps) else 0))
            if j < len(reps):
                trim[h.first + j] = reps[j]
    free = np.flatnonzero(~inside)  # survivors dropped now
    shift = np.r_[0, np.cumsum(net)][np.searchsorted(at + added, st.line[free], side="right")]
    text += [st.text[p] for p in free.tolist()]
    order = np.argsort(line := np.r_[line, st.line[free] + shift].astype(np.int64), kind="stable")
    n = np.array([len(t) - (2 if t.endswith(b"\r\n") else t.endswith(b"\n")) for t in text], dtype=np.int64)
    merged = Lines(
        line=line[order],
        starts=np.zeros(order.size, dtype=np.int64),  # offsets are meaningless here ⇒ content length = ce - 0
        ce=n[order],
        stops=np.array([len(t) for t in text], dtype=np.int64)[order],
        why=np.r_[np.array(why, dtype=np.uint8), st.why[free]][order].astype(np.uint8),
        text=[text[i] for i in order.tolist()],
        ncols=st.ncols,
        lone_cr=0,
        n_lines=0,
        size=0,
        head=b"",
        bounds=np.empty(0, dtype=np.int64),
        first=np.empty(0, dtype=np.int64),
        trim=trim,
    )
    return merged, head


def _restore_stream(kept: Iterable[np.ndarray], diff: bytes) -> Iterator:
    """Sanitised original ⇒ chunks of the clean file (``kept``, any cuts) with the hunks of ``diff`` spliced in.

    A hunk boundary is "after the t-th LF" ⇒ blocks are only counted (LFs) and cut at boundaries ⇒ O(#hunks)
    Python work, memory O(block). Inconsistent hunks raise ``ValueError``.
    """
    events = collections.deque(
        itertools.chain.from_iterable(((h.at, h.minus), (h.at + h.added, None)) for h in _parse_diff(diff))
    )
    seen, emit = 0, True  # LFs before the current block; copy (True) or skip the replaced clean lines
    for blk in kept:
        lf = np.flatnonzero(blk == _LF)
        cur, end = 0, seen + lf.size
        while events and events[0][0] <= end:
            t, minus = events.popleft()
            if t < seen:
                raise ValueError("hunks out of order")
            o = lf[t - seen - 1].item() + 1 if t > seen else 0  # byte offset right after the t-th LF
            if emit:
                yield blk[cur:o]
            cur = o
            emit = minus is None
            yield from minus or ()
        if emit:
            yield blk[cur:]
        seen = end
    for t, minus in events:  # boundaries at EOF
        if t != seen:
            raise ValueError("hunk beyond end of file")
        yield from minus or ()


def _plain_name(clean: pathlib.Path) -> str:
    """Raw-looking name of a corrected file: ``@t.csv`` / ``240101_0000@i_1.txt`` ⇒ ``t.csv`` / ``i_1.txt``."""
    stem = clean.stem.split("@", 1)[-1] if "@" in clean.stem else clean.stem
    return f"{stem}{clean.suffix}"


def _undo_diff(clean: pathlib.Path) -> pathlib.Path:
    """Undo patch of ``clean`` ⇒ the unique ``*({clean name}).diff`` beside it, else the conventional name.

    The conventional fallback strips the ``@`` prefix to recover the original stem:
    ``@t.csv`` ⇒ ``t(@t.csv).diff``, matching :func:`diff_path` of the cleaner.
    """
    matches = sorted(clean.parent.glob(f"*({clean.name}).diff"))
    if len(matches) == 1:
        return matches[0]
    # A date prefix may precede the `@` (TCM names) ⇒ the probe part is the closest original stem.
    stem = clean.stem.split("@", 1)[-1]
    return clean.with_name(f"{stem}({clean.name}).diff")


def restore_csv(
    clean: str | os.PathLike, *, diff: str | os.PathLike | None = None, out: str | os.PathLike | None = None
) -> bytes | None:
    """Re-insert the removed lines of ``diff`` into ``clean`` ⇒ sanitised original.

    ``diff`` defaults to the unique ``*({clean name}).diff`` beside ``clean`` (the :func:`diff_path` the
    cleaner produced), else ``<clean>.diff``.
    Pure-Python twin of ``patch -R --binary`` for ``-U0`` hunks of this module. Returns the bytes, or ⇒ with
    ``out`` ⇒ streams them to that file block-wise (O(block) memory) and returns None.
    """
    clean = pathlib.Path(clean)
    diff = pathlib.Path(diff) if diff is not None else _undo_diff(clean)
    _check_pair(clean, patch := diff.read_bytes())
    chunks = _restore_stream(_file_blocks(clean), patch)
    if out is None:
        return b"".join(chunks)
    with pathlib.Path(out).open(mode="wb") as f:
        f.writelines(chunks)


def _block_probe(
    read: Callable, *, head: bytes, body: bytes, off: np.ndarray
) -> Callable[[int, int], object]:
    """``probe(lo, hi)`` ⇒ parse rows ``[lo, hi)`` of ``body`` (``off`` = row byte offsets) with the head."""
    return lambda lo, hi: read(io.BytesIO(head + body[off[lo] : off[hi]]))


def _trim_probe(
    read: Callable, *, head: bytes, trim: dict[int, bytes], idx: np.ndarray
) -> Callable[[int, int], object]:
    """``probe(lo, hi)`` ⇒ parse the trimmed lines ``idx[lo:hi]`` (line numbers, file order) with the head."""
    return lambda lo, hi: read(io.BytesIO(head + b"".join(trim[i] for i in idx[lo:hi].tolist())))


def _bisect(probe: Callable[[int, int], object], *, n: int) -> np.ndarray:
    """Positions in ``range(n)`` whose isolated parse raises ⇒ EAFP ⇒ only failing spans are split.

    Cost ≈ 1 parse of everything + ≈ 3·`_BLOCK` row-parses per bad row (bad rows in one block share it).
    """

    def rec(lo: int, hi: int) -> list[int]:
        try:
            probe(lo, hi)
        except _PARSE_ERRORS:
            return [lo] if hi - lo == 1 else [*rec(lo, mid := (lo + hi) // 2), *rec(mid, hi)]
        return []

    blocks = (rec(lo, min(lo + _BLOCK, n)) for lo in range(0, n, _BLOCK))  # global read at call ⇒ patchable
    return np.fromiter(itertools.chain.from_iterable(blocks), dtype=np.int64)


def _nth_free(flagged: np.ndarray, k: np.ndarray) -> np.ndarray:
    """The ``k``-th (0-based) non-negative integer absent from the ascending ``flagged`` ⇒ vectorised."""
    return k + np.searchsorted(flagged - np.arange(flagged.size), k, side="right")


def _locate(path: pathlib.Path, st: Lines, *, read: Callable, n_head: int, line_lo: int = 0) -> np.ndarray:
    """Line numbers of the surviving rows pandas rejects ⇒ survivors are joined and bisected block by block.

    Blocks entirely below *line_lo* are skipped ⇒ a streaming reader restricts the search to the
    failed chunk, so lines it already handed out are never re-flagged.
    """
    hits = []
    for k, chunks in enumerate(_splice_blocks(path, st, repl=lambda p: b"")):
        if st.first[k + 1] <= line_lo:
            continue
        body = b"".join(chunks)[len(st.head) if not k else 0 :]  # head lines are never flagged
        free = np.setdiff1d(
            np.arange(st.first[k] + (n_head if not k else 0), st.first[k + 1]), st.line, assume_unique=True
        )
        off = np.unique(np.r_[0, np.flatnonzero(np.frombuffer(body, dtype=np.uint8) == _LF) + 1, len(body)])
        assert off.size - 1 == free.size, (
            f"block {k}: {off.size - 1} survivor rows ≠ {free.size} line numbers"
        )
        probe = _block_probe(read, head=_probe_head(st.head), body=body, off=off)
        hits.append(free[_bisect(probe, n=free.size)])
    hit = np.concatenate([np.empty(0, dtype=np.int64), *hits])
    return hit[hit >= line_lo]  # a partly skipped block may re-report earlier lines


def _extract(path: pathlib.Path, st: Lines, lines: np.ndarray) -> tuple[np.ndarray, ...]:
    """Layout and bytes of surviving ``lines`` (ascending) ⇒ ``(starts, ce, stops, text)`` ⇒ one read per block."""
    blk = np.searchsorted(st.first, lines, side="right") - 1
    parts = []
    for b in np.unique(blk).tolist():
        b0, b1 = st.bounds[b].item(), st.bounds[b + 1].item()
        buf = np.fromfile(path, dtype=np.uint8, count=b1 - b0, offset=b0)
        lf = np.flatnonzero(buf == _LF)
        j = lines[blk == b] - st.first[b]
        s, e = np.r_[0, lf + 1][j], np.r_[lf, buf.size][j]  # start, LF index ⇒ buf.size when unterminated
        term = e < buf.size
        ce = e - (term & (e > s) & (buf[np.maximum(e - 1, 0)] == _CR))
        stop = e + term
        parts.append(
            (b0 + s, b0 + ce, b0 + stop, [buf[a:z].tobytes() for a, z in zip(s.tolist(), stop.tolist())])
        )
    starts, ce, stops, texts = zip(*parts)
    return (
        np.concatenate(starts),
        np.concatenate(ce),
        np.concatenate(stops),
        [*itertools.chain.from_iterable(texts)],
    )


def _flag_more(path: pathlib.Path, st: Lines, lines: np.ndarray, bits: int) -> Lines:
    """Add ``bits`` to data ``lines`` (ascending, unique) ⇒ new `Lines`.

    Lines already flagged (TRIM) gain the bits, lose TRIM and their replacement ⇒ plain drops. Surviving
    lines are cut out of the file (`_extract`) and merged in line order.
    """
    pos = np.searchsorted(st.line, lines)
    known = np.zeros(lines.size, dtype=bool)
    known[inb] = st.line[pos[inb := pos < st.line.size]] == lines[inb]
    st.why[pos[known]] = (st.why[pos[known]] | bits) & _NOT_TRIM
    for ln in lines[known].tolist():
        st.trim.pop(ln, None)
    if not (new := lines[~known]).size:
        return st
    starts, ce, stops, text = _extract(path, st, new)
    order = np.argsort(line := np.r_[st.line, new], kind="stable")
    merge = lambda old, add: np.r_[old, add][order]
    all_text = [*st.text, *text]
    return st._replace(
        line=line[order],
        starts=merge(st.starts, starts),
        ce=merge(st.ce, ce),
        stops=merge(st.stops, stops),
        why=merge(st.why, np.full(new.size, bits, dtype=np.uint8)),
        text=[all_text[i] for i in order.tolist()],
    )


def _slice_lines(st: Lines, line_lo: int, line_hi: int) -> Lines:
    """Sub-view of *st* for original lines ``[line_lo, line_hi)`` (flagged lines + trims inside)."""
    sel = (st.line >= line_lo) & (st.line < line_hi)
    trim = {ln: v for ln, v in st.trim.items() if line_lo <= ln < line_hi}
    if sel.all() and len(trim) == len(st.trim):
        return st
    return st._replace(
        line=st.line[sel],
        starts=st.starts[sel],
        ce=st.ce[sel],
        stops=st.stops[sel],
        why=st.why[sel],
        text=[t for t, keep in zip(st.text, sel.tolist()) if keep],
        trim=trim,
    )


def _file_range(path: pathlib.Path, start: int, stop: int) -> Iterator[np.ndarray]:
    """Raw bytes of ``[start, stop)`` in `_BLOCK_BYTES` chunks (O(block) memory)."""
    while start < stop:
        n = min(_BLOCK_BYTES, stop - start)
        yield np.fromfile(path, dtype=np.uint8, count=n, offset=start)
        start += n


def _splice_range(
    path: pathlib.Path, st: Lines, *, byte_lo: int, byte_hi: int, repl: Callable[[int], bytes]
) -> Iterator:
    """Raw bytes ``[byte_lo, byte_hi)`` with the flagged line at position ``p`` ⇒ ``repl(p)``.

    Flagged lines must lie fully inside the range (part boundaries are surviving line starts).
    """
    lo = int(np.searchsorted(st.starts, byte_lo))
    hi = int(np.searchsorted(st.starts, byte_hi))
    cur = byte_lo
    for p in range(lo, hi):
        s, e = int(st.starts[p]), int(st.stops[p])
        yield from _file_range(path, cur, s)
        yield repl(p)
        cur = e
    yield from _file_range(path, cur, byte_hi)


def _line_offset(path: pathlib.Path, st: Lines, line: int) -> int:
    """Absolute byte offset where original *line* starts (``st.size`` past the last line)."""
    if line >= st.n_lines:
        return st.size
    b = int(np.searchsorted(st.first, line, side="right")) - 1
    buf = np.fromfile(
        path, dtype=np.uint8, count=st.bounds[b + 1].item() - st.bounds[b].item(), offset=st.bounds[b].item()
    )
    lf = np.flatnonzero(buf == _LF)
    j = line - int(st.first[b])
    return int(st.bounds[b]) + (int(lf[j - 1]) + 1 if j else 0)


def _commit_parts(
    path: pathlib.Path,
    *,
    st: Lines,
    frame_for: Callable[[int, int], pd.DataFrame],
    row_line: np.ndarray,
    bounds: Sequence[int],
    n_head: int,
    name_for: Callable[[int, pd.DataFrame], pathlib.Path] | None,
    dest: pathlib.Path,
    diff: pathlib.Path,
    head: bytes | None = None,
) -> list[pathlib.Path]:
    """Write one clean file + undo patch per row range of the frame (one original file).

    ``frame_for(row_lo, row_hi)`` returns the rows of that range (whole part, or just its first
    row when only the naming needs a frame).  Each part file is a standalone CSV (same head, its
    own rows) and each diff restores that part's original segment (head + line range), so
    restoring all parts in order reproduces the original.  Part 1 is *dest*; later parts come
    from ``name_for(part_no, frame)`` or a ``.partN`` suffix of *dest*.  The original is removed
    only after every part verified.
    """
    n_head_off = _line_offset(path, st, n_head)
    head_clean = (
        head
        if head is not None  # `Fmt.head_lines` ⇒ every part starts with the replacement head
        else b"".join(
            _splice_range(
                path, st, byte_lo=0, byte_hi=n_head_off, repl=lambda p: st.trim.get(st.line[p].item(), b"")
            )
        )
    )
    orig_stem = path.stem if diff is None else diff.name.split("(", 1)[0]
    san = lambda p: _sanitised_line(st, p)  # noqa: E731
    dests: list[pathlib.Path] = []
    n_parts = len(bounds) - 1
    # Line ranges are contiguous over the data area: part 1 owns [head, next), each
    # later part starts at its first kept row, the last ends at EOF.  Flagged lines
    # between two parts belong to the earlier one.
    line_bounds = [n_head, *row_line[bounds[1:-1]], st.n_lines]
    for i in range(n_parts):
        row_lo, row_hi = bounds[i], bounds[i + 1]
        line_lo, line_hi = int(line_bounds[i]), int(line_bounds[i + 1])
        byte_lo, byte_hi = _line_offset(path, st, line_lo), _line_offset(path, st, line_hi)
        dest_p = (
            lower_ext(name_for(i + 1, frame_for(row_lo, row_hi)))
            if name_for
            else (dest if i == 0 else dest.with_name(f"{dest.stem}.part{i + 1}{dest.suffix}"))
        )
        diff_p = dest_p.with_name(f"{orig_stem}({dest_p.name}).diff")
        tmp_clean, tmp_diff = (p.with_name(f"{p.name}.tmp") for p in (dest_p, diff_p))
        st_p = _slice_lines(st, line_lo, line_hi)
        removed, trimmed = int(st_p.line.size) - len(st_p.trim), len(st_p.trim)
        replaced = _replaced(st_p)
        owns_head = head is not None and i == 0  # part 1's diff carries the head-replacement hunk
        if owns_head:
            removed += len(_head_lines_of(st.head))
            trimmed += len(_head_lines_of(head_clean))
            replaced += _head_bad_bytes(st.head)
        meta = {
            "tool": "csv_io.clean",
            "part": f"{i + 1}/{n_parts}",
            "restore": f'patch -R --binary -o "{path.name}" "{dest_p.name}" -i "{diff_p.name}"',
            "orig_size": (len(st.head) if owns_head else len(head_clean)) + byte_hi - byte_lo,
            "clean_size": len(head_clean)
            + byte_hi
            - byte_lo
            - sum(map(len, st_p.text))
            + sum(map(len, st_p.trim.values())),
            "lines": line_hi - line_lo,
            "removed": removed,
            "trimmed": trimmed,
            "bytes_replaced": replaced,
        }
        head_added = (
            _head_lines_of(head_clean)
            if i and head_clean.endswith(b"\n")  # later parts: restore drops their own head
            else ()
        )
        tmp_diff.write_bytes(
            _unidiff(
                st_p,
                name=path.name,
                meta=meta,
                # part 1 keeps absolute numbering (its head hunk included); later parts re-base on
                # their own head, whose clean line count may differ from the source `n_head`
                line_offset=line_lo - n_head if i == 0 else line_lo - len(_head_lines_of(head_clean)),
                head_added=head_added,
                head_repl=(
                    ([_sanitised_head_line(ln) for ln in _head_lines_of(st.head)], _head_lines_of(head_clean))
                    if owns_head
                    else None
                ),
            )
        )
        with tmp_clean.open(mode="wb") as f:
            f.write(head_clean)
            f.writelines(
                _splice_range(
                    path,
                    st,
                    byte_lo=byte_lo,
                    byte_hi=byte_hi,
                    repl=lambda p: st_p.trim.get(st.line[p].item(), b""),
                )
            )
        try:
            verified = _same_bytes(
                _restore_stream(_file_blocks(tmp_clean), tmp_diff.read_bytes()),
                itertools.chain(
                    # part 1 owns the head; later parts' restore drops their own head again
                    (
                        [_sanitised_head(st.head)]
                        if head is not None
                        else _splice_range(path, st, byte_lo=0, byte_hi=n_head_off, repl=san)
                    )
                    if i == 0
                    else (),
                    _splice_range(path, st, byte_lo=byte_lo, byte_hi=byte_hi, repl=san),
                ),
            )
        except (IndexError, ValueError, RuntimeError):
            verified = False
        if not verified:
            qdir = path.parent / "quarantine"
            qdir.mkdir(exist_ok=True)
            for p in (tmp_clean, tmp_diff):
                os.replace(p, dst=qdir / p.name)
            raise RuntimeError(f"round-trip mismatch ⇒ kept {path.name}, temp outputs moved to {qdir}")
        # diff first ⇒ a crash in between leaves the original ⇒ rerun is idempotent
        os.replace(tmp_diff, dst=diff_p)
        os.replace(tmp_clean, dst=dest_p)
        dests.append(dest_p)
    path.unlink()
    lf.log(
        logging.WARNING if st.line.size else logging.INFO,
        "{}: split into {} parts ({})",
        path.name,
        n_parts,
        ", ".join(d.name for d in dests),
    )
    return dests


def _drop_ranges(
    path: pathlib.Path,
    st: Lines,
    df: pd.DataFrame,
    row_line: np.ndarray,
    ranges: Sequence[tuple[int, int]],
    *,
    n_head: int,
) -> tuple[Lines, pd.DataFrame, np.ndarray]:
    """Flag ``ranges`` of *df* rows as dropped (``Why.VALID``) ⇒ they land in the undo diff."""
    bad = np.zeros(df.shape[0], dtype=bool)
    for lo, hi in ranges:
        bad[max(0, int(lo)) : min(df.shape[0], int(hi))] = True
    if not bad.any():
        return st, df, row_line
    kept = st.line[((st.why & Why.TRIM.value) == 0) & (st.line >= n_head)]
    lines = _nth_free(kept, np.flatnonzero(bad) + n_head)
    lf.warning(
        "{}: {} edge row(s) outside the consensus span ⇒ dropped to the undo diff",
        path.name,
        int(bad.sum()),
    )
    return _flag_more(path, st, lines, Why.VALID.value), df[~bad], row_line[~bad]


def _validated(df: pd.DataFrame, validate: Callable | None) -> pd.DataFrame:
    """Apply the ``validate`` mask ⇒ drop rejected rows in memory (the caller decides about committing)."""
    if validate is None:
        return df
    good = np.asarray(validate(df), dtype=bool)
    assert good.size == df.shape[0], f"validate returned {good.size} flags for {df.shape[0]} rows"
    if not good.all():
        lf.warning("validate rejected {} row(s) ⇒ dropped in memory", int((~good).sum()))
        return df[good]
    return df


def _survivors(st: Lines, n_head: int) -> np.ndarray:
    """Parseable data lines of *st* ⇒ ascending: not flagged, head excluded."""
    kept = np.setdiff1d(np.arange(st.n_lines, dtype=np.int64), st.line, assume_unique=True)
    return kept[kept >= n_head]


def _skip_rows(st: Lines, *, n_skip: int, header: int | None, n_head: int, upto: int) -> list[int]:
    """`skiprows` to (re)start the parse at line *upto* ⇒ head area + every earlier line but the header."""
    header_line = n_head - 1 if header is not None else None
    early = [*range(n_skip)] + [ln for ln in range(n_skip, upto) if ln != header_line]
    return [*early, *st.line[st.line >= upto].tolist()]


class _Stage:
    """Lazy commit staging of one clean file + undo diff ⇒ nothing written before the first hunk.

    The clean file is a function of the final `Lines`: source bytes are spliced as the parse
    frontier advances (flagged lines replaced by their trim or dropped) and hunks are appended in
    file order (`_DiffWriter`).  A run touching the frontier is held back ⇒ a later flag may
    still extend it ⇒ the staged diff stays byte-identical to `_unidiff`.  `finish` applies the
    `_commit`/`_publish` contracts: no hunk ⇒ rename only; a flagged suffix with nothing written
    ⇒ truncate + rename (0 bytes of data); otherwise the verified rewrite.
    """

    def __init__(
        self,
        path: pathlib.Path,
        *,
        dest: pathlib.Path,
        diff: pathlib.Path,
        zero_diff: bool,
        head: bytes | None = None,
    ):
        self.path, self.dest, self.diff, self.zero_diff = path, dest, diff, zero_diff
        self._head = head  # replacement head bytes (≠ source head) ⇒ no rename/truncate fast path
        self._writer: _DiffWriter | None = None
        self._clean_f: typing.BinaryIO | None = None
        self._clean_p: pathlib.Path | None = None
        self._written = 0  # source line staged up to
        self._block: tuple[int, np.ndarray] | None = None  # (scan block index, its LF offsets)

    def _offset(self, st: Lines, line: int) -> int:
        """Byte offset of *line* ⇒ `_line_offset` with the last block cached (the frontier moves in order)."""
        if line >= st.n_lines:
            return st.size
        b = int(np.searchsorted(st.first, line, side="right")) - 1
        if self._block is None or self._block[0] != b:
            buf = np.fromfile(
                self.path,
                dtype=np.uint8,
                count=int(st.bounds[b + 1] - st.bounds[b]),
                offset=int(st.bounds[b]),
            )
            self._block = (b, np.flatnonzero(buf == _LF))
        j = line - int(st.first[b])
        return int(st.bounds[b]) + (int(self._block[1][j - 1]) + 1 if j else 0)

    def advance(self, st: Lines, line_hi: int, *, final: bool = False) -> None:
        """Stage source lines and hunks below *line_hi* ⇒ a run touching it waits unless *final*."""
        if not (st.line.size and st.line[0] < line_hi):
            return
        up_to = line_hi
        if not final:
            p = int(np.searchsorted(st.line, line_hi)) - 1
            if p >= 0 and st.line[p] == line_hi - 1:  # run touching the frontier ⇒ hold it whole
                while p and st.line[p - 1] == st.line[p] - 1:
                    p -= 1
                up_to = int(st.line[p])
        if self._writer is None:
            if not np.searchsorted(st.line, up_to):
                return  # no complete hunk yet ⇒ rename/truncate stays possible
            self._open()
        self._write(st, up_to)

    def _open(self) -> None:
        fd, clean = tempfile.mkstemp(dir=self.path.parent, prefix=f"{self.dest.name}.", suffix=".clean.tmp")
        self._clean_f, self._clean_p = os.fdopen(fd, "wb"), pathlib.Path(clean)
        self._writer = _DiffWriter(name=self.path.name, meta={})

    def _write(self, st: Lines, up_to: int) -> None:
        """Splice source ``[written, up_to)`` into the clean temp and append its hunks."""
        if self._written == 0 and self._head is not None:  # replacement head precedes every data line
            self._clean_f.write(self._head)
            src = _head_lines_of(st.head)
            self._writer.hunk(
                0,
                Why.HEAD.value,
                [(_sanitised_head_line(ln), False) for ln in src],
                _head_lines_of(self._head),
            )
            self._written = min(len(src), up_to)
            if self._written >= up_to:
                return
        p0, p1 = np.searchsorted(st.line, [self._written, up_to]).tolist()
        byte_lo, byte_hi = (self._offset(st, ln) for ln in (self._written, up_to))
        self._clean_f.writelines(
            _splice_range(
                self.path,
                st,
                byte_lo=byte_lo,
                byte_hi=byte_hi,
                repl=lambda p: st.trim.get(st.line[p].item(), b""),
            )
        )
        if p1 > p0:
            for run in np.split(np.arange(p0, p1), np.flatnonzero(np.ediff1d(st.line[p0:p1]) > 1) + 1):
                ln = st.line[run].tolist()
                self._writer.hunk(
                    ln[0],
                    int(np.bitwise_or.reduce(st.why[run])),
                    [(_sanitised_line(st, p), bool(st.stops[p] == st.ce[p])) for p in run.tolist()],
                    [st.trim[x] for x in ln if x in st.trim],
                )
        self._written = up_to

    def _meta(self, st: Lines) -> dict[str, object]:
        """Provenance of the diff ⇒ final totals (stream mode learns VALID lines late)."""
        src_head, clean_head = (st.head, self._head) if self._head is not None else (b"", b"")
        return {
            "tool": "csv_io.clean",
            "restore": f'patch -R --binary -o "{self.path.name}" "{self.dest.name}" -i "{self.diff.name}"',
            "orig_size": st.size,
            "clean_size": st.size
            - len(src_head)
            + len(clean_head)
            - sum(map(len, st.text))
            + sum(map(len, st.trim.values())),
            "lines": st.n_lines,
            "removed": int(st.line.size) - len(st.trim) + len(_head_lines_of(src_head)),
            "trimmed": len(st.trim) + len(_head_lines_of(clean_head)),
            "bytes_replaced": _replaced(st) + _head_bad_bytes(src_head),
        }

    def _verified(self, kept: Iterable[np.ndarray], diff: bytes, st: Lines) -> bool:
        """Round trip ⇒ restore(kept, diff) must reproduce the sanitised original (block-wise)."""
        try:
            reference = (
                itertools.chain(
                    [_sanitised_head(st.head)],
                    _splice_range(
                        self.path,
                        st,
                        byte_lo=len(st.head),
                        byte_hi=st.size,
                        repl=_sanitised(st).__getitem__,
                    ),
                )
                if self._head
                is not None  # the diff's head hunk restores the head sanitised, like flagged lines
                else _splice(self.path, st, repl=_sanitised(st).__getitem__)
            )
            return _same_bytes(_restore_stream(kept, diff), reference)
        except (IndexError, ValueError, RuntimeError):  # malformed diff (hunk beyond EOF, short hunk)
            return False

    def _quarantine(self, diff: bytes | None = None) -> None:
        qdir = self.path.parent / "quarantine"
        qdir.mkdir(exist_ok=True)
        if self._clean_p is not None and self._clean_p.exists():
            os.replace(self._clean_p, dst=qdir / self._clean_p.name)
        if diff is not None:
            (qdir / f"{self.diff.name}.tmp").write_bytes(diff)
        raise RuntimeError(f"round-trip mismatch ⇒ kept {self.path.name}, temp outputs moved to {qdir}")

    def finish(self, st: Lines) -> str:
        """Publish the commit ⇒ "renamed" | "truncated" | "rewritten"."""
        with _dest_lock(self.dest):
            if not self.path.exists() and self.dest.exists():  # a concurrent worker committed first
                lf.debug("{}: committed concurrently ⇒ staging dropped", self.path.name)
                self.abort()
                return "renamed"
            return self._finish(st)

    def _finish(self, st: Lines) -> str:
        lines = st.line.tolist()
        in_place = (
            bool(lines)
            and not st.trim
            and lines[0] > 0
            and lines[-1] == st.n_lines - 1
            and (len(lines) == lines[-1] - lines[0] + 1)
        )
        if lines and self._writer is None and in_place and self._head is None:
            return self._truncate(st)  # survivors = prefix ⇒ no data written (a replaced head rewrites)
        self.advance(st, st.n_lines, final=True)
        if self._writer is not None:
            return self._rewrite(st)
        if self._head is not None:  # head-only change ⇒ no flagged line ever staged it
            self._open()
            self._write(st, st.n_lines)
            return self._rewrite(st)
        self.diff.unlink(missing_ok=True)  # stale undo-patch would mislead
        os.replace(self.path, dst=self.dest)
        if self.zero_diff:  # archive flat members need a marker even when unchanged
            self.diff.write_bytes(b"")
        return "renamed"

    def _truncate(self, st: Lines) -> str:
        """Tail damage only ⇒ cut the file in place + rename ⇒ 0 bytes of data written."""
        cut = int(st.starts[0])
        diff = _unidiff(st, name=self.path.name, meta=self._meta(st))
        if not self._verified(_prefix(_read_blocks(self.path, st.bounds), cut), diff, st):
            self._quarantine(diff)
        self.diff.write_bytes(diff)  # before the truncate ⇒ a crash leaves the original ⇒ rerun idempotent
        os.truncate(self.path, length=cut)
        os.replace(self.path, dst=self.dest)
        return "truncated"

    def _rewrite(self, st: Lines) -> str:
        """The staged clean file ⇒ verify the round trip ⇒ replace the pair."""
        self._clean_f.close()
        diff = self._writer.bytes(self._meta(st))
        if not self._verified(_file_blocks(self._clean_p), diff, st):
            self._quarantine(diff)
        self.diff.write_bytes(diff)  # diff first ⇒ a crash in between leaves the original
        os.replace(self._clean_p, dst=self.dest)
        self.path.unlink()
        return "rewritten"

    def abort(self) -> None:
        """Drop the staging ⇒ the original stays (idempotent rerun)."""
        if self._clean_f is not None and not self._clean_f.closed:
            self._clean_f.close()
        if self._clean_p is not None:
            self._clean_p.unlink(missing_ok=True)


def _clean_stream(
    path: pathlib.Path,
    *,
    fmt: Fmt,
    read_kwargs: dict,
    dest: pathlib.Path,
    drop_at: Callable[[pd.DataFrame], Sequence[tuple[int, int]]] | None,
    chunksize: int,
    validate: Callable | None = None,
    diff: pathlib.Path | None = None,
    zero_diff: bool = False,
    split_at: Callable[[pd.DataFrame], Sequence[int]] | None = None,
    name_for: Callable[[int, pd.DataFrame], pathlib.Path] | None = None,
    time_of: Callable[[pd.DataFrame], np.ndarray | None] | None = None,
    split_time: Callable[[np.ndarray], Sequence[int]] | None = None,
) -> Iterator[pd.DataFrame]:
    """Chunked twin of `_clean` ⇒ parsed chunks, committed once.

    The frame is never held whole ⇒ memory is bounded by ``chunksize`` (plus the time column when
    parts are decided).  `drop_at` sees only a ``_STREAM_EDGE_ROWS`` buffer at each edge: ranges
    must touch the frame edge (the `time_corr.edge_drops` policy) and are anchored to the file edge
    they touch ⇒ the head decision is made once the buffer is full, the tail one at EOF.
    ``validate`` runs per chunk (row-wise masks only).  Trimmed rows are interleaved by line
    position; a pandas rejection restarts the read at the failed chunk ⇒ already yielded rows stay
    valid.  ``split_at``/``name_for`` need ``time_of`` (frame ⇒ time column) and ``split_time``
    (time column ⇒ part boundaries): boundaries are decided at EOF and the parts are then written
    from the source (`_commit_parts`).  The commit is finished when the generator is exhausted;
    closing it early commits from the scan instead.
    """
    assert drop_at is None or chunksize, "streaming needs a chunk size"
    assert split_time is None or time_of is not None, "streamed parts need time_of with split_time"
    header = read_kwargs.get("header", 0)
    n_skip = fmt.n_head if header is None else max(fmt.n_head - 1, 0)
    read_kwargs = {k: v for k, v in read_kwargs.items() if k not in ("chunksize", "iterator")}
    defaults = {"header": header, "skiprows": n_skip, "quoting": csv.QUOTE_NONE}
    if "delimiter" not in read_kwargs:  # pandas refuses sep + delimiter together
        defaults["sep"] = fmt.sep
    read = functools.partial(pd.read_csv, **(defaults | read_kwargs))
    read_buf = functools.partial(
        read,
        **(
            {}
            if "encoding_errors" in read_kwargs
            else {"encoding_errors": "replace" if fmt.ascii_only else "strict"}
        ),
    )
    read_only = path.name.startswith(PREFIX) or path == dest  # an existing @ is never rewritten
    if read_only:  # fast path: no scan, no write
        try:
            yield from read(path, chunksize=chunksize)
            return
        except _PARSE_ERRORS:
            lf.warning(
                "{}: corrected file has rejected rows ⇒ dropping them in memory (file untouched)", path.name
            )
    try:
        size = os.path.getsize(path)
    except FileNotFoundError:  # EAFP ⇒ original gone ⇒ already cleaned ⇒ trust the @-copy
        lf.info("{}: no original ⇒ reading {}", path.name, dest.name)
        yield from read(dest, chunksize=chunksize)
        return
    st = _collect(_source(path, size=size, need_lf=fmt.n_head), fmt=fmt, size=size)
    head_repl = _clean_head(st, fmt) if not read_only else None  # an existing @ is never rewritten
    if fmt.row is not None:  # junk after a valid row ⇒ keep the row, cut the junk
        st.trim.update(_salvage(st, fmt=fmt))
        st.why[np.searchsorted(st.line, np.fromiter(st.trim, dtype=np.int64))] |= Why.TRIM.value
    census = lambda: {m.name.lower(): n.item() for m in Why if (n := np.count_nonzero(st.why & m.value))}
    lf.debug(
        "{}: size={} lines={} blocks={} ncols={} lone_cr={} flagged={}",
        path.name,
        size,
        st.n_lines,
        st.bounds.size - 1,
        st.ncols,
        st.lone_cr,
        census(),
    )
    if st.n_lines <= fmt.n_head:  # empty or header-only file ⇒ nothing to parse
        try:
            df = read(io.BytesIO(_probe_head(st.head)))  # keep the header's column names
        except (*_PARSE_ERRORS, NotImplementedError):  # pandas internals on odd headers
            df = pd.DataFrame()
        _Stage(
            path, dest=dest, diff=diff or diff_path(path, dest), zero_diff=zero_diff, head=head_repl
        ).finish(st)
        yield df
        return
    if st.lone_cr or not fmt.ascii_only:
        lf.debug("{}: lone CR or non-ASCII allowed ⇒ parsing survivor text", path.name)

    # trimmed lines ⇒ second, small parse (as in `_clean`); rejected ones fall back to a plain drop
    idx, df_t = np.empty(0, dtype=np.int64), None
    while st.trim:
        idx = np.fromiter(sorted(st.trim), dtype=np.int64)
        probe = _trim_probe(read_buf, head=_probe_head(st.head), trim=st.trim, idx=idx)
        try:
            df_t = probe(0, idx.size)
        except _PARSE_ERRORS:
            if not (hit := _bisect(probe, n=idx.size)).size:
                raise
            st = _flag_more(path, st, idx[hit], 0)  # TRIM cleared, replacement dropped ⇒ still flagged
            lf.warning(
                "{}: pandas rejected {} trimmed row(s), first at line {}",
                path.name,
                hit.size,
                idx[hit[0]] + 1,
            )
        else:
            if df_t.shape[0] == idx.size:
                break
            # Row accounting drifted (pandas counted a lone CR as a break somewhere) ⇒ trims are
            # optional salvage: drop them into the diff instead of killing the whole clean.
            lf.warning(
                "{}: trimmed probe returned {} rows for {} lines ⇒ trims dropped",
                path.name,
                df_t.shape[0],
                idx.size,
            )
            st = _flag_more(path, st, idx, 0)  # TRIM cleared, replacements dropped ⇒ plain drops
            df_t = None
            break
    if df_t is not None:
        assert df_t.shape[0] == idx.size, f"pandas rows {df_t.shape[0]} ≠ trimmed lines {idx.size}"
        if (ic := read_kwargs.get("index_col")) is None or ic is False:  # `0 == False` ⇒ identity checks
            df_t = df_t.reset_index(drop=True)
    if not st.trim:  # every trim was rejected ⇒ plain drops, nothing to interleave
        idx, df_t = np.empty(0, dtype=np.int64), None
    positional = (ic := read_kwargs.get("index_col")) is None or ic is False  # `0 == False` ⇒ identity checks
    reset = (lambda d: d.reset_index(drop=True)) if positional else (lambda d: d)
    marks = [time.perf_counter()]

    basis, pos = _survivors(st, fmt.n_head), 0
    dropped: np.ndarray | None = None  # non-TRIM flagged data lines ⇒ trim slots, cached per `st` version

    def _merged() -> Iterator[tuple[pd.DataFrame, np.ndarray, int]]:
        """Merged rows in file order ⇒ (chunk, line of each row, frontier line)."""
        nonlocal st, basis, pos, dropped
        row0 = 0  # merged rows emitted
        staged: pathlib.Path | None = None  # survivor text for the buffered read modes
        try:
            while True:  # one reader per attempt; a rejection flags rows and retries the unread part
                retry, reader = True, None
                try:
                    if st.lone_cr or not fmt.ascii_only:  # pandas counts lines differently / strict decode
                        staged = staged or _staged_survivors(path, st)
                        skip = [*range(n_skip), *range(fmt.n_head, fmt.n_head + pos)]
                        reader = read(staged, skiprows=skip, chunksize=chunksize)
                    else:
                        upto = int(basis[pos]) if pos < basis.size else st.n_lines
                        skip = _skip_rows(st, n_skip=n_skip, header=header, n_head=fmt.n_head, upto=upto)
                        reader = read_buf(path, skiprows=skip, chunksize=chunksize)
                    for df in reader:
                        k = len(df)
                        lines = basis[pos : pos + k]
                        pos += k
                        hi = int(basis[pos]) if pos < basis.size else st.n_lines
                        if dropped is None:
                            dropped = st.line[((st.why & Why.TRIM.value) == 0) & (st.line >= fmt.n_head)]
                        at = idx - fmt.n_head - np.searchsorted(dropped, idx)  # merged slot of each trim
                        s, e = np.searchsorted(at, [row0, row0 + k]).tolist()
                        while (e2 := int(np.searchsorted(at, row0 + k + (e - s)))) > e:
                            e = e2  # trims inside the merged span extend it ⇒ fixed point
                        m = e - s
                        if m:  # interleave this chunk's trimmed replacements (same order as `_clean`)
                            local = at[s:e] - row0
                            order = np.empty(k + m, dtype=np.int64)
                            is_trim = np.zeros(k + m, dtype=bool)
                            order[local], is_trim[local] = k + np.arange(m), True
                            order[~is_trim] = np.arange(k)
                            mlines = np.empty(k + m, dtype=np.int64)
                            mlines[local], mlines[~is_trim] = idx[s:e], lines
                            part = pd.concat([df, df_t.iloc[s:e]])
                            yield part.iloc[order], mlines, hi
                        else:
                            yield df, lines, hi
                        row0 += k + m
                except _PARSE_ERRORS:
                    lo = int(basis[pos]) if pos < basis.size else st.n_lines
                    if not (hit := _locate(path, st, read=read_buf, n_head=fmt.n_head, line_lo=lo)).size:
                        raise  # not attributable to rows (header, kwargs) ⇒ surface pandas' own message
                    st = _flag_more(path, st, hit, Why.PARSE.value)
                    lf.warning(
                        "{}: pandas rejected {} row(s), first at line {}", path.name, hit.size, hit[0] + 1
                    )
                    basis, dropped = _survivors(st, fmt.n_head), None
                    pos = int(np.searchsorted(basis, lo))
                    if staged is not None:  # survivor text changed ⇒ rebuild
                        staged.unlink(missing_ok=True)
                        staged = None
                else:
                    retry = False  # the reader was exhausted ⇒ the unread part parsed
                finally:
                    if reader is not None:
                        reader.close()
                if not retry:
                    break
            if idx.size:  # trimmed rows after the last survivor
                dropped = dropped if dropped is not None else np.empty(0, dtype=np.int64)
                at = idx - fmt.n_head - np.searchsorted(dropped, idx)
                if (rest := np.flatnonzero(at >= row0)).size:
                    yield df_t.iloc[rest], idx[rest], st.n_lines
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)

    stage = _Stage(path, dest=dest, diff=diff or diff_path(path, dest), zero_diff=zero_diff, head=head_repl)
    edge = _STREAM_EDGE_ROWS
    hold = edge if drop_at is not None else 0  # rows kept back for the edge decisions
    held: list[tuple[pd.DataFrame, np.ndarray]] = []
    held_rows = 0
    head_done = drop_at is None
    n_rows = 0
    times: list[np.ndarray] = []  # time column of every yielded row ⇒ parts decided at EOF
    no_time = False

    def _track(chunk: pd.DataFrame) -> pd.DataFrame:
        """Count a chunk and remember its time column for the parts decision."""
        nonlocal n_rows, no_time
        n_rows += len(chunk)
        if split_time is not None:
            if (t := time_of(chunk)) is None:
                no_time = True
            else:
                times.append(np.asarray(t, dtype=np.int64))
        return chunk

    def _decide(
        frame: pd.DataFrame, lines: np.ndarray, *, head: bool, tail: bool
    ) -> tuple[pd.DataFrame, np.ndarray]:
        """Apply `drop_at` to an edge buffer ⇒ kept (frame, lines); every dropped row is flagged."""
        nonlocal st, idx, df_t, dropped
        keep = np.ones(len(frame), dtype=bool)
        for lo, hi in drop_at(frame) if drop_at is not None else ():
            lo, hi = max(0, int(lo)), min(len(frame), int(hi))
            if head and lo <= 0:
                keep[:hi] = False
            elif tail and hi >= len(frame):
                keep[lo:] = False
            else:
                lf.warning("{}: stream drop_at range {} touches no file edge ⇒ ignored", path.name, (lo, hi))
        if not keep.all():
            gone = lines[~keep]
            st, dropped = _flag_more(path, st, gone, Why.VALID.value), None
            if idx.size and (hit := np.isin(idx, gone)).any():  # a dropped line was a trim
                idx, df_t = idx[~hit], df_t[~hit] if df_t is not None else df_t
        return frame[keep], lines[keep]

    def _pop_rows(n: int) -> tuple[pd.DataFrame, np.ndarray]:
        """Take the first *n* held rows ⇒ (frame, lines); the rest stays held."""
        nonlocal held_rows
        parts: list[tuple[pd.DataFrame, np.ndarray]] = []
        left = n
        while left:
            d, ln = held[0]
            if len(d) <= left:
                parts.append(held.pop(0))
                left -= len(d)
                continue
            parts.append((d.iloc[:left], ln[:left]))
            held[0] = (d.iloc[left:], ln[left:])
            left = 0
        held_rows -= n
        return (
            pd.concat([d for d, _ in parts], ignore_index=positional),
            np.concatenate([ln for _, ln in parts]),
        )

    def _row_line() -> np.ndarray:
        """Original line of every final row ⇒ survivor lines with the trimmed rows in their slots."""
        kept = np.setdiff1d(np.arange(st.n_lines, dtype=np.int64), st.line, assume_unique=True)
        base = kept[kept >= fmt.n_head]
        if not idx.size:
            return base
        dropped_now = st.line[((st.why & Why.TRIM.value) == 0) & (st.line >= fmt.n_head)]
        at = idx - fmt.n_head - np.searchsorted(dropped_now, idx)  # merged slot of each trim
        order = np.empty(base.size + idx.size, dtype=np.int64)
        is_trim = np.zeros(order.size, dtype=bool)
        order[at], is_trim[at] = base.size + np.arange(idx.size), True
        order[~is_trim] = np.arange(base.size)
        return np.r_[base, idx][order]

    def _first_row(line: int) -> pd.DataFrame:
        """One-row frame of the original line *line* ⇒ what `name_for` reads the part name from."""
        text = st.trim.get(line)
        if text is None:
            text = _extract(path, st, np.array([line], dtype=np.int64))[3][0]
        return read(io.BytesIO(_probe_head(st.head) + text))

    try:
        for df, lines, hi in _merged():
            if validate is not None:  # per chunk: row-wise masks keep their meaning, frame-wide checks do not
                good = np.asarray(validate(df), dtype=bool)
                assert good.size == len(df), f"validate returned {good.size} flags for {len(df)} rows"
                if not good.all():
                    lf.warning("validate rejected {} row(s) ⇒ dropped", int((~good).sum()))
                    st = _flag_more(path, st, lines[~good], Why.VALID.value)
                    df, lines = df[good], lines[good]
            held.append((df, lines))
            held_rows += len(df)
            if not head_done and held_rows > edge:  # head buffer full ⇒ decide before staging anything
                head_done = True
                frame, all_lines = _pop_rows(edge)
                kept, kept_lines = _decide(frame, all_lines, head=True, tail=False)
                if len(kept):  # still held ⇒ the tail decision sees the file end
                    held.insert(0, (kept, kept_lines))
                    held_rows += len(kept)
            while held and held_rows - len(held[0][0]) >= hold:  # release all but the tail hold
                d, _ = held.pop(0)
                held_rows -= len(d)
                yield _track(reset(d))
            if head_done:
                stage.advance(st, min(hi, held[0][1][0]) if held else hi)
        if held:  # EOF: the tail hold (and the head too when the file is smaller than one buffer)
            frame = pd.concat([d for d, _ in held], ignore_index=positional)
            all_lines = np.concatenate([ln for _, ln in held])
            yield _track(reset(_decide(frame, all_lines, head=not head_done, tail=True)[0]))
        t_all = np.concatenate([np.empty(0, dtype=np.int64), *times])
        bounds = [0]
        if split_time is not None and not no_time and t_all.size:
            bounds += [*filter(None, sorted(split_time(t_all))), t_all.size]
        if len(bounds) > 2:  # parts: the staged single file is useless, each part is written from the source
            stage.abort()
            row_line = _row_line()
            with _dest_lock(dest):
                _commit_parts(
                    path,
                    st=st,
                    frame_for=lambda lo, hi: _first_row(int(row_line[lo])),
                    row_line=row_line,
                    bounds=bounds,
                    n_head=fmt.n_head,
                    name_for=name_for,
                    dest=dest,
                    diff=diff or diff_path(path, dest),
                    head=head_repl,
                )
            mode = "parts"
        elif read_only:  # an existing @ is never rewritten ⇒ repairs stay in memory
            lf.warning(
                "{}: {} invalid row(s) dropped in memory; file left untouched (delete it to re-clean)",
                path.name,
                int(st.line.size),
            )
            return
        else:
            mode = stage.finish(st)
    except GeneratorExit:  # consumer stopped early (past_end, cancel) ⇒ commit what the scan proves
        try:
            stage.finish(st)  # no parse of the remainder: unparsed rejections surface on later reads
        except Exception:  # noqa: BLE001 - a failed commit must not mask the close
            lf.exception("{}: commit on early close failed", path.name)
        raise
    finally:
        stage.abort()  # after a successful finish a no-op; after a crash the staging is dropped

    marks.append(time.perf_counter())
    lf.log(
        logging.WARNING if st.line.size or head_repl is not None else logging.INFO,
        "{}: {} rows={} dropped={} trimmed={} why={} t={:.3f} s",
        path.name,
        mode,
        n_rows,
        int(st.line.size) - len(st.trim) + (len(_head_lines_of(st.head)) if head_repl is not None else 0),
        len(st.trim) + (len(_head_lines_of(head_repl)) if head_repl is not None else 0),
        census(),
        marks[-1] - marks[0],
    )


def _sweep_stale_staged(path: pathlib.Path) -> None:
    """Delete ``*.parse.tmp`` orphans of *path* left by dead sessions (mtime before this process).

    A staged file whose cleanup ``finally`` never ran (process/thread killed mid-load) would
    otherwise litter the data directory forever. Files created by this process are never touched
    (concurrent loads of the same source stay safe); a file still locked by another process is
    skipped. Best-effort ⇒ every failure is ignored.
    """
    prefix = f"{path.name}."
    for stale in path.parent.iterdir():
        if not (stale.name.startswith(prefix) and stale.name.endswith(".parse.tmp")):
            continue
        try:
            if stale.stat().st_mtime < _PROCESS_START:
                stale.unlink()
        except OSError:
            pass


def _staged_survivors(path: pathlib.Path, st: Lines) -> pathlib.Path:
    """Survivor text of *st* in a uniquely named temp file beside it ⇒ the caller deletes it.

    The unique name matters: concurrent loads of one file (plot page + pipeline) must never
    share a temp path, or their writes and cleanups collide on Windows.
    """
    _sweep_stale_staged(path)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".parse.tmp")
    tmp = pathlib.Path(name)
    try:
        with os.fdopen(fd, "wb") as f:
            # the staged head is skipped by line count ⇒ neutralise its lone CRs (see `_probe_head`)
            f.write(_probe_head(st.head))
            f.writelines(_splice_range(path, st, byte_lo=len(st.head), byte_hi=st.size, repl=lambda p: b""))
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return tmp


def _parse_survivors(path: pathlib.Path, st: Lines, *, read: Callable) -> pd.DataFrame:
    """Buffered fallback ⇒ stream the survivors to a temp file ⇒ parse that (lone CR, non-ASCII ``allowed``)."""
    tmp = _staged_survivors(path, st)
    try:
        return read(tmp)
    finally:
        tmp.unlink(missing_ok=True)


def _read_survivors(
    path: pathlib.Path, st: Lines, *, fmt: Fmt, read: Callable, read_buf: Callable, n_skip: int
) -> tuple[pd.DataFrame, Lines]:
    """Parse the lines nobody flagged ⇒ frame + the (possibly extended) `Lines`.

    One round, then one round per pandas-rejection batch ⇒ each round flags at least one new line.
    pandas counts lines like `scan` (blank lines included) unless a lone CR splits one ⇒ then buffer;
    it decodes skipped lines too ⇒ junk bytes there need ``errors="replace"``, harmless iff survivors are ASCII.
    """
    while True:
        skip = [*dict.fromkeys([*range(n_skip), *st.line.tolist()])]
        try:
            df = (
                read_buf(path, skiprows=skip)
                if not st.lone_cr and fmt.ascii_only
                else _parse_survivors(path, st, read=read)
            )
        except _PARSE_ERRORS:
            if not (hit := _locate(path, st, read=read_buf, n_head=fmt.n_head)).size:
                raise  # not attributable to rows (header, kwargs) ⇒ surface pandas' own message
            st = _flag_more(path, st, hit, Why.PARSE.value)
            lf.warning("{}: pandas rejected {} row(s), first at line {}", path.name, hit.size, hit[0] + 1)
        else:
            return df, st


def _staged_stream(blocks: Iterable[bytes], dest: pathlib.Path) -> pathlib.Path:
    """Write a binary block stream once to a staging file beside ``dest`` ⇒ its path (deleted by the caller).

    The unique name matters: concurrent loads of one file (plot page + pipeline) must never
    share a temp path, or their writes and cleanups collide on Windows.
    """
    # ``stream-`` keeps the staging name from starting with ``@`` (a corrected dest
    # name would otherwise make _clean_stream take it for an already-corrected file).
    fd, name = tempfile.mkstemp(dir=dest.parent, prefix=f"stream-{dest.name}.", suffix=".stream.tmp")
    tmp = pathlib.Path(name)
    try:
        with os.fdopen(fd, "wb") as f:
            for block in blocks:
                f.write(block)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return tmp


def _refilter(
    clean: pathlib.Path,
    *,
    lines: Iterable[int],
    validate: Callable | None,
    fmt: Fmt,
    read_kwargs: dict,
    parse: bool = True,
) -> pd.DataFrame | None:
    """Drop more clean-file lines ⇒ rewrite ``clean`` and merge the removals into its undo diff.

    ``parse=False`` (``validate`` must be None) skips the pandas read: the new drops are exactly
    *lines* minus the rescan's flagged ones, so memory stays block-bounded.  Returns ``None`` then.
    """
    assert parse or validate is None, "validate needs the parsed frame"
    assert PREFIX in clean.name, f"{clean.name} is not a corrected {PREFIX}-file produced by clean_csv"
    if fmt.head_lines is not None:  # head replacement is a clean-commit contract, not a drop
        lf.warning("{}: Fmt.head_lines ignored by refilter (it applies to clean commits only)", clean.name)
    diff = _undo_diff(clean)
    try:
        old = diff.read_bytes()
    except FileNotFoundError:  # EAFP ⇒ the file was only renamed ⇒ nothing removed yet
        old = b""
    _check_pair(clean, old)

    header = read_kwargs.get("header", 0)
    n_skip = fmt.n_head if header is None else max(fmt.n_head - 1, 0)
    defaults = {"header": header, "skiprows": n_skip, "quoting": csv.QUOTE_NONE}
    if "delimiter" not in read_kwargs:  # pandas refuses sep + delimiter together
        defaults["sep"] = fmt.sep
    read = functools.partial(pd.read_csv, **(defaults | read_kwargs))
    read_buf = functools.partial(
        read,
        **(
            {}
            if "encoding_errors" in read_kwargs
            else {"encoding_errors": "replace" if fmt.ascii_only else "strict"}
        ),
    )
    size = clean.stat().st_size

    # Rescan: a stricter fmt may flag more lines; refilter drops, it never trims.
    st = _collect(_source(clean, size=size, need_lf=fmt.n_head), fmt=fmt, size=size)
    st = st._replace(trim={}, why=st.why & _NOT_TRIM)
    if parse:
        if st.n_lines <= fmt.n_head:  # header-only file ⇒ nothing to parse
            try:
                df = read(io.BytesIO(_probe_head(st.head)))
            except (*_PARSE_ERRORS, NotImplementedError):  # pandas internals on odd headers
                df = pd.DataFrame()
        else:
            df, st = _read_survivors(clean, st, fmt=fmt, read=read, read_buf=read_buf, n_skip=n_skip)
        keep = np.ones(df.shape[0], dtype=bool) if validate is None else np.asarray(validate(df), dtype=bool)
        assert keep.size == df.shape[0], f"validate returned {keep.size} flags for {df.shape[0]} rows"
    given = np.unique(np.fromiter(lines, dtype=np.int64))
    own = np.empty(0, dtype=np.int64)
    if given.size:
        assert fmt.n_head <= given[0] and given[-1] < st.n_lines, (
            f"lines must be data lines {fmt.n_head}..{st.n_lines - 1}"
        )
        own = np.setdiff1d(given, st.line, assume_unique=True)  # already flagged ⇒ already dropped
    if parse:
        if own.size:
            keep[own - fmt.n_head - np.searchsorted(st.line, own)] = False
        new = _nth_free(
            st.line, np.flatnonzero(~keep) + fmt.n_head
        )  # row r ↔ r-th line not flagged by the rescan
    else:
        new = own  # no frame: the rescan's flagged lines are already dropped
    if new.size:
        st = _flag_more(clean, st, new, Why.VALID.value)  # all clean-file lines to drop, with text/offsets
    if not st.line.size:
        lf.info("{}: nothing to drop", clean.name)
        return df[keep] if parse else None

    merged, head = _merge_hunks(_parse_diff(old), st)
    plain = _plain_name(clean)
    meta = _meta(old) or {
        "tool": "csv_io.clean",
        "restore": f'patch -R --binary -o "{plain}" "{clean.name}" -i "{diff.name}"',
        "orig_size": size,
        "lines": st.n_lines,
    }
    meta |= {
        "clean_size": size - sum(map(len, st.text)),
        "removed": merged.line.size - len(merged.trim),
        "trimmed": len(merged.trim),
        "bytes_replaced": _replaced(merged),
        "refiltered": int(meta.get("refiltered", 0)) + st.line.size,
    }
    new_diff = _unidiff(merged, name=plain, meta=meta, head_added=head)

    # Same machinery as `_publish`, but the reference is the old pair ⇒ restore(new) must equal restore(old).
    tmp_clean, tmp_diff = clean.with_name(f"{clean.name}.tmp"), diff.with_name(f"{diff.name}.tmp")
    positions, cut = st.line.tolist(), int(st.starts[0])
    in_place = (
        not st.trim
        and positions[0] > 0
        and positions[-1] == st.n_lines - 1
        and len(positions) == positions[-1] - positions[0] + 1
    )  # survivors form a file prefix
    tmp_diff.write_bytes(new_diff)
    if not in_place:
        with tmp_clean.open(mode="wb") as f:
            f.writelines(_splice(clean, st, repl=lambda p: b""))
    kept = _prefix(_read_blocks(clean, st.bounds), cut) if in_place else _file_blocks(tmp_clean)
    try:
        verified = _same_bytes(_restore_stream(kept, new_diff), _restore_stream(_file_blocks(clean), old))
    except (IndexError, ValueError, RuntimeError):  # malformed diff ⇒ same verdict
        verified = False
    if not verified:
        for p in (tmp_clean, tmp_diff):
            p.unlink(missing_ok=True)
        raise RuntimeError(f"refilter round-trip mismatch ⇒ {clean.name} and {diff.name} left untouched")

    # diff first (as in `_publish`); a crash between the two steps is caught later by `_check_pair`
    os.replace(tmp_diff, dst=diff)
    if in_place:
        os.truncate(clean, length=cut)
    else:
        os.replace(tmp_clean, dst=clean)
    lf.warning(
        "{}: refiltered {} more line(s), {}",
        clean.name,
        st.line.size,
        "truncated" if in_place else "rewritten",
    )
    return df[keep] if parse else None


def refilter_csv(
    clean: str | os.PathLike,
    *,
    lines: Iterable[int] = (),
    validate: Callable | None = None,
    fmt: Fmt = _FMT,
    parse: bool = True,
    **read_kwargs,
) -> pd.DataFrame | None:
    """Drop MORE lines from an already cleaned ``@name`` ⇒ rewrite it and merge into its undo diff.

    Parameters
        clean        ``@name`` file of `clean_csv` (its undo diff is optional ⇒ a file that was only renamed).
        lines        0-based line numbers of the clean file to drop (head lines excluded).
        validate     ``DataFrame ⇒ bool mask`` (True ⇒ keep) on the rows of the clean file, as in `clean_csv`.
        fmt          layout and byte rules ⇒ the clean file is rescanned; a stricter ``fmt`` drops more lines.
        parse        read the survivors into a DataFrame (needed by *validate* and for the return value).
                     ``parse=False`` (``validate`` must be None) keeps memory block-bounded: the file and
                     its diff are still rewritten, but ``None`` is returned instead of the kept rows.
        read_kwargs  forwarded to :func:`pandas.read_csv`; use the same as for `clean_csv`.

    The merged diff still maps ``@name`` ⇒ sanitised ORIGINAL (one patch, not a chain): ``patch -R`` and
    `restore_csv` work as before. Before anything is replaced ``restore(new pair) == restore(old pair)`` is
    verified block-wise, else `RuntimeError` and both files are left untouched. Dropping only the last lines
    truncates in place, otherwise ``@name`` is rewritten once. A diff whose ``clean_size`` does not match the
    file (hand-edited, or a crash between the two replacements) makes `restore_csv`/this function raise.
    Returns the DataFrame of the rows kept (``None`` with ``parse=False``).
    """
    clean = pathlib.Path(clean)
    with _dest_lock(clean):
        try:
            return _refilter(
                clean, lines=lines, validate=validate, fmt=fmt, read_kwargs=read_kwargs, parse=parse
            )
        except Exception:
            lf.exception("{}: refiltering failed", clean)
            raise


def clean_chunks(
    source: str | os.PathLike | Iterable[bytes],
    *,
    fmt: Fmt = _FMT,
    dest: str | os.PathLike | None = None,
    chunksize: int | None = None,
    mode: Mode = Mode.FULL,
    validate: Callable | None = None,
    origin: str | os.PathLike | None = None,
    split_at: Callable[[pd.DataFrame], Sequence[int]] | None = None,
    name_for: Callable[[int, pd.DataFrame], pathlib.Path] | None = None,
    drop_at: Callable[[pd.DataFrame], Sequence[tuple[int, int]]] | None = None,
    time_of: Callable[[pd.DataFrame], np.ndarray | None] | None = None,
    split_time: Callable[[np.ndarray], Sequence[int]] | None = None,
    **read_kwargs,
) -> Iterator[pd.DataFrame]:
    """Read ``source`` (correcting it first when needed) ⇒ DataFrame chunks of at most ``chunksize`` rows.

    :param source: instrument file, or a binary block stream (an archive member: consumed once).
    :param fmt: table layout and validity rules (see `Fmt`).
    :param dest: corrected file to produce from a raw source (default ``@`` + name).
    :param chunksize: maximum rows per yielded frame (``None`` ⇒ `_STREAM_CHUNK`).
    :param mode: `Mode.FULL` corrects and commits (streamed, see `_clean_stream`); `Mode.GUARDED` reads once
        and only repairs on damage.
    :param validate: ``DataFrame ⇒ bool mask`` (True ⇒ keep), positional over the surviving rows; the stream
        applies it per chunk ⇒ row-wise masks only.
    :param origin: name of the original file for the undo patch when ``source`` is a stream.
    :param split_at: optional ``DataFrame ⇒ ascending row boundaries``; a non-empty result commits
        the corrected output as several parts instead of one file (see `_commit_parts`).
    :param name_for: optional ``(part_no, frame) ⇒ Path`` naming each part (default: ``dest`` + ``.partN``).
    :param drop_at: optional ``DataFrame ⇒ [(row_lo, row_hi)]``; flagged as removed before splitting, so the
        lines are written to the undo diff instead of the clean file.  The stream calls it on an edge buffer
        of ``_STREAM_EDGE_ROWS`` rows ⇒ ranges must touch the frame edge (the `time_corr.edge_drops` policy).
    :param time_of: optional ``DataFrame ⇒ time column in ns`` (``None`` ⇒ no time data); with ``split_time``
        it lets the stream decide parts from the rows it already handed out.
    :param split_time: optional ``time column ⇒ ascending part boundaries`` (stream twin of ``split_at``).
    :param read_kwargs: forwarded to :func:`pandas.read_csv` (``dtype``, ``names``, ``usecols``, ...). The
        cleaner owns ``skiprows`` (header area); a conflicting value raises ``AssertionError``.
    """
    read_kwargs["on_bad_lines"] = "error"  # survivor rejected by pandas ⇒ localised, not silently skipped
    if mode is Mode.FULL and (given := read_kwargs.get("skiprows")) is not None:
        header = read_kwargs.get("header", 0)
        expected = fmt.n_head if header is None else max(fmt.n_head - 1, 0)
        assert given == expected, f"skiprows={given} conflicts with the head area ({expected})"
        read_kwargs.pop("skiprows")
    if isinstance(source, (str, os.PathLike)):
        path = pathlib.Path(source)
        done = lower_ext(dest) if dest is not None else lower_ext(path.with_name(f"{PREFIX}{path.name}"))
        # A concurrent worker may have committed while we waited ⇒ its ``@`` is authoritative.
        src = done if (not path.exists() and done.exists()) else path
        if mode is Mode.GUARDED:
            yield from _guarded(
                src,
                fmt=fmt,
                dest=done,
                validate=validate,
                read_kwargs=read_kwargs,
                drop_at=drop_at,
                chunksize=chunksize,
            )
            return
        yield from _clean_stream(
            src,
            fmt=fmt,
            read_kwargs=read_kwargs,
            dest=done,
            drop_at=drop_at,
            chunksize=chunksize or _STREAM_CHUNK,
            validate=validate,
            split_at=split_at,
            name_for=name_for,
            time_of=time_of,
            split_time=split_time,
        )
        return
    if dest is None:
        raise ValueError("dest is required when cleaning a stream source")
    done = lower_ext(dest)
    tmp = _staged_stream(source, done)
    try:
        # The stream is consumed once into the flat staging file; every later pass reads that file.
        yield from _clean_stream(
            tmp,
            fmt=fmt,
            read_kwargs=read_kwargs,
            dest=done,
            drop_at=drop_at,
            chunksize=chunksize or _STREAM_CHUNK,
            validate=validate,
            diff=diff_path(origin, done),
            zero_diff=True,
            split_at=split_at,
            name_for=name_for,
            time_of=time_of,
            split_time=split_time,
        )
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:  # another reader still holds it ⇒ never mask the real error
            lf.debug("Staging file {} is busy; left for the next load to overwrite", tmp)


def _guarded(
    path: pathlib.Path,
    *,
    fmt: Fmt,
    dest: pathlib.Path,
    validate: Callable | None,
    read_kwargs: dict,
    drop_at: Callable[[pd.DataFrame], Sequence[tuple[int, int]]] | None = None,
    chunksize: int | None = None,
) -> Iterator[pd.DataFrame]:
    """One caller-shaped read ⇒ on a parse failure clean the whole file once, then repeat the read on ``dest``."""
    header = read_kwargs.get("header", 0)
    n_skip = read_kwargs.pop("skiprows", None)  # a paged read passes head + row offset
    if n_skip is None:
        n_skip = fmt.n_head if header is None else max(fmt.n_head - 1, 0)
    base = {"header": header} | ({} if "delimiter" in read_kwargs else {"sep": fmt.sep}) | read_kwargs

    def read_at(where: pathlib.Path) -> Iterator[pd.DataFrame]:
        """Caller-shaped read of ``where``: a deep row offset is seeked past, not expanded by pandas."""
        with where.open("rb") as f:
            skip = {} if read.skip_lines(f, n_skip) else {"skiprows": n_skip}
            chunks = pd.read_csv(f, **base, **skip, chunksize=chunksize or None)
            yield from (chunks if chunksize else [chunks])

    n = 0
    try:
        for chunk in read_at(path):
            yield _validated(chunk, validate)
            n += len(chunk)
        return
    except _PARSE_ERRORS:
        if n:  # rows already handed out ⇒ a repaired reread could not be replayed consistently
            raise
        lf.warning("{}: guarded read failed ⇒ cleaning the whole file once", path.name)
    clean_kwargs = {
        k: v
        for k, v in read_kwargs.items()
        if k not in ("nrows", "skiprows", "skipfooter", "chunksize", "iterator")
    }
    common = {
        "fmt": fmt,
        "read_kwargs": clean_kwargs,
        "dest": dest,
        "drop_at": drop_at,
        "chunksize": _STREAM_CHUNK,
    }
    if path.name.startswith(PREFIX) or path == dest:  # @ is read-only: rows are repaired in memory only
        for chunk in _clean_stream(path, **common):
            yield _validated(chunk, validate)
        return
    for _ in _clean_stream(path, **common):  # only the commit matters ⇒ the dest read below serves rows
        pass
    for chunk in read_at(dest):
        yield _validated(chunk, validate)


def clean_csv(
    path: str | os.PathLike,
    *,
    fmt: Fmt = _FMT,
    dest: str | os.PathLike | None = None,
    validate: Callable | None = None,
    drop_at: Callable[[pd.DataFrame], Sequence[tuple[int, int]]] | None = None,
    **read_kwargs,
) -> pd.DataFrame:
    """Validate ``path`` ⇒ return one DataFrame ⇒ leave ``dest`` (+ ``diff`` iff lines changed).

    Concatenation of ``clean_chunks(mode=FULL)`` ⇒ see :func:`clean_chunks` for the parameters.
    """
    frames = list(
        clean_chunks(
            path, fmt=fmt, dest=dest, mode=Mode.FULL, validate=validate, drop_at=drop_at, **read_kwargs
        )
    )
    if len(frames) == 1:
        return frames[0]
    ic = read_kwargs.get("index_col")
    return pd.concat(frames, ignore_index=ic is None or ic is False)  # positional chunks restart their index
