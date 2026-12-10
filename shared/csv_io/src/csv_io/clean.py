"""Crash-safe sanitizer of instrument CSV/TSV logs ⇒ ``@name`` (clean copy) + ``<orig stem>(@name).diff`` (undo patch).

Cost ∝ bytes *scanned*, writes ∝ bytes *damaged* wherever the filesystem allows ⇒ typical damage (a few
lines at the start and/or end of an otherwise intact file) never costs a second pass over the middle.
Memory ≈ 3.6·`_BLOCK_BYTES` + bytes of flagged lines + the DataFrame ⇒ independent of file size.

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
import threading
import time
import typing
from collections.abc import Callable, Iterable, Iterator

import numpy as np
import pandas as pd
from utils import log_init

from . import correct

__all__ = [
    "Fmt",
    "Lines",
    "Mode",
    "Why",
    "clean_chunks",
    "clean_csv",
    "diff_path",
    "lower_ext",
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
_PARSE_ERRORS = (ValueError, OverflowError, TypeError)  # UnicodeDecodeError, ParserError ⊂ ValueError
_LINES = re.compile(rb"[^\n]*\n|[^\n]+")  # split on LF only (bytes.splitlines also splits on lone CR)
_HUNK = re.compile(rb"@@ -\d+,(\d+) \+(\d+),(\d+) @@")  # (removed count, new start, added count)
_EMPTY = np.empty(0, dtype=np.uint8)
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
    VALID = 32  # ``validate`` hook rejected the row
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

    def __post_init__(self):
        assert self.ncols or self.n_head, "ncols is required when n_head == 0"
        if self.keep_head is not None:
            assert self.n_head and 1 <= self.keep_head <= self.n_head, (
                f"keep_head needs 1 <= keep_head <= n_head: {self.keep_head=} {self.n_head=}"
            )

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


def _sanitised(st: Lines) -> list[bytes]:
    """Flagged lines as the diff shows them ⇒ content through ``_SAN`` (bad bytes ⇒ ``?``) + terminator."""
    return [
        t[: (n := c - s)].translate(_SAN) + t[n:]
        for t, s, c in zip(st.text, st.starts.tolist(), st.ce.tolist())
    ]


def _label(flags: int) -> str:
    return "+".join(m.name.lower() for m in Why(flags))


def _unidiff(st: Lines, *, name: str, meta: dict[str, object]) -> bytes:
    """Unified ``-U0`` diff orig→clean ⇒ one hunk per run of flagged lines (``@@ -L,n +K,m @@ reasons``).

    Body = all ``n`` original lines (``-``, bad bytes ⇒ ``?``), then the ``m`` trimmed replacements (``+``).
    ``K`` = clean-file lines before the hunk (+1 when ``m > 0``, the unified-diff convention for non-empty
    ranges) ⇒ ``L - 1 - net lines removed earlier``. Leading ``#`` lines are skipped by patch(1) as
    garbage/comments ⇒ carry provenance. CRLF terminators are kept verbatim, unterminated last line ⇒
    ``\\ No newline at end of file``.
    """
    san, open_ = _sanitised(st), (st.stops == st.ce).tolist()
    out = [f"# {k}={v}\n".encode() for k, v in meta.items()]
    out += [f"--- {name}\n".encode(), f"+++ {PREFIX}{name}\n".encode()]
    gone = 0  # net lines removed by earlier hunks ⇒ old→new line-number shift
    for run in np.split(np.arange(st.line.size), np.flatnonzero(np.ediff1d(st.line) > 1) + 1):
        first, why = st.line[run[0]].item(), np.bitwise_or.reduce(st.why[run]).item()
        added = [st.trim[ln] for ln in st.line[run].tolist() if ln in st.trim]
        new = first - gone + bool(added)  # 1-based start of the replacements, else lines before the hunk
        out.append(f"@@ -{first + 1},{run.size} +{new},{len(added)} @@ {_label(why)}\n".encode())
        gone += run.size - len(added)
        for p in run.tolist():
            out += [b"-", san[p], *([b"\n", _NO_EOL] if open_[p] else [])]
        out += [b"+" + line for line in added]
    return b"".join(out)


def _parse_diff(diff: bytes) -> list[tuple[int, int, list[bytes]]]:
    """Hunks of `_unidiff` ⇒ ``(clean lines before, clean lines replaced, removed lines)``."""
    it, hunks = iter(_LINES.findall(diff)), []
    for line in it:
        if m := _HUNK.match(line):
            n, start, added = map(int, m.groups())
            minus = [ln[1:] for ln in itertools.islice(it, n)]
            if len(minus) != n:
                raise ValueError("diff ends inside a hunk")
            hunks.append((start - bool(added), added, minus))
        elif line.startswith(b"\\"):  # marker ⇒ last removed line had no LF
            hunks[-1][2][-1] = hunks[-1][2][-1].removesuffix(b"\n")
    return hunks


def _restore_stream(kept: Iterable[np.ndarray], diff: bytes) -> Iterator:
    """Sanitised original ⇒ chunks of the clean file (``kept``, any cuts) with the hunks of ``diff`` spliced in.

    A hunk boundary is "after the t-th LF" ⇒ blocks are only counted (LFs) and cut at boundaries ⇒ O(#hunks)
    Python work, memory O(block). Inconsistent hunks raise ``ValueError``.
    """
    events = collections.deque(
        itertools.chain.from_iterable(
            ((at, minus), (at + added, None)) for at, added, minus in _parse_diff(diff)
        )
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
    if diff is None:
        matches = sorted(clean.parent.glob(f"*({clean.name}).diff"))
        diff = matches[0] if len(matches) == 1 else clean.with_name(f"{clean.name}.diff")
    diff = pathlib.Path(diff)
    chunks = _restore_stream(_file_blocks(clean), diff.read_bytes())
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


def _locate(path: pathlib.Path, st: Lines, *, read: Callable, n_head: int) -> np.ndarray:
    """Line numbers of the surviving rows pandas rejects ⇒ survivors are joined and bisected block by block."""
    hits = []
    for k, chunks in enumerate(_splice_blocks(path, st, repl=lambda p: b"")):
        body = b"".join(chunks)[len(st.head) if not k else 0 :]  # head lines are never flagged
        free = np.setdiff1d(
            np.arange(st.first[k] + (n_head if not k else 0), st.first[k + 1]), st.line, assume_unique=True
        )
        off = np.unique(np.r_[0, np.flatnonzero(np.frombuffer(body, dtype=np.uint8) == _LF) + 1, len(body)])
        assert off.size - 1 == free.size, (
            f"block {k}: {off.size - 1} survivor rows ≠ {free.size} line numbers"
        )
        probe = _block_probe(read, head=st.head, body=body, off=off)
        hits.append(free[_bisect(probe, n=free.size)])
    return np.concatenate([np.empty(0, dtype=np.int64), *hits])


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


def _publish(path: pathlib.Path, *, st: Lines, done: pathlib.Path, diff: pathlib.Path) -> tuple[int, str]:
    """Produce ``done`` + ``diff`` ⇒ verify the round trip ⇒ only then touch the original.

    Survivors = one file prefix ⇒ ``truncate`` in place (no data written). Otherwise survivors (+ trimmed
    lines) are streamed to a temp file. The diff is always written to a temp file and read back; restoring
    ``kept`` (the temp file, or the prefix of the original) with it must reproduce the sanitised original
    (`_same_bytes`, streamed block-wise). Mismatch ⇒ original and temp files go to ``quarantine/`` and
    `RuntimeError` is raised. Returns (bytes replaced by ``?`` in the diff, "truncated" | "rewritten").
    """
    tmp_clean, tmp_diff = (p.with_name(f"{p.name}.tmp") for p in (done, diff))
    lines = st.line.tolist()
    first, last = lines[0], lines[-1]
    # survivors form a file prefix ⇔ flagged lines are exactly the last ones
    in_place = not st.trim and first > 0 and last == st.n_lines - 1 and len(lines) == last - first + 1
    cut = st.starts[0].item()  # first flagged byte ⇒ length of the surviving prefix
    replaced = sum(
        len(t[: c - s].translate(None, delete=_ASCII_OK))
        for t, s, c in zip(st.text, st.starts.tolist(), st.ce.tolist())
    )

    meta = {
        "tool": "csv_io.clean",
        "restore": f'patch -R --binary -o "{path.name}" "{done.name}" -i "{diff.name}"',
        "orig_size": st.size,
        "clean_size": st.size - sum(map(len, st.text)) + sum(map(len, st.trim.values())),
        "lines": st.n_lines,
        "removed": len(lines) - len(st.trim),
        "trimmed": len(st.trim),
        "bytes_replaced": replaced,
    }
    tmp_diff.write_bytes(_unidiff(st, name=path.name, meta=meta))
    if not in_place:
        with tmp_clean.open(mode="wb") as f:
            f.writelines(_splice(path, st, repl=lambda p: st.trim.get(lines[p], b"")))

    # `kept` = clean file read back from disk (the comparison also proves the write), or the original's prefix
    kept = _prefix(_read_blocks(path, st.bounds), cut) if in_place else _file_blocks(tmp_clean)
    try:
        verified = _same_bytes(
            _restore_stream(kept, tmp_diff.read_bytes()), _splice(path, st, repl=_sanitised(st).__getitem__)
        )
    except (
        IndexError,
        ValueError,
        RuntimeError,
    ):  # malformed diff (hunk beyond EOF, short hunk) ⇒ same verdict
        verified = False
    if not verified:
        qdir = path.parent / "quarantine"
        qdir.mkdir(exist_ok=True)
        # Verification failed, so the original is not proven bad ⇒ never move it
        # (the next read must still find the source); keep the temp outputs only.
        for p in (tmp_clean, tmp_diff):
            with contextlib.suppress(FileNotFoundError):  # tmp_clean does not exist on the in-place path
                os.replace(p, dst=qdir / p.name)
        raise RuntimeError(f"round-trip mismatch ⇒ kept {path.name}, temp outputs moved to {qdir}")

    # diff first ⇒ a crash in between leaves the original ⇒ rerun is idempotent
    os.replace(tmp_diff, dst=diff)
    if in_place:
        os.truncate(path, length=cut)
        os.replace(path, dst=done)
    else:
        os.replace(tmp_clean, dst=done)
        path.unlink()
    return replaced, "truncated" if in_place else "rewritten"


def _commit(
    path: pathlib.Path,
    *,
    st: Lines,
    dest: pathlib.Path,
    diff: pathlib.Path,
    zero_diff: bool = False,
) -> str:
    """Rename/truncate/rewrite ⇒ ``dest`` (+ ``diff`` iff lines changed) ⇒ the commit mode.

    :param zero_diff: write an empty undo patch when the file was only renamed (archive flat members need
        a marker even when unchanged; loose files rely on the rename itself).
    """
    n_bad = int(st.line.size)
    if n_bad:
        _, mode = _publish(path, st=st, done=dest, diff=diff)
    else:
        diff.unlink(missing_ok=True)  # stale undo-patch would mislead
        os.replace(path, dst=dest)
        if zero_diff:
            diff.write_bytes(b"")
        mode = "renamed"
    lf.log(
        logging.WARNING if n_bad else logging.INFO,
        "{}: {} lines={} dropped={} trimmed={}",
        path.name,
        mode,
        int(st.n_lines) - n_bad + len(st.trim),
        n_bad - len(st.trim),
        len(st.trim),
    )
    return mode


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


def _clean(
    path: pathlib.Path,
    *,
    fmt: Fmt,
    validate: Callable | None,
    read_kwargs: dict,
    dest: pathlib.Path,
    diff: pathlib.Path | None = None,
    zero_diff: bool = False,
) -> pd.DataFrame:
    """Validate ``path`` ⇒ parsed DataFrame ⇒ commit ``dest`` unless the source is already a corrected ``@``."""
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
    read_only = path.name.startswith(PREFIX) or path == dest  # an existing @ is never rewritten

    if read_only:  # fast path: no scan, no write
        try:
            return _validated(read(path), validate)
        except _PARSE_ERRORS:
            lf.warning(
                "{}: corrected file has rejected rows ⇒ dropping them in memory (file untouched)", path.name
            )

    marks = [time.perf_counter()]
    try:
        size = os.path.getsize(path)
    except FileNotFoundError:  # EAFP ⇒ original gone ⇒ already cleaned ⇒ trust the @-copy
        lf.info("{}: no original ⇒ reading {}", path.name, dest.name)
        return read(dest)

    st = _collect(_source(path, size=size, need_lf=fmt.n_head), fmt=fmt, size=size)
    if fmt.row is not None:  # junk after a valid row ⇒ keep the row, cut the junk
        st.trim.update(_salvage(st, fmt=fmt))
        st.why[np.searchsorted(st.line, np.fromiter(st.trim, dtype=np.int64))] |= Why.TRIM.value
    marks.append(time.perf_counter())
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
            df = read(io.BytesIO(st.head))  # keep the header's column names
        except _PARSE_ERRORS:
            df = pd.DataFrame()
    else:
        while True:  # 1 round + 1 per pandas-rejection batch ⇒ each round flags ≥ 1 new line
            # pandas counts lines like `scan` (blank lines included) unless a lone CR splits one ⇒ then buffer;
            # it decodes skipped lines too ⇒ junk bytes there need errors="replace", harmless iff survivors are ASCII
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
                break
        n_main = st.n_lines - fmt.n_head - np.count_nonzero(st.line >= fmt.n_head)  # unflagged data lines
        assert df.shape[0] == n_main, (
            f"pandas rows {df.shape[0]} ≠ data lines {n_main} ⇒ skip_blank_lines/comment/nrows in kwargs?"
        )

    # trimmed lines ⇒ second, small parse (same head and kwargs); rejected ones fall back to a plain drop
    idx, df_t = np.empty(0, dtype=np.int64), None
    while st.trim:
        idx = np.fromiter(sorted(st.trim), dtype=np.int64)
        probe = _trim_probe(read_buf, head=st.head, trim=st.trim, idx=idx)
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
            break
    if df_t is not None:
        assert df_t.shape[0] == idx.size, f"pandas rows {df_t.shape[0]} ≠ trimmed lines {idx.size}"
        dropped = st.line[((st.why & Why.TRIM.value) == 0) & (st.line >= fmt.n_head)]
        at = idx - fmt.n_head - np.searchsorted(dropped, idx)  # output row of each trimmed line
        df = pd.concat([df, df_t])
        if (at != n_main + np.arange(idx.size)).any():  # trimmed rows sit before the end ⇒ interleave
            is_trim = np.zeros(n_main + idx.size, dtype=bool)
            is_trim[at] = True
            order = np.empty(is_trim.size, dtype=np.int64)
            order[~is_trim], order[is_trim] = np.arange(n_main), n_main + np.arange(idx.size)
            df = df.iloc[order]
        if (ic := read_kwargs.get("index_col")) is None or ic is False:  # `0 == False` ⇒ not in (None, False)
            df = df.reset_index(drop=True)

    if validate is not None:
        good = np.asarray(validate(df), dtype=bool)
        assert good.size == df.shape[0], f"validate returned {good.size} flags for {df.shape[0]} rows"
        if not good.all():
            dropped = st.line[
                ((st.why & Why.TRIM.value) == 0) & (st.line >= fmt.n_head)
            ]  # r ↔ r-th kept line
            bad = _nth_free(dropped, np.flatnonzero(~good) + fmt.n_head)
            st = _flag_more(path, st, bad, Why.VALID.value)  # a trimmed row failing validation is dropped
            df = df[good]
    marks.append(time.perf_counter())

    if read_only:
        if st.line.size:
            lf.warning(
                "{}: {} invalid row(s) dropped in memory; file left untouched (delete it to re-clean)",
                path.name,
                int(st.line.size),
            )
    else:
        _commit(path, st=st, dest=dest, diff=diff or diff_path(path, dest), zero_diff=zero_diff)
    marks.append(time.perf_counter())

    lf.log(
        __import__("logging").WARNING if st.line.size else __import__("logging").INFO,
        "{}: {} rows={} dropped={} trimmed={} why={} t[scan, parse, commit]={:.3f}/{:.3f}/{:.3f} s",
        path.name,
        "read-only" if read_only else "committed",
        df.shape[0],
        int(st.line.size) - len(st.trim),
        len(st.trim),
        census(),
        *np.ediff1d(marks),
    )
    return df


def _parse_survivors(path: pathlib.Path, st: Lines, *, read: Callable) -> pd.DataFrame:
    """Buffered fallback ⇒ stream the survivors to a temp file ⇒ parse that (lone CR, non-ASCII ``allowed``)."""
    tmp = path.with_name(f"{path.name}.parse.tmp")
    try:
        with tmp.open(mode="wb") as f:
            f.writelines(_splice(path, st, repl=lambda p: b""))
        return read(tmp)
    finally:
        tmp.unlink(missing_ok=True)


def _slices(df: pd.DataFrame, chunksize: int | None) -> Iterator[pd.DataFrame]:
    """Yield ``df`` in ``chunksize``-row slices (whole frame when unset)."""
    if not chunksize or chunksize <= 0 or len(df) <= chunksize:
        yield df
        return
    for start in range(0, len(df), chunksize):
        yield df.iloc[start : start + chunksize]


def _staged_stream(blocks: Iterable[bytes], dest: pathlib.Path) -> pathlib.Path:
    """Write a binary block stream once to a staging file beside ``dest`` ⇒ its path (deleted by the caller)."""
    tmp = dest.with_name(f"{dest.name}.stream.tmp")
    with tmp.open(mode="wb") as f:
        for block in blocks:
            f.write(block)
    return tmp


def clean_chunks(
    source: str | os.PathLike | Iterable[bytes],
    *,
    fmt: Fmt = _FMT,
    dest: str | os.PathLike | None = None,
    chunksize: int | None = None,
    mode: Mode = Mode.FULL,
    validate: Callable | None = None,
    origin: str | os.PathLike | None = None,
    **read_kwargs,
) -> Iterator[pd.DataFrame]:
    """Read ``source`` (correcting it first when needed) ⇒ DataFrame chunks of at most ``chunksize`` rows.

    :param source: instrument file, or a binary block stream (an archive member: consumed once).
    :param fmt: table layout and validity rules (see `Fmt`).
    :param dest: corrected file to produce from a raw source (default ``@`` + name).
    :param chunksize: maximum rows per yielded frame (``None`` ⇒ one frame).
    :param mode: `Mode.FULL` corrects and commits; `Mode.GUARDED` reads once and only repairs on damage.
    :param validate: ``DataFrame ⇒ bool mask`` (True ⇒ keep), positional over the surviving rows.
    :param origin: name of the original file for the undo patch when ``source`` is a stream.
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
        with _dest_lock(done):
            # A concurrent worker may have committed while we waited ⇒ its ``@`` is authoritative.
            src = done if (not path.exists() and done.exists()) else path
            if mode is Mode.GUARDED:
                df = _guarded(src, fmt=fmt, dest=done, validate=validate, read_kwargs=read_kwargs)
            else:
                df = _clean(src, fmt=fmt, validate=validate, read_kwargs=read_kwargs, dest=done)
        yield from _slices(df, chunksize)
        return
    if dest is None:
        raise ValueError("dest is required when cleaning a stream source")
    done = lower_ext(dest)
    with _dest_lock(done):
        tmp = _staged_stream(source, done)
        try:
            # The stream is consumed once into the flat staging file; every later pass reads that file.
            df = _clean(
                tmp,
                fmt=fmt,
                validate=validate,
                read_kwargs=read_kwargs,
                dest=done,
                diff=diff_path(origin, done),
                zero_diff=True,
            )
        finally:
            tmp.unlink(missing_ok=True)
    yield from _slices(df, chunksize)


def _guarded(
    path: pathlib.Path,
    *,
    fmt: Fmt,
    dest: pathlib.Path,
    validate: Callable | None,
    read_kwargs: dict,
) -> pd.DataFrame:
    """One caller-shaped read ⇒ on a parse failure clean the whole file once, then repeat the read on ``dest``."""
    header = read_kwargs.get("header", 0)
    n_skip = read_kwargs.pop("skiprows", None)  # a paged read passes head + row offset
    if n_skip is None:
        n_skip = fmt.n_head if header is None else max(fmt.n_head - 1, 0)
    read = functools.partial(
        pd.read_csv,
        **(
            {"header": header, "skiprows": n_skip}
            | ({} if "delimiter" in read_kwargs else {"sep": fmt.sep})
            | read_kwargs
        ),
    )
    try:
        df = read(path)
        lf.debug("{}: guarded read rows={}", path.name, len(df))
        return _validated(df, validate)
    except _PARSE_ERRORS:
        lf.warning("{}: guarded read failed ⇒ cleaning the whole file once", path.name)
    clean_kwargs = {
        k: v
        for k, v in read_kwargs.items()
        if k not in ("nrows", "skiprows", "skipfooter", "chunksize", "iterator")
    }
    if path.name.startswith(PREFIX) or path == dest:  # @ is read-only: rows are repaired in memory only
        return _clean(path, fmt=fmt, validate=validate, read_kwargs=clean_kwargs, dest=dest)
    _clean(path, fmt=fmt, validate=None, read_kwargs=clean_kwargs, dest=dest)
    return _validated(read(dest), validate)


def clean_csv(
    path: str | os.PathLike,
    *,
    fmt: Fmt = _FMT,
    dest: str | os.PathLike | None = None,
    validate: Callable | None = None,
    **read_kwargs,
) -> pd.DataFrame:
    """Validate ``path`` ⇒ return one DataFrame ⇒ leave ``dest`` (+ ``diff`` iff lines changed).

    Concatenation of ``clean_chunks(mode=FULL)`` ⇒ see :func:`clean_chunks` for the parameters.
    """
    frames = list(clean_chunks(path, fmt=fmt, dest=dest, mode=Mode.FULL, validate=validate, **read_kwargs))
    return frames[0] if len(frames) == 1 else pd.concat(frames)
