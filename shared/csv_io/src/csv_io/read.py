"""Generic CSV loading, edge extraction and time-filter application."""

from __future__ import annotations

import dataclasses
import io
import re
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import chain, dropwhile, groupby, islice
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from utils import errors, log_init

from csv_io import time_corr

lf = log_init.LoggingStyleAdapter(__name__)

# Same 1 MB window as ``tcm.csv_load.estimate_n_chunks`` so scan-side chunk
# planning and the Run-time estimate extrapolate from an identical sample.
SCAN_SAMPLE_BYTES = 1_000_000


@dataclass(frozen=True)
class CsvScanStats:
    """Header/size sample captured with an edge read for scan-side planning.

    :param columns: canonical data columns after the instrument row loader
        (the names Run exposes as ``input.min`` / ``input.max`` keys).
    :param skiprows: header rows the same read skipped.
    :param file_size: loose file size in bytes (``None`` for archive members).
    :param sample_bytes: bytes sampled from the head (``None`` when unreadable).
    :param sample_newlines: ``\\n`` count inside the sampled head window.
    :param path: file actually read when it differs from the requested raw
        (the corrected ``@`` written during this scan read).
    :param corrected: the scan cleaned the raw into ``@`` during this read.
    """

    columns: tuple[str, ...] = ()
    skiprows: int | None = None
    file_size: int | None = None
    sample_bytes: int | None = None
    sample_newlines: int | None = None
    path: Path | None = None
    corrected: bool = False


def _file_scan_stats(path: Path, skiprows: int | None, columns: Iterable[str]) -> CsvScanStats:
    """Capture ``(size, 1 MB newlines)`` for the same file the edge reader opened."""
    try:
        file_size = path.stat().st_size
    except OSError:
        return CsvScanStats(columns=tuple(columns), skiprows=skiprows)
    if file_size == 0:
        return CsvScanStats(
            columns=tuple(columns), skiprows=skiprows, file_size=0, sample_bytes=0, sample_newlines=0
        )
    n = min(file_size, SCAN_SAMPLE_BYTES)
    try:
        with path.open("rb") as f:
            sample_newlines = f.read(n).count(b"\n")
    except OSError:
        return CsvScanStats(columns=tuple(columns), skiprows=skiprows, file_size=file_size)
    return CsvScanStats(
        columns=tuple(columns),
        skiprows=skiprows,
        file_size=file_size,
        sample_bytes=n,
        sample_newlines=sample_newlines,
    )


class NoTimeSelectedError(errors.UserInputError):
    """Every timestamp in a CSV chunk falls outside ``input.time_ranges``.

    Raised per chunk by :func:`csv_process`; callers treat it as an empty chunk
    and re-raise only when the whole input yields no in-range data.
    """


def _compress_times(times: Iterable[Any], limit: int = 20, fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    """RLE consecutive duplicates, cap output groups, suffix tz once."""
    ns = 1_000_000_000
    ts_iter = (datetime.fromtimestamp(int(t) // ns, tz=UTC) for t in times)
    try:
        first = next(ts_iter)
    except StopIteration:
        return ""

    def _fmt(v):
        return v.strftime(fmt)

    parts = []
    for i, (s, g) in enumerate(groupby(chain([first], ts_iter), key=_fmt), start=1):
        if i == limit:
            total = f"… (first {limit} distinct)"
            break
        parts.append(f"{s}(×{n})" if (n := sum(1 for _ in g)) > 1 else s)
    else:
        total = f"(total {i} distinct)"
    rle = ", ".join(parts)
    return f"{rle} {tz} {total}" if (tz := first.tzinfo) else f"{rle} {total}"


def range_message(range_source, n_ok_time: int, n_all_rows: int) -> None:
    """Log the loaded time range in one line."""
    t = range_source() if isinstance(range_source, Callable) else range_source
    lf.info(
        "loaded source range: {:s}",
        f"{t['min']:%Y-%m-%d %H:%M:%S} - {t['max']:%Y-%m-%d %H:%M:%S %Z}, {n_ok_time:d}/{n_all_rows:d} rows",
    )


@contextmanager
def _open_binary(path: Path):
    with Path(path).open("rb") as f:
        yield f


_BREAK = re.compile(rb"\r\n|\r|\n")


def skip_lines(stream: io.BufferedIOBase, n: int, *, blockbytes: int = 1 << 20) -> bool:
    """Position ``stream`` after ``n`` rows - what ``skiprows=n`` means - and report whether it did.

    pandas materialises an integer ``skiprows`` as ``set(range(n))`` (tens of bytes per row) before
    parsing ⇒ a deep page offset costs far more memory than the page itself.  Blocks are counted at
    C speed; only the block holding the target is walked match by match.  Rows break exactly like
    pandas' universal newlines (``\\n``, ``\\r\\n``, a lone ``\\r``).  Returns ``False`` (stream
    untouched) when it is not seekable (an archive member).
    """
    if n <= 0:
        return True
    if not stream.seekable():
        return False
    pos = stream.tell()
    seen = 0
    pending_cr = False  # the previous block ended with CR ⇒ its row may continue here
    for block in iter(lambda: stream.read(blockbytes), b""):
        join = 1 if pending_cr and block.startswith(b"\n") else 0  # this LF closed a counted CR
        breaks = block.count(b"\n") + block.count(b"\r") - block.count(b"\r\n") - join
        if seen + breaks >= n:
            need = n - seen
            for m in _BREAK.finditer(block):
                if join and not m.start():
                    join = 0  # the LF closed a row counted at the end of the previous block
                    continue
                need -= 1
                if not need:
                    end = m.end()
                    if m.group() == b"\r" and end == len(block) and stream.read(1) == b"\n":
                        end += 1  # CRLF split across the block boundary
                    stream.seek(pos + end)
                    return True
        seen += breaks
        pending_cr = block.endswith(b"\r")
        pos += len(block)
    stream.seek(pos)  # fewer rows than requested ⇒ already at EOF
    return True


def extract_csv_io(
    path: Path,
    mult: int = 5,
    skiprows: int | None = 0,
    chunksize: int | None = None,
    *,
    open_seekable: Callable[[Path], Any] | None = None,
    **read_csv_args,
) -> pd.DataFrame:
    """Extract the first and last non-blank rows of a delimited file as a <=2-row frame.

    ``open_seekable`` lets archive-aware callers provide a buffered stream; the
    default opens the loose file directly.  Read arguments are forwarded to
    :func:`pandas.read_csv`; the edge reader clears ``chunksize`` and uses
    ``index_col=False`` unless overridden.
    """
    read_csv_args.setdefault("index_col", False)
    enc = read_csv_args.get("encoding", "utf-8")
    opener = open_seekable or _open_binary

    with opener(path) as f:
        deque_ = islice(f, skiprows or 0)
        for _ in deque_:
            pass
        first = next(dropwhile(lambda ln: not ln.strip(), islice(f, mult)), b"")

        size = f.seek(0, io.SEEK_END)
        f.seek(max(0, size - (first_size := len(first)) * mult))
        last = next(dropwhile(lambda ln: len(ln) < first_size / 2, reversed(f.readlines())), b"")

    lf.debug(
        "{}: size={:d}B skip={:d} mult={:d} first={:d}B last={:d}B",
        path.name,
        size,
        skiprows or 0,
        mult,
        first_size,
        len(last),
    )
    buf = first if first == last else b"\n".join([first, last])
    if not buf:
        return pd.DataFrame()
    try:
        return pd.read_csv(io.StringIO(buf.decode(enc)), **read_csv_args)
    except Exception as exc:
        # Expected for malformed data (the caller falls back): one line now,
        # full traceback only at DEBUG.
        lf.warning(
            "{}: failed decoding/parsing extremes (skip={:d} mult={:d}): {}",
            path.name,
            skiprows or 0,
            mult,
            exc,
        )
        lf.debug("extract_csv_io failure detail for {}", path.name, exc_info=True)
        raise


def read_csv_io(
    path: str | Path,
    *,
    cfg_in: Mapping[str, Any] | None = None,
    instrument,
    correct_raw: bool = False,
    encoding: str | None = None,
    sep: str | None = None,
    return_scan_stats: bool = False,
    scan_max_bytes: int | None = None,
    clean_dest: Callable[[Path], Path] | None = None,
) -> pd.DataFrame | None | tuple[pd.DataFrame | None, CsvScanStats]:
    """Read a loose CSV's edges into a DataFrame without writing diagnostics.

    This is the metadata-oriented entry point: it detects the column layout via
    the instrument's ``column_formats``, reads only the first/last data rows and
    applies the instrument row loader.  ``correct_raw`` is accepted for API
    symmetry but never rewrites files here; raw-file correction remains a TCM
    run concern.  Returns ``None`` when the file cannot be parsed with the
    shared reader, so callers may fall back to their line parser.

    :param return_scan_stats: when true, return ``(frame, CsvScanStats)`` so the
        scan can reuse this detection for ``input.min``/``input.max`` keys and
        chunk planning instead of scanning the header a second time.
    :param scan_max_bytes: when set and the loose file is no larger, the scan
        performs a full clean first (it already samples this many bytes), so the
        raw is corrected once here instead of again at Run time.
    :param clean_dest: corrected ``@`` path for the scan clean; required with
        ``scan_max_bytes`` and owned by the caller's naming policy.
    """
    from csv_io.formats import config_text_params, init_input_cols

    p = Path(path)
    if not p.is_file():
        return (None, CsvScanStats()) if return_scan_stats else None
    cfg = dict(cfg_in or {})
    text_type = cfg.get("text_type") or ""
    params = config_text_params(
        text_type,
        p,
        instrument.column_formats,
        default_parts=instrument.format_parts_select(text_type) if text_type else None,
    )
    params["head_path"] = str(p)  # the instrument's clean_fmt may normalise the head from these bytes
    if not params:
        return (None, CsvScanStats()) if return_scan_stats else None
    cfg.setdefault("text_type", text_type)
    cfg.update({key: value for key, value in params.items() if key in ("header", "dtype", "skiprows")})
    if encoding:
        cfg["encoding"] = encoding
    if sep:
        cfg["delimiter"] = sep
    cfg = init_input_cols(cfg)
    columns = tuple(cfg["dtype_out"].names)
    stats = dataclasses.replace(_file_scan_stats(p, cfg.get("skiprows"), columns), path=p)
    read_args = {
        "dtype": cfg["dtype_raw"],
        "names": cfg["cols"],
        "skiprows": cfg["skiprows"],
        "header": None,
        "usecols": cfg["dtype"].names,
        "index_col": False,
        "skipinitialspace": True,
    }
    if encoding:
        read_args["encoding"] = encoding
    if cfg.get("delimiter"):
        read_args["delimiter"] = cfg["delimiter"]
    # Full clean during the scan for files no larger than the density sample:
    # the bytes are already read, and the raw disappears from Run's work.
    edge_path = p
    if (
        scan_max_bytes is not None
        and clean_dest is not None
        and stats.file_size is not None
        and stats.file_size <= scan_max_bytes
        and (clean_fmt := getattr(instrument, "clean_fmt", None)) is not None
    ):
        from csv_io import clean

        dest = clean_dest(p)
        try:
            fmt = clean_fmt(params, sep=cfg.get("delimiter") or ",", ncols=len(cfg["cols"]))
            # the cleaner owns skiprows (its fmt may normalise the head ⇒ a new head height)
            df = clean.clean_csv(
                p, fmt=fmt, dest=dest, **{k: v for k, v in read_args.items() if k != "skiprows"}
            )
            loaded = None if df.empty else instrument.loaded_row(df, cfg)
            frame = loaded if isinstance(loaded, pd.DataFrame) else None
            stats = dataclasses.replace(
                stats,
                path=dest,
                corrected=True,
                skiprows=len(fmt.head_lines) if getattr(fmt, "head_lines", None) else stats.skiprows,
            )
            return (frame, stats) if return_scan_stats else frame
        except Exception:
            lf.debug("read_csv_io: scan clean failed for {}; reading edges", p, exc_info=True)
            edge_path = dest if dest.is_file() else p
            stats = dataclasses.replace(
                _file_scan_stats(edge_path, cfg.get("skiprows"), columns), path=edge_path
            )
    try:
        df = extract_csv_io(edge_path, **read_args)
        loaded = None if df is None or df.empty else instrument.loaded_row(df, cfg)
        frame = loaded if isinstance(loaded, pd.DataFrame) else None
        return (frame, stats) if return_scan_stats else frame
    except Exception:
        lf.debug("read_csv_io failed for {}", p, exc_info=True)
        return (None, stats) if return_scan_stats else None


def _interpolate_duplicates(time: np.ndarray) -> np.ndarray:
    """Give rows sharing a timestamp distinct sub-second values inside their gap.

    The plot keeps every row of a burst recorded with one-second resolution
    (``corr_time_mode="interpolate_dup_time"``), but the xarray index must stay unique:
    each run is spread over the gap to the next distinct stamp, never crossing it.
    The offsets are rounded and added as integers: in float64 a nanosecond is
    below the resolution of an epoch value (≈9.5e17 ns) and would be lost.
    """
    ns = time.astype("datetime64[ns]").astype(np.int64)
    change = np.flatnonzero(np.r_[True, ns[1:] != ns[:-1], True])  # run starts + sentinel
    counts = np.diff(change)
    if counts.size == 0 or counts.max() == 1:  # every stamp distinct
        return time
    ends = change[1:]
    first = ns[change[:-1]]
    nxt = np.where(ends < ns.size, ns[np.minimum(ends, ns.size - 1)], first + 1_000_000_000)
    gap = nxt - first  # ≤ 0 when the next stamp goes backward (a damaged row)
    step = np.maximum(1.0, gap / counts)
    gid = np.repeat(np.arange(counts.size), counts)
    pos = np.arange(ns.size) - np.repeat(change[:-1], counts)
    offset = np.rint(pos * step[gid]).astype(np.int64)
    limit = np.where(gap[gid] > 1, gap[gid] - 1, offset)  # never reach the next stamp
    return (ns + np.minimum(offset, limit)).astype("datetime64[ns]")


def csv_process(
    df: pd.DataFrame,
    cfg_in: Mapping[str, Any],
    t_prev=None,
    *,
    first_last_row: bool = False,
    path_save_diagnostics=None,
    stage_cb: Callable[[], None] | None = None,
) -> tuple[pd.DataFrame | None, pd.Series | None]:
    """Apply the configured row processor, correct Time and filter bad rows.

    :param df: input chunk.
    :param cfg_in: loader configuration (``fun_proc_loaded``, ``dtype_out``,
        ``time_ranges`` and ``time_corr`` fields).
    :param t_prev: tail of the previous chunk, prepended for continuity.
    :param first_last_row: edge mode — skip correction/refusal.
    :param path_save_diagnostics: optional NPZ path for time diagnostics.
    :param stage_cb: optional progress hook before time correction.
    :raises NoTimeSelectedError: when every timestamp is outside ``time_ranges``.
    """
    if df is None or getattr(df, "empty", False) or len(df) == 0:
        return None, t_prev
    n_overlap = 2 * int(np.ceil(cfg_in["fs"])) if cfg_in.get("fs") else 50
    b_overlap = t_prev is not None
    try:
        df_cnv = cfg_in["fun_proc_loaded"](df, cfg_in)
    except Exception:
        if first_last_row:
            lf.debug(
                "csv_process: fun_proc_loaded failed in first_last_row mode — return None edges",
                exc_info=True,
            )
            return None, t_prev
        raise
    try:
        date = df_cnv.Time
        df = df_cnv
        # lf.debug("converted csv columns with time correction{}", log_init.context_tag("file"))
    except AttributeError:
        lf.debug("time correction (Time column only){}", log_init.context_tag("file"))
        date = df_cnv

    if b_overlap:
        date = pd.concat([t_prev, date])
    if stage_cb:
        stage_cb()
    # ``corr_time_mode=False`` is the explicit "mask only" mode: no snapping and
    # no diagnostics.  ``"interpolate_dup_time"`` (plot) also never snaps - every row is
    # kept and equal stamps are spread apart below.  Keep the historical
    # True/string behavior unchanged.
    mode = cfg_in.get("corr_time_mode")
    process = (
        False if first_last_row or mode is False or mode == "interpolate_dup_time" else not first_last_row
    )
    time_cor, b_ok = time_corr.time_corr(
        date,
        cfg_in,
        process=process,
        diag_first=t_prev.shape[0] if b_overlap else 0,
        path_save_diagnostics=path_save_diagnostics if process is not False else None,
    )
    if b_overlap:
        overlap = t_prev.shape[0]
        time_cor = time_cor[overlap:]
        b_ok = b_ok[overlap:]

    time_arr = np.asarray(time_cor, dtype="datetime64[ns]")
    b_filtered = ~np.asarray(b_ok, dtype=bool) & ~np.isnat(time_arr)
    ranges = time_corr.parse_time_ranges(cfg_in.get("time_ranges"))
    out_of_range = np.zeros(time_arr.size, dtype=bool)
    if b_filtered.any() and ranges.size:
        out_of_range[b_filtered] = ~time_corr.make_range_mask(time_arr.view(np.int64)[b_filtered], ranges)
    bad_times = time_cor[out_of_range]
    if n_out := int(out_of_range.sum()):
        lf.info(
            "outside time range {:.1%} filtered out{}: {:s}",
            n_out / b_ok.size,
            log_init.context_tag("file"),
            _compress_times(bad_times, limit=10),
        )
    if not first_last_row and not b_ok.any() and bad_times.size:
        t_start = pd.Timestamp(bad_times.min())
        # Chunks are read in file order: once a whole chunk starts after the
        # last range bound, the rest of the file cannot come back in range.
        if ranges.size and ranges.size % 2 == 0 and not np.isnat(ranges[-1]):
            if t_start > ranges[-1] and isinstance(state := cfg_in.get("_state"), dict):
                state["past_end"] = True
        raise NoTimeSelectedError(
            f"No time selected: all {b_ok.size} points outside input.time_ranges"
            f"={time_corr.format_time_ranges(ranges)} "
            f"while file times start {t_start:%Y-%m-%d %H:%M:%S} UTC. "
            "Fix time_ranges in cfg_proc/run YAML or metadata."
        )

    t_prev = df.loc[df.index[-n_overlap:], "Time"]
    df_filt = df.loc[b_ok, list(cfg_in["dtype_out"].names)]
    time_filt = time_cor[b_ok]
    if cfg_in.get("corr_time_mode") == "interpolate_dup_time":  # display: equal stamps spread apart
        time_filt = _interpolate_duplicates(time_filt)
    if (dup_mask := pd.DatetimeIndex(time_filt).duplicated()).any():
        if cfg_in.get("corr_time_mode") == "interpolate_dup_time":
            # More rows than nanoseconds in the gap: unspreadable, but display must not fail.
            lf.warning(
                "{} duplicate time(s) left after spreading; keeping the first",
                int(dup_mask.sum()),
                log_init.context_tag("file"),
            )
            df_filt, time_filt = df_filt[~dup_mask], time_filt[~dup_mask]
        else:
            raise ValueError(
                f"csv_process: {int(dup_mask.sum())} duplicate time(s) after b_ok filter. "
                f"First dup at index {int(dup_mask.argmax())}"
            )
    df_filt = df_filt.set_index(time_filt).rename_axis("Time")
    return df_filt, t_prev
