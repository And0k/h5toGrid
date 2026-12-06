import io
import re
import sys
from collections import namedtuple
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import update_wrapper
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from csv_io import correct as csv_io_correct
from csv_io import formats as csv_formats
from csv_io import read as csv_read

# My
from data_layout import archive_paths as dlap
from meta_finder.discovery import search_csv_files as _search_csv_files
from meta_finder.instruments import tcm as tcm_instrument
from utils import init, log_init

from . import _constants, format, paths, policy, stage_ctx

lf = log_init.LoggingStyleAdapter(__name__)

# Number of header rows preserved in a corrected TCM file.
_N_KEEP_HEADER_ROWS: int = 3

# Re-exported generic primitives; local wrappers supply TCM's instrument spec.
NoTimeSelectedError = csv_read.NoTimeSelectedError
range_message = csv_read.range_message
loaded_tcm = tcm_instrument.loaded_tcm
loaded_corr = tcm_instrument.loaded_corr
mod_name = tcm_instrument.mod_name
correct_txt = csv_io_correct.correct_txt
format_parts_all = tcm_instrument.format_parts_all


def init_input_cols(cfg_in=None):
    """Configure pandas/numpy columns for the TCM column formats."""
    return csv_formats.init_input_cols(cfg_in)


def _text_line_regex_from_parts(parts):
    """Build the TCM line regex from selected format groups."""
    return csv_formats.text_line_regex_from_parts(parts, tcm_instrument.column_formats)


def format_parts_select(text_type):
    """Default TCM column groups for *text_type*."""
    return tcm_instrument.format_parts_select(text_type)


def format_parts_select_raw(file_path, max_bad_top_rows=100, min_good_cols=12, sep=","):
    """Detect TCM column groups in *file_path*."""
    return csv_formats.format_parts_select_raw(
        Path(file_path),
        tcm_instrument.column_formats,
        max_bad_top_rows,
        min_good_cols,
        sep,
        _open_text_stream,
    )


def config_text_params(text_type, file_path=None):
    """Return TCM CSV header/dtype/regex/skiprows for one file."""
    return csv_formats.config_text_params(
        text_type,
        Path(file_path) if file_path else None,
        tcm_instrument.column_formats,
        open_text=_open_text_stream,
        default_parts=tcm_instrument.format_parts_select(text_type) if text_type else None,
    )


def extract_csv_edges(path, mult=5, skiprows=0, chunksize=None, **read_csv_args):
    """Read first/last TCM CSV rows, including archive members."""
    return csv_read.extract_csv_io(
        Path(path), mult, skiprows, chunksize, open_seekable=_open_seekable_binary, **read_csv_args
    )


def csv_process(df, cfg_in, t_prev=None, *, first_last_row=False):
    """Apply TCM row loading, time correction and range filtering."""
    return csv_read.csv_process(
        df,
        cfg_in,
        t_prev,
        first_last_row=first_last_row,
        path_save_diagnostics=find_save_path(cfg_in),
        stage_cb=lambda: stage_ctx.set_sublevel("time_correction", "correcting timestamps"),
    )


def search_csv_files(path_in, *, trigger=None):
    """Discover TCM probes using the effective I/O extension policy."""
    return _search_csv_files(
        path_in, trigger=trigger, allowed_exts=policy.effective_data_exts(), instrument=tcm_instrument
    )


def estimate_n_chunks(
    path: Path,
    blocksize: int,
    skiprows: int = 0,
    *,
    sample_bytes: int = 1_000_000,
) -> int:
    """Estimate ``pd.read_csv`` chunk count by sampling first *sample_bytes*.

    Counts ``b'\\n'`` in the sample, extrapolates total data lines, divides by
    :param blocksize: .  O(1 MB) I/O regardless of file size — intended to seed the
    progress bar before the real iteration begins.

    Returns 1 when *blocksize* is falsy (no chunking) or 0 for empty files.
    Falls back to 1 on any OS-level read error.
    """
    if not blocksize:
        return 1
    try:
        if dlap.is_archive_composite(Path(path)):
            lf.debug("estimate_n_chunks: archive composite {} → 1 chunk", path)
            return 1
        file_size = path.stat().st_size
        if file_size == 0:
            return 0
        n = min(file_size, sample_bytes)
        with path.open("rb") as f:
            newlines = f.read(n).count(b"\n")
        if newlines == 0:
            return 1
        total_lines = round(file_size * newlines / n)
        data_lines = max(0, total_lines - skiprows)
        # Ceiling division: -(-a // b)
        return max(1, -(-data_lines // blocksize))
    except OSError:
        return 1


def _glob_to_regex(s: str) -> str:
    """Convert glob pattern to regex: * → .*?, ? → ., escape literal dots.

    Literal dots in the input pattern (e.g. file extension) are escaped to ``\\.``.
    ``?`` is replaced before ``*`` to avoid clobbering the ``?`` in ``.*?``.
    """
    # Escape dots that are literal in the input (e.g. file extension separator)
    s = s.replace(".", r"\.")
    s = re.sub(r"\?", ".", s)  # ? → . first
    s = re.sub(r"\*", ".*?", s)  # then * → .*?
    return s


# Default regex when input.path is a directory — matches inclinometer files (see _pattern_to_regex)
_DIR_DEFAULT_REGEX = r"i.*[0-9]+\.txt"


def _pattern_to_regex(name: str) -> str:
    """Interpret *name* as glob or regex, return a compiled regex string.

    Rules (see docs/project_developer_guide/CLI.md → "Path pattern interpretation"):

    - **Glob** if either: (a) *name* is not a valid regex, or (b) it is a
      valid regex but the dot before the file extension is **not** escaped
      (no ``\\`` immediately before that dot) **and** no explicit regex
      markers are present (see below).
    - **Regex** if the compiled pattern contains ``|`` alternation or is
      wrapped in a parenthesised group ``(...)``.
    - **Regex** otherwise (valid regex + extension dot escaped).

    Glob conversion delegates to :func:`_glob_to_regex`.  The extension dot
    is the **last** dot in the name that is followed by a non-empty suffix
    containing no dots — e.g. in ``file?.txt`` the dot before ``txt``.
    """
    # Try compiling as regex
    try:
        re.compile(name)
    except re.error:
        return _glob_to_regex(name)  # Not valid regex → glob

    # Valid regex — check for explicit regex markers after successful compile
    if "|" in name or (name.startswith("(") and name.endswith(")")):
        # Alternation or parenthesised group → regex
        return name

    # No explicit regex markers — check if the extension dot is escaped
    # Find last dot followed by extension (no further dots)
    dot_pos = name.rfind(".")
    if dot_pos > 0 and name[dot_pos - 1] != "\\":
        # Extension dot unescaped → treat as glob
        return _glob_to_regex(name)

    # Valid regex with escaped extension dot → use as-is
    return name


@contextmanager
def _open_binary_stream(path: Path):
    """Open *path* as a binary stream, including archive composites."""
    path = Path(path)
    if dlap.is_archive_composite(path):
        from meta_finder.utils_sys import open_archive_member

        split = dlap.split_archive_path(path)
        if split is None:
            raise ValueError(f"Not an archive composite path: {path}")
        with open_archive_member(*split) as f:
            yield f
    else:
        with path.open("rb") as f:
            yield f


@contextmanager
def _open_seekable_binary(path: Path):
    """Open *path* as a seekable binary stream (archive members are buffered)."""
    path = Path(path)
    if dlap.is_archive_composite(path):
        from meta_finder.utils_sys import read_archive_member_bytes

        split = dlap.split_archive_path(path)
        if split is None:
            raise ValueError(f"Not an archive composite path: {path}")
        with io.BytesIO(read_archive_member_bytes(*split)) as f:
            yield f
    else:
        with path.open("rb") as f:
            yield f


@contextmanager
def _open_text_stream(path: Path):
    """Open *path* as a UTF-8-SIG text stream, including archive composites."""
    with _open_binary_stream(path) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", errors="ignore") as f:
        yield f


def find_save_path(cfg_in, path_save: str = "corr_time_mode"):
    if not (p := Path(path_save)).is_absolute():
        base, stem = Path("."), None
        for field in ("file_cur", "text_path", "path"):
            if bv := cfg_in.get(field):
                base = Path(bv)
                stem = base.stem if field == "file_cur" else None
                break
        while not base.is_dir():
            base = base.parent
            # Diagnostics are cfg_proc outputs: anchor-relative ``cfg_proc/<name>``
            # (kept out of the raw data dir so scans never mix them with sources).
        raw = paths.find_dir_raw_absolute(base)
        p = raw / _constants.CFG_PROC_DIR_NAME / str(path_save)
        p.mkdir(parents=True, exist_ok=True)  # non-interactive: cfg_proc may not exist yet
        if stem:
            if len(parts := stem.split("@", 1)) == 2:  # put `@{pid}` after "dt"
                stem_npz = "_dt@".join(parts) if parts[0] else f"dt@{parts[-1]}"
            else:  # no `@{pid}` detected
                stem_npz = f"{stem}_dt"
            p = p / stem_npz
    return p


def csv_read_gen(
    files: Sequence[str | Path], first_last_row: bool = False, **cfg_in: Mapping[str, Any]
) -> Iterator[tuple[int, Path, pd.DataFrame | None]]:
    """
    Reads csv to pandas DataFrame in chunks
    Calls `cfg_in['fun_proc_loaded']()` (if specified)
    Calls `time_corr()`: corrects/checks Time (with arguments defined in cfg_in fields)
    Sets Time as output dataframe index
    :param files: list of file names for a single probe
    :param first_last_row: returned `df` will have only edge csv rows and other rows will not be read from csv
    :param cfg_in: contains fields for arguments of `pandas.read_csv()` correspondence:
    - names=cfg_in['cols'][cfg_in['cols_load']]
    - usecols=cfg_in['cols_load']
    - on_bad_lines=cfg_in['on_bad_lines']
    - comment=cfg_in['comment']
    - chunksize=cfg_in['blocksize']
    Other arguments corresponds to fields with same name:
    - dtype=cfg_in['dtype']
    - delimiter=cfg_in['delimiter']
    - converters=cfg_in['converters']
    - skiprows=cfg_in['skiprows']

    Also cfg_in has fields:
    - dtype_out: numpy.dtype, which "names" field used to determine output columns
    - fun_proc_loaded: None or Callable[
    [Union[pd.DataFrame, np.array], Mapping[str, Any], Optional[Mapping[str, Any]]],
    Union[pd.DataFrame, pd.DatetimeIndex]]

    See also `time_corr()` for used fields.  Non-edge calls set `_grid_state.align_chunks`, so the first
    estimated frequency is locked for every chunk of this call and all chunks share `GRID_ORIGIN_NS`.

    :yield: tuple (i1_path, i_chunk, path, df_filt) where
    - i1_path: 1-based counter of yielded data,
    - i1_chunk: 1-based counter of chunks,
    - path: file name,
    - df_filt: dataframe with time index and only columns listed in `cfg_in['dtype_out']`.names
    """

    read_csv_args_to_cfg_in = {
        "dtype": "dtype_raw",
        "names": "cols",
        "on_bad_lines": "on_bad_lines",
        "comment": "None",
        "delimiter": "delimiter",
        "converters": "converters",
        "skiprows": "skiprows",
        "chunksize": "blocksize",  # load in chunks
        "encoding": "encoding",
    }
    read_csv_args = {arg: cfg_in[key] for arg, key in read_csv_args_to_cfg_in.items() if key in cfg_in}
    read_csv_args.update({"skipinitialspace": True, "usecols": cfg_in["dtype"].names, "header": None})
    # Removing "ParserWarning: Both a converter and dtype were specified for column k..."
    if read_csv_args["converters"]:
        read_csv_args["dtype"] = {
            k: v[0]
            for i, (k, v) in enumerate(read_csv_args["dtype"].fields.items())
            if i not in read_csv_args["converters"]
        }

    def _pause_point() -> None:
        try:
            from tcm_gui.progress_bridge import get_runtime

            if (rt := get_runtime()) and (gate := getattr(rt, "pause_gate", None)):
                gate.wait()
        except Exception:
            pass

    t_prev = None  #  not corrected part of previous time chunk for time_corr() filtering in csv_process()
    if not first_last_row:
        # Cross-chunk alignment: first estimated frequency is locked for the probe; every
        # chunk/segment snaps to GRID_ORIGIN_NS.  The probe loop owns/reset this state per probe.
        cfg_in.setdefault("_grid_state", {}).setdefault("align_chunks", True)
    for i1_path, path in enumerate(files, start=1):
        _pause_point()
        # Save params that are needed below to extract date in `csv_process()`
        cfg_in["file_cur"] = Path(path)
        cfg_in["file_stem"] = cfg_in["file_cur"].stem
        cfg_in["n_rows"] = 0  # number of file rows loaded
        cfg_in["time_raw_st"] = None  # can be set after time is calculated (in csv_specific_proc)

        for i_retry in [False, True]:  # try again on ParserError with tuned loading parameters
            try:
                if first_last_row:
                    # Yield only 1st and last rows (metadata)
                    df = extract_csv_edges(path, mult=5, **read_csv_args)

                    df_filt, t_prev = csv_process(df, cfg_in, t_prev, first_last_row=True)
                    cfg_in["n_rows"] = float("nan")  # we don't know number of rows available
                    yield i1_path, 1, path, df_filt  # i1_chunk = 1 (caller expect 1st chunk)

                else:
                    # Normal loading
                    with _open_binary_stream(path) as _src:
                        for i1_chunk, df in enumerate(
                            pd.read_csv(_src, **read_csv_args, index_col=False), start=1
                        ):
                            _pause_point()
                            try:
                                df_filt, t_prev = csv_process(df, cfg_in, t_prev)
                            except ValueError as exc:
                                if not isinstance(exc, NoTimeSelectedError) and "No time selected" not in str(
                                    exc
                                ):
                                    raise
                                lf.info("Skipping empty chunk (all outside time range): {}", exc)
                                cfg_in.setdefault("_state", {})["no_time_exc"] = exc
                                cfg_in["n_rows"] += len(df)
                                continue
                            cfg_in["n_rows"] += len(df)
                            cfg_in.setdefault("_state", {})["no_time_exc"] = None
                            if df_filt is None:
                                continue
                            yield i1_path, i1_chunk, path, df_filt
                break
            except pd.errors.ParserError:  # for example NotImplementedError if bad file
                if (
                    read_csv_args["on_bad_lines"] not in ("warn", "skip")
                    or read_csv_args.get("engine") != "python"
                ):
                    lf.exception('Trying set [in].on_bad_lines = "warn" and retry\n')
                    read_csv_args["on_bad_lines"] = "warn"
                    read_csv_args["engine"] = "python"
                else:
                    lf.exception("Failed loading file")

            # lf.exception('If file "{}" have no data try to delete it?', paths)

        # Generate final consolidated diagnostics plot from accumulated NPZ.
        # save_time_corr_diagnostics merges chunks via append-merge; the plot
        # is produced once here (t_obs_ns=None → sample-index x-axis, correct
        # for the merged multi-chunk index offsets).
        if npz_path := cfg_in.pop("_diag_npz_path", None):
            try:
                from csv_io.plot_time_corr_diagnostics import plot_time_corr_diagnostics

                plot_time_corr_diagnostics(Path(npz_path), t_obs_ns=None, path_save=None)
            except Exception:
                lf.debug("Final diagnostics plot not saved", exc_info=True)


def correct_raw_files(
    csv_files: list[Path],
    text_type: str,
    text_line_regex: bytes | None = None,
    skiprows: int | None = None,
    pid: str = "",
) -> tuple[list[Path], dict]:
    """Correct raw (non-``@``-prefixed) files and return loading params.

    Already-corrected (``@``-prefixed) files pass through unchanged.
    ``search_csv_files`` already filters out originals when corrected versions
    exist, so this function simply corrects each raw file it receives.

    When all files are ``@``-prefixed, no detection happens and *params* is
    empty — the caller should then detect from the first corrected file
    via :func:`config_text_params`.

    :param csv_files: file list for a single probe (from ``search_csv_files``).
    :param text_type: probe model letter (``'i'``, ``'p'``, etc.).
    :param text_line_regex: regex bytes for ``correct_txt`` sub_str_list.
        If ``None``, derived per-file from :func:`config_text_params`.
    :param skiprows: total header rows in raw file.  The corrected file keeps
        only the last ``_N_KEEP_HEADER_ROWS`` of them.
    :param pid: probe column ID (e.g. ``"i67"``) for log messages.
    :return: ``(corrected_paths, params)`` where *params* contains
        ``header``, ``dtype``, ``skiprows``, ``text_line_regex`` from the first
        successful detection.  Empty dict when no raw files were corrected.
    """
    parent = csv_files[0].parent if csv_files else Path(".")
    paths_corrected: list[Path] = []
    params: dict = {}
    n_raw_corrected = 0

    for f in csv_files:
        is_archive = dlap.is_archive_composite(Path(f))
        if f.stem.startswith("@") or is_archive:
            if is_archive:
                lf.debug("correct_raw_files: archive composite {} passed through unchanged", f)
            paths_corrected.append(f)
            continue

        n_raw_corrected += 1

        # Derive regex per-file (each file may have different column layout)
        if text_line_regex is None:
            file_params = config_text_params(text_type, f)
            file_regex = file_params["text_line_regex"]
            file_skiprows = file_params.get("skiprows", cfg_default["in"]["skiprows"])
        else:
            file_regex = text_line_regex
            file_skiprows = skiprows if skiprows is not None else cfg_default["in"]["skiprows"]
            file_params = {"text_line_regex": file_regex, "skiprows": file_skiprows}

        # Capture first detection for caller (avoids re-detection)
        if not params:
            params = file_params

        # Keep only last _N_KEEP_HEADER_ROWS header rows in corrected file
        n_keep = _N_KEEP_HEADER_ROWS
        header_rows = range(max(0, file_skiprows - n_keep), file_skiprows) if file_skiprows else 0

        _, file_out = mod_name(f.name, parse=True, add_prefix="@")
        corrected = correct_txt(
            f,
            dir_out=parent,
            mod_file_name=lambda _, path=file_out: path,
            sub_str_list=[file_regex, b"^.+"],
            binary_mode=False,
            header_rows=header_rows,
        )
        paths_corrected.append(corrected)

    n_corrected = n_raw_corrected
    # Safety-net: deduplicate (e.g. when search_csv_files counterpart detection
    # was bypassed or failed — prevents loading the same data twice)
    paths_corrected = list(dict.fromkeys(paths_corrected))
    probe_label = f" for {pid}" if pid else f" for text_type={text_type}"
    if n_corrected:
        lf.info("Corrected {:d} file{:s}{:s}", n_corrected, "" if n_corrected == 1 else "s", probe_label)
    else:
        lf.info("No raw files to correct{:s} (all already @-prefixed)", probe_label)
    return paths_corrected, params


#############################################################################################################
# Inclinometer file format and other parameters
cfg_default = {
    "in": {
        "delimiter": ",",  # \t not specify if need "None" useful for fixed length format
        "skiprows": 3,  # ignore this number of top rows both in preliminary correction and read_csv
        "on_bad_lines": "warn",  #'error',
        # '--min_date', '07.10.2017 11:04:00',  # not output data < min_date
        # '--max_date', '29.12.2018 00:00:00',  # UTC, not output data > max_date
        "blocksize": 500_000,  # 5M caused _ArrayMemoryError on 2nd probe (76 MiB alloc fails after first probe consumed heap)
        "b_interact": "0",
        "csv_specific_param": {
            "invert_magnetometer": True,
            # Bad time correction
            #     'time_shift': {
            #         'dt0': '0s',
            #         'time_st': None,                    # needed start time or it will be taken from existed bad time
            #         'time_en': '2023-07-24T13:10:00',   # required
            #         'time_raw_en': '2023-07-19T23:31:10',    # required if not linear_len and not time_raw_en
            #         'dt_end': None,  # can specify this (time_en - time_raw_en) interval instead time_en & bad
            #
            #         'linear_len': 16404000  # replace time using linear increased values of this length
            #         # (instead of linear transformation of existed values)
            #     }
        },
        "dt_max_interp_err": pd.Timedelta("15s"),  # 11s = (1.5s)*(time_en - time_st)/(time_end_bad - time_st)
        "dt_interp_between": pd.Timedelta("1.5s"),  # default
        "encoding": "CP1251",  # read_csv() encoding parameter
        "max_text_width": 1000,  # used here to get sample for dask that should be > max possible row length
        # '--dt_from_utc_seconds', str(cfg['in']['dt_from_utc'][probe].total_seconds()),
        # '--fs_float', str(p_type[cfg['in']['probes_prefix']]['fs']),  # f'{fs(probe, file_in.stem)}',
        # 'corr_time_mode': True,  # to make sorted index: required to can process loaded data as timeseries by dask
        "text_type": None,
        "text_line_regex": None,
        "dt_from_utc": 0,
        "fun_proc_loaded": loaded_tcm,
    },
    # 'out':     {},
    # 'filter':  {},
    "program": {
        "log_file_name": "tcm_csv.log",
        "verbose": "INFO",
        # 'dask_scheduler': 'synchronous'
    },
}


def load_from_csv_gen(
    csv_files_dict,
    cfg_in: Mapping[str, Any],
    cfg_in_probe: Mapping[str, Any] | None = None,
    skip_for_meta: Callable[[Any], bool] | None = None,
    return_=None,
) -> Iterator[tuple[pd.DataFrame, tuple[int, Any, Path]]]:
    """
    Generate (DataFrame, metadata) tuples from corrected CSV files.

    Iterates probes in insertion order of ``csv_files_dict``, processing each CSV
    after optional raw-file correction via ``correct_raw_files()``.  Yields one
    tuple per CSV chunk (or per file when ``blocksize`` is not set).

    :param csv_files_dict: ``{(text_type, number): [Path, ...]}`` mapping from
        ``search_csv_files()`` or ``discover_probes()``.
    :param cfg_in: input configuration merged over ``cfg_default["in"]``.  Key fields:
        ``path`` (str/Path, required), ``fun_proc_loaded`` (callable for post-load
        column processing), ``text_type`` (str, optional — selects pre-defined
        ``header``/``dtype``/``text_line_regex`` via ``config_text_params()``),
        ``blocksize`` (int, optional — enables chunked reading),
        ``csv_specific_param`` (dict, optional — oneliner corrections),
        ``fun_date_from_filename`` (str expression or callable, optional),
        ``min_date``/``max_date``/``date_to_from`` (time-range controls).
        ``corr_time_mode`` - see corresponding parameter in :func:`time_corr`.
    :param cfg_in_probe: optional ``{pid: overrides}`` dict; per-probe overrides
        merged into ``cfg_in`` for each pid during iteration.
    :param skip_for_meta: optional ``Callable[(i1_pid, pid, path)] -> bool``;
        returns ``True`` to skip a file (yields ``(None, meta)`` for it).
    :param return_: controls output mode:
        - ``None`` — yield all data normally.
        - ``"files_list"`` — yield ``(None, meta)`` for every file without loading.
        - ``"first_last_row"`` — yield only first & last row of each CSV.
    :yields: ``(df, (i1_pid, pid, path_csv))`` where:
        - ``df``: ``DataFrame`` (or ``None`` in short-circuit modes).
        - ``i1_pid``: 1-based probe index in ``csv_files_dict`` iteration order.
        - ``pid``:  probe identifier string (e.g. ``"i_R_01"``).
        - ``path_csv``: ``Path`` of the loaded (corrected) CSV file.

    Chunks whose every timestamp falls outside ``input.time_ranges`` are skipped
    (see :func:`csv_read_gen`); the per-chunk ``NoTimeSelectedError`` is
    re-raised only when **no** chunk in the whole input yields in-range data
    (and not in ``first_last_row`` mode, which never refuses).
    """
    if (n_probes := len(csv_files_dict)) == 0:
        lf.warning("No raw files {:s} found!", str(cfg_in["path"]))
        sys.exit(init.ExitStatus.failure)

    # Optional return file list without any processing or configure to return only edge rows
    if return_:
        if "files_list" in return_:
            lf.info("{:d} probes has raw files to process...", n_probes)
            for i1_pid, ((text_type, number), paths_csv) in enumerate(csv_files_dict.items(), start=1):
                for path_csv in paths_csv:
                    yield (
                        None,
                        (
                            i1_pid,
                            format.pcid_from_parts(model=text_type, number=number),
                            path_csv,
                        ),
                    )
            return
        first_last_row = "first_last_row" in return_
    else:
        first_last_row = False

    cfg_in = {**cfg_default["in"], **cfg_in}

    # Converting loaded columns configuration

    # Function for getting main fields after dataframe loaded from csv. Can be appended so overwritten below
    # - extract date from file name if needed
    if cfg_in.get("fun_date_from_filename") and isinstance(cfg_in["fun_date_from_filename"], str):
        cfg_in["fun_date_from_filename"] = eval(
            compile("lambda file_stem, century=None: {}".format(cfg_in["fun_date_from_filename"]), "", "eval")
        )
    # - additional calculation in read_csv() if needed
    if cfg_in.get("fun_proc_loaded") is None:
        # Default time processing after loading by dask/pandas.read_csv()
        if "coldate" not in cfg_in:  # if Time includes Date then we will just return it
            cfg_in["fun_proc_loaded"] = lambda a, cfg_in, dummy=None: a[cfg_in["col_index_name"]]
        else:  # else will return Time + Date
            cfg_in["fun_proc_loaded"] = lambda a, cfg_in, dummy=None: (
                a["Date"] + np.array(np.int32(1000 * a[cfg_in["col_index_name"]]), dtype="m8[ms]")
            )

    if cfg_in["csv_specific_param"]:
        # Split 'csv_specific_param' fields into two parts for :
        # 1. loaded_corr() - oneliner operations ('fun', 'add'), and rest embed into
        # 2. cfg_in['fun_proc_loaded']()
        arg_loaded_corr = {}
        arg_fun_proc_loaded = {}
        for k, v in cfg_in["csv_specific_param"].items():
            (arg_loaded_corr if k.rsplit("_", 1)[-1] in ("fun", "add") else arg_fun_proc_loaded)[k] = v
        arg_fun_proc_loaded = {"csv_specific_param": arg_fun_proc_loaded} if arg_fun_proc_loaded else {}
        arg_loaded_corr = {"csv_specific_param": arg_loaded_corr} if arg_loaded_corr else {}

        # Update `cfg_in['fun_proc_loaded']` incorporating these two types of operations in our `read_csv()
        fun_proc_loaded = cfg_in["fun_proc_loaded"]

        def fun_loaded_and_loaded_corr(a, cfg_in):
            result = fun_proc_loaded(a, cfg_in=cfg_in, **arg_fun_proc_loaded)
            b = loaded_corr(result, cfg_in, **arg_loaded_corr)
            return b

        # Preserve the attributes of fun_proc_loaded
        update_wrapper(fun_loaded_and_loaded_corr, fun_proc_loaded)
        cfg_in["fun_proc_loaded"] = fun_loaded_and_loaded_corr

    # Loading files of corrected format and processing their data
    lf.debug(
        "{:d} probe{:s}{}...",
        n_probes,
        "" if n_probes == 1 else "s",
        f" by chunks of {b} counts" if (b := cfg_in.get("blocksize")) else "",
    )
    _any_yielded = False  # True once any real (non-empty) chunk reaches the caller
    _no_time_exc: ValueError | None = None  # last "No time selected" chunk-level refusal
    for i1_pid, ((text_type, number), paths_csv) in enumerate(csv_files_dict.items(), start=1):
        pid = format.pcid_from_parts(model=text_type, number=number)  # probe_type = "i"
        if skip_for_meta:
            # Skip specific files
            paths_csv_orig, paths_csv, paths_csv_old = paths_csv, [], []
            for path in paths_csv_orig:
                if skip_for_meta((i1_pid, pid, path)):
                    paths_csv_old.append(path)
                else:
                    paths_csv.append(path)
            if paths_csv_old:
                skipped_count = len(paths_csv_old)
                lf.warning('Skipped loading {:d} CSV files for present "{:s}" data', skipped_count, pid)
                yield None, (i1_pid, pid, paths_csv_old)
                if not paths_csv:
                    continue

        cfg_in_cur = {**cfg_in, "files": paths_csv}
        if cfg_in_probe and pid in cfg_in_probe:
            cfg_in_cur.update(cfg_in_probe[pid])
        init.update_cfg_time_ranges(cfg_in_cur, cfg_in_cur.get("min_date"), cfg_in_cur.get("max_date"))
        if cfg_in_cur.get("date_to_from"):
            t_to, t_from = cfg_in_cur["date_to_from"][:2]
            cfg_in_cur["dt_from_utc"] = t_from - t_to
            lf.warning(
                "Time shift to {} from {} will be performed ({} hours)",
                *cfg_in_cur["date_to_from"],
                -cfg_in_cur["dt_from_utc"],
            )

        # Correct raw files — already-corrected @-files pass through unchanged.
        paths_csv, _ = correct_raw_files(
            paths_csv,
            text_type=text_type,
            text_line_regex=cfg_in.get("text_line_regex"),
            pid=pid,
        )
        cfg_in_cur["files"] = paths_csv

        # Build base loading config (without column layout — that's per-file)
        cfg_in_base = {**cfg_in_cur}
        cfg_in_base.pop("header", None)
        cfg_in_base.pop("dtype", None)
        cfg_in_base.pop("skiprows", None)

        # Load each file with its own column detection.
        # Different files in the same probe group may have different column
        # counts (e.g. older 15-col vs newer 16-col pressure probes).
        n_paths = len(paths_csv)
        # Probe-scoped grid state: same locked frequency for every file/chunk of this probe.
        grid_state: dict[str, Any] = {"align_chunks": not first_last_row}
        for i1_path, path_csv in enumerate(paths_csv, start=1):
            file_params = config_text_params(text_type, path_csv)
            cfg_text_specific = init_input_cols(
                {
                    **cfg_in_base,
                    **{k: v for k, v in file_params.items() if k in ("header", "dtype", "skiprows")},
                }
            )
            # Shared mutable state: ``csv_read_gen`` receives a **kwargs copy, so
            # a chunk-level all-outside verdict must travel through a nested dict.
            file_state: dict[str, Any] = {}
            cfg_in_file = {
                **cfg_in_base,
                **cfg_text_specific,
                "files": [path_csv],
                "_state": file_state,
                "_grid_state": grid_state,
            }

            for _, i1_chunk, chunk_path, df in csv_read_gen(**cfg_in_file, first_last_row=first_last_row):
                if not first_last_row:
                    lf.debug(
                        "{: >2}.{:d} {:s} {:s}loading...",
                        i1_pid,
                        i1_chunk if cfg_in_file.get("blocksize") else "",
                        path_csv.name,
                        f" {i1_path}/{n_paths} " if n_paths > 1 else "",
                    )
                if df is None:
                    if i1_chunk == 1:
                        lf.warning("Not processed (empty) {}", path_csv.name)
                    continue
                _any_yielded = _any_yielded or bool(len(df))
                yield df, (i1_pid, pid, path_csv)
            # Remember a per-file all-outside verdict; a later successful chunk
            # clears it (csv_read_gen resets the marker after every processed chunk).
            if (exc := file_state.get("no_time_exc")) is not None:
                _no_time_exc = exc

    # Only when the *whole* input produced no in-range chunk do we keep the
    # time_ranges refusal; individual empty chunks were already skipped above.
    if not first_last_row and not _any_yielded and _no_time_exc is not None:
        raise _no_time_exc


# Per-pcid discovered file pair: raw (original) and corrected (@-prefixed).
# Either field may be None — never both (that would mean no file at all).
ProbeFiles = namedtuple("ProbeFiles", "raw corrected")


if __name__ == "__main__":

    def main():
        filenames_default = "*.txt"
        if len(sys.argv) > 1:
            dir_in, raw_re_ptn_file = sys.argv[1].split("*", 1)
            dir_in = Path(dir_in)
            raw_re_ptn_file = f"*{raw_re_ptn_file}" if raw_re_ptn_file else filenames_default
            lf.info(
                "Searching config file and input files in {:s} (default mask: {:s})", dir_in, raw_re_ptn_file
            )
        else:
            dir_in = Path.cwd().resolve()
            raw_re_ptn_file = filenames_default
            lf.info(
                "No command line arguments given => searching for {:s} input files and config in current dir",
                raw_re_ptn_file,
            )

        cfg_in = {"path": Path(dir_in) / raw_re_ptn_file}
        for i1_pid, pid, paths_csv, d in load_from_csv_gen(cfg_in):
            print(d.compute())
            # todo

    main()
