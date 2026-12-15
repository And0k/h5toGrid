"""Generic CSV column-layout detection and pandas/numpy reader configuration."""

from __future__ import annotations

import re
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from utils import init, log_init

lf = log_init.LoggingStyleAdapter(__name__)

# Detection result per file version: every chunk/page of one file must not
# rescan the header or repeat the same fallback message.  Bounded FIFO.
_TEXT_PARAMS_CACHE: dict[tuple, dict[str, Any]] = {}
_TEXT_PARAMS_CACHE_MAX = 64


@dataclass(frozen=True)
class ColumnFormats:
    """Instrument column-format ownership.

    :param parts: format key -> ``{"regex": bytes, "dtype": str}``.
    :param aliases: alternative header/group text -> canonical format key.
    :param default_skiprows: header rows used when detection fails.
    """

    parts: Mapping[str, Mapping[str, Any]]
    aliases: Mapping[str, str] = field(default_factory=dict)
    default_skiprows: int = 3


def init_input_cols(cfg_in: MutableMapping[str, Any] | None = None) -> MutableMapping[str, Any]:
    """Append/modify *cfg_in* with pandas/numpy column-loading parameters.

    The accepted fields mirror the historical TCM loader: ``header``/``cols``,
    ``dtype``, ``converters``, ``cols_load``, ``coltime``/``coldate``.  The
    returned mapping gains ``cols``, ``cols_load``, ``dtype_raw``, ``dtype`` and
    ``dtype_out``.
    """
    if cfg_in is None:
        cfg_in = {}
    init.set_field_if_no(cfg_in, "max_text_width", 2000)

    dtype_text_max = "|S{:.0f}".format(cfg_in["max_text_width"])

    if cfg_in.get("header"):
        cfg_in["cols"] = re.split(" *(?:(?:\n)|[\n, ]) *", cfg_in["header"])
    elif "cols" not in cfg_in:
        raise KeyError('Neither "cols" nor "header" specified in config.in — cannot determine column layout')

    cols_load_b = np.ones(len(cfg_in["cols"]), np.bool_)
    init.set_field_if_no(cfg_in, "comments", '"')

    b_was_no_dtype = "dtype" not in cfg_in
    if b_was_no_dtype:
        cfg_in["dtype"] = np.array([np.float64] * len(cfg_in["cols"]))
    elif isinstance(cfg_in["dtype"], str):
        cfg_in["dtype"] = np.array([np.dtype(cfg_in["dtype"])] * len(cfg_in["cols"]))
    elif isinstance(cfg_in["dtype"], list):
        numpy_cur_dtype = np.min_scalar_type(cfg_in["dtype"])
        numpy_cur_dtype_len = numpy_cur_dtype.itemsize / np.dtype((numpy_cur_dtype.kind, 1)).itemsize
        cfg_in["dtype"] = np.array(cfg_in["dtype"], f"|S{max(len(dtype_text_max), numpy_cur_dtype_len):.0f}")

    for col, col_name in (["coltime", "Time"], ["coldate", "Date"]):
        if col not in cfg_in:
            if col_name not in cfg_in["cols"]:
                col_name = col_name + "(text)"
            if col_name not in cfg_in["cols"]:
                continue
            cfg_in[col] = cfg_in["cols"].index(col_name)
        elif isinstance(cfg_in[col], str):
            cfg_in[col] = cfg_in["cols"].index(cfg_in[col])

    if "converters" not in cfg_in:
        cfg_in["converters"] = None
    elif cfg_in["converters"]:
        if not isinstance(cfg_in["converters"], dict):
            cfg_in["converters"] = cfg_in["converters"](cfg_in)
        if b_was_no_dtype:
            cfg_in["dtype"][cfg_in["coldate" if "coldate" in cfg_in else "coltime"]] = "datetime64[ns]"

    for i, s in enumerate(cfg_in["cols"]):
        if not s:
            cols_load_b[i] = 0
            cfg_in["cols"][i] = f"NotUsed{i}"
            continue
        b_i_not_in_converters = (i not in cfg_in["converters"]) if cfg_in["converters"] else True
        for suffix, dtype in (("(text)", dtype_text_max), ("(float)", None), ("(time)", "datetime64[ns]")):
            if (i_suffix := s.rfind(suffix)) > 0:
                cfg_in["cols"][i] = s[:i_suffix]
                if dtype is not None and cfg_in["dtype"][i] == np.float64 and b_i_not_in_converters:
                    cfg_in["dtype"][i] = dtype
                break

    if any(cfg_in.get("cols_load", [])):
        cols_load_b &= np.isin(cfg_in["cols"], cfg_in["cols_load"])
    else:
        cfg_in["cols_load"] = np.array(cfg_in["cols"])[cols_load_b]

    col_names_out = cfg_in["cols_load"].copy()
    cfg_in["cols_load"] = np.int32(
        [cfg_in["cols"].index(c) for c in cfg_in["cols_load"] if c in cfg_in["cols"]]
    )

    cfg_in["cols"] = np.array(cfg_in["cols"])
    cfg_in["dtype_raw"] = np.dtype({"names": cfg_in["cols"], "formats": cfg_in["dtype"].tolist()})
    cfg_in["dtype"] = np.dtype(
        {
            "names": cfg_in["cols"][cfg_in["cols_load"]],
            "formats": cfg_in["dtype"][cfg_in["cols_load"]].tolist(),
        }
    )

    b_index_exist = cfg_in.get("coltime") is not None
    if b_index_exist:
        init.set_field_if_no(cfg_in, "col_index_name", cfg_in["cols"][cfg_in["coltime"]])

    if "cols_loaded_save_b" in cfg_in:
        cfg_in["cols_loaded_save_b"] = np.bool_(cfg_in["cols_loaded_save_b"])
    else:
        cfg_in["cols_loaded_save_b"] = np.logical_not(
            np.array([cfg_in["dtype"].fields[n][0].char == "S" for n in cfg_in["dtype"].names])
        )
        if "coldate" in cfg_in:
            cfg_in["cols_loaded_save_b"][cfg_in["dtype"].names.index(cfg_in["cols"][cfg_in["coldate"]])] = (
                False
            )

    if b_index_exist and cfg_in["col_index_name"]:
        cfg_in["cols_loaded_save_b"][cfg_in["dtype"].names.index(cfg_in["col_index_name"])] = False

    if "cols_not_save" in cfg_in:
        b_cols_load_in_used = np.isin(cfg_in["dtype"].names, cfg_in["cols_not_save"], invert=True)
        if not np.all(b_cols_load_in_used):
            cfg_in["cols_loaded_save_b"] &= b_cols_load_in_used

    col_names_out = np.array(col_names_out)[cfg_in["cols_loaded_save_b"]].tolist() + cfg_in.get(
        "cols_save", []
    )
    cfg_in["dtype_out"] = np.dtype(
        {
            "formats": [
                cfg_in["dtype"].fields[n][0] if n in cfg_in["dtype"].names else np.dtype(np.float64)
                for n in col_names_out
            ],
            "names": col_names_out,
        }
    )
    return cfg_in


def _longest_common_prefix_len(s1: str, s2: str) -> int:
    """Length of the case-insensitive common prefix of *s1* and *s2*."""
    return sum(a == b for a, b in zip(s1.lower(), s2.lower())) if s1 and s2 else 0


def _valid_patterns(formats: ColumnFormats) -> list[tuple[str, str, int]]:
    """Expand format keys and aliases into ``(text, target_key, n_columns)``."""
    key_lengths = {key: len(key.split(",")) for key in formats.parts}
    patterns = []
    for full_key in formats.parts:
        n_cols = key_lengths[full_key]
        patterns.append((full_key, full_key, n_cols))
        patterns.append(
            (",".join(part.split("(")[0].strip() for part in full_key.split(",")), full_key, n_cols)
        )
    patterns.extend(
        (alias, target, key_lengths[target])
        for alias, target in formats.aliases.items()
        if target in key_lengths
    )
    return patterns


def format_parts_select_raw(
    file_path: Path,
    formats: ColumnFormats,
    max_bad_top_rows: int = 100,
    min_good_cols: int = 12,
    sep: str = ",",
    open_text=None,
):
    """Parse a CSV header and map its columns to format groups.

    :param file_path: file to inspect.
    :param formats: instrument-owned column formats and aliases.
    :param max_bad_top_rows: maximum header area lines to inspect.
    :param min_good_cols: minimum numeric columns for a data line.
    :param sep: field separator.
    :param open_text: optional ``path -> context manager[TextIO`` for archives.
    :return: ``(matched_keys, skiprows, header_line)``.
    """
    from itertools import islice

    data_line_pattern = re.compile(rf"^\s*\d+({sep}-?\d+(\.\d+)?){{{min_good_cols},}}")
    header_line_pattern = re.compile(rf"^\s*[a-zA-Z]\w*\s*({sep}\s*[a-zA-Z]\w*\s*){{{min_good_cols},}}$")
    header_line = None
    max_cols = data_cols = 0
    best_line = first_data_line = ""

    cm = open_text or (lambda path: path.open(encoding="utf-8-sig", errors="ignore"))
    with cm(file_path) as f:
        for skiprows, line in enumerate(islice(f, max_bad_top_rows)):
            if not (line := line.strip()):
                continue
            cols = line.split(sep)
            if len(cols) > max_cols:
                max_cols, best_line = len(cols), line
            if data_line_pattern.match(line):
                first_data_line = first_data_line or line
                if skiprows > 0:
                    data_cols = len(cols)
                    break
                continue
            if header_line_pattern.match(line):
                header_line = line
        else:
            lf.warning(
                "{}: no good data found in {} rows (row with {} max columns found)",
                file_path.name,
                max_bad_top_rows,
                max_cols,
            )
            header_line = None
        if max_cols < min_good_cols:
            lf.warning(
                "{}: no good data found in {} rows (row with {} max columns found, it is less than min useful: {})",
                file_path.name,
                max_bad_top_rows,
                max_cols,
                min_good_cols,
            )
            return [], None, max_bad_top_rows
        if not header_line:
            lf.debug(
                "{}: no header in {} row(s); sample row ({} field(s)): {!r}; "
                "a header needs >= {} names separated by {!r}",
                file_path.name,
                max_bad_top_rows,
                max_cols,
                (first_data_line or best_line)[:200],
                min_good_cols,
                sep,
            )
            return [], None, max_bad_top_rows

    header_cols = [col.strip() for col in header_line.split(sep)]
    if data_cols and len(header_cols) > data_cols:
        lf.warning(
            "{}: header has {} columns but data has {} — truncating header to match data",
            file_path.name,
            len(header_cols),
            data_cols,
        )
        header_cols = header_cols[:data_cols]

    return _map_header_to_parts(header_cols, formats), header_line, skiprows


def _map_header_to_parts(header_cols: Sequence[str], formats: ColumnFormats) -> list[str]:
    """Map already-split header cells to format keys using longest-prefix scoring."""
    result_keys = []
    i_col = 0
    valid_patterns = _valid_patterns(formats)
    while i_col < len(header_cols):
        best_match_key = None
        best_score, best_length = -1, 0
        for pattern, target_key, n_cols in valid_patterns:
            if i_col + n_cols > len(header_cols):
                continue
            header_chunk = ",".join(header_cols[i_col : i_col + n_cols])
            if (prefix_len := _longest_common_prefix_len(header_chunk, pattern)) == 0:
                continue
            score = prefix_len * 1_000_000
            if prefix_len == len(header_chunk):
                score += 100_000
            if prefix_len == len(pattern) == len(header_chunk):
                score += 10_000
            score += len(pattern)
            if score > best_score:
                best_score, best_match_key, best_length = score, target_key, n_cols
        if best_match_key:
            result_keys.append(best_match_key)
            i_col += best_length
        else:
            i_col += 1
    return result_keys


def format_parts_select_from_header(
    header_line: str,
    formats: ColumnFormats,
    sep: str = ",",
    *,
    data_cols: int | None = None,
) -> list[str]:
    """Map one header line (already read by a head sampler) to format keys."""
    header_cols = [col.strip() for col in header_line.split(sep)]
    if data_cols and len(header_cols) > data_cols:
        header_cols = header_cols[:data_cols]
    return _map_header_to_parts(header_cols, formats)


def select_header_and_data_lines(
    file_path: Path,
    formats: ColumnFormats,
    *,
    max_bad_top_rows: int = 100,
    min_good_cols: int = 12,
    sep: str | None = None,
    open_text=None,
) -> tuple[str | None, str | None, str | None]:
    """Return ``(header_line, first_data_line, sep)`` from a file's head.

    The separator is autodetected from the first data-like row when not hinted.
    ``header_line`` is the nearest non-empty line above the first data row whose
    cells map to at least one known format group; ``first_data_line`` is the
    first numeric row, so callers can derive the same ``skiprows`` Run uses.
    """
    from itertools import islice

    cm = open_text or (lambda path: path.open(encoding="utf-8-sig", errors="ignore"))
    with cm(file_path) as f:
        lines = [line.rstrip("\r\n") for line in islice(f, max_bad_top_rows)]
    if not lines:
        return None, None, sep

    def _candidate_sep(line: str) -> str | None:
        for candidate in ("\t", ",", " "):
            if line.count(candidate) >= min_good_cols:
                pattern = re.compile(rf"^\s*\d+([{re.escape(candidate)}]-?\d+(\.\d+)?){{{min_good_cols},}}")
                if pattern.match(line):
                    return candidate
        return None

    detected = sep
    first_data_line = None
    first_data_idx = None
    for idx, line in enumerate(lines):
        if not line.strip():
            continue
        candidate = detected or _candidate_sep(line)
        if candidate is None:
            continue
        if _candidate_sep(line) is None:
            continue
        detected = candidate
        first_data_line, first_data_idx = line, idx
        break
    if first_data_idx is None:
        return None, None, detected

    header_line = None
    for line in reversed(lines[:first_data_idx]):
        if not line.strip() or detected is None:
            continue
        if format_parts_select_from_header(line, formats, detected):
            header_line = line.strip()
            break
    return header_line, first_data_line, detected


def config_text_params_from_parts(
    parts: Sequence[str],
    formats: ColumnFormats,
    *,
    skiprows: int | None = None,
) -> dict[str, Any]:
    """Build ``text_line_regex``/``header``/``dtype``/``skiprows`` from parts.

    Mirrors :func:`config_text_params` after detection, for callers that already
    resolved the header (and therefore must not scan it again).
    """
    if not parts:
        return {}
    parts = list(dict.fromkeys(parts))
    return {
        "text_line_regex": text_line_regex_from_parts(parts, formats),
        "header": ",".join(parts),
        "dtype": [
            token for key, spec in formats.parts.items() if key in parts for token in spec["dtype"].split()
        ],
        "skiprows": formats.default_skiprows if skiprows is None else skiprows,
    }


def format_parts_select(
    text_type: str, formats: ColumnFormats, default_parts: Sequence[str] | None = None
) -> list[str]:
    """Default format keys for *text_type*, optionally overridden by *default_parts*."""
    return list(default_parts) if default_parts is not None else list(formats.parts)


def text_line_regex_from_parts(parts: Sequence[str], formats: ColumnFormats) -> bytes:
    """Build ``^(?P<use>...) .*`` regex from selected format keys."""
    return b"".join(
        [b"^(?P<use>"] + [formats.parts[key]["regex"] for key in formats.parts if key in parts] + [b").*"]
    )


def config_text_params(
    text_type: str,
    file_path: Path | None,
    formats: ColumnFormats,
    *,
    open_text=None,
    default_parts: Sequence[str] | None = None,
    min_good_cols: int = 12,
) -> dict[str, Any]:
    """Return ``text_line_regex``/``header``/``dtype``/``skiprows`` for one file.

    Header detection supplies the real column layout when possible; otherwise
    *text_type* selects the instrument's default layout.  An empty dict means
    neither source is available.  The result is cached per file version
    ``(path, mtime_ns, size)`` so repeated chunks/pages of one file do not
    rescan its header or repeat the fallback message.
    """
    key = None
    if file_path is not None:
        try:
            st = file_path.stat()
        except OSError:
            pass  # archive member: no stable stat ⇒ no cache
        else:
            key = (
                str(file_path),
                st.st_mtime_ns,
                st.st_size,
                text_type,
                min_good_cols,
                tuple(default_parts or ()),
                id(formats),
                id(open_text),
            )
            if (hit := _TEXT_PARAMS_CACHE.get(key)) is not None:
                return dict(hit)

    skiprows = None
    parts = None
    if file_path:
        try:
            parts, header_line, skiprows = format_parts_select_raw(
                file_path, formats, min_good_cols=min_good_cols, open_text=open_text
            )
        except FileNotFoundError:
            raise
        except Exception:
            lf.exception(
                'Failed to find known columns in raw file "{}"! => trying defaults for text type ({})',
                file_path,
                text_type,
            )
        else:
            if parts:
                lf.debug(
                    "{}: {} column group(s) under header {} after {} row(s): {}",
                    file_path.name,
                    len(parts),
                    repr(header_line) if header_line else "none",
                    skiprows,
                    " | ".join(parts),
                )

    if not parts:
        if not text_type:
            params = {}
            if key is not None:
                _TEXT_PARAMS_CACHE[key] = params
            return params
        skiprows = None  # detection failed: use the instrument's default header size
        known = ("i", "p", "b", "d", "w")
        if text_type.lower() not in known:
            raise TypeError(f"Probe model {text_type} not recognized! Known: {known}")
        parts = format_parts_select(text_type, formats, default_parts)
        lf.warning(
            "{}: using default columns since no header matched (text_type={})",
            file_path.name if file_path else "?",
            text_type,
        )

    if skiprows is None:
        skiprows = formats.default_skiprows
    params = config_text_params_from_parts(parts, formats, skiprows=skiprows)
    if key is not None:
        _TEXT_PARAMS_CACHE[key] = dict(params)
        while len(_TEXT_PARAMS_CACHE) > _TEXT_PARAMS_CACHE_MAX:
            _TEXT_PARAMS_CACHE.pop(next(iter(_TEXT_PARAMS_CACHE)))
    return params
