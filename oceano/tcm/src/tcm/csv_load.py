import enum
import io
import itertools
import re
import sys
import threading
from collections import namedtuple
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import update_wrapper
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Generic primitives to supply TCM's instrument spec.:
# csv_read.NoTimeSelectedError
# csv_read.range_message
# meta_finder.instruments.tcm.loaded_tcm
# meta_finder.instruments.tcm.loaded_corr
# meta_finder.instruments.tcm.mod_name
# meta_finder.instruments.tcm.format_parts_all
# ...
from csv_io import clean as csv_clean
from csv_io import formats as csv_formats
from csv_io import read as csv_read
from csv_io import time_corr
from data_layout import archive_paths as layout_ap
from meta_finder import data_proc_funcs as dpf
from meta_finder.discovery import search_csv_files as _search_csv_files
from meta_finder.instruments import tcm as tcm_instrument
from utils import errors, init, log_init

from . import _constants, config, format, paths, policy, repair, stage_ctx

lf = log_init.LoggingStyleAdapter(__name__)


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


def csv_io_cfg(cfg_raw: Mapping[str, Any]) -> dict[str, Any]:
    """Project :class:`tcm.config.ConfigRaw` onto the shared ``csv_io`` flat vocabulary.

    ``csv_io`` owns its own key names (``corr_time_mode`` accepts five magic values,
    ``corr_time_outlier_threshold_s`` carries the ``_s`` convention); the model keeps
    the named :class:`~tcm.config.TimeCorrectionMode`.  This is the one translation
    boundary between the model and the library, not a legacy view of the tcm config.
    """
    read = {key: value for key, value in cfg_raw.items() if key not in ("time_correction", "save")}
    tc = dict(cfg_raw.get("time_correction") or {})
    tc["corr_time_mode"] = config.time_corr_process(tc.pop("mode", config.TimeCorrectionMode.SNAP))
    if (threshold := tc.pop("outlier_threshold_s", None)) is not None:
        tc["corr_time_outlier_threshold_s"] = threshold
    return {**read, **tc}


def csv_process(df, cfg_in, t_prev=None, *, first_last_row=False):
    """Apply TCM row loading, time correction and range filtering."""
    # An empty ``path_save_diagnostics`` disables diagnostics (a pure plot read must
    # not create cfg_proc/diagnostics); ``corr_time_mode=False`` is the historical
    # mask-only mode and never saves either.
    path_save = cfg_in.get("path_save_diagnostics", "diagnostics")
    save_path = (
        None if cfg_in.get("corr_time_mode") is False or not path_save else find_save_path(cfg_in, path_save)
    )
    return csv_read.csv_process(
        df,
        cfg_in,
        t_prev,
        first_last_row=first_last_row,
        path_save_diagnostics=save_path,
        stage_cb=lambda: stage_ctx.set_sublevel(
            "time_correction", "correcting timestamps%s", log_init.context_tag("file")
        ),
    )


def search_csv_files(path_in, *, trigger=None):
    """Discover TCM probes using the effective I/O extension policy."""
    return _search_csv_files(
        path_in, trigger=trigger, allowed_exts=policy.effective_data_exts(), instrument=tcm_instrument
    )


def _raw_sibling(at_path: Path) -> Path | None:
    """Raw counterpart of a corrected name ⇒ same parent, name that normalizes to it.

    The corrected date prefix and ``.partN`` suffix are ignored: only the probe
    identity/comment of the ``@`` name is compared.
    """
    if not at_path.parent.is_dir():
        return None
    _, core, _ = tcm_instrument.split_corrected_stem(at_path.stem)
    wanted = f"@{core}{at_path.suffix}".lower()
    candidates = [
        f
        for ext in policy.effective_data_exts()
        for f in at_path.parent.glob(f"*{ext}")
        if f.is_file()
        and not tcm_instrument.is_corrected_name(f.name)
        and tcm_instrument.mod_name(f.name, add_prefix="@")[1].name.lower() == wanted
    ]
    if len(candidates) > 1:
        lf.warning(
            "{}: {:d} raw candidates ({}) ⇒ using the shortest name",
            wanted,
            len(candidates),
            ", ".join(sorted(p.name for p in candidates)),
        )
    return min(candidates, key=lambda p: (len(p.name), p.name)) if candidates else None


def _prepared_dest(dest: Path) -> Path:
    """Corrected destination with its directory ensured (flat archive subdirs may be new)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest


def corrected_name_for(path: Path) -> Path:
    """Predicted corrected name of a raw file ⇒ ``{first-row yymmdd_HHMM}@{pcid}[-comment].{ext}``."""
    from meta_finder import data_proc_funcs as dpf

    prefix = tcm_instrument.date_prefix(dpf.first_row_stamp(path)) or None
    return csv_clean.lower_ext(tcm_instrument.corrected_name(path, date_prefix=prefix))


class Verdict(enum.Enum):
    """How far a corrected source can be trusted for this session."""

    OK = "ok"  # read as-is
    NEEDS_REPAIR = "needs_repair"  # a defect was seen ⇒ route through refilter_csv
    USER_ACCEPTED = "user_accepted"  # the user chose to keep it with explicit ranges
    FAILED = "failed"  # repair failed ⇒ do not retry in a loop


_VERDICTS: dict[tuple[str, int, int], Verdict] = {}
_VERDICTS_LOCK = threading.Lock()


def _verdict_key(path: Path) -> tuple[str, int, int]:
    """Identity of one file version ⇒ case-folded path + mtime + size."""
    st = path.stat()
    return str(path.resolve()).lower(), st.st_mtime_ns, st.st_size


def verdict_for(path: Path) -> Verdict | None:
    """Cached verdict of this exact file version, or None."""
    try:
        key = _verdict_key(path)
    except OSError:
        return None
    with _VERDICTS_LOCK:
        return _VERDICTS.get(key)


def set_verdict(path: Path, verdict: Verdict) -> None:
    """Remember *verdict* for this exact file version (a rewrite changes the key automatically)."""
    try:
        key = _verdict_key(path)
    except OSError:
        return
    with _VERDICTS_LOCK:
        _VERDICTS[key] = verdict


def resolve_csv_source(path: str | Path) -> tuple[Path, Path, bool]:
    """Resolve a source spelling ⇒ ``(bytes to parse, canonical dest, read_as_is)``.

    ``read_as_is`` ⇒ the source is already corrected: parse it plainly, never clean or rewrite it.

    Preference order:
      1. the corrected counterpart of this file (exact name, then its date prefix, then
          the only file of the probe core) ⇒ ``(it, it, trusted)``;
      2. raw exists (or the requested corrected file is missing but a raw sibling exists)
          ⇒ ``(raw, canonical corrected name, False)``;
      3. archive composite ⇒ the corrected member in the archive's flat directory
          (``_raw/<archive name>-<inner dirs>/@i_60.txt``) as ``(flat, flat, trusted)``; a
          zero-size ``diff_path(composite, flat)`` without the flat file ⇒
          ``(composite, composite, True)`` (processed, unchanged); otherwise
          ``(composite, flat, False)`` (the read materialises the flat member).

    ``trusted`` is ``False`` only after this session saw a defect in that exact file version;
    a healthy ``@`` is trusted by name, with or without an undo diff.
    """
    path = Path(path)
    if layout_ap.is_archive_composite(path):
        split = layout_ap.split_archive_path(path)
        if split is None:  # malformed composite ⇒ leave it to the reader
            return path, path, True
        archive, inner = split
        # Corrected member keeps its canonical probe name inside the flat archive dir.
        corrected = tcm_instrument.corrected_name(inner.name)
        flat = layout_ap.flat_member_dir(archive, inner) / (
            corrected.name if tcm_instrument.is_corrected_name(corrected.name) else inner.name
        )
        if flat.is_file():
            return flat, flat, verdict_for(flat) is not Verdict.NEEDS_REPAIR
        diff = csv_clean.diff_path(path, flat)
        if diff.is_file() and diff.stat().st_size == 0:
            return path, path, True
        return path, flat, False
    if tcm_instrument.is_corrected_name(path.name):
        if (found := tcm_instrument.corrected_for(path)) is not None:
            return found, found, verdict_for(found) is not Verdict.NEEDS_REPAIR
        at = csv_clean.lower_ext(path)
        if (raw := _raw_sibling(at)) is not None:
            # Canonical destination is the dated name (from the raw first row),
            # even when the config spelled the undated ``@`` name.
            return raw, corrected_name_for(raw), False
        return at, at, verdict_for(at) is not Verdict.NEEDS_REPAIR
    if (found := tcm_instrument.corrected_for(path)) is not None:
        return found, found, verdict_for(found) is not Verdict.NEEDS_REPAIR
    dest = corrected_name_for(path)
    return path, dest, False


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
        if layout_ap.is_archive_composite(Path(path)):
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


def _probe_runtime():
    """GUI runtime for probe stage mirroring, or None in CLI/tests."""
    try:
        from tcm_gui.progress_bridge import get_runtime
    except Exception:  # GUI not installed
        return None
    return get_runtime()


def publish_stage(desc: str, done: int = 0, total: int = 0) -> None:
    """Publish a probe sub-stage to the GUI stage bar when one is attached."""
    if (rt := _probe_runtime()) is not None:
        rt.progress_stage.set(done, total, desc)


_PROBE_TLS = threading.local()


def _probe_sink(name: str):
    """``on_stage`` for one probe: journal section notes + GUI bar mirror."""

    def on_stage(desc: str, done: int = 0, total: int = 0) -> None:
        st = getattr(_PROBE_TLS, "state", {})
        rt = _probe_runtime()
        if desc != st.get("desc", ""):
            st["desc"] = desc
            if desc == "stage.probe_metadata":
                stage_ctx.note("Metadata for {}: head + burst sample", name)
            elif desc == "stage.file_repair":
                stage_ctx.note("Repair for {}: full scan for inverted edges", name)
                if rt is not None and st.get("overall") is None:
                    st["overall"] = rt.progress_overall.snapshot()
                    rt.progress_overall.set(0, 0, "")  # no stale 100% during a blocking repair
            elif st.get("overall") is not None:
                if rt is not None:
                    rt.progress_overall.set(*st["overall"])
                st["overall"] = None
        if desc == "stage.file_repair" and total > 0:
            decile = done * 10 // total
            if decile > max(st.get("decile", -1), 0):
                st["decile"] = decile
                lf.info("Repair progress for {}: {}% ({}/{} lines)", name, decile * 10, done, total)
        if rt is not None:
            rt.progress_stage.set(done, total, desc)

    return on_stage


def _pcid_from_name(name: str) -> str:
    """Probe id of a data-file name (``240101_0000@i_42.txt`` ⇒ ``i42``); empty when unknown."""
    try:
        return format.to_pcid_from_name(format.stem_to_pcid(Path(name).stem))
    except Exception:  # noqa: BLE001 - a display name must never break the probe
        return ""


@contextmanager
def probe_sections(name: str):
    """Scope one probe's journal sections and GUI stage mirroring.

    Publishes the probe id being parsed (the path caption names it instead of a
    percentage) and restores the previous one on exit, together with the stage
    and overall captions (a repair temporarily clears the overall one).
    Thread-local state: probes run in worker threads, possibly concurrently.
    """
    prev = getattr(_PROBE_TLS, "state", None)
    _PROBE_TLS.state = {"desc": "", "decile": -1, "overall": None}
    rt = _probe_runtime()
    prev_stage = rt.progress_stage.snapshot() if rt is not None else None
    prev_probe = getattr(rt, "probe_id", "") if rt is not None else ""
    prev_file = getattr(rt, "probe_file", "") if rt is not None else ""
    if rt is not None:
        rt.probe_file = name
        if pcid := _pcid_from_name(name):
            rt.probe_id = pcid
    try:
        yield _probe_sink(name)
    finally:
        st = _PROBE_TLS.state
        if rt is not None:
            rt.probe_id = prev_probe
            rt.probe_file = prev_file
            if prev_stage is not None:
                rt.progress_stage.set(*prev_stage)
            if st.get("overall") is not None:
                rt.progress_overall.set(*st["overall"])
        _PROBE_TLS.state = prev


_REPAIR_TRIED: set[tuple[str, int, int]] = set()  # file versions whose edge repair changed nothing


def _repair_after_probe(path: Path, probe=None, on_stage=None) -> tuple[Path, list[str] | None] | None:
    """Make a blocked metadata probe durable: create the corrected file from the raw, or refilter the ``@``.

    The probe cannot order inverted edges; instead of scanning the data for a throwaway
    span, the corrected lineage is produced once - the same creation the Run read does
    (edge drops + parts) for a raw source, :func:`tcm.repair.repair_source` (merge into
    the single undo diff) for an existing ``@`` - and the caller re-probes it.
    The ``@`` name and undo diff follow the data (:func:`tcm.repair.commit_data_edges`).
    A version whose repair changes nothing is remembered ⇒ no retry loop.
    Returns ``(data path, span)`` when a corrected file is ready, else None.
    """
    requested = Path(path)
    source, dest, read_as_is = resolve_csv_source(requested)
    if not source.is_file():
        return None

    def _pub(done: int, total: int) -> None:
        """Mirror repair progress to the GUI stage bar (no-op without a runtime)."""
        (on_stage or publish_stage)("stage.file_repair", done, total)

    key = _verdict_key(source)
    try:
        with _VERDICTS_LOCK:
            if key in _REPAIR_TRIED:  # already tried (unchanged or failed) ⇒ never re-stage it this session
                lf.debug("{}: repair already tried for this file version ⇒ skipping", requested.name)
                return None
        sep = getattr(probe, "sep", None) or cfg_default["in"]["delimiter"]
        pcid = format.stem_to_pcid(source.stem)
        text_type = (pcid.split("_", 1)[1][:1] if "_" in pcid else pcid[:1]).lower()
        fmt_cur = _clean_fmt(source, config_text_params(text_type or None, source), sep=sep)
        ncols = fmt_cur.ncols
        # The loader always reads with header=None (skiprows owns the head area) ⇒ so does the repair.
        read_kwargs: dict[str, Any] = {"header": None}
        if ncols and ncols >= 6:
            # Name the TCM date components (always the first six data fields) for the edge hook.
            read_kwargs["names"] = [
                "yyyy",
                "mm",
                "dd",
                "HH",
                "MM",
                "SS",
                *(f"c{i}" for i in range(6, ncols)),
            ]
        before = source.stat()
        from tcm import config_yaml  # local: it imports this module

        span: list[str] | None = None
        if read_as_is:  # existing @: refilter into its lineage
            lf.warning("{}: repair started (dropping inverted edge rows into the undo diff)", source.name)
            _pub(0, 1)
            result = repair.repair_source(
                config_yaml.find_run_yaml(source), source, fmt=fmt_cur, read_kwargs=read_kwargs
            )
            _pub(1, 1)
            if result is None:
                return None
            new_path, span = result
        else:  # raw: create the corrected file once, exactly like the Run read would
            split_at, name_for, drop_at = _split_hooks(source)
            lf.warning("{}: repair started (creating {} with edge drops)", source.name, dest.name)
            # Live stage.file_repair progress through the probe sink: one tick
            # per yielded chunk (clean keeps its own streaming chunking — the
            # repair must stay identical to the Run read), counted in nominal
            # processed lines against the sampled line estimate.
            _step = getattr(csv_clean, "_STREAM_CHUNK", 65536)
            _total = estimate_n_chunks(source, _step, getattr(fmt_cur, "skiprows", 0)) * _step
            _pub(0, _total)
            _done = 0
            for _ in csv_clean.clean_chunks(
                source,
                fmt=fmt_cur,
                dest=_prepared_dest(dest),
                chunksize=None,
                mode=csv_clean.Mode.FULL,
                split_at=split_at,
                name_for=name_for,
                drop_at=drop_at,
                **read_kwargs,
            ):
                _done += _step
                _pub(min(_done, _total), _total)
            new_path = resolve_csv_source(requested)[0]
    except Exception:  # noqa: BLE001 - a repair failure must not abort the scan
        with _VERDICTS_LOCK:  # remember the failure ⇒ tab switches must not re-stage the same clean
            _REPAIR_TRIED.add(key)
        lf.exception("{}: durable edge repair failed", requested.name)
        lf.error(
            "{}: repair failed ⇒ remembered for this session, will not retry (restart to retry once the cause is fixed)",
            requested.name,
        )
        return None

    if new_path != source:
        from tcm import scan_probe  # local: it imports this module

        scan_probe.move_scan_probe(source, new_path)
    after = new_path.stat()
    if new_path == source and (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns):
        with _VERDICTS_LOCK:
            _REPAIR_TRIED.add(key)
        lf.warning("{}: repair skipped (file unchanged)", new_path.name)
        return None
    if span:
        lf.warning(
            "{}: repair done (span {} – {} in {}, undo diff updated)",
            requested.name,
            *span,
            new_path.name,
        )
    return new_path, span


@contextmanager
def probe_repair_scope(path: str | Path, on_stage=None):
    """Yield an ``on_stage`` sink for one probe and write back a blocked-edge repair.

    Single path for every probe entry (scan, lazy plot fill): the sink tracks
    ``stage.file_repair`` and, on exit, :func:`_repair_after_probe` creates or
    refilters the corrected file.  Without ``on_stage`` the scope opens its own
    :func:`probe_sections`.

    The yielded sink is callable as ``on_stage`` and, after the block, carries
    ``.repaired = (new_data_path, span)`` when a corrected file is ready (else None),
    so a caller can re-probe it without a second resolution.
    """
    repaired: list[bool] = []

    def track(desc: str, done: int = 0, total: int = 0) -> None:
        if desc == "stage.file_repair":
            repaired.append(True)
        sink(desc, done, total)

    track.repaired = None  # type: ignore[attr-defined]
    # The repair runs *inside* the scope: it is the long phase, and the GUI
    # captions must keep naming it (``stage.file_repair`` + file) instead of
    # the restored pre-probe stage ("Генерация конфигураций…").
    if on_stage is not None:
        sink = on_stage
        yield track
        if repaired:
            track.repaired = _repair_after_probe(Path(path), on_stage=track)  # type: ignore[attr-defined]
    else:
        with probe_sections(Path(path).name) as sink:
            yield track
            if repaired:
                track.repaired = _repair_after_probe(Path(path), on_stage=track)  # type: ignore[attr-defined]


def probe_text_file(*args, on_stage=None, **kwargs):
    """Probe one path; blocked edges repair the corrected file instead of scanning the data.

    Every probe (scan sidecars, lazy tab fill) reports its metadata/repair
    sub-stage through :func:`probe_sections` unless the caller supplies its own.
    The probe never scans the data for a span (``full_span=False``): when the edges
    cannot be ordered, the corrected lineage is created or refiltered once and the
    probe is repeated on it, so metadata comes from the repaired file.
    """
    with probe_repair_scope(args[0] if args else "", on_stage) as track:
        probe = dpf.probe_text_file(*args, on_stage=track, full_span=False, **kwargs)
    if track.repaired:
        probe = dpf.probe_text_file(track.repaired[0], on_stage=on_stage, full_span=False, **kwargs)
    return probe


def columns_from_text_probe(probe, cfg_in=None, text_type=None) -> tuple[str, ...]:
    """Canonical data columns from a scan probe (``input.min``/``max`` keys).

    Probes built by :func:`meta_finder.data_proc_funcs.probe_text_file` carry the
    already-mapped columns.  The header fallback keeps pure callers (tests,
    legacy probes) working without re-reading the file.
    """
    if probe is None:
        return ()
    if probe.columns:
        return tuple(probe.columns)
    if not probe.header_line:
        return ()
    sep = probe.sep or ","
    parts = csv_formats.format_parts_select_from_header(probe.header_line, tcm_instrument.column_formats, sep)
    if not parts:
        return ()
    params = csv_formats.config_text_params_from_parts(
        parts, tcm_instrument.column_formats, skiprows=probe.skiprows
    )
    cfg = csv_formats.init_input_cols({**(cfg_in or {}), **params, "max_text_width": 1000})
    return tuple(cfg["dtype_out"].names)


def planned_chunks_from_probe(probe, blocksize: int) -> int:
    """Pre-Run chunk count from the same 1 MB sample as :func:`estimate_n_chunks`.

    Empty files yield ``0`` and a falsy *blocksize* yields ``1``, mirroring the
    Run-side estimator.  ``None`` inputs (archive members, unreadable heads)
    yield ``0`` — Run will publish the authoritative count.
    """
    if not blocksize:
        return 1
    if probe is None or probe.file_size is None:
        return 0
    if probe.file_size == 0:
        return 0
    if not probe.sample_bytes or not probe.sample_newlines:
        return 0
    estimated_lines = round(probe.file_size * probe.sample_newlines / probe.sample_bytes)
    data_lines = max(0, estimated_lines - (probe.skiprows or 0))
    return max(1, -(-data_lines // blocksize))


def _exact_text_path(path) -> Path | None:
    """Path when it is an existing loose non-binary file, else ``None``."""
    if not path:
        return None
    p = Path(path)
    if layout_ap.is_archive_composite(p):
        return None
    if not p.is_file():
        return None
    if p.suffix.lower() in _constants.EXT_BINARY:
        return None
    return p


def scan_columns_for_path(path, cfg_in=None, text_type=None) -> tuple[str, ...]:
    """Read canonical columns for one exact loose text file (never archives/globs)."""
    p = _exact_text_path(path)
    if p is None:
        return ()
    try:
        probe = probe_text_file(p)
    except Exception:
        lf.debug("scan_columns_for_path probe failed for {}", p, exc_info=True)
        return ()
    return columns_from_text_probe(probe, cfg_in, text_type)


def planned_chunks_for_path(path, cfg_in=None, text_type=None, blocksize=None) -> int:
    """Legacy config fallback for a pre-Run chunk count (one cheap sample)."""
    if not path:
        return 0
    p = Path(path)
    if not layout_ap.is_archive_composite(p) and not p.is_file():
        return 0
    if p.suffix.lower() in _constants.EXT_BINARY:
        return 0
    cfg_in = cfg_in or {}
    bs = cfg_in.get("blocksize", cfg_default["in"]["blocksize"]) if blocksize is None else blocksize
    return estimate_n_chunks(p, bs, cfg_in.get("skiprows", 0))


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


# Default regex when raw.path is a directory — matches inclinometer files (see _pattern_to_regex)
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
    if layout_ap.is_archive_composite(path):
        from meta_finder.utils_sys import open_archive_member

        split = layout_ap.split_archive_path(path)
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
    if layout_ap.is_archive_composite(path):
        from meta_finder.utils_sys import read_archive_member_bytes

        split = layout_ap.split_archive_path(path)
        if split is None:
            raise ValueError(f"Not an archive composite path: {path}")
        with io.BytesIO(read_archive_member_bytes(*split)) as f:
            yield f
    else:
        with path.open("rb") as f:
            yield f


@contextmanager
def _open_text_stream(path: Path):
    """Open *path* as a UTF-8-SIG text stream, including archive composites (junk bytes kept as U+FFFD)."""
    with _open_binary_stream(path) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace") as f:
        yield f


def find_save_path(cfg_in, path_save: str = "diagnostics"):
    """
    :param path_save: will be dir into the cfg_proc dir, if not absolute.
    """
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
) -> Iterator[tuple[int, int, str | Path, pd.DataFrame | None]]:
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
    # Row-addressed display paging: skip header + the requested data rows without
    # touching time_ranges (the slice itself is the selection).
    row_offset = int(cfg_in.get("row_offset") or 0)
    data_read_args = (
        {**read_csv_args, "skiprows": int(read_csv_args.get("skiprows") or 0) + row_offset}
        if row_offset
        else read_csv_args
    )
    # Removing "ParserWarning: Both a converter and dtype were specified for column k..."
    if read_csv_args["converters"]:
        read_csv_args["dtype"] = {
            k: v[0]
            for i, (k, v) in enumerate(read_csv_args["dtype"].fields.items())
            if i not in read_csv_args["converters"]
        }

    def _pause_point() -> None:
        """Cooperative checkpoint: honour a GUI cancel first, then wait while paused."""
        try:
            from tcm_gui.progress_bridge import get_runtime
        except Exception:  # GUI not installed
            return
        if (rt := get_runtime()) is None:
            return
        if (cancel := getattr(rt, "scan_cancel", None)) is not None and cancel.is_set():
            raise errors.ProcessingCancelled("Cancelled by user")
        if (gate := getattr(rt, "pause_gate", None)) is not None:
            gate.wait()

    t_prev = None  #  not corrected part of previous time chunk for time_corr() filtering in csv_process()
    b_correct = bool(cfg_in.get("b_correct_raw", True))
    read_as_is = bool(cfg_in.get("_read_as_is", False))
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
        cfg_in.setdefault("_state", {})["past_end"] = False

        def _raw_frames() -> Iterator[pd.DataFrame]:
            """Chunks of this file: plain read when already corrected, cleaning read otherwise.

            ``read_as_is`` covers an existing ``@``/flat corrected member; a paged read of a raw file
            (``row_offset`` with correction enabled) keeps the plain path.  A corrected file that this
            session found defective is refiltered into its own undo diff first (EAFP: a parse error
            demotes it for the retry), so no second ``@`` copy is ever created.  A repair can rename
            the file, so every later read uses the committed path.
            """
            nonlocal path
            is_corrected = tcm_instrument.is_corrected_name(path.name)

            def _plain() -> Iterator[pd.DataFrame]:
                args = data_read_args  # a deep page offset is seeked past: pandas would expand it to a set
                with _open_binary_stream(path) as _src:
                    if isinstance(skip := args.get("skiprows"), int) and csv_read.skip_lines(_src, skip):
                        args = {k: v for k, v in args.items() if k != "skiprows"}
                    yield from pd.read_csv(_src, **args, index_col=False)

            def _repair() -> None:
                nonlocal path
                try:
                    repaired = _refilter_corrected(path, cfg_in, data_read_args)
                except Exception:
                    set_verdict(path, Verdict.FAILED)
                    raise
                if repaired is not None:
                    path = repaired
                set_verdict(path, Verdict.OK)

            if is_corrected and verdict_for(path) is Verdict.NEEDS_REPAIR:
                _repair()
            if read_as_is or is_corrected or (row_offset and b_correct):
                frames = _plain()
                try:
                    first = next(frames)  # force the first read error before yielding a chunk
                except StopIteration:
                    return
                except csv_clean._PARSE_ERRORS:
                    if not is_corrected:  # a raw file is handled by the cleaning path below
                        raise
                    set_verdict(path, Verdict.NEEDS_REPAIR)
                    _repair()
                    try:
                        yield from _plain()
                    except csv_clean._PARSE_ERRORS:
                        set_verdict(path, Verdict.FAILED)
                        raise
                    return
                yield first
                yield from frames
                return
            if verdict_for(Path(path)) is Verdict.FAILED:
                # This exact file version already failed to clean in this session ⇒ fail at once
                # instead of re-staging the whole survivor text on every tab switch / retry.
                lf.error(
                    "{}: correction already failed for this file version ⇒ skipping repeated attempt (restart to retry)",
                    Path(path).name,
                )
                raise RuntimeError(f"correction previously failed for {Path(path).name} in this session")
            mode = csv_clean.Mode.FULL if b_correct else csv_clean.Mode.GUARDED
            clean_args = {k: v for k, v in data_read_args.items() if k not in ("chunksize", "on_bad_lines")}
            if mode is csv_clean.Mode.FULL:  # the cleaner derives skiprows from the head area
                clean_args.pop("skiprows", None)
            clean_args.setdefault("index_col", False)
            fmt_cur = cfg_in.get("_fmt") or _clean_fmt(
                Path(path),
                config_text_params(cfg_in.get("text_type"), path),
                sep=cfg_default["in"]["delimiter"],
            )
            dest_cur = csv_clean.lower_ext(cfg_in.get("_dest") or tcm_instrument.corrected_name(path))
            chunks = read_csv_args.get("chunksize")
            # Edge drops go into the undo diff at EVERY commit (guarded fallback included);
            # only a FULL-mode commit may split the file into parts or rename them.
            split_at, name_for, drop_at = _split_hooks(Path(path))
            if mode is not csv_clean.Mode.FULL or (row_offset and b_correct):
                split_at = name_for = None

            def _cleaned() -> Iterator[pd.DataFrame]:
                """The cleaning read (archive stream or loose file) ⇒ frames, committing `@`+diff."""
                if layout_ap.is_archive_composite(Path(path)):
                    with _open_binary_stream(path) as _src:
                        blocks = iter(lambda: _src.read(csv_clean._BLOCK_BYTES), b"")
                        yield from csv_clean.clean_chunks(
                            blocks,
                            fmt=fmt_cur,
                            dest=_prepared_dest(dest_cur),
                            chunksize=chunks,
                            mode=mode,
                            origin=path,
                            **clean_args,
                        )
                else:
                    yield from csv_clean.clean_chunks(
                        path,
                        fmt=fmt_cur,
                        dest=dest_cur,
                        chunksize=chunks,
                        mode=mode,
                        split_at=split_at,
                        name_for=name_for,
                        drop_at=drop_at,
                        time_of=tcm_instrument.frame_time_ns,
                        split_time=time_corr.split_sections,
                        **clean_args,
                    )

            try:
                yield from _cleaned()
            except (GeneratorExit, errors.ProcessingCancelled):
                raise  # consumer stopped/cancelled ⇒ not a clean failure (commit-from-scan stands)
            except Exception:
                set_verdict(Path(path), Verdict.FAILED)  # ⇒ the entry check above refuses repeats at once
                lf.exception(
                    "{}: correction failed ⇒ remembered for this session (no repeated attempts)",
                    Path(path).name,
                )
                raise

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
                    for i1_chunk, df in enumerate(_raw_frames(), start=1):
                        _pause_point()
                        try:
                            df_filt, t_prev = csv_process(df, cfg_in, t_prev)
                        except ValueError as exc:
                            if not isinstance(
                                exc, csv_read.NoTimeSelectedError
                            ) and "No time selected" not in str(exc):
                                raise
                            lf.info(
                                "Skipping empty chunk (all outside time range){}: {}",
                                log_init.context_tag("file"),
                                exc,
                            )
                            cfg_in.setdefault("_state", {})["no_time_exc"] = exc
                            cfg_in["n_rows"] += len(df)
                            cfg_in.setdefault("_state", {})["n_rows"] = cfg_in["n_rows"]
                            cfg_in.setdefault("_state", {})["n_rows_chunk"] = len(df)
                            if cfg_in["_state"].get("past_end"):
                                lf.debug(
                                    "{}: read stopped (past the end of time_ranges)",
                                    Path(path).name,
                                )
                                break
                            continue
                        cfg_in["n_rows"] += len(df)
                        cfg_in.setdefault("_state", {})["no_time_exc"] = None
                        cfg_in.setdefault("_state", {})["n_rows"] = cfg_in["n_rows"]
                        cfg_in.setdefault("_state", {})["n_rows_chunk"] = len(df)
                        if df_filt is None:
                            continue
                        yield i1_path, i1_chunk, path, df_filt
                break
            except pd.errors.ParserError:  # for example NotImplementedError if bad file
                if (
                    read_csv_args["on_bad_lines"] not in ("warn", "skip")
                    or read_csv_args.get("engine") != "python"
                ):
                    lf.warning('Trying set [in].on_bad_lines = "warn" and retry')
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


def _data_ncols(file_path: Path, skiprows: int, sep: str = ",") -> int | None:
    """Field count of the first data line ⇒ fallback when no header was detected."""
    with _open_text_stream(file_path) as f:
        line = next(itertools.islice(f, skiprows, skiprows + 1), "")
    return line.rstrip("\r\n").count(sep) + 1 if line.strip() else None


def _clean_fmt(file_path: Path, file_params: Mapping[str, Any], sep: str = ",") -> csv_clean.Fmt:
    """Cleaner layout for one TCM file: instrument policy + the detected header.

    The pre-data head is classified on the actual bytes (archives included) ⇒
    `tcm_instrument.clean_head` decides ``n_head``/replacement head; without a
    known layout (no header/regex) the detected ``skiprows`` policy stands.
    """
    skiprows = int(file_params.get("skiprows") or 0)
    header = file_params.get("header")
    data_start, head_lines = None, None
    if header and file_params.get("text_line_regex"):
        try:
            with _open_binary_stream(Path(file_path)) as f:
                head_src = [*itertools.islice(f, tcm_instrument.HEAD_SCAN_ROWS)]
        except OSError:
            head_src = []
        data_start, head_lines = tcm_instrument.clean_head(head_src, file_params, sep)
    return tcm_instrument.clean_fmt(
        file_params,
        sep=sep,
        ncols=len(header.split(sep)) if header else _data_ncols(file_path, skiprows, sep),
        head_lines=head_lines,
        n_head=data_start,
    )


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
        "dt_from_utc": 0,
        "fun_proc_loaded": tcm_instrument.loaded_tcm,
    },
    # 'out':     {},
    # 'filter':  {},
    "program": {
        "log_file_name": "tcm_csv.log",
        "verbose": "INFO",
        # 'dask_scheduler': 'synchronous'
    },
}


def _self_correct_run_cfg(cfg_raw: Mapping[str, Any]) -> list[str] | None:
    """Rewrite this config's all-excluding ``time_ranges`` from the data ⇒ the new window.

    Called only after a whole-input ``NoTimeSelectedError`` (the stored window
    provably matches no data).  The YAML write is backup-free; a config with a
    ``- backup``/``- original`` sibling is left alone (see
    :func:`tcm.config_yaml.self_correct_time_ranges`).
    """
    read = cfg_raw
    if read.get("_time_ranges_corrected"):
        return None
    from . import config_yaml

    try:
        yp = Path(str(read["_yaml_path"])) if read.get("_yaml_path") else None
        data_path = Path(str(read.get("path") or ""))
        if not data_path.name:
            return None
        yp = yp or config_yaml.find_run_yaml(data_path)
        if yp is None:
            lf.debug("No unique run YAML for {} ⇒ time_ranges not self-corrected", data_path.name)
            return None
        source = resolve_csv_source(data_path)[0]
        result = config_yaml.self_correct_time_ranges(source, yp, read.get("text_type"))
    except Exception:
        lf.debug("time_ranges self-correction failed", exc_info=True)
        return None
    return result[1] if result is not None else None


def _record_created_dest(cfg_raw: Mapping[str, Any], requested: Path, dest: Path) -> None:
    """Point the run YAML at the corrected file the first full read created.

    The final configuration carries the exact final path: a config written
    before the file existed (undated ``@`` or a stale dated prefix) is patched
    once, backup-free like the time_ranges self-correction.  Failures never
    fail the read — the resolver keeps mapping the old spelling anyway.
    """
    from . import config_yaml

    try:
        yp = (
            Path(str(cfg_raw["_yaml_path"]))
            if cfg_raw.get("_yaml_path")
            else config_yaml.find_run_yaml(requested)
        )
        if yp is None:
            return
        if config_yaml.update_run_yaml(yp, {"raw": {"path": str(dest)}}, backup=False):
            lf.info("Config {}: raw.path updated to created corrected file {}", yp.name, dest.name)
        try:
            cfg_raw["path"] = str(dest)  # type: ignore[index]  # in-memory read dict follows
        except Exception:
            pass
    except Exception:
        lf.debug("raw.path update to created corrected file failed", exc_info=True)


def _refilter_corrected(path: Path, cfg_in: Mapping[str, Any], read_args: Mapping[str, Any]) -> Path | None:
    """Drop bad rows/edges of an untrusted corrected file into its own undo diff (one patch, no copy).

    Returns the data path after the repair (the ``@`` name may have changed), or
    None when nothing was repaired.
    """
    fmt_cur = cfg_in.get("_fmt") or _clean_fmt(
        path, config_text_params(cfg_in.get("text_type"), path), sep=cfg_default["in"]["delimiter"]
    )
    args = {k: v for k, v in read_args.items() if k not in ("chunksize", "on_bad_lines", "skiprows")}
    args.setdefault("index_col", False)
    lineage = repair.has_undo_diff(path)
    lf.info(
        "{}: untrusted corrected file ⇒ refiltering into {}",
        path.name,
        lineage.name if lineage else "a new undo diff",
    )
    from tcm import scan_probe  # local: scan_probe imports this module

    yp = cfg_in.get("_yaml_path")
    result = repair.repair_source(Path(str(yp)) if yp else None, path, fmt=fmt_cur, read_kwargs=args)
    if result is None:
        return None
    new_path, span = result
    if new_path != path:
        scan_probe.move_scan_probe(path, new_path)
    if span:
        lf.info("{}: repaired span {} – {}", new_path.name, *span)
    return new_path


def _split_hooks(path: Path):
    """``(split_at, name_for, drop_at)`` for ``clean_chunks``: parts of a corrected TCM file.

    ``split_at`` uses :func:`csv_io.time_corr.split_sections` (a big back-shifted
    section starts a part); ``name_for`` names each part
    ``{part start yymmdd_HHMM}@{pcid}[.partN].{ext}``; ``drop_at`` removes short
    edge runs outside the consensus span (they go to the undo diff) through the
    shared :func:`tcm.repair.edge_ranges` policy.
    """

    def split_at(frame: pd.DataFrame) -> list[int]:
        t = tcm_instrument.frame_time_ns(frame)
        return time_corr.split_sections(t) if t is not None else []

    def name_for(part_no: int, frame: pd.DataFrame) -> Path:
        t = tcm_instrument.frame_time_ns(frame)
        valid = t is not None and t.size and t[0] != np.iinfo(np.int64).min  # NaT sentinel
        prefix = (tcm_instrument.date_prefix(pd.Timestamp(int(t[0]))) or None) if valid else None
        return csv_clean.lower_ext(tcm_instrument.corrected_name(path, date_prefix=prefix, part=part_no))

    def drop_at(frame: pd.DataFrame) -> list[tuple[int, int]]:
        return repair.edge_ranges(frame)

    return split_at, name_for, drop_at


def _parts_of(path_csv: Path, source: Path) -> list[Path]:
    """Parts of the chosen corrected lineage (``part1..N``, one file per part number).

    Several files for one part number (stale duplicates) ⇒ no expansion with a
    warning: reading them all would duplicate rows.
    """
    by_part: dict[int, list[Path]] = {}
    for c in tcm_instrument.corrected_candidates(path_csv):
        by_part.setdefault(tcm_instrument.split_corrected_stem(c.stem)[2], []).append(c)
    if dups := {n: fs for n, fs in by_part.items() if len(fs) > 1}:
        lf.warning(
            "{}: several corrected files for part(s) {} ⇒ reading only {}",
            path_csv.name,
            sorted(dups),
            source.name,
        )
        return [source]
    parts = [by_part[n][0] for n in sorted(by_part)]
    if len(parts) > 1 and parts[0] != source:
        lf.warning("{}: part 1 is missing ⇒ reading only {}", path_csv.name, source.name)
        return [source]
    return parts or [source]


def load_from_csv_gen(
    csv_files_dict,
    cfg_raw: Mapping[str, Any],
    cfg_in_probe: Mapping[str, Any] | None = None,
    skip_for_meta: Callable[[Any], bool] | None = None,
    return_=None,
) -> Iterator[tuple[pd.DataFrame, tuple[int, Any, Path]]]:
    """
    Generate (DataFrame, metadata) tuples from corrected CSV files.

    Iterates probes in insertion order of ``csv_files_dict``, resolving each CSV to
    its corrected source (``resolve_csv_source``: an existing ``@`` wins, a raw is
    corrected by its first read).  Yields one tuple per CSV chunk (or per file when
    ``blocksize`` is not set).

    :param csv_files_dict: ``{(text_type, number): [Path, ...]}`` mapping from
        ``search_csv_files()`` or ``discover_probes()``.
    :param cfg_raw: the :class:`tcm.config.ConfigRaw` section (``raw``) as a
        plain mapping.  Projected onto the ``csv_io`` vocabulary by
        :func:`csv_io_cfg`; per-file layout and runtime keys are added below.
    :param cfg_in_probe: optional ``{pid: overrides}`` dict; per-probe overrides
        merged into the flat reader config for each pid during iteration.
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

    Chunks whose every timestamp falls outside ``raw.time_ranges`` are skipped
    (see :func:`csv_read_gen`); the per-chunk ``csv_read.NoTimeSelectedError`` is
    re-raised only when **no** chunk in the whole input yields in-range data
    (and not in ``first_last_row`` mode, which never refuses).
    """
    if (n_probes := len(csv_files_dict)) == 0:
        lf.warning("No raw files {:s} found!", str(cfg_raw.get("path")))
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

    cfg_retry = dict(cfg_raw)  # pristine copy: a time_ranges-corrected retry restarts from it
    cfg_in = {**cfg_default["in"], **csv_io_cfg(cfg_raw)}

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
        # 1. tcm_instrument.loaded_corr() - oneliner operations ('fun', 'add'), and rest embed into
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
            b = tcm_instrument.loaded_corr(result, cfg_in, **arg_loaded_corr)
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

        # Corrected sources are resolved per file below (an existing @ wins; a raw is corrected
        # on its first read).  Read-only plot loads never write.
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
        # A corrected file may be split into consecutive parts (.part2, …): each part
        # is read as its own file (independent time correction per clock regime)
        # while the grid state stays shared across the probe.
        read_paths = [
            (path_csv, src)
            for path_csv in paths_csv
            for src in _parts_of(path_csv, resolve_csv_source(path_csv)[0])
        ]
        for i1_path, (path_csv, source) in enumerate(read_paths, start=1):
            _resolved, dest, read_as_is = resolve_csv_source(path_csv)
            name = source if read_as_is else dest
            file_params = config_text_params(text_type, source)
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
                "files": [source],
                "_dest": dest,
                "_read_as_is": read_as_is,
                "_fmt": _clean_fmt(source, file_params, sep=cfg_default["in"]["delimiter"]),
                "_state": file_state,
                "_grid_state": grid_state,
            }

            n_chunks = n_loaded = 0
            t_first = t_last = None
            with log_init.log_context(probe=pid, file=name.name):
                for _, i1_chunk, chunk_path, df in csv_read_gen(**cfg_in_file, first_last_row=first_last_row):
                    if not first_last_row:
                        lf.debug(
                            "{: >2}.{:d} {:s} {:s}loading...",
                            i1_pid,
                            i1_chunk if cfg_in_file.get("blocksize") else "",
                            name.name,
                            f" {i1_path}/{n_paths} " if n_paths > 1 else "",
                        )
                    if df is None:
                        if i1_chunk == 1:
                            lf.warning("Not processed (empty) {}", name.name)
                        continue
                    _any_yielded = _any_yielded or bool(len(df))
                    if len(df):
                        n_chunks += 1
                        n_loaded += len(df)
                        t_min, t_max = df.index.min(), df.index.max()
                        t_first = t_min if t_first is None else min(t_first, t_min)
                        t_last = t_max if t_last is None else max(t_last, t_max)
                    # Raw data rows consumed so far (header excluded) — used by the
                    # row-addressed plot loader to detect EOF without a second pass.
                    df.attrs["n_rows"] = int(file_state.get("n_rows") or len(df))
                    df.attrs["n_rows_chunk"] = int(file_state.get("n_rows_chunk") or len(df))
                    # A repair may have renamed the corrected file ⇒ report the path actually read.
                    yield df, (i1_pid, pid, Path(chunk_path) if read_as_is else name)
                if n_loaded and not first_last_row:  # one summary per file instead of per chunk
                    lf.info(
                        "{}: {} rows in {} chunk(s), {} – {}",
                        name.name,
                        n_loaded,
                        n_chunks,
                        f"{t_first:%Y-%m-%d %H:%M:%S}",
                        f"{t_last:%Y-%m-%d %H:%M:%S}",
                    )
            # The first full read created the canonical corrected file: point
            # the config at that exact final path (never on guarded/preview reads).
            if (
                not read_as_is
                and not first_last_row
                and n_loaded
                and dest != path_csv
                and dest.is_file()
                and tcm_instrument.split_corrected_stem(dest.stem)[2] == 1
            ):
                _record_created_dest(cfg_in_base, path_csv, dest)
            # Remember a per-file all-outside verdict; a later successful chunk
            # clears it (csv_read_gen resets the marker after every processed chunk).
            if (exc := file_state.get("no_time_exc")) is not None:
                _no_time_exc = exc

    # Only when the *whole* input produced no in-range chunk do we keep the
    # time_ranges refusal; individual empty chunks were already skipped above.
    if not first_last_row and not _any_yielded and _no_time_exc is not None:
        # A scan-generated window that excludes every row is program error, not
        # user intent: correct the YAML from the data (backup-free) and retry once
        # from the pristine config (this call mutated its own working copy).
        if (new_tr := _self_correct_run_cfg(cfg_retry)) is not None:
            yield from load_from_csv_gen(
                csv_files_dict,
                {**cfg_retry, "_time_ranges_corrected": True, "time_ranges": new_tr},
                cfg_in_probe,
                skip_for_meta,
                return_,
            )
            return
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

        path_in = Path(dir_in) / raw_re_ptn_file
        cfg_raw = {"path": path_in}
        for df, (i1_pid, pid, path_csv) in load_from_csv_gen(search_csv_files(path_in), cfg_raw):
            print(df)
            # todo

    main()
