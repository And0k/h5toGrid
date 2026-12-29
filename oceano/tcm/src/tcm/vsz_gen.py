"""Veusz entry-point stub auto-generation — names only, loader/drawers already exist.

Writes 449-byte ``*.vsz`` stubs (identical body to
``shared/veusz_helpers/scripts/231229_2201@i91.vsz``) whose *names/parent dirs*
encode what :mod:`veusz_helpers` loader draws
(``metadata.get_info_from_filename``: ``{t_start}{dt}[d{decimation}][@devices]``;
``vsz(range=1D)`` dir fallback; ``_raw`` in path → raw search):

- ``<device>/vsz/@{pcids}.vsz`` — full-range combined ``*.proc.nc``
  (drawer enumerates all ``*_bin{N}s`` groups found; unbinned sources are
  bin-averaged on the fly by ``~drawer@i.vsz`` settings).
- ``<device>/_raw/vsz(range=1D)/{yymmdd_HHMM}@{pcid}.vsz`` — 1D window at start
  and end of each input file (per probe); sibling ``…_diagnostics.vsz`` uses
  ``~drawer@i_diagnostics.vsz`` for CSV-load diagnostics.
- Full-range raw with stride ``d{N}`` (``ImportFile*`` slicing, ``N =
  ceil(n/500_000)``) — name-encoded per ``re_dt`` sibling ``d{decimation}``.

Only stub names are generated; never drawer/loader logic. Called after outputs
persist (gated on ``control.execution.return_``/``overwrite_db`` by the caller).
"""

from __future__ import annotations

from datetime import datetime
from math import ceil
from pathlib import Path
from typing import Any, Iterable, Mapping

from utils import log_init

lf = log_init.LoggingStyleAdapter(__name__)

#: Max points per dataset before name-encoded stride ``d{N}`` (``ImportFile*`` slicing).
MAX_POINTS = 500_000
#: 1D-window dir for per-file start/end raw stubs (dir name supplies ``dt`` fallback).
RAW_VSZ_DIRNAME = "vsz(range=1D)"
#: Full-range decimated raw stubs live beside 1D windows; name carries ``d{N}`` stride.
RAW_FULL_DIRNAME = "vsz(range=full)"
#: Combined proc stubs live above ``_raw``.
PROC_VSZ_DIRNAME = "vsz"
#: Diagnostics suffix selects ``~drawer@i_diagnostics.vsz`` pattern in the same dir.
DIAGNOSTICS_SUFFIX = "_diagnostics"

#: Canonical stub body — byte-identical to ``shared/veusz_helpers/scripts/231229_2201@i91.vsz``
#: (449 B, LF endings). Behaviour lives in ``vsz_loader`` (``parent``/``basename`` globals).
STUB_BODY = (
    '"""\n'
    "Executes vsz_loader which path must be in current dir or PYTHONPATH\n"
    'Note: Saving this file in the Veusz GUI replaces it with Veusz commands executed by vsz_loader"""\n'
    "import os\n"
    "import sys\n"
    "from pathlib import Path\n"
    "from runpy import run_module\n"
    "parent, basename = (lambda p: (p.parent, p.name))(Path(sys.argv[1]))\n"
    "sys.path[:0] = [str(parent)] + os.environ.get('PYTHONPATH', '').split(os.pathsep)\n"
    'run_module("vsz_loader", locals(), run_name=__name__)'
)
#: Allowed ``write.veusz`` tokens (per-output opt-in; all False = disabled).
TARGET_ORDER = ("raw", "proc", "diagnostics")


def enabled_targets(vsz_targets: Any) -> list[str]:
    """``write.veusz`` bool group (dataclass/dict/OmegaConf) → enabled names.

    Legacy list/tuple/set inputs are accepted too (pure planner tests and old
    callers), but the structured config stores one bool per target.
    """
    if vsz_targets is None:
        return []
    if isinstance(vsz_targets, (list, tuple, set, frozenset)):
        wanted = {str(t) for t in vsz_targets}
        return [t for t in TARGET_ORDER if t in wanted]
    try:
        return [t for t in TARGET_ORDER if bool(vsz_targets.get(t, False))]
    except AttributeError:
        return [t for t in TARGET_ORDER if bool(getattr(vsz_targets, t, False))]


def anchor_stamp(t) -> str:
    """``datetime64``/``datetime``/ISO-str → ``yymmdd_HHMM`` stub anchor (``get_info_from_filename`` ``t_start``)."""
    dt = (
        t
        if isinstance(t, datetime)
        else datetime.fromisoformat(str(t))
        if isinstance(t, str)
        else t.astype("M8[m]").astype(datetime)
    )
    return f"{dt:%y%m%d_%H%M}"


def stride_for(n_points: int | None, cap: int = MAX_POINTS) -> int | None:
    """Slicing stride ``d{N}`` keeping datasets ≤ *cap* points; ``None`` when short/unknown."""
    return ceil(n_points / cap) if (n_points and n_points > cap) else None


def write_stub(path: Path) -> Path | None:
    """Write 449 B stub unless a GUI-saved (large) ``*.vsz`` already occupies *path*."""
    try:
        if path.is_file() and path.stat().st_size != len(STUB_BODY.encode()):
            lf.debug("skip GUI-saved vsz {}", path)
            return None
    except OSError:
        lf.exception("stat failed for {}", path)
        return None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(STUB_BODY, encoding="utf-8", newline="\n")
    except OSError:
        lf.exception("write failed for {}", path)
        return None
    lf.debug("wrote vsz stub {}", path)
    return path


def plan_stubs(spans, n_points=None, targets=None, combined_pcids=None) -> dict[str, list[str]]:
    """Pure planner: probe spans → stub *names* (no I/O; single source for writer + tests)."""
    wanted = enabled_targets(targets)
    if not spans or not wanted:
        return {}
    n_points = n_points or {}
    plan: dict[str, list[str]] = {}
    if "raw" in wanted:  # per-probe 1D start/end windows (+ full-range d{N} apart from 1D dir)
        (win, full) = ([], [])
        for pcid, (t_start, t_end) in spans.items():
            (a, b) = (anchor_stamp(t_start), anchor_stamp(t_end))
            win.extend([f"{a}@{pcid}.vsz", f"{b}@{pcid}.vsz"] if b != a else [f"{a}@{pcid}.vsz"])
            if (d := stride_for(n_points.get(pcid))) is not None:
                full.append(f"{a}d{d}@{pcid}.vsz")
        plan[RAW_VSZ_DIRNAME] = sorted(set(win))
        if full:
            plan[RAW_FULL_DIRNAME] = sorted(set(full))
    if "proc" in wanted:  # one combined full-range stub; drawer enumerates all *_bin{N}s groups
        plan[PROC_VSZ_DIRNAME] = [f"@{','.join(combined_pcids or sorted(spans))}.vsz"]
    if "diagnostics" in wanted:  # sibling per raw anchor selecting ~drawer@i_diagnostics.vsz
        if "raw" not in wanted:  # standalone: same anchors, diagnostics suffix only
            plan[RAW_VSZ_DIRNAME] = sorted(
                {
                    f"{a}{DIAGNOSTICS_SUFFIX}.vsz"
                    for pcid, (t_start, t_end) in spans.items()
                    for a in {anchor_stamp(t_start), anchor_stamp(t_end)}
                    for a in [f"{a}@{pcid}"]
                }
            )
        else:
            plan[RAW_VSZ_DIRNAME] = sorted(
                set(plan.get(RAW_VSZ_DIRNAME, []))
                | {f"{s.removesuffix('.vsz')}{DIAGNOSTICS_SUFFIX}.vsz" for s in plan.get(RAW_VSZ_DIRNAME, [])}
            )
    return plan


def write_planned(proc_dir: Path, raw_dir: Path, planned: Mapping[str, list[str]]) -> list[Path]:
    """Materialise :func:`plan_stubs` names: ``vsz*`` dirs under *proc_dir*/*raw_dir*."""
    base = {PROC_VSZ_DIRNAME: Path(proc_dir), RAW_VSZ_DIRNAME: Path(raw_dir), RAW_FULL_DIRNAME: Path(raw_dir)}
    return [
        p
        for dirname, names in planned.items()
        for name in names
        for p in [write_stub(base.get(dirname, Path(proc_dir)) / dirname / name)]
        if p is not None
    ]


def generate(proc_dir, raw_dir, spans, n_points=None, targets=None, combined_pcids=None) -> list[Path]:
    """Plan + write stubs; ``targets`` opt-in per ``write.veusz`` (``None``/``[]`` → no-op)."""
    wanted = enabled_targets(targets)
    if not wanted:
        return []
    planned = plan_stubs(spans, n_points, wanted, combined_pcids)
    written = write_planned(Path(proc_dir), Path(raw_dir), planned)
    lf.info("vsz stubs {} written for targets {}", len(written), wanted)
    return written


def spans_from_run_yamls(dir_cfgs: Path, cfgs: Mapping[str, list[str]]) -> dict[str, list[tuple[str, str]]]:
    """Per-file ``(t_start, t_end)`` windows per pcid from run YAMLs (no NC reads).

    :param dir_cfgs: ``cfg_proc/run/`` dir; :param cfgs: ``{pcid: [stems]}`` as in :func:`run`.
    :return: ``{pcid: [(t0, t1), …]}`` ISO strings (``raw.time_ranges`` first/last pairs).
    """
    from omegaconf import OmegaConf  # lazy: keeps module import light

    from tcm import config_migrate

    out: dict[str, list[tuple[str, str]]] = {}
    for pcid, stems in (cfgs or {}).items():
        for stem in stems:
            try:
                y = config_migrate.migrate_if_legacy(
                    OmegaConf.load(Path(dir_cfgs) / f"{stem}.yaml"), source=stem
                )
                if (tr := ((y or {}).get("raw") or {}).get("time_ranges")) and len(tr) >= 2:
                    out.setdefault(pcid, []).append((str(tr[0]), str(tr[-1])))
            except OSError:
                lf.exception("read failed for {}", stem)
    return out


def flatten_spans(per_file: Mapping[str, list[tuple[str, str]]]) -> dict[str, tuple[str, str]]:
    """Per-file windows → one ``(min_start, max_end)`` span per pcid (anchor source for :func:`plan_stubs`)."""
    return {p: (min(s for s, _ in w), max(e for _, e in w)) for p, w in per_file.items() if w}


def n_points_from_raw_nc(raw_nc: str | Path | None) -> dict[str, int]:
    """Raw sizes ``{pcid: n}`` from ``*.raw.nc`` time axes (lazy h5py; ``{}`` when unavailable)."""
    try:
        import h5py  # lazy: noh5 distribs skip stride
    except ImportError:
        return {}
    if not raw_nc or not Path(raw_nc).is_file():
        return {}
    try:
        from tcm import format as _fmt  # lazy: avoids import cycle at module load
    except ImportError:
        return {}
    out: dict[str, int] = {}
    try:
        with h5py.File(raw_nc, "r") as h:
            for tbl in h:
                if not tbl.startswith("incl"):
                    continue
                try:
                    n = h[tbl]["time"].shape[0]
                except KeyError:
                    continue
                try:
                    out[_fmt.to_pcid_from_name(tbl)] = int(n)
                except (ValueError, IndexError):
                    continue
    except OSError:
        lf.exception("read failed for {}", raw_nc)
    return out


def generate_from_run(
    proc_dir: str | Path,
    raw_dir: str | Path,
    dir_cfgs: Path,
    cfgs: Mapping[str, list[str]],
    raw_nc: str | Path | None,
    targets: Iterable[str] | None,
    combined_pcids: Iterable[str] | None = None,
    return_: str | None = None,
    overwrite_db: str | None = None,
) -> list[Path]:
    """Orchestrator for :func:`run`: YAML windows + raw-NC sizes → :func:`generate` (phase-gated).

    Gating: ``CFG_FROM_ARGS``/``GEN_NAMES_AND_LOG``/``SAVED_COEFS`` → no-op; ``SAVED_RAW`` →
    raw+diagnostics only; ``export`` drops ``proc`` (NC writes blocked).
    """
    wanted = enabled_targets(targets)
    if not wanted or return_ in ("<cfg_from_args>", "<gen_names_and_log>", "<saved_coefs>"):
        return []
    if return_ == "<saved_raw>":
        wanted = [t for t in wanted if t != "proc"]
    if overwrite_db == "export":
        wanted = [t for t in wanted if t != "proc"]
    if not wanted:
        return []
    spans = flatten_spans(spans_from_run_yamls(Path(dir_cfgs), cfgs))
    if not spans:
        lf.warning("vsz gen skipped — no time_ranges in run YAMLs")
        return []
    return generate(proc_dir, raw_dir, spans, n_points_from_raw_nc(raw_nc), wanted, combined_pcids)
