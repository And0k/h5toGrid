"""Recover processing state from boundary marks in the file log.

Boundaries are the first records after set_probe / set_stage / set_sublevel,
marked by StageContextFilter: ``[# Probe i90]``, ``[## Probe i90›Load]``,
``[### Probe i90›Load›Read]``.  Segments are line spans between consecutive boundaries
of a probe; sublevel segments nest within the stage they name.  A sublevel mark
whose parent stage changed opens that stage first (``tick(Stage.NC)`` arms
``Write›NC`` without emitting a separate ``## Write`` record).
Within-context ``[prefix]`` marks (WARNING+) carry identity but do not affect
segmentation.  Optional ``[# … done]`` marks close a stage/sublevel early;
``done/total`` waits for the denominator.  Run completion is the level-1
terminal boundary ``[# Done]``; it sets :attr:`Reader.ended` and stores its
summary tail for the GUI ``100% done: …`` caption.  A missing terminal boundary
leaves the last stage unfinished (docs/project_developer_guide/CLI.md
§processing.run).

Only the current hierarchy format is parsed — no legacy ``stage N name``
compatibility (old logs may render partial history).

Usage::

    rd = Reader.open(data_dir)             # None when no runs exist
    rd.probes["i90"].stages[3]             # StageSeg(file, a, name, b)
    list(rd.segment("i90", 3))             # physical lines of the stage
    list(rd.segment("i90", 1, "read"))     # all occurrences of sublevel "read"
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Final, Iterator

from utils import log_init

from tcm.states import DONE_MARK, HIER, canonical_name, stage_number

LOG_SUBDIR: Final = Path("cfg_proc") / "log"  # hydra.run.dir convention

_lf = log_init.LoggingStyleAdapter(__name__)

_PROBE_RE: Final = re.compile(r"Probe (?P<pcid>\S+)")
_MARK_RE: Final = re.compile(r"\[(?P<marks>#+)? ?(?P<prefix>[^\]]+)\]")
_DONE_SPEC_RE: Final = re.compile(
    r"^(?P<base>.+?)\s+done(?:\s+(?P<count>\d+)/(?P<total>\d+))?$",
    re.IGNORECASE,
)
_DONE_RE: Final = re.compile(r"\d+ probes: (?P<ok>[\w,]*) ok.*failed \((?P<fail>[\w,]*)\)")
_TERMINAL_RE: Final = re.compile(rf"\[# {re.escape(DONE_MARK)}\]\s*(?P<summary>.*)")


def _canon_name(name: str) -> str:
    """Map a log label to its transport key, keeping acronyms (``NC``/``TSV``)."""
    return name if name.isupper() else canonical_name(name)


def parse_prefix(s: str) -> dict[str, str] | None:
    """Index-free hierarchy ``Probe {id}›Stage›Sub`` → identity.

    Logs carry names only; stage numbers are recovered from the canonical
    stage order by the caller.  ``Done`` is the run-level terminal marker.
    A `` done`` suffix marks a stage/substage completion; the optional
    ``done/total`` counter is returned as ``done`` + ``done_total``.
    Returns ``None`` when no probe/hierarchy starts it.
    """
    if s == DONE_MARK:
        return {"terminal": DONE_MARK}
    base, done = s, None
    if m := _DONE_SPEC_RE.fullmatch(s):
        base = m["base"].strip()
        done = (m["count"] or "", m["total"] or "")
    parts = base.split(HIER)
    out: dict[str, str] = {}
    if parts and (m := _PROBE_RE.fullmatch(parts[0])):
        out["pcid"] = m["pcid"]
        parts = parts[1:]
    elif done is None:
        return None
    for part in parts:
        if not (name := part.strip()):
            continue
        name = _canon_name(name)
        if "name" in out:
            out["sub"] = name
        else:
            out["name"] = name
    if done is not None:
        out["done"] = done[0] or "done"
        if done[0]:
            out["done_total"] = done[1]
    return out


def parse_mark(line: str) -> tuple[int, dict[str, str]] | None:
    """First boundary mark in a log line → (level, identity); 0 = no ``#``."""
    if (m := _MARK_RE.search(line)) is None or (pf := parse_prefix(m["prefix"])) is None:
        return None
    return len(m["marks"]) if m["marks"] else 0, pf


@dataclass(slots=True)
class StageSeg:
    """Line span [a, b) of one stage occurrence in a concrete log file."""

    file: Path
    a: int
    name: str = ""
    b: int | None = None  # None only mid-fold; EOF closes every span
    done: bool = False  # explicit ``[# … done]`` completion marker


@dataclass(slots=True)
class SubSeg:
    """Line span [a, b) of one sublevel occurrence within its stage."""

    file: Path
    a: int
    name: str
    b: int | None = None
    done: bool = False  # explicit ``[# … done]`` completion marker


@dataclass(slots=True)
class ProbeState:
    pcid: str
    idx: str = ""
    stages: dict[int, StageSeg] = field(default_factory=dict)
    subs: dict[int, list[SubSeg]] = field(default_factory=dict)  # stage num → occurrences
    probe: StageSeg | None = None  # full level-1 probe span (latest occurrence)
    last: int = 0
    ok: bool | None = None  # None — no Done line named this probe


class Reader:
    """Fold of boundary marks over the last WINDOW run dirs.

    Last occurrence wins per (pcid, stage num) — a partial re-run in a
    newer dir supersedes older segments.
    """

    WINDOW: Final = 5

    def __init__(self, log_root: Path) -> None:
        self.probes: dict[str, ProbeState] = {}
        self.ended = False
        self.summary = ""  # tail of the latest processing run's terminal boundary
        all_dirs = sorted((d for d in log_root.iterdir() if d.is_dir()), key=lambda p: p.name)
        first_valid: int | None = None
        for i in range(len(all_dirs) - 1, -1, -1):
            if self._has_run_content(all_dirs[i]):
                first_valid = i
                break
            shutil.rmtree(all_dirs[i], ignore_errors=True)
        if first_valid is None:
            self.latest = ""
            self.ended = False
            self.summary = ""
            return
        dirs = all_dirs[max(0, first_valid + 1 - self.WINDOW) : first_valid + 1]
        self.latest = dirs[-1].name if dirs else ""
        last_stage_summary: str | None = None
        for d in dirs:
            saw_stage = False
            dir_summary: str | None = None
            for f in sorted(d.glob("*.log")):
                stages, terminal = self._fold(f)
                saw_stage |= stages
                if terminal is not None:
                    dir_summary = terminal
            # A scan-only dir has no stages and no terminal: keep the latest
            # processing run's outcome instead of treating the scan as a run.
            if saw_stage or dir_summary is not None:
                last_stage_summary = dir_summary
        self.ended = last_stage_summary is not None
        self.summary = last_stage_summary or ""
        if not self.ended and any(p.stages for p in self.probes.values()):
            _lf.warning(
                f"Journal {self.latest}: no [# {DONE_MARK}] — last stage unfinished "
                f"(probes={len(self.probes)})"
            )

    @staticmethod
    def _has_run_content(d: Path) -> bool:
        """True when *d* holds something besides dot-prefixed directories."""
        try:
            return any(not (c.is_dir() and c.name.startswith(".")) for c in d.iterdir())
        except OSError:
            return True

    @staticmethod
    def open(data_dir: Path) -> Reader | None:
        """Reader over <data_dir>/cfg_proc/log; None when no usable run exists."""
        root = data_dir / LOG_SUBDIR
        if not root.is_dir():
            return None
        rd = Reader(root)
        return rd if rd.latest else None

    def segment(self, pcid: str, num: int, sub: str | None = None) -> Iterator[str]:
        """Lines of a stage; of all occurrences of a sublevel when *sub* is given."""
        for seg in self.segments(pcid, num, sub):
            yield from self.lines(seg)

    @staticmethod
    def lines(seg: StageSeg | SubSeg) -> Iterator[str]:
        """Physical lines covered by one span."""
        with open(seg.file, encoding="utf-8", errors="replace") as fh:
            yield from islice(fh, seg.a, seg.b)

    def probe_lines(self, pcid: str) -> Iterator[str]:
        """Every line of *pcid*'s latest level-1 probe span."""
        if not (p := self.probes.get(pcid)) or p.probe is None:
            return
        yield from self.lines(p.probe)

    def segments(self, pcid: str, num: int, sub: str | None = None) -> tuple[StageSeg | SubSeg, ...]:
        """Concrete stage/sublevel spans for *pcid* (file + line range)."""
        if not (p := self.probes.get(pcid)):
            return ()
        if sub is None:
            return (p.stages[num],) if num in p.stages else ()
        return tuple(sseg for sseg in p.subs.get(num, []) if sseg.name == sub)

    def probe_segment(self, pcid: str) -> tuple[Path, int, int] | None:
        """Latest level-1 span of *pcid* as ``(file, start, end)``."""
        if not (p := self.probes.get(pcid)) or p.probe is None:
            return None
        seg = p.probe
        return seg.file, seg.a, seg.b if seg.b is not None else seg.a

    def _fold(self, path: Path) -> tuple[bool, str | None]:
        """Fold one log file; return (saw_stage, terminal_summary)."""
        cur_stage: dict[str, StageSeg] = {}  # pcid → open stage seg in this file
        cur_sub: dict[str, SubSeg] = {}  # pcid → open sublevel seg
        cur_num: dict[str, int] = {}  # pcid → open stage num
        cur_probe: dict[str, StageSeg] = {}  # pcid → open level-1 probe span
        saw_stage = False
        terminal: str | None = None
        last_pcid = ""  # target for run-level ``[# Stage done]`` markers
        n = 0
        with open(path, encoding="utf-8", errors="replace") as fh:
            for n, line in enumerate(fh):
                if (mk := parse_mark(line)) is None:
                    continue
                level, pf = mk
                if pf.get("terminal"):
                    # Terminal edge closes the open stage/sublevel/probe at this
                    # line without creating a probe or stage entry.
                    for seg in (*cur_stage.values(), *cur_sub.values(), *cur_probe.values()):
                        seg.b = n
                    cur_stage.clear()
                    cur_sub.clear()
                    cur_num.clear()
                    cur_probe.clear()
                    terminal = self._done(line)
                    continue
                if "done" in pf:
                    # Optional stage/substage completion.  A counter must reach
                    # its total before the span closes; a bare ``done`` closes it.
                    pcid = pf.get("pcid") or last_pcid
                    if not pcid or pcid not in self.probes:
                        continue
                    count, total = pf.get("done", ""), pf.get("done_total", "")
                    if not (count.isdigit() and total.isdigit() and int(count) < int(total)):
                        if pf.get("sub"):
                            if (sseg := cur_sub.pop(pcid, None)) and sseg.name == pf["sub"]:
                                sseg.b = n + 1
                                sseg.done = True
                        else:
                            if sseg := cur_sub.pop(pcid, None):
                                sseg.b = n + 1
                                sseg.done = True
                            if (sseg := cur_stage.get(pcid)) and (
                                not pf.get("name") or sseg.name == pf["name"]
                            ):
                                sseg.b = n + 1
                                sseg.done = True
                                cur_stage.pop(pcid, None)
                                cur_num.pop(pcid, None)
                    continue

                pcid = pf["pcid"]
                last_pcid = pcid
                p = self.probes.setdefault(pcid, ProbeState(pcid=pcid))
                # Level-1 probe registration: a full span used to reload the
                # whole probe section on a restored tree click.  Probes run
                # sequentially, so any open span of the previous probe closes here.
                if level == 1 and "name" not in pf:
                    for seg in (*cur_stage.values(), *cur_sub.values(), *cur_probe.values()):
                        seg.b = n
                    cur_stage.clear()
                    cur_sub.clear()
                    cur_num.clear()
                    cur_probe.clear()
                    p.probe = StageSeg(file=path, a=n, name=pcid)
                    cur_probe[pcid] = p.probe
                # Stage boundary — or a sublevel whose parent stage differs from
                # the open one (tick(Stage.NC) arms Write›NC with no `## Write`):
                # open that stage first so NC/TSV never attach to Proc.
                cur = cur_stage.get(pcid)
                stage_changed = "name" in pf and cur is not None and cur.name != pf["name"]
                if level >= 2 and "name" in pf and (level == 2 or pcid not in cur_num or stage_changed):
                    saw_stage = True
                    if prev := cur_stage.get(pcid):
                        prev.b = n
                    if sprev := cur_sub.pop(pcid, None):
                        sprev.b = n
                    num = stage_number(pf["name"]) or (max(p.stages, default=0) + 1)
                    p.stages[num] = StageSeg(file=path, a=n, name=pf["name"])
                    p.last = num
                    cur_stage[pcid] = p.stages[num]
                    cur_num[pcid] = num
                if level == 3 and "sub" in pf and (num := cur_num.get(pcid)):
                    if sprev := cur_sub.get(pcid):
                        sprev.b = n
                    sseg = SubSeg(file=path, a=n, name=pf["sub"])
                    p.subs.setdefault(num, []).append(sseg)
                    cur_sub[pcid] = sseg
                # level 0/1: identity only (WARNING / probe registration)
        for seg in (*cur_stage.values(), *cur_sub.values(), *cur_probe.values()):
            seg.b = n + 1  # EOF closes every span
        return saw_stage, terminal

    def _done(self, line: str) -> str:
        """Apply terminal outcome; return the summary tail ('' when absent)."""
        if (m := _TERMINAL_RE.search(line)) is None:
            return ""
        summary = m["summary"].strip()
        if not (m := _DONE_RE.search(summary)):
            return summary
        for pcid in m["ok"].split(","):
            if pcid and (p := self.probes.get(pcid)):
                p.ok = True
        for pcid in m["fail"].split(","):
            if pcid and (p := self.probes.get(pcid)):
                p.ok = False
        return summary
