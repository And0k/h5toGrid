#!/usr/bin/env python
"""Validate GPX and repair files rejected by Garmin MapSource."""

from __future__ import annotations

import argparse
import copy
import datetime as _dt
import os
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

EXE_DEFAULT = r"C:\Programs\_geography\Garmin\MapSource\MapSource6163EN.exe"
IMPORT_FAIL_TEXT = "could not be imported"


def log(msg: str) -> None:
    print(msg, flush=True)


def validate_xml_gpx(path: Path) -> None:
    tree = ET.parse(path)
    root = tree.getroot()
    ns = _ns(root)
    if not (root.tag == "gpx" or root.tag.endswith("}gpx")):
        raise ValueError(f"root element is not <gpx>: {root.tag}")
    if root.get("version") not in {"1.0", "1.1"}:
        raise ValueError(f"unsupported GPX version: {root.get('version')}")
    n_trk = 0
    n_pt = 0
    for trk in root.findall(f"{ns}trk"):
        n_trk += 1
        for seg in trk.findall(f"{ns}trkseg"):
            for pt in seg.findall(f"{ns}trkpt"):
                n_pt += 1
                try:
                    lat = float(pt.get("lat"))
                    lon = float(pt.get("lon"))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"bad trkpt lat/lon: {pt.attrib}") from exc
                if not (-90.0 <= lat <= 90.0):
                    raise ValueError(f"latitude out of range: {lat}")
                if not (-180.0 <= lon <= 180.0):
                    raise ValueError(f"longitude out of range: {lon}")
                for t_el in pt.findall(f"{ns}time"):
                    _parse_time(t_el.text or "")
    log(f"XML/GPX validation OK: {n_trk} tracks, {n_pt} trackpoints")


def _ns(root: ET.Element) -> str:
    tag = root.tag
    return tag[: tag.index("}") + 1] if "}" in tag else ""


def _parse_time(value: str) -> None:
    v = value.strip()
    if v.endswith("Z"):
        v = v[:-1] + "+00:00"
    _dt.datetime.fromisoformat(v)


def _close_proc(proc: subprocess.Popen) -> None:
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=8)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass
    try:
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass


def _windows_text():
    import win32gui

    result = []

    def cb(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return
        try:
            title = win32gui.GetWindowText(hwnd)
        except Exception:
            title = ""
        texts = []

        def ccb(ch, _):
            try:
                t = win32gui.GetWindowText(ch)
            except Exception:
                t = ""
            if t.strip():
                texts.append(t)

        try:
            win32gui.EnumChildWindows(hwnd, ccb, None)
        except Exception:
            pass
        if title.strip() or texts:
            result.append((hwnd, title, texts))

    win32gui.EnumWindows(cb, None)
    return result


def mapsource_imports(path: Path, exe: Path, timeout: float = 25.0) -> bool:
    proc = subprocess.Popen(
        [str(exe), str(path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    stem = path.stem.lower()
    deadline = time.time() + timeout
    failed = False
    success_seen_at = None
    try:
        while time.time() < deadline:
            wins = _windows_text()
            for _hwnd, title, texts in wins:
                joined = "\n".join(texts)
                if IMPORT_FAIL_TEXT in joined.lower() or IMPORT_FAIL_TEXT in title.lower():
                    failed = True
                    break
            if failed:
                break
            for _hwnd, title, _texts in wins:
                low = title.lower()
                if low.endswith("- mapsource") and stem in low:
                    if success_seen_at is None:
                        success_seen_at = time.time()
                    break
            else:
                success_seen_at = None
            if success_seen_at is not None and time.time() - success_seen_at >= 2.0:
                break
            if proc.poll() is not None and success_seen_at is None and not failed:
                failed = True
                break
            time.sleep(0.5)
    finally:
        _close_proc(proc)
        time.sleep(1.0)
    return (not failed) and (success_seen_at is not None)


def _make_part(root: ET.Element, kind: str, keep) -> ET.Element:
    new_root = copy.deepcopy(root)
    ns = _ns(new_root)
    keep = set(keep)
    if kind == "trk":
        tracks = new_root.findall(f"{ns}trk")
        for i, el in enumerate(tracks):
            if i not in keep:
                new_root.remove(el)
    elif kind == "trkseg":
        tracks = new_root.findall(f"{ns}trk")
        track = tracks[0]
        segs = track.findall(f"{ns}trkseg")
        for i, el in enumerate(segs):
            if i not in keep:
                track.remove(el)
    elif kind == "trkpt":
        tracks = new_root.findall(f"{ns}trk")
        track = tracks[0]
        segs = track.findall(f"{ns}trkseg")
        seg = segs[0]
        pts = seg.findall(f"{ns}trkpt")
        for i, el in enumerate(pts):
            if i not in keep:
                seg.remove(el)
    else:
        raise ValueError(f"unknown split kind: {kind}")
    return new_root


def _split_items(root: ET.Element):
    ns = _ns(root)
    trks = root.findall(f"{ns}trk")
    if len(trks) > 1:
        return trks, "trk"
    if len(trks) == 1:
        track = trks[0]
        segs = track.findall(f"{ns}trkseg")
        if len(segs) > 1:
            return segs, "trkseg"
        if segs:
            pts = segs[0].findall(f"{ns}trkpt")
            if len(pts) > 1:
                return pts, "trkpt"
    return None, None


def _serialize(root: ET.Element) -> str:
    ns = _ns(root)
    ET.register_namespace("", ns.strip("{}"))
    ET.register_namespace("xsi", "http://www.w3.org/2001/XMLSchema-instance")
    ET.register_namespace("gpxx", "http://www.garmin.com/xmlschemas/GpxExtensions/v3")
    ET.register_namespace("opencpn", "http://www.opencpn.org")
    body = ET.tostring(root, encoding="unicode")
    return '<?xml version="1.0"?>\n' + body + "\n"


def _write_temp_gpx(text: str) -> Path:
    fd, name = tempfile.mkstemp(prefix="gpxpart_", suffix=".gpx")
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return Path(name)


def _find_offending(root_text: str, exe: Path):
    root = ET.fromstring(root_text)
    items, kind = _split_items(root)
    if not items or not kind:
        ns = _ns(root)
        trks = root.findall(f"{ns}trk")
        segs = trks[0].findall(f"{ns}trkseg") if trks else []
        pts = segs[0].findall(f"{ns}trkpt") if segs else []
        if pts:
            kind = "trkpt"
        elif segs:
            kind = "trkseg"
        elif trks:
            kind = "trk"
        else:
            kind = "trkpt"
        return kind, root_text

    n = len(items)
    mid = n // 2 if n > 1 else 1
    halves = [list(range(0, mid)), list(range(mid, n))]
    halves = [h for h in halves if h]
    uniq = []
    for h in halves:
        if h not in uniq:
            uniq.append(h)
    halves = uniq

    for indices in halves:
        part_root = _make_part(root, kind, indices)
        part_text = _serialize(part_root)
        part_path = _write_temp_gpx(part_text)
        ok = mapsource_imports(part_path, exe)
        try:
            part_path.unlink(missing_ok=True)
        except Exception:
            pass
        log(
            f"  part kind={kind} indices={indices[0]}..{indices[-1]} bytes={len(part_text)} -> {'OK' if ok else 'FAIL'}"
        )
        if not ok:
            return _find_offending(part_text, exe)

    for i in range(n):
        part_root = _make_part(root, kind, [i])
        part_text = _serialize(part_root)
        part_path = _write_temp_gpx(part_text)
        ok = mapsource_imports(part_path, exe)
        try:
            part_path.unlink(missing_ok=True)
        except Exception:
            pass
        if not ok:
            return _find_offending(part_text, exe)

    return None, None


def _remove_offending(original: str, kind: str, offending_xml: str):
    if kind == "trkpt":
        m = re.search(r'lat="([^"]*)"\s+lon="([^"]*)"', offending_xml)
        if not m:
            return original, False
        lat, lon = m.group(1), m.group(2)
        tm = re.search(r"<time>(.*?)</time>", offending_xml, re.S)
        time_val = tm.group(1).strip() if tm else None
        lines = original.splitlines(keepends=True)
        i = 0
        while i < len(lines):
            if f'<trkpt lat="{lat}" lon="{lon}">' in lines[i]:
                j = i
                while j < len(lines) and "</trkpt>" not in lines[j]:
                    j += 1
                if j < len(lines):
                    block = "".join(lines[i : j + 1])
                    if time_val is None or time_val in block:
                        del lines[i : j + 1]
                        return "".join(lines), True
            i += 1
        return original, False

    if kind == "trk":
        m = re.search(r"<name>(.*?)</name>", offending_xml, re.S)
        name = m.group(1).strip() if m else None
        for mblk in re.finditer(r"<trk>.*?</trk>", original, re.S):
            if name is None or f"<name>{name}</name>" in mblk.group(0):
                new = original[: mblk.start()] + original[mblk.end() :]
                return new, True
        return original, False

    if kind == "trkseg":
        mblk = re.search(r"<trkseg>.*?</trkseg>", original, re.S)
        if mblk:
            return original[: mblk.start()] + original[mblk.end() :], True
        return original, False

    if offending_xml.strip() in original:
        return original.replace(offending_xml, "", 1), True
    return original, False


def _is_valid_time(value):
    if value is None:
        return True
    v = value.strip()
    if not v:
        return False
    try:
        _parse_time(v)
    except Exception:
        return False
    return True


def remove_invalid_time_points(text):
    removed = 0

    def repl(match):
        nonlocal removed
        block = match.group(0)
        tm = re.search(r"<time\b[^>]*>(.*?)</time>", block, re.S)
        if tm:
            val = tm.group(1)
        elif re.search(r"<time\b[^>]*/>", block):
            val = ""
        else:
            val = None
        if val is not None and not _is_valid_time(val):
            removed += 1
            return ""
        return block

    new_text = re.sub(r"<trkpt\b[^>]*>.*?</trkpt>", repl, text, flags=re.S)
    return new_text, removed


def main() -> int:
    ap = argparse.ArgumentParser(description="Repair GPX rejected by MapSource")
    ap.add_argument("input", nargs="?", default=r"B:\Cruises\BalticSea\261006_ANS62\navigation\tracks.gpx")
    ap.add_argument("--exe", default=EXE_DEFAULT)
    ap.add_argument("--output", default=None, help="corrected output path")
    ap.add_argument("--max-fixes", type=int, default=10)
    args = ap.parse_args()

    inp = Path(args.input)
    exe = Path(args.exe)
    if not inp.is_file():
        log(f"input not found: {inp}")
        return 2
    if not exe.is_file():
        log(f"exe not found: {exe}")
        return 2

    try:
        validate_xml_gpx(inp)
    except Exception as exc:
        log(f"validation failed: {exc}; continuing with repair")

    log(f"checking import of {inp} in MapSource...")
    if mapsource_imports(inp, exe):
        log("MapSource imports file OK; no repair needed.")
        return 0

    log("MapSource could not import file; starting binary search.")

    text = inp.read_text(encoding="utf-8")
    out_path = Path(args.output) if args.output else inp.with_name(inp.stem + "_corrected.gpx")

    text, bad_time_count = remove_invalid_time_points(text)
    if bad_time_count:
        out_path.write_bytes(text.encode("utf-8"))
        log(f"removed {bad_time_count} trackpoint(s) with invalid time records -> {out_path}")
        log("checking corrected file in MapSource...")
        if mapsource_imports(out_path, exe):
            log("corrected file imports OK.")
            return 0
        log("still fails after time-record fix; continuing with binary search.")
    else:
        log("all trackpoint time records valid.")

    for iteration in range(1, args.max_fixes + 1):
        log(f"=== repair iteration {iteration} ===")
        kind, offending = _find_offending(text, exe)
        log(f"offending kind={kind}")
        if offending is None:
            log("could not pinpoint offending element.")
            break
        preview = offending.strip().replace("\n", " ")
        if len(preview) > 200:
            preview = preview[:200] + "..."
        log(f"offending preview: {preview}")

        new_text, removed = _remove_offending(text, kind or "", offending)
        if not removed:
            log("failed to remove offending element from text.")
            break
        text = new_text
        out_path.write_bytes(text.encode("utf-8"))
        log(f"saved corrected candidate: {out_path}")

        log("re-checking corrected file in MapSource...")
        if mapsource_imports(out_path, exe):
            log("corrected file imports OK.")
            return 0
        log("corrected file still fails; looking for next bad element.")

    log("repair finished without confirmed success.")
    return 1


if __name__ == "__main__":
    try:
        import win32gui  # noqa: F401
    except Exception as exc:
        print(f"pywin32 required: {exc}")
        sys.exit(2)
    raise SystemExit(main())
