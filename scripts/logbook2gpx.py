#!/usr/bin/env python
"""Convert an OpenCPN ``logbook.txt`` into a GPX file via GPSBabel.

Usage::

    python scripts/logbook2gpx.py B:\\Cruises\\BalticSea\\261006_ANS62\\navigation\\logbook.txt
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

# GPSBabel installation (Windows).
GPSBABEL = Path(r"C:\Program Files\GPSBabel\gpsbabel.exe")

# Visual confusable Latin -> Cyrillic letters used in cruise/vessel codes.
_LAT_TO_CYR = str.maketrans(
    {
        "A": "А",
        "B": "Б",
        "C": "С",
        "E": "Е",
        "H": "Н",
        "K": "К",
        "M": "М",
        "N": "Н",
        "O": "О",
        "P": "П",
        "S": "С",
        "T": "Т",
        "X": "Х",
        "Y": "У",
    }
)

_RX1 = re.compile(
    r"^[^\t]*\t(\d)(\d)?[^\t]*\t(\d)(\d)?[^\t]*\t(\d+)[^\t]*\t"
    r"(\d)(\d)?[^\t]*\t(\d)(\d)?[^\t]*\t(\d+)[^\t]*(?:\t[^\t]*){4}\t"
    r"(\d+[^NS]*[NS])[^\d]*(\d+[^EW]*[EW])[^\t]*(?:\t[^\t]*){2}\t"
    r"(?:([\d.]* *[^\t ]*)|(?:-nan\(ind\) kts)) (?:\t[^\t]*)\t"
    r"([^\t]*)\t([^\t]*).*$"
)


def _derive_prefix(path: Path) -> str:
    """Cyrillic vessel prefix (e.g. ``АНС62``) from a cruise path."""
    m = re.search(r"([A-Za-z]+)(\d+)", str(path))
    if not m:
        return "АБП64"
    return m.group(0).translate(_LAT_TO_CYR)


def _extract_station(desc: str, prefix: str) -> str | None:
    """Best-effort station number from a raw description."""
    _nm = re.search(r"\d+", prefix)
    num_prefix = _nm.group(0) if _nm else ""
    pats = [
        rf"{re.escape(prefix)}([\d_]+[А-Яа-яA-Za-z]*)",
        r"ст\.\s*" + re.escape(prefix) + r"\s*([\d_]+[А-Яа-яA-Za-z]*)",
        r"ст[^\d ]*([\d_]+[А-Яа-яA-Za-z]*)",
    ]
    if num_prefix:
        pats.append(rf"\b({num_prefix}[\s_]*[\d_]+[А-Яа-яA-Za-z]*)\b")
    if num_prefix:
        pats.append(rf"\b({num_prefix}[\s_]*[\d_]+[А-Яа-яA-Za-z]*)\b")
    for pat in pats:
        m = re.search(pat, desc, re.IGNORECASE)
        if m:
            val = m.group(1).strip().lstrip("_")
            # Strip the leading cruise number from numeric-only station ids.
            if num_prefix and val.startswith(num_prefix) and len(val) > len(num_prefix):
                val = val[len(num_prefix) :].lstrip("_")
            return val
    return None


def _desc_conv(desc: str, prefix: str, current_station: str | None) -> str:
    """Normalize a Remarks value: station number first, then remaining text."""
    station = _extract_station(desc, prefix)
    if station is None:
        station = current_station

    _nm = re.search(r"\d+", prefix)
    num_prefix = _nm.group(0) if _nm else ""

    # Treat escaped newlines as whitespace and remove station markers.
    text = desc.replace("\\n", " ")
    text = re.sub(rf"{re.escape(prefix)}\s*[\d_]+[А-Яа-яA-Za-z]*", " ", text, flags=re.IGNORECASE)
    if num_prefix:
        text = re.sub(
            r"ст[^\d]*?" + num_prefix + r"[\s_]*[\d_]+[А-Яа-яA-Za-z]*",
            " ",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(rf"\b{num_prefix}[\s_]*\d[\d_]*[А-Яа-яA-Za-z]*\b", " ", text)
    # Normalize whitespace and drop spaces before commas.
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+,", ",", text)
    text = text.strip(" .,")
    if station:
        return f"{station}. {text}".strip() if text else f"{station}."
    return text


def _style_path(inp: Path) -> Path:
    for cand in (
        Path(f"{inp.drive}\\WorkData\\~pattern~\\txt2gpx\\logbook.style"),
        Path(r"B:\WorkData\~pattern~\txt2gpx\logbook.style"),
        Path(r"D:\WorkData\~pattern~\txt2gpx\logbook.style"),
    ):
        if cand.is_file():
            return cand
    return Path(r"B:\WorkData\~pattern~\txt2gpx\logbook.style")


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: logbook2gpx.py <path to logbook.txt>", file=sys.stderr)
        return 2
    inp = Path(sys.argv[1]).expanduser().resolve()
    if not inp.is_file():
        print(f"Input file not found: {inp}", file=sys.stderr)
        return 1

    prefix = _derive_prefix(inp)
    fmt_path = inp.with_name(f"{inp.stem}-fmt.txt")
    gpx_path = Path(str(fmt_path) + ".gpx")

    current_station: str | None = None
    out_rows: list[str] = []
    for line in inp.read_text(encoding="utf-8").splitlines():
        m = _RX1.match(line)
        if not m:
            continue
        g = m.groups()
        month = int(g[0] + (g[1] or "")) + 1
        day = int(g[2] + (g[3] or ""))
        year = g[4]
        hour = int(g[5] + (g[6] or ""))
        minute = int(g[7] + (g[8] or ""))
        dt = f"{year}-{month:02d}-{day:02d} {hour:02d}:{minute:02d}Z"
        lat = g[10]
        lon = g[11]
        speed = (g[12] or "").strip()
        depth = (g[13] or "").strip()
        raw_desc = g[14] or ""
        station = _extract_station(raw_desc, prefix)
        if station is not None:
            current_station = station
        desc = _desc_conv(raw_desc, prefix, current_station)
        desc = re.sub(r"\s+", " ", desc).strip()
        if not desc:
            continue  # remove empty rows
        out_rows.append(f"{dt}\t{lat}\t{lon}\t{speed}\t{depth}\t{desc}")

    with fmt_path.open("w", encoding="utf-8", newline="\r\n") as fh:
        fh.write("DateTime\tLat\tLon\tSpeed\tDepth\tRemarks\n")
        for row in out_rows:
            fh.write(row + "\n")
    print(f"Wrote {len(out_rows)} rows to {fmt_path}")

    style = _style_path(inp)
    cmd = [
        str(GPSBABEL),
        "-w",
        "-i",
        f"xcsv,style={style}",
        "-f",
        str(fmt_path),
        "-o",
        "gpx",
        "-F",
        str(gpx_path),
    ]
    print("Running:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)
    if proc.returncode != 0:
        print(f"GPSBabel failed with code {proc.returncode}", file=sys.stderr)
        return proc.returncode
    print(f"GPX written to {gpx_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
