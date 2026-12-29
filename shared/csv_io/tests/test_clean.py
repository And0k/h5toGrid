"""Tests for `csv_io.clean` ⇒ oracle = naive per-line Python rules; restore = own twin, GNU patch, git apply."""

import concurrent.futures
import csv
import io
import os
import pathlib
import random
import re
import shutil
import subprocess
import threading
import time

import numpy as np
import pandas as pd
import pytest

from csv_io import clean as cc
from csv_io import time_corr

DTYPE = {"a": "int64", "b": "float64", "c": "int64"}
HEAD = b"time,a,b,c"
needs_patch = pytest.mark.skipif(shutil.which("patch") is None, reason="GNU patch not installed")
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


@pytest.fixture(autouse=True, params=[None, 40, 150, 1000], ids=["1blk", "blk40", "blk150", "blk1000"])
def block_bytes(request, monkeypatch):
    """Run EVERY test with tiny scan blocks too ⇒ block seams cut through lines, hunks, CRLFs and heads."""
    if request.param is not None:
        monkeypatch.setattr(cc, "_BLOCK_BYTES", request.param)


def good(i: int) -> bytes:
    return f"2024-01-01 00:00:{i % 60:02d},{i},{i * 0.5:.2f},{i * 2}".encode()


def build(lines: list[bytes], *, eol: bytes = b"\n", tail: bytes = b"") -> bytes:
    """Header + lines, each terminated by ``eol``; ``tail`` is appended unterminated."""
    return eol.join([HEAD, *lines]) + eol + tail


def oracle(raw: bytes, *, ncols: int = 4, allowed: bytes = cc._ASCII_OK) -> tuple[list[bytes], bytes]:
    """Naive rules ⇒ (surviving lines incl. header, sanitised original) without numpy."""
    parts = raw.split(b"\n")
    last_open = parts[-1] != b""  # unterminated last line
    lines = [p + b"\n" for p in parts[:-1]] + ([parts[-1]] if last_open else [])
    kept, expected = [lines[0]], [lines[0]]
    for k, line in enumerate(lines[1:], start=1):
        term = b"\r\n" if line.endswith(b"\r\n") else b"\n" if line.endswith(b"\n") else b""
        body = line[: len(line) - len(term)]
        is_open_tail = k == len(lines) - 1 and last_open
        ok = (
            body != b""
            and body.count(b",") + 1 == ncols
            and all(c in allowed for c in body)
            and not is_open_tail
        )
        if ok:
            kept.append(line)
        expected.append(line if ok else body.translate(cc._SAN) + term)
    return kept, b"".join(expected)


def run_restorers(d: pathlib.Path, name: str = "t.csv") -> dict[str, bytes]:
    """Restore with every available tool ⇒ {tool: bytes}; git apply works on a copy (it rewrites in place)."""
    diff = undo(d / name)
    out = {"python": cc.restore_csv(d / f"@{name}", diff=diff)}
    if shutil.which("patch"):
        subprocess.run(
            ["patch", "-R", "--binary", "-o", "r.csv", f"@{name}", "-i", diff.name],
            cwd=d,
            check=True,
            capture_output=True,
        )
        out["patch"] = (d / "r.csv").read_bytes()
    if shutil.which("git"):
        shutil.copy(d / f"@{name}", d / "g.csv")
        subprocess.run(
            # autocrlf would rewrite the restored EOLs on Windows ⇒ compare raw bytes only
            ["git", "-c", "core.autocrlf=false", "apply", "-R", "-p0", "--unidiff-zero", diff.name],
            cwd=d,
            check=True,
            capture_output=True,
        )
        (d / f"@{name}").replace(d / "g_out.csv")
        shutil.move(d / "g.csv", d / f"@{name}")
        out["git"] = (d / "g_out.csv").read_bytes()
    return out


def clean(path: pathlib.Path, **kwargs) -> pd.DataFrame:
    return cc.clean_csv(path, dtype=DTYPE, **kwargs)


def undo(src: pathlib.Path, dest: pathlib.Path | None = None) -> pathlib.Path:
    """Diff path the cleaner writes for *src* → *dest* (default ``@src.name``, lower-case extension)."""
    return cc.diff_path(src, cc.lower_ext(dest or src.with_name(f"@{src.name}")))


def test_created_names_use_lowercase_extension():
    src = pathlib.Path("INKL_P01.TXT")
    dest = cc.lower_ext(src.with_name("@i_p1.TXT"))
    assert dest.name == "@i_p1.txt", "corrected file extension is lower-case"
    assert cc.diff_path(src, dest).name == "INKL_P01(@i_p1.txt).diff", "diff names source and result"


def test_concurrent_clean_of_same_dest_is_serialised(tmp_path, monkeypatch):
    """Two workers on one file: parsing overlaps (private temps), the locked commit does not."""
    (src := tmp_path / "t.csv").write_bytes(build([good(1), b"junk", good(2)]))
    real, active, overlaps = cc._Stage._finish, 0, []

    def slow(*args, **kwargs):
        nonlocal active
        active += 1
        overlaps.append(active)
        time.sleep(0.05)
        try:
            return real(*args, **kwargs)
        finally:
            active -= 1

    monkeypatch.setattr(cc._Stage, "_finish", slow)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        frames = [f.result() for f in [pool.submit(clean, src) for _ in range(2)]]
    assert max(overlaps) == 1, f"same destination committed concurrently: {overlaps}"
    pd.testing.assert_frame_equal(frames[0], frames[1])
    assert (tmp_path / "@t.csv").is_file() and undo(src).is_file(), "one corrected file and one diff"
    assert not list(tmp_path.glob("*.tmp")), "no staging leftovers"


def test_clean_file_is_only_renamed(tmp_path):
    raw = build([good(i) for i in range(1, 50)])
    (src := tmp_path / "t.csv").write_bytes(raw)
    df = clean(src)
    assert df.shape == (49, 4), "all rows survive"
    assert not src.exists(), "original renamed"
    assert (tmp_path / "@t.csv").read_bytes() == raw, "content untouched"
    assert not undo(tmp_path / "t.csv").exists(), "no diff for clean file"


def test_empty_file_is_renamed(tmp_path):
    (src := tmp_path / "t.csv").write_bytes(b"")
    df = cc.clean_csv(src)
    assert df.empty, "empty frame"
    assert (tmp_path / "@t.csv").read_bytes() == b"", "empty stays empty"


def test_stale_diff_removed_on_clean_run(tmp_path):
    undo(tmp_path / "t.csv").write_text("stale")
    (tmp_path / "t.csv").write_bytes(build([good(1)]))
    clean(tmp_path / "t.csv")
    assert not undo(tmp_path / "t.csv").exists(), "stale undo-patch would mislead"


@pytest.mark.parametrize("eol", [b"\n", b"\r\n"], ids=["LF", "CRLF"])
def test_defects_roundtrip(tmp_path, eol):
    lines = [good(i) for i in range(1, 12)]
    lines[1] = b"2024-01-01 00:00:02,2,1.00"  # too few fields
    lines[3] = b"2024-01-01 00:00:04,4,2.00,\x00\xff8"  # NUL + non-UTF-8
    lines[5] = b""  # blank
    lines[7] = b"2024-01-01 00:00:08,8,4.\r00,16"  # lone CR
    lines[9] = good(10) + b",extra"  # too many fields
    raw = build(lines, eol=eol, tail=b"2024-01-01 00:00:99,99,49.5")  # truncated tail, no LF
    (src := tmp_path / "t.csv").write_bytes(raw)

    df = clean(src)
    kept, expected = oracle(raw)
    assert (tmp_path / "@t.csv").read_bytes() == b"".join(kept), "clean file = oracle survivors"
    assert df.shape[0] == len(kept) - 1, "pandas rows = surviving data lines"
    assert not src.exists(), "original unlinked after verified round trip"

    diff = undo(tmp_path / "t.csv").read_bytes()
    assert diff.isascii() and b"\x00" not in diff, "diff stays printable ASCII"
    assert all(v == expected for v in run_restorers(tmp_path).values()), "every restorer ≡ sanitised original"


def test_diff_header_arithmetic(tmp_path):
    """First line, adjacent run, last line ⇒ hunk offsets K = L-1-removed_before."""
    raw = build([b"x", good(1), b"y", b"z", good(2), b"w"])
    (tmp_path / "t.csv").write_bytes(raw)
    clean(tmp_path / "t.csv")
    hunks = [ln for ln in undo(tmp_path / "t.csv").read_text().splitlines() if ln.startswith("@@")]
    assert [h.split(" @@")[0] for h in hunks] == ["@@ -2,1 +1,0", "@@ -4,2 +2,0", "@@ -7,1 +3,0"], hunks


@pytest.mark.parametrize("seed", range(10))
def test_diff_writer_appends_like_unidiff(seed):
    """Incremental hunks (one per flagged run, trims included) ⇒ byte-identical to `_unidiff`."""
    rng = random.Random(seed)
    defects = [b"", b"junk", b"1,2", b"a,b,c,d,e", b"\x00,\xff,\x80,\x01"]
    lines = [rng.choice(defects) if rng.random() < 0.4 else good(i) for i in range(rng.randint(0, 30))]
    raw = build(lines, eol=rng.choice([b"\n", b"\r\n"]), tail=rng.choice([b"", good(7)]))
    fmt = cc.Fmt(row=re.compile(rb"\d+,\d+,\d+\.\d+,\d+"))  # trims some junk lines ⇒ `plus` hunks
    st = cc.scan(np.frombuffer(raw, dtype=np.uint8), fmt=fmt)
    st.trim.update(cc._salvage(st, fmt=fmt))
    st.why[np.searchsorted(st.line, np.fromiter(st.trim, dtype=np.int64))] |= cc.Why.TRIM.value
    meta = {"tool": "test", "lines": st.n_lines}
    w = cc._DiffWriter(name="t.csv", meta=meta)
    san, open_ = cc._sanitised(st), (st.stops == st.ce).tolist()
    for run in np.split(np.arange(st.line.size), np.flatnonzero(np.ediff1d(st.line) > 1) + 1):
        ln = st.line[run].tolist()
        w.hunk(
            ln[0],
            np.bitwise_or.reduce(st.why[run]).item(),
            [(san[p], open_[p]) for p in run.tolist()],
            [st.trim[x] for x in ln if x in st.trim],
        )
    assert w.bytes() == cc._unidiff(st, name="t.csv", meta=meta), f"seed={seed}"


@pytest.mark.parametrize("seed", range(40))
def test_fuzz_against_oracle(tmp_path, seed):
    rng = random.Random(seed)
    defects = [b"", b"junk", b"1,2", b"a,b,c,d,e", b"\x00,\xff,\x80,\x01", b"2024,1,0.5,2\r3"]
    lines = [rng.choice(defects) if rng.random() < 0.3 else good(i) for i in range(rng.randint(0, 40))]
    eol = rng.choice([b"\n", b"\r\n"])
    tail = rng.choice([b"", b"", good(7), b"7,7"])
    raw = build(lines, eol=eol, tail=tail)
    (src := tmp_path / "t.csv").write_bytes(raw)

    kept, expected = oracle(raw)
    df = cc.clean_csv(src)  # inference only ⇒ no dtype rejections, byte rules decide
    reference = pd.read_csv(io.BytesIO(b"".join(kept)), quoting=csv.QUOTE_NONE)  # same rules, buffered
    pd.testing.assert_frame_equal(df, reference, obj=f"seed={seed} frame")
    if raw == b"".join(kept):
        assert (tmp_path / "@t.csv").read_bytes() == raw and not undo(tmp_path / "t.csv").exists()
        return
    assert (tmp_path / "@t.csv").read_bytes() == b"".join(kept), f"seed={seed} clean content"
    assert all(v == expected for v in run_restorers(tmp_path).values()), f"seed={seed} restore"


def test_pandas_rejection_is_localised(tmp_path, monkeypatch):
    """Token valid by bytes + field count but not by dtype ⇒ block bisection finds exactly those rows."""
    monkeypatch.setattr(cc, "_BLOCK", 16)
    monkeypatch.setattr(cc, "_BLOCK_BYTES", 1 << 25)  # one scan block ⇒ bisection blocks are the only cuts
    spans, make_probe = [], cc._block_probe

    def spy(*args, **kwargs):
        probe = make_probe(*args, **kwargs)
        return lambda lo, hi: (spans.append(hi - lo), probe(lo, hi))[1]

    monkeypatch.setattr(cc, "_block_probe", spy)
    lines = [good(i) for i in range(1, 201)]
    bad_at = {0, 17, 18, 100, 199}
    for k in bad_at:
        lines[k] = lines[k].replace(f",{k + 1},".encode(), b",1.2.3,", 1)  # unparsable int in column a
    (src := tmp_path / "t.csv").write_bytes(build(lines))

    df = clean(src)
    assert df["a"].tolist() == [i for i in range(1, 201) if i - 1 not in bad_at], (
        "exactly the rejected rows go"
    )
    hunks = [h for h in undo(tmp_path / "t.csv").read_text().splitlines() if h.startswith("@@")]
    assert len(hunks) == 4 and all(h.endswith(" parse") for h in hunks), (
        "rows 17-18 share a hunk, all 'parse'"
    )
    assert cc.restore_csv(tmp_path / "@t.csv") == build(lines), "all-ASCII ⇒ exact original"
    assert max(spans) == 16 and spans.count(16) == 200 // 16, (
        "200 rows probed as 12 full blocks, not one span"
    )


def test_nonrow_parse_error_propagates(tmp_path):
    (tmp_path / "t.csv").write_bytes(build([good(1), good(2)]))
    with pytest.raises((ValueError, KeyError)):
        cc.clean_csv(tmp_path / "t.csv", dtype=DTYPE, usecols=["nope"])
    assert (tmp_path / "t.csv").exists(), "original kept when the failure is not row-attributable"


def test_validate_hook_drops_rows(tmp_path):
    lines = [good(i) for i in range(1, 21)]
    (src := tmp_path / "t.csv").write_bytes(build(lines))
    df = clean(src, validate=lambda d: (d["a"] % 5 != 0).to_numpy())
    assert df["a"].tolist() == [i for i in range(1, 21) if i % 5], "hook mask applied to DataFrame"
    assert (tmp_path / "@t.csv").read_bytes() == build([x for i, x in enumerate(lines, 1) if i % 5]), (
        "file too"
    )
    assert cc.restore_csv(tmp_path / "@t.csv") == build(lines), "validate-dropped lines restorable"
    assert "valid" in undo(tmp_path / "t.csv").read_text(), "reason recorded"


def test_drop_at_flags_edge_rows_into_diff(tmp_path):
    lines = [good(i) for i in range(1, 21)]
    raw = build(lines)
    (src := tmp_path / "t.csv").write_bytes(raw)
    df = clean(src, drop_at=lambda d: [(0, 3)] if len(d) == 20 else [])
    assert df["a"].tolist() == list(range(4, 21)), "edge rows are gone from the clean frame"
    assert (tmp_path / "@t.csv").read_bytes() == build(lines[3:]), "and from the clean file"
    assert cc.restore_csv(tmp_path / "@t.csv") == raw, "edge rows are restorable from the undo diff"
    assert "valid" in undo(tmp_path / "t.csv").read_text(), "drop reason recorded in the diff"


def test_idempotent_rerun_reads_at_copy(tmp_path):
    (src := tmp_path / "t.csv").write_bytes(build([good(1), b"junk", good(2)]))
    first = clean(src)
    again = clean(src)  # original is gone ⇒ @-copy
    pd.testing.assert_frame_equal(first, again)


def test_tsv_and_preamble(tmp_path):
    raw = b"# firmware 1.2\nt\tx\n1\t2\n3\n4\t5\n"
    (src := tmp_path / "t.tsv").write_bytes(raw)
    df = cc.clean_csv(src, fmt=cc.Fmt(sep="\t", n_head=2))
    assert df.to_dict("list") == {"t": [1, 4], "x": [2, 5]}, "preamble kept verbatim, header = last head line"
    assert (tmp_path / "@t.tsv").read_bytes() == b"# firmware 1.2\nt\tx\n1\t2\n4\t5\n"


def test_roundtrip_mismatch_keeps_original(tmp_path, monkeypatch):
    (src := tmp_path / "t.csv").write_bytes(build([good(1), b"junk", good(2)]))
    monkeypatch.setattr(cc, "_restore_stream", lambda *a, **k: [b"wrong"])
    with pytest.raises(RuntimeError, match="round-trip mismatch"):
        clean(src)
    assert src.exists(), "verification failed, not the source ⇒ the original must stay readable"
    qdir = tmp_path / "quarantine"
    assert list(qdir.glob("@t.csv.*.clean.tmp")), "staged clean output kept"
    assert not (tmp_path / "@t.csv").exists() and not undo(tmp_path / "t.csv").exists(), "nothing published"


def test_scan_vectorised_matches_flags():
    raw = np.frombuffer(b"h,h\n1,2\n\n3\n4,5", dtype=np.uint8)
    st = cc.scan(raw, fmt=cc.Fmt())
    assert st.line.tolist() == [2, 3, 4], "flagged lines only"
    assert st.why.tolist() == [cc.Why.EMPTY, cc.Why.FIELDS, cc.Why.TAIL], "flags per flagged line"
    assert st.ncols == 2, "ncols from header"


def test_same_bytes_compares_streams_not_chunking():
    raw = np.frombuffer(b"abcdefghij", dtype=np.uint8)
    assert cc._same_bytes([raw[:3], b"defg", raw[7:]], [raw[:5], raw[5:]]), "different chunking, same bytes"
    assert cc._same_bytes([raw[:4], raw[4:]], [raw]), "views of one buffer ⇒ equal by identity"
    assert not cc._same_bytes([b"abcdefghiX"], [raw]), "one differing byte"
    assert not cc._same_bytes([raw[:9]], [raw]), "length mismatch"
    assert cc._same_bytes([], [b""]), "empty streams"


@pytest.mark.parametrize("where", ["tail", "head"])
def test_verification_catches_wrong_hunk_offset(tmp_path, monkeypatch, where):
    """Mutation: shift every hunk's K by one ⇒ verification must not hide it (in-place and rewrite)."""
    real = cc._DiffWriter.bytes

    def shifted(self, meta=None):
        text = real(self, meta).decode()
        return re.sub(r"\+(\d+),0 @@", lambda m: f"+{int(m[1]) + 1},0 @@", text).encode()

    monkeypatch.setattr(cc._DiffWriter, "bytes", shifted)
    raw = damaged(**{where: [JUNK, b"x"]})
    (src := tmp_path / "t.csv").write_bytes(raw)
    with pytest.raises(RuntimeError, match="round-trip mismatch"):
        clean(src)
    assert src.read_bytes() == raw, "original preserved byte for byte in place"
    assert not (tmp_path / "@t.csv").exists(), "nothing published"


def test_scan_balanced_field_errors_are_not_masked():
    """One line 2 seps short + one line 2 seps long ⇒ total separators match ⇒ fast path must still fail."""
    raw = np.frombuffer(b"a,b,c,d\n1,2,3,4\n1,2\n1,2,3,4\n1,2,3,4,5,6\n1,2,3,4\n", dtype=np.uint8)
    st = cc.scan(raw, fmt=cc.Fmt())
    assert (st.line.tolist(), st.why.tolist()) == ([2, 4], [cc.Why.FIELDS] * 2), "both lines flagged"


def damaged(*, head: list[bytes] = (), tail: list[bytes] = (), tail_open: bytes = b"") -> bytes:
    """30 good rows between ``head`` junk lines and ``tail`` junk lines (+ unterminated ``tail_open``)."""
    return build([*head, *(good(i) for i in range(1, 31)), *tail], tail=tail_open)


JUNK = b"\xff\xfe\x00\x01 power-on noise"


def test_tail_damage_truncates_in_place(tmp_path):
    raw = damaged(tail=[JUNK], tail_open=good(31)[:-3])
    (src := tmp_path / "t.csv").write_bytes(raw)
    inode = src.stat().st_ino

    df = clean(src)
    assert df.shape[0] == 30, "good rows only"
    assert (tmp_path / "@t.csv").stat().st_ino == inode, "same inode ⇒ truncated in place, nothing copied"
    assert (tmp_path / "@t.csv").read_bytes() == b"".join(oracle(raw)[0]), "clean = prefix of the original"
    assert not list(tmp_path.glob("*.tmp")), "no temp files left"
    assert all(v == oracle(raw)[1] for v in run_restorers(tmp_path).values()), "restorable"


def test_head_damage_is_rewritten_and_restorable(tmp_path):
    raw = damaged(head=[b"2024-01-01 00:00:0", JUNK])
    (src := tmp_path / "t.csv").write_bytes(raw)

    df = clean(src)
    assert df["a"].tolist() == list(range(1, 31)), "junk head dropped, all good rows kept"
    assert (tmp_path / "@t.csv").read_bytes() == b"".join(oracle(raw)[0])
    assert all(v == oracle(raw)[1] for v in run_restorers(tmp_path).values()), "restorable"


def test_head_and_tail_damage_reads_file_directly(tmp_path, monkeypatch):
    """Junk bytes in skipped lines must not force the buffered path ⇒ pandas gets the path, not a copy."""
    sources, read_csv = [], pd.read_csv

    def spy(src, *args, **kwargs):
        sources.append(type(src))
        return read_csv(src, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", spy)
    raw = damaged(head=[JUNK, b"2024-01-01 00:00:0"], tail=[JUNK, b""], tail_open=b"\x80\x81")
    (src := tmp_path / "t.csv").write_bytes(raw)

    df = clean(src)
    assert df["a"].tolist() == list(range(1, 31)), "only good rows survive"
    assert sources == [type(src)], f"one parse, from the file itself (not io.BytesIO): {sources}"
    assert all(v == oracle(raw)[1] for v in run_restorers(tmp_path).values()), "restorable"


def test_lone_cr_uses_buffered_fallback(tmp_path):
    """pandas would count a lone CR as a line break ⇒ skiprows misaligned ⇒ must fall back, no phantom row."""
    raw = build([b"2024-01-01 00:00:01,1\r2.00,3", *(good(i) for i in range(2, 12))])
    (src := tmp_path / "t.csv").write_bytes(raw)
    df = clean(src)
    assert df["a"].tolist() == list(range(2, 12)), "no phantom row from the CR-split fragment"


def test_non_ascii_allowed_keeps_strict_decoding(tmp_path):
    """Widened ``allowed`` ⇒ survivors may hold high bytes ⇒ pandas' own UTF-8 check must still reject rows."""
    fmt = cc.Fmt(allowed=cc._ASCII_OK + b"\xb5")  # lone 0xB5 is allowed by bytes, invalid as UTF-8
    lines = [good(i) for i in range(1, 11)]
    lines[4] = lines[4].replace(b",5,", b",\xb5,")
    (src := tmp_path / "t.csv").write_bytes(build(lines))
    df = cc.clean_csv(src, fmt=fmt, dtype=DTYPE | {"a": "str"})
    assert df["a"].tolist() == [str(i) for i in (*range(1, 5), *range(6, 11))], "decode-failing row dropped"
    assert "parse" in undo(tmp_path / "t.csv").read_text(), "reason is pandas"


def test_parse_survivors_stages_unique_files(tmp_path):
    """Concurrent loads of one file must not share a staging name (Windows sharing violations)."""
    raw = build([b"2024-01-01 00:00:01,1\r2.00,3", *(good(i) for i in range(2, 12))])
    (src := tmp_path / "t.csv").write_bytes(raw)
    st = cc.scan(np.frombuffer(raw, dtype=np.uint8), fmt=cc.Fmt())
    staged: list[pathlib.Path] = []

    def read(tmp: pathlib.Path) -> pd.DataFrame:
        staged.append(tmp)
        return pd.read_csv(tmp)

    barrier = threading.Barrier(2, timeout=10)

    def run() -> None:
        barrier.wait()
        cc._parse_survivors(src, st, read=read)

    threads = [threading.Thread(target=run) for _ in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(staged) == 2, "both parses staged their survivors"
    assert staged[0] != staged[1], f"each call needs its own staging file: {staged}"
    assert not list(tmp_path.glob("*.parse.tmp")), "staging files are removed afterwards"


# ---- trim (`Fmt.row`) ------------------------------------------------------------------------------------
ROW = rb"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+,\d+\.\d+,\d+(?![\d.])"
TRIM_FMT = cc.Fmt(row=ROW)
GLUED = [
    b"\x00\xff",
    b",xx,yy",
    b"\rjunk",
    b",@@ -1 +1 @@",
    b",+x",
    b"\x00",
]  # junk after a valid row; ASCII-only junk needs a `,` to be flagged


def oracle_trim(raw: bytes, *, row: bytes = ROW, ncols: int = 4) -> bytes:
    """Naive reference of the clean file with trimming ⇒ valid lines kept, junk-suffixed rows cut, rest dropped."""
    parts = raw.split(b"\n")
    last_open = parts[-1] != b""
    lines = [p + b"\n" for p in parts[:-1]] + ([parts[-1]] if last_open else [])
    out = [lines[0]]
    for k, line in enumerate(lines[1:], start=1):
        term = b"\r\n" if line.endswith(b"\r\n") else b"\n" if line.endswith(b"\n") else b""
        body = line[: len(line) - len(term)]
        is_open_tail = k == len(lines) - 1 and last_open
        ok = body != b"" and body.count(b",") + 1 == ncols and all(c in cc._ASCII_OK + b"," for c in body)
        if ok and not is_open_tail:
            out.append(line)
        elif term and not is_open_tail and body and (m := re.match(row, body)) and 0 < m.end() < len(body):
            head = body[: m.end()]
            if head.count(b",") + 1 == ncols and all(c in cc._ASCII_OK + b"," for c in head):
                out.append(head + term)
    return b"".join(out)


def read_ref(clean_bytes: bytes, **kwargs) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(clean_bytes), quoting=csv.QUOTE_NONE, **{"dtype": DTYPE} | kwargs)


@pytest.mark.parametrize("eol", [b"\n", b"\r\n"], ids=["LF", "CRLF"])
def test_trim_roundtrip_and_header(tmp_path, eol):
    lines = [good(i) for i in range(1, 13)]
    lines[1] += b"\x00\xff"  # NUL + non-UTF-8 glued after the row
    lines[2] += b",xx,yy"  # extra fields (adjacent ⇒ same hunk as the previous)
    lines[5] = b"junk"  # dropped
    lines[8] += b"\rjunk"  # lone CR glued ⇒ buffered main parse
    raw = build(lines, eol=eol)
    (src := tmp_path / "t.csv").write_bytes(raw)

    df = cc.clean_csv(src, fmt=TRIM_FMT, dtype=DTYPE)
    clean_bytes = (tmp_path / "@t.csv").read_bytes()
    assert clean_bytes == oracle_trim(raw), "clean file = oracle (3 trimmed, 1 dropped)"
    pd.testing.assert_frame_equal(df, read_ref(clean_bytes), obj="frame")
    assert df["a"].tolist() == [*range(1, 6), *range(7, 13)], "trimmed rows are loaded, junk row is not"

    hunks = [h.split(" @@")[0] for h in undo(tmp_path / "t.csv").read_text().splitlines() if h[:2] == "@@"]
    assert hunks == ["@@ -3,2 +3,2", "@@ -7,1 +6,0", "@@ -10,1 +9,1"], hunks
    assert not src.exists(), "original gone after verified round trip"
    assert all(v == oracle(raw)[1] for v in run_restorers(tmp_path).values()), "every restorer ≡ sanitised"


@pytest.mark.parametrize("where", ["head", "middle", "tail"])
@pytest.mark.parametrize("index_col", [None, "time", 0])
def test_trim_merge_order_and_index(tmp_path, where, index_col):
    lines = [good(i) for i in range(1, 31)]
    k = {"head": 0, "middle": 14, "tail": 29}[where]
    lines[k] += b"\x00,zz"
    (src := tmp_path / "t.csv").write_bytes(raw := build(lines))
    kwargs = {} if index_col is None else {"index_col": index_col}

    df = cc.clean_csv(src, fmt=TRIM_FMT, dtype=DTYPE, **kwargs)
    pd.testing.assert_frame_equal(df, read_ref(oracle_trim(raw), **kwargs), obj="frame vs reference")
    assert df.shape[0] == 30 and df["a"].is_monotonic_increasing, "file order preserved"


def test_trim_not_applied_to_unterminated_tail_or_nonmatching(tmp_path):
    lines = [good(i) for i in range(1, 8)]
    lines[2] = b"2024-01-01 00:00:03,3,1.\x00,6"  # valid by field count, regex cannot match ⇒ dropped
    raw = build(lines, tail=good(8) + b",xx")  # unterminated tail ⇒ never trimmed
    (src := tmp_path / "t.csv").write_bytes(raw)
    df = cc.clean_csv(src, fmt=TRIM_FMT, dtype=DTYPE)
    assert df["a"].tolist() == [1, 2, 4, 5, 6, 7], "no salvage ⇒ plain drops"
    assert not any(
        ln.startswith("+") and ln[:3] != "+++" for ln in undo(tmp_path / "t.csv").read_text().splitlines()
    )


def test_trim_rejected_by_pandas_becomes_drop(tmp_path):
    """Loose regex lets a dtype-invalid prefix through ⇒ second parse rejects it ⇒ plain drop, no ``+`` line."""
    loose = cc.Fmt(row=rb"[^,]+,[^,]+,[^,]+,\w+")
    lines = [good(i) for i in range(1, 11)]
    lines[3] = b"2024-01-01 00:00:04,4,2.00,1x,tail"  # prefix ends with 1x ⇒ int64 conversion fails
    lines[6] += b",xx"  # fine
    (src := tmp_path / "t.csv").write_bytes(raw := build(lines))
    df = cc.clean_csv(src, fmt=loose, dtype=DTYPE)
    assert df["a"].tolist() == [1, 2, 3, 5, 6, 7, 8, 9, 10], "bad trimmed row dropped, good one kept"
    diff = undo(tmp_path / "t.csv").read_text().splitlines()
    assert sum(ln.startswith("+") and ln[:3] != "+++" for ln in diff) == 1, (
        "only the good trim has a `+` line"
    )
    assert all(v == raw for v in run_restorers(tmp_path).values()), "ASCII ⇒ exact original"


def test_trim_failing_validate_is_dropped(tmp_path):
    lines = [good(i) for i in range(1, 11)]
    lines[4] += b"\x00"
    lines[6] += b",xx"
    (src := tmp_path / "t.csv").write_bytes(raw := build(lines))
    df = cc.clean_csv(src, fmt=TRIM_FMT, dtype=DTYPE, validate=lambda d: (d["a"] != 5).to_numpy())
    assert df["a"].tolist() == [1, 2, 3, 4, 6, 7, 8, 9, 10], "trimmed row 5 rejected by the hook"
    assert (tmp_path / "@t.csv").read_bytes() == oracle_trim(
        build([x for i, x in enumerate(lines, 1) if i != 5])
    ), "gone from the file; row 7 still trimmed"
    assert cc.restore_csv(tmp_path / "@t.csv") == oracle(raw)[1], "restorable"


def test_trim_skips_inplace_truncate(tmp_path):
    """Tail damage normally truncates in place ⇒ with a trimmed line the file is rewritten instead."""
    lines = [good(i) for i in range(1, 21)]
    lines[10] += b"\x00"
    (src := tmp_path / "t.csv").write_bytes(raw := build(lines, tail=b"junk"))
    cc.clean_csv(src, fmt=TRIM_FMT, dtype=DTYPE)
    assert (tmp_path / "@t.csv").read_bytes() == oracle_trim(raw)
    assert "trimmed=1" in undo(tmp_path / "t.csv").read_text(), "meta counts trimmed lines"


def test_row_without_damage_is_still_renamed(tmp_path):
    raw = build([good(i) for i in range(1, 20)])
    (src := tmp_path / "t.csv").write_bytes(raw)
    cc.clean_csv(src, fmt=TRIM_FMT, dtype=DTYPE)
    assert (tmp_path / "@t.csv").read_bytes() == raw and not undo(tmp_path / "t.csv").exists()


@pytest.mark.parametrize("seed", range(40))
def test_fuzz_trim_against_oracle(tmp_path, seed):
    rng = random.Random(seed)
    defects = [b"", b"junk", b"1,2", b"\x00,\xff,\x80,\x01"]
    lines = []
    for i in range(rng.randint(0, 40)):
        r = rng.random()
        lines.append(
            rng.choice(defects)
            if r < 0.15
            else good(i) + rng.choice(GLUED)
            if r < 0.4
            else good(i)[: rng.randint(0, 40)]  # cut mid-field: may still match the regex as a shorter row
            if r < 0.5
            else good(i)
        )
    eol = rng.choice([b"\n", b"\r\n"])
    raw = build(lines, eol=eol, tail=rng.choice([b"", b"", good(7), b"7,7", good(9) + b",xx"]))
    (src := tmp_path / "t.csv").write_bytes(raw)

    df = cc.clean_csv(src, fmt=TRIM_FMT)  # inference only ⇒ no dtype rejections, byte rules + trim decide
    clean_bytes = oracle_trim(raw)
    pd.testing.assert_frame_equal(df, read_ref(clean_bytes, dtype=None), obj=f"seed={seed} frame")
    if clean_bytes == raw:
        assert (tmp_path / "@t.csv").read_bytes() == raw and not undo(tmp_path / "t.csv").exists()
        return
    assert (tmp_path / "@t.csv").read_bytes() == clean_bytes, f"seed={seed} clean content"
    assert all(v == oracle(raw)[1] for v in run_restorers(tmp_path).values()), f"seed={seed} restore"


def test_memory_is_bounded_by_block_not_file(tmp_path, monkeypatch):
    """Scan of an 8 MB file in 1 MB blocks ⇒ traced peak stays near one block (whole-file scan ≈ 3.6 × 8 MB)."""
    import tracemalloc

    monkeypatch.setattr(cc, "_BLOCK_BYTES", 1 << 20)
    body = b"\n".join(good(i) for i in range(200_000)) + b"\n"
    (src := tmp_path / "t.csv").write_bytes(HEAD + b"\n" + body)
    size = src.stat().st_size

    tracemalloc.start()
    st = cc._collect(cc._source(src, size=size, need_lf=1), fmt=cc.Fmt(), size=size)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert st.n_lines == 200_001 and st.line.size == 0, "all lines scanned, none flagged"
    assert st.bounds.size - 1 >= size // (1 << 20), "file was read in blocks"
    assert peak < 6 * (1 << 20), (
        f"peak {peak / 1e6:.1f} MB ≥ 6 blocks ⇒ not block-bounded ({size / 1e6:.1f} MB)"
    )


def test_line_longer_than_block_grows_the_block(tmp_path, monkeypatch):
    monkeypatch.setattr(cc, "_BLOCK_BYTES", 16)
    lines = [good(i) for i in range(1, 6)]
    lines[2] += b"," + b"x" * 300  # 300+ bytes line ⇒ 16-byte block must grow ⇒ flagged FIELDS
    (src := tmp_path / "t.csv").write_bytes(raw := build(lines))
    df = clean(src)
    assert df["a"].tolist() == [1, 2, 4, 5]
    assert cc.restore_csv(tmp_path / "@t.csv") == raw, "ASCII ⇒ exact original"


def test_restore_csv_out_streams_to_file(tmp_path):
    (src := tmp_path / "t.csv").write_bytes(raw := build([good(1), b"junk", good(2)]))
    clean(src)
    assert cc.restore_csv(tmp_path / "@t.csv", out=tmp_path / "r.csv") is None
    assert (tmp_path / "r.csv").read_bytes() == raw


# ---- read-time API --------------------------------------------------------------------------------------
def test_clean_chunks_matches_clean_csv(tmp_path):
    (src := tmp_path / "t.csv").write_bytes(build([good(1), b"junk", good(2), b"", good(3)]))
    chunks = list(cc.clean_chunks(src, chunksize=2, dtype=DTYPE))
    assert [len(c) for c in chunks] == [2, 1], "chunk-sized slices"
    pd.testing.assert_frame_equal(pd.concat(chunks, ignore_index=True), clean(tmp_path / "@t.csv"))


def stream_pair(tmp_path: pathlib.Path, raw: bytes) -> tuple[pathlib.Path, pathlib.Path]:
    """Same raw file twice ⇒ (whole-file dir, streaming dir), both named ``t.csv``."""
    whole, streamed = tmp_path / "w", tmp_path / "s"
    whole.mkdir(), streamed.mkdir()
    (whole / "t.csv").write_bytes(raw), (streamed / "t.csv").write_bytes(raw)
    return whole, streamed


def assert_stream_matches(whole: pathlib.Path, streamed: pathlib.Path, ref, chunks, **kwargs) -> None:
    """Streaming output = whole-file output ⇒ rows, clean bytes and undo diff (if any)."""
    got = pd.concat(chunks, ignore_index=True) if chunks else ref.iloc[:0]
    pd.testing.assert_frame_equal(got, ref.reset_index(drop=True), **kwargs)
    assert (streamed / "@t.csv").read_bytes() == (whole / "@t.csv").read_bytes(), "clean bytes"
    d_whole, d_stream = (cc.diff_path(d / "t.csv", d / "@t.csv") for d in (whole, streamed))
    assert d_stream.exists() == d_whole.exists(), "undo diff exists iff the whole-file path writes one"
    if d_whole.exists():
        assert d_stream.read_bytes() == d_whole.read_bytes(), "undo diff"


@pytest.mark.parametrize("seed", range(20))
def test_stream_matches_whole_file(tmp_path, seed):
    """``stream=True`` never holds the frame ⇒ same result as the whole-file path on fuzzed damage."""
    rng = random.Random(seed)
    defects = [b"", b"junk", b"1,2", b"a,b,c,d,e", b"\x00,\xff,\x80,\x01", b"2024,1,0.5,2\r3"]
    lines = [rng.choice(defects) if rng.random() < 0.35 else good(i) for i in range(rng.randint(0, 80))]
    raw = build(lines, eol=rng.choice([b"\n", b"\r\n"]), tail=rng.choice([b"", b"", good(7), b"7,7"]))
    whole, streamed = stream_pair(tmp_path, raw)
    ref = cc.clean_csv(whole / "t.csv", dtype=DTYPE)
    chunks = list(cc.clean_chunks(streamed / "t.csv", chunksize=rng.choice([1, 5, 17]), dtype=DTYPE))
    assert_stream_matches(whole, streamed, ref, chunks, obj=f"seed={seed}")


@pytest.mark.parametrize("seed", range(10))
def test_stream_trim_matches_whole_file(tmp_path, seed):
    """Trimmed rows are interleaved in the stream exactly like `_clean` does it."""
    rng = random.Random(seed)
    lines = [good(i) for i in range(1, rng.randint(2, 60))]
    for _ in range(rng.randint(0, 5)):
        lines[rng.randrange(len(lines))] += rng.choice(GLUED)
    whole, streamed = stream_pair(tmp_path, build(lines))
    ref = cc.clean_csv(whole / "t.csv", fmt=TRIM_FMT, dtype=DTYPE)
    chunks = list(
        cc.clean_chunks(streamed / "t.csv", fmt=TRIM_FMT, chunksize=rng.choice([1, 3, 8]), dtype=DTYPE)
    )
    assert_stream_matches(whole, streamed, ref, chunks, obj=f"seed={seed}")


def test_stream_drop_at_flags_edges(tmp_path):
    """Edge ranges are decided on the head buffer and at EOF ⇒ same @, diff and rows as `_clean`."""
    stamp = lambda i, year=2024: (
        f"{year}-01-01 {i // 60:02d}:{i % 60:02d}:00,{i},{i * 0.5:.2f},{i * 2}"
    ).encode()  # noqa: E731
    lines = [stamp(i) for i in range(1200)]
    lines[:3] = [stamp(i, year=2013) for i in range(3)]  # short out-of-consensus head run
    lines[-2:] = [stamp(i, year=2033) for i in range(2)]  # and a tail one
    raw = build(lines)
    drop_at = lambda frame: time_corr.edge_drops(pd.to_datetime(frame["time"]).astype("int64").to_numpy())  # noqa: E731
    whole, streamed = stream_pair(tmp_path, raw)
    ref = cc.clean_csv(whole / "t.csv", dtype=DTYPE, drop_at=drop_at)
    chunks = list(cc.clean_chunks(streamed / "t.csv", chunksize=64, dtype=DTYPE, drop_at=drop_at))
    assert_stream_matches(whole, streamed, ref, chunks)
    assert ref["a"].tolist() == list(range(3, len(lines) - 2)), "exactly the edge runs are dropped"


def test_stream_early_close_still_commits(tmp_path):
    """A consumer that stops early (past_end) closes the generator ⇒ the commit finishes from the scan."""
    lines = [good(i) for i in range(1, 30)]
    lines[20] = b"junk"  # scan-flagged after the first chunks were handed out
    (src := tmp_path / "t.csv").write_bytes(raw := build(lines))
    gen = cc.clean_chunks(src, chunksize=5)
    assert next(gen).shape[0] == 5
    gen.close()
    assert (tmp_path / "@t.csv").is_file(), "commit finished on early close"
    assert cc.restore_csv(tmp_path / "@t.csv") == raw, "pair complete and restorable"


def test_keep_head_drops_old_head_rows(tmp_path):
    raw = b"old vendor\ndevice x\n" + build([good(1), good(2)])
    (src := tmp_path / "t.csv").write_bytes(raw)
    df = cc.clean_csv(src, fmt=cc.Fmt(n_head=3, keep_head=1), dtype=DTYPE)
    assert df["a"].tolist() == [1, 2]
    assert (tmp_path / "@t.csv").read_bytes() == HEAD + b"\n" + good(1) + b"\n" + good(2) + b"\n"
    assert "head" in undo(tmp_path / "t.csv").read_text(), "old head rows recorded in the undo patch"
    assert cc.restore_csv(tmp_path / "@t.csv") == raw, "head rows restorable"


def test_head_lines_replaces_head_and_restores(tmp_path):
    raw = b"junk one\njunk two\n" + build([good(1), good(2)])
    (src := tmp_path / "t.csv").write_bytes(raw)
    repl = (b"corrected 2026-01-01\n", HEAD + b"\n")
    df = clean(src, fmt=cc.Fmt(n_head=3, head_lines=repl))
    assert df["a"].tolist() == [1, 2]
    assert (tmp_path / "@t.csv").read_bytes() == b"".join([*repl, good(1) + b"\n", good(2) + b"\n"])
    assert "head" in undo(tmp_path / "t.csv").read_text(), "replaced head recorded as one head hunk"
    restored = run_restorers(tmp_path)
    assert set(restored.values()) == {raw}, "every restorer reproduces the original head"


def test_head_lines_inserted_at_line_zero(tmp_path):
    raw = good(1) + b"\n" + good(2) + b"\n"  # no head lines at all ⇒ pure insertion
    (src := tmp_path / "t.csv").write_bytes(raw)
    head = (b"corrected 2026-01-01\n", HEAD + b"\n")
    df = clean(
        src, fmt=cc.Fmt(n_head=0, ncols=4, head_lines=head), header=None, names=["time", "a", "b", "c"]
    )
    assert df["a"].tolist() == [1, 2]
    assert (tmp_path / "@t.csv").read_bytes() == b"".join([*head, raw])
    assert cc.restore_csv(tmp_path / "@t.csv") == raw, "inserted head restorable"


def test_head_lines_identical_to_source_keeps_rename(tmp_path):
    raw = build([good(1), good(2)])  # head = the HEAD line only
    (src := tmp_path / "t.csv").write_bytes(raw)
    df = clean(src, fmt=cc.Fmt(n_head=1, head_lines=(HEAD + b"\n",)))
    assert df["a"].tolist() == [1, 2]
    assert (tmp_path / "@t.csv").read_bytes() == raw
    assert not undo(tmp_path / "t.csv").exists(), "identical head ⇒ rename only, no diff"


def test_head_lines_conflicts_with_keep_head():
    with pytest.raises(AssertionError, match="keep_head must be None"):
        cc.Fmt(n_head=2, keep_head=1, head_lines=(b"x\n",))


def test_head_lines_split_parts_carry_replacement_head(tmp_path):
    rows = [good(i) for i in range(1, 7)]
    raw = b"junk head a\njunk head b\n" + b"".join(r + b"\n" for r in rows)
    (src := tmp_path / "t.csv").write_bytes(raw)
    repl = (b"corrected 2026-01-01\n", HEAD + b"\n")
    frames = list(
        cc.clean_chunks(
            src,
            fmt=cc.Fmt(n_head=2, ncols=4, head_lines=repl),
            dest=tmp_path / "@t.csv",
            header=None,
            names=["time", "a", "b", "c"],
            dtype=DTYPE,
            time_of=lambda df: df["a"].to_numpy(dtype="int64"),
            split_time=lambda t: [3],
            name_for=lambda n, _f: tmp_path / f"@t.part{n}.csv",
        )
    )
    assert sum(map(len, frames)) == 6
    part1, part2 = tmp_path / "@t.part1.csv", tmp_path / "@t.part2.csv"
    assert part1.read_bytes() == b"".join([*repl, *(r + b"\n" for r in rows[:3])])
    assert part2.read_bytes() == b"".join([*repl, *(r + b"\n" for r in rows[3:])])
    assert cc.restore_csv(part1) + cc.restore_csv(part2) == raw, "parts restore the original in order"


def test_refilter_preserves_head_replacement(tmp_path):
    raw = build([good(1), good(2), good(3)])  # 1-line source head ⇒ clean head grows to 2 lines
    (src := tmp_path / "t.csv").write_bytes(raw)
    repl = (b"corrected 2026-01-01\n", HEAD + b"\n")
    clean(src, fmt=cc.Fmt(n_head=1, head_lines=repl))
    at = tmp_path / "@t.csv"
    df = cc.refilter_csv(at, lines=[2], fmt=cc.Fmt(n_head=2), dtype=DTYPE)  # drop good(1): clean line 2
    assert df["a"].tolist() == [2, 3]
    assert at.read_bytes() == b"".join([*repl, good(2) + b"\n", good(3) + b"\n"])
    assert cc.restore_csv(at) == raw, "merged diff still restores the original head + dropped row"


def test_lone_cr_in_head_does_not_break_trim_probe(tmp_path):
    """A glued head line (lone CR = two records under one LF) must not shift probe row accounting.

    Pandas counts the lone CR as a row break, so the trim probe used to return one row more than
    there were trimmed lines and the assert killed the whole clean.
    """
    lines = [good(i) for i in range(1, 8)]
    lines[2] += b"\x00junk"  # trimmed salvage row
    raw = b"glued\rrecord\n" + build(lines)  # build prepends HEAD ⇒ n_head=2 below
    (src := tmp_path / "t.csv").write_bytes(raw)
    df = clean(src, fmt=cc.Fmt(n_head=2, row=ROW))
    assert df["a"].tolist() == list(range(1, 8)), "trimmed row rescued despite the lone CR in the head"
    assert cc.restore_csv(tmp_path / "@t.csv") == oracle(raw)[1]


def test_stale_staged_tmp_from_dead_session_is_swept(tmp_path):
    """An orphan ``*.parse.tmp`` (process killed mid-load) is deleted by the next staged parse.

    Files created by this process (mtime ≥ process start) are never touched — concurrent loads
    of the same source keep their staging files.
    """
    dead = tmp_path / "t.csv.deadbeef.parse.tmp"
    dead.write_bytes(b"orphan")
    old = cc._PROCESS_START - 3600
    os.utime(dead, (old, old))
    live = tmp_path / "t.csv.live1234.parse.tmp"  # concurrent load's staging file: hands off
    live.write_bytes(b"in use")

    lines = [good(i) for i in range(1, 4)]
    lines[1] += b"\rjunk"  # lone CR in the body ⇒ buffered staged parse
    (src := tmp_path / "t.csv").write_bytes(build(lines))
    clean(src, fmt=cc.Fmt(row=ROW))

    assert not dead.exists(), "dead-session orphan swept"
    assert live.exists(), "this process's staging files are untouched"
    assert not [p for p in tmp_path.glob("t.csv.*.parse.tmp") if p != live], "own staging cleaned up"


def test_guarded_clean_slice_writes_nothing(tmp_path):
    (src := tmp_path / "t.csv").write_bytes(build([good(i) for i in range(1, 21)]))
    out = list(cc.clean_chunks(src, mode=cc.Mode.GUARDED, nrows=5, dtype=DTYPE))
    assert sum(map(len, out)) == 5, "only the requested slice"
    assert not (tmp_path / "@t.csv").exists(), "a clean slice never writes"


def test_guarded_damage_cleans_then_serves(tmp_path):
    lines = [good(i) for i in range(1, 21)]
    lines[2] = b"2024-01-01 00:00:03,3,1.50"  # too few fields inside the requested slice
    (src := tmp_path / "t.csv").write_bytes(build(lines))
    out = list(cc.clean_chunks(src, mode=cc.Mode.GUARDED, nrows=5, dtype=DTYPE))
    assert (tmp_path / "@t.csv").exists(), "damage triggers the one full clean"
    assert sum(map(len, out)) >= 1, "corrected rows are served"


def test_guarded_fallback_honours_drop_at(tmp_path):
    """The GUARDED fallback commits with ``drop_at`` too: policy drops land in the undo diff."""
    lines = [good(i) for i in range(1, 11)]
    lines[4] = b"2024-01-01 00:00:04,bad,2.0,8"  # dtype rejection ⇒ the guarded read fails
    (src := tmp_path / "t.csv").write_bytes(raw := build(lines))
    seen: list[int] = []

    def drop_at(df: pd.DataFrame) -> list[tuple[int, int]]:
        seen.append(len(df))
        return [(0, 1)]  # policy: the first data row is an edge

    out = pd.concat(list(cc.clean_chunks(src, mode=cc.Mode.GUARDED, dtype=DTYPE, drop_at=drop_at)))
    assert seen, "the fallback full clean must call drop_at"
    assert out["a"].tolist() == [2, 3, 4, 6, 7, 8, 9, 10], "dropped edge + rejected row are gone"
    assert cc.restore_csv(tmp_path / "@t.csv") == oracle(raw)[1], "both drops are in the one undo diff"


def test_at_file_is_read_only(tmp_path):
    lines = [good(i) for i in range(1, 6)]
    lines[2] = b"2024-01-01 00:00:03,3,1.50"  # dtype/field-invalid row already in the @ file
    at = tmp_path / "@t.csv"
    at.write_bytes(build(lines))
    before = at.read_bytes()
    df = cc.clean_csv(at, dtype=DTYPE)
    assert at.read_bytes() == before, "an existing @ is never rewritten on read"
    assert df["a"].tolist() == [1, 2, 4, 5], "invalid rows dropped in memory"
    assert not undo(tmp_path / "t.csv").exists(), "no diff is produced for a read-only source"


def test_dest_naming(tmp_path):
    (src := tmp_path / "t.csv").write_bytes(build([good(1), b"junk", good(2)]))
    dest = tmp_path / "custom.txt"
    cc.clean_csv(src, dest=dest, dtype=DTYPE)
    assert dest.exists() and undo(src, dest).exists(), "dest and its undo patch"
    assert cc.restore_csv(dest, diff=undo(src, dest)) == build([good(1), b"junk", good(2)]), (
        "undo patch beside dest"
    )


def test_stream_source_is_consumed_once(tmp_path):
    raw = build([good(1), b"junk", good(2)])
    dest = tmp_path / "flat.txt"
    blocks = (raw[i : i + 7] for i in range(0, len(raw), 7))  # non-seekable-looking chunked source
    out = list(cc.clean_chunks(blocks, dest=dest, dtype=DTYPE))
    assert sum(map(len, out)) == 2
    assert dest.read_bytes() == build([good(1), good(2)]), "survivors materialised"
    assert cc.diff_path(None, dest).read_bytes().count(b"\n@@ ") == 1, "undo patch written too"
    assert not list(tmp_path.glob("*.stream.tmp")), "staging file removed"


def test_stream_staging_names_are_unique(tmp_path):
    """Concurrent loads of one file get distinct staging paths ⇒ no truncation/unlink collision."""
    dest = tmp_path / "flat.txt"
    a = cc._staged_stream([b"one"], dest)
    b = cc._staged_stream([b"two"], dest)
    assert a != b, "staging paths must not be shared"
    assert (a.read_bytes(), b.read_bytes()) == (b"one", b"two"), "writes must not interleave"
    a.unlink()
    b.unlink()


def test_split_commit_writes_restorable_parts(tmp_path):
    """Split commit ⇒ one file + diff per part, boundaries from the time column; restoring gives the original."""
    lines = [good(i) for i in range(1, 41)]
    lines[5] = b"2024-01-01 00:00:05,5,1.50"  # damage in part 1
    lines[25] = b"2024-01-01 00:00:25,25"  # damage in part 2
    raw = build(lines)
    (src := tmp_path / "t.csv").write_bytes(raw)
    parts = []

    def name_for(part: int, frame: pd.DataFrame) -> pathlib.Path:
        assert len(frame) >= 1 and "time" in frame.columns, "naming reads real rows"
        parts.append(tmp_path / f"p{part}.csv")
        return parts[-1]

    out = list(
        cc.clean_chunks(
            src,
            dest=tmp_path / "p1.csv",
            chunksize=7,
            dtype=DTYPE,
            time_of=lambda frame: pd.to_datetime(frame["time"]).astype("int64").to_numpy(),
            split_time=lambda t: [20],
            name_for=name_for,
        )
    )
    assert sum(map(len, out)) == 38, "all surviving rows are served"
    assert [p.name for p in parts] == ["p1.csv", "p2.csv"], "one part per section"
    assert not src.exists(), "original consumed only after every part verified"
    restored = b"".join(cc.restore_csv(p) for p in parts)
    assert restored == raw, "parts restore the original in order"
    assert all(cc.diff_path(src, p).is_file() for p in parts), "each part has its own undo patch"


# ---- refilter_csv ------------------------------------------------------------------------------------------
def data_lines(clean_bytes: bytes) -> list[bytes]:
    return re.findall(rb"[^\n]*\n", clean_bytes)


def without(clean_bytes: bytes, drop: set[int]) -> bytes:
    """``clean_bytes`` minus the lines numbered ``drop`` (0-based, header = 0)."""
    return b"".join(ln for i, ln in enumerate(data_lines(clean_bytes)) if i not in drop)


def check_refiltered(d: pathlib.Path, *, before: bytes, expect_clean: bytes, df: pd.DataFrame) -> None:
    assert (d / "@t.csv").read_bytes() == expect_clean, "clean file = old clean minus dropped lines"
    assert all(v == before for v in run_restorers(d).values()), "every restorer still gives the same original"
    reference = read_ref(expect_clean, dtype=None).astype(df.dtypes.to_dict())
    pd.testing.assert_frame_equal(
        df.reset_index(drop=True), reference, obj="frame"
    )  # index gaps as in validate
    assert not list(d.glob("*.tmp")), "no temp files left"


def test_refilter_without_old_diff(tmp_path):
    (src := tmp_path / "t.csv").write_bytes(raw := build([good(i) for i in range(1, 21)]))
    clean(src)
    assert not undo(src).exists(), "file was only renamed"

    df = cc.refilter_csv(tmp_path / "@t.csv", validate=lambda d: (d["a"] % 5 != 0).to_numpy(), dtype=DTYPE)
    assert df["a"].tolist() == [i for i in range(1, 21) if i % 5]
    check_refiltered(tmp_path, before=raw, expect_clean=without(raw, {5, 10, 15, 20}), df=df)
    assert "refiltered=4" in undo(src).read_text(), "provenance counts the new drops"


def test_refilter_merges_into_old_diff(tmp_path):
    lines = [good(i) for i in range(1, 31)]
    lines[0] = b"junk"  # dropped at the head
    lines[4] += b"\x00,zz"  # trimmed (row a=5)
    lines[5] += b"\xff"  # trimmed (row a=6) ⇒ adjacent replacement hunk
    lines[12] = b"1,2"  # dropped in the middle
    (src := tmp_path / "t.csv").write_bytes(raw := build(lines, tail=b"2024-01-01 00:00:3"))
    cc.clean_csv(src, fmt=TRIM_FMT, dtype=DTYPE)
    before = cc.restore_csv(tmp_path / "@t.csv")
    assert before == oracle(raw)[1], "premise: old pair restores the sanitised original"
    old_clean = (tmp_path / "@t.csv").read_bytes()

    # drop: right after the head hunk (a=2), the trimmed a=5 (inside a `+` range), a=13..14 touching the
    # middle hunk, and the last row
    gone = {2, 5, 13, 14, 30}
    df = cc.refilter_csv(
        tmp_path / "@t.csv", fmt=TRIM_FMT, validate=lambda d: (~d["a"].isin(gone)).to_numpy(), dtype=DTYPE
    )
    kept_a = [
        int(x)
        for x in re.findall(rb"\n\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,(\d+),", (tmp_path / "@t.csv").read_bytes())
    ]
    assert df["a"].tolist() == kept_a, "frame ≡ file"
    assert gone.isdisjoint(kept_a) and {6, 7, 12}.issubset(kept_a), (
        "exactly the requested rows left, trimmed a=6 stays"
    )
    check_refiltered(tmp_path, before=before, expect_clean=(tmp_path / "@t.csv").read_bytes(), df=df)
    assert len(old_clean) > (tmp_path / "@t.csv").stat().st_size


def test_refilter_tail_rows_truncate_in_place(tmp_path):
    (src := tmp_path / "t.csv").write_bytes(raw := build([good(i) for i in range(1, 21)]))
    clean(src)
    inode = (tmp_path / "@t.csv").stat().st_ino
    df = cc.refilter_csv(tmp_path / "@t.csv", validate=lambda d: (d["a"] <= 17).to_numpy(), dtype=DTYPE)
    assert (tmp_path / "@t.csv").stat().st_ino == inode, "same inode ⇒ truncated, nothing copied"
    check_refiltered(tmp_path, before=raw, expect_clean=without(raw, {18, 19, 20}), df=df)


def test_refilter_explicit_lines_and_twice(tmp_path):
    lines = [good(i) for i in range(1, 21)]
    lines[3] += b",xx"
    (src := tmp_path / "t.csv").write_bytes(raw := build(lines))
    cc.clean_csv(src, fmt=TRIM_FMT, dtype=DTYPE)
    before = cc.restore_csv(tmp_path / "@t.csv")

    cc.refilter_csv(tmp_path / "@t.csv", fmt=TRIM_FMT, lines=[1, 4, 9], dtype=DTYPE)
    mid = (tmp_path / "@t.csv").read_bytes()
    df = cc.refilter_csv(tmp_path / "@t.csv", fmt=TRIM_FMT, lines=[1, 2, 3, 11], dtype=DTYPE)  # second round
    assert "refiltered=" in undo(src).read_text()
    check_refiltered(tmp_path, before=before, expect_clean=without(mid, {1, 2, 3, 11}), df=df)
    assert before == oracle(raw)[1]


def test_refilter_lines_only_never_parses(tmp_path, monkeypatch):
    """``parse=False``: rescan + old diff suffice ⇒ no pandas read, ``None`` returned, diff still merged."""
    (src := tmp_path / "t.csv").write_bytes(raw := build([good(i) for i in range(1, 11)]))
    clean(src)
    before = (tmp_path / "@t.csv").read_bytes()
    monkeypatch.setattr(pd, "read_csv", lambda *a, **k: pytest.fail("pandas must not run"))
    assert cc.refilter_csv(tmp_path / "@t.csv", lines=[2, 5], parse=False) is None
    assert (tmp_path / "@t.csv").read_bytes() == without(before, {2, 5}), "clean = old clean minus lines"
    assert cc.restore_csv(tmp_path / "@t.csv") == raw, "undo still restores the original"
    assert "refiltered=2" in undo(src).read_text(), "provenance counts the drops without a frame"
    assert not list(tmp_path.glob("*.tmp")), "no temp files left"


def test_refilter_parse_false_rejects_validate(tmp_path):
    """A validate hook needs the frame ⇒ parse=False with validate is a programming error."""
    (src := tmp_path / "t.csv").write_bytes(build([good(1), good(2)]))
    clean(src)
    with pytest.raises(AssertionError, match="validate needs"):
        cc.refilter_csv(tmp_path / "@t.csv", lines=[1], validate=lambda d: np.ones(len(d), bool), parse=False)


def test_refilter_nothing_to_do_changes_nothing(tmp_path):
    (src := tmp_path / "t.csv").write_bytes(raw := build([good(i) for i in range(1, 6)]))
    clean(src)
    df = cc.refilter_csv(tmp_path / "@t.csv", validate=lambda d: np.ones(len(d), dtype=bool), dtype=DTYPE)
    assert len(df) == 5 and (tmp_path / "@t.csv").read_bytes() == raw and not undo(src).exists()


def test_refilter_stricter_fmt_drops_more(tmp_path):
    (src := tmp_path / "t.csv").write_bytes(raw := build([good(i) for i in range(1, 11)]))
    clean(src)
    strict = cc.Fmt(allowed=bytes(set(cc._ASCII_OK) - {ord("7")}))  # rows holding '7' are now invalid
    df = cc.refilter_csv(tmp_path / "@t.csv", fmt=strict, dtype=DTYPE)
    bad = {i for i, ln in enumerate(data_lines(raw)) if i and b"7" in ln}
    assert bad and (tmp_path / "@t.csv").read_bytes() == without(raw, bad)
    assert len(df) == 10 - len(bad) and cc.restore_csv(tmp_path / "@t.csv") == raw
    assert "bytes" in undo(src).read_text(), "reason from the rescan"


def test_diff_for_another_clean_version_is_refused(tmp_path):
    (src := tmp_path / "t.csv").write_bytes(build([good(1), b"junk", good(2), good(3)]))
    clean(src)
    (tmp_path / "@t.csv").write_bytes((tmp_path / "@t.csv").read_bytes() + b"extra\n")  # edited by hand
    with pytest.raises(ValueError, match="diff expects"):
        cc.restore_csv(tmp_path / "@t.csv")
    with pytest.raises(ValueError, match="diff expects"):
        cc.refilter_csv(tmp_path / "@t.csv", lines=[1], dtype=DTYPE)


def test_refilter_verification_failure_leaves_files_untouched(tmp_path, monkeypatch):
    (src := tmp_path / "t.csv").write_bytes(build([good(1), b"junk", *(good(i) for i in range(2, 12))]))
    clean(src)
    snap = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    real = cc._unidiff
    monkeypatch.setattr(
        cc,
        "_unidiff",
        lambda *a, **k: real(*a, **k).replace(b"+1,0 @@", b"+3,0 @@", 1) + b"@@ -1,1 +99,0 @@ x\n-q\n",
    )
    with pytest.raises(RuntimeError, match="refilter round-trip mismatch"):
        cc.refilter_csv(tmp_path / "@t.csv", lines=[3, 4], dtype=DTYPE)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == snap, (
        "clean file and diff untouched, no temps"
    )


@pytest.mark.parametrize("seed", range(20))
def test_fuzz_refilter(tmp_path, seed):
    rng = random.Random(seed)
    defects = [b"", b"junk", b"1,2", b"\x00,\xff,\x80,\x01"]
    lines = [
        rng.choice(defects)
        if (r := rng.random()) < 0.15
        else good(i) + rng.choice(GLUED)
        if r < 0.35
        else good(i)
        for i in range(rng.randint(3, 40))
    ]
    raw = build(lines, eol=rng.choice([b"\n", b"\r\n"]), tail=rng.choice([b"", good(7), b"7,7"]))
    (src := tmp_path / "t.csv").write_bytes(raw)
    cc.clean_csv(src, fmt=TRIM_FMT)
    before = cc.restore_csv(tmp_path / "@t.csv")
    assert before == oracle(raw)[1]

    for _ in range(rng.randint(1, 3)):  # several rounds of random extra drops, incl. tail / head runs
        current = (tmp_path / "@t.csv").read_bytes()
        n = len(data_lines(current))
        if n < 2:
            break
        drop = set(rng.sample(range(1, n), rng.randint(0, n - 1)))
        if rng.random() < 0.3:
            drop |= set(range(max(1, n - rng.randint(1, 3)), n))  # a tail run ⇒ in-place path
        df = cc.refilter_csv(tmp_path / "@t.csv", fmt=TRIM_FMT, lines=sorted(drop))
        expect = without(current, drop)
        assert (tmp_path / "@t.csv").read_bytes() == expect, f"seed={seed} clean content"
        pd.testing.assert_frame_equal(
            df.reset_index(drop=True),
            read_ref(expect, dtype=None),
            obj=f"seed={seed} frame",
            check_dtype=df.shape[0] > 0,  # an empty frame: inferred str vs object is not about this module
        )
        assert all(v == before for v in run_restorers(tmp_path).values()), f"seed={seed} restore"
