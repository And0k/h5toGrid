# csv_clean — crash-safe sanitiser for instrument CSV/TSV logs

`clean_csv(path)` ⇒ validates a raw instrument log, returns the parsed `DataFrame`, and leaves behind
`@name` (clean file) + `@name.diff` (standard undo-patch, only if something was changed).
Replaces the old flow *regex per line → write clean copy → pandas read*.

```python
import csv_clean as cc

df = cc.clean_csv(
    "tcm_001.csv",
    fmt=cc.Fmt(row=rb"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+,\d+\.\d+,\d+(?![\d.])"),  # optional ⇒ trim junk
    dtype={"a": "int64", "b": "float64", "c": "int64"},   # explicit dtype ⇒ pandas itself rejects bad rows
    parse_dates=["time"], index_col="time",                # any pd.read_csv kwargs
    validate=lambda d: (d["b"] > 0).to_numpy(),            # optional ⇒ DataFrame ⇒ bool mask (True = keep)
)
cc.restore_csv("@tcm_001.csv")                             # ⇒ sanitised original, bytes
# shell:  patch -R --binary -o tcm_001.csv @tcm_001.csv -i @tcm_001.csv.diff
```

## Dropping more lines later: `refilter_csv`

Stricter `validate`, a newly found bad range, a tighter `Fmt` ⇒ drop more lines from an **already cleaned**
`@name` and keep ONE undo-patch (`@name.diff` still maps `@name` ⇒ sanitised original, no chain):

```python
df = cc.refilter_csv("@tcm_001.csv", validate=lambda d: (d["b"] < 50).to_numpy(), dtype=DTYPE)
df = cc.refilter_csv("@tcm_001.csv", lines=[17, 18, 400])      # 0-based lines of the clean file, header excluded
```

How: hunks are written in clean-file coordinates, so a newly dropped clean line is either a trimmed replacement
(a `+` line ⇒ it just vanishes, the hunk keeps its `-` lines) or a survivor between hunks (⇒ a new original line,
number = clean number + net lines removed before it; adjacent hunks fuse). Old `-` text is reused (already
sanitised), new text is cut out of the clean file. Then `restore(new pair) == restore(old pair)` is verified
block-wise **before** anything is replaced (mismatch ⇒ `RuntimeError`, both files untouched). Dropping only the
last lines truncates in place, otherwise `@name` is rewritten once. Cost ≈ one `clean_csv` of the file
(rescan + parse + rewrite + verify; 90 MB ≈ 1.1–1.3 s). Works on a file that was only renamed (no `.diff` yet).

- The clean file is **rescanned** with `fmt` ⇒ a stricter `fmt` also drops the lines it now rejects.
- Returned frame keeps index gaps at dropped rows, exactly like `clean_csv(validate=…)`.
- `lines` must be data lines (head excluded, inside the file) ⇒ `AssertionError` otherwise.
- Provenance header gains `refiltered=N` (cumulative); `clean_size` is updated.
- **Pair check:** the diff records `clean_size`; `restore_csv` and `refilter_csv` raise `ValueError` if it does
  not match the file (hand-edited `@name`, or a crash between the two replacements of a refilter ⇒ new diff, old
  clean file; the old clean file is intact, so nothing is lost, but the pair must be repaired by hand).
- Hand-made `patch -R` does not perform this check.

## What you get

| Situation | Disk effect | Result |
|---|---|---|
| File is fine | `name → @name` rename, **0 bytes written** | stale `@name.diff` removed |
| Only the **tail** is damaged | `truncate` in place + rename, **0 bytes of data written** | `@name.diff` holds removed lines |
| Head / middle damaged, or any line trimmed | one streaming write of survivors | `@name` + `@name.diff` |
| Original already gone (re-run) | nothing | reads `@name` ⇒ idempotent |

The original is deleted only after the **round trip is verified** (restore(`@name`, diff) must equal the
sanitised original byte-for-byte). Mismatch ⇒ original and temp files go to `quarantine/`, `RuntimeError`.

## Advantages over regex-per-line + copy + read

- **Speed.** Validation is vectorised numpy over the raw bytes (no Python loop over lines); pandas then reads
  the *original path* with `skiprows` = flagged lines ⇒ no copy, no join. Measured on 2 M rows / 90 MB vs the old
  flow (noisy machine, trust the ratios): clean file ≈ 52 % faster, tail-damaged ≈ 42 %, head ≈ 41 %,
  head+tail ≈ 35 %, 10 scattered bad lines ≈ 35 %. Trimming 2000 lines costs within noise.
- **Writes ∝ damage, not file size.** Healthy or tail-damaged files write no data at all.
- **Memory independent of file size.** The scan works on LF-aligned 32 MB blocks and keeps only the flagged
  lines (+ a block index); pandas streams from disk. Measured peak RSS (fresh process, same machine):
  90 MB file 387 → 217 MB (clean), 551 → 349 MB (head damage); **360 MB file 1.3 → 0.58 GB (clean), 1.9 → 0.59 GB
  (head damage)**, of which 256 MB is the DataFrame itself. Time is equal or better (360 MB head damage:
  5.3 → 3.6 s).
- **Undo for free, with standard tools.** Unified `-U0` diff ⇒ `patch -R --binary`, `git apply -R -p0
  --unidiff-zero` and `restore_csv` all give the same bytes. Each hunk header carries the reason
  (`empty`, `fields`, `bytes`, `tail`, `parse`, `valid`, `trim`); `#` header lines carry provenance and are
  ignored by `patch`.
- **Rows are rescued, not just dropped** (`Fmt.row`): `…,12.5,40<junk>` loads as `…,12.5,40`.
- **Errors are localised, not fatal.** A dtype/encoding rejection by pandas is bisected block-wise
  (`_BLOCK` = 16384 rows) ⇒ only the guilty rows are flagged and the parse is repeated.
- **Verified before destructive.** Nothing is truncated/unlinked until the diff round-trips (restore streamed
  block-wise and compared with the sanitised original, no whole-file buffers).
- **Windows-safe.** The file is read by `np.fromfile` ⇒ no handle stays open ⇒ rename/truncate/unlink work.

## How a line is judged

`scan` flags each line with `Why` bits (combinable):

| Flag | Meaning |
|---|---|
| `EMPTY` | blank line |
| `FIELDS` | number of separators ≠ `ncols − 1` |
| `BYTES` | byte outside `Fmt.allowed` (default TAB + printable ASCII) — includes NUL, non-UTF-8, **lone CR** |
| `TAIL` | last line has no LF ⇒ may be cut mid-number |
| `PARSE` | pandas rejected the row (dtype, encoding) |
| `VALID` | your `validate` hook rejected it |
| `TRIM` | not dropped ⇒ replaced by its valid prefix |

The first `n_head` lines (preamble + column header) are never flagged. `ncols` comes from the last header line
unless `Fmt.ncols` is given (required if `n_head=0`).

## Trimming (`Fmt.row`)

For a flagged line the longest prefix matched by `re.match(row, content)` is kept; the junk after it is cut.
Applied only if **all** hold: line is LF-terminated and flagged `FIELDS`/`BYTES`; junk really follows the
match (`0 < end < len`); the prefix has exactly `ncols` fields and only allowed bytes.
Trimmed lines get a second, small pandas parse (same header and kwargs) and are merged back by line number
(file order, `index_col` and `RangeIndex` preserved). In the diff they appear as `-original` / `+trimmed`.

## Edge cases and decisions

**Trimming**
- *Digits overwritten by junk* (`125` → `12\x00`) leave a shorter, still valid number that no check can
  detect. End the pattern with a lookahead such as `(?![\d.])` to forbid continuation; this also rejects
  `1.\x00`-style cuts.
- *Unterminated last line* is never trimmed, always dropped (`drop_unterminated=True`) — a cut mid-number is the
  typical failure there. Set `False` only if truncation cannot occur.
- *Blank lines* are never trimmed.
- A trimmed row that pandas rejects (e.g. `1x` in an int column) or that `validate` rejects falls back to a
  plain drop (no `+` line in the diff).
- Any trimmed line disables the in-place `truncate` path ⇒ the file is rewritten once.
- ASCII junk without a separator after a valid-looking row (`…,12abc`) is **not** flagged by byte/field rules ⇒
  it reaches pandas and is dropped as `PARSE` (with `dtype`) or loads as text (without) — not trimmed.

**Bytes and line endings**
- NUL / non-UTF-8 bytes in dropped lines become `?` in the diff (lossy by design; restore is exact except
  those bytes). All-ASCII damage restores exactly. `meta bytes_replaced` counts them.
- CRLF terminators are preserved verbatim in clean file and diff. GNU `patch` needs `--binary` for them.
- A **lone CR** (not before LF) flags the line `BYTES`, and pandas would count it as a line break ⇒ the main
  parse falls back to a buffered join (slower, still correct).
- Non-ASCII `Fmt.allowed` (e.g. `µ`) ⇒ survivors may hold high bytes ⇒ buffered path with strict UTF-8
  decoding, so pandas can still reject undecodable rows. ASCII-only `allowed` ⇒ direct path with
  `encoding_errors="replace"` (pandas decodes skipped lines too).
- Unterminated dropped line ⇒ diff carries `\ No newline at end of file`; restored exactly.

**pandas interplay**
- `parse_dates` failures silently leave `object` columns ⇒ check dates in `validate`.
- Without `dtype`, pandas infers and rarely rejects ⇒ byte/field rules decide. With `dtype`, bad tokens are
  found by bisection (cost ≈ 1 full parse + ≈ 3·`_BLOCK` row-parses per bad row).
- An error not attributable to rows (bad `usecols`, header, kwargs) is re-raised and the **original is kept**.
- `nrows`, `comment`, `skip_blank_lines` kwargs break the row ↔ line bijection ⇒ `AssertionError`.
- `validate` gets the final `DataFrame` (trimmed rows already merged, file order); the mask is positional.

**Commit and crash safety**
- Diff is published before the original is touched ⇒ a crash in between leaves the original ⇒ re-run is
  idempotent. Tail path: a crash between `truncate` and rename can lose only the audit diff of already-junk lines.
- An existing `@name` is overwritten (`os.replace`).
- Re-running on a file that is already clean and has a leftover `@name.diff` deletes that stale diff.

**Limits**
- Memory ≈ 3.6 × block (`_BLOCK_BYTES`, 32 MB ⇒ ≈ 115 MB transient) + bytes of **flagged lines** (kept for the
  diff) + the DataFrame. A file that is mostly junk therefore costs ≈ its size in RAM.
- The first `n_head` lines must fit in one block (the first block grows until they do); a line longer than a
  block grows its block. The file must not change while it is processed (blocks are re-read for
  parse fallback, write and verification).
- No quoted fields (`QUOTE_NONE`): a separator inside quotes counts as a separator.
- Head damage still costs one streaming write (no portable way to cut the start of a file); the middle is
  always scanned (cost ∝ bytes scanned).
- `git apply -R` rewrites its target in place — run it on a copy of `@name`.
- Single-process only; no locking against concurrent writers.
- Tested on Linux / Python 3.13: 168 tests (fuzz vs a naive oracle, restore via own tool + `patch` + `git`),
  each run with 4 scan-block sizes (whole file, 40, 150, 1000 bytes ⇒ block seams cut through lines, CRLFs, hunks
  and heads) = 672 cases (incl. `refilter_csv` fuzz with several rounds, `patch` and `git apply` restores), plus a `tracemalloc` check that the scan is block-bounded. Windows and Python 3.14 not
  yet exercised.

## API summary

| Name | Purpose |
|---|---|
| `clean_csv(path, *, fmt, validate, **read_kwargs)` | clean + parse ⇒ `DataFrame`; logs one statistics line per file (`logging`, WARNING if anything was changed) |
| `Fmt(sep=",", n_head=1, ncols=None, allowed=…, drop_unterminated=True, row=None)` | table layout and validity rules |
| `refilter_csv(clean, *, lines=(), validate=None, fmt=…, **read_kwargs)` | drop more lines from `@name`, merge them into `@name.diff` (see above) ⇒ `DataFrame` of kept rows |
| `restore_csv(clean, *, diff=None, out=None)` | pure-Python undo ⇒ sanitised original bytes; with `out` streams block-wise to that file (returns `None`) |
| `scan(raw, *, fmt)` ⇒ `Lines` | low-level flags of an in-memory buffer (numpy); `Lines` is sparse ⇒ only flagged lines (`line`, `why`, offsets, `text`) |
| `Why` | `IntFlag` of drop reasons |
