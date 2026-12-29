# csv_io.clean — crash-safe sanitiser for instrument CSV/TSV logs

`clean_chunks(source)` / `clean_csv(source)` validate a raw instrument log and leave behind `@name`
(clean file) + `<original stem>(@name).diff` (standard undo patch, only if something was changed).
Correction is a property of **reading**: an existing `@name` is parsed as-is and never rewritten; a
defect found later demotes it and `refilter_csv` drops more lines into the same undo patch.
Replaces the old flow *regex per line → write clean copy → pandas read*.

```python
from csv_io import clean as cc

# Run: correct the raw and load it in the same read (chunk-sized frames)
for chunk in cc.clean_chunks(
    "I_001.TXT",
    fmt=cc.Fmt(n_head=3, keep_head=3, ncols=16, row=tcm_line_regex),
    dtype={"a": "int64", "b": "float64"},  # explicit dtype ⇒ pandas rejects bad rows
    chunksize=500_000,
):
    ...

# Plot paging: one caller-shaped read; only damage triggers a full clean
page = next(cc.clean_chunks("@i_1.TXT", mode=cc.Mode.GUARDED, nrows=200, skiprows=3, dtype=...))

cc.restore_csv("@tcm_001.csv")  # ⇒ sanitised original, bytes
# shell:  patch -R --binary -o tcm_001.csv @tcm_001.csv -i "tcm_001(@tcm_001.csv).diff"
```

## Read-time contract

`clean_chunks(source, *, fmt, dest=None, chunksize=None, mode=Mode.FULL, validate=None, split_at=None,
name_for=None, drop_at=None, time_of=None, split_time=None, **read_kwargs)`

- `Mode.FULL` (Run): scan, parse, trim, validate and commit - **streamed** (`_clean_stream`): the frame
  is never held whole, rows are parsed in `chunksize` chunks and handed out as they parse. A raw is
  corrected into `dest` (`@` + name by default) and removed; a perfectly clean raw is only renamed.
  The commit is finished when the generator is exhausted; closing it early (consumer stopped, e.g.
  past the end of `time_ranges`) commits from the scan without parsing the remainder.
- `Mode.GUARDED` (plot paging, edge reads): at most one caller-shaped pandas read, handed out in
  `chunksize` slices; a clean slice writes nothing (even with extra legacy head rows). On a parse
  failure nothing has been handed out yet ⇒ the whole file is cleaned once into `dest`, then the
  same read is repeated on `dest`.
- An existing `@` is **read-only**: parsed as-is; dtype-rejected rows are dropped in memory with a
  warning and the file is never rewritten. Delete it to force re-cleaning.
- `source` may be a binary block stream (an archive member): it is consumed once into the flat
  staging file and the normal pipeline runs on that file.
- `split_at(df)` + `name_for(part, df)` (optional, `Mode.FULL` only): a non-empty boundary list
  commits the output as several parts instead of one file. Each part is a standalone table (same
  head, its rows) with its own undo patch, and restoring all parts in order reproduces the
  original. The original is removed only after every part verified. In the stream, boundaries are
  decided at EOF from the rows already handed out: pass `time_of(frame)` (⇒ time column in ns) and
  `split_time(t)` (⇒ boundaries) instead of a whole-frame `split_at`; `name_for` still receives a
  frame of each part (its first row is read from the source).
- `drop_at(df)` (optional): row ranges to remove before committing. Their lines are
  flagged like a rejected validation row, so they are written to the undo patch and never to the
  clean file. Applied in `Mode.FULL` and in the `Mode.GUARDED` fallback clean. Used for short
  out-of-consensus edge runs that would otherwise invert the file edges. The stream calls it on a
  buffer of `_STREAM_EDGE_ROWS` (1000) rows at the head and at the tail ⇒ return only ranges that
  touch the frame edge (the `time_corr.edge_drops` policy); the head decision is made when the
  buffer is full, the tail one at EOF.
- `validate(df)` in `Mode.FULL` runs per chunk ⇒ row-wise masks only (a frame-wide check, e.g.
  monotone time, is meaningless on a chunk).

## What you get

| Situation | Disk effect | Result |
|---|---|---|
| File is fine | `name → @name` rename, **0 bytes written** | stale undo patch removed |
| Only the **tail** is damaged | `truncate` in place + rename, **0 bytes of data written** | the diff holds removed lines |
| Head / middle damaged, or any line trimmed | one streaming write of survivors | `@name` + diff |
| `Fmt.head_lines` differs from the source head | one streaming write (replacement head + survivors; never rename/truncate) | `@name` + diff (leading `head` hunk) |
| Head lines older than `keep_head` | one streaming write (the old head is cut) | `@name` + diff |
| `@name` already exists | nothing | parsed as-is, read-only |
| `split_at` returns boundaries | one streaming write per part | `part1`, `part2`, … each with its own diff |

The original is deleted only after the **round trip is verified** (restore(`@name`, diff) must equal
the sanitised original byte-for-byte).  Mismatch ⇒ the original stays in place (it is not proven bad) and
only the temp outputs go to `quarantine/`, `RuntimeError`.

## Correcting an already clean file (`refilter_csv`)

`refilter_csv(clean, *, lines=(), validate=None, fmt=Fmt(), parse=True, **read_kwargs)` drops **more**
lines from an existing `@name` and rewrites it in place:

- `lines` are 0-based clean-file line numbers (head excluded); `validate` is the same
  `DataFrame ⇒ bool mask` hook as `clean_csv`, applied to the rows of the clean file.
- `parse=False` (only without `validate`) skips the pandas read: the new drops are exactly `lines`
  minus the rescan's flagged ones, so memory stays block-bounded (scan + line arrays + diff).
  The file and its diff are still rewritten; the return value is `None` instead of the kept rows.
- The undo patch stays **one** patch: new removals are merged into the existing hunks (`_merge_hunks`),
  so `patch -R`, `git apply -R --unidiff-zero` and `restore_csv` keep working. Adjacent removals fuse
  into one hunk; a removed trimmed replacement becomes a plain `-` line.
- Before anything is replaced, `restore(new pair) == restore(old pair)` is verified block-wise. A
  mismatch raises `RuntimeError` and leaves both files untouched.
- A tail-only drop truncates in place; otherwise `@name` is rewritten once. The metadata gains
  `refiltered=<n>` and `clean_size` is recomputed for the new file.
- A diff whose recorded `clean_size` does not match `@name` (hand-edited, or a crash between the two
  replacements) is refused by `restore_csv`/`refilter_csv` with `ValueError`.

The diff is the **lineage record**, not a precondition for trusting `@name`: a healthy corrected file
is read as-is with or without a diff; an empty diff still marks a processed archive member.

## Advantages over regex-per-line + copy + read

- **Speed.** Validation is vectorised numpy over the raw bytes (no Python loop over lines); pandas
  then reads the *original path* with `skiprows` = flagged lines ⇒ no copy, no join.
- **Writes ∝ damage, not file size.** Healthy or tail-damaged files write no data at all.
- **Undo for free, with standard tools.** Unified `-U0` diff ⇒ `patch -R --binary`,
  `git apply -R -p0 --unidiff-zero` and `restore_csv` all give the same bytes. Each hunk header
  carries the reason (`empty`, `fields`, `bytes`, `tail`, `parse`, `valid`, `trim`, `head`);
  `#` header lines carry provenance and are ignored by `patch`.
- **Rows are rescued, not just dropped** (`Fmt.row`): `…,12.5,40<junk>` loads as `…,12.5,40`.
- **Errors are localised, not fatal.** A dtype/encoding rejection by pandas is bisected block-wise
  (`_BLOCK` = 16384 rows) ⇒ only the guilty rows are flagged and the parse is repeated.
- **Verified before destructive.** Nothing is truncated/unlinked until the diff round-trips.
- **Windows-safe.** The file is read by `np.fromfile` ⇒ no handle stays open ⇒ rename/truncate/unlink
  work.

## How a line is judged

`scan` flags each line with `Why` bits (combinable):

| Flag | Meaning |
|---|---|
| `EMPTY` | blank line |
| `FIELDS` | number of separators ≠ `ncols − 1` |
| `BYTES` | byte outside `Fmt.allowed` (default TAB + printable ASCII) — includes NUL, non-UTF-8, **lone CR** |
| `TAIL` | last line has no LF ⇒ may be cut mid-number |
| `PARSE` | pandas rejected the row (dtype, encoding) |
| `VALID` | your `validate` hook or an edge-window drop rejected it |
| `TRIM` | not dropped ⇒ replaced by its valid prefix |
| `HEAD` | head line older than the last `Fmt.keep_head` ones |

The first `n_head` lines (preamble + column header) are never data-flagged. `ncols` comes from the
last header line unless `Fmt.ncols` is given (required if `n_head=0`).

## Keeping a standard header (`Fmt.keep_head`)

`keep_head=k` keeps only the last `k` of the `n_head` head lines in the clean file; older ones are
flagged `HEAD` and removed. The pandas parse still skips all of them, so the data rows are
unaffected. Use it when the raw file may start with remnants of another device record with a
different format: `keep_head=3` leaves a 3-row header that other readers expect. The diff restores
the removed head lines.

## Replacing the head (`Fmt.head_lines`)

`head_lines=(b"…\n", …)` replaces the whole head area of the clean file (mutually exclusive with
`keep_head`). The source head leaves as one leading `head` hunk — every source head line as a `-`
line (bad bytes sanitised to `?`, as everywhere), every replacement line as `+` — so `patch -R` /
`restore_csv` reproduce the original head exactly (sanitised); later parts of a split carry the same
replacement head as their own `head` addition, and their diffs restore their own segment. A
replacement identical to the source head is a no-op (rename fast path, no diff); a differing one
forces the streaming rewrite (never rename/truncate). The in-stream parse is unaffected — it still
skips/parses against the *source* head and `n_head` — so give `ncols` explicitly alongside.
`refilter_csv` ignores `head_lines` (with a warning; it only drops data lines) but preserves an
existing head hunk when merging hunks (more `+` than `-` lines ride on the first `-` line as one
multi-line replacement). The classification policy — which pre-data lines survive, which are
replaced by a marker, and what synthetic header is inserted when none matched — belongs to the
instrument (TCM: `meta_finder.instruments.tcm.clean_head`).

## Trimming (`Fmt.row`)

For a flagged line the valid prefix recovered by
[`correct.recover_line`](../src/csv_io/correct.py) (last named group of the match, else the whole
match) is kept; the junk after it is cut. Applied only if **all** hold: line is LF-terminated and
flagged `FIELDS`/`BYTES`; junk really follows the match (`0 < len(prefix) < len(content)`); the
prefix has exactly `ncols` fields and only allowed bytes. Trimmed lines get a second, small pandas
parse (same header and kwargs) and are merged back by line number (file order, `index_col` and
`RangeIndex` preserved). In the diff they appear as `-original` / `+trimmed`.

## Edge cases and decisions

**Trimming**
- *Digits overwritten by junk* (`125` → `12\x00`) leave a shorter, still valid number that no check
  can detect. End the pattern with a lookahead such as `(?![\d.])` to forbid continuation.
- *Unterminated last line* is never trimmed, always dropped (`drop_unterminated=True`).
- *Blank lines* are never trimmed.
- A trimmed row that pandas rejects or that `validate` rejects falls back to a plain drop.
- *Probe row-count drift* (pandas counted a lone CR as a break somewhere, so the probe returns a
  different row count than there are trimmed lines) drops all trims with a WARNING instead of
  aborting the clean — trims are optional salvage, the plain drops still land in the diff.
- Any trimmed line disables the in-place `truncate` path ⇒ the file is rewritten once.

**Bytes and line endings**
- NUL / non-UTF-8 bytes in dropped lines become `?` in the diff (lossy by design). All-ASCII damage
  restores exactly; `meta bytes_replaced` counts the others.
- CRLF terminators are preserved verbatim in the clean file and diff. GNU `patch` needs `--binary`.
- A **lone CR** (not before LF) flags the line `BYTES`, and pandas would count it as a line break ⇒
  the main parse falls back to a buffered join (slower, still correct). Probe and staged heads
  neutralise lone CRs to `?` (they are skipped by line count anyway), so `skiprows` accounting stays
  exact even when a head line glues two records. Staging files orphaned by a killed process are
  swept at the next staged parse of the same source (only files older than this process).
  The join is staged in a
  unique temp file beside the source (`tempfile.mkstemp`, `{name}.*.parse.tmp`): concurrent reads of
  one file (plot page + pipeline) must never share a staging path, or their writes and cleanups
  collide on Windows (sharing violations / `OSError` Errno 22).
- Non-ASCII `Fmt.allowed` (e.g. `µ`) ⇒ survivors may hold high bytes ⇒ buffered path with strict
  UTF-8 decoding, so pandas can still reject undecodable rows. ASCII-only `allowed` ⇒ direct path
  with `encoding_errors="replace"` (pandas decodes skipped lines too).

**pandas interplay**
- `parse_dates` failures silently leave `object` columns ⇒ check dates in `validate`.
- Without `dtype`, pandas infers and rarely rejects ⇒ byte/field rules decide.
- An error not attributable to rows (bad `usecols`, header, kwargs) is re-raised and the **original
  is kept**.
- `nrows`, `comment`, `skip_blank_lines` kwargs break the row ↔ line bijection ⇒ `AssertionError`.

**Commit and crash safety**
- Diff is published before the original is touched ⇒ a crash in between leaves the original ⇒
  re-run is idempotent. Tail path: a crash between `truncate` and rename can lose only the audit
  diff of already-junk lines.
- An existing `dest` is overwritten (`os.replace`); a clean run deletes a stale undo patch.
- `.diff` is not a discoverable data extension, so corrected-file discovery ignores it.
- Created files use lower-case extensions (`@NAME.TXT` → `@name.txt`, flat archive members too).

**Limits**
- Scan memory is block-bounded (`_BLOCK_BYTES`, 32 MB ⇒ ≈ 3.6× that transient) + bytes of flagged
  lines. The streamed read adds at most one `chunksize` chunk (plus the time column, 8 B/row, when
  parts are decided) instead of the whole DataFrame.
- No quoted fields (`QUOTE_NONE`): a separator inside quotes counts as a separator.
- A deep paged offset is seeked past (`csv_io.read.skip_lines`), not passed to pandas as `skiprows`:
  pandas expands an integer `skiprows` to `set(range(n))` (tens of bytes per row) ⇒ a page at row
  15 M would need ~1 GiB before parsing.
- Head damage still costs one streaming write (no portable way to cut the start of a file).
- A pure head insertion (`n_head=0`, `Fmt.head_lines`) is spelled as a `-1,0` hunk: `restore_csv` and
  `patch -R` handle it, but a later `refilter_csv` cannot regenerate it — its round-trip verification
  refuses and leaves both files untouched (delete the `@` and re-clean instead).
- `git apply -R` rewrites its target in place — run it on a copy of `@name`.
- Concurrent cleaners of one destination are serialised only for the commit; parsing overlaps on
  private temp files (a second committer finds `@` published and drops its staging).

## API summary

| Name | Purpose |
|---|---|
| `clean_chunks(source, *, fmt, dest, chunksize, mode, validate, split_at, name_for, drop_at, time_of, split_time, **read_kwargs)` | read-time entry point ⇒ DataFrame chunks; corrects a raw or reads `@` as-is |
| `clean_csv(source, *, fmt, validate, dest, drop_at, **read_kwargs)` | `clean_chunks(Mode.FULL)` concatenated ⇒ one `DataFrame` |
| `Mode` | `FULL` (correct and commit) / `GUARDED` (one read, repair only on damage) |
| `Fmt(sep, n_head, ncols, allowed, drop_unterminated, row, keep_head, head_lines)` | table layout and validity rules (`head_lines` ⇒ replacement head, see its section) |
| `restore_csv(clean, *, diff=None, out=None)` | pure-Python undo ⇒ sanitised original bytes |
| `refilter_csv(clean, *, lines, validate, fmt, **read_kwargs)` | drop more lines from `@` ⇒ merge them into the same undo patch |
| `scan(raw, *, fmt)` ⇒ `Lines` | low-level per-line flags (numpy), for diagnostics |
| `Why` | `IntFlag` of drop/replace reasons |
